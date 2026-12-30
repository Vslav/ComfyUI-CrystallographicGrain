import math
import torch
import torch.nn.functional as F

# Rec.709 luma/chroma transform constants (exact invertible round-trip).
_KR = 0.2126
_KG = 0.7152
_KB = 0.0722
_CB_DIV = 2.0 * (1.0 - _KB)  # 1.8556
_CR_DIV = 2.0 * (1.0 - _KR)  # 1.5748

def _get_compute_device(fallback: torch.device) -> torch.device:
    """Use ComfyUI's active GPU device even when input IMAGE tensors reside on CPU."""
    try:
        import comfy.model_management as mm
        return mm.get_torch_device()
    except Exception:
        if torch.cuda.is_available():
            return torch.device("cuda")
        return fallback

def _build_tukey_window_2d(h: int, w: int, dev: torch.device, alpha: float = 0.25) -> torch.Tensor:
    """Create a 2D Tukey (tapered cosine) window to suppress FFT border cross artifacts."""
    def _tukey_1d(n: int) -> torch.Tensor:
        if n <= 1:
            return torch.ones(n, dtype=torch.float32, device=dev)
        win = torch.ones(n, dtype=torch.float32, device=dev)
        edge = int(math.floor(alpha * (n - 1) / 2.0))
        if edge > 0:
            t = torch.arange(edge, dtype=torch.float32, device=dev) / float(edge)
            ramp = 0.5 * (1.0 - torch.cos(math.pi * t))
            win[:edge] = ramp
            win[-edge:] = ramp.flip(0)
        return win

    wy = _tukey_1d(h).view(h, 1)
    wx = _tukey_1d(w).view(1, w)
    return (wy * wx).view(1, 1, h, w)


def blur_2d_separable(tensor: torch.Tensor, sigma: float) -> torch.Tensor:
    """Apply a fast separable 2D Gaussian blur."""
    if sigma < 0.2:
        return tensor
    radius = min(max(int(math.ceil(sigma * 2.5)), 1), 5)
    coords = torch.arange(-radius, radius + 1, dtype=torch.float32, device=tensor.device)
    k = torch.exp(-0.5 * (coords / sigma) ** 2)
    k = k / k.sum()

    _, c, h, w = tensor.shape
    px = "reflect" if radius < w else "replicate"
    py = "reflect" if radius < h else "replicate"
    out = F.conv2d(F.pad(tensor, (radius, radius, 0, 0), mode=px), k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    out = F.conv2d(F.pad(out, (0, 0, radius, radius), mode=py), k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)
    return out


def compute_fft_spike_mask(
    chan: torch.Tensor,
    sensitivity: float = 0.5,
    min_freq_frac: float = 0.14,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Detect isolated periodic grid/checkerboard spikes in the 2D FFT spectrum.

    Uses a Tukey-windowed spectrum to suppress image-border cross streaks and returns
    (spike_mask, log_mag, baseline_log_mag, win_rms) in fftshifted coordinates.
    """
    _, _, h, w = chan.shape
    dev = chan.device
    fft_dev = torch.device("cpu") if dev.type == "mps" else dev
    x = chan.to(device=fft_dev, dtype=torch.float32)

    mean_val = x.mean(dim=(-2, -1), keepdim=True)
    win = _build_tukey_window_2d(h, w, fft_dev, alpha=0.25)
    win_rms = max(float((win ** 2).mean().sqrt().item()), 0.5)
    x_win = (x - mean_val) * win

    spec_win = torch.fft.fftshift(torch.fft.fft2(x_win, dim=(-2, -1)), dim=(-2, -1))
    log_mag = torch.log1p(spec_win.abs())

    # Estimate smooth local spectral floor via box pooling.
    pool_k = 11 if min(h, w) >= 64 else 5
    pad = pool_k // 2
    pad_mode = "reflect" if (pad < h and pad < w) else "replicate"
    baseline = F.avg_pool2d(F.pad(log_mag, (pad, pad, pad, pad), mode=pad_mode), kernel_size=pool_k, stride=1)

    excess = (log_mag - baseline).clamp(min=0.0)

    # Exact fftshifted frequency grid protecting DC and low/mid natural frequencies.
    fy = torch.fft.fftshift(torch.fft.fftfreq(h, device=fft_dev))
    fx = torch.fft.fftshift(torch.fft.fftfreq(w, device=fft_dev))
    yy, xx = torch.meshgrid(fy, fx, indexing="ij")
    freq_r = torch.hypot(xx, yy)
    r_lo = min_freq_frac
    r_hi = min_freq_frac + 0.06
    hf_zone = ((freq_r - r_lo) / max(r_hi - r_lo, 1e-4)).clamp(0.0, 1.0).view(1, 1, h, w)

    hf_bool = hf_zone >= 0.99
    if hf_bool.any():
        hf_vals = excess[:, :, hf_bool[0, 0]]
        mu = hf_vals.mean(dim=-1, keepdim=True).unsqueeze(-1)
        sd = hf_vals.std(dim=-1, keepdim=True).unsqueeze(-1).clamp(min=1e-4)
    else:
        mu = excess.mean(dim=(-2, -1), keepdim=True)
        sd = excess.std(dim=(-2, -1), keepdim=True).clamp(min=1e-4)

    # Higher sensitivity lowers the sigma threshold to detect fainter periodic lattices.
    k_sigma = 6.5 - 3.0 * max(min(sensitivity, 1.0), 0.0)
    raw_mask = ((excess - (mu + k_sigma * sd)) / (sd * 1.5).clamp(min=1e-4)).clamp(0.0, 1.0)
    raw_mask = raw_mask * hf_zone
    # Dilate and feather without crushing isolated spike centers (plain blur dropped 1px peaks from 1.0 to ~0.11).
    dilated = F.max_pool2d(
        F.pad(raw_mask, (1, 1, 1, 1), mode="replicate"),
        kernel_size=3,
        stride=1,
    )
    feathered = blur_2d_separable(dilated, sigma=1.0)
    spike_mask = torch.maximum(raw_mask, feathered).clamp(0.0, 1.0)

    return spike_mask.to(dev), log_mag.to(dev), baseline.to(dev), win_rms


def suppress_periodic_grid(chan: torch.Tensor, strength: float, sensitivity: float = 0.5) -> torch.Tensor:
    """Smoothly attenuate periodic FFT grid/checkerboard spikes down to the local spectral floor."""
    if strength <= 0.0:
        return chan

    dev = chan.device
    fft_dev = torch.device("cpu") if dev.type == "mps" else dev
    spike_mask, _log_mag, baseline, win_rms = compute_fft_spike_mask(chan, sensitivity=sensitivity)
    spike_mask = spike_mask.to(fft_dev)
    baseline = baseline.to(fft_dev)

    x = chan.to(device=fft_dev, dtype=torch.float32)
    spec = torch.fft.fftshift(torch.fft.fft2(x, dim=(-2, -1)), dim=(-2, -1))
    mag = spec.abs()

    # Preserve Fourier phase and smoothly damp spike amplitudes without hard-zeroing (avoids Gibbs ringing).
    target_mag = torch.expm1(baseline) / win_rms
    ratio = (target_mag / mag.clamp(min=1e-6)).clamp(0.0, 1.0)
    gain = 1.0 - (spike_mask * strength) * (1.0 - ratio)

    cleaned = torch.fft.ifft2(torch.fft.ifftshift(spec * gain, dim=(-2, -1)), dim=(-2, -1)).real
    return cleaned.to(dev)


def _compute_halo_mask(y: torch.Tensor) -> torch.Tensor:
    """Locate 1-3 px halo zones adjacent to high-contrast edges using Sobel gradient dilation."""
    _, _, h, w = y.shape
    dev = y.device
    kx = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        dtype=torch.float32, device=dev,
    ).view(1, 1, 3, 3) * 0.25
    ky = kx.transpose(-2, -1)

    p1 = "reflect" if (1 < h and 1 < w) else "replicate"
    y_p1 = F.pad(y, (1, 1, 1, 1), mode=p1)
    grad = torch.hypot(F.conv2d(y_p1, kx), F.conv2d(y_p1, ky))

    p2 = "reflect" if (2 < h and 2 < w) else "replicate"
    edge_zone = F.max_pool2d(F.pad(grad, (2, 2, 2, 2), mode=p2), kernel_size=5, stride=1)
    return ((edge_zone - 0.05) / 0.10).clamp(0.0, 1.0)


def _process_chunk(
    x: torch.Tensor,
    grid_suppress: float,
    fft_sensitivity: float,
    chroma_denoise: float,
    luma_denoise: float,
    deringing: float,
    edge_protect: float,
    radius: int,
) -> torch.Tensor:
    b, c, h, w = x.shape
    is_color = c == 3
    do_grid = grid_suppress > 0.0
    do_luma = luma_denoise > 0.0
    do_dering = deringing > 0.0
    do_chroma = chroma_denoise > 0.0 and is_color

    if is_color:
        r, g, b_ch = x[:, 0:1], x[:, 1:2], x[:, 2:3]
        y = _KR * r + _KG * g + _KB * b_ch
        cb = (b_ch - y) / _CB_DIV
        cr = (r - y) / _CR_DIV
    else:
        y = x
        cb = None
        cr = None

    # Stage 1: Automatic FFT notch suppression for periodic checkerboard / VAE grid spikes.
    if do_grid:
        y = suppress_periodic_grid(y, grid_suppress, sensitivity=fft_sensitivity)
        if is_color:
            cb = suppress_periodic_grid(cb, grid_suppress, sensitivity=fft_sensitivity)
            cr = suppress_periodic_grid(cr, grid_suppress, sensitivity=fft_sensitivity)

    # Stage 2 & 3: Joint YCbCr bilateral denoising + edge-adjacent halo/ringing suppression.
    if do_luma or do_chroma or do_dering:
        radius = int(max(min(radius, 4), 1))
        spatial_sigma = max(radius * 0.75, 0.5)
        inv_spatial2 = 1.0 / (spatial_sigma * spatial_sigma)

        sigma_luma = max(0.08 * (1.0 - 0.85 * edge_protect), 0.004)
        sigma_chroma = sigma_luma * 2.0
        sigma_dering = 0.12
        inv_luma2 = 1.0 / (sigma_luma * sigma_luma)
        inv_chroma2 = 1.0 / (sigma_chroma * sigma_chroma)
        inv_dering2 = 1.0 / (sigma_dering * sigma_dering)

        pad_mode = "reflect" if (radius < h and radius < w) else "replicate"
        pad_cfg = (radius, radius, radius, radius)

        y_pad = F.pad(y, pad_cfg, mode=pad_mode)
        cb_pad = F.pad(cb, pad_cfg, mode=pad_mode) if do_chroma else None
        cr_pad = F.pad(cr, pad_cfg, mode=pad_mode) if do_chroma else None

        num_y = torch.zeros_like(y) if do_luma else None
        den_y = torch.zeros_like(y) if do_luma else None
        num_d = torch.zeros_like(y) if do_dering else None
        den_d = torch.zeros_like(y) if do_dering else None
        num_cb = torch.zeros_like(y) if do_chroma else None
        num_cr = torch.zeros_like(y) if do_chroma else None
        den_c = torch.zeros_like(y) if do_chroma else None

        # Slice-based loop keeps VRAM overhead minimal even on 4K/8K frames and video batches.
        for dy in range(-radius, radius + 1):
            ys = radius + dy
            for dx in range(-radius, radius + 1):
                xs = radius + dx
                spatial_w = math.exp(-0.5 * (dy * dy + dx * dx) * inv_spatial2)

                y_n = y_pad[:, :, ys:ys + h, xs:xs + w]
                diff2 = (y_n - y).square()

                if do_luma:
                    wl = spatial_w * torch.exp(-0.5 * diff2 * inv_luma2)
                    num_y.add_(wl * y_n)
                    den_y.add_(wl)

                if do_dering:
                    wd = spatial_w * torch.exp(-0.5 * diff2 * inv_dering2)
                    num_d.add_(wd * y_n)
                    den_d.add_(wd)

                if do_chroma:
                    wc = spatial_w * torch.exp(-0.5 * diff2 * inv_chroma2)
                    cb_n = cb_pad[:, :, ys:ys + h, xs:xs + w]
                    cr_n = cr_pad[:, :, ys:ys + h, xs:xs + w]
                    num_cb.add_(wc * cb_n)
                    num_cr.add_(wc * cr_n)
                    den_c.add_(wc)

        if do_luma:
            y = y + luma_denoise * (num_y / den_y - y)

        if do_dering:
            halo_mask = _compute_halo_mask(y)
            y = y + (deringing * halo_mask) * (num_d / den_d - y)

        if do_chroma:
            cb = cb + chroma_denoise * (num_cb / den_c - cb)
            cr = cr + chroma_denoise * (num_cr / den_c - cr)

    if is_color:
        r_out = y + _CR_DIV * cr
        b_out = y + _CB_DIV * cb
        g_out = (y - _KR * r_out - _KB * b_out) / _KG
        return torch.cat([r_out, g_out, b_out], dim=1).clamp(0.0, 1.0)

    return y.clamp(0.0, 1.0)


class FilmPreClean:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "grid_suppress": ("FLOAT", {
                    "default": 0.00, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "Automatic FFT notch filter suppressing periodic checkerboard / VAE grid spikes while preserving phase.",
                }),
                "fft_sensitivity": ("FLOAT", {
                    "default": 0.50, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "Spike detection sensitivity for the FFT grid filter (higher values catch fainter lattices).",
                }),
                "chroma_denoise": ("FLOAT", {
                    "default": 0.50, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "Luminance-guided bilateral smoothing for Cb/Cr color channels. Removes AI/ISO chroma speckle without color bleeding.",
                }),
                "luma_denoise": ("FLOAT", {
                    "default": 0.25, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "Gentle edge-preserving smoothing for luminance micro-noise on smooth gradients.",
                }),
                "deringing": ("FLOAT", {
                    "default": 0.00, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "Suppresses overshoot halos/ringing adjacent to high-contrast edges without blurring the edges themselves.",
                }),
                "edge_protect": ("FLOAT", {
                    "default": 0.70, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "Higher values strictly preserve fine edges, pores, eyelashes, and hair strands.",
                }),
                "radius": ("INT", {
                    "default": 2, "min": 1, "max": 4, "step": 1,
                    "tooltip": "Spatial filter radius in pixels (1 = 3x3 for pixel noise, 2 = 5x5 default).",
                }),
            },
            "optional": {
                "mask": ("MASK", {
                    "tooltip": "Optional mask controlling where pre-cleaning is applied (white = cleaned, black = original).",
                }),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "clean"
    CATEGORY = "image/postprocessing"

    @torch.no_grad()
    def clean(
        self,
        image: torch.Tensor,
        grid_suppress: float,
        fft_sensitivity: float,
        chroma_denoise: float,
        luma_denoise: float,
        deringing: float,
        edge_protect: float,
        radius: int,
        mask: torch.Tensor | None = None,
    ):
        nothing_to_do = (
            grid_suppress <= 0.0
            and luma_denoise <= 0.0
            and deringing <= 0.0
            and (chroma_denoise <= 0.0 or image.shape[-1] < 3)
        )
        if nothing_to_do:
            return (image,)

        out_dev = image.device
        dev = _get_compute_device(out_dev)
        orig_dtype = image.dtype
        b, h, w, total_c = image.shape
        has_alpha = total_c > 3

        # Process video batches in small chunks and transfer only the active chunk to GPU.
        chunk_size = 1 if (h * w) > 2_000_000 else 2
        out_chunks = []

        for start in range(0, b, chunk_size):
            end = min(start + chunk_size, b)
            cur_b = end - start

            chunk = image[start:end]
            rgb = chunk[..., :3] if has_alpha else chunk
            extra_channels = chunk[..., 3:] if has_alpha else None

            x_chunk = rgb.to(device=dev, dtype=torch.float32).clamp(0.0, 1.0).permute(0, 3, 1, 2).contiguous()
            cleaned = _process_chunk(
                x_chunk,
                grid_suppress=grid_suppress,
                fft_sensitivity=fft_sensitivity,
                chroma_denoise=chroma_denoise,
                luma_denoise=luma_denoise,
                deringing=deringing,
                edge_protect=edge_protect,
                radius=radius,
            )

            if mask is not None:
                if mask.ndim == 2:
                    m_chunk = mask.unsqueeze(0).expand(cur_b, -1, -1)
                else:
                    indices = torch.arange(start, end, device=mask.device) % mask.shape[0]
                    m_chunk = mask[indices]
                m_chunk = m_chunk.to(device=dev, dtype=torch.float32).unsqueeze(1)
                if m_chunk.shape[-2:] != (h, w):
                    m_chunk = F.interpolate(m_chunk, size=(h, w), mode="bilinear", align_corners=False)
                cleaned = (x_chunk + m_chunk.clamp(0.0, 1.0) * (cleaned - x_chunk)).clamp(0.0, 1.0)

            out_rgb = cleaned.permute(0, 2, 3, 1).to(device=out_dev)
            if extra_channels is not None:
                out_chunk = torch.cat([out_rgb, extra_channels.to(torch.float32)], dim=-1)
            else:
                out_chunk = out_rgb

            out_chunks.append(out_chunk.to(dtype=orig_dtype))

        return (torch.cat(out_chunks, dim=0),)

NODE_CLASS_MAPPINGS = {
    "FilmPreClean": FilmPreClean,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FilmPreClean": "Film Pre-Clean (Degrain)",
}