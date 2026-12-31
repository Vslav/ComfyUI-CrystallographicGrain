import math
import torch
import torch.nn.functional as F

LENS_PRESETS = {
    "Custom": None,
    "Modern Clean Cinema": {
        "highlight_expand": 0.25,
        "distortion": 0.00,
        "lateral_ca": 0.12,
        "astigmatism": 0.10,
        "coma": 0.08,
        "vignette": 0.18,
    },
    "Cooke Triplet (Vintage)": {
        "highlight_expand": 0.45,
        "distortion": -0.10,
        "lateral_ca": 0.35,
        "astigmatism": 0.35,
        "coma": 0.30,
        "vignette": 0.35,
    },
    "Helios-44 (Swirly)": {
        "highlight_expand": 0.55,
        "distortion": -0.12,
        "lateral_ca": 0.40,
        "astigmatism": 0.72,
        "coma": 0.35,
        "vignette": 0.42,
    },
    "Petzval (Artistic Swirl)": {
        "highlight_expand": 0.65,
        "distortion": -0.18,
        "lateral_ca": 0.55,
        "astigmatism": 0.95,
        "coma": 0.55,
        "vignette": 0.55,
    },
    "Wide Vintage (28mm)": {
        "highlight_expand": 0.35,
        "distortion": -0.35,
        "lateral_ca": 0.60,
        "astigmatism": -0.30,
        "coma": 0.40,
        "vignette": 0.45,
    },
}

LENS_PRESET_NAMES = list(LENS_PRESETS.keys())


def _get_compute_device(fallback: torch.device) -> torch.device:
    """Use ComfyUI's active GPU device even when input IMAGE tensors reside on CPU."""
    try:
        import comfy.model_management as mm
        return mm.get_torch_device()
    except Exception:
        if torch.cuda.is_available():
            return torch.device("cuda")
        return fallback


def _select_chunk_size(height: int, width: int) -> int:
    pixels = height * width
    if pixels > 4_000_000:
        return 1
    if pixels > 1_500_000:
        return 2
    return 4


def _srgb_to_linear(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055).clamp(min=0.0).pow(2.4))


def _linear_to_srgb(x: torch.Tensor) -> torch.Tensor:
    xs = x.clamp(min=0.0)
    return torch.where(xs <= 0.0031308, xs * 12.92, 1.055 * xs.pow(1.0 / 2.4) - 0.055)


def _compute_point_light_mask(y_lin: torch.Tensor) -> torch.Tensor:
    """Separate small bright point lights/sparks from broad bright surfaces (snow, sky, white clothing)."""
    _, _, h, w = y_lin.shape
    y_srgb = _linear_to_srgb(y_lin).clamp(0.0, 1.0)

    # Low-res local neighborhood baseline (~1/16 scale, smoothed) runs in <1 ms on GPU.
    lh = max(h // 16, 8)
    lw = max(w // 16, 8)
    y_small = F.interpolate(y_srgb, size=(lh, lw), mode="bilinear", align_corners=False)
    pad_mode = "reflect" if (2 < lh and 2 < lw) else "replicate"
    y_local_small = F.avg_pool2d(F.pad(y_small, (2, 2, 2, 2), mode=pad_mode), kernel_size=5, stride=1)
    y_local = F.interpolate(y_local_small, size=(h, w), mode="bilinear", align_corners=False)

    # Positive local contrast identifies point sources and specular highlights.
    point_like = ((y_srgb - y_local) / 0.22).clamp(0.0, 1.0)
    return 0.15 + 0.85 * point_like


def _expand_highlights(
    rgb_lin: torch.Tensor,
    strength: float,
    threshold: float = 0.70,
    use_point_mask: bool = False,
) -> torch.Tensor:
    """Softly expand compressed sRGB highlights into pseudo-HDR linear light (preserving chromaticity)."""
    if strength <= 0.0:
        return rgb_lin
    y = 0.2126729 * rgb_lin[:, 0:1] + 0.7151522 * rgb_lin[:, 1:2] + 0.0721750 * rgb_lin[:, 2:3]
    excess = ((y - threshold) / max(1.0 - threshold, 1e-4)).clamp(min=0.0, max=1.0)
    weight = excess.square()
    if use_point_mask:
        weight = weight * _compute_point_light_mask(y)
    boost = 1.0 + strength * 4.0 * weight
    return rgb_lin * boost


def _compress_highlights(rgb_lin: torch.Tensor, threshold: float = 0.70) -> torch.Tensor:
    """Smooth chromaticity-preserving Reinhard shoulder mapping HDR peaks back into [0, 1]."""
    peak = rgb_lin.amax(dim=1, keepdim=True)
    knee = max(1.0 - threshold, 1e-4)
    excess = (peak - threshold).clamp(min=0.0)
    compressed_peak = threshold + knee * (excess / (excess + knee))
    scale = torch.where(peak > threshold, compressed_peak / peak.clamp(min=1e-6), torch.ones_like(peak))
    return (rgb_lin * scale).clamp(0.0, 1.0)


def _build_field_coords(h: int, w: int, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return normalized (gx, gy, r_norm, theta) where r_norm=0 at center and r_norm=1 at corners."""
    gy_1d = torch.linspace(-1.0, 1.0, steps=h, device=dev, dtype=torch.float32)
    gx_1d = torch.linspace(-1.0, 1.0, steps=w, device=dev, dtype=torch.float32)
    gy, gx = torch.meshgrid(gy_1d, gx_1d, indexing="ij")

    aspect = float(w) / float(max(h, 1))
    ny = gy
    nx = gx * aspect
    corner_r = math.sqrt(1.0 + aspect * aspect)
    r_norm = (torch.hypot(nx, ny) / corner_r).clamp(0.0, 1.0)
    theta = torch.atan2(ny, nx)
    return gx, gy, r_norm, theta


def analyze_frame_for_lens(rgb_srgb_chw: torch.Tensor) -> dict:
    """Analyze a single frame (1, C, H, W) in sRGB [0, 1] and compute adaptive lens multipliers.

    Always called once on the first frame so video batches remain temporally stable (no breathing).
    """
    _, c, h, w = rgb_srgb_chw.shape
    dev = rgb_srgb_chw.device

    # Downsample to max 512 px for fast, low-memory analysis.
    max_dim = 512
    if max(h, w) > max_dim:
        sc = max_dim / float(max(h, w))
        ah, aw = max(int(round(h * sc)), 8), max(int(round(w * sc)), 8)
        small = F.interpolate(rgb_srgb_chw, size=(ah, aw), mode="bilinear", align_corners=False)
    else:
        ah, aw = h, w
        small = rgb_srgb_chw

    if c >= 3:
        y = 0.2126 * small[:, 0:1] + 0.7152 * small[:, 1:2] + 0.0722 * small[:, 2:3]
    else:
        y = small[:, 0:1]

    _, _, r_s, _ = _build_field_coords(ah, aw, dev)
    center_mask = r_s < 0.35
    outer_mask = r_s > 0.68

    # 1. Highlight distribution (computed on <=256 px CPU tensor for safe quantile across all backends).
    qh, qw = min(ah, 256), min(aw, 256)
    y_q = F.interpolate(y, size=(qh, qw), mode="bilinear", align_corners=False).reshape(-1).to("cpu", torch.float32)
    p50 = float(torch.quantile(y_q, 0.50).item())
    p95 = float(torch.quantile(y_q, 0.95).item())
    p995 = float(torch.quantile(y_q, 0.995).item())
    bright_frac = float((y_q > 0.85).float().mean().item())

    # Raise highlight threshold and trim global expansion when snow/sky/white cloth dominate the frame.
    broad_t = max(min((bright_frac - 0.05) / 0.25, 1.0), 0.0)
    hl_threshold = 0.70 + 0.20 * broad_t
    if p995 < 0.72:
        hl_scale = 0.35
    else:
        hl_scale = 1.0 - 0.55 * broad_t

    # 2. Pre-existing edge softness (Laplacian energy ratio: outer ring vs center).
    lap_k = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], device=dev, dtype=torch.float32).view(1, 1, 3, 3)
    pad_m = "reflect" if (1 < ah and 1 < aw) else "replicate"
    lap_mag = F.conv2d(F.pad(y, (1, 1, 1, 1), mode=pad_m), lap_k).abs()[0, 0]
    center_sharp = float(lap_mag[center_mask].mean().item()) if center_mask.any() else 0.0
    outer_sharp = float(lap_mag[outer_mask].mean().item()) if outer_mask.any() else center_sharp

    if center_sharp > 1e-4:
        sharp_ratio = outer_sharp / center_sharp
        # Softly scale down PSF when corners already carry bokeh/softness (floor 0.45 keeps character).
        psf_scale = max(min(0.45 + 0.55 * (sharp_ratio / 0.85), 1.0), 0.45)
    else:
        sharp_ratio = 1.0
        psf_scale = 1.0

    # 3. Pre-existing vignetting (mean luminance ratio: outer ring vs center).
    y_2d = y[0, 0]
    center_luma = float(y_2d[center_mask].mean().item()) if center_mask.any() else 0.0
    outer_luma = float(y_2d[outer_mask].mean().item()) if outer_mask.any() else center_luma

    if center_luma > 1e-3:
        vig_ratio = outer_luma / center_luma
        vig_scale = max(min(0.35 + 0.65 * ((vig_ratio - 0.25) / 0.65), 1.0), 0.35)
    else:
        vig_ratio = 1.0
        vig_scale = 1.0

    # 4. Pre-existing lateral CA proxy (high-frequency color-difference energy near outer edges).
    if c >= 3:
        rg = small[:, 0:1] - small[:, 1:2]
        bg = small[:, 2:3] - small[:, 1:2]
        rg_hp = F.conv2d(F.pad(rg, (1, 1, 1, 1), mode=pad_m), lap_k).abs()[0, 0]
        bg_hp = F.conv2d(F.pad(bg, (1, 1, 1, 1), mode=pad_m), lap_k).abs()[0, 0]
        chroma_hp = 0.5 * (rg_hp + bg_hp)
        c_edge = chroma_hp[center_mask].mean().item() if center_mask.any() else 0.0
        o_edge = chroma_hp[outer_mask].mean().item() if outer_mask.any() else 0.0
        ca_score = float(o_edge / max(c_edge, 1e-4)) if (outer_sharp > 1e-3 and center_sharp > 1e-3) else 1.0
        # When outer chroma edge energy strongly exceeds center, trim added lateral CA (floor 0.45).
        ca_scale = max(min(1.0 - 0.55 * ((ca_score - 1.2) / 1.5), 1.0), 0.45)
    else:
        ca_score = 1.0
        ca_scale = 1.0

    aspect = float(w) / float(max(h, 1))
    orient = "Portrait" if aspect < 0.9 else ("Landscape" if aspect > 1.1 else "Square")

    report = (
        f"Frame: {w}x{h} ({orient}, AR {aspect:.2f})\n"
        f"Luma p50/p95/p99.5: {p50:.2f} / {p95:.2f} / {p995:.2f} | >0.85: {bright_frac * 100:.1f}%\n"
        f"Highlight adapt: thr={hl_threshold:.2f}, expand_scale={hl_scale:.2f}\n"
        f"Sharpness outer/center: {sharp_ratio:.2f} -> psf_scale={psf_scale:.2f}\n"
        f"Vignette outer/center: {vig_ratio:.2f} -> vig_scale={vig_scale:.2f}\n"
        f"Outer CA ratio: {ca_score:.2f} -> ca_scale={ca_scale:.2f}"
    )

    return {
        "hl_threshold": hl_threshold,
        "hl_scale": hl_scale,
        "psf_scale": psf_scale,
        "vig_scale": vig_scale,
        "ca_scale": ca_scale,
        "bright_frac": bright_frac,
        "sharp_ratio": sharp_ratio,
        "vig_ratio": vig_ratio,
        "ca_score": ca_score,
        "report": report,
    }


def _build_angular_weights(theta: torch.Tensor, n_dirs: int, symmetric: bool) -> list[torch.Tensor]:
    """Piecewise-linear angular interpolation weights summing identically to 1.0 everywhere."""
    period = math.pi if symmetric else 2.0 * math.pi
    ang = torch.remainder(theta, period)
    pos = ang / (period / float(n_dirs))
    idx0 = pos.floor().long() % n_dirs
    idx1 = (idx0 + 1) % n_dirs
    frac = pos - pos.floor()

    weights = []
    for k in range(n_dirs):
        wk = torch.where(idx0 == k, 1.0 - frac, torch.zeros_like(frac))
        wk = wk + torch.where(idx1 == k, frac, torch.zeros_like(frac))
        weights.append(wk.unsqueeze(0).unsqueeze(0))
    return weights


def _build_seidel_psf_kernel(
    angle: float,
    astigmatism: float,
    coma: float,
    scale_factor: float,
    dev: torch.device,
) -> tuple[torch.Tensor, int]:
    """Synthesize a single normalized oriented PSF combining astigmatism and radial coma."""
    base_sigma = 0.65 * scale_factor
    astig_stretch = abs(astigmatism) * 3.6 * scale_factor
    coma_len = abs(coma) * 6.5 * scale_factor

    max_extent = max(base_sigma * 2.5 + astig_stretch * 2.2, coma_len + base_sigma * 2.0, 1.5)
    radius = min(max(int(math.ceil(max_extent)), 1), 11)

    coords = torch.arange(-radius, radius + 1, device=dev, dtype=torch.float32)
    dy, dx = torch.meshgrid(coords, coords, indexing="ij")

    ca = math.cos(angle)
    sa = math.sin(angle)
    u_r = dx * ca + dy * sa
    u_t = -dx * sa + dy * ca

    sx = max(base_sigma + (astig_stretch if astigmatism < 0.0 else 0.0), 0.35)
    sy = max(base_sigma + (astig_stretch if astigmatism > 0.0 else 0.0), 0.35)
    core = torch.exp(-0.5 * ((u_r / sx).square() + (u_t / sy).square()))

    if abs(coma) > 1e-4 and coma_len > 0.25:
        sign = 1.0 if coma >= 0.0 else -1.0
        u_fan = (u_r * sign) / coma_len
        in_fan = (u_fan >= 0.0) & (u_fan <= 1.0)
        fan_w = (max(base_sigma, 0.45) * (0.45 + 1.35 * u_fan.clamp(0.0, 1.0))).clamp(min=0.35)
        coma_lobe = torch.where(
            in_fan,
            torch.exp(-0.5 * (u_t / fan_w).square()) * (1.0 - u_fan).clamp(min=0.0).pow(0.8),
            torch.zeros_like(u_r),
        )
        kernel = core * 0.65 + coma_lobe * (0.75 * abs(coma))
    else:
        kernel = core

    kernel = kernel / kernel.sum().clamp(min=1e-6)
    return kernel, radius


def _convolve_with_kernel(x: torch.Tensor, kernel: torch.Tensor, pad: int) -> torch.Tensor:
    _, c, h, w = x.shape
    pad_mode = "reflect" if (pad < h and pad < w) else "replicate"
    weight = kernel.view(1, 1, kernel.shape[0], kernel.shape[1]).repeat(c, 1, 1, 1)
    return F.conv2d(F.pad(x, (pad, pad, pad, pad), mode=pad_mode), weight, groups=c)


def _separable_gaussian(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma < 0.2:
        return x
    radius = min(max(int(math.ceil(sigma * 2.5)), 1), 10)
    coords = torch.arange(-radius, radius + 1, device=x.device, dtype=torch.float32)
    k = torch.exp(-0.5 * (coords / sigma).square())
    k = k / k.sum()

    _, c, h, w = x.shape
    px = "reflect" if radius < w else "replicate"
    py = "reflect" if radius < h else "replicate"
    out = F.conv2d(F.pad(x, (radius, radius, 0, 0), mode=px), k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    out = F.conv2d(F.pad(out, (0, 0, radius, radius), mode=py), k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)
    return out


def _apply_spectral_lateral_ca(
    img: torch.Tensor,
    gx: torch.Tensor,
    gy: torch.Tensor,
    r3: torch.Tensor,
    lateral_ca: float,
) -> torch.Tensor:
    """Apply smooth 5-band spectral lateral CA using cubic radial falloff (gentler on portrait edges)."""
    if abs(lateral_ca) < 1e-4 or img.shape[1] != 3:
        return img

    b = img.shape[0]
    base_scale = lateral_ca * 0.006

    def _warp_single(chan: torch.Tensor, band_u: float) -> torch.Tensor:
        if abs(band_u) < 1e-5:
            return chan
        s = 1.0 + band_u * base_scale * r3
        grid = torch.stack([gx * s, gy * s], dim=-1).unsqueeze(0).expand(b, -1, -1, -1)
        return F.grid_sample(chan, grid, mode="bilinear", padding_mode="border", align_corners=False)

    r_ch = img[:, 0:1]
    g_ch = img[:, 1:2]
    b_ch = img[:, 2:3]

    r_out = 0.35 * _warp_single(r_ch, 0.5) + 0.65 * _warp_single(r_ch, 1.0)
    g_out = 0.30 * _warp_single(g_ch, -0.5) + 0.40 * g_ch + 0.30 * _warp_single(g_ch, 0.5)
    b_out = 0.70 * _warp_single(b_ch, -1.0) + 0.30 * _warp_single(b_ch, -0.5)

    return torch.cat([r_out, g_out, b_out], dim=1)


def _apply_radial_distortion(img: torch.Tensor, gx: torch.Tensor, gy: torch.Tensor, r2: torch.Tensor, distortion: float) -> torch.Tensor:
    if abs(distortion) < 1e-4:
        return img
    b = img.shape[0]
    k1 = -distortion * 0.22
    scale = 1.0 + k1 * r2
    grid = torch.stack([gx * scale, gy * scale], dim=-1).unsqueeze(0).expand(b, -1, -1, -1)
    return F.grid_sample(img, grid, mode="bicubic", padding_mode="border", align_corners=False).clamp(min=0.0)


def _apply_depth_loca_and_dof(
    img: torch.Tensor,
    depth: torch.Tensor,
    focus_distance: float,
    depth_blur: float,
    longitudinal_ca: float,
    scale_factor: float,
) -> torch.Tensor:
    """Depth-aware longitudinal CA (magenta in front of focus, green behind) + soft DoF."""
    if depth_blur <= 0.0 and longitudinal_ca <= 0.0:
        return img

    z = depth - focus_distance
    deadzone = 0.05
    coc = ((z.abs() - deadzone) / max(0.65 - deadzone, 1e-4)).clamp(0.0, 1.0)
    fg_mask = ((z - deadzone) / 0.12).clamp(0.0, 1.0)
    bg_mask = ((-z - deadzone) / 0.12).clamp(0.0, 1.0)

    # Stronger, visibly photographic blur radii (scales with reference_resolution).
    base_sigma = (depth_blur * 9.0 + longitudinal_ca * 4.5) * scale_factor
    blur_s = _separable_gaussian(img, max(base_sigma * 0.45, 0.6))
    blur_l = _separable_gaussian(img, max(base_sigma, 1.2))

    if depth_blur > 0.0:
        w_s = (coc * 2.0).clamp(0.0, 1.0) * (1.0 - ((coc - 0.5) * 2.0).clamp(0.0, 1.0))
        w_l = ((coc - 0.5) * 2.0).clamp(0.0, 1.0)
        w_sharp = (1.0 - w_s - w_l).clamp(min=0.0)
        dof_img = img * w_sharp + blur_s * w_s + blur_l * w_l
    else:
        dof_img = img

    if longitudinal_ca > 0.0 and img.shape[1] == 3:
        # Visible fast-prime LoCA: purple/magenta defocus in front, green/cyan behind.
        loca_fg = (coc * fg_mask * longitudinal_ca * 1.4).clamp(0.0, 1.0)
        loca_bg = (coc * bg_mask * longitudinal_ca * 1.4).clamp(0.0, 1.0)

        r_out = dof_img[:, 0:1] * (1.0 - loca_fg) + blur_l[:, 0:1] * loca_fg
        g_out = dof_img[:, 1:2] * (1.0 - loca_bg) + blur_l[:, 1:2] * loca_bg
        b_out = dof_img[:, 2:3] * (1.0 - loca_fg) + blur_l[:, 2:3] * loca_fg
        return torch.cat([r_out, g_out, b_out], dim=1)

    return dof_img


class OpticalLensPSF:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "lens_preset": (LENS_PRESET_NAMES, {
                    "default": "Helios-44 (Swirly)",
                    "tooltip": "Select a lens character preset, or 'Custom' to tune parameters manually.",
                }),
                "strength": ("FLOAT", {
                    "default": 0.65, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Overall blend strength of the optical lens simulation.",
                }),
                "reference_resolution": ("INT", {
                    "default": 2048, "min": 0, "max": 8192, "step": 64,
                    "tooltip": "Target max(width, height) keeping PSF sizes resolution-independent. Set to 0 for fixed pixels.",
                }),
                "highlight_expand": ("FLOAT", {
                    "default": 0.55, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "Soft inverse tone mapping above the highlight knee so bright lights form authentic optical halos and bokeh.",
                }),
                "distortion": ("FLOAT", {
                    "default": -0.12, "min": -1.0, "max": 1.0, "step": 0.02,
                    "tooltip": "Radial distortion (negative = barrel, positive = pincushion).",
                }),
                "lateral_ca": ("FLOAT", {
                    "default": 0.40, "min": -1.0, "max": 1.0, "step": 0.02,
                    "tooltip": "Smooth 5-band spectral lateral CA with cubic r^3 falloff toward corners.",
                }),
                "astigmatism": ("FLOAT", {
                    "default": 0.72, "min": -1.0, "max": 1.0, "step": 0.02,
                    "tooltip": "Seidel astigmatism (positive = tangential Helios/Petzval swirl, negative = radial corner stretch).",
                }),
                "coma": ("FLOAT", {
                    "default": 0.35, "min": -1.0, "max": 1.0, "step": 0.02,
                    "tooltip": "Radial comet-tail flare in the edges and corners of the frame.",
                }),
                "vignette": ("FLOAT", {
                    "default": 0.42, "min": 0.0, "max": 1.0, "step": 0.02,
                    "tooltip": "Natural cos^4-style optical light falloff toward corners.",
                }),
                "focus_distance": ("FLOAT", {
                    "default": 0.50, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Focus plane on the optional depth_map (1.0 = nearest foreground, 0.0 = farthest background).",
                }),
                "depth_blur": ("FLOAT", {
                    "default": 0.00, "min": 0.0, "max": 1.0, "step": 0.02,
                    "tooltip": "Soft out-of-focus blur strength driven by optional depth_map.",
                }),
                "longitudinal_ca": ("FLOAT", {
                    "default": 0.35, "min": 0.0, "max": 1.0, "step": 0.02,
                    "tooltip": "Depth-aware LoCA (purple/magenta fringing in front of focus, green behind). Active when depth_map is connected.",
                }),
                "auto_adapt": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Analyze frame 0 to avoid blowing out snow/sky, doubling vignette, over-blurring soft corners, or stacking heavy CA.",
                }),
            },
            "optional": {
                "depth_map": ("IMAGE", {
                    "tooltip": "Optional grayscale depth map (e.g., directly from Depth Anything V2) enabling longitudinal CA and soft DoF.",
                }),
                "mask": ("MASK", {
                    "tooltip": "Optional mask controlling where the lens simulation is applied.",
                }),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "analysis")
    FUNCTION = "apply_lens"
    CATEGORY = "image/postprocessing"

    @torch.no_grad()
    def apply_lens(
        self,
        image: torch.Tensor,
        lens_preset: str,
        strength: float,
        reference_resolution: int,
        highlight_expand: float,
        distortion: float,
        lateral_ca: float,
        astigmatism: float,
        coma: float,
        vignette: float,
        focus_distance: float,
        depth_blur: float,
        longitudinal_ca: float,
        auto_adapt: bool = True,
        depth_map: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ):
        cfg = LENS_PRESETS.get(lens_preset)
        if cfg is not None:
            highlight_expand = cfg["highlight_expand"]
            distortion = cfg["distortion"]
            lateral_ca = cfg["lateral_ca"]
            astigmatism = cfg["astigmatism"]
            coma = cfg["coma"]
            vignette = cfg["vignette"]

        out_dev = image.device
        dev = _get_compute_device(out_dev)
        orig_dtype = image.dtype
        b, h, w, total_c = image.shape
        has_alpha = total_c > 3

        # Always analyze frame 0 once (keeps video temporally consistent with zero breathing).
        first_srgb = image[0:1, ..., :3].to(device=dev, dtype=torch.float32).clamp(0.0, 1.0).permute(0, 3, 1, 2).contiguous()
        info = analyze_frame_for_lens(first_srgb)

        if auto_adapt:
            eff_hl_thr = info["hl_threshold"]
            eff_hl_expand = highlight_expand * info["hl_scale"]
            eff_lat_ca = lateral_ca * info["ca_scale"]
            eff_astig = astigmatism * info["psf_scale"]
            eff_coma = coma * info["psf_scale"]
            eff_vignette = vignette * info["vig_scale"]
            use_point_mask = True
            report = info["report"] + "\nMode: auto_adapt=ON"
        else:
            eff_hl_thr = 0.70
            eff_hl_expand = highlight_expand
            eff_lat_ca = lateral_ca
            eff_astig = astigmatism
            eff_coma = coma
            eff_vignette = vignette
            use_point_mask = False
            report = info["report"] + "\nMode: auto_adapt=OFF (manual)"

        has_depth = depth_map is not None and (depth_blur > 0.0 or longitudinal_ca > 0.0)
        nothing_to_do = (
            strength <= 0.0
            or (
                abs(distortion) < 1e-4
                and abs(eff_lat_ca) < 1e-4
                and abs(eff_astig) < 1e-4
                and abs(eff_coma) < 1e-4
                and eff_vignette <= 0.0
                and not has_depth
            )
        )
        eff_focus = focus_distance
        if has_depth and auto_adapt:
            d0 = depth_map[0:1].to(device=dev, dtype=torch.float32)
            if d0.ndim == 4:
                d0 = d0.mean(dim=-1, keepdim=True).permute(0, 3, 1, 2)
            else:
                d0 = d0.unsqueeze(1)
            dh, dw = d0.shape[-2:]
            _, _, r_d, _ = _build_field_coords(dh, dw, dev)
            c_vals = d0[0, 0][r_d < 0.25]
            if c_vals.numel() > 0:
                eff_focus = float(torch.median(c_vals.reshape(-1).to("cpu")).item())
            report += f"\nAuto-focus depth (r<0.25): {eff_focus:.2f}"
        if nothing_to_do:
            return (image, report)

        scale_factor = (max(h, w) / float(reference_resolution)) if reference_resolution > 0 else 1.0
        scale_factor = max(scale_factor, 0.25)

        gx, gy, r_norm, theta = _build_field_coords(h, w, dev)
        r2 = r_norm.square()
        r3 = r2 * r_norm

        do_psf = abs(eff_astig) >= 1e-4 or abs(eff_coma) >= 1e-4
        if do_psf:
            symmetric = abs(eff_coma) < 1e-4
            n_dirs = 4 if symmetric else 8
            period = math.pi if symmetric else 2.0 * math.pi
            ang_weights = _build_angular_weights(theta, n_dirs, symmetric)
            psf_kernels = [
                _build_seidel_psf_kernel(k * (period / float(n_dirs)), eff_astig, eff_coma, scale_factor, dev)
                for k in range(n_dirs)
            ]
            # Wider crisp center (r <= 0.30) keeps portrait faces and upper clothing razor sharp.
            radial_mask = ((r_norm - 0.30) / 0.70).clamp(0.0, 1.0).pow(1.7).unsqueeze(0).unsqueeze(0)
        else:
            ang_weights = None
            psf_kernels = None
            radial_mask = None

        vig_map = (1.0 / (1.0 + eff_vignette * 0.9 * r2)).square().unsqueeze(0).unsqueeze(0) if eff_vignette > 0.0 else None

        chunk_size = _select_chunk_size(h, w)
        out_chunks = []

        for start in range(0, b, chunk_size):
            end = min(start + chunk_size, b)
            cur_b = end - start

            chunk = image[start:end]
            rgb_srgb = chunk[..., :3].to(device=dev, dtype=torch.float32).clamp(0.0, 1.0).permute(0, 3, 1, 2).contiguous()
            extra_channels = chunk[..., 3:] if has_alpha else None

            work = _srgb_to_linear(rgb_srgb)
            work = _expand_highlights(work, eff_hl_expand, threshold=eff_hl_thr, use_point_mask=use_point_mask)

            if abs(distortion) >= 1e-4:
                work = _apply_radial_distortion(work, gx, gy, r2, distortion)

            if abs(eff_lat_ca) >= 1e-4:
                work = _apply_spectral_lateral_ca(work, gx, gy, r3, eff_lat_ca)

            if do_psf:
                aberrated = torch.zeros_like(work)
                for (kernel, pad), aw in zip(psf_kernels, ang_weights):
                    aberrated.add_(_convolve_with_kernel(work, kernel, pad) * aw)
                work = work + radial_mask * (aberrated - work)

            if has_depth:
                indices = torch.arange(start, end, device=depth_map.device) % depth_map.shape[0]
                d_chunk = depth_map[indices].to(device=dev, dtype=torch.float32)
                if d_chunk.ndim == 4:
                    d_chunk = d_chunk.mean(dim=-1, keepdim=True).permute(0, 3, 1, 2)
                else:
                    d_chunk = d_chunk.unsqueeze(1)
                if d_chunk.shape[-2:] != (h, w):
                    d_chunk = F.interpolate(d_chunk, size=(h, w), mode="bilinear", align_corners=False)
                work = _apply_depth_loca_and_dof(
                    work,
                    d_chunk.clamp(0.0, 1.0),
                    focus_distance=eff_focus,
                    depth_blur=depth_blur,
                    longitudinal_ca=longitudinal_ca,
                    scale_factor=scale_factor,
                )

            if vig_map is not None:
                work = work * vig_map

            if eff_hl_expand > 0.0:
                work = _compress_highlights(work, threshold=eff_hl_thr)
            else:
                work = work.clamp(0.0, 1.0)

            out_srgb = _linear_to_srgb(work).clamp(0.0, 1.0)

            blend = torch.full((cur_b, 1, h, w), float(strength), dtype=torch.float32, device=dev)
            if mask is not None:
                if mask.ndim == 2:
                    m_chunk = mask.unsqueeze(0).expand(cur_b, -1, -1)
                else:
                    indices = torch.arange(start, end, device=mask.device) % mask.shape[0]
                    m_chunk = mask[indices]
                m_chunk = m_chunk.to(device=dev, dtype=torch.float32).unsqueeze(1)
                if m_chunk.shape[-2:] != (h, w):
                    m_chunk = F.interpolate(m_chunk, size=(h, w), mode="bilinear", align_corners=False)
                blend.mul_(m_chunk.clamp(0.0, 1.0))

            final_srgb = (rgb_srgb + blend * (out_srgb - rgb_srgb)).clamp(0.0, 1.0)
            out_rgb = final_srgb.permute(0, 2, 3, 1).to(device=out_dev)

            if extra_channels is not None:
                out_chunk = torch.cat([out_rgb, extra_channels.to(torch.float32)], dim=-1)
            else:
                out_chunk = out_rgb

            out_chunks.append(out_chunk.to(dtype=orig_dtype))

        return (torch.cat(out_chunks, dim=0), report)


class LensFrameAnalyzer:
    """Visual diagnostic node showing point lights vs broad bright surfaces and optical field zones."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
            }
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("heatmap", "analysis")
    FUNCTION = "analyze"
    CATEGORY = "image/postprocessing"

    @torch.no_grad()
    def analyze(self, image: torch.Tensor):
        out_dev = image.device
        dev = _get_compute_device(out_dev)
        orig_dtype = image.dtype

        first_srgb = image[0:1, ..., :3].to(device=dev, dtype=torch.float32).clamp(0.0, 1.0).permute(0, 3, 1, 2).contiguous()
        info = analyze_frame_for_lens(first_srgb)

        _, c, h, w = first_srgb.shape
        first_lin = _srgb_to_linear(first_srgb)
        if c >= 3:
            y_lin = 0.2126729 * first_lin[:, 0:1] + 0.7151522 * first_lin[:, 1:2] + 0.0721750 * first_lin[:, 2:3]
            y_srgb = 0.2126 * first_srgb[:, 0:1] + 0.7152 * first_srgb[:, 1:2] + 0.0722 * first_srgb[:, 2:3]
        else:
            y_lin = first_lin[:, 0:1]
            y_srgb = first_srgb[:, 0:1]

        thr = info["hl_threshold"]
        excess = ((y_lin - thr) / max(1.0 - thr, 1e-4)).clamp(0.0, 1.0)
        pm = _compute_point_light_mask(y_lin)
        # Orange/yellow = point lights receiving full highlight expansion; blue = broad bright areas protected.
        point_glow = (excess * ((pm - 0.15) / 0.85).clamp(0.0, 1.0)).clamp(0.0, 1.0)
        broad_bright = ((y_srgb - 0.80) / 0.20).clamp(0.0, 1.0) * (1.0 - point_glow)

        _, _, r_norm, _ = _build_field_coords(h, w, dev)
        ring_inner = ((r_norm - 0.30).abs() < 0.004).float().unsqueeze(0).unsqueeze(0)
        ring_outer = ((r_norm - 0.68).abs() < 0.004).float().unsqueeze(0).unsqueeze(0)

        base = y_srgb * 0.45
        out_r = (base + point_glow * 1.0 + ring_outer * 0.85).clamp(0.0, 1.0)
        out_g = (base + point_glow * 0.7 + ring_inner * 0.90).clamp(0.0, 1.0)
        out_b = (base + broad_bright * 0.85).clamp(0.0, 1.0)
        heatmap = torch.cat([out_r, out_g, out_b], dim=1).permute(0, 2, 3, 1).to(device=out_dev, dtype=orig_dtype)

        return (heatmap, info["report"])


try:
    from aiohttp import web
    from server import PromptServer

    if getattr(PromptServer, "instance", None) is not None:
        @PromptServer.instance.routes.get("/crystallographic_grain/lens_presets")
        async def get_lens_presets(_request):
            return web.json_response(LENS_PRESETS)
except Exception:
    pass


NODE_CLASS_MAPPINGS = {
    "OpticalLensPSF": OpticalLensPSF,
    "LensFrameAnalyzer": LensFrameAnalyzer,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "OpticalLensPSF": "Optical Lens Simulation (PSF)",
    "LensFrameAnalyzer": "Lens Frame Analyzer",
}