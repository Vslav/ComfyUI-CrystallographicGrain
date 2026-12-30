import math
import torch
import torch.nn.functional as F

MAX_KERNEL_RADIUS = 32
SUBPIXEL_SAMPLES = 4

# Peak of y^0.75 * (1 - y)^1.05 at y = 0.75 / 1.80 ~= 0.417.
_TONAL_EXP_LOW = 0.75
_TONAL_EXP_HIGH = 1.05
_TONAL_PEAK_Y = _TONAL_EXP_LOW / (_TONAL_EXP_LOW + _TONAL_EXP_HIGH)
_TONAL_PEAK_VAL = (_TONAL_PEAK_Y ** _TONAL_EXP_LOW) * ((1.0 - _TONAL_PEAK_Y) ** _TONAL_EXP_HIGH)

PRESETS = {
    "Custom": None,
    "35mm Fine (ISO 100)": {
        "filling": 0.35,
        "grain_size": 0.9,
        "layers": 75,
        "size_variability": 0.20,
        "channel_correlation": 0.90,
        "grain_colorfulness": 0.20,
        "softness": 0.30,
    },
    "35mm Color Neg (Portra style)": {
        "filling": 0.32,
        "grain_size": 1.3,
        "layers": 60,
        "size_variability": 0.30,
        "channel_correlation": 0.82,
        "grain_colorfulness": 0.35,
        "softness": 0.35,
    },
    "35mm Classic (ISO 400)": {
        "filling": 0.30,
        "grain_size": 1.5,
        "layers": 50,
        "size_variability": 0.35,
        "channel_correlation": 0.80,
        "grain_colorfulness": 0.35,
        "softness": 0.35,
    },
    "35mm B&W (Tri-X style)": {
        "filling": 0.25,
        "grain_size": 1.8,
        "layers": 40,
        "size_variability": 0.55,
        "channel_correlation": 1.00,
        "grain_colorfulness": 0.00,
        "softness": 0.30,
    },
    "35mm Pushed (ISO 1600)": {
        "filling": 0.25,
        "grain_size": 2.4,
        "layers": 35,
        "size_variability": 0.45,
        "channel_correlation": 0.78,
        "grain_colorfulness": 0.40,
        "softness": 0.40,
    },
    "16mm Cinema": {
        "filling": 0.25,
        "grain_size": 2.8,
        "layers": 35,
        "size_variability": 0.45,
        "channel_correlation": 0.78,
        "grain_colorfulness": 0.40,
        "softness": 0.45,
    },
    "Super 8 / Vintage": {
        "filling": 0.22,
        "grain_size": 4.2,
        "layers": 28,
        "size_variability": 0.65,
        "channel_correlation": 0.70,
        "grain_colorfulness": 0.50,
        "softness": 0.50,
    },
}

PRESET_NAMES = list(PRESETS.keys())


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
    """Pick a VRAM-safe frame chunk size based on per-frame pixel count."""
    pixels = height * width
    if pixels > 4_000_000:
        return 1
    if pixels > 1_500_000:
        return 2
    if pixels > 500_000:
        return 4
    return 8


def build_antialiased_polygon(radius: float, sides: float, angle: float) -> tuple[torch.Tensor, float]:
    """Build a sub-pixel anti-aliased regular n-gon kernel on CPU.

    Returns the normalized coverage kernel and its analytic area in square pixels.
    """
    analytic_area = 0.5 * sides * (radius ** 2) * math.sin(2.0 * math.pi / sides)
    if analytic_area < 1e-6:
        analytic_area = math.pi * (radius ** 2)

    half_dim = min(max(int(math.ceil(radius + 0.5)), 0), MAX_KERNEL_RADIUS)

    if half_dim == 0 and radius < 0.25:
        return torch.tensor([[analytic_area]], dtype=torch.float32), analytic_area

    offsets = (torch.arange(SUBPIXEL_SAMPLES, dtype=torch.float32) + 0.5) / SUBPIXEL_SAMPLES - 0.5
    base_coords = torch.arange(-half_dim, half_dim + 1, dtype=torch.float32)

    grid_y, grid_x = torch.meshgrid(base_coords, base_coords, indexing="ij")
    sub_y = grid_y.unsqueeze(-1).unsqueeze(-1) + offsets.view(1, 1, SUBPIXEL_SAMPLES, 1)
    sub_x = grid_x.unsqueeze(-1).unsqueeze(-1) + offsets.view(1, 1, 1, SUBPIXEL_SAMPLES)

    dist = torch.hypot(sub_x, sub_y)
    theta = torch.atan2(sub_y, sub_x)

    safe_radius = max(radius, 1e-5)
    cos_wave = torch.cos(sides * (theta + angle)).clamp(-1.0, 1.0)
    env = safe_radius * math.cos(math.pi / sides) / torch.cos(
        (2.0 * torch.asin(cos_wave) + math.pi) / (2.0 * sides)
    )

    coverage = (dist <= env).to(torch.float32).mean(dim=(-2, -1))
    cov_sum = float(coverage.sum().item())

    if cov_sum > 1e-6:
        coverage.mul_(analytic_area / cov_sum)
    else:
        coverage = torch.tensor([[analytic_area]], dtype=torch.float32)

    return coverage, analytic_area


def sample_crystal(mean_px: float, sigma_log: float, gen: torch.Generator) -> tuple[torch.Tensor, float]:
    """Sample a random polygonal crystal footprint using a log-normal size distribution."""
    sides = float(torch.clamp(torch.normal(6.0, 1.5, size=(1,), generator=gen), 3.0, 10.0).item())
    angle = float(torch.rand(1, generator=gen).item() * 2.0 * math.pi)
    log_mean = math.log(max(mean_px, 0.05))
    scale_var = math.exp(float(torch.normal(log_mean, sigma_log, size=(1,), generator=gen).item()))
    max_diam = min(3.0 * max(mean_px, 0.5), float(MAX_KERNEL_RADIUS * 2))
    scaled_diam = min(max(scale_var, 0.05), max_diam)
    radius = scaled_diam * 0.5
    return build_antialiased_polygon(radius, sides, angle)


def apply_separable_gaussian(tensor: torch.Tensor, sigma: float) -> torch.Tensor:
    """Apply a fast separable 2D Gaussian blur to simulate optical emulsion diffusion."""
    if sigma < 0.15:
        return tensor

    radius = min(max(int(math.ceil(sigma * 3.0)), 1), 9)
    coords = torch.arange(-radius, radius + 1, dtype=torch.float32, device=tensor.device)
    kernel_1d = torch.exp(-0.5 * (coords / sigma) ** 2)
    kernel_1d = kernel_1d / kernel_1d.sum()

    _, c, h, w = tensor.shape
    pad_mode_x = "reflect" if radius < w else "replicate"
    pad_mode_y = "reflect" if radius < h else "replicate"

    wx = kernel_1d.view(1, 1, 1, -1).repeat(c, 1, 1, 1)
    wy = kernel_1d.view(1, 1, -1, 1).repeat(c, 1, 1, 1)

    out = F.pad(tensor, (radius, radius, 0, 0), mode=pad_mode_x)
    out = F.conv2d(out, wx, groups=c)
    out = F.pad(out, (0, 0, radius, radius), mode=pad_mode_y)
    out = F.conv2d(out, wy, groups=c)
    return out


class CrystallographicFilmGrain:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "preset": (PRESET_NAMES, {
                    "default": "35mm Color Neg (Portra style)",
                    "tooltip": "Select a film stock preset, or choose 'Custom' to use the manual emulsion sliders below. Strength, reference_resolution, gamma, seed, and mask always apply.",
                }),
                "strength": ("FLOAT", {
                    "default": 1.00, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Blend strength between the original image and the grained result.",
                }),
                "reference_resolution": ("INT", {
                    "default": 2048, "min": 0, "max": 8192, "step": 64,
                    "tooltip": "Target max(width, height) used to keep grain scale resolution-independent. Set to 0 for fixed pixel size.",
                }),
                "filling": ("FLOAT", {
                    "default": 0.32, "min": 0.05, "max": 0.85, "step": 0.01,
                    "tooltip": "Fraction of each emulsion layer surface covered by silver halide crystals (Custom preset only).",
                }),
                "grain_size": ("FLOAT", {
                    "default": 1.3, "min": 0.5, "max": 64.0, "step": 0.1,
                    "tooltip": "Mean crystal diameter in pixels at reference_resolution (Custom preset only).",
                }),
                "layers": ("INT", {
                    "default": 60, "min": 5, "max": 120, "step": 1,
                    "tooltip": "Number of stacked emulsion layers simulated sequentially (Custom preset only).",
                }),
                "size_variability": ("FLOAT", {
                    "default": 0.30, "min": 0.05, "max": 2.0, "step": 0.05,
                    "tooltip": "Log-normal standard deviation of crystal sizes (Custom preset only).",
                }),
                "channel_correlation": ("FLOAT", {
                    "default": 0.82, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Inter-channel correlation of crystal germs (1.0 = identical layout across RGB, 0.0 = independent).",
                }),
                "grain_colorfulness": ("FLOAT", {
                    "default": 0.35, "min": 0.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Chroma saturation of the grain residual: 0.0 = pure luminance grain, 1.0 = full color grain (Custom preset only).",
                }),
                "softness": ("FLOAT", {
                    "default": 0.35, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "Optical emulsion diffusion applied only to the grain residual without blurring the image (Custom preset only).",
                }),
                "gamma": ("FLOAT", {
                    "default": 2.4, "min": 1.0, "max": 3.0, "step": 0.1,
                    "tooltip": "Working gamma used to linearize the image before simulation and re-encode after (2.4 for sRGB).",
                }),
                "seed": ("INT", {
                    "default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF,
                    "tooltip": "Random seed for deterministic crystal generation.",
                }),
            },
            "optional": {
                "mask": ("MASK", {
                    "tooltip": "Optional mask controlling where grain is applied (white = full strength, black = original image).",
                }),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "apply_grain"
    CATEGORY = "image/postprocessing"

    @torch.no_grad()
    def apply_grain(
        self,
        image: torch.Tensor,
        preset: str,
        strength: float,
        reference_resolution: int,
        filling: float,
        grain_size: float,
        layers: int,
        size_variability: float,
        channel_correlation: float,
        grain_colorfulness: float,
        softness: float,
        gamma: float,
        seed: int,
        mask: torch.Tensor | None = None,
    ):
        cfg = PRESETS.get(preset)
        if cfg is not None:
            filling = cfg["filling"]
            grain_size = cfg["grain_size"]
            layers = cfg["layers"]
            size_variability = cfg["size_variability"]
            channel_correlation = cfg["channel_correlation"]
            grain_colorfulness = cfg["grain_colorfulness"]
            softness = cfg["softness"]

        if strength <= 0.0 or layers <= 0:
            return (image,)

        out_dev = image.device
        dev = _get_compute_device(out_dev)
        orig_dtype = image.dtype
        b, h, w, total_c = image.shape
        has_alpha = total_c > 3
        c = 3 if has_alpha else total_c

        # Scale physical crystal size relative to the reference resolution.
        scale_factor = (max(h, w) / float(reference_resolution)) if reference_resolution > 0 else 1.0
        effective_grain_size = grain_size * scale_factor

        # Mask to signed 63-bit range to avoid OverflowError on Windows builds.
        safe_seed = int(seed) & 0x7FFFFFFFFFFFFFFF
        cpu_gen = torch.Generator(device="cpu").manual_seed(safe_seed)

        # Pre-sample crystal footprints and grouped conv weights once for all chunks.
        crystals = []
        for _ in range(layers):
            crystal_cpu, area = sample_crystal(effective_grain_size, size_variability, cpu_gen)
            pad = crystal_cpu.shape[0] // 2
            if pad > 0:
                weight = crystal_cpu.view(1, 1, crystal_cpu.shape[0], crystal_cpu.shape[1]).repeat(c, 1, 1, 1).to(device=dev).contiguous()
                crystals.append((weight, pad, area, None))
            else:
                crystals.append((None, 0, area, float(crystal_cpu[0, 0].item())))

        # PyTorch MPS backends may lack torch.poisson; fall back to CPU RNG when needed.
        rng_dev = torch.device("cpu") if dev.type == "mps" else dev
        rand_gen = torch.Generator(device=rng_dev)

        # Scale-invariant Boolean germ mass: Lambda = -ln(1 - f).
        germ_mass = -math.log(max(1.0 - filling, 1e-5))
        corr = float(max(min(channel_correlation, 1.0), 0.0)) if c > 1 else 1.0
        use_shared = corr > 0.0
        use_indep = c > 1 and corr < 1.0

        luma_weights = torch.tensor([0.2126, 0.7152, 0.0722], dtype=torch.float32, device=dev).view(1, 3, 1, 1)
        soft_sigma = min(softness * 1.8 * scale_factor, 3.0) if softness > 0.0 else 0.0

        chunk_size = _select_chunk_size(h, w)
        out_chunks = []

        # Process frames in small chunks so peak VRAM stays flat even on long video clips.
        for start in range(0, b, chunk_size):
            end = min(start + chunk_size, b)
            cur_b = end - start

            chunk_seed = (safe_seed + start * 1000003) & 0x7FFFFFFFFFFFFFFF
            rand_gen.manual_seed(chunk_seed)

            chunk = image[start:end]
            rgb = chunk[..., :3] if has_alpha else chunk
            extra_channels = chunk[..., 3:] if has_alpha else None

            # Transfer only the active chunk to GPU and compute in float32 linear space.
            linear_img = rgb.to(device=dev, dtype=torch.float32).clamp(0.0, 1.0).pow(gamma).permute(0, 3, 1, 2).contiguous()
            accum = torch.zeros_like(linear_img)

            rate_shared = torch.empty((cur_b, 1, h, w), dtype=torch.float32, device=rng_dev) if use_shared else None
            rate_indep = torch.empty((cur_b, c, h, w), dtype=torch.float32, device=rng_dev) if use_indep else None

            for weight, pad, area, scalar_w in crystals:
                lambda_k = germ_mass / max(area, 1e-6)

                # Exact Poisson thinning: S ~ Poisson(rho * lambda), I_c ~ Poisson((1 - rho) * lambda)
                # gives exact marginal Poisson(lambda) and exact inter-channel correlation rho.
                if use_shared:
                    rate_shared.fill_(lambda_k * corr)
                    shared_counts = torch.poisson(rate_shared, generator=rand_gen)
                    if use_indep:
                        rate_indep.fill_(lambda_k * (1.0 - corr))
                        counts = shared_counts + torch.poisson(rate_indep, generator=rand_gen)
                    else:
                        counts = shared_counts.expand(cur_b, c, h, w)
                else:
                    rate_indep.fill_(lambda_k)
                    counts = torch.poisson(rate_indep, generator=rand_gen)

                if rng_dev != dev:
                    counts = counts.to(device=dev)

                # Scaling by 1/layers cancels out identically in exposure compensation below.
                seeds = counts * linear_img

                if pad > 0:
                    pad_mode = "reflect" if (pad < h and pad < w) else "replicate"
                    padded = F.pad(seeds, (pad, pad, pad, pad), mode=pad_mode)
                    grown = F.conv2d(padded, weight, groups=c)
                else:
                    grown = seeds * scalar_w

                accum.add_(torch.minimum(grown, linear_img))

            # Per-frame exposure compensation.
            mean_in = linear_img.mean(dim=(1, 2, 3), keepdim=True)
            mean_out = accum.mean(dim=(1, 2, 3), keepdim=True).clamp(min=1e-6)
            grainy = (accum * (mean_in / mean_out)).clamp(0.0, 1.0)

            # Perceptual tonal weighting protecting deep shadows and highlights.
            luma_lin = (linear_img * luma_weights).sum(dim=1, keepdim=True) if c == 3 else linear_img
            y_perc = luma_lin.clamp(0.0, 1.0).pow(1.0 / gamma)
            tonal_weight = (
                y_perc.pow(_TONAL_EXP_LOW) * (1.0 - y_perc).pow(_TONAL_EXP_HIGH) / _TONAL_PEAK_VAL
            ).clamp(0.0, 1.0)

            delta = (grainy - linear_img) * tonal_weight

            if c == 3 and grain_colorfulness < 1.0:
                delta_luma = (delta * luma_weights).sum(dim=1, keepdim=True)
                delta = delta_luma + grain_colorfulness * (delta - delta_luma)

            if soft_sigma > 0.0:
                delta = apply_separable_gaussian(delta, soft_sigma)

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

            final_linear = (linear_img + blend * delta).clamp(0.0, 1.0)
            out_rgb = final_linear.pow(1.0 / gamma).permute(0, 2, 3, 1).to(device=out_dev)

            if extra_channels is not None:
                out_chunk = torch.cat([out_rgb, extra_channels.to(torch.float32)], dim=-1)
            else:
                out_chunk = out_rgb

            out_chunks.append(out_chunk.to(dtype=orig_dtype))

        return (torch.cat(out_chunks, dim=0),)


# Expose presets to the frontend extension so values have a single source of truth.
try:
    from aiohttp import web
    from server import PromptServer

    if getattr(PromptServer, "instance", None) is not None:
        @PromptServer.instance.routes.get("/crystallographic_grain/presets")
        async def get_crystallographic_grain_presets(_request):
            return web.json_response(PRESETS)
except Exception:
    pass


NODE_CLASS_MAPPINGS = {
    "CrystallographicFilmGrain": CrystallographicFilmGrain,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "CrystallographicFilmGrain": "Crystallographic Film Grain",
}