import math
import torch
import torch.nn.functional as F

def build_antialiased_polygon(radius: float, sides: float, angle: float, dev: torch.device) -> tuple[torch.Tensor, float]:
    # Analytical Area of a Regular n-gon
    analytic_area = 0.5 * sides * (radius ** 2) * math.sin(2.0 * math.pi / sides)
    if analytic_area < 1e-6:
        analytic_area = math.pi * (radius ** 2)

    half_dim = max(int(math.ceil(radius + 0.5)), 0)
    kernel_dim = 2 * half_dim + 1

    # 4x4 subpixel grid for precise edge anti-aliasing and subpixel-level rendering
    sub = 4
    offsets = (torch.arange(sub, dtype=torch.float32, device=dev) + 0.5) / sub - 0.5
    base_coords = torch.arange(-half_dim, half_dim + 1, dtype=torch.float32, device=dev)

    grid_y, grid_x = torch.meshgrid(base_coords, base_coords, indexing="ij")
    sub_y = grid_y.unsqueeze(-1).unsqueeze(-1) + offsets.view(1, 1, sub, 1)
    sub_x = grid_x.unsqueeze(-1).unsqueeze(-1) + offsets.view(1, 1, 1, sub)

    dist = torch.hypot(sub_x, sub_y)
    theta = torch.atan2(sub_y, sub_x)

    safe_radius = max(radius, 1e-5)
    env = safe_radius * math.cos(math.pi / sides) / torch.cos(
        (2.0 * torch.asin(torch.cos(sides * (theta + angle))) + math.pi) / (2.0 * sides)
    )

    coverage = (dist <= env).to(torch.float32).mean(dim=(-2, -1))
    cov_sum = coverage.sum().item()

    if cov_sum > 1e-6:
        # We normalize the weights to match the exact analytical area of the polygon.
        coverage = coverage * (analytic_area / cov_sum)
    else:
        coverage = torch.zeros((1, 1), dtype=torch.float32, device=dev)
        coverage[0, 0] = analytic_area

    return coverage, analytic_area

def sample_crystal(mean_px: float, sigma_log: float, gen: torch.Generator, dev: torch.device) -> tuple[torch.Tensor, float]:
    sides = float(torch.clamp(torch.normal(6.0, 1.5, size=(1,), generator=gen), 3.0, 10.0).item())
    angle = float(torch.rand(1, generator=gen).item() * 2.0 * math.pi)
    scale_var = math.exp(float(torch.normal(math.log(max(mean_px, 0.05)), sigma_log, size=(1,), generator=gen).item()))
    scaled_diam = min(max(scale_var, 0.05), 3.0 * max(mean_px, 0.5))
    radius = scaled_diam * 0.5
    return build_antialiased_polygon(radius, sides, angle, dev)

class CrystallographicFilmGrain:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "filling": ("FLOAT", {"default": 0.25, "min": 0.05, "max": 0.85, "step": 0.01}),
                "grain_size": ("FLOAT", {"default": 5.0, "min": 0.5, "max": 64.0, "step": 0.1}),
                "reference_resolution": ("INT", {"default": 1024, "min": 0, "max": 8192, "step": 64}),
                "layers": ("INT", {"default": 30, "min": 5, "max": 120, "step": 1}),
                "size_variability": ("FLOAT", {"default": 0.25, "min": 0.05, "max": 2.0, "step": 0.05}),
                "channel_correlation": ("FLOAT", {"default": 0.67, "min": 0.0, "max": 1.0, "step": 0.01}),
                "gamma": ("FLOAT", {"default": 2.4, "min": 1.0, "max": 3.0, "step": 0.1}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "apply_grain"
    CATEGORY = "image/postprocessing"

    def apply_grain(
        self,
        image: torch.Tensor,
        filling: float,
        grain_size: float,
        reference_resolution: int,
        layers: int,
        size_variability: float,
        channel_correlation: float,
        gamma: float,
        seed: int,
    ):
        dev = image.device
        linear_img = torch.clamp(image, 0.0, 1.0).pow(gamma).permute(0, 3, 1, 2)
        b, c, h, w = linear_img.shape

        # Scaling the physical grain size relative to a reference resolution
        if reference_resolution > 0:
            scale_factor = max(h, w) / float(reference_resolution)
        else:
            scale_factor = 1.0

        effective_grain_size = grain_size * scale_factor

        cpu_gen = torch.Generator(device="cpu").manual_seed(seed)
        gpu_gen = torch.Generator(device=dev).manual_seed(seed)

        accum = torch.zeros_like(linear_img)
        per_layer_cap = linear_img / float(layers)

        # The mass of the seeds Lambda = -ln(1 - f) is scale-invariant.
        germ_mass = -math.log(max(1.0 - filling, 1e-5))

        for _ in range(layers):
            crystal, area = sample_crystal(effective_grain_size, size_variability, cpu_gen, dev)
            # Poisson intensity per grid pixel
            lambda_k = germ_mass / max(area, 1e-6)

            layer_budget = torch.clamp(per_layer_cap, min=torch.zeros_like(linear_img), max=(linear_img - accum))

            # Generation of the number of crystals in a pixel according to a Poisson distribution
            rate_shared = torch.full((b, 1, h, w), lambda_k, dtype=torch.float32, device=dev)
            shared_counts = torch.poisson(rate_shared, generator=gpu_gen)

            if c > 1 and channel_correlation < 1.0:
                rate_indep = torch.full((b, c, h, w), lambda_k, dtype=torch.float32, device=dev)
                indep_counts = torch.poisson(rate_indep, generator=gpu_gen)
                mix_mask = torch.rand((b, 1, h, w), generator=gpu_gen, device=dev) < channel_correlation
                counts = torch.where(mix_mask, shared_counts, indep_counts)
            else:
                counts = shared_counts.expand(b, c, h, w)

            seeds = counts * layer_budget

            pad = crystal.shape[0] // 2
            if pad > 0:
                padded = F.pad(seeds, (pad, pad, pad, pad), mode="reflect")
                weight = crystal.view(1, 1, crystal.shape[0], crystal.shape[1]).repeat(c, 1, 1, 1)
                grown = F.conv2d(padded, weight, groups=c)
            else:
                grown = seeds * crystal[0, 0]

            grown = torch.minimum(grown, layer_budget)
            accum += grown

        # Exposure compensation for each image in the batch
        mean_in = linear_img.mean(dim=(1, 2, 3), keepdim=True)
        mean_out = accum.mean(dim=(1, 2, 3), keepdim=True).clamp(min=1e-6)
        grainy = torch.clamp(accum * (mean_in / mean_out), 0.0, 1.0)

        # Protection of light areas (print model)
        alpha_mask = 1.0 - linear_img
        final_linear = torch.clamp(alpha_mask * grainy + (1.0 - alpha_mask) * linear_img, 0.0, 1.0)

        out_srgb = final_linear.pow(1.0 / gamma).permute(0, 2, 3, 1)
        return (out_srgb,)

NODE_CLASS_MAPPINGS = {
    "CrystallographicFilmGrain": CrystallographicFilmGrain,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "CrystallographicFilmGrain": "Crystallographic Film Grain",
}
