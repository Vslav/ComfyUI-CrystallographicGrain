import math
import torch
import torch.nn.functional as F


def build_polygon_mask(kernel_dim: int, sides: float, angle: float, dev: torch.device) -> torch.Tensor:
    eps = 1.0 / kernel_dim
    half = max((kernel_dim - 1) / 2.0, 1.0)
    coords = torch.arange(kernel_dim, dtype=torch.float32, device=dev) / half - 1.0
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    dist = torch.hypot(xx, yy)
    theta = torch.atan2(yy, xx)
    env = math.cos(math.pi / sides) / torch.cos(
        (2.0 * torch.asin(torch.cos(sides * (theta + angle))) + math.pi) / (2.0 * sides)
    )
    return (env >= dist - eps).to(torch.float32)


def sample_crystal(mean_px: int, sigma_log: float, gen: torch.Generator, dev: torch.device) -> torch.Tensor:
    for _ in range(10):
        sides = float(torch.clamp(torch.normal(6.0, 1.5, size=(1,), generator=gen), 3.0, 10.0).item())
        angle = float(torch.rand(1, generator=gen).item() * 2.0 * math.pi)
        scale_var = math.exp(float(torch.normal(math.log(mean_px), sigma_log, size=(1,), generator=gen).item()))
        dim = int(min(max(scale_var, 1.0), 3.0 * mean_px))
        if dim % 2 == 0:
            dim += 1
        mask = build_polygon_mask(dim, sides, angle, dev)
        if mask.sum().item() > 0:
            return mask
    return torch.ones((1, 1), dtype=torch.float32, device=dev)


class CrystallographicFilmGrain:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "filling": ("FLOAT", {"default": 0.25, "min": 0.05, "max": 0.90, "step": 0.01}),
                "grain_size": ("INT", {"default": 5, "min": 1, "max": 31, "step": 2}),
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
        grain_size: int,
        layers: int,
        size_variability: float,
        channel_correlation: float,
        gamma: float,
        seed: int,
    ):
        dev = image.device
        # Переводимо у лінійний простір і формат (B, C, H, W)
        linear_img = torch.clamp(image, 0.0, 1.0).pow(gamma).permute(0, 3, 1, 2)
        b, c, h, w = linear_img.shape

        cpu_gen = torch.Generator(device="cpu").manual_seed(seed)
        gpu_gen = torch.Generator(device=dev).manual_seed(seed)

        accum = torch.zeros_like(linear_img)
        per_layer_cap = linear_img / float(layers)

        for _ in range(layers):
            crystal = sample_crystal(grain_size, size_variability, cpu_gen, dev)
            area = crystal.sum().item()
            seed_prob = 1.0 - (1.0 - filling) ** (1.0 / area)

            layer_budget = torch.clamp(per_layer_cap, min=torch.zeros_like(linear_img), max=(linear_img - accum))

            # Ймовірність P(Z < erfinv(2s-1)*sqrt(2)) еквівалентна P(U < s) для U ~ Uniform(0, 1)
            shared_u = torch.rand((b, 1, h, w), generator=gpu_gen, device=dev)
            if c > 1 and channel_correlation < 1.0:
                indep_u = torch.rand((b, c, h, w), generator=gpu_gen, device=dev)
                mix_mask = torch.rand((b, 1, h, w), generator=gpu_gen, device=dev) < channel_correlation
                u_field = torch.where(mix_mask, shared_u, indep_u)
            else:
                u_field = shared_u.expand(b, c, h, w)

            seeds = torch.where(u_field < seed_prob, layer_budget, torch.zeros_like(layer_budget))

            pad = crystal.shape[0] // 2
            padded = F.pad(seeds, (pad, pad, pad, pad), mode="reflect")
            weight = crystal.view(1, 1, crystal.shape[0], crystal.shape[1]).repeat(c, 1, 1, 1)
            grown = F.conv2d(padded, weight, groups=c)

            # Обмежуємо насичення кристала при перекритті
            grown = torch.minimum(grown, layer_budget)
            accum += grown

        # Компенсація експозиції для кожного зображення в батчі
        mean_in = linear_img.mean(dim=(1, 2, 3), keepdim=True)
        mean_out = accum.mean(dim=(1, 2, 3), keepdim=True).clamp(min=1e-6)
        grainy = torch.clamp(accum * (mean_in / mean_out), 0.0, 1.0)

        # Захист світлих ділянок (модель друку)
        alpha_mask = 1.0 - linear_img
        final_linear = torch.clamp(alpha_mask * grainy + (1.0 - alpha_mask) * linear_img, 0.0, 1.0)

        # Повертаємо гамма-корекцію та формат (B, H, W, C)
        out_srgb = final_linear.pow(1.0 / gamma).permute(0, 2, 3, 1)
        return (out_srgb,)


NODE_CLASS_MAPPINGS = {
    "CrystallographicFilmGrain": CrystallographicFilmGrain,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "CrystallographicFilmGrain": "Crystallographic Film Grain",
}
