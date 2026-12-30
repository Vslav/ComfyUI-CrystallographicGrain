import math
import torch
import torch.nn.functional as F

# Rec.709 luma/chroma transform constants (exact invertible round-trip).
_KR = 0.2126
_KG = 0.7152
_KB = 0.0722
_CB_DIV = 2.0 * (1.0 - _KB)  # 1.8556
_CR_DIV = 2.0 * (1.0 - _KR)  # 1.5748


class FilmPreClean:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "chroma_denoise": ("FLOAT", {
                    "default": 0.50, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "Luminance-guided bilateral smoothing for Cb/Cr color channels. Removes AI/ISO chroma speckle without color bleeding.",
                }),
                "luma_denoise": ("FLOAT", {
                    "default": 0.25, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "Gentle edge-preserving smoothing for luminance micro-noise on smooth gradients.",
                }),
                "edge_protect": ("FLOAT", {
                    "default": 0.70, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "Higher values strictly preserve fine edges, pores, eyelashes, and hair strands.",
                }),
                "radius": ("INT", {
                    "default": 2, "min": 1, "max": 4, "step": 1,
                    "tooltip": "Filter window radius in pixels (1 = 3x3 for pixel noise, 2 = 5x5 default).",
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

    def clean(
        self,
        image: torch.Tensor,
        chroma_denoise: float,
        luma_denoise: float,
        edge_protect: float,
        radius: int,
        mask: torch.Tensor | None = None,
    ):
        do_luma = luma_denoise > 0.0
        do_chroma = chroma_denoise > 0.0 and image.shape[-1] >= 3

        if not do_luma and not do_chroma:
            return (image,)

        dev = image.device
        orig_dtype = image.dtype

        if image.shape[-1] > 3:
            rgb = image[..., :3]
            extra_channels = image[..., 3:]
        else:
            rgb = image
            extra_channels = None

        # Work in perceptual sRGB [0, 1] float32 so noise thresholds remain balanced across tones.
        x = rgb.to(torch.float32).clamp(0.0, 1.0).permute(0, 3, 1, 2).contiguous()
        b, c, h, w = x.shape

        is_color = c == 3
        if is_color:
            r, g, b_ch = x[:, 0:1], x[:, 1:2], x[:, 2:3]
            y = _KR * r + _KG * g + _KB * b_ch
            cb = (b_ch - y) / _CB_DIV
            cr = (r - y) / _CR_DIV
        else:
            y = x
            cb = None
            cr = None
            do_chroma = False

        radius = int(max(min(radius, 4), 1))
        spatial_sigma = max(radius * 0.75, 0.5)
        inv_spatial2 = 1.0 / (spatial_sigma * spatial_sigma)

        # Range sigmas in sRGB [0, 1]; chroma allows a slightly wider luminance guide while preserving sharp borders.
        sigma_luma = max(0.08 * (1.0 - 0.85 * edge_protect), 0.004)
        sigma_chroma = sigma_luma * 2.0
        inv_luma2 = 1.0 / (sigma_luma * sigma_luma)
        inv_chroma2 = 1.0 / (sigma_chroma * sigma_chroma)

        pad_mode = "reflect" if (radius < h and radius < w) else "replicate"
        pad_cfg = (radius, radius, radius, radius)

        y_pad = F.pad(y, pad_cfg, mode=pad_mode)
        cb_pad = F.pad(cb, pad_cfg, mode=pad_mode) if do_chroma else None
        cr_pad = F.pad(cr, pad_cfg, mode=pad_mode) if do_chroma else None

        num_y = torch.zeros_like(y) if do_luma else None
        den_y = torch.zeros_like(y) if do_luma else None
        num_cb = torch.zeros_like(y) if do_chroma else None
        num_cr = torch.zeros_like(y) if do_chroma else None
        den_c = torch.zeros_like(y) if do_chroma else None

        # Iterate over spatial offsets instead of unfolding to keep VRAM overhead minimal even at 4K/8K.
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

                if do_chroma:
                    wc = spatial_w * torch.exp(-0.5 * diff2 * inv_chroma2)
                    cb_n = cb_pad[:, :, ys:ys + h, xs:xs + w]
                    cr_n = cr_pad[:, :, ys:ys + h, xs:xs + w]
                    num_cb.add_(wc * cb_n)
                    num_cr.add_(wc * cr_n)
                    den_c.add_(wc)

        y_out = (y + luma_denoise * (num_y / den_y - y)) if do_luma else y

        if is_color:
            if do_chroma:
                cb_out = cb + chroma_denoise * (num_cb / den_c - cb)
                cr_out = cr + chroma_denoise * (num_cr / den_c - cr)
            else:
                cb_out, cr_out = cb, cr

            r_out = y_out + _CR_DIV * cr_out
            b_out = y_out + _CB_DIV * cb_out
            g_out = (y_out - _KR * r_out - _KB * b_out) / _KG
            filtered = torch.cat([r_out, g_out, b_out], dim=1).clamp(0.0, 1.0)
        else:
            filtered = y_out.clamp(0.0, 1.0)

        if mask is not None:
            m = mask.to(device=dev, dtype=torch.float32)
            if m.ndim == 2:
                m = m.unsqueeze(0)
            if m.shape[0] != b:
                indices = torch.arange(b, device=dev) % m.shape[0]
                m = m[indices]
            m = m.unsqueeze(1)
            if m.shape[-2:] != (h, w):
                m = F.interpolate(m, size=(h, w), mode="bilinear", align_corners=False)
            filtered = (x + m.clamp(0.0, 1.0) * (filtered - x)).clamp(0.0, 1.0)

        out_rgb = filtered.permute(0, 2, 3, 1)
        if extra_channels is not None:
            out = torch.cat([out_rgb, extra_channels.to(torch.float32)], dim=-1)
        else:
            out = out_rgb

        return (out.to(dtype=orig_dtype),)


NODE_CLASS_MAPPINGS = {
    "FilmPreClean": FilmPreClean,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FilmPreClean": "Film Pre-Clean (Degrain)",
}