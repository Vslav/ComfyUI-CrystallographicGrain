# Implements darktable Uniform Color Space (2022)
# Copyright (c) Aurelien Pierre
# https://eng.aurelienpierre.com/2022/02/color-saturation-control-for-the-21th-century/
# Adapted to PyTorch from the MIT-licensed darktable / vkdt reference (dtucs.glsl).

import io
import math
import torch
import torch.nn.functional as F

# darktable Uniform Color Space constants (cz = 1, standard proofing surround).
_L_NUM = 2.098883786377
_L_HALF = 1.12426773749357
_L_EXP = 0.631651345306265
_L_INV_EXP = 1.5831518565279648
_L_WHITE = _L_NUM / (1.0 + _L_HALF)

_C_SCALE = 15.932993652962535
_C_L_EXP = 0.6523997524738018
_C_M2_EXP = 0.6007557017508491
_C_INV_EXP = 0.8322850678616855
_B_EXP = 1.33654221029386

_UV_FACTORS_U = 1.39656225667
_UV_FACTORS_V = 1.4513954287
_UV_HALF_U = 1.49217352929
_UV_HALF_V = 1.52488637914

_D65_X = 0.3127266
_D65_Y = 0.3290231

# Lightweight PNG preview cache (first frame, max 512 px) for instant browser-side grading.
_PREVIEW_CACHE: dict[str, bytes] = {}
_MAX_PREVIEW_CACHE = 16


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
    if pixels > 500_000:
        return 4
    return 8


def _store_preview_image(unique_id: str | None, image: torch.Tensor) -> None:
    if not unique_id or image.shape[-1] < 3:
        return
    try:
        import numpy as np
        from PIL import Image

        frame = image[0, ..., :3].detach().to(device="cpu", dtype=torch.float32).clamp(0.0, 1.0)
        arr = (frame.numpy() * 255.0 + 0.5).astype(np.uint8)
        pil_img = Image.fromarray(arr, mode="RGB")

        max_dim = 512
        w, h = pil_img.size
        if max(w, h) > max_dim:
            scale = max_dim / float(max(w, h))
            pil_img = pil_img.resize((max(int(w * scale), 1), max(int(h * scale), 1)), Image.BILINEAR)

        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")

        key = str(unique_id)
        if key in _PREVIEW_CACHE:
            del _PREVIEW_CACHE[key]
        _PREVIEW_CACHE[key] = buf.getvalue()
        while len(_PREVIEW_CACHE) > _MAX_PREVIEW_CACHE:
            oldest = next(iter(_PREVIEW_CACHE))
            del _PREVIEW_CACHE[oldest]

        from server import PromptServer
        if getattr(PromptServer, "instance", None) is not None:
            PromptServer.instance.send_sync("dtucs.source_updated", {"node_id": key})
    except Exception:
        pass


def _srgb_to_linear(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055).clamp(min=0.0).pow(2.4))


def _linear_to_srgb(x: torch.Tensor) -> torch.Tensor:
    x_safe = x.clamp(min=0.0)
    return torch.where(x_safe <= 0.0031308, x_safe * 12.92, 1.055 * x_safe.pow(1.0 / 2.4) - 0.055)


def _linear_srgb_to_xyy(rgb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    r, g, b = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
    x_val = 0.4124564 * r + 0.3575761 * g + 0.1804375 * b
    y_val = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    z_val = 0.0193339 * r + 0.1191920 * g + 0.9503041 * b

    s_sum = x_val + y_val + z_val
    valid = s_sum > 1e-7
    safe_s = s_sum.clamp(min=1e-7)
    cx = torch.where(valid, x_val / safe_s, torch.full_like(x_val, _D65_X))
    cy = torch.where(valid, y_val / safe_s, torch.full_like(y_val, _D65_Y))
    return cx, cy, y_val.clamp(min=0.0)


def _xyy_to_linear_srgb(cx: torch.Tensor, cy: torch.Tensor, y_val: torch.Tensor) -> torch.Tensor:
    safe_cy = cy.clamp(min=1e-6)
    scale = y_val / safe_cy
    x_val = cx * scale
    z_val = (1.0 - cx - cy) * scale

    r = 3.2404542 * x_val - 1.5371385 * y_val - 0.4985314 * z_val
    g = -0.9692660 * x_val + 1.8760108 * y_val + 0.0415560 * z_val
    b = 0.0556434 * x_val - 0.2040259 * y_val + 1.0572252 * z_val
    return torch.cat([r, g, b], dim=1)


def _y_to_dtucs_l_star(y_val: torch.Tensor) -> torch.Tensor:
    y_hat = y_val.clamp(min=0.0).pow(_L_EXP)
    return _L_NUM * y_hat / (y_hat + _L_HALF)


def _dtucs_l_star_to_y(l_star: torch.Tensor) -> torch.Tensor:
    ls = l_star.clamp(0.0, _L_NUM - 1e-5)
    return (_L_HALF * ls / (_L_NUM - ls)).clamp(min=0.0).pow(_L_INV_EXP)


def _xyy_to_dtucs_jch(
    cx: torch.Tensor, cy: torch.Tensor, y_val: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert CIE xyY (D65) to darktable Uniform Color Space JCH."""
    u_num = -0.783941002840055 * cx + 0.277512987809202 * cy + 0.153836578598858
    v_num = 0.745273540913283 * cx - 0.205375866083878 * cy - 0.165478376301988
    denom = (0.318707282433486 * cx + 2.16743692732158 * cy + 0.291320554395942).clamp(min=1e-6)

    u = u_num / denom
    v = v_num / denom

    u_star = _UV_FACTORS_U * u / (u.abs() + _UV_HALF_U)
    v_star = _UV_FACTORS_V * v / (v.abs() + _UV_HALF_V)

    up = -1.124983854323892 * u_star - 0.980483721769325 * v_star
    vp = 1.86323315098672 * u_star + 1.971853092390862 * v_star

    l_star = _y_to_dtucs_l_star(y_val)
    m2 = (up * up + vp * vp).clamp(min=0.0)

    j_val = l_star / _L_WHITE
    c_val = _C_SCALE * l_star.clamp(min=0.0).pow(_C_L_EXP) * m2.pow(_C_M2_EXP) / _L_WHITE
    h_val = torch.atan2(vp, up)
    return j_val, c_val, h_val


def _dtucs_jch_to_xyy(
    j_val: torch.Tensor, c_val: torch.Tensor, h_val: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert darktable Uniform Color Space JCH back to CIE xyY (D65)."""
    l_star = (j_val * _L_WHITE).clamp(0.0, _L_NUM - 1e-5)
    valid_l = l_star > 1e-7
    denom_c = (_C_SCALE * l_star.clamp(min=1e-7).pow(_C_L_EXP)).clamp(min=1e-7)
    m_raw = (c_val.clamp(min=0.0) * _L_WHITE / denom_c).clamp(min=0.0).pow(_C_INV_EXP)
    m_val = torch.where(valid_l, m_raw.clamp(0.0, 0.15), torch.zeros_like(m_raw))

    up = m_val * torch.cos(h_val)
    vp = m_val * torch.sin(h_val)

    u_star = -5.037522385190711 * up - 2.504856328185843 * vp
    v_star = 4.760029407436461 * up + 2.874012963239247 * vp

    u_den = (u_star.abs() - _UV_FACTORS_U).clamp(max=-1e-4)
    v_den = (v_star.abs() - _UV_FACTORS_V).clamp(max=-1e-4)
    u = -_UV_HALF_U * u_star / u_den
    v = -_UV_HALF_V * v_star / v_den

    x_num = 0.167171472114775 * u + 0.141299802443708 * v - 0.00801531300850582
    y_num = -0.150959086409163 * u - 0.155185060382272 * v - 0.00843312433578007
    z_den = 0.940254742367256 * u + v - 0.0256325967652889

    valid_z = z_den.abs() > 1e-6
    safe_z = torch.where(valid_z, z_den, torch.full_like(z_den, -0.0256325967652889))
    cx = torch.where(valid_l & valid_z, x_num / safe_z, torch.full_like(x_num, _D65_X))
    cy = torch.where(valid_l & valid_z, y_num / safe_z, torch.full_like(y_num, _D65_Y))
    y_val = _dtucs_l_star_to_y(l_star)
    return cx, cy, y_val


def _jch_to_hsb(
    j_val: torch.Tensor, c_val: torch.Tensor, h_val: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b_val = j_val * (c_val.clamp(min=0.0).pow(_B_EXP) + 1.0)
    s_val = torch.where(b_val > 1e-7, c_val / b_val.clamp(min=1e-7), torch.zeros_like(b_val))
    return h_val, s_val, b_val


def _hsb_to_jch(
    h_val: torch.Tensor, s_val: torch.Tensor, b_val: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    c_val = (s_val * b_val).clamp(min=0.0)
    j_val = b_val / (c_val.pow(_B_EXP) + 1.0)
    return j_val, c_val, h_val


def _compress_gamut_preserve_luma(rgb_lin: torch.Tensor) -> torch.Tensor:
    min_c = rgb_lin.amin(dim=1, keepdim=True)
    y_l = (
        0.2126729 * rgb_lin[:, 0:1]
        + 0.7151522 * rgb_lin[:, 1:2]
        + 0.0721750 * rgb_lin[:, 2:3]
    ).clamp(min=0.0)
    need_fix = min_c < 0.0
    t = (y_l / (y_l - min_c).clamp(min=1e-6)).clamp(0.0, 1.0)
    out = torch.where(need_fix, y_l + t * (rgb_lin - y_l), rgb_lin)
    return out.clamp(0.0, 1.0)


class PerceptualColorBalanceDtUCS:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "saturation": ("FLOAT", {
                    "default": 0.00, "min": -1.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Perceptual saturation in darktable Uniform Color Space HSB (constant brilliance and hue).",
                }),
                "chroma": ("FLOAT", {
                    "default": 0.00, "min": -1.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Chroma scaling at constant lightness J in darktable Uniform Color Space JCH.",
                }),
                "vibrance": ("FLOAT", {
                    "default": 0.00, "min": -1.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Boosts muted colors more strongly than already-saturated colors (gentler on skin tones).",
                }),
                "brilliance": ("FLOAT", {
                    "default": 0.00, "min": -1.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Adjusts perceived brilliance B at constant saturation S and hue H.",
                }),
                "sat_shadows": ("FLOAT", {
                    "default": 0.00, "min": -1.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Additional perceptual saturation offset weighted toward shadows.",
                }),
                "sat_midtones": ("FLOAT", {
                    "default": 0.00, "min": -1.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Additional perceptual saturation offset weighted toward midtones.",
                }),
                "sat_highlights": ("FLOAT", {
                    "default": 0.00, "min": -1.0, "max": 1.0, "step": 0.01,
                    "tooltip": "Additional perceptual saturation offset weighted toward highlights.",
                }),
                "hue_shift": ("FLOAT", {
                    "default": 0.0, "min": -180.0, "max": 180.0, "step": 1.0,
                    "tooltip": "Perceptual hue rotation in degrees inside darktable Uniform Color Space.",
                }),
                "gamut_compress": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Use luminance-preserving desaturation for negative out-of-gamut channels to prevent hue shifts.",
                }),
            },
            "optional": {
                "mask": ("MASK", {
                    "tooltip": "Optional mask controlling where color adjustments are applied (white = adjusted, black = original).",
                }),
            },
            "hidden": {
                "unique_id": "UNIQUE_ID",
            },
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "apply"
    CATEGORY = "image/postprocessing"

    @torch.no_grad()
    def apply(
        self,
        image: torch.Tensor,
        saturation: float,
        chroma: float,
        vibrance: float,
        brilliance: float,
        sat_shadows: float,
        sat_midtones: float,
        sat_highlights: float,
        hue_shift: float,
        gamut_compress: bool,
        mask: torch.Tensor | None = None,
        unique_id: str | None = None,
    ):
        # Always cache a small preview copy before the neutral early return so live grading works immediately.
        _store_preview_image(unique_id, image)

        is_neutral = (
            saturation == 0.0
            and chroma == 0.0
            and vibrance == 0.0
            and brilliance == 0.0
            and sat_shadows == 0.0
            and sat_midtones == 0.0
            and sat_highlights == 0.0
            and hue_shift == 0.0
        )
        if is_neutral or image.shape[-1] < 3:
            return (image,)

        out_dev = image.device
        dev = _get_compute_device(out_dev)
        orig_dtype = image.dtype
        b, h, w, total_c = image.shape
        has_alpha = total_c > 3
        hue_rad = math.radians(hue_shift)

        chunk_size = _select_chunk_size(h, w)
        out_chunks = []

        for start in range(0, b, chunk_size):
            end = min(start + chunk_size, b)
            cur_b = end - start

            chunk = image[start:end]
            rgb_srgb = chunk[..., :3].to(device=dev, dtype=torch.float32).clamp(0.0, 1.0).permute(0, 3, 1, 2).contiguous()
            extra_channels = chunk[..., 3:] if has_alpha else None

            rgb_lin = _srgb_to_linear(rgb_srgb)
            cx, cy, y_val = _linear_srgb_to_xyy(rgb_lin)
            j_val, c_val, h_val = _xyy_to_dtucs_jch(cx, cy, y_val)

            if chroma != 0.0:
                c_val = c_val * max(1.0 + chroma, 0.0)
            if hue_shift != 0.0:
                h_val = h_val + hue_rad

            h_val, s_val, b_val = _jch_to_hsb(j_val, c_val, h_val)

            if vibrance != 0.0:
                s_norm = (s_val / 0.85).clamp(0.0, 1.0)
                s_val = s_val * (1.0 + vibrance * (1.0 - s_norm)).clamp(min=0.0)

            has_tonal = (sat_shadows != 0.0) or (sat_midtones != 0.0) or (sat_highlights != 0.0)
            if saturation != 0.0 or has_tonal:
                local_sat = torch.full_like(s_val, float(saturation))
                if has_tonal:
                    jc = j_val.clamp(0.0, 1.0)
                    if sat_shadows != 0.0:
                        local_sat = local_sat + sat_shadows * (1.0 - jc).square()
                    if sat_midtones != 0.0:
                        local_sat = local_sat + sat_midtones * (4.0 * jc * (1.0 - jc))
                    if sat_highlights != 0.0:
                        local_sat = local_sat + sat_highlights * jc.square()
                s_val = s_val * (1.0 + local_sat).clamp(min=0.0)

            if brilliance != 0.0:
                b_val = b_val * max(1.0 + brilliance, 0.0)

            j_out, c_out, h_out = _hsb_to_jch(h_val, s_val, b_val)
            cx_out, cy_out, y_out = _dtucs_jch_to_xyy(j_out, c_out, h_out)
            rgb_lin_out = _xyy_to_linear_srgb(cx_out, cy_out, y_out)

            if gamut_compress:
                rgb_lin_out = _compress_gamut_preserve_luma(rgb_lin_out)
            else:
                rgb_lin_out = rgb_lin_out.clamp(0.0, 1.0)

            is_black = y_val <= 1e-7
            rgb_lin_out = torch.where(is_black.expand_as(rgb_lin_out), torch.zeros_like(rgb_lin_out), rgb_lin_out)

            rgb_out = _linear_to_srgb(rgb_lin_out).clamp(0.0, 1.0)

            if mask is not None:
                if mask.ndim == 2:
                    m_chunk = mask.unsqueeze(0).expand(cur_b, -1, -1)
                else:
                    indices = torch.arange(start, end, device=mask.device) % mask.shape[0]
                    m_chunk = mask[indices]
                m_chunk = m_chunk.to(device=dev, dtype=torch.float32).unsqueeze(1)
                if m_chunk.shape[-2:] != (h, w):
                    m_chunk = F.interpolate(m_chunk, size=(h, w), mode="bilinear", align_corners=False)
                rgb_out = (rgb_srgb + m_chunk.clamp(0.0, 1.0) * (rgb_out - rgb_srgb)).clamp(0.0, 1.0)

            out_rgb = rgb_out.permute(0, 2, 3, 1).to(device=out_dev)
            if extra_channels is not None:
                out_chunk = torch.cat([out_rgb, extra_channels.to(torch.float32)], dim=-1)
            else:
                out_chunk = out_rgb

            out_chunks.append(out_chunk.to(dtype=orig_dtype))

        return (torch.cat(out_chunks, dim=0),)


try:
    from aiohttp import web
    from server import PromptServer

    if getattr(PromptServer, "instance", None) is not None:
        @PromptServer.instance.routes.get("/dtucs/source/{node_id}")
        async def get_dtucs_preview_source(request):
            node_id = request.match_info.get("node_id", "")
            data = _PREVIEW_CACHE.get(str(node_id))
            if data is None:
                return web.Response(status=404, text="Preview not cached yet. Run once to load.")
            return web.Response(
                body=data,
                content_type="image/png",
                headers={"Cache-Control": "no-store"},
            )
except Exception:
    pass


NODE_CLASS_MAPPINGS = {
    "PerceptualColorBalanceDtUCS": PerceptualColorBalanceDtUCS,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "PerceptualColorBalanceDtUCS": "Perceptual Color Balance (dtUCS)",
}