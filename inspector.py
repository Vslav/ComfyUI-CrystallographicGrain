import torch

from .preclean import (
    _CB_DIV,
    _CR_DIV,
    _KB,
    _KG,
    _KR,
    _get_compute_device,
    blur_2d_separable,
    compute_fft_spike_mask,
)

INSPECTOR_MODES = [
    "FFT Spikes Detected",
    "FFT Spectrum (Luma)",
    "FFT Spectrum (Chroma Cr)",
    "High-Pass (1px)",
    "High-Pass (2px)",
    "Channel: Blue",
    "Channel: Cb",
    "Channel: Cr",
]


def _normalize_log_mag(log_mag: torch.Tensor) -> torch.Tensor:
    lo = log_mag.amin(dim=(-2, -1), keepdim=True)
    hi = log_mag.amax(dim=(-2, -1), keepdim=True)
    return ((log_mag - lo) / (hi - lo).clamp(min=1e-6)).clamp(0.0, 1.0)


class FilmArtifactInspector:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "mode": (INSPECTOR_MODES, {
                    "default": "FFT Spikes Detected",
                    "tooltip": "Diagnostic visualization used to reveal checkerboard grids, VAE noise, halos, and aliasing.",
                }),
                "fft_sensitivity": ("FLOAT", {
                    "default": 0.50, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "Matches Film Pre-Clean's fft_sensitivity so you see the exact spikes being suppressed.",
                }),
                "highpass_gain": ("FLOAT", {
                    "default": 6.0, "min": 1.0, "max": 20.0, "step": 0.5,
                    "tooltip": "Contrast amplification for High-Pass modes.",
                }),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "inspect"
    CATEGORY = "image/postprocessing"

    @torch.no_grad()
    def inspect(self, image: torch.Tensor, mode: str, fft_sensitivity: float, highpass_gain: float):
        out_dev = image.device
        dev = _get_compute_device(out_dev)
        orig_dtype = image.dtype
        b, h, w, _total_c = image.shape

        chunk_size = 1 if (h * w) > 2_000_000 else 2
        out_chunks = []

        for start in range(0, b, chunk_size):
            end = min(start + chunk_size, b)
            rgb = image[start:end, ..., :3].to(device=dev, dtype=torch.float32).clamp(0.0, 1.0).permute(0, 3, 1, 2).contiguous()
            c = rgb.shape[1]

            if c == 3:
                r, g, b_ch = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
                y = _KR * r + _KG * g + _KB * b_ch
                cb = (b_ch - y) / _CB_DIV
                cr = (r - y) / _CR_DIV
            else:
                y = rgb
                b_ch = rgb
                cb = torch.zeros_like(y)
                cr = torch.zeros_like(y)

            if mode == "FFT Spikes Detected":
                spike_mask, log_mag, _baseline, _win_rms = compute_fft_spike_mask(y, sensitivity=fft_sensitivity)
                norm = _normalize_log_mag(log_mag)
                out_r = (norm + spike_mask * 0.9).clamp(0.0, 1.0)
                out_g = (norm * (1.0 - 0.85 * spike_mask)).clamp(0.0, 1.0)
                out_b = (norm * (1.0 - 0.85 * spike_mask)).clamp(0.0, 1.0)
                out = torch.cat([out_r, out_g, out_b], dim=1)
            elif mode == "FFT Spectrum (Luma)":
                _spike, log_mag, _baseline, _win_rms = compute_fft_spike_mask(y, sensitivity=fft_sensitivity)
                out = _normalize_log_mag(log_mag).repeat(1, 3, 1, 1)
            elif mode == "FFT Spectrum (Chroma Cr)":
                _spike, log_mag, _baseline, _win_rms = compute_fft_spike_mask(cr, sensitivity=fft_sensitivity)
                out = _normalize_log_mag(log_mag).repeat(1, 3, 1, 1)
            elif mode == "High-Pass (1px)":
                hp = 0.5 + (y - blur_2d_separable(y, sigma=0.7)) * highpass_gain
                out = hp.clamp(0.0, 1.0).repeat(1, 3, 1, 1)
            elif mode == "High-Pass (2px)":
                hp = 0.5 + (y - blur_2d_separable(y, sigma=1.5)) * highpass_gain
                out = hp.clamp(0.0, 1.0).repeat(1, 3, 1, 1)
            elif mode == "Channel: Blue":
                out = b_ch.repeat(1, 3, 1, 1)
            elif mode == "Channel: Cb":
                out = (0.5 + cb * 2.0).clamp(0.0, 1.0).repeat(1, 3, 1, 1)
            else:  # "Channel: Cr"
                out = (0.5 + cr * 2.0).clamp(0.0, 1.0).repeat(1, 3, 1, 1)

            out_chunks.append(out.permute(0, 2, 3, 1).to(device=out_dev, dtype=orig_dtype))

        return (torch.cat(out_chunks, dim=0),)


NODE_CLASS_MAPPINGS = {
    "FilmArtifactInspector": FilmArtifactInspector,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FilmArtifactInspector": "Film Artifact Inspector",
}