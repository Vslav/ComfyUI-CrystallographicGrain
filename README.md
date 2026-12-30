# ComfyUI Crystallographic Film Grain

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![ComfyUI](https://img.shields.io/badge/ComfyUI-Custom%20Node-green.svg)](https://github.com/comfyanonymous/ComfyUI)

A physically-based photographic film grain synthesis, perceptual color grading, and signal pre-cleaning toolkit for **ComfyUI**, powered purely by **PyTorch** (GPU-accelerated across all nodes with automatic CPU/MPS fallback and zero external Python dependencies).

All nodes are located under **`image/postprocessing`**:
1. **`Crystallographic Film Grain`** — multi-layer silver halide ($\text{AgX}$) crystallographic grain synthesis with live film stock presets.
2. **`Film Pre-Clean (Degrain)`** — modular pre-cleaner with automatic FFT periodic grid suppression, edge-adjacent de-ringing, and luminance-guided YCbCr denoising.
3. **`Film Artifact Inspector`** — diagnostic visualizer for FFT spectra, detected periodic spikes, high-pass edges/halos, and chroma channels.
4. **`Perceptual Color Balance (dtUCS)`** — perceptual saturation, chroma, vibrance, brilliance, tonal saturation, and hue control in **`darktable Uniform Color Space`** with an interactive real-time browser preview.

---

## Features

- **Physically-Based Emulsion Simulation:** Models sequential light capture and depletion across stacked layers of polygonal silver halide crystals instead of overlaying flat Gaussian/Poisson noise.
- **Built-in Film Stock Presets with Live UI Sync:** Selecting a preset updates all emulsion sliders immediately; tweaking any emulsion slider automatically switches the dropdown to `Custom`.
- **Scale-Invariant Poisson Seeding & Fast GPU Execution:** Continuous Poisson germ seeding ($\lambda_k = -\ln(1 - f) / A$), exact Poisson thinning for inter-channel correlation, 4×4 sub-pixel anti-aliased polygonal kernels, and pre-built conv weights keep grain scale consistent and fast from previews to 4K/8K renders.
- **Perceptual Color Grading (`darktable Uniform Color Space`):** Adjust true perceptual saturation and brilliance without hue shifts or muddy shadows, protected by luminance-preserving gamut compression and exact IEC 61966-2-1 sRGB conversion.
- **Real-Time Browser Live Preview (`dtUCS`):** Once loaded with a single `Run`, dragging any `dtUCS` slider updates the embedded 512 px preview instantaneously in the browser — zero graph re-runs, plus one-click **`Original / Graded`** toggle and **`Reset`** button.
- **Automatic FFT Grid & Checkerboard Removal:** Detects isolated periodic spikes (e.g., 2×2 / 4×4 / 8×8 VAE or upsampling grids) on a Tukey-windowed spectrum and smoothly damps amplitudes down to the local spectral floor while preserving Fourier phase (no Gibbs ringing).
- **Edge-Preserving Degrain & De-Ringing:** Low-VRAM chunked Rec.709 YCbCr bilateral denoising plus edge-adjacent halo suppression.
- **Video-Safe Chunking, RGBA & Masks:** All nodes automatically offload chunks from CPU to GPU so peak VRAM stays flat on long video batches, preserve alpha channels, and accept optional spatial `MASK` inputs.

---

## Installation

### Method 1: Manual Git Clone (Recommended for ComfyUI Desktop / Portable)
1. Navigate to your ComfyUI `custom_nodes` directory:
   ```bash
   cd ComfyUI/custom_nodes
   ```
2. Clone this repository:
   ```bash
   git clone https://github.com/Vslav/ComfyUI-CrystallographicGrain.git
   ```
3. Restart **ComfyUI**.

### Method 2: Via ComfyUI Manager (Legacy UI)
1. Open **ComfyUI Manager** → **Install via Git URL**.
2. Paste:
   ```text
   https://github.com/Vslav/ComfyUI-CrystallographicGrain.git
   ```
3. Restart **ComfyUI**.

*No external Python packages are required; all nodes use ComfyUI's built-in `torch` (plus standard `numpy`/`Pillow` already included with ComfyUI for the `dtUCS` live preview cache).*

---

## Updating

- **Via Nodes Manager:** Open **Extensions / Nodes Manager** → **Updates Available** and click **Update**.
- **Via Terminal:** Inside `ComfyUI/custom_nodes/ComfyUI-CrystallographicGrain`, run:
  ```bash
  git pull
  ```
- Restart **ComfyUI** (and press **`Ctrl + Shift + R`** so browser JS extensions refresh cleanly).

---

## Repository Structure

```text
ComfyUI-CrystallographicGrain/
├── __init__.py          # Registers all 4 nodes and exports WEB_DIRECTORY
├── nodes.py             # Crystallographic Film Grain (GPU, Poisson thinning, presets API)
├── preclean.py          # Film Pre-Clean (FFT notch, de-ringing, YCbCr bilateral degrain)
├── inspector.py         # Film Artifact Inspector (FFT / High-Pass / channel diagnostics)
├── dtucs.py             # Perceptual Color Balance (darktable Uniform Color Space)
├── web/
│   ├── presets.js       # Live preset-to-slider sync for Crystallographic Film Grain
│   └── dtucs_preview.js # Real-time browser live preview for Perceptual Color Balance
├── workflows/
│   └── film_pipeline_workflow.json
├── pyproject.toml
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## Nodes Reference

### 1. `Crystallographic Film Grain`

| Parameter | Type | Default | Range | Description |
| :--- | :---: | :---: | :---: | :--- |
| **`image`** | `IMAGE` | — | — | Input image or video frame batch (RGB, grayscale, or RGBA; alpha is preserved). |
| **`mask`** *(optional)* | `MASK` | `None` | `0.0 – 1.0` | Spatial mask controlling grain placement (automatically resized if needed). |
| **`preset`** | `ENUM` | `35mm Color Neg (Portra style)` | — | Film stock preset. Updates all emulsion sliders live; editing any emulsion slider switches to **`Custom`**. |
| **`strength`** | `FLOAT` | `1.00` | `0.00 – 1.00` | **Blend Strength:** Mixes the grain residual with the original image in linear space. |
| **`reference_resolution`** | `INT` | `2048` | `0 – 8192` | **Scale Reference:** Target `max(width, height)` for resolution-independent grain scaling. Set to `0` for fixed pixel sizing. |
| **`filling`** | `FLOAT` | `0.32` | `0.05 – 0.85` | **Surface Filling Ratio ($f$):** Fraction of each layer covered by $\text{AgX}$ crystals. |
| **`grain_size`** | `FLOAT` | `1.3` | `0.5 – 64.0` | **Mean Crystal Size:** Average crystal diameter in pixels at `reference_resolution`. |
| **`layers`** | `INT` | `60` | `5 – 120` | **Emulsion Stack Depth ($N$):** Number of simulated crystal layers. |
| **`size_variability`** | `FLOAT` | `0.30` | `0.05 – 2.00` | **Log-Normal Spread ($\sigma$):** Variance in crystal sizes. |
| **`channel_correlation`** | `FLOAT` | `0.82` | `0.00 – 1.00` | **RGB Structure Correlation:** Inter-channel correlation of crystal germs (`1.0` = identical across RGB, `0.0` = independent). |
| **`grain_colorfulness`** | `FLOAT` | `0.35` | `0.00 – 1.00` | **Grain Chroma Saturation:** `0.0` = pure luminance grain, `1.0` = full color grain. |
| **`softness`** | `FLOAT` | `0.35` | `0.00 – 1.00` | **Optical Emulsion Diffusion:** Softens the grain residual only, leaving the underlying image crisp. |
| **`gamma`** | `FLOAT` | `2.4` | `1.0 – 3.0` | **Working Gamma:** Gamma curve used to linearize the input before simulation and re-encode afterward (`2.4` for standard sRGB). |
| **`seed`** | `INT` | `42` | `0 – 2^64-1` | Deterministic seed for crystal geometry and placement. |

#### Included Presets

Calibrated at `reference_resolution = 2048` and `strength = 1.00`:

| Preset | `filling` | `grain_size` | `layers` | `size_variability` | `channel_correlation` | `grain_colorfulness` | `softness` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **35mm Fine (ISO 100)** | `0.35` | `0.9` | `75` | `0.20` | `0.90` | `0.20` | `0.30` |
| **35mm Color Neg (Portra style)** | `0.32` | `1.3` | `60` | `0.30` | `0.82` | `0.35` | `0.35` |
| **35mm Classic (ISO 400)** | `0.30` | `1.5` | `50` | `0.35` | `0.80` | `0.35` | `0.35` |
| **35mm B&W (Tri-X style)**\* | `0.25` | `1.8` | `40` | `0.55` | `1.00` | `0.00` | `0.30` |
| **35mm Pushed (ISO 1600)** | `0.25` | `2.4` | `35` | `0.45` | `0.78` | `0.40` | `0.40` |
| **16mm Cinema** | `0.25` | `2.8` | `35` | `0.45` | `0.78` | `0.40` | `0.45` |
| **Super 8 / Vintage** | `0.22` | `4.2` | `28` | `0.65` | `0.70` | `0.50` | `0.50` |

*\*Note: **`35mm B&W (Tri-X style)`** applies monochrome silver-halide grain structure without converting color images to grayscale.*

---

### 2. `Perceptual Color Balance (dtUCS)`

Perceptual color grading node implemented in **`darktable Uniform Color Space` (2022)** with exact IEC 61966-2-1 sRGB conversion, pure-black preservation, and an embedded real-time browser preview.

| Parameter | Type | Default | Range | Description |
| :--- | :---: | :---: | :---: | :--- |
| **`image`** | `IMAGE` | — | — | Input image or video frame batch (RGB or RGBA; alpha is preserved). |
| **`mask`** *(optional)* | `MASK` | `None` | `0.0 – 1.0` | Spatial mask controlling where grading is applied *(applied during full `Run` render)*. |
| **`saturation`** | `FLOAT` | `0.00` | `-1.00 – 1.00` | True perceptual saturation in `HSB` (constant brilliance and hue). |
| **`chroma`** | `FLOAT` | `0.00` | `-1.00 – 1.00` | Chroma scaling at constant lightness `J` in `JCH`. |
| **`vibrance`** | `FLOAT` | `0.00` | `-1.00 – 1.00` | Boosts muted colors more strongly than already-saturated colors (gentler on skin tones). |
| **`brilliance`** | `FLOAT` | `0.00` | `-1.00 – 1.00` | Shifts perceived brilliance `B` at constant saturation `S` and hue `H`. |
| **`sat_shadows`** | `FLOAT` | `0.00` | `-1.00 – 1.00` | Additional perceptual saturation offset weighted toward shadows. |
| **`sat_midtones`** | `FLOAT` | `0.00` | `-1.00 – 1.00` | Additional perceptual saturation offset weighted toward midtones. |
| **`sat_highlights`** | `FLOAT` | `0.00` | `-1.00 – 1.00` | Additional perceptual saturation offset weighted toward highlights. |
| **`hue_shift`** | `FLOAT` | `0.0` | `-180.0 – 180.0` | Perceptual hue rotation in degrees inside `darktable Uniform Color Space`. |
| **`gamut_compress`** | `BOOLEAN` | `True` | — | Luminance-preserving desaturation for negative out-of-gamut channels to prevent hue shifts. |

**Live Preview Usage:**
1. Click **`Run` once** (even with all sliders at `0.00`) to cache the first frame (`image[0]`, downscaled to max `512 px`).
2. Adjust any slider — the embedded canvas updates instantaneously in your browser without re-running ComfyUI.
3. Use **`Original / Graded`** to compare before/after, and **`Reset`** to return all sliders to neutral.
4. Click **`Run`** once more to render the full-resolution image or video batch on GPU.

---

### 3. `Film Pre-Clean (Degrain)` *(Optional Helper)*

Connect before grading and film grain on AI-generated or high-ISO images containing periodic VAE/upsampler grids, chroma speckle, pixel noise, or overshoot halos. Because it is a separate node, ComfyUI caches its output while you experiment with color and grain.

| Parameter | Type | Default | Range | Description |
| :--- | :---: | :---: | :---: | :--- |
| **`image`** | `IMAGE` | — | — | Input image or video frame batch (RGB, grayscale, or RGBA; alpha is preserved). |
| **`mask`** *(optional)* | `MASK` | `None` | `0.0 – 1.0` | Spatial mask controlling where pre-cleaning is applied. |
| **`grid_suppress`** | `FLOAT` | `0.00` | `0.00 – 1.00` | Automatic FFT notch suppression for periodic checkerboard / VAE grid spikes. Preserves Fourier phase to avoid ringing. |
| **`fft_sensitivity`** | `FLOAT` | `0.50` | `0.00 – 1.00` | Detection sensitivity for periodic FFT spikes (higher catches fainter lattices). |
| **`chroma_denoise`** | `FLOAT` | `0.50` | `0.00 – 1.00` | Luminance-guided bilateral smoothing for `Cb`/`Cr` channels to remove color speckle without bleeding. *(Recommended `0.35–0.55` for video and `0.40–0.65` for portraits.)* |
| **`luma_denoise`** | `FLOAT` | `0.25` | `0.00 – 1.00` | Gentle edge-preserving smoothing for fine luminance micro-noise. *(Recommended `0.10–0.25` for video.)* |
| **`deringing`** | `FLOAT` | `0.00` | `0.00 – 1.00` | Suppresses 1–3 px overshoot halos/ringing adjacent to high-contrast edges without blurring the edges themselves. |
| **`edge_protect`** | `FLOAT` | `0.70` | `0.00 – 1.00` | Higher values strictly preserve pores, hair strands, eyelashes, text, and crisp edges. |
| **`radius`** | `INT` | `2` | `1 – 4` | Filter window radius in pixels (`1` = 3×3 micro-noise, `2` = 5×5 default). |

*Note: For severe diagonal aliasing / jaggies, a spatial filter at native resolution can only soften micro-steps slightly; the best fix remains 2×/4× AI upscaling followed by Lanczos downscaling.*

---

### 4. `Film Artifact Inspector` *(Diagnostic)*

Lightweight preview node to inspect artifacts before and after **`Film Pre-Clean (Degrain)`**.

| Parameter | Type | Default | Range | Description |
| :--- | :---: | :---: | :---: | :--- |
| **`image`** | `IMAGE` | — | — | Input image to analyze. |
| **`mode`** | `ENUM` | `FFT Spikes Detected` | — | `FFT Spikes Detected` (red overlay matching `Pre-Clean`), `FFT Spectrum (Luma)`, `FFT Spectrum (Chroma Cr)`, `High-Pass (1px)`, `High-Pass (2px)`, `Channel: Blue`, `Channel: Cb`, `Channel: Cr`. |
| **`fft_sensitivity`** | `FLOAT` | `0.50` | `0.00 – 1.00` | Match with `Film Pre-Clean`'s `fft_sensitivity` to preview the exact spikes being removed. |
| **`highpass_gain`** | `FLOAT` | `6.0` | `1.0 – 20.0` | Contrast amplification for High-Pass modes. |

*Note: FFT preview modes min-max normalize each image's log-magnitude independently; after removing strong grid spikes, the remaining natural spectrum will appear relatively brighter/softer.*

---

## Sample Workflow & Video Tips

Import **`workflows/film_pipeline_workflow.json`** by dragging it into ComfyUI:

```text
[Load Image / Video] ──→ [Film Artifact Inspector (Before)]
        │
        ▼
[Film Pre-Clean (Degrain)] ──→ [Film Artifact Inspector (After)]
        │
        ▼
[Perceptual Color Balance (dtUCS)]  (tune live without re-running!)
        │
        ▼
[Crystallographic Film Grain]
        │
        ▼
[Save Image / Video Combine]
```

**Video tips:**
- Replace `LoadImage` with your video loader (`VHS_LoadVideo` or native `LoadVideo` → `GetVideoComponents`) and `SaveImage` with your video writer (`VHS_VideoCombine`).
- Dial in settings on a short clip (e.g., `1–12` frames) first, then run the full clip.
- If processing a long video in **separate segment runs**, change `seed` per segment (or use `randomize`) so grain patterns never repeat across segments.
- Save grained video with a **low CRF** (e.g., **H.264/H.265 CRF `14–18`**) or **ProRes** so the codec does not smear fine film grain into blocks.
- **Color space note:** All nodes operate in standard ComfyUI **sRGB `[0, 1]`** (Rec.709 luminance weights). Convert Log (S-Log3, LogC, V-Log) or scene-referred HDR/ACES footage to Rec.709/sRGB before running this pipeline.

---

## Credits & Scientific References

- **Crystallographic Film Grain** is based on the mathematical model published by **Aurélien Pierre**:
  - [Stochastic photographic grain synthesis from crystallographic structure simulation](https://eng.aurelienpierre.com/2023/07/stochastic-photographic-grain-synthesis-from-crystallographic-structure-simulation/)
- **`Perceptual Color Balance (dtUCS)`** implements the **`darktable Uniform Color Space`** (2022) created by **Aurélien Pierre** for **darktable** (adapted to PyTorch and JavaScript from the MIT-licensed `dtucs.glsl` reference in `darktable` / `vkdt`):
  - [Color saturation control for the 21th century](https://eng.aurelienpierre.com/2022/02/color-saturation-control-for-the-21th-century/)

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.