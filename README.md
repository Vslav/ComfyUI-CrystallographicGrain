# ComfyUI Crystallographic Film Grain

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![ComfyUI](https://img.shields.io/badge/ComfyUI-Custom%20Node-green.svg)](https://github.com/comfyanonymous/ComfyUI)

A physically-based, scale-invariant photographic film grain synthesis package for **ComfyUI**, powered by **PyTorch** (GPU-accelerated with CPU/MPS fallback).

Instead of overlaying Gaussian/Poisson digital noise or static scanned grain textures, the main node simulates the stochastic crystallographic structure of a silver halide ($\text{AgX}$) emulsion as a multi-layered stack of polygonal crystals that capture and deplete light sequentially.

Includes an optional modular **`Film Pre-Clean (Degrain)`** node to strip high-frequency AI/ISO micro-noise before adding film grain.

---

## Features

- **Built-in Film Stock Presets with Live UI Sync:** Ready-to-use profiles from fine-grain 35mm ISO 100 and Portra-style color negative to Tri-X B&W, 16mm cinema, and Super 8. Selecting a preset updates all emulsion sliders live; editing any slider automatically switches to `Custom`.
- **Scale-Invariant Poisson Seeding:** Uses continuous Poisson germ seeding ($\lambda_k = -\ln(1 - f) / A$) and 4×4 sub-pixel anti-aliased polygonal footprints so grain stays visually consistent across resolutions.
- **Perceptual Tonal Response:** Peaks naturally in midtones while protecting both deep shadows (no dark-crush digital noise) and bright highlights.
- **Optical Emulsion Diffusion:** Applies subtle, resolution-scaled Gaussian softening strictly to the grain residual so the underlying image stays sharp.
- **Modular Pre-Clean (Degrain) Node:** Fast, memory-friendly Rec.709 YCbCr edge-preserving bilateral filter designed for the classic VFX pipeline: `Degrain → Color Grade / Halation → Film Grain`.
- **Batch, RGBA & Mask Support:** Full batch support, optional spatial `MASK` inputs, preserved alpha channels, and zero external dependencies.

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

*No external Python packages are required; both nodes use ComfyUI's built-in `torch` environment.*

---

## Updating

- **Via Nodes Manager:** Open **Extensions / Nodes Manager** → **Updates Available** and click **Update**.
- **Via Terminal:** Inside `ComfyUI/custom_nodes/ComfyUI-CrystallographicGrain`, run:
  ```bash
  git pull
  ```

---

## Nodes

Both nodes are located under **`image/postprocessing`**.

### 1. `Crystallographic Film Grain`

| Parameter | Type | Default | Range | Description |
| :--- | :---: | :---: | :---: | :--- |
| **`image`** | `IMAGE` | — | — | Input image or batch of images (RGB, grayscale, or RGBA; alpha is preserved). |
| **`mask`** *(optional)* | `MASK` | `None` | `0.0 – 1.0` | Spatial mask controlling grain placement (automatically resized if needed). |
| **`preset`** | `ENUM` | `35mm Color Neg (Portra style)` | — | Film stock preset. Updates all emulsion sliders live. Adjusting any emulsion slider switches back to **`Custom`**. |
| **`strength`** | `FLOAT` | `1.00` | `0.00 – 1.00` | **Blend Strength:** Mixes the grain residual with the original image in linear space. |
| **`reference_resolution`** | `INT` | `2048` | `0 – 8192` | **Scale Reference:** Target `max(width, height)` for resolution-independent grain scaling. Set to `0` for fixed pixel sizing. |
| **`filling`** | `FLOAT` | `0.32` | `0.05 – 0.85` | **Surface Filling Ratio ($f$):** Fraction of each layer covered by $\text{AgX}$ crystals. |
| **`grain_size`** | `FLOAT` | `1.3` | `0.5 – 64.0` | **Mean Crystal Size:** Average crystal diameter in pixels at `reference_resolution`. |
| **`layers`** | `INT` | `60` | `5 – 120` | **Emulsion Stack Depth ($N$):** Number of simulated crystal layers. |
| **`size_variability`** | `FLOAT` | `0.30` | `0.05 – 2.00` | **Log-Normal Spread ($\sigma$):** Variance in crystal sizes. |
| **`channel_correlation`** | `FLOAT` | `0.82` | `0.00 – 1.00` | **RGB Structure Correlation:** Probability that R, G, and B channels share crystal germs. |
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

### 2. `Film Pre-Clean (Degrain)` *(Optional Helper)*

Use before **`Crystallographic Film Grain`** on AI-generated or high-ISO images containing residual pixel/chroma noise. Because it is a separate node, ComfyUI caches its output so you can switch grain presets and seeds instantaneously.

| Parameter | Type | Default | Range | Description |
| :--- | :---: | :---: | :---: | :--- |
| **`image`** | `IMAGE` | — | — | Input image or batch of images (RGB, grayscale, or RGBA; alpha is preserved). |
| **`mask`** *(optional)* | `MASK` | `None` | `0.0 – 1.0` | Spatial mask controlling where pre-cleaning is applied. |
| **`chroma_denoise`** | `FLOAT` | `0.50` | `0.00 – 1.00` | Luminance-guided bilateral smoothing for `Cb`/`Cr` channels to remove color speckle without color bleeding. |
| **`luma_denoise`** | `FLOAT` | `0.25` | `0.00 – 1.00` | Gentle edge-preserving smoothing for fine luminance micro-noise. |
| **`edge_protect`** | `FLOAT` | `0.70` | `0.00 – 1.00` | Higher values strictly preserve pores, hair strands, eyelashes, and crisp edges. |
| **`radius`** | `INT` | `2` | `1 – 4` | Filter window radius in pixels (`1` = 3×3 micro-noise, `2` = 5×5 default). |

**Recommended AI Workflow:**
```text
[AI Image] → [Film Pre-Clean (Degrain)] → [Color Grade / LUT] → [Crystallographic Film Grain]
```

---

## Credits & Scientific Reference

This implementation is based on the mathematical model published by **Aurélien Pierre**:
- [Stochastic photographic grain synthesis from crystallographic structure simulation](https://eng.aurelienpierre.com/2023/07/stochastic-photographic-grain-synthesis-from-crystallographic-structure-simulation/)

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.