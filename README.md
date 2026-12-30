# ComfyUI Crystallographic Film Grain

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![ComfyUI](https://img.shields.io/badge/ComfyUI-Custom%20Node-green.svg)](https://github.com/comfyanonymous/ComfyUI)

A physically-based, scale-invariant photographic film grain synthesis custom node for **ComfyUI**, powered by **PyTorch** (GPU-accelerated with CPU/MPS fallback).

Instead of overlaying Gaussian/Poisson digital noise or static scanned grain textures, this node simulates the stochastic crystallographic structure of a silver halide ($\text{AgX}$) emulsion as a multi-layered stack of polygonal crystals that capture and deplete light sequentially.

---

## Features

- **Built-in Film Stock Presets:** Ready-to-use profiles ranging from fine-grain 35mm ISO 100 and Portra-style color negative to Tri-X B&W, 16mm cinema, and Super 8.
- **Scale-Invariant Poisson Seeding:** Uses continuous Poisson germ seeding ($\lambda_k = -\ln(1 - f) / A$) and 4×4 sub-pixel anti-aliased polygonal footprints so grain stays visually consistent from small previews to 4K/8K renders.
- **Perceptual Tonal Response:** Peaks naturally in midtones while protecting both deep shadows (no dark-crush digital noise) and bright highlights.
- **Optical Emulsion Diffusion:** Applies subtle, resolution-scaled Gaussian softening strictly to the grain residual so the underlying image stays sharp.
- **Color Film Realism:** Combines **inter-channel correlation** with independent **grain colorfulness** control (Rec.709 linear luminance decomposition).
- **Batch, RGBA & Mask Support:** Full batch support, optional spatial `MASK` input, preserved alpha channels, and zero external dependencies.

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

*No external Python packages are required; the node uses ComfyUI's built-in `torch` environment.*

---

## Updating

- **Via Nodes Manager:** Open **Extensions / Nodes Manager** → **Updates Available** and click **Update**.
- **Via Terminal:** Inside `ComfyUI/custom_nodes/ComfyUI-CrystallographicGrain`, run:
  ```bash
  git pull
  ```

---

## Node Parameters

Find the node in ComfyUI under **`image/postprocessing` → `Crystallographic Film Grain`**.

| Parameter | Type | Default | Range | Description |
| :--- | :---: | :---: | :---: | :--- |
| **`image`** | `IMAGE` | — | — | Input image or batch of images (RGB, grayscale, or RGBA; alpha is preserved). |
| **`mask`** *(optional)* | `MASK` | `None` | `0.0 – 1.0` | Spatial mask controlling grain placement (automatically resized if needed). |
| **`preset`** | `ENUM` | `35mm Color Neg (Portra style)` | — | Film stock preset. Choose **`Custom`** to unlock manual emulsion parameters below. `strength`, `reference_resolution`, `gamma`, `seed`, and `mask` always apply. |
| **`strength`** | `FLOAT` | `0.40` | `0.00 – 1.00` | **Blend Strength:** Mixes the grain residual with the original image in linear space. |
| **`reference_resolution`** | `INT` | `1024` | `0 – 8192` | **Scale Reference:** Target `max(width, height)` for resolution-independent grain scaling. Set to `0` for fixed pixel sizing. |
| **`filling`** | `FLOAT` | `0.32` | `0.05 – 0.85` | **Surface Filling Ratio ($f$):** Fraction of each layer covered by $\text{AgX}$ crystals *(Custom only)*. |
| **`grain_size`** | `FLOAT` | `1.3` | `0.5 – 64.0` | **Mean Crystal Size:** Average crystal diameter in pixels at `reference_resolution` *(Custom only)*. |
| **`layers`** | `INT` | `60` | `5 – 120` | **Emulsion Stack Depth ($N$):** Number of simulated crystal layers *(Custom only)*. |
| **`size_variability`** | `FLOAT` | `0.30` | `0.05 – 2.00` | **Log-Normal Spread ($\sigma$):** Variance in crystal sizes *(Custom only)*. |
| **`channel_correlation`** | `FLOAT` | `0.82` | `0.00 – 1.00` | **RGB Structure Correlation:** Probability that R, G, and B channels share crystal germs *(Custom only)*. |
| **`grain_colorfulness`** | `FLOAT` | `0.35` | `0.00 – 1.00` | **Grain Chroma Saturation:** `0.0` = pure luminance grain, `1.0` = full color grain *(Custom only)*. |
| **`softness`** | `FLOAT` | `0.35` | `0.00 – 1.00` | **Optical Emulsion Diffusion:** Softens the grain residual only, leaving the underlying image crisp *(Custom only)*. |
| **`gamma`** | `FLOAT` | `2.4` | `1.0 – 3.0` | **Working Gamma:** Gamma curve used to linearize the input before simulation and re-encode afterward (`2.4` for standard sRGB). |
| **`seed`** | `INT` | `42` | `0 – 2^64-1` | Deterministic seed for crystal geometry and placement. |

---

## Included Presets

Values below correspond to `reference_resolution = 1024`:

| Preset | `filling` | `grain_size` | `layers` | `size_variability` | `channel_correlation` | `grain_colorfulness` | `softness` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **35mm Fine (ISO 100)** | `0.35` | `0.9` | `75` | `0.20` | `0.90` | `0.20` | `0.30` |
| **35mm Color Neg (Portra style)** | `0.32` | `1.3` | `60` | `0.30` | `0.82` | `0.35` | `0.35` |
| **35mm Classic (ISO 400)** | `0.30` | `1.5` | `50` | `0.35` | `0.80` | `0.35` | `0.35` |
| **35mm B&W (Tri-X style)** | `0.25` | `1.8` | `40` | `0.55` | `1.00` | `0.00` | `0.30` |
| **35mm Pushed (ISO 1600)** | `0.25` | `2.4` | `35` | `0.45` | `0.78` | `0.40` | `0.40` |
| **16mm Cinema** | `0.25` | `2.8` | `35` | `0.45` | `0.78` | `0.40` | `0.45` |
| **Super 8 / Vintage** | `0.22` | `4.2` | `28` | `0.65` | `0.70` | `0.50` | `0.50` |

---

## Credits & Scientific Reference

This implementation is based on the mathematical model published by **Aurélien Pierre**:
- [Stochastic photographic grain synthesis from crystallographic structure simulation](https://eng.aurelienpierre.com/2023/07/stochastic-photographic-grain-synthesis-from-crystallographic-structure-simulation/)

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.