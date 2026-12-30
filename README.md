# ComfyUI Crystallographic Film Grain

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![ComfyUI](https://img.shields.io/badge/ComfyUI-Custom%20Node-green.svg)](https://github.com/comfyanonymous/ComfyUI)

A physically-based, scale-invariant photographic film grain synthesis custom node for **ComfyUI**, powered by **PyTorch** (GPU-accelerated with CPU/MPS fallback).

Instead of overlaying Gaussian/Poisson digital noise or static scanned grain textures, this node simulates the stochastic crystallographic structure of a silver halide ($\text{AgX}$) emulsion as a multi-layered stack of polygonal crystals that capture and deplete light sequentially.

---

## Features

- **Physically-Based Emulsion Model:** Simulates sequential light depletion across stacked silver halide crystal layers.
- **Scale-Invariant Poisson Seeding:** Uses continuous Poisson germ seeding ($\lambda_k = -\ln(1 - f) / A$) and 4×4 sub-pixel anti-aliased polygonal footprints so grain stays visually consistent from small previews to 4K/8K renders.
- **Polygonal Crystal Geometry:** Generates randomized regular n-gons (3–10 sides) with random orientations and log-normal size distributions.
- **Color Film Realism:** Combines **inter-channel correlation** with independent **grain colorfulness** control (Rec.709 linear luminance decomposition) to avoid harsh digital RGB speckle.
- **Highlight Protection:** Applies a printing-model alpha mask to keep highlights clean and prevent muddy whites.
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
| **`filling`** | `FLOAT` | `0.25` | `0.05 – 0.85` | **Surface Filling Ratio ($f$):** Fraction of each layer covered by $\text{AgX}$ crystals. Real emulsions typically range around `0.15–0.30`. |
| **`grain_size`** | `FLOAT` | `5.0` | `0.5 – 64.0` | **Mean Crystal Size:** Average crystal diameter in pixels at `reference_resolution`. Larger values simulate higher ISO / coarser grain. |
| **`reference_resolution`** | `INT` | `1024` | `0 – 8192` | **Scale Reference:** Target `max(width, height)` for resolution-independent grain scaling. Set to `0` for fixed absolute pixel sizing. |
| **`layers`** | `INT` | `30` | `5 – 120` | **Emulsion Stack Depth ($N$):** Number of simulated crystal layers. More layers produce smoother, tighter grain statistics. |
| **`size_variability`** | `FLOAT` | `0.25` | `0.05 – 2.00` | **Log-Normal Spread ($\sigma$):** Variance in crystal sizes. Low values look uniform (modern T-grain); high values look organic and flaky. |
| **`channel_correlation`** | `FLOAT` | `0.67` | `0.00 – 1.00` | **RGB Structure Correlation:** Probability that R, G, and B channels share crystal germs. `1.0` = identical crystal layout across channels; `0.0` = fully independent. |
| **`grain_colorfulness`** | `FLOAT` | `1.0` | `0.00 – 1.00` | **Grain Chroma Saturation:** Desaturates the grain residual while keeping luminance texture (`0.0` = pure luminance grain). |
| **`strength`** | `FLOAT` | `1.0` | `0.00 – 1.00` | **Blend Strength:** Mixes the grained image back with the original image in linear space. |
| **`gamma`** | `FLOAT` | `2.4` | `1.0 – 3.0` | **Working Gamma:** Gamma curve used to linearize the input before light simulation and re-encode afterward (`2.4` for standard sRGB). |
| **`seed`** | `INT` | `42` | `0 – 2^64-1` | Deterministic seed for crystal geometry and placement. |

---

## Recommended Presets

- **Fine-Grain Modern B&W (Ilford Delta 100 style):**
  `filling`: `0.25` | `grain_size`: `3.0` | `reference_resolution`: `1024` | `layers`: `60` | `size_variability`: `0.25` | `channel_correlation`: `1.0` | `grain_colorfulness`: `0.0`
- **Classic 400 ISO B&W (Ilford HP5 / Kodak Tri-X style):**
  `filling`: `0.25` | `grain_size`: `5.0` | `reference_resolution`: `1024` | `layers`: `30` | `size_variability`: `0.50` | `channel_correlation`: `1.0` | `grain_colorfulness`: `0.0`
- **Standard Color Negative (Kodak Portra / Gold style):**
  `filling`: `0.25` | `grain_size`: `5.0` | `reference_resolution`: `1024` | `layers`: `45` | `size_variability`: `0.35` | `channel_correlation`: `0.67` | `grain_colorfulness`: `0.75`
- **High-Speed Pushed Film (3200 ISO style):**
  `filling`: `0.30` | `grain_size`: `9.0` | `reference_resolution`: `1024` | `layers`: `20` | `size_variability`: `0.85` | `channel_correlation`: `0.60` | `grain_colorfulness`: `0.85`

---

## Credits & Scientific Reference

This implementation is based on the mathematical model published by **Aurélien Pierre**:
- [Stochastic photographic grain synthesis from crystallographic structure simulation](https://eng.aurelienpierre.com/2023/07/stochastic-photographic-grain-synthesis-from-crystallographic-structure-simulation/)

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.