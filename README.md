# ComfyUI Crystallographic Film Grain

[![License: MIT](https://shields.io)](https://opensource.org)
[![ComfyUI](https://shields.io)](https://github.com)

A physically-based photographic film grain synthesis custom node for **ComfyUI**, powered by **PyTorch** (GPU-accelerated).

Instead of overlaying simple Gaussian/Poisson digital noise or static scanned grain textures, this node simulates the stochastic crystallographic structure of a silver halide (\(\text{AgX}\)) photographic emulsion as a multi-layered stack of polygonal crystals that absorb light sequentially.

---

## Features

- **Physically-Based Emulsion Model:** Simulates light depletion across multiple depth layers of silver halide crystals.
- **Polygonal Crystal Geometry:** Generates random polygonal kernels (triangles to decagons) with randomized orientations and log-normal size distributions.
- **Boolean Overlap Correction:** Uses exact stochastic geometry (\(s = 1 - (1 - f)^{1/A}\)) to maintain accurate surface filling ratios even when crystals overlap.
- **Inter-Channel Correlation:** Prevents unnatural RGB "chroma speckle" by correlating crystal births across color channels, mimicking real color film emulsions.
- **Highlight Protection (Printing Model):** Preserves clean whites using alpha-composited optical density masking, preventing muddy highlights.
- **Fast GPU Execution:** Implemented natively in PyTorch with full batch support.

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
1. Open **ComfyUI Manager** \(\rightarrow\) **Install via Git URL**.
2. Paste the repository URL:
   ```text
   https://github.com/Vslav/ComfyUI-CrystallographicGrain.git
   ```
3. Click **OK** and restart **ComfyUI**.

*Note: No external Python packages are required. The node relies solely on ComfyUI's built-in `torch` environment.*

---

## Updating

* **Via Nodes Manager:** Open **Extensions / Nodes Manager** $\rightarrow$ **Updates Available** and click **Update**.
* **Via Terminal:** Navigate to `ComfyUI/custom_nodes/ComfyUI-CrystallographicGrain` and run:
  ```bash
  git pull
  ```

---

## Node Parameters

Find the node in ComfyUI under **`image/postprocessing` $\rightarrow$ `Crystallographic Film Grain`**.

| Parameter | Type | Default | Range | Description |
| :--- | :---: | :---: | :---: | :--- |
| **`image`** | `IMAGE` | — | — | Input image or batch of images. |
| **`filling`** | `FLOAT` | `0.25` | `0.05 – 0.90` | **Surface Filling Ratio ($f$):** Percentage of each emulsion layer covered by $\text{AgX}$ crystals. Real photographic emulsions typically range between `0.15` and `0.30`. Higher values create denser, punchier grain. |
| **`grain_size`** | `INT` | `5` | `1 – 31` (odd) | **Mean Crystal Size:** Average diameter of the crystals in pixels. Corresponds to film ISO/ASA sensitivity (larger crystals = higher ISO / coarser grain). |
| **`layers`** | `INT` | `30` | `5 – 120` | **Emulsion Stack Depth ($N$):** Number of simulated crystal layers. Non-tabular B&W emulsions typically have `20–30` layers; tabular color emulsions can have up to `60–120`. More layers smooth out and average the grain structure. |
| **`size_variability`** | `FLOAT` | `0.25` | `0.05 – 2.00` | **Log-Normal Standard Deviation ($\sigma$):** Controls variance in crystal sizes. Low values produce uniform, modern T-grain textures; high values produce organic, flaky, vintage film textures. |
| **`channel_correlation`** | `FLOAT` | `0.67` | `0.00 – 1.00` | **RGB Channel Correlation:** Probability that R, G, and B channels share the same crystal seed and geometry. `1.0` produces pure achromatic (luminance) grain; `0.0` produces uncorrelated color speckle; `0.67` mimics natural color negative film. |
| **`gamma`** | `FLOAT` | `2.4` | `1.0 – 3.0` | **Working Gamma:** Gamma curve used to linearize the input image before light-absorption simulation and re-encode it afterward (`2.4` for standard sRGB). |
| **`seed`** | `INT` | `42` | `0 – 2^64-1` | Random seed for deterministic crystal generation across renders. |

---

## Recommended Presets

* **Fine-Grain Modern B&W (Ilford Delta 100 style):**
  `filling`: `0.25` | `grain_size`: `3` | `layers`: `60` | `size_variability`: `0.25` | `channel_correlation`: `1.0`
* **Classic 400 ISO B&W (Ilford HP5 / Kodak Tri-X style):**
  `filling`: `0.25` | `grain_size`: `5` | `layers`: `30` | `size_variability`: `0.50` | `channel_correlation`: `1.0`
* **Standard Color Negative (Kodak Portra / Gold style):**
  `filling`: `0.25` | `grain_size`: `5` | `layers`: `45` | `size_variability`: `0.35` | `channel_correlation`: `0.67`
* **High-Speed Pushed Film (3200 ISO style):**
  `filling`: `0.30` | `grain_size`: `9` | `layers`: `20` | `size_variability`: `0.85` | `channel_correlation`: `0.60`

---

## Credits & Scientific Reference

This implementation is based on the mathematical model and research published by **Aurélien Pierre**:
- [Stochastic photographic grain synthesis from crystallographic structure simulation](https://eng.aurelienpierre.com/2023/07/stochastic-photographic-grain-synthesis-from-crystallographic-structure-simulation/)

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
