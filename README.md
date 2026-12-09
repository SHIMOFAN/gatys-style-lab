# Gatys Neural Style Transfer Lab (`gatys-style-lab`)

[English](README.md) | [简体中文](README_zh.md)

**Authors**: Mofan Shi, Xiran Li (College of Information Science and Technology, Donghua University, Shanghai)

> PyTorch 5-layer VGG19 Gatys Neural Style Transfer implementation with strict pre-ReLU feature extraction, external linear weight calibration, full 9-run ablation matrix, TensorBoard logging, target caching benchmark, 50-pair MS-COCO × WikiArt extension, ArtFID / LPIPS / CFSD evaluation, and an isolated 8 GB VRAM StyleID diffusion challenge task.

---

## Highlights & Engineering Guarantees

- **Frozen VGG19 & True pre-ReLU Extraction**: Uses `VGG19_Weights.IMAGENET1K_V1` (`.features`, without BatchNorm and skipping the 224 center-crop), disables `inplace=True` on all `nn.ReLU` modules, clones outputs at indices `0, 5, 10, 19, 28` (`conv1_1` through `conv5_1`), and truncates the network at the deepest active layer.
- **Clean RGB `[0, 1]` Optimization**: Keeps the leaf variable $`x \in [0, 1]`$ in RGB space and applies differentiable ImageNet standardization $`\hat{x}_c = (x_c - \mu_c)/\sigma_c`$ inside the frozen VGG19 wrapper (`0.0` RGB–PNG round-trip pixel error).
- **Normalized Gram & Calibrated Linear Weight**: Computes $`\widehat{G}_l(x) = G_l(x)/(C_l M_l)`$ with equal-weighted multi-layer MSE and external linear weight $`L_{\text{total}} = L_c + \lambda L_s`$. Calibrated against the ~6000× scale gap (`771.25` content MSE vs. `0.1249` normalized Gram MSE on `C1–S1`) to $`\lambda \in \{10^4, 2\times 10^5, 5\times 10^6\}`$. Uses Adam (`lr=0.003`, `betas=(0.5, 0.999)`), `2000` updates, `seed=2026`, and post-clamp `no_grad()` logging.
- **Target Caching (`1.755×` Speedup)**: Precomputes content features and normalized style Gram matrices under `torch.no_grad()` (`0.0171 s` at `400×267`), reducing 100-step time from `39.16 ms/step` to `22.31 ms/step` with `0.0` numerical discrepancy (`440.97 MiB` peak VRAM).
- **Standardized StyleID Evaluation**: Evaluates `LPIPS` (AlexNet), `CFSD` (`PatchSimi` at `relu3_1`), `FID_art`, and `ArtFID` (`--mode art_fid --content_metric lpips`) using vendored StyleID (`d4ea655d`) metrics.

---

## Visual Results Gallery

### 1. Multi-Style Transfer (`r01` Hokusai, `r02` Seurat, `r03` Van Gogh)
![Three Styles Comparison](figures/fig2_three_styles.png)

### 2. Initialization Ablation (Content vs. Style vs. $`U(0,1)`$ Noise)
| Visual Progression | Four-Loss Convergence Curves (Log Scale) |
|---|---|
| ![Three Initializations](figures/fig3_three_inits.png) | ![Init Loss Curves](figures/fig4_init_loss_curves.png) |

### 3. Style Weight $`\lambda`$ & Content Layer Ablations
| Style Weight $`\lambda \in \{10^4, 2\times 10^5, 5\times 10^6\}`$ | Content Layer (5-layer vs. `conv4_2` vs. `conv2_2`) |
|---|---|
| ![Style Weights](figures/fig5_style_weights.png) | ![Content Layers](figures/fig7_content_layers.png) |

### 4. Pre-ReLU Feature Evolution & Failure Case Analysis
| `r01` Intermediate Feature Maps (`conv1_1`, `conv3_1`, `conv4_1`) | Failure & Suboptimal Regions (`r07`, `r05`, `r08`) |
|---|---|
| ![Feature Maps](figures/fig8_feature_maps_r01.png) | ![Failure Cases](figures/fig9_failure_case.png) |

---

## Main 9-Run Quantitative Summary (`400×267`, RTX 4060 Laptop GPU, 2000 Steps)

| Run | Setting | $`L_c`$ | $`L_s`$ (raw) | $`L_{\text{total}}`$ | LPIPS ↓ | CFSD ↓ | Pure Optim (s) | Peak VRAM (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `r01` | C1–S1, Content init, $`\lambda=2\times10^5`$, 5-layer | 293.17 | 0.000636 | 420.29 | 0.3482 | 0.5909 | 43.86 | 436.61 |
| `r02` | C1–S2, Content init, $`\lambda=2\times10^5`$, 5-layer | 147.09 | 0.000252 | 197.47 | 0.3013 | 0.1424 | 43.64 | 436.42 |
| `r03` | C1–S3, Content init, $`\lambda=2\times10^5`$, 5-layer | 159.16 | 0.000431 | 245.28 | 0.3266 | 0.1506 | 43.56 | 436.42 |
| `r04` | C1–S1, Style init, $`\lambda=2\times10^5`$, 5-layer | 425.89 | 0.000245 | 474.83 | 0.6369 | 0.8203 | 43.60 | 436.42 |
| `r05` | C1–S1, Noise $`U(0,1)`$ init, $`\lambda=2\times10^5`$, 5-layer | 506.65 | 0.000924 | 691.39 | 0.6545 | 0.7183 | 43.49 | 436.42 |
| `r06` | C1–S1, Content init, $`\lambda=10^4`$, 5-layer | 125.88 | 0.004676 | 172.64 | 0.2148 | 0.2643 | 43.49 | 436.42 |
| `r07` | C1–S1, Content init, $`\lambda=5\times10^6`$, 5-layer | 439.42 | 0.000340 | 2140.83 | 0.3907 | 0.7986 | 43.52 | 436.42 |
| `r08` | C1–S1, Content init, $`\lambda=2\times10^5`$, `conv4_2` | 104.98 | 0.000451 | 195.17 | 0.3685 | 0.7073 | 39.61 | 367.33 |
| `r09` | C1–S1, Content init, $`\lambda=2\times10^5`$, `conv2_2` | 29.01 | 0.000329 | 94.75 | 0.3843 | 0.7802 | 40.26 | 392.21 |

Group progression across `{r01, r02, r03}` ($`n=3`$, 2048-D sample covariance rank $`\le 2`$, used for iteration-trend verification):
- **Step 500 → Step 1000 → Step 2000**: `FID_art` `31.7587 → 30.7994 → 26.0178`, `ArtFID` `41.2594 → 41.0583 → 35.8077`, `LPIPS` `0.2595 → 0.2912 → 0.3253`, `CFSD` `0.2704 → 0.2795 → 0.2946`.

---

## Extension 1: 10 MS-COCO × 5 WikiArt = 50 Pairs (Gatys)

10 `MS-COCO val2017` photos (`COCO_01`–`COCO_10`) × 5 `WikiArt` paintings (Bruegel *Netherlandish Proverbs* 1559, Millais *Ophelia* 1852, Miró *Dancer* 1925, Čiurlionis *Castle* 1909, Mondrian *Composition A* 1923; provenance in `data/coco_wikiart/SOURCES_10x5.md`), run via `src/run_coco_wikiart_batch.py` (`max_side=256`, `1000` steps, $`\lambda=2\times10^5`$, Adam `lr=0.003`, `betas=(0.5, 0.999)`, `seed=2026`):
- **Cost**: `494.69 s` total wall-clock, `9.87 s/pair` (`9.87 ms/step`), peak allocated VRAM `473.82 MiB`.
- **Metrics** (evaluated against the 5 unique style references without duplication): `LPIPS = 0.4315 ± 0.0994`, `CFSD = 0.1939 ± 0.1737`, `FID_art = 32.9515`, `ArtFID = 48.6021`.

![COCO x WikiArt grid](figures/fig10_coco_wikiart_grid.png)

---

## Extension 2 (Challenge Task): StyleID Diffusion Style Transfer (`optional/styleid/`)

Isolated environment (`optional/styleid/.venv`, `diffusers 0.43.0`, `transformers 5.26.0`, `torch 2.14.1+cu126`) implementing Diffusers-based StyleID on `CompVis/stable-diffusion-v1-4` (`fp16`, native `AttnProcessor`, `512×512` center-crop, 50-step DDIM inversion with $`\eta=0`$, U-Net decoder self-attention layers `[7..11]`, initial latent AdaIN $`z_T^{cs}=\operatorname{AdaIN}(z_T^c,z_T^s)`$, query blending $`\tilde{Q}_t=\gamma Q_t^c+(1-\gamma)Q_t^{cs}`$ with $`\gamma=0.75`$ and high-style $`\gamma=0.30`$, temperature $`\tau=1.5`$). Offloading the ~`1500 MiB/image` `(Q, K, V)` inversion cache to CPU RAM keeps 8 GB RTX 4060 VRAM at **`2678.92 MiB` allocated / `3444.00 MiB` reserved** (`2.45 s` model load, zero OOM).

![Gatys vs StyleID](figures/fig11_styleid_comparison.png)

| Set / Config | n | Inversion / Sampling Time | CPU Cache / Peak VRAM | LPIPS ↓ | CFSD ↓ | FID_art ↓ | ArtFID ↓ |
|---|---:|---|---|---:|---:|---:|---:|
| `Core_3` (`C1–S1/S2/S3`, $`\gamma=0.75, \tau=1.5`$) | 3 | `5.31 s/img`; `5.90 s/pair` | `1500 MiB/img` / `2678.92 MiB` | `0.4609 ± 0.0346` | `1.4356 ± 0.7793` | `47.9932` | `71.5735` |
| `Core_HighStyle` (`C1–S1`, $`\gamma=0.30, \tau=1.5`$) | 1 | `reused cache`; `5.93 s` | `1500 MiB/img` / `2678.92 MiB` | `0.5637` | `5.4104` | — | — |
| `COCO_WikiArt_50` (`10×5`, $`\gamma=0.75, \tau=1.5`$) | 50 (5 styles) | `80.44 s` (`5.36 s`×15); `296.36 s` (`5.93 s/pair`) | `1500 MiB/img` / `2678.92 MiB` | `0.4538 ± 0.1053` | `0.3848 ± 0.3975` | `31.4766` | `47.2161` |

*Comparison notes*: (1) StyleID center-crops inputs to `512×512`, whereas Gatys preserves aspect ratio (`400×267` or `256px`); (2) CFSD scales with `relu3_1` spatial patch count $`M_{\text{relu3\_1}}`$ and should only be compared at matching resolutions, whereas LPIPS, `FID_art`, and ArtFID resize inputs per protocol. With $`O(M+N)`$ cached inversion, all 50 `512×512` pairs finish in `376.80 s` vs. `494.69 s` for `256px` Gatys.

---

## Repository Structure

```text
gatys-style-lab/
├── configs/                # env_info.json, matrix_9runs.json
├── data/                   # raw/ & processed/ images, coco_wikiart/, manifest.json, SOURCES.md
├── evaluation/             # run_eval.py, run_eval_extensions.py, styleid_eval/, results/
├── figures/                # 11 summary figures (180 DPI)
├── optional/styleid/       # isolated StyleID (SD1.4 fp16) src/, requirements.txt, results/ (JSON)
├── runs/                   # sanity_check, bench_cache, calibration_r01_lam1000, r01..r09 logs & configs
├── src/                    # Core pipeline (preprocess, vgg_features, losses, feature_viz, train, run_matrix, make_figures)
├── requirements.txt        # Core CUDA PyTorch & visualization dependencies
└── requirements-eval.txt   # Separate quantitative evaluation dependencies
```

---

## Quick Start

### 1. Environment Setup
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# Optional: for LPIPS / CFSD / FID_art / ArtFID evaluation
.\.venv\Scripts\python.exe -m pip install -r requirements-eval.txt
```

### 2. Core Verification, Benchmarks & 9-Run Matrix
```powershell
.\.venv\Scripts\python.exe src\download_data.py
.\.venv\Scripts\python.exe src\verify_sanity.py
.\.venv\Scripts\python.exe src\benchmark_cache.py --max_side 400
.\.venv\Scripts\python.exe src\run_matrix.py
.\.venv\Scripts\python.exe evaluation\run_eval.py
.\.venv\Scripts\python.exe src\make_figures.py
.\.venv\Scripts\tensorboard.exe --logdir runs
```

### 3. Extensions (50-Pair COCO×WikiArt & StyleID)
```powershell
.\.venv\Scripts\python.exe src\download_coco_wikiart.py
.\.venv\Scripts\python.exe src\run_coco_wikiart_batch.py

python -m venv optional\styleid\.venv
.\optional\styleid\.venv\Scripts\python.exe -m pip install -r optional\styleid\requirements.txt
.\optional\styleid\.venv\Scripts\python.exe optional\styleid\src\download_sd14.py
.\optional\styleid\.venv\Scripts\python.exe optional\styleid\src\run_styleid_8gb.py

.\.venv\Scripts\python.exe evaluation\run_eval_extensions.py
```

---

## Documentation & Attributions

- Image Provenance & Licenses: [`data/SOURCES.md`](data/SOURCES.md) & [`data/coco_wikiart/SOURCES_10x5.md`](data/coco_wikiart/SOURCES_10x5.md)
- Upstream Course Baseline & Momentum Reference: [`enomotokenji/pytorch-Neural-Style-Transfer`](https://github.com/enomotokenji/pytorch-Neural-Style-Transfer) (`686b683`), [`yunjey/pytorch-tutorial`](https://github.com/yunjey/pytorch-tutorial) (`0500d3df`)
- Evaluation Protocol & Diffusion Reference: [`jiwoogit/StyleID`](https://github.com/jiwoogit/StyleID) (`d4ea655d`); Chung et al., *Style Injection in Diffusion*, CVPR 2024
- Papers: Gatys et al., CVPR 2016; Lin et al., *MS-COCO*, ECCV 2014; Tan et al., *Improved ArtGAN / WikiArt*, IEEE TIP 2019
