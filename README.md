# Gatys Neural Style Transfer Lab (`gatys-style-lab`)

> PyTorch 5-layer Gatys Neural Style Transfer implementation with strict pre-ReLU feature extraction, external linear weight calibration, full 9-run ablation matrix, TensorBoard logging, target caching benchmark, and ArtFID / LPIPS / CFSD evaluation.

![Pipeline Architecture](figures/fig1_architecture_pipeline.png)

---

## Highlights & Engineering Guarantees

- **True pre-ReLU VGG19 Extraction**: Disables `inplace=True` on all `nn.ReLU` modules and clones outputs at `VGG19.features` indices `0, 5, 10, 19, 28` (`conv1_1` through `conv5_1`), preserving negative pre-activation responses (`31.8%–77.2%` negative values verified).
- **Clean RGB `[0, 1]` Optimization**: Keeps the leaf variable `x` in RGB `[0, 1]` and performs differentiable ImageNet normalization `(x - μ) / σ` inside the frozen VGG19 wrapper, eliminating inverse-normalization color shifts.
- **Target Caching (`1.755×` Speedup)**: Precomputes content features and normalized style Gram matrices $\widehat{G}_l = G_l / (C_l H_l W_l)$ under `torch.no_grad()`, reducing 100-step time at `400×267` from `39.16 ms/step` to `22.31 ms/step` with `0.0` numerical discrepancy in deterministic mode.
- **Post-Step & Post-Clamp Aligned Logging**: Every logged scalar in `losses.csv` and TensorBoard (`0, 10, ..., 2000`) is evaluated under `no_grad()` after `optimizer.step()` and `x.clamp_(0, 1)`, matching saved PNG snapshots.
- **Standardized StyleID Evaluation**: Evaluates `LPIPS` (AlexNet), `CFSD` (`PatchSimi` at `relu3_1`), `FID_art`, and `ArtFID` (`--mode art_fid --content_metric lpips`) using vendored StyleID (`d4ea655d`) metrics.

---

## Visual Results Gallery

### 1. Multi-Style Transfer (`r01` Hokusai, `r02` Seurat, `r03` Van Gogh)
![Three Styles Comparison](figures/fig2_three_styles.png)

### 2. Initialization Ablation (Content vs. Style vs. $U(0,1)$ Noise)
![Three Initializations](figures/fig3_three_inits.png)

### 3. Style Weight $\lambda$ & Content Layer Ablations
| Style Weight $\lambda \in \{10^4, 2\times 10^5, 5\times 10^6\}$ | Content Layer (5-layer vs. `conv4_2` vs. `conv2_2`) |
|---|---|
| ![Style Weights](figures/fig5_style_weights.png) | ![Content Layers](figures/fig7_content_layers.png) |

---

## Quantitative Summary (`400×267`, RTX 4060 Laptop GPU, 2000 Steps)

| Run | Setting | $L_c$ | $L_s$ (raw) | $L_{\text{total}}$ | LPIPS ↓ | CFSD ↓ | Pure Optim (s) | Peak VRAM (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `r01` | C1–S1, Content init, $\lambda=2\times10^5$, 5-layer | 293.17 | 0.000636 | 420.29 | 0.3482 | 0.5909 | 43.86 | 436.61 |
| `r02` | C1–S2, Content init, $\lambda=2\times10^5$, 5-layer | 147.09 | 0.000252 | 197.47 | 0.3013 | 0.1424 | 43.64 | 436.42 |
| `r03` | C1–S3, Content init, $\lambda=2\times10^5$, 5-layer | 159.16 | 0.000431 | 245.28 | 0.3266 | 0.1506 | 43.56 | 436.42 |
| `r04` | C1–S1, Style init, $\lambda=2\times10^5$, 5-layer | 425.89 | 0.000245 | 474.83 | 0.6369 | 0.8203 | 43.60 | 436.42 |
| `r05` | C1–S1, Noise $U(0,1)$ init, $\lambda=2\times10^5$, 5-layer | 506.65 | 0.000924 | 691.39 | 0.6545 | 0.7183 | 43.49 | 436.42 |
| `r06` | C1–S1, Content init, $\lambda=10^4$, 5-layer | 125.88 | 0.004676 | 172.64 | 0.2148 | 0.2643 | 43.49 | 436.42 |
| `r07` | C1–S1, Content init, $\lambda=5\times10^6$, 5-layer | 439.42 | 0.000340 | 2140.83 | 0.3907 | 0.7986 | 43.52 | 436.42 |
| `r08` | C1–S1, Content init, $\lambda=2\times10^5$, `conv4_2` | 104.98 | 0.000451 | 195.17 | 0.3685 | 0.7073 | 39.61 | 367.33 |
| `r09` | C1–S1, Content init, $\lambda=2\times10^5$, `conv2_2` | 29.01 | 0.000329 | 94.75 | 0.3843 | 0.7802 | 40.26 | 392.21 |

Group `FID_art` / `ArtFID` across `{r01, r02, r03}` (`n=3`, workflow verification only): Step 500 (`31.76` / `41.26`) → Step 1000 (`30.80` / `41.06`) → Step 2000 (`26.02` / `35.81`).

---

## Extension 1: 10 MS-COCO × 5 WikiArt = 50 Pairs (Gatys)

`data/coco_wikiart/` (sources in `SOURCES_10x5.md`), run with `src/run_coco_wikiart_batch.py` (`max_side=256`, 1000 steps, $\lambda=2\times10^5$): 494.69 s total, 9.87 s/pair, peak VRAM 473.82 MiB.

![COCO x WikiArt grid](figures/fig10_coco_wikiart_grid.png)

## Extension 2 (Challenge): StyleID Diffusion Style Transfer (`optional/styleid/`)

Isolated environment (`optional/styleid/.venv`), Stable Diffusion v1.4 in `fp16`, 50-step DDIM inversion, self-attention K/V injection at decoder layers `[7..11]`, with the 1500 MiB/image (Q,K,V) cache offloaded to CPU. **Fits in 8 GB VRAM: peak 2678.92 MiB allocated / 3444.00 MiB reserved, no OOM.** Results table kept separate from the Gatys tables above (Diffusers implementation, not numerically identical to upstream CompVis code).

![Gatys vs StyleID](figures/fig11_styleid_comparison.png)

| Set | n | LPIPS ↓ | CFSD ↓ | FID_art ↓ | ArtFID ↓ |
|---|---:|---:|---:|---:|---:|
| Gatys COCO×WikiArt (256px) | 50 | 0.4315 | 0.1939 | 32.9515 | 48.6021 |
| StyleID COCO×WikiArt (512px, γ=0.75) | 50 | 0.4538 | 0.3848 | 31.4766 | 47.2161 |
| StyleID core C1–S1/S2/S3 (512px) | 3 | 0.4609 | 1.4356 | 47.9932 | 71.5735 |

Note: CFSD grows with feature-map patch count, so it is not directly comparable between 256px and 512px.

```powershell
.\.venv\Scripts\python.exe src\download_coco_wikiart.py
.\.venv\Scripts\python.exe src\run_coco_wikiart_batch.py
python optional\styleid\src\download_sd14.py   # inside optional/styleid/.venv
python optional\styleid\src\run_styleid_8gb.py  # inside optional/styleid/.venv
.\.venv\Scripts\python.exe evaluation\run_eval_extensions.py
```

---

## Repository Structure

```text
gatys-style-lab/
├── configs/                # env_info.json, matrix_9runs.json
├── data/                   # raw/ public-domain images, processed/ 400x267 PNGs, manifest.json, SOURCES.md
├── evaluation/             # run_eval.py, vendored styleid_eval/, pair_manifest.json, results/
├── figures/                # 11 report figures (180 DPI)
├── optional/styleid/       # isolated StyleID (SD1.4 fp16) task, src/ results/
├── report/                 # 实验二-图像风格迁移实验报告.md (complete 12-page report draft)
├── runs/                   # sanity_check, bench_cache, calibration_r01_lam1000, and r01..r09 logs & snapshots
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

### 2. Run Verification, Benchmarks & Full Matrix
```powershell
# 1. Download public-domain C1 and S1-S3 (or place your own landscape photo at data/raw/c1_content.jpg)
.\.venv\Scripts\python.exe src\download_data.py

# 2. Sanity checks (shape, RGB round-trip, pre-ReLU negative values, step-0 losses, gradient flow)
.\.venv\Scripts\python.exe src\verify_sanity.py

# 3. Target caching benchmark (100 steps @ 400px)
.\.venv\Scripts\python.exe src\benchmark_cache.py --max_side 400

# 4. Run all 9 experiments (~6.5 min on RTX 4060)
.\.venv\Scripts\python.exe src\run_matrix.py

# 5. Evaluate metrics & regenerate report figures
.\.venv\Scripts\python.exe evaluation\run_eval.py
.\.venv\Scripts\python.exe src\make_figures.py
```

### 3. Inspect TensorBoard Curves
```powershell
.\.venv\Scripts\tensorboard.exe --logdir runs
```

---

## Documentation & Attributions

- Full Chinese Experiment Report: [`report/实验二-图像风格迁移实验报告.md`](report/实验二-图像风格迁移实验报告.md)
- Image Provenance & Licenses: [`data/SOURCES.md`](data/SOURCES.md)
- Upstream Course Baseline Reference: [`enomotokenji/pytorch-Neural-Style-Transfer`](https://github.com/enomotokenji/pytorch-Neural-Style-Transfer) (`686b683`)
- Evaluation Protocol Reference: [`jiwoogit/StyleID`](https://github.com/jiwoogit/StyleID) (`d4ea655d`)
- Paper: Gatys, L. A., Ecker, A. S., & Bethge, M. *Image Style Transfer Using Convolutional Neural Networks*. CVPR 2016.
