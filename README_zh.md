# 基于 PyTorch 的神经图像风格迁移实验 (`gatys-style-lab`)

[English](README.md) | [简体中文](README_zh.md)

**作者**：石墨凡，李西然（东华大学 信息与智能科学学院，上海）

> 基于 PyTorch 与预训练 VGG19 实现五层 Gatys 神经风格迁移系统，包含真实激活前（pre-ReLU）特征提取、外部线性风格权重标定、9 组控制变量实验矩阵、TensorBoard 日志、固定目标缓存测速、10×5 MS-COCO × WikiArt 扩展批处理、ArtFID / LPIPS / CFSD 定量评测，以及独立隔离的 8 GB 显存 StyleID 扩散模型风格迁移挑战任务。

---

## 核心工程实现与特性

- **冻结 VGG19 与真实 pre-ReLU 特征提取**：采用 `VGG19_Weights.IMAGENET1K_V1`（`.features`，不含批归一化，跳过 224 中心裁剪），将全部 `nn.ReLU` 设为 `inplace=False` 并对索引 `0, 5, 10, 19, 28`（`conv1_1`–`conv5_1`）输出执行 `.clone()`，按当前所需最深层截断网络以节省计算与显存。
- **RGB `[0, 1]` 直接优化**：直接以像素张量 $x \in [0, 1]$ 为可导叶变量，在冻结的 VGG19 入口执行可微 ImageNet 标准化 $\hat{x}_c = (x_c - \mu_c)/\sigma_c$，保存图像无需逆变换（RGB–PNG 往返最大像素误差 `0.0`）。
- **归一化 Gram 矩阵与权重标定**：计算 $\widehat{G}_l(x) = G_l(x)/(C_l M_l)$，对选定层 MSE 等权求和，采用外部线性权重 $L_{\text{total}} = L_c + \lambda L_s$。针对 `C1–S1` 原图五层内容 MSE（`771.25`）与归一化 Gram MSE（`0.1249`）约 6000 倍的尺度差异，标定取 $\lambda \in \{10^4, 2\times 10^5, 5\times 10^6\}$；统一采用 Adam（`lr=0.003`，`betas=(0.5, 0.999)`）、`2000` 步更新、`seed=2026` 及 `clamp_(0, 1)` 后重算对齐日志。
- **固定目标缓存（`1.755×` 加速）**：在 `torch.no_grad()` 下预计算内容特征与归一化风格 Gram 矩阵（`400×267` 下仅需 `0.0171 s`），100 步测试平均单步耗时由 `39.16 ms` 降至 `22.31 ms`，确定性模式下最大绝对误差为 `0.0`（峰值显存 `440.97 MiB`）。
- **标准化定量评测**：集成 StyleID（`d4ea655d`）评测代码，计算 `LPIPS`（AlexNet）、`CFSD`（`relu3_1`）、`FID_art` 与 `ArtFID`（`--mode art_fid --content_metric lpips`）。

---

## 实验结果可视化

### 1. 三种艺术风格迁移效果（`r01` 北斋、`r02` 修拉、`r03` 梵高）
![三种画作的迁移效果](figures/fig2_three_styles.png)

### 2. 三种初始化方式对比（内容图 vs. 风格图 vs. $U(0,1)$ 随机噪声）
| 生成图像演化对比 | 四项损失收敛曲线（对数纵轴） |
|---|---|
| ![三种初始化演化](figures/fig3_three_inits.png) | ![四种损失曲线](figures/fig4_init_loss_curves.png) |

### 3. 风格权重 $\lambda$ 与内容特征层消融
| 风格权重 $\lambda \in \{10^4, 2\times 10^5, 5\times 10^6\}$ | 内容特征层（五层 vs. `conv4_2` vs. `conv2_2`） |
|---|---|
| ![风格权重对比](figures/fig5_style_weights.png) | ![内容层对比](figures/fig7_content_layers.png) |

### 4. 中间层激活前特征演化与典型失败案例
| 基线 `r01` 特征演化（`conv1_1`, `conv3_1`, `conv4_1`） | 局部失真与失败案例（`r07`, `r05`, `r08`） |
|---|---|
| ![特征演化图](figures/fig8_feature_maps_r01.png) | ![失败案例对比](figures/fig9_failure_case.png) |

---

## 主实验 9 组定量汇总（`400×267`，RTX 4060 Laptop GPU，2000 步）

| 运行 | 实验配置 | $L_c$ | $L_s$ (raw) | $L_{\text{total}}$ | LPIPS ↓ | CFSD ↓ | 纯优化/s | 峰值显存/MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `r01` | C1–S1，内容初始化，$\lambda=2\times10^5$，五层 | 293.17 | 0.000636 | 420.29 | 0.3482 | 0.5909 | 43.86 | 436.61 |
| `r02` | C1–S2，内容初始化，$\lambda=2\times10^5$，五层 | 147.09 | 0.000252 | 197.47 | 0.3013 | 0.1424 | 43.64 | 436.42 |
| `r03` | C1–S3，内容初始化，$\lambda=2\times10^5$，五层 | 159.16 | 0.000431 | 245.28 | 0.3266 | 0.1506 | 43.56 | 436.42 |
| `r04` | C1–S1，风格初始化，$\lambda=2\times10^5$，五层 | 425.89 | 0.000245 | 474.83 | 0.6369 | 0.8203 | 43.60 | 436.42 |
| `r05` | C1–S1，噪声 $U(0,1)$ 初始化，$\lambda=2\times10^5$，五层 | 506.65 | 0.000924 | 691.39 | 0.6545 | 0.7183 | 43.49 | 436.42 |
| `r06` | C1–S1，内容初始化，$\lambda=10^4$，五层 | 125.88 | 0.004676 | 172.64 | 0.2148 | 0.2643 | 43.49 | 436.42 |
| `r07` | C1–S1，内容初始化，$\lambda=5\times10^6$，五层 | 439.42 | 0.000340 | 2140.83 | 0.3907 | 0.7986 | 43.52 | 436.42 |
| `r08` | C1–S1，内容初始化，$\lambda=2\times10^5$，`conv4_2` | 104.98 | 0.000451 | 195.17 | 0.3685 | 0.7073 | 39.61 | 367.33 |
| `r09` | C1–S1，内容初始化，$\lambda=2\times10^5$，`conv2_2` | 29.01 | 0.000329 | 94.75 | 0.3843 | 0.7802 | 40.26 | 392.21 |

三风格组 `{r01, r02, r03}` 迭代趋势（$n=3$，2048 维样本协方差矩阵秩至多为 2，用于比较同批图像迭代变化）：
- **Step 500 → Step 1000 → Step 2000**：`FID_art` `31.7587 → 30.7994 → 26.0178`，`ArtFID` `41.2594 → 41.0583 → 35.8077`，`LPIPS` `0.2595 → 0.2912 → 0.3253`，`CFSD` `0.2704 → 0.2795 → 0.2946`。

---

## 扩展一：10 张 MS-COCO × 5 幅 WikiArt = 50 组（Gatys）

从 `MS-COCO val2017` 选取 10 张多样化内容图（`COCO_01`–`COCO_10`），与 5 幅 `WikiArt` 公版名画（Bruegel《尼德兰箴言》1559、Millais《奥菲莉娅》1852、Miró《舞者》1925、Čiurlionis《城堡》1909、Mondrian《构图 A》1923；溯源见 `data/coco_wikiart/SOURCES_10x5.md`）两两配对，通过 `src/run_coco_wikiart_batch.py` 运行（`max_side=256`，`1000` 步，$\lambda=2\times10^5$，Adam `lr=0.003`，`betas=(0.5, 0.999)`，`seed=2026`）：
- **运行开销**：50 组总耗时 `494.69 s`，平均 `9.87 s/对`（`9.87 ms/步`），峰值已分配显存 `473.82 MiB`。
- **定量指标**（以 5 幅去重风格原图作为参考分布）：`LPIPS = 0.4315 ± 0.0994`，`CFSD = 0.1939 ± 0.1737`，`FID_art = 32.9515`，`ArtFID = 48.6021`。

![COCO x WikiArt 网格](figures/fig10_coco_wikiart_grid.png)

---

## 扩展二（挑战任务）：基于自注意力注入的扩散风格迁移（StyleID，`optional/styleid/`）

在独立虚拟环境（`optional/styleid/.venv`，`diffusers 0.43.0`、`transformers 5.26.0`、`torch 2.14.1+cu126`）中基于 `CompVis/stable-diffusion-v1-4`（`fp16`）与原生 `AttnProcessor` 实现 StyleID：执行 50 步确定性 DDIM 反演（$\eta=0$），在 U-Net 解码端 `[7..11]` 层替换风格 $(K, V)$、按 $\tilde{Q}_t=\gamma Q_t^c+(1-\gamma)Q_t^{cs}$ 混合查询（默认 $\gamma=0.75$，另设 $\gamma=0.30$），结合初始潜变量 AdaIN 与温度缩放 $\tau=1.5$。将每图约 `1500 MiB` 的 `(Q, K, V)` 反演缓存卸载至 CPU 内存，在 8 GB RTX 4060 上将**峰值显存控制在 `2678.92 MiB`（已分配）/ `3444.00 MiB`（保留）**，零显存溢出（模型加载 `2.45 s`）。

![Gatys 与 StyleID 对比](figures/fig11_styleid_comparison.png)

| 评测集 / 配置 | 样本数 | 反演 / 采样耗时 | CPU 缓存 / 峰值显存 | LPIPS ↓ | CFSD ↓ | FID_art ↓ | ArtFID ↓ |
|---|---:|---|---|---:|---:|---:|---:|
| `Core_3`（`C1–S1/S2/S3`, $\gamma=0.75, \tau=1.5$） | 3 | `5.31 s/图`；`5.90 s/对` | `1500 MiB/图` / `2678.92 MiB` | `0.4609 ± 0.0346` | `1.4356 ± 0.7793` | `47.9932` | `71.5735` |
| `Core_HighStyle`（`C1–S1`, $\gamma=0.30, \tau=1.5$） | 1 | `复用缓存`；`5.93 s` | `1500 MiB/图` / `2678.92 MiB` | `0.5637` | `5.4104` | — | — |
| `COCO_WikiArt_50`（`10×5`, $\gamma=0.75, \tau=1.5$） | 50 (5风格) | `80.44 s`（`5.36 s`×15）；`296.36 s`（`5.93 s/对`） | `1500 MiB/图` / `2678.92 MiB` | `0.4538 ± 0.1053` | `0.3848 ± 0.3975` | `31.4766` | `47.2161` |

*对比口径说明*：（1）StyleID 将输入中心裁剪为 `512×512`，而 Gatys 保留内容图长宽比（`400×267` 或 `256px`）；（2）CFSD 依赖 `relu3_1` 空间位置数 $M_{relu3\_1}$，仅在同一分辨率配置间比较；LPIPS、`FID_art` 与 ArtFID 按各自评测流程缩放到规定尺度。逐图缓存反演使复杂度由 $O(MN)$ 降至 $O(M+N)$，50 对 `512×512` 图像合计仅 `376.80 s`（快于 `256px` Gatys 的 `494.69 s`）。

---

## 仓库目录结构

```text
gatys-style-lab/
├── configs/                # env_info.json, matrix_9runs.json
├── data/                   # raw/ 与 processed/ 图像, coco_wikiart/, manifest.json, SOURCES.md
├── evaluation/             # run_eval.py, run_eval_extensions.py, styleid_eval/, results/
├── figures/                # 11 张实验汇总图 (180 DPI)
├── optional/styleid/       # 独立隔离的 StyleID (SD1.4 fp16) src/, requirements.txt, results/ (JSON)
├── runs/                   # sanity_check, bench_cache, calibration_r01_lam1000, r01..r09 配置与日志
├── src/                    # 核心代码 (preprocess, vgg_features, losses, feature_viz, train, run_matrix, make_figures)
├── requirements.txt        # 主实验 CUDA PyTorch 与可视化依赖
└── requirements-eval.txt   # 定量评测附加依赖
```

---

## 快速运行指南

### 1. 配置环境
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
# 如需运行 LPIPS / CFSD / FID_art / ArtFID 定量评测：
.\.venv\Scripts\python.exe -m pip install -r requirements-eval.txt
```

### 2. 核心验证、缓存基准与 9 组主实验
```powershell
.\.venv\Scripts\python.exe src\download_data.py
.\.venv\Scripts\python.exe src\verify_sanity.py
.\.venv\Scripts\python.exe src\benchmark_cache.py --max_side 400
.\.venv\Scripts\python.exe src\run_matrix.py
.\.venv\Scripts\python.exe evaluation\run_eval.py
.\.venv\Scripts\python.exe src\make_figures.py
.\.venv\Scripts\tensorboard.exe --logdir runs
```

### 3. 扩展任务（50 组 COCO×WikiArt & StyleID）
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

## 参考资料与致谢

- 图像版权与来源：[`data/SOURCES.md`](data/SOURCES.md) 与 [`data/coco_wikiart/SOURCES_10x5.md`](data/coco_wikiart/SOURCES_10x5.md)
- 课程参考仓库与动量设置：[`enomotokenji/pytorch-Neural-Style-Transfer`](https://github.com/enomotokenji/pytorch-Neural-Style-Transfer) (`686b683`)、[`yunjey/pytorch-tutorial`](https://github.com/yunjey/pytorch-tutorial) (`0500d3df`)
- 定量评测协议与扩散方法参考：[`jiwoogit/StyleID`](https://github.com/jiwoogit/StyleID) (`d4ea655d`)；Chung et al., *Style Injection in Diffusion*, CVPR 2024
- 相关论文：Gatys et al., CVPR 2016；Lin et al., *MS-COCO*, ECCV 2014；Tan et al., *Improved ArtGAN / WikiArt*, IEEE TIP 2019
