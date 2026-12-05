import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def load_img(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def crop_box(img: np.ndarray, box_frac: Tuple[float, float, float, float]) -> np.ndarray:
    """Crop (x0, y0, x1, y1) in fractional [0, 1] coordinates."""
    h, w, _ = img.shape
    x0 = int(round(box_frac[0] * w))
    y0 = int(round(box_frac[1] * h))
    x1 = int(round(box_frac[2] * w))
    y1 = int(round(box_frac[3] * h))
    return img[y0:y1, x0:x1]


def load_losses_csv(path: Path) -> Dict[str, np.ndarray]:
    steps, lc, lsr, lsw, ltot = [], [], [], [], []
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            steps.append(int(row["step"]))
            lc.append(float(row["content"]))
            lsr.append(float(row["style_raw"]))
            lsw.append(float(row["style_weighted"]))
            ltot.append(float(row["total"]))
    return {
        "step": np.array(steps),
        "content": np.array(lc),
        "style_raw": np.array(lsr),
        "style_weighted": np.array(lsw),
        "total": np.array(ltot),
    }


def make_fig1_pipeline(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 5.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#F4F6F9", ec="#2C3E50", lw=1.4, fontsize=9.5):
        p = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.12",
            facecolor=fc, edgecolor=ec, linewidth=lw
        )
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, color="#1A252F")

    def arrow(x1, y1, x2, y2, color="#2C3E50", style="-|>", ls="-", lw=1.4, label=None, lx=0, ly=0):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle=style, color=color, lw=lw, linestyle=ls)
        )
        if label:
            ax.text(lx, ly, label, fontsize=8.5, color=color, ha="center", va="center")

    # Top: Fixed Target Precomputation (no_grad)
    box(0.3, 3.7, 2.2, 1.0, "内容图 p & 风格图 s\nRGB [0,1] (400×267)", fc="#EBF5FB", ec="#2980B9")
    box(3.2, 3.7, 3.2, 1.0, "冻结 VGG19 (eval, no_grad)\nImageNet 标准化 + pre-ReLU", fc="#E8F8F5", ec="#16A085")
    box(7.1, 3.7, 2.6, 1.0, "缓存固定目标特征\nF_l(p) 与 G_hat_l(s)", fc="#FEF9E7", ec="#D4AC0D")

    arrow(2.58, 4.2, 3.12, 4.2, color="#16A085")
    arrow(6.48, 4.2, 7.02, 4.2, color="#D4AC0D")

    # Bottom: Optimization Loop (requires_grad)
    box(0.3, 1.4, 2.2, 1.1, "可导叶张量 x ∈ [0,1]\n(内容/风格/噪声初始化)\nrequires_grad=True", fc="#FDEDEC", ec="#C0392B")
    box(3.2, 1.4, 3.2, 1.1, "冻结 VGG19 (eval, 保留建图)\nImageNet 标准化\nconv1_1..conv5_1 pre-ReLU", fc="#E8F8F5", ec="#16A085")
    box(7.1, 1.4, 2.2, 1.1, "特征 F_l(x) 与\n归一化 Gram G_hat_l(x)", fc="#F5EEF8", ec="#8E44AD")
    box(9.8, 1.4, 1.9, 1.1, "总损失\nL = L_c + λ L_s", fc="#FDEBD0", ec="#D35400")

    arrow(2.58, 1.95, 3.12, 1.95, color="#2C3E50")
    arrow(6.48, 1.95, 7.02, 1.95, color="#2C3E50")
    arrow(9.38, 1.95, 9.72, 1.95, color="#2C3E50")
    arrow(8.4, 3.62, 10.75, 2.58, color="#D4AC0D", ls="-")

    # Backward gradient path
    ax.annotate(
        "", xy=(1.4, 1.32), xytext=(10.75, 1.32),
        arrowprops=dict(arrowstyle="-|>", color="#C0392B", lw=1.8, linestyle="--",
                        connectionstyle="arc3,rad=-0.12")
    )
    ax.text(6.0, 0.28, "反向传播梯度 ∂L/∂x（VGG19 参数冻结不更新，仅 Adam 更新 x 并裁剪到 [0,1]）",
            ha="center", va="center", fontsize=9.5, color="#C0392B", fontweight="bold")

    ax.set_title("课程版 Gatys 神经风格迁移计算图与梯度传播路径", fontsize=12.5, fontweight="bold", pad=8)
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_fig2_three_styles(runs_dir: Path, out_path: Path) -> None:
    entries = [
        ("r01_c1_s1_init-content_lam2e5_c5", "风格 S1：葛饰北斋《神奈川冲浪里》"),
        ("r02_c1_s2_init-content_lam2e5_c5", "风格 S2：修拉《大碗岛的星期天下午》"),
        ("r03_c1_s3_init-content_lam2e5_c5", "风格 S3：梵高《卧室》"),
    ]
    crop_roi = (0.30, 0.05, 0.70, 0.45)  # Roofline + sky + upper columns
    fig, axes = plt.subplots(3, 4, figsize=(13.5, 7.2), constrained_layout=True)
    col_titles = ["内容图 C1 (400×267)", "风格图 (中心裁剪对齐)", "生成结果 (Step 2000)", "局部细节放大 (屋顶/天空)"]

    for r, (rid, label) in enumerate(entries):
        img_dir = runs_dir / rid / "images"
        imgs = [
            load_img(img_dir / "input_content_processed.png"),
            load_img(img_dir / "input_style_processed.png"),
            load_img(img_dir / "step_2000.png"),
        ]
        imgs.append(crop_box(imgs[2], crop_roi))
        for c, im in enumerate(imgs):
            ax = axes[r, c]
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(col_titles[c], fontsize=10.5, fontweight="bold")
            if c == 0:
                ax.set_ylabel(label, fontsize=9.5, fontweight="bold")

    fig.suptitle("不同艺术风格迁移结果对比（内容初始化，λ=2×10^5，2000 步）", fontsize=12.5, fontweight="bold")
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_fig3_three_inits(runs_dir: Path, out_path: Path) -> None:
    entries = [
        ("r01_c1_s1_init-content_lam2e5_c5", "内容图初始化 (r01)"),
        ("r04_c1_s1_init-style_lam2e5_c5", "风格图初始化 (r04)"),
        ("r05_c1_s1_init-noise_lam2e5_c5", "随机噪声 U(0,1) 初始化 (r05)"),
    ]
    steps = [0, 500, 1000, 2000]
    fig, axes = plt.subplots(3, 4, figsize=(13.0, 6.8), constrained_layout=True)
    for r, (rid, label) in enumerate(entries):
        img_dir = runs_dir / rid / "images"
        for c, st in enumerate(steps):
            ax = axes[r, c]
            ax.imshow(load_img(img_dir / f"step_{st:04d}.png"))
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(f"Step {st}", fontsize=10.5, fontweight="bold")
            if c == 0:
                ax.set_ylabel(label, fontsize=9.5, fontweight="bold")

    fig.suptitle("三种初始化方式在迭代过程中的视觉演化对比（C1–S1，λ=2×10^5）", fontsize=12.5, fontweight="bold")
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_fig4_init_losses(runs_dir: Path, out_path: Path) -> None:
    entries = [
        ("r01_c1_s1_init-content_lam2e5_c5", "内容图初始化 (r01)", "#1F77B4"),
        ("r04_c1_s1_init-style_lam2e5_c5", "风格图初始化 (r04)", "#D62728"),
        ("r05_c1_s1_init-noise_lam2e5_c5", "噪声 U(0,1) 初始化 (r05)", "#2CA02C"),
    ]
    panels = [
        ("content", "内容损失 L_c"),
        ("style_raw", "未加权风格损失 L_s"),
        ("style_weighted", "加权风格项 λ L_s"),
        ("total", "总损失 L_total"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.2), constrained_layout=True)
    for rid, label, color in entries:
        data = load_losses_csv(runs_dir / rid / "losses.csv")
        for ax, (key, title) in zip(axes.flat, panels):
            ax.plot(data["step"], data[key], label=label, color=color, linewidth=1.7)
            ax.set_title(title, fontsize=10.5, fontweight="bold")
            ax.set_xlabel("迭代步数 (Step)")
            ax.set_yscale("log")
            ax.grid(True, alpha=0.3, linestyle="--")
    axes.flat[0].legend(fontsize=9)
    fig.suptitle("三种初始化方式的四项损失收敛曲线（对数纵轴，对应 TensorBoard 记录）", fontsize=12.5, fontweight="bold")
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_fig5_style_weights(runs_dir: Path, out_path: Path) -> None:
    entries = [
        ("r06_c1_s1_init-content_lam1e4_c5", "弱风格 λ = 10^4 (r06)"),
        ("r01_c1_s1_init-content_lam2e5_c5", "均衡风格 λ = 2×10^5 (r01)"),
        ("r07_c1_s1_init-content_lam5e6_c5", "强风格 λ = 5×10^6 (r07)"),
    ]
    crop_roi = (0.30, 0.05, 0.70, 0.45)
    fig, axes = plt.subplots(2, 3, figsize=(12.2, 6.2), constrained_layout=True)
    for c, (rid, label) in enumerate(entries):
        im = load_img(runs_dir / rid / "images" / "step_2000.png")
        snap = json.loads((runs_dir / rid / "snapshot_metrics.json").read_text(encoding="utf-8"))["2000"]
        axes[0, c].imshow(im)
        axes[0, c].set_title(f"{label}\nL_c={snap['content']:.1f}, L_s={snap['style_raw']:.5f}", fontsize=9.8)
        axes[0, c].set_xticks([])
        axes[0, c].set_yticks([])

        axes[1, c].imshow(crop_box(im, crop_roi))
        axes[1, c].set_title("局部放大（屋檐纹理与天空噪点）", fontsize=9.2)
        axes[1, c].set_xticks([])
        axes[1, c].set_yticks([])

    fig.suptitle("风格权重 λ 控制变量对比（C1–S1，内容初始化，2000 步）", fontsize=12.5, fontweight="bold")
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_fig6_iterations(runs_dir: Path, out_path: Path) -> None:
    rid = "r01_c1_s1_init-content_lam2e5_c5"
    steps = [0, 500, 1000, 2000]
    data = load_losses_csv(runs_dir / rid / "losses.csv")

    fig = plt.figure(figsize=(13.0, 6.8), constrained_layout=True)
    gs = fig.add_gridspec(2, 4)

    for c, st in enumerate(steps):
        ax = fig.add_subplot(gs[0, c])
        ax.imshow(load_img(runs_dir / rid / "images" / f"step_{st:04d}.png"))
        ax.set_title(f"Step {st}", fontsize=10.5, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

    panels = [
        ("content", "内容损失 L_c", "#1F77B4"),
        ("style_raw", "未加权风格损失 L_s", "#FF7F0E"),
        ("style_weighted", "加权风格项 λ L_s", "#2CA02C"),
        ("total", "总损失 L_total", "#D62728"),
    ]
    for c, (key, title, color) in enumerate(panels):
        ax = fig.add_subplot(gs[1, c])
        ax.plot(data["step"], data[key], color=color, linewidth=1.7)
        for st in [500, 1000, 2000]:
            idx = int(np.argmin(np.abs(data["step"] - st)))
            ax.scatter([data["step"][idx]], [data[key][idx]], color="black", s=22, zorder=5)
        ax.set_title(title, fontsize=9.8, fontweight="bold")
        ax.set_xlabel("Step")
        ax.grid(True, alpha=0.3, linestyle="--")

    fig.suptitle("基线实验 (r01) 不同迭代步数的视觉演化与四项损失曲线", fontsize=12.5, fontweight="bold")
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_fig7_content_layers(runs_dir: Path, out_path: Path) -> None:
    entries = [
        ("r01_c1_s1_init-content_lam2e5_c5", "五层内容损失 (r01)\nconv1_1..conv5_1"),
        ("r08_c1_s1_init-content_lam2e5_conv42", "单深层内容损失 (r08)\nconv4_2 (idx=21)"),
        ("r09_c1_s1_init-content_lam2e5_conv22", "单浅层内容损失 (r09)\nconv2_2 (idx=7)"),
    ]
    crop_roi = (0.28, 0.35, 0.72, 0.75)  # Columns + Harvard banners + steps
    fig, axes = plt.subplots(2, 3, figsize=(12.2, 6.2), constrained_layout=True)
    for c, (rid, label) in enumerate(entries):
        im = load_img(runs_dir / rid / "images" / "step_2000.png")
        axes[0, c].imshow(im)
        axes[0, c].set_title(label, fontsize=9.8, fontweight="bold")
        axes[0, c].set_xticks([])
        axes[0, c].set_yticks([])

        axes[1, c].imshow(crop_box(im, crop_roi))
        axes[1, c].set_title("局部放大（柱廊与旗帜边缘）", fontsize=9.2)
        axes[1, c].set_xticks([])
        axes[1, c].set_yticks([])

    fig.suptitle("内容特征层选择对比（C1–S1，λ=2×10^5，2000 步）", fontsize=12.5, fontweight="bold")
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_fig8_features_combined(runs_dir: Path, out_path: Path) -> None:
    feat_dir = runs_dir / "r01_c1_s1_init-content_lam2e5_c5" / "features"
    stats_meta = json.loads((feat_dir / "feature_stats.json").read_text(encoding="utf-8"))
    npz = np.load(feat_dir / "feature_maps.npz")

    layers = ["conv1_1", "conv3_1", "conv4_1"]
    cols = ["Content", "Style", "Step 0", "Step 500", "Step 1000", "Step 2000"]
    col_keys = [c.lower().replace(" ", "_") for c in cols]

    fig, axes = plt.subplots(6, 6, figsize=(13.2, 9.6), constrained_layout=True)
    row = 0
    for layer in layers:
        ch_list = stats_meta["selected_channels"][layer][:2]
        vabs_list = stats_meta["color_vabs"][layer][:2]
        for ch_idx in range(2):
            ch = ch_list[ch_idx]
            vabs = vabs_list[ch_idx]
            im = None
            for c_idx, (col_title, ckey) in enumerate(zip(cols, col_keys)):
                ax = axes[row, c_idx]
                fmap = npz[f"{ckey}__{layer}"][ch_idx]
                im = ax.imshow(fmap, cmap="RdBu_r", vmin=-vabs, vmax=vabs)
                ax.set_xticks([])
                ax.set_yticks([])
                if row == 0:
                    ax.set_title(col_title, fontsize=10.5, fontweight="bold")
                if c_idx == 0:
                    ax.set_ylabel(f"{layer}\nch {ch} (±{vabs:.1f})", fontsize=9.2, fontweight="bold")
            if im is not None:
                fig.colorbar(im, ax=axes[row, :], fraction=0.015, pad=0.01)
            row += 1

    fig.suptitle(
        "基线实验 (r01) 中间层 pre-ReLU 特征图跨时刻演化（每层代表性 2 通道，固定对称色标）",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_fig9_failure_case(runs_dir: Path, out_path: Path) -> None:
    r01 = load_img(runs_dir / "r01_c1_s1_init-content_lam2e5_c5" / "images" / "step_2000.png")
    r07 = load_img(runs_dir / "r07_c1_s1_init-content_lam5e6_c5" / "images" / "step_2000.png")
    r05 = load_img(runs_dir / "r05_c1_s1_init-noise_lam2e5_c5" / "images" / "step_2000.png")
    r08 = load_img(runs_dir / "r08_c1_s1_init-content_lam2e5_conv42" / "images" / "step_2000.png")

    sky_roi = (0.32, 0.02, 0.68, 0.36)
    crowd_roi = (0.35, 0.55, 0.70, 0.92)

    entries = [
        (r01, "基线 r01 (λ=2×10^5, 内容初始化)"),
        (r07, "过强风格 r07 (λ=5×10^6)：天空纹理侵入"),
        (r05, "噪声初始化 r05 (λ=2×10^5)：残余高频噪点"),
        (r08, "单深层 r08 (conv4_2)：细节融合与局部畸变"),
    ]
    fig, axes = plt.subplots(3, 4, figsize=(13.2, 8.2), constrained_layout=True)
    for c, (im, title) in enumerate(entries):
        axes[0, c].imshow(im)
        axes[0, c].set_title(title, fontsize=9.3, fontweight="bold")
        axes[1, c].imshow(crop_box(im, sky_roi))
        axes[2, c].imshow(crop_box(im, crowd_roi))
        for r in range(3):
            axes[r, c].set_xticks([])
            axes[r, c].set_yticks([])

    axes[0, 0].set_ylabel("全图 (400×267)", fontsize=9.5, fontweight="bold")
    axes[1, 0].set_ylabel("局部1：平坦天空区域", fontsize=9.5, fontweight="bold")
    axes[2, 0].set_ylabel("局部2：台阶与人群细节", fontsize=9.5, fontweight="bold")

    fig.suptitle("典型不理想区域与失败案例局部对比（相同图对 C1–S1）", fontsize=12.5, fontweight="bold")
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_fig10_coco_wikiart_grid(root: Path, out_path: Path) -> None:
    c_indices = [1, 2, 6]
    s_indices = [1, 2, 3, 4, 5]
    style_names = ["S1: Bruegel", "S2: Millais", "S3: Miro", "S4: Ciurlionis", "S5: Mondrian"]

    fig, axes = plt.subplots(len(c_indices) + 1, len(s_indices) + 1, figsize=(13.6, 8.0), constrained_layout=True)
    axes[0, 0].text(0.5, 0.5, "MS-COCO 内容图\n×\nWikiArt 风格图", ha="center", va="center", fontsize=10, fontweight="bold")
    axes[0, 0].axis("off")

    for col_i, (sj, sname) in enumerate(zip(s_indices, style_names), start=1):
        sp = root / "data" / "coco_wikiart" / "processed_256" / "style" / f"s{sj:02d}.png"
        axes[0, col_i].imshow(load_img(sp))
        axes[0, col_i].set_title(sname, fontsize=9.5, fontweight="bold")
        axes[0, col_i].set_xticks([])
        axes[0, col_i].set_yticks([])

    for row_i, ci in enumerate(c_indices, start=1):
        cp = root / "data" / "coco_wikiart" / "processed_256" / "content" / f"c{ci:02d}.png"
        axes[row_i, 0].imshow(load_img(cp))
        axes[row_i, 0].set_ylabel(f"COCO_{ci:02d}", fontsize=9.5, fontweight="bold")
        axes[row_i, 0].set_xticks([])
        axes[row_i, 0].set_yticks([])
        for col_i, sj in enumerate(s_indices, start=1):
            gp = root / "runs" / "coco_wikiart_50" / "images" / f"c{ci:02d}_s{sj:02d}.png"
            axes[row_i, col_i].imshow(load_img(gp))
            axes[row_i, col_i].set_xticks([])
            axes[row_i, col_i].set_yticks([])

    fig.suptitle("MS-COCO（10张）× WikiArt（5张）扩展实验代表性结果网格（Gatys 五层，256px，1000步）", fontsize=12, fontweight="bold")
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def make_fig11_styleid_comparison(root: Path, out_path: Path) -> None:
    rows = [
        (
            "C1–S1 (北斋)",
            root / "optional/styleid/results/core_pairs/inputs_512/c1_512.png",
            root / "optional/styleid/results/core_pairs/inputs_512/s1_512.png",
            root / "runs/r01_c1_s1_init-content_lam2e5_c5/images/step_2000.png",
            root / "optional/styleid/results/core_pairs/stylized/c1_s1_g75.png",
            root / "optional/styleid/results/core_pairs/stylized/c1_s1_g30.png",
        ),
        (
            "C1–S2 (修拉)",
            root / "optional/styleid/results/core_pairs/inputs_512/c1_512.png",
            root / "optional/styleid/results/core_pairs/inputs_512/s2_512.png",
            root / "runs/r02_c1_s2_init-content_lam2e5_c5/images/step_2000.png",
            root / "optional/styleid/results/core_pairs/stylized/c1_s2_g75.png",
            None,
        ),
        (
            "C1–S3 (梵高)",
            root / "optional/styleid/results/core_pairs/inputs_512/c1_512.png",
            root / "optional/styleid/results/core_pairs/inputs_512/s3_512.png",
            root / "runs/r03_c1_s3_init-content_lam2e5_c5/images/step_2000.png",
            root / "optional/styleid/results/core_pairs/stylized/c1_s3_g75.png",
            None,
        ),
    ]
    col_titles = [
        "内容图 (512×512 中心裁剪)",
        "风格图 (512×512 中心裁剪)",
        "Gatys VGG19 (400×267)",
        "StyleID SD1.4 (512×512, γ=0.75)",
        "StyleID 高风格 (γ=0.30) / COCO样本",
    ]
    fig, axes = plt.subplots(3, 5, figsize=(14.0, 7.6), constrained_layout=True)
    for r_idx, (label, cp, sp, gp, s75, s30) in enumerate(rows):
        imgs = [load_img(cp), load_img(sp), load_img(gp), load_img(s75)]
        if s30 is not None:
            imgs.append(load_img(s30))
        else:
            # Show a representative COCO x WikiArt StyleID result in col 5 for rows 2 & 3
            cw_path = (
                root / "optional/styleid/results/coco_wikiart_50/images/c02_s01.png"
                if r_idx == 1
                else root / "optional/styleid/results/coco_wikiart_50/images/c06_s05.png"
            )
            imgs.append(load_img(cw_path))

        for c_idx, im in enumerate(imgs):
            ax = axes[r_idx, c_idx]
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(col_titles[c_idx], fontsize=9.2, fontweight="bold")
            if c_idx == 0:
                ax.set_ylabel(label, fontsize=9.5, fontweight="bold")
            if c_idx == 4 and s30 is None:
                ax.set_xlabel("COCO_02×Bruegel" if r_idx == 1 else "COCO_06×Mondrian", fontsize=8.5)

    fig.suptitle("VGG19 优化方法（Gatys）与扩散模型注意力注入（StyleID SD1.4 fp16）定性对比", fontsize=12, fontweight="bold")
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    runs_dir = root / "runs"
    fig_dir = root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    make_fig1_pipeline(fig_dir / "fig1_architecture_pipeline.png")
    make_fig2_three_styles(runs_dir, fig_dir / "fig2_three_styles.png")
    make_fig3_three_inits(runs_dir, fig_dir / "fig3_three_inits.png")
    make_fig4_init_losses(runs_dir, fig_dir / "fig4_init_loss_curves.png")
    make_fig5_style_weights(runs_dir, fig_dir / "fig5_style_weights.png")
    make_fig6_iterations(runs_dir, fig_dir / "fig6_iterations_and_losses.png")
    make_fig7_content_layers(runs_dir, fig_dir / "fig7_content_layers.png")
    make_fig8_features_combined(runs_dir, fig_dir / "fig8_feature_maps_r01.png")
    make_fig9_failure_case(runs_dir, fig_dir / "fig9_failure_case.png")
    if (root / "runs" / "coco_wikiart_50" / "batch_summary.json").exists():
        make_fig10_coco_wikiart_grid(root, fig_dir / "fig10_coco_wikiart_grid.png")
    if (root / "optional" / "styleid" / "results" / "styleid_run_summary.json").exists():
        make_fig11_styleid_comparison(root, fig_dir / "fig11_styleid_comparison.png")
    print("Generated all figures in figures/")


if __name__ == "__main__":
    main()
