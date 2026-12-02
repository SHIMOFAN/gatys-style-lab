import argparse
import csv
import json
import random
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from feature_viz import FeatureEvolutionTracker, VIZ_LAYER_INDICES
from losses import compute_losses, gram_matrix_normalized
from preprocess import prepare_content_and_style, tensor01_to_pil
from vgg_features import (
    DEFAULT_FIVE_LAYER_INDICES,
    IDX_TO_LAYER_NAME,
    VGG19PreReLUExtractor,
    resolve_layer_indices,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_style_transfer(
    run_id: str,
    content_path: str | Path,
    style_path: str | Path,
    output_root: str | Path,
    max_side: int = 400,
    init_mode: str = "content",
    style_weight: float = 1000.0,
    content_layers: Optional[Iterable[str | int]] = None,
    style_layers: Optional[Iterable[str | int]] = None,
    total_steps: int = 2000,
    lr: float = 0.003,
    betas: Tuple[float, float] = (0.5, 0.999),
    seed: int = 2026,
    log_every: int = 10,
    snapshot_steps: Tuple[int, ...] = (0, 500, 1000, 2000),
    save_features: bool = False,
) -> Dict[str, Any]:
    wall_start = time.perf_counter()
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path(output_root) / run_id
    img_dir = run_dir / "images"
    tb_dir = run_dir / "tb"
    img_dir.mkdir(parents=True, exist_ok=True)
    tb_dir.mkdir(parents=True, exist_ok=True)

    c_indices = (
        resolve_layer_indices(content_layers)
        if content_layers is not None
        else list(DEFAULT_FIVE_LAYER_INDICES)
    )
    s_indices = (
        resolve_layer_indices(style_layers)
        if style_layers is not None
        else list(DEFAULT_FIVE_LAYER_INDICES)
    )
    all_indices = sorted(set(c_indices) | set(s_indices) | (set(VIZ_LAYER_INDICES) if save_features else set()))

    # Preprocess images
    content_proc, style_proc, content_t, style_t, prep_meta = prepare_content_and_style(
        content_path=content_path,
        style_path=style_path,
        max_side=max_side,
        device=device,
    )
    content_proc.save(img_dir / "input_content_processed.png")
    style_proc.save(img_dir / "input_style_processed.png")

    # Load frozen VGG19 extractor
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    extractor = VGG19PreReLUExtractor(target_indices=all_indices).to(device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    model_load_sec = time.perf_counter() - t0

    # Precompute fixed targets under no_grad()
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        content_feats_all = extractor(content_t)
        target_content_feats = {idx: content_feats_all[idx].detach() for idx in c_indices}
        style_feats_all = extractor(style_t)
        target_style_grams = {
            idx: gram_matrix_normalized(style_feats_all[idx]).detach() for idx in s_indices
        }
        feat_tracker: Optional[FeatureEvolutionTracker] = None
        if save_features:
            feat_tracker = FeatureEvolutionTracker(content_feats_all, style_feats_all)
        del content_feats_all, style_feats_all
    if device.type == "cuda":
        torch.cuda.synchronize()
    target_precompute_sec = time.perf_counter() - t0

    # Initialize optimization leaf tensor x in [0, 1] RGB
    if init_mode == "content":
        x_init = content_t.clone()
    elif init_mode == "style":
        x_init = style_t.clone()
    elif init_mode == "noise":
        x_init = torch.rand_like(content_t)
    else:
        raise ValueError(f"Unsupported init_mode: {init_mode}")

    x = x_init.detach().clone().requires_grad_(True)
    optimizer = torch.optim.Adam([x], lr=lr, betas=betas)

    writer = SummaryWriter(log_dir=str(tb_dir))
    csv_path = run_dir / "losses.csv"
    snapshot_set = set(snapshot_steps)
    snapshot_metrics: Dict[str, Dict[str, float]] = {}

    csv_file = open(csv_path, "w", newline="", encoding="utf-8")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["step", "content", "style_raw", "style_weighted", "total"])

    def record_snapshot_and_log(step_num: int, write_image: bool) -> None:
        with torch.no_grad():
            feats = extractor(x)
            loss_dict = compute_losses(
                gen_feats=feats,
                target_content_feats=target_content_feats,
                target_style_grams=target_style_grams,
                content_indices=c_indices,
                style_indices=s_indices,
                style_weight=style_weight,
            )
            vals = {k: float(v.item()) for k, v in loss_dict.items()}
            if feat_tracker is not None and step_num in snapshot_set:
                feat_tracker.record_step(step_num, feats)

        csv_writer.writerow(
            [step_num, vals["content"], vals["style_raw"], vals["style_weighted"], vals["total"]]
        )
        writer.add_scalar("loss/content", vals["content"], step_num)
        writer.add_scalar("loss/style_raw", vals["style_raw"], step_num)
        writer.add_scalar("loss/style_weighted", vals["style_weighted"], step_num)
        writer.add_scalar("loss/total", vals["total"], step_num)

        if write_image:
            pil_out = tensor01_to_pil(x)
            pil_out.save(img_dir / f"step_{step_num:04d}.png")
            snapshot_metrics[str(step_num)] = vals

    # Step 0 (before any update)
    if 0 in snapshot_set:
        record_snapshot_and_log(0, write_image=True)

    # Reset peak memory stats right before optimization loop
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    pure_optim_sec = 0.0
    if device.type == "cuda":
        torch.cuda.synchronize()
    seg_start = time.perf_counter()

    for step in range(1, total_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        gen_feats = extractor(x)
        losses = compute_losses(
            gen_feats=gen_feats,
            target_content_feats=target_content_feats,
            target_style_grams=target_style_grams,
            content_indices=c_indices,
            style_indices=s_indices,
            style_weight=style_weight,
        )
        losses["total"].backward()
        optimizer.step()
        with torch.no_grad():
            x.clamp_(0.0, 1.0)

        need_snapshot = step in snapshot_set
        need_log = (step % log_every == 0) and not need_snapshot

        if need_snapshot or need_log:
            if device.type == "cuda":
                torch.cuda.synchronize()
            pure_optim_sec += time.perf_counter() - seg_start
            # Evaluate post-step & post-clamp losses under no_grad() so every logged step aligns with clamped x
            record_snapshot_and_log(step, write_image=need_snapshot)
            if device.type == "cuda":
                torch.cuda.synchronize()
            seg_start = time.perf_counter()

    if device.type == "cuda":
        torch.cuda.synchronize()
    pure_optim_sec += time.perf_counter() - seg_start

    csv_file.close()
    writer.flush()
    writer.close()

    if feat_tracker is not None:
        feat_tracker.save_all(run_dir / "features")

    peak_alloc_mib = (
        float(torch.cuda.max_memory_allocated(device) / (1024.0**2))
        if device.type == "cuda"
        else 0.0
    )
    peak_reserved_mib = (
        float(torch.cuda.max_memory_reserved(device) / (1024.0**2))
        if device.type == "cuda"
        else 0.0
    )
    total_wall_sec = time.perf_counter() - wall_start

    project_root = Path(__file__).resolve().parent.parent

    def to_rel_posix(p: str | Path) -> str:
        try:
            return Path(p).resolve().relative_to(project_root.resolve()).as_posix()
        except ValueError:
            return Path(p).as_posix()

    resolved_config = {
        "run_id": run_id,
        "content_path": to_rel_posix(content_path),
        "style_path": to_rel_posix(style_path),
        "max_side": max_side,
        "preprocessing": prep_meta,
        "init_mode": init_mode,
        "noise_distribution": "U(0, 1)" if init_mode == "noise" else None,
        "vgg_weights": "VGG19_Weights.IMAGENET1K_V1",
        "extract_position": "pre-ReLU (inplace=False + clone)",
        "content_layers": [
            {"index": i, "name": IDX_TO_LAYER_NAME[i]} for i in c_indices
        ],
        "style_layers": [
            {"index": i, "name": IDX_TO_LAYER_NAME[i]} for i in s_indices
        ],
        "style_weight": style_weight,
        "loss_formula": "L = L_c + lambda * L_s; Gram_norm = G / (C * H * W); MSE mean reduction",
        "optimizer": "Adam",
        "lr": lr,
        "betas": list(betas),
        "total_steps": total_steps,
        "seed": seed,
        "log_every": log_every,
        "snapshot_steps": list(snapshot_steps),
        "save_features": save_features,
    }
    timing_memory = {
        "run_id": run_id,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "cuda_available": torch.cuda.is_available(),
        "image_wh": prep_meta["content_final_wh"],
        "total_steps": total_steps,
        "model_load_sec": round(model_load_sec, 4),
        "target_precompute_sec": round(target_precompute_sec, 4),
        "pure_optim_sec": round(pure_optim_sec, 4),
        "avg_step_ms": round((pure_optim_sec / max(1, total_steps)) * 1000.0, 4),
        "total_wall_sec": round(total_wall_sec, 4),
        "io_included_in_pure_optim": False,
        "reset_peak_memory_point": "Immediately before optimization step 1, after target precompute & step 0 snapshot",
        "peak_memory_allocated_mib": round(peak_alloc_mib, 2),
        "peak_memory_reserved_mib": round(peak_reserved_mib, 2),
    }

    (run_dir / "config_resolved.json").write_text(
        json.dumps(resolved_config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (run_dir / "snapshot_metrics.json").write_text(
        json.dumps(snapshot_metrics, indent=2), encoding="utf-8"
    )
    (run_dir / "timing_memory.json").write_text(
        json.dumps(timing_memory, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "config": resolved_config,
        "snapshots": snapshot_metrics,
        "timing_memory": timing_memory,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Course-adapted Gatys Neural Style Transfer")
    p.add_argument("--run_id", required=True)
    p.add_argument("--content_path", required=True)
    p.add_argument("--style_path", required=True)
    p.add_argument("--output_root", default="runs")
    p.add_argument("--max_side", type=int, default=400)
    p.add_argument("--init_mode", choices=["content", "style", "noise"], default="content")
    p.add_argument("--style_weight", type=float, default=1000.0)
    p.add_argument("--content_layers", nargs="+", default=["conv1_1", "conv2_1", "conv3_1", "conv4_1", "conv5_1"])
    p.add_argument("--style_layers", nargs="+", default=["conv1_1", "conv2_1", "conv3_1", "conv4_1", "conv5_1"])
    p.add_argument("--total_steps", type=int, default=2000)
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--save_features", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    res = run_style_transfer(
        run_id=args.run_id,
        content_path=args.content_path,
        style_path=args.style_path,
        output_root=args.output_root,
        max_side=args.max_side,
        init_mode=args.init_mode,
        style_weight=args.style_weight,
        content_layers=args.content_layers,
        style_layers=args.style_layers,
        total_steps=args.total_steps,
        lr=args.lr,
        seed=args.seed,
        save_features=args.save_features,
    )
    print(json.dumps(res["timing_memory"], indent=2))
