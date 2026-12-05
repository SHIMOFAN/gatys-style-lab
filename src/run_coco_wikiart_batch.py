import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from losses import compute_losses, gram_matrix_normalized
from preprocess import (
    load_rgb_image,
    pil_to_tensor01,
    resize_cover_and_center_crop,
    resize_long_edge,
    tensor01_to_pil,
)
from train import set_seed
from vgg_features import DEFAULT_FIVE_LAYER_INDICES, VGG19PreReLUExtractor


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    manifest_path = root / "data" / "coco_wikiart" / "manifest_10x5.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    proc_dir = root / "data" / "coco_wikiart" / "processed_256"
    proc_c_dir = proc_dir / "content"
    proc_s_dir = proc_dir / "style"
    proc_c_dir.mkdir(parents=True, exist_ok=True)
    proc_s_dir.mkdir(parents=True, exist_ok=True)

    out_dir = root / "runs" / "coco_wikiart_50"
    img_dir = out_dir / "images"
    pair_log_dir = out_dir / "pair_logs"
    img_dir.mkdir(parents=True, exist_ok=True)
    pair_log_dir.mkdir(parents=True, exist_ok=True)

    max_side = 256
    style_weight = 200000.0
    total_steps = 1000
    lr = 0.003
    betas = (0.5, 0.999)
    seed = 2026

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    extractor = VGG19PreReLUExtractor(DEFAULT_FIVE_LAYER_INDICES).to(device)

    # Pre-process and cache all 10 content targets
    content_items: List[Dict[str, Any]] = []
    for idx, c_rec in enumerate(manifest["content"], start=1):
        c_raw = load_rgb_image(root / c_rec["local_raw_path"])
        c_proc = resize_long_edge(c_raw, max_side=max_side)
        c_proc_path = proc_c_dir / f"c{idx:02d}.png"
        c_proc.save(c_proc_path)
        c_t = pil_to_tensor01(c_proc).to(device)
        with torch.no_grad():
            c_feats = {
                k: v.detach() for k, v in extractor(c_t).items()
            }
        content_items.append(
            {
                "idx": idx,
                "key": c_rec["key"],
                "wh": [c_proc.width, c_proc.height],
                "tensor": c_t,
                "feats": c_feats,
                "proc_rel": str(c_proc_path.relative_to(root).as_posix()),
            }
        )

    # Save canonical 256px square-ish style references for FID_art evaluation
    style_raw_imgs = []
    for jdx, s_rec in enumerate(manifest["style"], start=1):
        s_raw = load_rgb_image(root / s_rec["local_raw_path"])
        s_ref = resize_long_edge(s_raw, max_side=max_side)
        s_ref_path = proc_s_dir / f"s{jdx:02d}.png"
        s_ref.save(s_ref_path)
        style_raw_imgs.append(
            {
                "idx": jdx,
                "key": s_rec["key"],
                "raw_pil": s_raw,
                "ref_rel": str(s_ref_path.relative_to(root).as_posix()),
            }
        )

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    pair_records: List[Dict[str, Any]] = []
    total_pairs = len(content_items) * len(style_raw_imgs)
    batch_wall_start = time.perf_counter()

    for c_item in content_items:
        w_c, h_c = c_item["wh"]
        for s_item in style_raw_imgs:
            pair_id = f"c{c_item['idx']:02d}_s{s_item['idx']:02d}"
            out_img_path = img_dir / f"{pair_id}.png"
            pair_log_path = pair_log_dir / f"{pair_id}.json"
            if out_img_path.exists() and pair_log_path.exists():
                rec = json.loads(pair_log_path.read_text(encoding="utf-8"))
                pair_records.append(rec)
                print(f"  [{len(pair_records):02d}/{total_pairs}] {pair_id} (cached)")
                continue

            s_aligned, _ = resize_cover_and_center_crop(
                s_item["raw_pil"], target_w=w_c, target_h=h_c
            )
            s_t = pil_to_tensor01(s_aligned).to(device)
            with torch.no_grad():
                sf = extractor(s_t)
                s_grams = {
                    k: gram_matrix_normalized(sf[k]).detach()
                    for k in DEFAULT_FIVE_LAYER_INDICES
                }
                del sf

            set_seed(seed)
            x = c_item["tensor"].clone().detach().requires_grad_(True)
            opt = torch.optim.Adam([x], lr=lr, betas=betas)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            for _ in range(total_steps):
                opt.zero_grad(set_to_none=True)
                gf = extractor(x)
                losses = compute_losses(
                    gf,
                    c_item["feats"],
                    s_grams,
                    DEFAULT_FIVE_LAYER_INDICES,
                    DEFAULT_FIVE_LAYER_INDICES,
                    style_weight,
                )
                losses["total"].backward()
                opt.step()
                with torch.no_grad():
                    x.clamp_(0.0, 1.0)

            if device.type == "cuda":
                torch.cuda.synchronize()
            pure_sec = time.perf_counter() - t0

            with torch.no_grad():
                final_losses = compute_losses(
                    extractor(x),
                    c_item["feats"],
                    s_grams,
                    DEFAULT_FIVE_LAYER_INDICES,
                    DEFAULT_FIVE_LAYER_INDICES,
                    style_weight,
                )
                vals = {k: float(v.item()) for k, v in final_losses.items()}

            out_img_path = img_dir / f"{pair_id}.png"
            tensor01_to_pil(x).save(out_img_path)

            rec = {
                "pair_id": pair_id,
                "content_key": c_item["key"],
                "style_key": s_item["key"],
                "image_wh": [w_c, h_c],
                "content_proc": c_item["proc_rel"],
                "style_ref": s_item["ref_rel"],
                "stylized_path": str(out_img_path.relative_to(root).as_posix()),
                "pure_optim_sec": round(pure_sec, 4),
                "avg_step_ms": round((pure_sec / total_steps) * 1000.0, 4),
                "final_losses": vals,
            }
            pair_log_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
            pair_records.append(rec)
            print(
                f"  [{len(pair_records):02d}/{total_pairs}] {pair_id} ({w_c}x{h_c}): "
                f"pure={pure_sec:.2f}s, total_loss={vals['total']:.2f}"
            )

    batch_wall_sec = time.perf_counter() - batch_wall_start
    peak_alloc_mib = (
        float(torch.cuda.max_memory_allocated(device) / (1024.0**2))
        if device.type == "cuda"
        else 0.0
    )

    summary = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "max_side": max_side,
        "total_steps": total_steps,
        "style_weight": style_weight,
        "optimizer": "Adam",
        "lr": lr,
        "betas": list(betas),
        "seed": seed,
        "num_pairs": len(pair_records),
        "batch_wall_sec": round(batch_wall_sec, 2),
        "mean_pair_pure_sec": round(
            float(np.mean([r["pure_optim_sec"] for r in pair_records])), 4
        ),
        "mean_step_ms": round(
            float(np.mean([r["avg_step_ms"] for r in pair_records])), 4
        ),
        "peak_memory_allocated_mib": round(peak_alloc_mib, 2),
        "pairs": pair_records,
    }
    (out_dir / "batch_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        f"\nCompleted 50-pair Gatys batch in {batch_wall_sec:.2f}s, "
        f"peak VRAM={peak_alloc_mib:.2f} MiB"
    )


if __name__ == "__main__":
    main()
