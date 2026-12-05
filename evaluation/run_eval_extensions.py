import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
STYLEID_EVAL_DIR = ROOT / "evaluation" / "styleid_eval"
sys.path.insert(0, str(STYLEID_EVAL_DIR))
sys.path.insert(0, str(ROOT / "evaluation"))

import eval_artfid  # noqa: E402
import image_metrics  # noqa: E402
import inception  # noqa: E402
from run_eval import compute_cfsd_pair, compute_fid_art, compute_lpips_pair  # noqa: E402


def eval_pair_set(
    pairs: List[Dict[str, str]],
    unique_style_paths: List[Path],
    lpips_model: image_metrics.LPIPS,
    patch_simi: image_metrics.PatchSimi,
    inc_model: inception.Inception3,
    device: torch.device,
    label: str,
) -> Dict[str, Any]:
    lp_vals, cf_vals, gen_paths = [], [], []
    per_pair = []
    for item in pairs:
        g_path = ROOT / item["stylized_path"]
        c_path = ROOT / item["content_path"]
        lp = compute_lpips_pair(lpips_model, g_path, c_path, device)
        cf = compute_cfsd_pair(patch_simi, g_path, c_path, device)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        lp_vals.append(lp)
        cf_vals.append(cf)
        gen_paths.append(g_path)
        per_pair.append(
            {
                "pair_id": item["pair_id"],
                "lpips_alex": round(lp, 6),
                "cfsd_relu3_1": round(cf, 6),
            }
        )

    lp_mean = float(np.mean(lp_vals))
    lp_std = float(np.std(lp_vals))
    cf_mean = float(np.mean(cf_vals))
    cf_std = float(np.std(cf_vals))
    fid_art = compute_fid_art(gen_paths, unique_style_paths, inc_model, device)
    artfid = (1.0 + lp_mean) * (1.0 + fid_art)
    print(
        f"  [{label}] n={len(pairs)} (styles={len(unique_style_paths)}): "
        f"LPIPS={lp_mean:.4f}±{lp_std:.4f}, CFSD={cf_mean:.4f}±{cf_std:.4f}, "
        f"FID_art={fid_art:.4f}, ArtFID={artfid:.4f}"
    )
    return {
        "label": label,
        "n_stylized": len(pairs),
        "n_unique_styles": len(unique_style_paths),
        "lpips_mean": round(lp_mean, 6),
        "lpips_std": round(lp_std, 6),
        "cfsd_mean": round(cf_mean, 6),
        "cfsd_std": round(cf_std, 6),
        "fid_art": round(fid_art, 6),
        "artfid": round(artfid, 6),
        "per_pair": per_pair,
    }


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lpips_model = image_metrics.LPIPS().to(device).eval()
    patch_simi = image_metrics.PatchSimi(device=device).to(device).eval()

    ckpt_path = ROOT / "evaluation" / "checkpoints" / "art_inception.pth"
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    inc_model = inception.Inception3().to(device)
    inc_model.load_state_dict(ckpt, strict=False)
    inc_model.eval()

    # 1. Gatys 50-pair (10 MS-COCO x 5 WikiArt, 256px, 1000 steps)
    gatys_batch = json.loads(
        (ROOT / "runs" / "coco_wikiart_50" / "batch_summary.json").read_text(encoding="utf-8")
    )
    gatys_pairs = [
        {
            "pair_id": p["pair_id"],
            "stylized_path": p["stylized_path"],
            "content_path": p["content_proc"],
        }
        for p in gatys_batch["pairs"]
    ]
    gatys_styles = sorted(
        (ROOT / "data" / "coco_wikiart" / "processed_256" / "style").glob("s*.png")
    )
    gatys_res = eval_pair_set(
        gatys_pairs,
        gatys_styles,
        lpips_model,
        patch_simi,
        inc_model,
        device,
        label="Gatys_COCO_WikiArt_50 (max_side=256, 1000 steps)",
    )
    (ROOT / "evaluation" / "results" / "coco_wikiart_gatys_metrics.json").write_text(
        json.dumps(gatys_res, indent=2), encoding="utf-8"
    )

    # 2. StyleID Diffusion (512x512, SD1.4 fp16, 50 DDIM steps)
    styleid_root = ROOT / "optional" / "styleid"
    sid_summary = json.loads(
        (styleid_root / "results" / "styleid_run_summary.json").read_text(encoding="utf-8")
    )

    # 2a. Core pairs (C1-S1/S2/S3 at gamma=0.75)
    core_pairs = [
        {
            "pair_id": r["pair_id"],
            "stylized_path": r["stylized_path"],
            "content_path": "optional/styleid/results/core_pairs/inputs_512/c1_512.png",
        }
        for r in sid_summary["core_pairs"]
        if r["gamma"] == 0.75
    ]
    core_styles = [
        styleid_root / "results" / "core_pairs" / "inputs_512" / f"{k}_512.png"
        for k in ("s1", "s2", "s3")
    ]
    sid_core_res = eval_pair_set(
        core_pairs,
        core_styles,
        lpips_model,
        patch_simi,
        inc_model,
        device,
        label="StyleID_Core_3 (512x512, gamma=0.75)",
    )

    # Also compute per-image LPIPS/CFSD for high-style gamma=0.30 C1-S1
    g30 = next((r for r in sid_summary["core_pairs"] if r["gamma"] == 0.30), None)
    g30_metrics = None
    if g30:
        c1_512 = styleid_root / "results" / "core_pairs" / "inputs_512" / "c1_512.png"
        g30_path = ROOT / g30["stylized_path"]
        g30_metrics = {
            "pair_id": g30["pair_id"],
            "gamma": 0.30,
            "lpips_alex": round(compute_lpips_pair(lpips_model, g30_path, c1_512, device), 6),
            "cfsd_relu3_1": round(compute_cfsd_pair(patch_simi, g30_path, c1_512, device), 6),
        }

    # 2b. 50 MS-COCO x WikiArt pairs (512x512)
    cw_pairs = [
        {
            "pair_id": p["pair_id"],
            "stylized_path": p["stylized_path"],
            "content_path": f"optional/styleid/results/coco_wikiart_50/inputs_512_content/{p['pair_id'][:3]}.png",
        }
        for p in sid_summary["coco_wikiart_50"]["pairs"]
    ]
    cw_styles = sorted(
        (styleid_root / "results" / "coco_wikiart_50" / "inputs_512_style").glob("s*.png")
    )
    sid_cw_res = eval_pair_set(
        cw_pairs,
        cw_styles,
        lpips_model,
        patch_simi,
        inc_model,
        device,
        label="StyleID_COCO_WikiArt_50 (512x512, gamma=0.75)",
    )

    sid_out = {
        "protocol": "StyleID d4ea655d (eval_artfid.py --mode art_fid --content_metric lpips)",
        "core_pairs": sid_core_res,
        "core_c1_s1_gamma30": g30_metrics,
        "coco_wikiart_50": sid_cw_res,
    }
    (styleid_root / "results" / "styleid_metrics.json").write_text(
        json.dumps(sid_out, indent=2), encoding="utf-8"
    )
    print("Saved evaluation/results/coco_wikiart_gatys_metrics.json and optional/styleid/results/styleid_metrics.json")


if __name__ == "__main__":
    main()
