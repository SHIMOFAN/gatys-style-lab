import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from PIL import Image
from torchvision.transforms import Compose, Resize, ToTensor

ROOT = Path(__file__).resolve().parent.parent
STYLEID_EVAL_DIR = ROOT / "evaluation" / "styleid_eval"
sys.path.insert(0, str(STYLEID_EVAL_DIR))

import eval_artfid  # noqa: E402
import image_metrics  # noqa: E402
import inception  # noqa: E402
import utils  # noqa: E402


def load_img_tensor(path: Path, resize_short_512: bool) -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    tf = Compose([Resize(512), ToTensor()]) if resize_short_512 else ToTensor()
    return tf(img).unsqueeze(0)


def compute_lpips_pair(
    lpips_model: image_metrics.LPIPS,
    gen_path: Path,
    content_path: Path,
    device: torch.device,
) -> float:
    x = load_img_tensor(gen_path, resize_short_512=True).to(device)
    y = load_img_tensor(content_path, resize_short_512=True).to(device)
    with torch.no_grad():
        val = lpips_model(x, y)
    return float(val.mean().item())


def compute_cfsd_pair(
    patch_simi: image_metrics.PatchSimi,
    gen_path: Path,
    content_path: Path,
    device: torch.device,
) -> float:
    x = load_img_tensor(gen_path, resize_short_512=False).to(device)
    y = load_img_tensor(content_path, resize_short_512=False).to(device)
    assert x.shape == y.shape, f"CFSD requires identical shapes, got {x.shape} vs {y.shape}"
    with torch.no_grad():
        # StyleID PatchSimi forward(input=stylized, target=content)
        val = patch_simi(x, y)
    return float(val.item())


def compute_frechet_distance_compat(
    mu1: np.ndarray,
    sigma1: np.ndarray,
    mu2: np.ndarray,
    sigma2: np.ndarray,
    eps: float = 1e-6,
) -> float:
    from scipy import linalg

    mu1 = np.atleast_1d(mu1)
    mu2 = np.atleast_1d(mu2)
    sigma1 = np.atleast_2d(sigma1)
    sigma2 = np.atleast_2d(sigma2)
    diff = mu1 - mu2
    covmean = linalg.sqrtm(sigma1.dot(sigma2))
    if not np.isfinite(covmean).all():
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            m = np.max(np.abs(covmean.imag))
            raise ValueError(f"Imaginary component {m}")
        covmean = covmean.real
    tr_covmean = np.trace(covmean)
    return float(diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * tr_covmean)


def compute_fid_art(
    stylized_paths: List[Path],
    style_paths: List[Path],
    inc_model: inception.Inception3,
    device: torch.device,
) -> float:
    act_gen = eval_artfid.get_activations(
        [str(p) for p in stylized_paths], inc_model, batch_size=len(stylized_paths), device=device, num_workers=0
    )
    act_sty = eval_artfid.get_activations(
        [str(p) for p in style_paths], inc_model, batch_size=len(style_paths), device=device, num_workers=0
    )
    mu1, sigma1 = np.mean(act_gen, axis=0), np.cov(act_gen, rowvar=False)
    mu2, sigma2 = np.mean(act_sty, axis=0), np.cov(act_sty, rowvar=False)
    return compute_frechet_distance_compat(mu1, sigma1, mu2, sigma2)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs_dir = ROOT / "runs"
    results_dir = ROOT / "evaluation" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((ROOT / "configs" / "matrix_9runs.json").read_text(encoding="utf-8"))
    run_ids = [r["run_id"] for r in cfg["runs"]]

    # Build pair manifest
    pair_manifest: List[Dict[str, Any]] = []
    for item in cfg["runs"]:
        rid = item["run_id"]
        img_dir = runs_dir / rid / "images"
        pair_manifest.append(
            {
                "run_id": rid,
                "purpose": item["purpose"],
                "init_mode": item["init_mode"],
                "style_weight": item["style_weight"],
                "content_layers": item["content_layers"],
                "content_processed": str((img_dir / "input_content_processed.png").relative_to(ROOT)),
                "style_processed": str((img_dir / "input_style_processed.png").relative_to(ROOT)),
                "stylized_500": str((img_dir / "step_0500.png").relative_to(ROOT)),
                "stylized_1000": str((img_dir / "step_1000.png").relative_to(ROOT)),
                "stylized_2000": str((img_dir / "step_2000.png").relative_to(ROOT)),
            }
        )
    (ROOT / "evaluation" / "pair_manifest.json").write_text(
        json.dumps(pair_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("Loading LPIPS (AlexNet) and PatchSimi (VGG19 relu3_1)...")
    lpips_model = image_metrics.LPIPS().to(device).eval()
    patch_simi = image_metrics.PatchSimi(device=device).to(device).eval()

    # 1. Per-image LPIPS and CFSD
    per_image_rows: List[Dict[str, Any]] = []
    for idx, entry in enumerate(pair_manifest):
        steps_to_eval = [500, 1000, 2000] if idx < 3 else [2000]
        c_path = ROOT / entry["content_processed"]
        for step in steps_to_eval:
            g_path = ROOT / entry[f"stylized_{step}"]
            lp_val = compute_lpips_pair(lpips_model, g_path, c_path, device)
            cf_val = compute_cfsd_pair(patch_simi, g_path, c_path, device)
            per_image_rows.append(
                {
                    "run_id": entry["run_id"],
                    "step": step,
                    "lpips_alex": round(lp_val, 6),
                    "cfsd_relu3_1": round(cf_val, 6),
                }
            )
            print(f"  {entry['run_id']} @ step {step}: LPIPS={lp_val:.4f}, CFSD={cf_val:.4f}")

    per_img_csv = results_dir / "per_image_metrics.csv"
    with open(per_img_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["run_id", "step", "lpips_alex", "cfsd_relu3_1"])
        w.writeheader()
        w.writerows(per_image_rows)

    # 2. Group FID_art and ArtFID on {r01, r02, r03} at steps 500, 1000, 2000
    print("\nLoading Art-Domain Inception3 checkpoint...")
    ckpt_dir = ROOT / "evaluation" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / "art_inception.pth"
    if not ckpt_path.exists():
        utils.download(eval_artfid.CKPT_URL, str(ckpt_dir))
        downloaded = ckpt_dir / "art_fid" / "art_inception.pth"
        if downloaded.exists():
            downloaded.replace(ckpt_path)
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    inc_model = inception.Inception3().to(device)
    inc_model.load_state_dict(ckpt, strict=False)
    inc_model.eval()

    group_entries = pair_manifest[:3]
    style_paths = [ROOT / e["style_processed"] for e in group_entries]

    group_rows: List[Dict[str, Any]] = []
    for step in [500, 1000, 2000]:
        gen_paths = [ROOT / e[f"stylized_{step}"] for e in group_entries]
        lp_vals = [
            r["lpips_alex"]
            for r in per_image_rows
            if r["step"] == step and r["run_id"] in {e["run_id"] for e in group_entries}
        ]
        cf_vals = [
            r["cfsd_relu3_1"]
            for r in per_image_rows
            if r["step"] == step and r["run_id"] in {e["run_id"] for e in group_entries}
        ]
        lp_mean = float(np.mean(lp_vals))
        cf_mean = float(np.mean(cf_vals))
        fid_art = compute_fid_art(gen_paths, style_paths, inc_model, device)
        artfid = (1.0 + lp_mean) * (1.0 + fid_art)
        row = {
            "group": "r01_r02_r03_n3",
            "step": step,
            "n_samples": 3,
            "lpips_mean": round(lp_mean, 6),
            "cfsd_mean": round(cf_mean, 6),
            "fid_art": round(fid_art, 6),
            "artfid": round(artfid, 6),
        }
        group_rows.append(row)
        print(f"  Group @ step {step}: LPIPS_mean={lp_mean:.4f}, FID_art={fid_art:.4f}, ArtFID={artfid:.4f}, CFSD_mean={cf_mean:.4f}")

    grp_csv = results_dir / "group_artfid_metrics.csv"
    with open(grp_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["group", "step", "n_samples", "lpips_mean", "cfsd_mean", "fid_art", "artfid"],
        )
        w.writeheader()
        w.writerows(group_rows)

    summary = {
        "protocol": "StyleID d4ea655d (eval_artfid.py --mode art_fid --content_metric lpips)",
        "small_sample_note": "n=3 yields sample covariance rank <= 2 in 2048-D Inception space; FID_art and ArtFID are pipeline checks only.",
        "per_image": per_image_rows,
        "group_artfid": group_rows,
    }
    (results_dir / "eval_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\nSaved evaluation results to evaluation/results/")


if __name__ == "__main__":
    main()
