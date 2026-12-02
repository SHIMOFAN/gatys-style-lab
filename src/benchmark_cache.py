import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict

import torch

from losses import compute_losses, gram_matrix_normalized
from preprocess import prepare_content_and_style
from train import set_seed
from vgg_features import DEFAULT_FIVE_LAYER_INDICES, VGG19PreReLUExtractor


def run_bench_mode(
    cached: bool,
    content_t: torch.Tensor,
    style_t: torch.Tensor,
    extractor: VGG19PreReLUExtractor,
    device: torch.device,
    warmup_steps: int = 10,
    bench_steps: int = 100,
    seed: int = 2026,
) -> Dict[str, Any]:
    set_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    precompute_sec = 0.0
    target_content_feats = None
    target_style_grams = None

    if cached:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            cf = extractor(content_t)
            target_content_feats = {i: cf[i].detach() for i in DEFAULT_FIVE_LAYER_INDICES}
            sf = extractor(style_t)
            target_style_grams = {
                i: gram_matrix_normalized(sf[i]).detach() for i in DEFAULT_FIVE_LAYER_INDICES
            }
            del cf, sf
        torch.cuda.synchronize()
        precompute_sec = time.perf_counter() - t0

    def step_once(x_var: torch.Tensor, opt: torch.optim.Optimizer) -> Dict[str, float]:
        opt.zero_grad(set_to_none=True)
        if not cached:
            with torch.no_grad():
                cf = extractor(content_t)
                c_tgt = {i: cf[i].detach() for i in DEFAULT_FIVE_LAYER_INDICES}
                sf = extractor(style_t)
                s_tgt = {
                    i: gram_matrix_normalized(sf[i]).detach()
                    for i in DEFAULT_FIVE_LAYER_INDICES
                }
                del cf, sf
        else:
            c_tgt = target_content_feats
            s_tgt = target_style_grams

        gf = extractor(x_var)
        losses = compute_losses(
            gf, c_tgt, s_tgt, DEFAULT_FIVE_LAYER_INDICES, DEFAULT_FIVE_LAYER_INDICES, 200000.0
        )
        losses["total"].backward()
        opt.step()
        with torch.no_grad():
            x_var.clamp_(0.0, 1.0)
        return {k: float(v.item()) for k, v in losses.items()}

    # Warmup
    x_warm = content_t.clone().detach().requires_grad_(True)
    opt_warm = torch.optim.Adam([x_warm], lr=0.003, betas=(0.5, 0.999))
    for _ in range(warmup_steps):
        step_once(x_warm, opt_warm)

    # Timed benchmark
    set_seed(seed)
    x = content_t.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([x], lr=0.003, betas=(0.5, 0.999))
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    last_losses: Dict[str, float] = {}
    for _ in range(bench_steps):
        last_losses = step_once(x, opt)
    torch.cuda.synchronize()
    optim_sec = time.perf_counter() - t0

    peak_mib = float(torch.cuda.max_memory_allocated(device) / (1024.0**2))
    return {
        "cached": cached,
        "precompute_sec": round(precompute_sec, 6),
        "bench_steps": bench_steps,
        "optim_sec": round(optim_sec, 6),
        "avg_step_ms": round((optim_sec / bench_steps) * 1000.0, 4),
        "peak_memory_allocated_mib": round(peak_mib, 2),
        "final_losses": last_losses,
        "final_x": x.detach().clone(),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--max_side", type=int, default=400)
    args = p.parse_args()

    root = Path(__file__).resolve().parent.parent
    c1_path = root / "data" / "raw" / "c1_content.jpg"
    s1_path = root / "data" / "raw" / "s1_hokusai_24645.jpg"
    out_dir = root / "runs" / "bench_cache"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, content_t, style_t, prep_meta = prepare_content_and_style(
        c1_path, s1_path, max_side=args.max_side, device=device
    )
    extractor = VGG19PreReLUExtractor(DEFAULT_FIVE_LAYER_INDICES).to(device)

    res_uncached = run_bench_mode(False, content_t, style_t, extractor, device)
    res_cached = run_bench_mode(True, content_t, style_t, extractor, device)

    x_diff = float((res_uncached.pop("final_x") - res_cached.pop("final_x")).abs().max().item())
    loss_diff = {
        k: abs(res_uncached["final_losses"][k] - res_cached["final_losses"][k])
        for k in res_cached["final_losses"]
    }
    speedup = res_uncached["optim_sec"] / max(res_cached["optim_sec"], 1e-9)

    summary = {
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "max_side": args.max_side,
        "image_wh": prep_meta["content_final_wh"],
        "uncached": res_uncached,
        "cached": res_cached,
        "speedup_ratio": round(speedup, 3),
        "max_abs_x_diff": x_diff,
        "abs_loss_diff": loss_diff,
    }
    (out_dir / "cache_benchmark.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
