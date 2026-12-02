import json
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from losses import compute_losses, gram_matrix_normalized
from preprocess import (
    pil_to_tensor01,
    prepare_content_and_style,
    tensor01_to_pil,
)
from vgg_features import (
    DEFAULT_FIVE_LAYER_INDICES,
    IDX_TO_LAYER_NAME,
    VGG19PreReLUExtractor,
)


def benchmark_resolution(
    content_path: Path,
    style_path: Path,
    max_side: int,
    device: torch.device,
    warmup_steps: int = 10,
    bench_steps: int = 100,
) -> Dict[str, Any]:
    _, _, content_t, style_t, prep_meta = prepare_content_and_style(
        content_path, style_path, max_side=max_side, device=device
    )
    extractor = VGG19PreReLUExtractor(DEFAULT_FIVE_LAYER_INDICES).to(device)
    with torch.no_grad():
        c_feats = extractor(content_t)
        s_feats = extractor(style_t)
        s_grams = {i: gram_matrix_normalized(s_feats[i]).detach() for i in DEFAULT_FIVE_LAYER_INDICES}
        del s_feats

    x = content_t.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([x], lr=0.003, betas=(0.5, 0.999))

    for _ in range(warmup_steps):
        opt.zero_grad(set_to_none=True)
        gf = extractor(x)
        losses = compute_losses(gf, c_feats, s_grams, DEFAULT_FIVE_LAYER_INDICES, DEFAULT_FIVE_LAYER_INDICES, 1000.0)
        losses["total"].backward()
        opt.step()
        with torch.no_grad():
            x.clamp_(0.0, 1.0)

    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(bench_steps):
        opt.zero_grad(set_to_none=True)
        gf = extractor(x)
        losses = compute_losses(gf, c_feats, s_grams, DEFAULT_FIVE_LAYER_INDICES, DEFAULT_FIVE_LAYER_INDICES, 1000.0)
        losses["total"].backward()
        opt.step()
        with torch.no_grad():
            x.clamp_(0.0, 1.0)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    peak_alloc_mib = (
        float(torch.cuda.max_memory_allocated(device) / (1024.0**2))
        if device.type == "cuda"
        else 0.0
    )
    avg_step_ms = (elapsed / bench_steps) * 1000.0
    est_9runs_min = (avg_step_ms / 1000.0) * 18000.0 / 60.0
    return {
        "max_side": max_side,
        "image_wh": prep_meta["content_final_wh"],
        "bench_steps": bench_steps,
        "elapsed_sec": round(elapsed, 4),
        "avg_step_ms": round(avg_step_ms, 4),
        "est_18000_steps_min": round(est_9runs_min, 2),
        "peak_memory_allocated_mib": round(peak_alloc_mib, 2),
    }


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    c1_path = root / "data" / "raw" / "c1_content.jpg"
    s1_path = root / "data" / "raw" / "s1_hokusai_24645.jpg"
    out_dir = root / "runs" / "sanity_check"
    out_dir.mkdir(parents=True, exist_ok=True)

    assert torch.cuda.is_available(), "CUDA must be available for formal GPU checks."
    device = torch.device("cuda")

    # 1. Non-square shape & RGB round-trip check
    c_proc, s_proc, c_t, s_t, prep_meta = prepare_content_and_style(
        c1_path, s1_path, max_side=256, device=device
    )
    w_c, h_c = c_proc.size
    assert w_c != h_c, f"Expected non-square content image, got {w_c}x{h_c}"
    assert tuple(c_t.shape) == (1, 3, h_c, w_c), f"Unexpected content tensor shape: {c_t.shape}"
    assert tuple(s_t.shape) == (1, 3, h_c, w_c), f"Unexpected style tensor shape: {s_t.shape}"

    rt_pil = tensor01_to_pil(c_t)
    rt_t = pil_to_tensor01(rt_pil).to(device)
    max_rt_err = float((c_t - rt_t).abs().max().item())
    assert max_rt_err <= (1.0 / 255.0 + 1e-6), f"RGB round-trip error too large: {max_rt_err}"

    # 2. Pre-ReLU negative values check
    extractor = VGG19PreReLUExtractor(DEFAULT_FIVE_LAYER_INDICES).to(device)
    with torch.no_grad():
        c_feats = extractor(c_t)
        s_feats = extractor(s_t)
        s_grams = {i: gram_matrix_normalized(s_feats[i]).detach() for i in DEFAULT_FIVE_LAYER_INDICES}

    layer_min_vals: Dict[str, float] = {}
    for idx in DEFAULT_FIVE_LAYER_INDICES:
        min_val = float(c_feats[idx].min().item())
        layer_min_vals[IDX_TO_LAYER_NAME[idx]] = min_val
        assert min_val < 0.0, f"Layer {IDX_TO_LAYER_NAME[idx]} has no negative values ({min_val}); ReLU may be inplace!"

    # 3. Step-0 loss checks (content init L_c ~ 0, style init L_s ~ 0)
    with torch.no_grad():
        lc_init = compute_losses(
            extractor(c_t), c_feats, s_grams, DEFAULT_FIVE_LAYER_INDICES, DEFAULT_FIVE_LAYER_INDICES, 1000.0
        )
        ls_init = compute_losses(
            extractor(s_t), c_feats, s_grams, DEFAULT_FIVE_LAYER_INDICES, DEFAULT_FIVE_LAYER_INDICES, 1000.0
        )
    lc0 = float(lc_init["content"].item())
    ls0 = float(ls_init["style_raw"].item())
    assert lc0 < 1e-6, f"Content init step-0 L_c should be ~0, got {lc0}"
    assert ls0 < 1e-6, f"Style init step-0 L_s should be ~0, got {ls0}"

    # 4. 1-step gradient check
    x = c_t.clone().detach().requires_grad_(True)
    x_before = x.detach().clone()
    opt = torch.optim.Adam([x], lr=0.003, betas=(0.5, 0.999))
    opt.zero_grad(set_to_none=True)
    gf = extractor(x)
    losses = compute_losses(gf, c_feats, s_grams, DEFAULT_FIVE_LAYER_INDICES, DEFAULT_FIVE_LAYER_INDICES, 1000.0)
    losses["total"].backward()

    assert x.grad is not None and torch.isfinite(x.grad).all() and float(x.grad.abs().max().item()) > 0.0
    for name, p in extractor.named_parameters():
        assert not p.requires_grad, f"VGG param {name} has requires_grad=True"
        assert p.grad is None, f"VGG param {name} has non-None grad"

    opt.step()
    with torch.no_grad():
        x.clamp_(0.0, 1.0)
    pixel_delta = float((x - x_before).abs().max().item())
    assert pixel_delta > 0.0, "x did not change after 1 optimization step"

    # 5. Benchmark resolutions 256, 320, 400
    res_benchmarks: List[Dict[str, Any]] = []
    for side in (256, 320, 400):
        res_benchmarks.append(benchmark_resolution(c1_path, s1_path, side, device))

    report = {
        "cuda_available": True,
        "device": torch.cuda.get_device_name(0),
        "non_square_shape_wh": [w_c, h_c],
        "rgb_roundtrip_max_abs_err": max_rt_err,
        "pre_relu_min_values": layer_min_vals,
        "content_init_step0_lc": lc0,
        "style_init_step0_ls_raw": ls0,
        "one_step_x_grad_max_abs": float(x.grad.abs().max().item()),
        "one_step_pixel_delta_max": pixel_delta,
        "vgg_all_params_frozen_and_grad_none": True,
        "resolution_benchmarks": res_benchmarks,
    }
    (out_dir / "sanity_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
