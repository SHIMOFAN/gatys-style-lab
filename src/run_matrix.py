import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from train import run_style_transfer


def main() -> None:
    p = argparse.ArgumentParser(description="Run experiment matrix from config JSON")
    p.add_argument("--config", default="configs/matrix_9runs.json")
    p.add_argument("--max_side", type=int, default=None, help="Override max_side from config")
    p.add_argument("--only", nargs="*", default=None, help="Optional list of run_id prefixes to run")
    args = p.parse_args()

    root = Path(__file__).resolve().parent.parent
    cfg_path = root / args.config
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    common = cfg["common"]
    max_side = args.max_side if args.max_side is not None else common["max_side"]

    results: List[Dict[str, Any]] = []
    for item in cfg["runs"]:
        run_id = item["run_id"]
        if args.only and not any(run_id.startswith(pref) for pref in args.only):
            continue
        print(f"\n=== Running {run_id}: {item['purpose']} ===")
        res = run_style_transfer(
            run_id=run_id,
            content_path=root / item["content"],
            style_path=root / item["style"],
            output_root=root / "runs",
            max_side=max_side,
            init_mode=item["init_mode"],
            style_weight=float(item["style_weight"]),
            content_layers=item["content_layers"],
            style_layers=common["style_layers"],
            total_steps=int(common["total_steps"]),
            lr=float(common["lr"]),
            betas=tuple(common["betas"]),
            seed=int(common["seed"]),
            log_every=int(common["log_every"]),
            snapshot_steps=tuple(common["snapshot_steps"]),
            save_features=bool(item.get("save_features", False)),
        )
        tm = res["timing_memory"]
        s2000 = res["snapshots"]["2000"]
        print(
            f"  Done {run_id}: pure={tm['pure_optim_sec']}s ({tm['avg_step_ms']} ms/step), "
            f"peak={tm['peak_memory_allocated_mib']} MiB, total_loss={s2000['total']:.4f}"
        )
        results.append({"timing_memory": tm, "step_2000": s2000})

    summary_path = root / "runs" / "matrix_summary.json"
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved matrix summary to {summary_path}")


if __name__ == "__main__":
    main()
