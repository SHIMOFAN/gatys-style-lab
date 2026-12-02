import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from vgg_features import IDX_TO_LAYER_NAME

VIZ_LAYER_INDICES = (0, 10, 19)  # conv1_1, conv3_1, conv4_1


class FeatureEvolutionTracker:
    """Tracks fixed channels and fixed symmetric color scales across optimization steps."""

    def __init__(
        self,
        content_feats: Dict[int, torch.Tensor],
        style_feats: Dict[int, torch.Tensor],
        layer_indices: Tuple[int, ...] = VIZ_LAYER_INDICES,
        num_channels: int = 4,
    ) -> None:
        self.layer_indices = tuple(layer_indices)
        self.num_channels = num_channels
        self.selected_channels: Dict[int, List[int]] = {}
        self.color_vabs: Dict[int, List[float]] = {}
        self.snapshots: Dict[str, Dict[int, np.ndarray]] = {}
        self.stats: Dict[str, Dict[str, float]] = {}

        # Select top-K active channels on the content reference image
        for idx in self.layer_indices:
            c_arr = content_feats[idx].detach().squeeze(0).cpu().numpy()  # (C, H, W)
            s_arr = style_feats[idx].detach().squeeze(0).cpu().numpy()
            stds = c_arr.reshape(c_arr.shape[0], -1).std(axis=1)
            top_ch = np.argsort(stds)[::-1][:num_channels].tolist()
            self.selected_channels[idx] = top_ch

            vabs_list: List[float] = []
            for ch in top_ch:
                combined = np.concatenate(
                    [np.abs(c_arr[ch]).ravel(), np.abs(s_arr[ch]).ravel()]
                )
                vabs = float(np.percentile(combined, 99.0))
                vabs_list.append(max(vabs, 1e-4))
            self.color_vabs[idx] = vabs_list

        self._record_snapshot("Content", content_feats)
        self._record_snapshot("Style", style_feats)

    def _record_snapshot(self, label: str, feats: Dict[int, torch.Tensor]) -> None:
        layer_maps: Dict[int, np.ndarray] = {}
        for idx in self.layer_indices:
            t = feats[idx].detach().squeeze(0).cpu().numpy()
            ch_list = self.selected_channels[idx]
            layer_maps[idx] = t[ch_list].copy()
            layer_name = IDX_TO_LAYER_NAME[idx]
            self.stats[f"{label}/{layer_name}"] = {
                "min": float(t.min()),
                "max": float(t.max()),
                "mean": float(t.mean()),
                "neg_fraction": float((t < 0.0).mean()),
            }
        self.snapshots[label] = layer_maps

    def record_step(self, step: int, feats: Dict[int, torch.Tensor]) -> None:
        self._record_snapshot(f"Step {step}", feats)

    def save_all(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        col_order = [
            k for k in ["Content", "Style", "Step 0", "Step 500", "Step 1000", "Step 2000"]
            if k in self.snapshots
        ]

        for idx in self.layer_indices:
            layer_name = IDX_TO_LAYER_NAME[idx]
            ch_list = self.selected_channels[idx]
            vabs_list = self.color_vabs[idx]

            fig, axes = plt.subplots(
                self.num_channels,
                len(col_order),
                figsize=(2.4 * len(col_order) + 0.6, 2.0 * self.num_channels + 0.6),
                constrained_layout=True,
            )
            if self.num_channels == 1:
                axes = axes[np.newaxis, :]

            for r, (ch, vabs) in enumerate(zip(ch_list, vabs_list)):
                im = None
                for c, col_name in enumerate(col_order):
                    ax = axes[r, c]
                    fmap = self.snapshots[col_name][idx][r]
                    im = ax.imshow(fmap, cmap="RdBu_r", vmin=-vabs, vmax=vabs)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    if r == 0:
                        ax.set_title(col_name, fontsize=10)
                    if c == 0:
                        ax.set_ylabel(f"ch {ch}\n(±{vabs:.2f})", fontsize=9)
                if im is not None:
                    fig.colorbar(im, ax=axes[r, :], fraction=0.015, pad=0.01)

            fig.suptitle(
                f"VGG19 Pre-ReLU Feature Evolution: {layer_name} (idx={idx})",
                fontsize=12,
            )
            fig.savefig(out_dir / f"{layer_name}_evolution.png", dpi=200)
            plt.close(fig)

        meta = {
            "layer_indices": {IDX_TO_LAYER_NAME[i]: i for i in self.layer_indices},
            "selected_channels": {
                IDX_TO_LAYER_NAME[i]: self.selected_channels[i] for i in self.layer_indices
            },
            "color_vabs": {
                IDX_TO_LAYER_NAME[i]: self.color_vabs[i] for i in self.layer_indices
            },
            "stats": self.stats,
        }
        (out_dir / "feature_stats.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
        npz_payload: Dict[str, np.ndarray] = {}
        for col_name in col_order:
            safe_col = col_name.lower().replace(" ", "_")
            for idx in self.layer_indices:
                layer_name = IDX_TO_LAYER_NAME[idx]
                npz_payload[f"{safe_col}__{layer_name}"] = self.snapshots[col_name][idx]
        np.savez_compressed(out_dir / "feature_maps.npz", **npz_payload)
