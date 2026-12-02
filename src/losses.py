from typing import Dict, Iterable

import torch
import torch.nn.functional as F


def gram_matrix_normalized(feat: torch.Tensor) -> torch.Tensor:
    """Compute normalized Gram matrix G / (C * H * W) for batch size 1."""
    b, c, h, w = feat.shape
    if b != 1:
        raise ValueError(f"Expected batch size 1, got {b}")
    f = feat.view(c, h * w)
    g = torch.mm(f, f.t())
    return g / float(c * h * w)


def compute_losses(
    gen_feats: Dict[int, torch.Tensor],
    target_content_feats: Dict[int, torch.Tensor],
    target_style_grams: Dict[int, torch.Tensor],
    content_indices: Iterable[int],
    style_indices: Iterable[int],
    style_weight: float,
) -> Dict[str, torch.Tensor]:
    """Compute content loss, raw style loss, weighted style loss, and total loss."""
    content_terms = [
        F.mse_loss(gen_feats[idx], target_content_feats[idx], reduction="mean")
        for idx in content_indices
    ]
    content_loss = sum(content_terms)

    style_terms = [
        F.mse_loss(
            gram_matrix_normalized(gen_feats[idx]),
            target_style_grams[idx],
            reduction="mean",
        )
        for idx in style_indices
    ]
    style_raw = sum(style_terms)
    style_weighted = style_weight * style_raw
    total_loss = content_loss + style_weighted

    return {
        "content": content_loss,
        "style_raw": style_raw,
        "style_weighted": style_weighted,
        "total": total_loss,
    }
