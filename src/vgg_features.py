from typing import Dict, Iterable, List

import torch
import torch.nn as nn
from torchvision.models import VGG19_Weights, vgg19

from preprocess import ImageNetNormalize

LAYER_NAME_TO_IDX: Dict[str, int] = {
    "conv1_1": 0,
    "conv1_2": 2,
    "conv2_1": 5,
    "conv2_2": 7,
    "conv3_1": 10,
    "conv3_2": 12,
    "conv4_1": 19,
    "conv4_2": 21,
    "conv5_1": 28,
}

IDX_TO_LAYER_NAME: Dict[int, str] = {v: k for k, v in LAYER_NAME_TO_IDX.items()}

DEFAULT_FIVE_LAYER_NAMES: List[str] = [
    "conv1_1",
    "conv2_1",
    "conv3_1",
    "conv4_1",
    "conv5_1",
]
DEFAULT_FIVE_LAYER_INDICES: List[int] = [0, 5, 10, 19, 28]


def resolve_layer_indices(layers: Iterable[str | int]) -> List[int]:
    """Convert layer names or integer indices to sorted unique VGG19.features indices."""
    resolved: List[int] = []
    for item in layers:
        if isinstance(item, int):
            if item not in IDX_TO_LAYER_NAME:
                raise ValueError(f"Unsupported VGG19 feature index: {item}")
            resolved.append(item)
        else:
            key = str(item).strip()
            if key.isdigit():
                idx = int(key)
                if idx not in IDX_TO_LAYER_NAME:
                    raise ValueError(f"Unsupported VGG19 feature index: {idx}")
                resolved.append(idx)
            elif key in LAYER_NAME_TO_IDX:
                resolved.append(LAYER_NAME_TO_IDX[key])
            else:
                raise ValueError(f"Unknown VGG19 layer name: {item}")
    return sorted(set(resolved))


class VGG19PreReLUExtractor(nn.Module):
    """Frozen VGG19.features extractor returning true pre-ReLU convolution outputs."""

    def __init__(self, target_indices: Iterable[int]) -> None:
        super().__init__()
        self.target_indices = sorted(set(int(i) for i in target_indices))
        if not self.target_indices:
            raise ValueError("target_indices must not be empty.")
        self.max_idx = max(self.target_indices)
        self.target_set = set(self.target_indices)

        self.normalize = ImageNetNormalize()
        full_features = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features
        truncated = nn.Sequential(*list(full_features.children())[: self.max_idx + 1])

        # Disable in-place ReLU so pre-ReLU conv outputs are never overwritten.
        for module in truncated.modules():
            if isinstance(module, nn.ReLU):
                module.inplace = False

        self.features = truncated
        self.eval()
        for param in self.parameters():
            param.requires_grad_(False)

    def forward(self, x_rgb_01: torch.Tensor) -> Dict[int, torch.Tensor]:
        h = self.normalize(x_rgb_01)
        outputs: Dict[int, torch.Tensor] = {}
        for idx, layer in enumerate(self.features):
            h = layer(h)
            if idx in self.target_set:
                outputs[idx] = h.clone()
        return outputs
