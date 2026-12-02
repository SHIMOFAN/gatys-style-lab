from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from PIL import Image


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_rgb_image(path: str | Path) -> Image.Image:
    """Load an image from disk and force RGB 3-channel mode."""
    with Image.open(path) as img:
        return img.convert("RGB")


def pil_to_tensor01(img: Image.Image) -> torch.Tensor:
    """Convert an RGB PIL Image (W, H) to float32 tensor (1, 3, H, W) in [0, 1]."""
    arr = np.asarray(img, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()
    return tensor


def tensor01_to_pil(tensor: torch.Tensor) -> Image.Image:
    """Convert a (1, 3, H, W) tensor in [0, 1] to an RGB PIL Image."""
    t = tensor.detach().clamp(0.0, 1.0).squeeze(0).permute(1, 2, 0).cpu().numpy()
    arr = np.clip(np.rint(t * 255.0), 0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def resize_long_edge(
    img: Image.Image, max_side: int, resample: Image.Resampling = Image.Resampling.BICUBIC
) -> Image.Image:
    """Resize PIL image preserving aspect ratio so max(width, height) == max_side."""
    w, h = img.size
    if w >= h:
        new_w = max_side
        new_h = max(1, int(round(h * (max_side / w))))
    else:
        new_h = max_side
        new_w = max(1, int(round(w * (max_side / h))))
    return img.resize((new_w, new_h), resample=resample)


def resize_cover_and_center_crop(
    img: Image.Image,
    target_w: int,
    target_h: int,
    resample: Image.Resampling = Image.Resampling.BICUBIC,
) -> Tuple[Image.Image, Dict[str, Any]]:
    """Resize style image to cover (target_w, target_h) then deterministic center crop."""
    orig_w, orig_h = img.size
    scale = max(target_w / orig_w, target_h / orig_h)
    scaled_w = max(target_w, int(round(orig_w * scale)))
    scaled_h = max(target_h, int(round(orig_h * scale)))
    resized = img.resize((scaled_w, scaled_h), resample=resample)

    left = (scaled_w - target_w) // 2
    top = (scaled_h - target_h) // 2
    right = left + target_w
    bottom = top + target_h
    cropped = resized.crop((left, top, right, bottom))
    meta = {
        "original_size_wh": [orig_w, orig_h],
        "scaled_cover_size_wh": [scaled_w, scaled_h],
        "crop_box_ltrb": [left, top, right, bottom],
        "final_size_wh": [target_w, target_h],
    }
    return cropped, meta


def prepare_content_and_style(
    content_path: str | Path,
    style_path: str | Path,
    max_side: int,
    device: torch.device,
    resample: Image.Resampling = Image.Resampling.BICUBIC,
) -> Tuple[Image.Image, Image.Image, torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Load, align, and convert content and style images to [0, 1] GPU/CPU tensors."""
    content_raw = load_rgb_image(content_path)
    style_raw = load_rgb_image(style_path)

    content_proc = resize_long_edge(content_raw, max_side=max_side, resample=resample)
    target_w, target_h = content_proc.size
    style_proc, style_crop_meta = resize_cover_and_center_crop(
        style_raw, target_w=target_w, target_h=target_h, resample=resample
    )

    content_tensor = pil_to_tensor01(content_proc).to(device)
    style_tensor = pil_to_tensor01(style_proc).to(device)

    resample_names = {
        Image.Resampling.BICUBIC: "BICUBIC",
        Image.Resampling.BILINEAR: "BILINEAR",
        Image.Resampling.LANCZOS: "LANCZOS",
        Image.Resampling.NEAREST: "NEAREST",
    }
    meta = {
        "max_side": max_side,
        "resample": resample_names.get(resample, getattr(resample, "name", str(resample))),
        "content_original_wh": [content_raw.width, content_raw.height],
        "content_final_wh": [target_w, target_h],
        "style_alignment": style_crop_meta,
    }
    return content_proc, style_proc, content_tensor, style_tensor, meta


class ImageNetNormalize(nn.Module):
    """Differentiable ImageNet channel-wise standardization applied at VGG input."""

    def __init__(self) -> None:
        super().__init__()
        mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std
