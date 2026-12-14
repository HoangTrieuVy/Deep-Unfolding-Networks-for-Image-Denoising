"""Image quality metrics. Images are tensors in [0, 1], shape (C, H, W) or (N, C, H, W)."""
from __future__ import annotations

import torch
from torch import Tensor


def psnr(x: Tensor, ref: Tensor, data_range: float = 1.0) -> Tensor:
    """Peak signal-to-noise ratio in dB, one value per image.

    The peak is the fixed ``data_range`` (1 for images in [0, 1]), the usual
    convention. (The original code used ``max(ref)`` of the whole batch as
    peak and kept the value of the last batch only; see AUDIT.md.)
    """
    if x.dim() == 3:
        x, ref = x[None], ref[None]
    mse = ((x - ref) ** 2).flatten(1).mean(dim=1)
    return 10 * torch.log10(data_range ** 2 / mse)


def ssim(x: Tensor, ref: Tensor, data_range: float = 1.0) -> float:
    """Mean SSIM over the channels of one (C, H, W) image (needs scikit-image)."""
    from skimage.metrics import structural_similarity

    a = x.detach().cpu().permute(1, 2, 0).numpy()
    b = ref.detach().cpu().permute(1, 2, 0).numpy()
    return float(structural_similarity(a, b, channel_axis=2, data_range=data_range))
