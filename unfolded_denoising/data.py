"""BSDS500 noisy/clean pairs.

Expected layout (the one produced by ``scripts/make_noisy_dataset.py``)::

    <root>/train/*.jpg                    clean images
    <root>/test/*.jpg
    <root>/train_noise_<sigma>/<name>.mat  'noisy' array, HxWx3, scale 0..255
    <root>/test_noise_<sigma>/<name>.mat

Noisy images are generated once and stored so that every model sees exactly
the same noise realisation, as in the paper. The pair is centre-cropped to
``image_size`` (180x180 for training, 320x320 for testing in the paper; no
data augmentation).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def list_images(folder: str | Path) -> list[Path]:
    """Image files of ``folder``, sorted so the order is the same on every OS."""
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)


def center_crop_box(width: int, height: int, size: tuple[int, int]) -> tuple[int, int]:
    """Top-left corner (left, top) of a centred crop of ``size`` = (w, h)."""
    if size[0] > width or size[1] > height:
        raise ValueError(f"crop {size} larger than image {(width, height)}")
    return (width - size[0]) // 2, (height - size[1]) // 2


def to_tensor(array: np.ndarray) -> torch.Tensor:
    """HxWxC array on the 0..255 scale -> CxHxW float tensor on the 0..1 scale."""
    return torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1))).float() / 255.0


def add_gaussian_noise(clean: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """``clean + sigma * N(0, 1)`` on the 0..255 scale, not clipped (as in the paper)."""
    return clean.astype(np.float64) + sigma * rng.standard_normal(clean.shape)


class NoisyBSDSDataset(Dataset):
    """Pairs ``(noisy, clean, name)`` read from disk, see module docstring."""

    def __init__(self, root: str | Path, mode: str = "train", image_size=(180, 180), sigma: int = 50):
        self.root, self.mode, self.sigma = Path(root), mode, sigma
        self.image_size = tuple(image_size)
        self.files = list_images(self.root / mode)
        self.noise_dir = self.root / f"{mode}_noise_{sigma}"
        if not self.files:
            raise FileNotFoundError(f"no images in {self.root / mode}")
        if not self.noise_dir.is_dir():
            raise FileNotFoundError(
                f"{self.noise_dir} not found: run scripts/make_noisy_dataset.py --sigma {sigma}")

    def __len__(self) -> int:
        return len(self.files)

    def __repr__(self) -> str:
        return f"NoisyBSDSDataset(mode={self.mode}, image_size={self.image_size}, sigma={self.sigma})"

    def __getitem__(self, idx: int):
        from scipy.io import loadmat

        path = self.files[idx]
        clean = np.asarray(Image.open(path).convert("RGB"))
        noisy = loadmat(self.noise_dir / f"{path.stem}.mat")["noisy"]
        if noisy.shape != clean.shape:
            raise ValueError(f"{path.name}: noisy {noisy.shape} vs clean {clean.shape}")
        left, top = center_crop_box(clean.shape[1], clean.shape[0], self.image_size)
        w, h = self.image_size
        crop = (slice(top, top + h), slice(left, left + w))
        return to_tensor(noisy[crop]), to_tensor(clean[crop]), path.name
