"""Average PSNR of several weight files on a folder of clean images.

    python scripts/evaluate.py --images data/BSDS500/data/images/test --sigma 50 \
        pretrained/*sigma50.pt

Each image is centre-cropped (320x320 by default, as in the paper) and
corrupted with seeded Gaussian noise of std ``--sigma`` (0..255 scale, not
clipped). If ``--noise-dir`` is given, the noisy images are read from the
``.mat`` files written by ``make_noisy_dataset.py`` instead. PSNR uses a peak
of 1 and is averaged over images.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from unfolded_denoising.checkpoints import load_weights  # noqa: E402
from unfolded_denoising.data import add_gaussian_noise, center_crop_box, list_images, to_tensor  # noqa: E402
from unfolded_denoising.metrics import psnr  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("weights", nargs="+", type=Path)
    p.add_argument("--images", required=True, type=Path)
    p.add_argument("--sigma", type=float, required=True)
    p.add_argument("--noise-dir", type=Path)
    p.add_argument("--size", type=int, nargs=2, default=(320, 320))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=20)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    clean, noisy = [], []
    for path in list_images(args.images):
        c = np.asarray(Image.open(path).convert("RGB"))
        if args.noise_dir:
            from scipy.io import loadmat
            n = loadmat(args.noise_dir / f"{path.stem}.mat")["noisy"]
        else:
            n = add_gaussian_noise(c, args.sigma, rng)
        left, top = center_crop_box(c.shape[1], c.shape[0], args.size)
        crop = (slice(top, top + args.size[1]), slice(left, left + args.size[0]))
        clean.append(to_tensor(c[crop]))
        noisy.append(to_tensor(n[crop]))
    clean, noisy = torch.stack(clean), torch.stack(noisy)
    print(f"{len(clean)} images, sigma {args.sigma:g}; noisy input: {psnr(noisy, clean).mean():.2f} dB")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"{'weights':45s} {'params':>7s} {'PSNR':>7s}")
    for w in args.weights:
        model = load_weights(w, map_location=device)
        scores = []
        with torch.no_grad():
            for i in range(0, len(clean), args.batch_size):
                out = model(noisy[i:i + args.batch_size].to(device)).cpu()
                scores.append(psnr(out, clean[i:i + args.batch_size]))
        n_params = sum(p.numel() for p in model.parameters())
        print(f"{w.name:45s} {n_params:7d} {torch.cat(scores).mean():7.2f}")


if __name__ == "__main__":
    main()
