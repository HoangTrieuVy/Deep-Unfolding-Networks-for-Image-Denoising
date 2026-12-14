"""Denoise one image with a pretrained network.

    # noisy image given (PSNR/SSIM reported if --clean is also given)
    python scripts/denoise.py --weights pretrained/unfolded_ScCP_K13_F21_sigma50.pt \
        --noisy my_noisy.png --out denoised.png

    # clean image given: Gaussian noise of std --sigma (0..255 scale) is added first
    python scripts/denoise.py --weights pretrained/unfolded_ScCP_K13_F21_sigma50.pt \
        --clean photo.jpg --sigma 50 --out denoised.png

The networks are not blind: use weights trained for the noise level of your
image (sigma 50 for all released unfolded networks).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from unfolded_denoising.checkpoints import load_weights  # noqa: E402
from unfolded_denoising.data import add_gaussian_noise, to_tensor  # noqa: E402
from unfolded_denoising.metrics import psnr, ssim  # noqa: E402


def read(path):
    return np.asarray(Image.open(path).convert("RGB"))


def write(tensor, path):
    array = (tensor.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
    Image.fromarray(array).save(path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True, type=Path)
    p.add_argument("--noisy", type=Path, help="noisy input image")
    p.add_argument("--clean", type=Path, help="clean reference (noise is added if --noisy is absent)")
    p.add_argument("--sigma", type=float, help="noise std to add to --clean (0..255 scale)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("denoised.png"))
    args = p.parse_args()
    if args.noisy is None and (args.clean is None or args.sigma is None):
        p.error("give --noisy, or --clean together with --sigma")

    clean = to_tensor(read(args.clean)) if args.clean else None
    if args.noisy:
        noisy = to_tensor(read(args.noisy))
    else:
        noisy = to_tensor(add_gaussian_noise(read(args.clean), args.sigma, np.random.default_rng(args.seed)))
        write(noisy, args.out.with_name(args.out.stem + "_noisy" + args.out.suffix))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_weights(args.weights, map_location=device)
    with torch.no_grad():
        out = model(noisy[None].to(device))[0].cpu()
    write(out, args.out)
    print(f"saved {args.out}")
    if clean is not None:
        print(f"noisy    PSNR {psnr(noisy, clean).item():6.2f} dB  SSIM {ssim(noisy.clamp(0, 1), clean):.3f}")
        print(f"denoised PSNR {psnr(out, clean).item():6.2f} dB  SSIM {ssim(out.clamp(0, 1), clean):.3f}")


if __name__ == "__main__":
    main()
