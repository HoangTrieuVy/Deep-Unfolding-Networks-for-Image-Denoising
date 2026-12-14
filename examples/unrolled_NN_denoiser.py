"""Denoise an image with a pretrained network (original command line, kept for
compatibility; ``scripts/denoise.py`` has more options).

    cd examples
    python unrolled_NN_denoiser.py --model unfolded_ScCP --i 10081.jpg --n 10081_noisy.jpg

``--i`` (clean image) is optional and only used to report PSNR. All released
networks are trained for noise level sigma = 50.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from unfolded_denoising.checkpoints import load_weights  # noqa: E402
from unfolded_denoising.metrics import psnr  # noqa: E402

WEIGHTS = {
    "DnCNN": "DnCNN_K9_F13_sigma50.pt",
    "unfolded_ISTA": "unfolded_ISTA_K13_F21_sigma50.pt",
    "unfolded_FISTA": "unfolded_FISTA_K13_F21_sigma50.pt",
    "unfolded_CP": "unfolded_CP_K13_F21_sigma50.pt",
    "unfolded_ScCP": "unfolded_ScCP_K13_F21_sigma50.pt",
}


def load(path):
    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255
    return torch.from_numpy(arr).permute(2, 0, 1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="unfolded_ScCP", choices=sorted(WEIGHTS))
    p.add_argument("--i", help="original (clean) image path, optional")
    p.add_argument("--n", required=True, help="noisy image path")
    p.add_argument("--saveresults", action="store_true", help="save the denoised image")
    p.add_argument("--no-show", action="store_true", help="do not open a matplotlib window")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_weights(ROOT / "pretrained" / WEIGHTS[args.model], map_location=device)
    noisy = load(args.n)
    with torch.no_grad():
        denoised = model(noisy[None].to(device))[0].cpu().clamp(0, 1)

    panels = [("Noisy", noisy), (f"{args.model} denoised", denoised)]
    if args.i:
        clean = load(args.i)
        panels = [("Clean", clean), (f"Noisy, PSNR {psnr(noisy, clean).item():.2f} dB", noisy),
                  (f"{args.model}, PSNR {psnr(denoised, clean).item():.2f} dB", denoised)]
        for title, _ in panels[1:]:
            print(title)
    if args.saveresults:
        out = Path(f"results_{args.model}_{Path(args.n).stem}.png")
        Image.fromarray((denoised.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)).save(out)
        print(f"saved {out}")
    if not args.no_show:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 5))
        for ax, (title, img) in zip(axes, panels):
            ax.imshow(img.permute(1, 2, 0).numpy())
            ax.set_title(title)
            ax.axis("off")
        plt.show()


if __name__ == "__main__":
    main()
