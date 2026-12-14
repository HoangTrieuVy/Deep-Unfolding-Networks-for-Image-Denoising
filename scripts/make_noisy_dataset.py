"""Create the noisy copies of BSDS500 used for training and testing.

    python scripts/make_noisy_dataset.py --root data/BSDS500/data/images --sigma 50

writes ``<root>/{train,test}_noise_<sigma>/<name>.mat`` (keys ``noisy`` and
``clean``, 0..255 scale, noise not clipped). The noise is drawn from a seeded
generator, so the dataset is reproducible.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.io import savemat

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from unfolded_denoising.data import add_gaussian_noise, list_images  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="data/BSDS500/data/images", help="folder holding train/ and test/")
    p.add_argument("--sigma", type=float, required=True, help="noise std on the 0..255 scale")
    p.add_argument("--splits", nargs="+", default=["train", "test"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    tag = f"{args.sigma:g}"
    for split in args.splits:
        src = Path(args.root) / split
        dst = Path(args.root) / f"{split}_noise_{tag}"
        if dst.exists() and any(dst.iterdir()) and not args.overwrite:
            sys.exit(f"{dst} is not empty; pass --overwrite to regenerate it")
        dst.mkdir(parents=True, exist_ok=True)
        files = list_images(src)
        for path in files:
            clean = np.asarray(Image.open(path).convert("RGB"))
            savemat(dst / f"{path.stem}.mat", {"noisy": add_gaussian_noise(clean, args.sigma, rng),
                                               "clean": clean})
        print(f"{split}: {len(files)} images -> {dst}")


if __name__ == "__main__":
    main()
