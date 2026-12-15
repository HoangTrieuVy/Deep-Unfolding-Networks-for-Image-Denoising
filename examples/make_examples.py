"""Run the pretrained networks on example images and collect the data the
Manim scenes (``visualizations/scenes.py``) draw.

    python examples/make_examples.py --images data/BSDS500/data/images/test

Uses the same noisy images as ``scripts/evaluate.py`` (320x320 centre crops,
sigma = 50, seed 0). Writes, under ``examples/output/`` (not committed):

* ``tiles/<image>/<model>.png``: clean, noisy and denoised crops;
* ``tiles/<image>/iterates/<model>_<k>.png``: the image estimate after each
  layer of every unfolded network, for the images given with ``--iterates``;
* ``data.json``: per-example PSNR/SSIM, mean PSNR on the whole folder, mean
  PSNR after each layer, and the learned step sizes / inertial weights.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from unfolded_denoising.checkpoints import load_weights  # noqa: E402
from unfolded_denoising.data import add_gaussian_noise, center_crop_box, list_images, to_tensor  # noqa: E402
from unfolded_denoising.metrics import psnr, ssim  # noqa: E402

MODELS = {
    "DnCNN": "DnCNN_K9_F13_sigma50.pt",
    "unfolded_ISTA": "unfolded_ISTA_K13_F21_sigma50.pt",
    "unfolded_FISTA": "unfolded_FISTA_K13_F21_sigma50.pt",
    "unfolded_CP": "unfolded_CP_K13_F21_sigma50.pt",
    "unfolded_ScCP": "unfolded_ScCP_K13_F21_sigma50.pt",
}
UNFOLDED = [m for m in MODELS if m != "DnCNN"]
DEFAULT_EXAMPLES = ["10081", "108036", "130066", "118031", "14085", "163004"]


def save_png(t, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = (t.clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    Image.fromarray(arr).save(path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", required=True, type=Path, help="folder of clean test images")
    p.add_argument("--examples", nargs="+", default=DEFAULT_EXAMPLES, help="image names (without extension)")
    p.add_argument("--iterates", nargs="+", default=["108036"], help="images whose per-layer estimates are saved")
    p.add_argument("--sigma", type=float, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--size", type=int, default=320)
    p.add_argument("--out", type=Path, default=ROOT / "examples" / "output")
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    names, clean, noisy = [], [], []
    for path in list_images(args.images):
        c = np.asarray(Image.open(path).convert("RGB"))
        n = add_gaussian_noise(c, args.sigma, rng)  # drawn for every image: same noise as evaluate.py
        left, top = center_crop_box(c.shape[1], c.shape[0], (args.size, args.size))
        crop = (slice(top, top + args.size), slice(left, left + args.size))
        names.append(path.stem)
        clean.append(to_tensor(c[crop]))
        noisy.append(to_tensor(n[crop]))
    clean, noisy = torch.stack(clean), torch.stack(noisy)
    missing = set(args.examples) - set(names)
    if missing:
        sys.exit(f"not in {args.images}: {sorted(missing)}")

    models = {m: load_weights(ROOT / "pretrained" / w) for m, w in MODELS.items()}
    data = {"sigma": args.sigma, "n_images": len(names), "size": args.size,
            "mean_psnr": {"noisy": psnr(noisy, clean).mean().item()},
            "layer_psnr": {}, "examples": {}, "schedules": {}}
    outputs = {}
    with torch.no_grad():
        for m, model in models.items():
            outs, layers = [], []
            for i in range(0, len(names), 20):
                z, x = noisy[i:i + 20], clean[i:i + 20]
                if m == "DnCNN":
                    outs.append(model(z))
                else:
                    its = model.iterates(z)
                    outs.append(its[-1])
                    layers.append(torch.stack([psnr(it, x) for it in its]))  # (K, batch)
            outputs[m] = torch.cat(outs)
            data["mean_psnr"][m] = psnr(outputs[m], clean).mean().item()
            if layers:
                data["layer_psnr"][m] = torch.cat(layers, 1).mean(1).tolist()
            print(f"{m:15s} {data['mean_psnr'][m]:.2f} dB")

    for name in args.examples:
        i = names.index(name)
        d = args.out / "tiles" / name
        save_png(clean[i], d / "clean.png")
        save_png(noisy[i], d / "noisy.png")
        scores = {"noisy": {"psnr": psnr(noisy[i], clean[i]).item(), "ssim": ssim(noisy[i].clamp(0, 1), clean[i])}}
        for m in MODELS:
            save_png(outputs[m][i], d / f"{m}.png")
            scores[m] = {"psnr": psnr(outputs[m][i], clean[i]).item(), "ssim": ssim(outputs[m][i].clamp(0, 1), clean[i])}
        data["examples"][name] = scores
        if name in args.iterates:
            with torch.no_grad():
                for m in UNFOLDED:
                    for k, it in enumerate(models[m].iterates(noisy[i:i + 1])):
                        save_png(it[0], d / "iterates" / f"{m}_{k + 1:02d}.png")

    with torch.no_grad():
        data["schedules"] = {
            "unfolded_FISTA_alpha": models["unfolded_FISTA"].alpha.tolist(),
            "unfolded_CP_sigma": models["unfolded_CP"].step_sizes().tolist(),
            "unfolded_ScCP_sigma": models["unfolded_ScCP"].step_sizes().tolist(),
            "unfolded_ScCP_alpha": models["unfolded_ScCP"].extrapolation_coeffs(
                models["unfolded_ScCP"].step_sizes()).tolist(),
        }
    (args.out / "data.json").write_text(json.dumps(data, indent=1))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
