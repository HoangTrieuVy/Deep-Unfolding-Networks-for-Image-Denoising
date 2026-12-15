"""Before/after figure for the main README: noisy | Deep-ScCP | original.

Run after ``examples/make_examples.py`` (it reads ``examples/output``):

    python examples/make_readme_figure.py

Writes ``docs/figures/denoising_examples.jpg``.
"""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
COLUMNS = [("noisy", "Noisy (σ = 50)"), ("unfolded_ScCP", "Deep-ScCP"), ("clean", "Original")]
FONT_FILES = ["/usr/share/fonts/truetype/cmu/cmunrm.ttf", "DejaVuSerif.ttf"]


def font(size):
    for f in FONT_FILES:
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default()


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--examples", nargs="+", default=["10081", "108036", "130066"])
    p.add_argument("--output", type=Path, default=HERE / "output")
    p.add_argument("--out", type=Path, default=HERE.parent / "docs" / "figures" / "denoising_examples.jpg")
    args = p.parse_args()

    data = json.loads((args.output / "data.json").read_text())["examples"]
    tile, gap, head, foot, margin = 320, 12, 46, 40, 16
    title_font, label_font = font(30), font(24)
    width = 2 * margin + len(COLUMNS) * tile + (len(COLUMNS) - 1) * gap
    height = head + len(args.examples) * (tile + foot) + margin
    canvas = Image.new("RGB", (width, height), "black")
    draw = ImageDraw.Draw(canvas)

    for j, (key, title) in enumerate(COLUMNS):
        x = margin + j * (tile + gap)
        color = (232, 201, 106) if key == "unfolded_ScCP" else (235, 235, 235)
        draw.text((x + tile / 2, head / 2 + 4), title, font=title_font, fill=color, anchor="mm")

    for i, name in enumerate(args.examples):
        y = head + i * (tile + foot)
        for j, (key, _) in enumerate(COLUMNS):
            x = margin + j * (tile + gap)
            img = Image.open(args.output / "tiles" / name / f"{key}.png").convert("RGB")
            canvas.paste(img.resize((tile, tile), Image.LANCZOS), (x, y))
            label = "reference" if key == "clean" else f"{data[name][key]['psnr']:.2f} dB"
            draw.text((x + tile / 2, y + tile + foot / 2), label, font=label_font,
                      fill=(190, 190, 190), anchor="mm")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.out, quality=90, optimize=True)
    print(f"wrote {args.out} ({width}x{height})")


if __name__ == "__main__":
    main()
