#!/usr/bin/env bash
# Build docs/presentation.mp4, docs/gifs/ and docs/figures/gallery/.
#
#   bash visualizations/make_presentation.sh        # 1080p (about 30 min)
#   bash visualizations/make_presentation.sh -ql    # quick low-quality draft
#
# Run examples/make_examples.py and examples/classical_baselines.py first.
# Needs manim, LaTeX, ffmpeg and the CMU Serif font (requirements-viz.txt).
set -euo pipefail
cd "$(dirname "$0")"
DOCS=../docs
mkdir -p "$DOCS/gifs" "$DOCS/figures/gallery"

if [ "${1:-}" = "-ql" ]; then
  Q=(-ql --disable_caching); RES=480p15
else
  Q=(--resolution 1920,1080 --frame_rate 30 --disable_caching); RES=1080p30
fi
video() { echo "media/videos/$1/$RES/$2.mp4"; }

for scene in Unfolding HardTanh StepSizes LayerByLayer; do
  manim "${Q[@]}" -o "$scene" scenes.py "$scene"
done
manim "${Q[@]}" -o StateOfTheArt sota_scene.py StateOfTheArt
SOTA=$(video sota_scene StateOfTheArt)

# Chapter times in StateOfTheArt (seconds). They follow the timing of
# sota_scene.py: update them if you change the scene.
CUT=122.5   # end of "Keep the algorithm, learn its operators"

# The presentation: the explainer, with the scenes of the paper inserted
# after the unfolding chapter.
ffmpeg -y -loglevel error -t "$CUT" -i "$SOTA" \
  -i "$(video scenes Unfolding)" -i "$(video scenes HardTanh)" \
  -i "$(video scenes StepSizes)" -i "$(video scenes LayerByLayer)" -ss "$CUT" -i "$SOTA" \
  -filter_complex "$(for i in 0 1 2 3 4 5; do printf '[%d:v]fps=30,format=yuv420p[v%d];' $i $i; done)[v0][v1][v2][v3][v4][v5]concat=n=6:v=1:a=0[v]" \
  -map "[v]" -c:v libx264 -crf 21 -preset slow -movflags +faststart "$DOCS/presentation.mp4"

# One GIF per step of the README: 640 px wide, 12 fps, palette per clip
PAL="fps=12,scale=640:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=sierra2_4a"
gif() { local out=$1; shift; ffmpeg -y -loglevel error "$@" -vf "$PAL" "$DOCS/gifs/$out.gif"; }
gif 01_problem        -ss 7.5   -t 14.5  -i "$SOTA"
gif 02_model          -ss 39.5  -t 16    -i "$SOTA"
gif 03_algorithms     -ss 74.25 -t 22.25 -i "$SOTA"
gif 04_unfolding      -i "$(video scenes Unfolding)"
gif 05_activation     -i "$(video scenes HardTanh)"
gif 06_step_sizes     -i "$(video scenes StepSizes)"
gif 07_layer_by_layer -i "$(video scenes LayerByLayer)"
gif 08_results        -ss 124   -t 16.8  -i "$SOTA"

# Gallery: one still per example image (all five networks side by side)
for name in $(python3 -c "import json; print(' '.join(json.load(open('../examples/output/data.json'))['examples']))"); do
  EXAMPLE="$name" manim "${Q[@]}" -s -o "gallery_$name" scenes.py GalleryStill
  ffmpeg -y -loglevel error -i "media/images/scenes/gallery_$name.png" -q:v 2 "$DOCS/figures/gallery/$name.jpg"
done

# Before/after figure of the README
python3 ../examples/make_readme_figure.py
