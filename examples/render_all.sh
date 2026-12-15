#!/usr/bin/env bash
# Render every Manim scene shown in the READMEs (run from the repository root,
# after examples/make_examples.py and examples/classical_baselines.py).
# Needs manim, LaTeX, ffmpeg, CMU Serif.
set -euo pipefail
cd "$(dirname "$0")"
Q=(--resolution 1920,1080 --frame_rate 30 --disable_caching)
mkdir -p videos gifs gallery

for scene in Unfolding HardTanh LayerByLayer StepSizes Benchmark Gallery; do
  manim "${Q[@]}" -o "$scene" scenes.py "$scene"
  cp "media/videos/scenes/1080p30/$scene.mp4" "videos/$scene.mp4"
  [ "$scene" = Gallery ] && continue  # too large as a GIF; the stills below cover it
  # GIF for the README: 960 px wide, 15 fps, palette computed per clip
  ffmpeg -y -loglevel error -i "videos/$scene.mp4" \
    -vf "fps=15,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=sierra2_4a" \
    "gifs/$scene.gif"
done

# State-of-the-art explainer; its GIF (examples/README.md) is the results excerpt
manim "${Q[@]}" -o StateOfTheArt sota_scene.py StateOfTheArt
cp media/videos/sota_scene/1080p30/StateOfTheArt.mp4 videos/StateOfTheArt.mp4
ffmpeg -y -loglevel error -ss "${SOTA_GIF_START:-124}" -t "${SOTA_GIF_LENGTH:-16.8}" -i videos/StateOfTheArt.mp4 \
  -vf "fps=12,scale=800:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=sierra2_4a" \
  gifs/StateOfTheArt.gif

# One short presentation of the paper for the main README:
# the Unfolding scene followed by the results of the explainer
ffmpeg -y -loglevel error -i videos/Unfolding.mp4 -ss "${SOTA_GIF_START:-124}" -t "${SOTA_GIF_LENGTH:-16.8}" -i videos/StateOfTheArt.mp4 \
  -filter_complex "[0:v]fps=30,format=yuv420p[a];[1:v]fps=30,format=yuv420p[b];[a][b]concat=n=2:v=1:a=0[v]" \
  -map "[v]" -c:v libx264 -crf 20 -preset slow -movflags +faststart videos/Paper.mp4
ffmpeg -y -loglevel error -i videos/Paper.mp4 \
  -vf "fps=12,scale=800:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=sierra2_4a" \
  gifs/Paper.gif

for name in $(python3 -c "import json; print(' '.join(json.load(open('output/data.json'))['examples']))"); do
  EXAMPLE="$name" manim "${Q[@]}" -s -o "gallery_$name" scenes.py GalleryStill
  ffmpeg -y -loglevel error -i "media/images/scenes/gallery_$name.png" -q:v 2 "gallery/$name.jpg"
done
