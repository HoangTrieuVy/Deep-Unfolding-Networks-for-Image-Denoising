#!/usr/bin/env bash
# Render every Manim scene shown in the README (run from the repository root,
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

# State-of-the-art explainer; the README GIF is the results excerpt
manim "${Q[@]}" -o StateOfTheArt sota_scene.py StateOfTheArt
cp media/videos/sota_scene/1080p30/StateOfTheArt.mp4 videos/StateOfTheArt.mp4
ffmpeg -y -loglevel error -ss "${SOTA_GIF_START:-124}" -t "${SOTA_GIF_LENGTH:-16.8}" -i videos/StateOfTheArt.mp4 \
  -vf "fps=12,scale=800:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=sierra2_4a" \
  gifs/StateOfTheArt.gif

for name in $(python3 -c "import json; print(' '.join(json.load(open('output/data.json'))['examples']))"); do
  EXAMPLE="$name" manim "${Q[@]}" -s -o "gallery_$name" scenes.py GalleryStill
  ffmpeg -y -loglevel error -i "media/images/scenes/gallery_$name.png" -q:v 2 "gallery/$name.jpg"
done
