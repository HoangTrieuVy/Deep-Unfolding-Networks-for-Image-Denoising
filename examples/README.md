# Examples and animations

Everything here is produced by the scripts in this folder. The short
presentation of the paper shown in the main README is
[videos/Paper.mp4](videos/Paper.mp4).

## Gallery

The five released σ = 50 networks on BSDS500 test images (320×320 crops;
second row: 4× detail; PSNR / SSIM under each image):

<p align="center">
<img src="gallery/10081.jpg" width="800" alt="jet"><br>
<img src="gallery/108036.jpg" width="800" alt="tiger"><br>
<img src="gallery/130066.jpg" width="800" alt="zebra">
</p>

More: [windmills](gallery/118031.jpg), [faces](gallery/14085.jpg), [bird](gallery/163004.jpg).

## The state of the art, explained (≈ 3 min)

From local smoothing to variational models (Tikhonov, TV), the discrete Mumford–Shah / Ambrosio–Tortorelli
model with contour detection ([P-DMS-AT](https://github.com/HoangTrieuVy/P-DMS-AT)),
proximal algorithms and their rates, DnCNN, unfolding, and what came after
2022. Full video: [StateOfTheArt.mp4](videos/StateOfTheArt.mp4).

<p align="center"><img src="gifs/StateOfTheArt.gif" width="800" alt="Classical and learned denoisers on the same test images"></p>

## Classical baselines

Classical baselines on the same 200 test images and the same noise as
`scripts/evaluate.py` (σ = 50; hyperparameters tuned by grid search on 6
training images; `python examples/classical_baselines.py --images
<BSDS500>/data/images --pdms <P-DMS-AT checkout>`):

| method | learned | mean PSNR (dB) |
|---|---|---|
| noisy input | | 14.15 |
| Gaussian filter (s = 1.5) | no | 23.47 |
| D-MS / AT, SL-PAM (β = 4, λ = 0.01) | no | 24.48 |
| TV (λ = 0.25) | no | 25.11 |
| Deep-FISTA | yes | 23.99 |
| Deep-ISTA | yes | 24.40 |
| Deep-CP | yes | 25.43 |
| DnCNN | yes | 25.92 |
| Deep-ScCP | yes | **26.23** |

A tuned TV beats Deep-ISTA and Deep-FISTA here (the released Deep-FISTA
weights were trained for 100 epochs instead of 500). D-MS is tuned for PSNR
but its value is the edge map it returns. The `pdms` module comes from the
P-DMS-AT repository (branch `claude/wonderful-turing-snopae`, MIT licence).

## Inside the network

 The image estimate after each layer: Deep-ScCP
improves the image layer after layer like the algorithm it unrolls, while the
estimates of the (F)ISTA networks only become images at the last layer.

<p align="center"><img src="gifs/LayerByLayer.gif" width="800" alt="PSNR after each layer"></p>

## Other animations

| | |
|---|---|
| <img src="gifs/Benchmark.gif" alt="mean PSNR of the five networks"> | <img src="gifs/StepSizes.gif" alt="learned step sizes"> |
| <img src="gifs/HardTanh.gif" alt="HardTanh is the prox of the conjugate of the l1 norm"> | Full-resolution videos (1080p): [Unfolding](videos/Unfolding.mp4), [HardTanh](videos/HardTanh.mp4), [LayerByLayer](videos/LayerByLayer.mp4), [Benchmark](videos/Benchmark.mp4), [StepSizes](videos/StepSizes.mp4), [Gallery](videos/Gallery.mp4), [Paper](videos/Paper.mp4), [StateOfTheArt](videos/StateOfTheArt.mp4) |

## Regenerate

The animations are made with [Manim](https://www.manim.community/) (black
background, Computer Modern / CMU Serif type). To regenerate them you need
`pip install manim`, a LaTeX installation and the CMU Serif font, then, from
the repository root:

```bash
python examples/make_examples.py --images data/BSDS500/data/images/test
```

```bash
python examples/classical_baselines.py --images data/BSDS500/data/images --pdms path/to/P-DMS-AT
```

```bash
examples/render_all.sh
```

The before/after figure of the main README:

```bash
python examples/make_readme_figure.py
```

`make_examples.py` also takes `--examples` (image names) to run the networks
on other test images; one still per image is written to `examples/gallery/`.

Original command line of the first release, still supported:

```bash
cd examples && python unrolled_NN_denoiser.py --model unfolded_ScCP --i 10081.jpg --n 10081_noisy.jpg
```
