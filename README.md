# Deep unfolding networks for image denoising

Code and pretrained weights for

> **Hoang Trieu Vy Le, [Nelly Pustelnik](https://perso.ens-lyon.fr/nelly.pustelnik/), [Marion Foare](https://perso.ens-lyon.fr/marion.foare/)**,
> *The faster proximal algorithm, the better unfolded deep learning architecture? The study case of image denoising*,
> EUSIPCO 2022, Belgrade. [hal-03621538](https://hal.science/hal-03621538)

Denoising `z = x + n` is written as `min_x ½‖x − z‖² + ‖Dx‖₁`, and four
proximal algorithms that solve it are unrolled into networks whose operators
`D` are learned per layer (3×3 convolutions with |F| channels). The proximity
operator of the dual of the ℓ1-norm is a clip, i.e. a `hardtanh` activation.
The paper asks whether accelerated algorithms make better networks.

| paper | class | algorithm unrolled |
|---|---|---|
| Deep-ISTA-GD | `UnfoldedISTA` | forward-backward on the dual |
| Deep-FISTA-GD | `UnfoldedFISTA` | FISTA on the dual (learned inertia) |
| Deep-CP-GD | `UnfoldedCP` | Chambolle–Pock (learned step per layer) |
| Deep-ScCP-GD | `UnfoldedScCP` | Chambolle–Pock with strong convexity (γ = 1) |
| DnCNN (baseline) | `DnCNN` | black-box CNN |

## Pretrained weights

`pretrained/` holds the weights released with the paper, converted to plain
weights-only files (they load with `torch.load(..., weights_only=True)`).
PSNR measured with `scripts/evaluate.py` on the 200 BSDS500 test images,
320×320 centre crops, Gaussian noise σ = 50 (0..255 scale, seed 0), peak 1:

| weights | K | \|F\| | parameters | epochs | PSNR (dB) |
|---|---|---|---|---|---|
| noisy input | | | | | 14.15 |
| `unfolded_ISTA_K13_F21_sigma50.pt` | 13 | 21 | 14 742 | 500 | 24.40 |
| `unfolded_FISTA_K13_F21_sigma50.pt` | 13 | 21 | 14 754 | **100** | 23.99 |
| `unfolded_CP_K13_F21_sigma50.pt` | 13 | 21 | 14 755 | 500 | 25.43 |
| `unfolded_ScCP_K13_F21_sigma50.pt` | 13 | 21 | 14 743 | 500 | **26.23** |
| `DnCNN_K9_F13_sigma50.pt` | 9 | 13 | 14 758 | 500 | 25.92 |
| `DnCNN_K9_F13_sigma25.pt` (σ = 25) | 9 | 13 | 14 758 | 1000 | – |

The released FISTA weights were trained for 100 epochs only, which is why
they score below ISTA. The networks are not blind: use them at the noise level
they were trained for. See [AUDIT.md](AUDIT.md) for the known differences
between the released models and the equations of the paper.

## Install

Python ≥ 3.9 and [PyTorch](https://pytorch.org/get-started/locally/) ≥ 2.1 (CPU is enough for inference).

```bash
git clone https://github.com/HoangTrieuVy/Deep-Unfolding-Networks-for-Image-Denoising
```

```bash
cd Deep-Unfolding-Networks-for-Image-Denoising
```

```bash
pip install -r requirements.txt
```

## Denoise an image

```bash
python scripts/denoise.py --weights pretrained/unfolded_ScCP_K13_F21_sigma50.pt --noisy noisy.png --out denoised.png
```

To try it on a clean picture, let the script add the noise (σ on the 0..255 scale) and report PSNR/SSIM:

```bash
python scripts/denoise.py --weights pretrained/unfolded_ScCP_K13_F21_sigma50.pt --clean photo.jpg --sigma 50 --out denoised.png
```

From Python:

```python
import torch
from unfolded_denoising.checkpoints import load_weights

model = load_weights("pretrained/unfolded_ScCP_K13_F21_sigma50.pt")
with torch.no_grad():
    x_hat = model(z)          # z: (N, 3, H, W) tensor, values on the 0..1 scale
```

## Examples and animations

<p align="center"><img src="examples/gifs/Unfolding.gif" width="800" alt="From the optimisation problem to the unfolded network"></p>

The five released σ = 50 networks on BSDS500 test images (320×320 crops;
second row: 4× detail; PSNR / SSIM under each image):

<p align="center">
<img src="examples/gallery/10081.jpg" width="800" alt="jet"><br>
<img src="examples/gallery/108036.jpg" width="800" alt="tiger"><br>
<img src="examples/gallery/130066.jpg" width="800" alt="zebra">
</p>

More: [windmills](examples/gallery/118031.jpg), [faces](examples/gallery/14085.jpg), [bird](examples/gallery/163004.jpg).

**The state of the art, explained (≈ 3 min).** From local smoothing to
variational models (Tikhonov, TV), the discrete Mumford–Shah / Ambrosio–Tortorelli
model with contour detection ([P-DMS-AT](https://github.com/HoangTrieuVy/P-DMS-AT)),
proximal algorithms and their rates, DnCNN, unfolding, and what came after
2022. Full video: [StateOfTheArt.mp4](examples/videos/StateOfTheArt.mp4).

<p align="center"><img src="examples/gifs/StateOfTheArt.gif" width="800" alt="Classical and learned denoisers on the same test images"></p>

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

**Inside the network.** The image estimate after each layer: Deep-ScCP
improves the image layer after layer like the algorithm it unrolls, while the
estimates of the (F)ISTA networks only become images at the last layer.

<p align="center"><img src="examples/gifs/LayerByLayer.gif" width="800" alt="PSNR after each layer"></p>

| | |
|---|---|
| <img src="examples/gifs/Benchmark.gif" alt="mean PSNR of the five networks"> | <img src="examples/gifs/StepSizes.gif" alt="learned step sizes"> |
| <img src="examples/gifs/HardTanh.gif" alt="HardTanh is the prox of the conjugate of the l1 norm"> | Full-resolution videos (1080p): [Unfolding](examples/videos/Unfolding.mp4), [HardTanh](examples/videos/HardTanh.mp4), [LayerByLayer](examples/videos/LayerByLayer.mp4), [Benchmark](examples/videos/Benchmark.mp4), [StepSizes](examples/videos/StepSizes.mp4), [Gallery](examples/videos/Gallery.mp4), [StateOfTheArt](examples/videos/StateOfTheArt.mp4) |

The animations are made with [Manim](https://www.manim.community/) (black
background, Computer Modern / CMU Serif type). To regenerate them you need
`pip install manim`, a LaTeX installation and the CMU Serif font, then:

```bash
python examples/make_examples.py --images data/BSDS500/data/images/test
```

```bash
python examples/classical_baselines.py --images data/BSDS500/data/images --pdms path/to/P-DMS-AT
```

```bash
examples/render_all.sh
```

`make_examples.py` also takes `--examples` (image names) to run the networks
on other test images; one still per image is written to `examples/gallery/`.

## Train

1. Download [BSDS500](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/BSR_bsds500.tgz) and extract it so that `data/BSDS500/data/images/{train,test}` exist.
2. Generate the noisy copies once (seeded, stored as `.mat` so every model sees the same noise):

   ```bash
   python scripts/make_noisy_dataset.py --root data/BSDS500/data/images --sigma 50
   ```

3. Train (paper settings: Adam, lr 1e-4, 500 epochs, batch 10, 180×180 training crops, 320×320 test crops):

   ```bash
   python scripts/train.py --model unfolded_ScCP --K 13 --F 21 --sigma 50 --epochs 500 --batch-size 10
   ```

   Models: `DnCNN`, `unfolded_ISTA`, `unfolded_FISTA`, `unfolded_CP`, `unfolded_ScCP`.
   Each run writes `runs/<name>/history.json` (train loss, test loss, mean
   test PSNR per epoch), a resumable `last.pt` and the best weights `best.pt`.
   Running the same command again resumes training.

   `unfolded_CP` takes `--cp-extrapolation paper` to use the Chambolle–Pock
   extrapolation `2x_k − x_{k−1}` of the paper instead of `x_k − x_{k−1}`, the
   one the released weights were trained with (see AUDIT.md, finding H2).

4. Compare weight files on the test set:

   ```bash
   python scripts/evaluate.py --images data/BSDS500/data/images/test --sigma 50 pretrained/*sigma50.pt runs/*/best.pt
   ```

The grid of Fig. 2 is a loop over `--K` in {5, 13, 21, 29, 37} and `--F` in {13, 21, 29, 37, 45}.

## Lipschitz certificate

`unfolded_denoising.lipschitz` computes χ = ∏ₖ ‖W⁽ᵏ⁾‖ (Section II-D) by power
iteration, using automatic differentiation for the adjoints:

```python
from unfolded_denoising.lipschitz import lipschitz_bound
chi = lipschitz_bound(model, image_shape=(1, 3, 64, 64), definition="paper")
```

`definition="paper"` treats the biases `D1 z` as constants, as in the paper;
`definition="input"` also counts the path from the input to every layer, which
makes χ a true bound on ‖f(z + e) − f(z)‖ / ‖e‖.

## Repository layout

```
unfolded_denoising/   models, data loading, metrics, training loop, Lipschitz bound, weight I/O
scripts/              make_noisy_dataset, train, evaluate, denoise, convert_legacy_checkpoints
pretrained/           released weights (weights-only)
checkpoints/          original experiment checkpoints (see checkpoints/README.md)
tests/                pytest suite, incl. equivalence with the original code
examples/             unrolled_NN_denoiser.py (original CLI), example images, classical baselines
                      (Gaussian, TV, D-MS), Manim scenes,
                      rendered gallery, GIFs and videos
print_results/        figures of the paper and the MATLAB scripts that plot training curves
AUDIT.md              code and paper audit
```

`pytest` runs the tests. They check, among other things, that the refactored
models give the same outputs as the original implementation on every released
checkpoint. The original scripts are in the git history (commit `a5cb9c9`).

Original command line, still supported:

```bash
cd examples && python unrolled_NN_denoiser.py --model unfolded_ScCP --i 10081.jpg --n 10081_noisy.jpg
```

## Licence

GPL-3.0, see [LICENSE.md](LICENSE.md).

## Citation

```bibtex
@inproceedings{le2022faster,
  title     = {The faster proximal algorithm, the better unfolded deep learning architecture? The study case of image denoising},
  author    = {Le, Hoang Trieu Vy and Pustelnik, Nelly and Foare, Marion},
  booktitle = {European Signal Processing Conference (EUSIPCO)},
  year      = {2022}
}
```
