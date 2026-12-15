# Deep unfolding networks: does a faster algorithm make a better denoiser?

Code and pretrained networks for the paper

> **The faster proximal algorithm, the better unfolded deep learning architecture? The study case of image denoising**<br>
> Hoang Trieu Vy Le, [Nelly Pustelnik](https://perso.ens-lyon.fr/nelly.pustelnik/), [Marion Foare](https://perso.ens-lyon.fr/marion.foare/)<br>
> *European Signal Processing Conference (EUSIPCO)*, 2022 ·
> [PDF (HAL)](https://hal.science/hal-03621538)

<p align="center">
  <a href="docs/presentation.mp4"><img src="docs/gifs/04_unfolding.gif" width="80%" alt="An iterative algorithm becomes a neural network: each iteration is a layer"></a>
  <br>
  <b>▶ <a href="docs/presentation.mp4">Watch the 4-minute video presentation</a></b> (MP4, 12 MB)
</p>

**In one sentence:** we turn four optimisation algorithms for image denoising
into small neural networks, one layer per iteration, and check whether the faster
algorithms give the better networks. For Chambolle–Pock they do: its accelerated
version gives the best network, better than a standard CNN of the same size.

**Contents:**
[The paper in 8 pictures](#the-paper-in-8-pictures) ·
[Quick start](#quick-start) ·
[Examples](#examples) ·
[What is in this repository](#what-is-in-this-repository) ·
[Rebuild the video](#rebuild-the-video-and-gifs) ·
[Citation](#citation)

---

## The paper in 8 pictures

### 1. The problem

<img src="docs/gifs/01_problem.gif" width="60%" align="right">

We observe **z = x + n**: the clean image *x* plus Gaussian noise *n*.

Many images could explain *z*. To pick one, we need a **prior**: what a clean
image should look like.

<br clear="right">

### 2. The model: total variation

<img src="docs/gifs/02_model.gif" width="60%" align="right">

$$\min_x\ \tfrac12\|x-z\|_2^2+\lambda\,\|Dx\|_1$$

- the first term keeps *x* close to the noisy data;
- the second term, with *D* the image gradient, prefers images made of flat
  regions separated by sharp edges.

Unlike a blur, this removes noise but keeps the edges.

<br clear="right">

### 3. Algorithms, slow and fast

<img src="docs/gifs/03_algorithms.gif" width="60%" align="right">

The problem has no closed-form solution. Proximal algorithms solve it one
simple step at a time:

- **ISTA**, and **FISTA**, its accelerated version;
- **Chambolle–Pock (CP)**, and **ScCP**, its accelerated version for strongly
  convex problems.

The accelerated versions come with faster convergence guarantees.

<br clear="right">

### 4. Unfolding: each iteration becomes a layer

<img src="docs/gifs/04_unfolding.gif" width="60%" align="right">

Run *K* = 13 iterations of an algorithm, replace the operator *D* of each
iteration by a learned pair of 3×3 convolutions (*D₁*, *D₂*), and train
everything end to end on pairs of clean and noisy images.

This gives four networks: **Deep-ISTA, Deep-FISTA, Deep-CP, Deep-ScCP**, with
about 15 000 parameters each.

<br clear="right">

### 5. Why HardTanh?

<img src="docs/gifs/05_activation.gif" width="60%" align="right">

The activation function is not chosen: the algorithm gives it.

The proximity operator of the conjugate of the ℓ1-norm is a clip to [−λ, λ],
which is exactly the **HardTanh** activation.

<br clear="right">

### 6. Learned step sizes

<img src="docs/gifs/06_step_sizes.gif" width="60%" align="right">

Deep-CP learns one step size per layer.

Deep-ScCP learns only the first one; the strong-convexity rule
σₖ₊₁ = σₖ / √(1 + 2γσₖ) gives all the others, as in the algorithm.

<br clear="right">

### 7. Inside the network

<img src="docs/gifs/07_layer_by_layer.gif" width="60%" align="right">

The image estimate after each layer, on the 200 test images:

- Deep-ScCP improves the image layer after layer, like the algorithm it unrolls;
- in Deep-ISTA and Deep-FISTA, the intermediate estimates are not images: only
  the last layer is.

<br clear="right">

### 8. Results

<img src="docs/gifs/08_results.gif" width="60%" align="right">

Mean PSNR on the 200 BSDS500 test images, noise σ = 50 (higher is better):

| Method | PSNR (dB) |
|---|---|
| noisy image | 14.15 |
| TV, not learned | 25.11 |
| Deep-ISTA / Deep-FISTA¹ | 24.40 / 23.99 |
| Deep-CP | 25.43 |
| DnCNN, same size | 25.92 |
| **Deep-ScCP** | **26.23** |

¹ The released Deep-FISTA weights were trained for 100 epochs instead of 500.

<br clear="right">

---

## Quick start

```bash
git clone https://github.com/HoangTrieuVy/Deep-Unfolding-Networks-for-Image-Denoising
cd Deep-Unfolding-Networks-for-Image-Denoising
pip install -r requirements.txt
```

Add noise to a photo and denoise it with the best network (prints PSNR and SSIM):

```bash
python scripts/denoise.py --weights pretrained/unfolded_ScCP_K13_F21_sigma50.pt --clean photo.jpg --sigma 50 --out denoised.png
```

Or denoise an image that is already noisy: `--noisy noisy.png` instead of `--clean ... --sigma 50`.

From Python:

```python
import torch
from unfolded_denoising.checkpoints import load_weights

model = load_weights("pretrained/unfolded_ScCP_K13_F21_sigma50.pt")
with torch.no_grad():
    x_hat = model(z)          # z: (N, 3, H, W) tensor, values in [0, 1]
```

The pretrained networks, in `pretrained/`:

| File | Network | PSNR (dB) |
|---|---|---|
| `unfolded_ISTA_K13_F21_sigma50.pt` | Deep-ISTA | 24.40 |
| `unfolded_FISTA_K13_F21_sigma50.pt` | Deep-FISTA (100 epochs) | 23.99 |
| `unfolded_CP_K13_F21_sigma50.pt` | Deep-CP | 25.43 |
| `unfolded_ScCP_K13_F21_sigma50.pt` | **Deep-ScCP** | **26.23** |
| `DnCNN_K9_F13_sigma50.pt` | DnCNN | 25.92 |
| `DnCNN_K9_F13_sigma25.pt` | DnCNN for σ = 25 | – |

The networks are not blind: use them at the noise level they were trained for (σ = 50).

---

## Examples

Test images with noise σ = 50, denoised by Deep-ScCP (PSNR under each image):

<p align="center"><img src="docs/figures/denoising_examples.jpg" width="70%" alt="Noisy, denoised by Deep-ScCP, and original images of a jet, a tiger and a zebra"></p>

All five networks on one image, with a zoomed detail (PSNR / SSIM under each):

![The five networks on the tiger image](docs/figures/gallery/108036.jpg)

More images: [jet](docs/figures/gallery/10081.jpg) ·
[windmills](docs/figures/gallery/118031.jpg) ·
[zebra](docs/figures/gallery/130066.jpg) ·
[faces](docs/figures/gallery/14085.jpg) ·
[bird](docs/figures/gallery/163004.jpg)

| Script | What it does |
|---|---|
| [`scripts/denoise.py`](scripts/denoise.py) | denoise one image with a pretrained network |
| [`scripts/evaluate.py`](scripts/evaluate.py) | mean PSNR of weight files on the test set |
| [`examples/make_examples.py`](examples/make_examples.py) | run the five networks on test images (data for the figures and the video) |
| [`examples/classical_baselines.py`](examples/classical_baselines.py) | Gaussian filter, TV, and Mumford–Shah with [P-DMS-AT](https://github.com/HoangTrieuVy/P-DMS-AT) on the same test set |
| [`examples/make_readme_figure.py`](examples/make_readme_figure.py) | the before/after figure above |

---

## What is in this repository

```
unfolded_denoising/       the method (PyTorch)
  models.py                 Deep-ISTA, Deep-FISTA, Deep-CP, Deep-ScCP and DnCNN
  lipschitz.py              Lipschitz bound of a network (Section II-D)
  training.py, data.py      training loop and BSDS500 loading
  checkpoints.py            safe loading of the weights
scripts/                  denoise, evaluate, train, make_noisy_dataset
pretrained/               the released networks
examples/                 runnable examples (see above)
visualizations/           Manim scenes behind the video and the GIFs
docs/                     presentation.mp4, GIFs and figures
tests/                    unit tests: python -m pytest
checkpoints/              original experiment checkpoints (see checkpoints/README.md)
print_results/            figures of the paper and the MATLAB scripts that plot them
AUDIT.md                  code audit and notes on the paper
```

<details>
<summary><b>Train a network</b></summary>

1. Download [BSDS500](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/BSR_bsds500.tgz)
   and extract it so that `data/BSDS500/data/images/{train,test}` exist.
2. Make the noisy copies once (seeded, so every model sees the same noise):

   ```bash
   python scripts/make_noisy_dataset.py --root data/BSDS500/data/images --sigma 50
   ```

3. Train with the settings of the paper (Adam, learning rate 1e-4, 500 epochs, batch 10):

   ```bash
   python scripts/train.py --model unfolded_ScCP --K 13 --F 21 --sigma 50 --epochs 500 --batch-size 10
   ```

   `--model` is one of `DnCNN`, `unfolded_ISTA`, `unfolded_FISTA`, `unfolded_CP`, `unfolded_ScCP`.
   Each run writes `runs/<name>/` (training history, `last.pt`, best weights `best.pt`);
   running the same command again resumes it.

4. Compare weight files on the test set:

   ```bash
   python scripts/evaluate.py --images data/BSDS500/data/images/test --sigma 50 pretrained/*sigma50.pt runs/*/best.pt
   ```

Fig. 2 of the paper is a loop over `--K` in {5, 13, 21, 29, 37} and `--F` in {13, 21, 29, 37, 45}.
</details>

<details>
<summary><b>Lipschitz bound</b></summary>

```python
from unfolded_denoising.lipschitz import lipschitz_bound
chi = lipschitz_bound(model, image_shape=(1, 3, 64, 64), definition="paper")
```

`definition="paper"` computes χ = ∏ₖ ‖W⁽ᵏ⁾‖ as in Section II-D, with the terms
`D₁z` treated as constants. `definition="input"` also counts the path from the
input to every layer, which makes χ a true bound on ‖f(z + e) − f(z)‖ / ‖e‖.
</details>

<details>
<summary><b>Differences from the paper, and the original code</b></summary>

- The released Deep-CP weights were trained with the extrapolation `x_k − x_{k−1}`,
  not the `2x_k − x_{k−1}` of the paper. `--cp-extrapolation paper` trains with the
  paper's version. [AUDIT.md](AUDIT.md) lists every difference found.
- The tests check that the code gives the same outputs as the original
  implementation on every released network. The original scripts are in the git
  history (commit `a5cb9c9`), and the original command line still works:

  ```bash
  cd examples && python unrolled_NN_denoiser.py --model unfolded_ScCP --i 10081.jpg --n 10081_noisy.jpg
  ```

- `examples/classical_baselines.py` imports the `pdms` package of
  [P-DMS-AT](https://github.com/HoangTrieuVy/P-DMS-AT) (MIT licence): pass its
  folder with `--pdms`.
</details>

---

## Rebuild the video and GIFs

The animations are made with [Manim](https://www.manim.community/). Install it,
plus LaTeX and the CMU Serif font (see [`requirements-viz.txt`](requirements-viz.txt)),
and download BSDS500 as in *Train a network*. Then:

```bash
pip install -r requirements-viz.txt
python examples/make_examples.py --images data/BSDS500/data/images/test
python examples/classical_baselines.py --images data/BSDS500/data/images --pdms path/to/P-DMS-AT
bash visualizations/make_presentation.sh        # -ql for a quick low-quality draft
```

This renders every scene, joins them into `docs/presentation.mp4` and rewrites
`docs/gifs/` and `docs/figures/`.

---

## Citation

```bibtex
@inproceedings{le2022faster,
  title     = {The faster proximal algorithm, the better unfolded deep learning architecture?
               The study case of image denoising},
  author    = {Le, Hoang Trieu Vy and Pustelnik, Nelly and Foare, Marion},
  booktitle = {European Signal Processing Conference (EUSIPCO)},
  year      = {2022}
}
```

GPL-3.0 License, see [LICENSE.md](LICENSE.md).
