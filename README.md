# Deep unfolding networks for image denoising

**Does a faster optimisation algorithm give a better neural network?**
This repository answers the question for image denoising. It has the code and
the pretrained networks of

> Hoang Trieu Vy Le, [Nelly Pustelnik](https://perso.ens-lyon.fr/nelly.pustelnik/), [Marion Foare](https://perso.ens-lyon.fr/marion.foare/),
> *The faster proximal algorithm, the better unfolded deep learning architecture? The study case of image denoising*,
> EUSIPCO 2022. [hal-03621538](https://hal.science/hal-03621538)

<p align="center"><img src="examples/gifs/Paper.gif" width="800" alt="The paper in 40 seconds: from the denoising problem to the unfolded network, then the results"></p>

<p align="center"><a href="examples/videos/Paper.mp4">Full-resolution video (40 s)</a></p>

## The idea in three steps

1. **A model.** The clean image `x` is recovered from the noisy image `z` by
   solving `min_x ½‖x − z‖² + ‖Dx‖₁`, which favours images made of flat regions separated by sharp edges.
2. **An algorithm.** Iterative algorithms solve this problem: ISTA, its faster
   version FISTA, Chambolle–Pock (CP) and its faster version ScCP.
3. **A network.** Run K iterations of an algorithm, make the operator `D` of
   each iteration learnable, and train the result like a neural network.
   This is *unfolding*: each iteration becomes a layer.

## The answer

Mean PSNR on the 200 BSDS500 test images with strong noise (σ = 50).
Higher is better; every network has about 15 000 parameters.

| method | PSNR (dB) |
|---|---|
| noisy image | 14.15 |
| Deep-ISTA | 24.40 |
| Deep-FISTA (faster ISTA)¹ | 23.99 |
| Deep-CP | 25.43 |
| **Deep-ScCP (faster CP)** | **26.23** |
| DnCNN, a standard CNN of the same size | 25.92 |

Yes for Chambolle–Pock: the accelerated version gives the best network, better
than a classic CNN of the same size. The networks also stay readable: each
layer is one step of a known algorithm.

¹ The released Deep-FISTA weights were trained for 100 epochs instead of 500,
which explains why they score below Deep-ISTA.

## Examples

Test images from BSDS500 with strong noise added (σ = 50), denoised by the
best network. The number under each image is its PSNR (higher is better).

<p align="center"><img src="examples/figures/denoising_examples.jpg" width="700" alt="Noisy, denoised by Deep-ScCP, and original images of a jet, a tiger and a zebra"></p>

All five networks side by side: [examples/README.md](examples/README.md).

## Try it

```bash
git clone https://github.com/HoangTrieuVy/Deep-Unfolding-Networks-for-Image-Denoising
```

```bash
cd Deep-Unfolding-Networks-for-Image-Denoising
```

```bash
pip install -r requirements.txt
```

Add noise to a photo and denoise it with the best network (prints PSNR and SSIM):

```bash
python scripts/denoise.py --weights pretrained/unfolded_ScCP_K13_F21_sigma50.pt --clean photo.jpg --sigma 50 --out denoised.png
```

## More

- [docs/USAGE.md](docs/USAGE.md): pretrained weights, denoising your own noisy images, training, evaluation, Lipschitz bound, repository layout.
- [examples/README.md](examples/README.md): image gallery, more animations, a 3-minute video on the state of the art, classical baselines (Gaussian filter, TV, Mumford–Shah).
- [AUDIT.md](AUDIT.md): code review and the known differences between the code and the paper.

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
