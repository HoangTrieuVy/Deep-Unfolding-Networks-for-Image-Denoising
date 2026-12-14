# Audit of the code and of its match with the paper

Scope: the repository at commit `a5cb9c9` (`src/`, `examples/`, `print_results/`,
`checkpoints/`, `README.md`, `requirements.txt`) and the paper *The faster proximal algorithm, the better
unfolded deep learning architecture? The study case of image denoising*
(Le, Pustelnik, Foare, EUSIPCO 2022, hal-03621538v1).

File references `file:line` point to the original files at `a5cb9c9`
(`git show a5cb9c9:src/model.py`). Every numerical claim below was checked by
running code; the measurements use the 200 BSDS500 test images, 320×320
centre crops and σ = 50 noise drawn with seed 0. The original noise
realisation was not released, so numbers can differ from the authors' by a
few hundredths of a dB.

## 1. The paper in brief

* Problem (1): `x̂ = argmin ½‖x − z‖² + g(Dx)` with `g = ‖·‖₁`; the
  regularisation weight and the noise level are absorbed into `D`.
* Algorithms: ISTA/FISTA on the dual (3), Chambolle–Pock (CP) and its
  accelerated variant using the strong convexity of the data term (ScCP) (4).
* Unfolding: K iterations become K layers; `D` is replaced by two learned
  operators per layer, `D1[k] ≈ τ_k D` and `D2[k] ≈ Dᵀ` (Propositions 2–3);
  `prox` of `(λ‖·‖₁)*` is `HardTanh_λ` (Proposition 1).
* Robustness: χ = ∏ ‖W[k]‖ is used as a Lipschitz certificate (Sec. II-D, from
  Combettes & Pesquet 2020).
* Claims: the accelerated variants beat the plain ones for every (K, |F|);
  Deep-ScCP-GD is the best unfolded network and beats a parameter-matched
  DnCNN (K = 13, |F| = 21 vs DnCNN K = 9, |F| = 13, ~14.8k parameters).

## 2. Map from paper to code

| paper | original class (`src/model.py`) | name in `checkpoints/*/config.txt` | new class |
|---|---|---|---|
| Deep-ISTA-GD | `unfolded_ISTA` | `unfolded_ISTA` | `UnfoldedISTA` |
| Deep-FISTA-GD | `unfolded_FISTA` (`multip` = α) | `unfolded_FISTA` | `UnfoldedFISTA` (`alpha`) |
| Deep-CP-GD | `unfolded_CP` (second class of that name) | `unfolded_CP_v3` | `UnfoldedCP` |
| Deep-ScCP-GD | `unfolded_ScCP` | `unfolded_CP_v2` | `UnfoldedScCP` (`sigma0`) |
| DnCNN | `DnCNN` | `DnCNN` | `DnCNN` |

In the code, layer k uses `conv[2k]` as `D1[k]` (3 → |F| channels) and
`conv[2k+1]` as `D2[k]` (|F| → 3). The original classes were renamed after the
checkpoints were trained, so the names in `config.txt` differ from the ones in
`model.py` and in the README.

Measured on the released weights (σ = 50):

| model | ISTA | FISTA | CP | ScCP | DnCNN |
|---|---|---|---|---|---|
| PSNR (dB), all 200 test images | 24.40 | 23.99 | 25.43 | 26.23 | 25.92 |
| PSNR stored in the checkpoint history (last test batch only, see H1) | 24.26 | 24.27 | 25.07 | 25.72 | 25.44 |

The ScCP > DnCNN > CP ordering of the paper is reproduced. FISTA < ISTA is
not what the paper reports; the released FISTA weights were trained for 100
epochs instead of 500 (H4).

## 3. Findings

Severity: **Blocker** = the code cannot run as documented; **High** = changes
reported numbers or the meaning of an experiment; **Medium** = correctness or
reproducibility risk; **Low** = hygiene. "Fixed" refers to this branch.

### Blockers

| id | where | finding | status |
|---|---|---|---|
| B1 | `examples/unrolled_NN_denoiser.py` | The inference script imports `../src` relative to the current folder (works only when run from `examples/`), reads the full pickled checkpoints (fails on PyTorch ≥ 2.6, see B9), and `--saveresults` is `type=bool`, so any value, even `False`, turns it on. *(An earlier version of this audit said this script, the example images and `print_results/` were missing; that was wrong: my first file listing was truncated.)* | Fixed: same command line, now loads `pretrained/` weights and works from any folder. |
| B2 | `create_training_testing_data.py:3,5,35` | Imports modules that do not exist (`data`, `model_10_jan`); `sig` is never defined (commented out); `os` and `Image` only arrive through `from model_10_jan import *`. The dataset could not be generated. | Fixed: `scripts/make_noisy_dataset.py`. |
| B3 | `main.py:2,5`, `model.py:8`, `requirements.txt` | Hard imports of `GPUtil`, `numba` (unused) and `pandas` (unused), none in `requirements.txt`; `scikit-image` and `prettytable` are used but missing. | Fixed. |
| B4 | `main.py:409–422` | `compare_diff_F` reads `args.D`, which `argument.py` does not define (old `--C/--D` naming, still visible in `checkpoints/compare_diff_K/*C24_D33*`). | Removed. |
| B5 | `model.py:117–120` | `unfolded_CPv0.__init__` calls `super(unfolded_CP, self)`: `TypeError` on instantiation; it also builds `D2` with |F| output channels, which cannot work. Dead code. | Removed. |
| B6 | `nntools.py:271`, `nntools.py:15` | Training moves batches to `'cuda'` unconditionally (crashes on CPU while the model may be on CPU); `count_parameters` uses `PrettyTable` without importing it. | Fixed (`unfolded_denoising/training.py`). |
| B7 | `argument.py:17,18,20` | `--sigma` has no default, so the data path becomes `train_noise_None`; `type=tuple` turns `--image_size 180` into `('1', '8', '0')`. | Fixed. |
| B8 | README | The training command uses `--model unfolded_CP_v2`, which `main.py` rejects; the README says the pretrained DnCNN has "F=9 and K=13" (it is K = 9, F = 13). | Fixed. |
| B9 | `checkpoints/**/checkpoint.pth.tar` | The checkpoints are full pickles (optimiser state + numpy scalars in the history). Since PyTorch 2.6 `torch.load` defaults to `weights_only=True` and refuses them; loading them with `weights_only=False` executes arbitrary pickled code. | Fixed: converted to weights-only files in `pretrained/`; `load_legacy_checkpoint` reads the old files with an allow-list instead of unpickling code. |

### High

**H1. The reported test PSNR is the PSNR of the last test batch, with a non-standard peak.**
`utils.py:105` assigns `self.running_psnr = PSNR(d, y)` instead of accumulating,
so `summarize()` returns the PSNR of the last batch (10 of the 200 test
images), and `utils.py:41` uses `max(clean batch)²` as peak instead of 1. All
PSNR values in the training histories, hence the PSNR curves of Fig. 3 and the
maps of Fig. 2 if they were produced by this code, are last-batch values (see
the table in section 2: 0.1–0.5 dB below the full-set average). *Fixed*: `metrics.psnr` (peak 1,
per image) and `training.evaluate` (mean over the whole set).

**H2. "Deep-CP-GD" does not use the Chambolle–Pock extrapolation.**
`model.py:237` computes `temp = x1 - x0`, i.e. `D1[k](x_k − x_{k−1})`. Eq. (4)
with α_k = 1 (plain CP, as stated in Sec. III-A) gives `2x_k − x_{k−1}`. With
the code's version the first layer gets `temp = 0`, and `z` reaches the dual
update only through the initialisation `u_0 = D1[0] z`. The released CP weights
were trained this way, so the CP-vs-ScCP comparison is between ScCP and a
different network. *Kept by default* (the released weights depend on it);
`UnfoldedCP(extrapolation="paper")` / `train.py --cp-extrapolation paper`
implements eq. (4). Retraining CP with it is needed to confirm the CP-vs-ScCP
claim.

**H3. ScCP writes into its own parameters during `forward`.**
`model.py:192–194` overwrites `self.alpha.data[i-1]` and `self.sigma.data[i]`
in every forward pass. Consequences:
* only σ₀ is really learned; Adam computes and applies updates to
  `sigma[1:]` and `alpha[:K-1]` that are overwritten at the next forward;
* gradients do not flow through the schedule: σ₀ only receives the gradient
  of layer 0, although every σ_k depends on it;
* `alpha[K-1]` is never recomputed and stays a free parameter (1.26 in the
  released weights, while the schedule gives 0.93 and theory needs ≤ 1);
  `alpha[0]` has no effect (x₀ = x₋₁);
* running the model, even under `torch.no_grad()` in eval mode, modifies it;
  this breaks `DataParallel`, `torch.compile` and any assumption that
  inference is read-only.

*Fixed*: `UnfoldedScCP` learns `sigma0` and computes the schedule
functionally, with gradients. Measured impact on the released weights of
computing the last coefficient instead of using the free value: 26.234 →
26.227 dB.

**H4. The released FISTA weights are under-trained.**
`checkpoints/unfolded_FISTA/*F21_K13*` has 100 epochs of history; the other
released models have 500 (DnCNN σ = 25: 1000). This is why FISTA (23.99 dB)
scores below ISTA (24.40 dB) with the released weights, the opposite of the
paper's claim. `checkpoints/unfolded_FISTA/*F10_K10*` (4 epochs) and
`checkpoints/compare_diff_K/*CP_v3*param_42801` (2 epochs) are aborted runs.
*Not fixed* (needs retraining); documented in the README.

**H5. The χ (Lipschitz) code does not compute ‖W[k]‖.**
The power iteration needs `W` and its exact adjoint. In `main.py`:
* `op_W_k_T_ISTA` (line 72) applies `D1kT` to `u1` where the formula needs `u2`;
* `op_WT_k_CPv2` (line 91) divides by `1 + σ + 1`; `op_W_k_CPv3`
  (line 98–99) has `− x2` instead of `+ x2` and mixes `σ[k]` with `σ[k−1]`;
* `calul_norm_CPv3` normalises by `sqrt(‖x1‖ + ‖x2‖)` without squares (line 257);
* the product runs over k = 1..K−1, leaving out the first and last layers;
* the result is stored in `net.norm`, but `save_compare` saves
  `net.norm_net`, which is always 0, so χ was never written to disk.

The bottom row of Fig. 2 cannot be regenerated from this code, and for
ISTA/CP/ScCP it was likely computed with a wrong adjoint. *Fixed*:
`unfolded_denoising/lipschitz.py` obtains adjoints by automatic
differentiation; tests compare it with dense SVDs and check the bound
empirically.

**H6. The χ of the paper is not a bound for input perturbations, and it is extremely loose.**
(Paper-level remark, Sec. II-D.) In both networks the input enters every
layer through the bias `b[k] = D1[k] z`. The certificate of Combettes &
Pesquet assumes constant biases; when `z` is perturbed, every bias moves
too, so ∏‖W[k]‖ does not bound ‖f(z + ε) − f(z)‖/‖ε‖. Carrying `z` through
the layers gives a valid bound. On the released weights (48×48 inputs):

| | χ (paper definition) | χ (valid bound) | measured ‖f(z+ε)−f(z)‖/‖ε‖ |
|---|---|---|---|
| ISTA | 1.4e12 | 1.8e13 | 0.30 |
| FISTA | 7.6e12 | 2.2e13 | 1.63 |
| CP | 5.4e7 | 3.3e8 | 0.35 |
| ScCP | 1.4e8 | 3.1e8 | 0.26 |

A bound 8 to 13 orders of magnitude above the measured sensitivity says
little about robustness; ranking networks by it (Fig. 2, bottom) should be
read with care. Both definitions are available in
`lipschitz_bound(..., definition="paper" | "input")`.

**H7. The DnCNN baseline is weakened by a batch-norm bug.**
`model.py:33` calls `nn.BatchNorm2d(F, F)`: the second positional argument is
`eps`, so every BN layer uses ε = |F| (13 here) instead of 1e-5: it divides
by √(var + 13) instead of √(var + 1e-5), which barely normalises unless the
channel variance is well above 13. The baseline the paper compares against is therefore not a standard DnCNN.
*Kept by default* so that the released DnCNN weights reproduce;
`DnCNN(bn_eps=1e-5)` gives the standard layer for new trainings.

### Medium

| id | where | finding | status |
|---|---|---|---|
| M1 | `model.py:62,96,135,178,223` | Initialisation differs between the compared networks: ISTA He-initialises all convolutions but the last; FISTA, CP and ScCP loop over `range(K)` and so only initialise `conv[0..K-1]`, i.e. half of their operators (the others keep PyTorch's default). A confound in the comparison. | Fixed: all operators He-initialised (only affects new trainings). |
| M2 | `model.py:110` | `multip[K-1]` is never used (the last `y` is discarded): dead parameter, still exactly 1.0 in the checkpoint. | Fixed (`alpha` has K−1 entries). |
| M3 | everything | No seed for noise, initialisation or shuffling; the noisy `.mat` files were not released. Runs are not reproducible. | Fixed: `--seed` everywhere, seeded noise generator. |
| M4 | `nntools.py:158–160`, `main.py:447` | The test loader uses `drop_last=True` (drops 5 of 200 images at batch 15, 2 at batch 6); the per-image export loops over `range(199)` on a 200-image test set. | Fixed. |
| M5 | Paper vs data | The paper reports 300 training and 300 test images built from BSD500 and BSD300; the code reads BSDS500 `train/` (200) and `test/` (200) by default, and `create_training_testing_data.py` points to an undocumented `BSDS500_300` folder. The exact splits used for the paper are unclear. | Open question for the authors. |
| M6 | `nntools.py:177–182` | Resuming compares `repr(experiment)` to `config.txt`; any change in how PyTorch prints a module or optimiser raises "conflicting checkpoint". | Replaced by `training.train` (resumes from `last.pt`). |
| M7 | `nntools.py:282`, `nntools.py:173` | Without validation, the log line indexes `history[-1][0]` of a dict (crash); `k is not 'self'` compares identity of strings. | Replaced. |
| M8 | Paper eq. (4) vs [Chambolle & Pock 2011, Alg. 2] | In Alg. 2, the extrapolation after the primal step computed with τ_n uses θ_n = 1/√(1 + 2γτ_n). In eq. (4) and in the code, x_k is computed with σ_{k−1} but extrapolated with α_k from σ_k: an index shift worth double-checking. Also nothing keeps σ positive (σ < −½ gives NaN). | Kept as in the paper; documented. |
| M9 | Paper vs code | The paper's K counts layers including the final linear one; the code's K counts the activation layers, so the code builds K + 1 layers. `D1` and `D2` are untied (not `τD` and `Dᵀ`), so the convergence guarantees of the algorithms do not carry over to the trained networks. | Documented. |
| M10 | Paper | Experiments are reported for δ ∈ {50, 100}; no σ = 100 weights are released, while a σ = 25 DnCNN is. | Open. |

### Low

| id | finding | status |
|---|---|---|
| L1 | Committed IDE and cache files: `.idea/`, `src/__pycache__/` (including bytecode of modules absent from the repo: `MNISTtools`, `data`, `model_10_jan`), `.ipynb_checkpoints/` (only autosave copies, the notebooks themselves are missing) and an Emacs autosave `src/#model.py#` (with a typo `OCself` that would not run). | Removed; `.gitignore` added. |
| L2 | `requirements.txt` pins `tensorflow-estimator` and `gast` (unused), installs `argparse` from PyPI (shadows the standard library), and pins `Pillow==9.2.0`, a release with published security advisories. | Fixed. |
| L3 | About 40 % of `main.py` is commented-out code; `PSNR`, `SSIM` and `count_parameters` are defined three times with different formulas (`main.py:23` omits the square on the peak and uses the sum instead of the mean). | Rewritten. |
| L4 | `structural_similarity(..., multichannel=True)`: the argument is gone from recent scikit-image (with 0.26 the call fails on RGB images). | Fixed (`channel_axis`). |
| L5 | The code is under GPL-3.0 (`LICENSE.md`). `nntools.py` was third-party code (UCSD ECE285, 2019) shipped without a licence notice. | `nntools.py` is no longer used. |
| L6 | `checkpoints/README.md` was a placeholder; 17 MB of `compare_diff_K` experiment checkpoints use the old C/D naming and include aborted runs. | Documented in `checkpoints/README.md`. |

## 4. What changed on this branch

* New package `unfolded_denoising/` (models, data, metrics, training,
  Lipschitz, weight I/O) and `scripts/` replacing `src/`.
* The models are numerically equivalent to the original classes on every
  released checkpoint (tests `test_legacy_checkpoints_match_original_code`),
  apart from the ScCP last coefficient (H3, 0.007 dB).
* Behaviour that differs from the paper but is needed by the released weights
  (H2, H7) is kept by default and switchable.
* `pretrained/`: the six headline checkpoints as weights-only files.
* Tests (`pytest`) and a CI workflow; cleaned `requirements.txt`, `.gitignore`,
  `pyproject.toml`.

## 5. Recommended next steps

1. Retrain FISTA for 500 epochs, and CP with `--cp-extrapolation paper`,
   then regenerate Fig. 3 with the full-set PSNR (H1, H2, H4).
2. Recompute Fig. 2 (bottom) with `lipschitz.py`, and state which definition
   of χ is used (H5, H6).
3. Decide whether DnCNN should be retrained with standard batch-norm (H7).
4. Publish the exact train/test lists and the noise seed (M3, M5).
