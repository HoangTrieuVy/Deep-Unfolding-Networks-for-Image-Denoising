"""Classical (non-learned) denoisers on the same data as the networks, for the
state-of-the-art explainer (``visualizations/sota_scene.py``).

    python examples/classical_baselines.py --images data/BSDS500/data/images \
        --pdms /path/to/P-DMS-AT

Methods, each with its hyperparameters tuned for PSNR on a few *training*
images (grid search), then evaluated on the test images with the noise of
``scripts/evaluate.py`` (320x320 centre crops, sigma = 50, seed 0):

* Gaussian smoothing (local averaging);
* total variation (Rudin, Osher & Fatemi 1992): min 1/2 ||x - z||^2 + lam ||D x||_{1,2}
  with D the discrete gradient, solved by FISTA on the dual problem (the very
  scheme the paper unrolls, with D fixed);
* discrete Mumford-Shah with Ambrosio-Tortorelli edge penalisation (Le,
  Pustelnik & Foare, IEEE SPL 2022), solved by SL-PAM with the ``pdms`` package
  of https://github.com/HoangTrieuVy/P-DMS-AT (reference reimplementation on
  branch ``claude/wonderful-turing-snopae``). Pass its folder with ``--pdms``.

It also records the convergence of ISTA, FISTA, CP and ScCP on the TV problem
for one image. Everything goes to ``examples/output/`` (``baselines.json`` and
``tiles/<image>/{gaussian,TV,DMS,DMS_edges}.png``).
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "examples" / "output"
SIZE = 320
EXAMPLES = ["10081", "108036", "130066", "118031", "14085", "163004"]


# --------------------------------------------------------------------------- #
# data
# --------------------------------------------------------------------------- #
def crop(a, size=SIZE):
    top, left = (a.shape[0] - size) // 2, (a.shape[1] - size) // 2
    return a[top:top + size, left:left + size]


def load_split(folder, sigma, seed):
    """Same images, order and noise as scripts/evaluate.py (values in [0, 1])."""
    rng = np.random.default_rng(seed)
    names, clean, noisy = [], [], []
    for path in sorted(p for p in Path(folder).iterdir() if p.suffix.lower() == ".jpg"):
        c = np.asarray(Image.open(path).convert("RGB"), dtype=np.float64)
        n = c + sigma * rng.standard_normal(c.shape)
        names.append(path.stem)
        clean.append(crop(c) / 255)
        noisy.append(crop(n) / 255)
    return names, clean, noisy


def psnr(x, ref):
    return float(10 * np.log10(1 / np.mean((x - ref) ** 2)))


def save(img, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((np.clip(img, 0, 1) * 255).round().astype(np.uint8)).save(path)


# --------------------------------------------------------------------------- #
# total variation: four proximal algorithms
# --------------------------------------------------------------------------- #
def grad(x):
    """(H, W, C) -> (H, W, C, 2), forward differences, Neumann boundary."""
    g = np.zeros(x.shape + (2,))
    g[:, :-1, :, 0] = x[:, 1:] - x[:, :-1]
    g[:-1, :, :, 1] = x[1:] - x[:-1]
    return g


def grad_t(g):
    out = np.zeros(g.shape[:-1])
    out[:, :-1] -= g[:, :-1, :, 0]
    out[:, 1:] += g[:, :-1, :, 0]
    out[:-1] -= g[:-1, :, :, 1]
    out[1:] += g[:-1, :, :, 1]
    return out


NORM_D2 = 8.0  # ||D||^2 <= 8


def proj_ball(u, lam):
    """Projection onto {u : |u_pixel|_2 <= lam}, the norm taken over channels and directions:
    the prox of the conjugate of lam ||.||_{1,2} (a vector HardTanh)."""
    n = np.sqrt((u ** 2).sum(axis=(2, 3), keepdims=True))
    return u / np.maximum(1, n / lam)


def tv_objective(x, z, lam):
    return 0.5 * np.sum((x - z) ** 2) + lam * np.sqrt((grad(x) ** 2).sum(axis=(2, 3))).sum()


SCCP_TAU0 = 3.0  # initial primal step of ScCP (its dual step is 1 / (8 tau0))


def tv_denoise(z, lam, algo="FISTA", n_iter=200, callback=None):
    """Minimise 1/2||x - z||^2 + lam ||D x||_{1,2}; ``callback(x)`` is called
    with the primal iterate after every iteration."""
    if algo in ("ISTA", "FISTA"):  # dual: min 1/2||D^T u - z||^2 + i_{ball}(u)
        tau = 1 / NORM_D2
        u = np.zeros(z.shape + (2,))
        y, t = u, 1.0
        for _ in range(n_iter):
            u_new = proj_ball(y + tau * grad(z - grad_t(y)), lam)
            if algo == "FISTA":
                t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
                y = u_new + (t - 1) / t_new * (u_new - u)
                t = t_new
            else:
                y = u_new
            u = u_new
            if callback is not None:
                callback(z - grad_t(u))
        return z - grad_t(u)
    # Chambolle-Pock on min_x 1/2||x - z||^2 + lam||Dx||: dual step s, primal step p
    x = z.copy()
    x_bar = x.copy()
    u = np.zeros(z.shape + (2,))
    if algo == "ScCP":
        p = SCCP_TAU0
        s = 0.99 / (p * NORM_D2)
    else:
        p = s = 0.99 / np.sqrt(NORM_D2)
    for _ in range(n_iter):
        u = proj_ball(u + s * grad(x_bar), lam)
        x_new = (x - p * grad_t(u) + p * z) / (1 + p)
        if algo == "ScCP":  # [Chambolle & Pock 2011, Alg. 2], gamma = 1
            theta = 1 / np.sqrt(1 + 2 * p)
            p, s = theta * p, s / theta
        else:
            theta = 1.0
        x_bar = x_new + theta * (x_new - x)
        x = x_new
        if callback is not None:
            callback(x)
    return x


# --------------------------------------------------------------------------- #
# workers
# --------------------------------------------------------------------------- #
_PDMS = None


def _dms(args):
    z, beta, lamb, n_iter = args
    from pdms.solver import dms
    r = dms(z, beta=beta, lamb=lamb, algo="SLPAM", norm="AT", max_iter=n_iter)
    return r.x, r.e


def _init(pdms_path):
    sys.path.insert(0, pdms_path)


def tune(name, fn, grid, clean, noisy):
    scores = {}
    for params in grid:
        scores[params] = np.mean([psnr(fn(z, *params), c) for z, c in zip(noisy, clean)])
    best = max(scores, key=scores.get)
    print(f"{name}: best {best} ({scores[best]:.2f} dB on the tuning images)")
    return best, {str(k): v for k, v in scores.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images", required=True, type=Path, help="BSDS500 images folder (with train/ and test/)")
    p.add_argument("--pdms", required=True, help="folder of a P-DMS-AT checkout holding the pdms package")
    p.add_argument("--sigma", type=float, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-tune", type=int, default=6, help="training images used for the grid search")
    p.add_argument("--dms-iter", type=int, default=300)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    sys.path.insert(0, args.pdms)
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"sigma": args.sigma, "tuning": {}, "mean_psnr": {}, "examples": {}, "per_image": {}}

    # ---- tuning on training images ---------------------------------------
    _, tc, tn = load_split(args.images / "train", args.sigma, args.seed + 1)
    idx = np.linspace(0, len(tc) - 1, args.n_tune).astype(int)
    tc, tn = [tc[i] for i in idx], [tn[i] for i in idx]
    g_best, g_scores = tune("gaussian", lambda z, s: gaussian_filter(z, (s, s, 0)),
                            [(s,) for s in (0.8, 1.0, 1.2, 1.5, 1.8, 2.2)], tc, tn)
    tv_best, tv_scores = tune("TV", lambda z, lam: tv_denoise(z, lam),
                              [(lam,) for lam in (0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5)], tc, tn)
    grid = [(b, l) for b in (0.5, 1, 2, 4) for l in (5e-3, 1e-2, 2e-2)]
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.pdms,)) as ex:
        dms_scores = {}
        for b, l in grid:
            outs = list(ex.map(_dms, [(z, b, l, args.dms_iter) for z in tn]))
            dms_scores[(b, l)] = np.mean([psnr(x, c) for (x, _), c in zip(outs, tc)])
            print(f"  D-MS beta={b} lambda={l}: {dms_scores[(b, l)]:.2f}", flush=True)
    d_best = max(dms_scores, key=dms_scores.get)
    print(f"D-MS: best {d_best} ({dms_scores[d_best]:.2f} dB)")
    res["tuning"] = {"gaussian": {"best": g_best, "scores": g_scores},
                     "TV": {"best": tv_best, "scores": tv_scores},
                     "DMS": {"best": d_best, "scores": {str(k): v for k, v in dms_scores.items()}},
                     "n_images": args.n_tune}

    # ---- test set ------------------------------------------------------------
    names, clean, noisy = load_split(args.images / "test", args.sigma, args.seed)
    t0 = time.time()
    gauss = [gaussian_filter(z, (g_best[0], g_best[0], 0)) for z in noisy]
    tv = [tv_denoise(z, tv_best[0]) for z in noisy]
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(args.pdms,)) as ex:
        dms_out = list(ex.map(_dms, [(z, *d_best, args.dms_iter) for z in noisy]))
    print(f"test set done in {time.time() - t0:.0f}s")
    for key, outs in (("gaussian", gauss), ("TV", tv), ("DMS", [x for x, _ in dms_out])):
        scores = [psnr(x, c) for x, c in zip(outs, clean)]
        res["mean_psnr"][key] = float(np.mean(scores))
        res["per_image"][key] = dict(zip(names, scores))
        print(f"{key:9s} {res['mean_psnr'][key]:.2f} dB")
    for name in EXAMPLES:
        i = names.index(name)
        d = OUT / "tiles" / name
        save(gauss[i], d / "gaussian.png")
        save(tv[i], d / "TV.png")
        save(dms_out[i][0], d / "DMS.png")
        edges = dms_out[i][1].max(axis=2)  # strongest of the two directions
        save(np.repeat(edges[:, :, None], 3, axis=2), d / "DMS_edges.png")
        res["examples"][name] = {k: res["per_image"][k][name] for k in ("gaussian", "TV", "DMS")}

    # ---- convergence on the TV problem ---------------------------------------
    z = noisy[names.index("108036")]
    lam = tv_best[0]
    x_star = tv_denoise(z, lam, "CP", 20000)
    f_star = tv_objective(x_star, z, lam)
    gaps, dists = {}, {}
    for algo in ("ISTA", "FISTA", "CP", "ScCP"):
        g, d = [], []
        tv_denoise(z, lam, algo, 500, lambda x: (
            g.append(max((tv_objective(x, z, lam) - f_star) / f_star, 1e-14)),
            d.append(max(float(np.sum((x - x_star) ** 2) / np.sum(x_star ** 2)), 1e-14))))
        gaps[algo], dists[algo] = g, d
    res["convergence"] = {"image": "108036", "lambda": lam, "relative_gap": gaps,
                          "relative_distance": dists, "sccp_tau0": SCCP_TAU0}
    (OUT / "baselines.json").write_text(json.dumps(res, indent=1))
    print(f"wrote {OUT / 'baselines.json'}")


if __name__ == "__main__":
    main()
