"""Lipschitz certificates of the unfolded networks (Section II-D of the paper).

Every unfolded network is a chain ``eta_L o A_L o ... o eta_1 o A_1`` where
each ``A_l`` is affine and each ``eta_l`` applies either the identity or
``hardtanh`` component-wise, both 1-Lipschitz. Hence

    chi = prod_l ||W_l||,   W_l = linear part of A_l,

bounds the Lipschitz constant of the network, and ``||W_l||`` (spectral norm)
is computed by power iteration on ``W_l^T W_l``. The adjoint is obtained by
automatic differentiation, so it is exact by construction (the hand-written
transposes of the original code had errors, see AUDIT.md).

``definition`` selects what counts as the linear part:

* ``"paper"``: the noisy input ``z`` enters every layer through the bias
  ``b[k] = D1[k] z``, and the paper treats those biases as constants. This is
  the quantity plotted in Fig. 2 of the paper. Strictly speaking it is not a
  bound for perturbations of ``z``, since a perturbation of ``z`` also moves
  every bias.
* ``"input"``: ``z`` is carried along in the state (identity activation), so
  its contribution to every layer is part of ``W_l``. The product is then a
  valid bound: ``||f(z + e) - f(z)|| <= chi ||e||``.
"""
from __future__ import annotations

from typing import Callable, Literal, Sequence

import torch
from torch import Tensor

from .models import UnfoldedCP, UnfoldedFISTA

State = tuple[Tensor, ...]
Layer = Callable[[Tensor, State], State]  # (z, state) -> pre-activation state


def layer_maps(model) -> list[Layer]:
    """The affine layers of an unfolded network, as functions of (z, state).

    The first layer reads only ``z`` (its ``state`` argument is ``()``).
    Between layers the state is a pair: the activation is the identity on
    its first component (u_{k-1} for (F)ISTA, x_{k-1} for (Sc)CP) and
    ``hardtanh`` on its second (the dual variable). The last layer returns
    ``(output_image,)``.
    """
    K = model.K
    if isinstance(model, UnfoldedFISTA):  # also ISTA
        D1, D2 = model.D1, model.D2

        def first(z, _):
            u0 = D1[0](z)
            return u0, model.step(0, u0, u0) + D1[0](z)

        def middle(k):
            return lambda z, s: (s[1], model.step(k, s[1], s[0]) + D1[k](z))

        def last(z, s):
            return (z - D2[-1](s[1]),)

    elif isinstance(model, UnfoldedCP):  # also ScCP
        D1, D2 = model.D1, model.D2
        steps = model.step_sizes().detach()
        coeffs = model.extrapolation_coeffs(steps).detach()

        def primal(k, z, x_prev, u):
            s = steps[k]
            return (s / (s + 1)) * z + (1 / (1 + s)) * x_prev - (s / (s + 1)) * D2[k](u)

        def first(z, _):
            return z, D1[0](z) + D1[0](model.extrapolate(0, z, z, coeffs))

        def middle(k):
            def f(z, s):
                x_prev, u = s
                x = primal(k - 1, z, x_prev, u)
                return x, u + D1[k](model.extrapolate(k, x, x_prev, coeffs))
            return f

        def last(z, s):
            return (primal(K - 1, z, *s),)

    else:
        raise TypeError(f"no layer decomposition for {type(model).__name__}")

    return [first, *(middle(k) for k in range(1, K)), last]


def operator_norm(linear: Callable[..., Sequence[Tensor]], inputs: Sequence[Tensor],
                  n_iter: int = 500, tol: float = 1e-7, seed: int = 0) -> float:
    """Spectral norm of a linear map between tuples of tensors (power iteration).

    ``inputs`` only provides shapes, dtypes and devices.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    v = [torch.randn(t.shape, generator=gen, dtype=t.dtype).to(t.device) for t in inputs]
    rho = 0.0
    for _ in range(n_iter):
        n = torch.sqrt(sum((t ** 2).sum() for t in v))
        v = [t / n for t in v]
        out, vjp = torch.func.vjp(lambda *a: tuple(linear(*a)), *v)
        v = list(vjp(tuple(o.detach() for o in out)))
        v = [t.detach() for t in v]
        new = torch.sqrt(sum((t ** 2).sum() for t in v)).item()  # ||W^T W v|| -> ||W||^2
        if abs(new - rho) <= tol * max(new, 1e-30):
            rho = new
            break
        rho = new
    return rho ** 0.5


@torch.no_grad()
def layer_norms(model, image_shape=(1, 3, 64, 64),
                definition: Literal["paper", "input"] = "paper", **kwargs) -> list[float]:
    """Spectral norm of the linear part of each layer, see module docstring."""
    p = next(model.parameters())
    z0 = torch.zeros(image_shape, dtype=p.dtype, device=p.device)
    layers = layer_maps(model)
    with torch.enable_grad():
        shapes, s = [], ()
        for f in layers:  # record state shapes
            shapes.append(s)
            s = f(z0, s)
        norms = []
        for idx, (f, s_in) in enumerate(zip(layers, shapes)):
            n_state = len(s_in)
            is_last = idx == len(layers) - 1
            if definition == "paper":
                if n_state == 0:  # first layer: the input is the variable
                    lin, ins = (lambda z, f=f: f(z, ())), [z0]
                else:
                    lin, ins = (lambda *st, f=f: f(torch.zeros_like(z0), st)), list(s_in)
            elif definition == "input":
                # carry z along (identity activation), except out of the last layer
                if is_last:
                    lin = (lambda z, *st, f=f: f(z, st))
                else:
                    lin = (lambda z, *st, f=f: (z, *f(z, st)))
                ins = [z0, *s_in]
            else:
                raise ValueError(definition)
            # Every map is linear: the convolutions have no bias and the only
            # affine terms come from z, which is either a variable or zero.
            norms.append(operator_norm(lin, ins, **kwargs))
    return norms


def lipschitz_bound(model, **kwargs) -> float:
    """chi = product of the layer norms (see :func:`layer_norms`)."""
    out = 1.0
    for n in layer_norms(model, **kwargs):
        out *= n
    return out
