"""Unfolded proximal networks for Gaussian denoising, plus the DnCNN baseline.

Reference: H. T. V. Le, N. Pustelnik, M. Foare, "The faster proximal algorithm,
the better unfolded deep learning architecture? The study case of image
denoising", EUSIPCO 2022 (hal-03621538).

All networks map a noisy image ``z`` (N, C, H, W), values roughly in [0, 1],
to a denoised estimate of the same shape. They solve, approximately,

    min_x  1/2 ||x - z||^2 + ||D x||_1

by running ``K`` iterations of a proximal algorithm whose linear operators are
learned per layer: ``D1[k]`` (image -> |F| features, plays tau_k * D) and
``D2[k]`` (features -> image, plays D^T). The proximity operator of the
conjugate of the l1-norm is a clip to [-1, 1], i.e. ``hardtanh``
(Proposition 1 of the paper); the threshold is absorbed into ``D1``.

Naming in the paper / in this module / in the original code and checkpoints:

=================  ===================  ===============================
paper              this module           original code (config.txt)
=================  ===================  ===============================
Deep-ISTA-GD       ``UnfoldedISTA``      ``unfolded_ISTA``
Deep-FISTA-GD      ``UnfoldedFISTA``     ``unfolded_FISTA``
Deep-CP-GD         ``UnfoldedCP``        ``unfolded_CP`` / ``unfolded_CP_v3``
Deep-ScCP-GD       ``UnfoldedScCP``      ``unfolded_ScCP`` / ``unfolded_CP_v2``
DnCNN [15]         ``DnCNN``             ``DnCNN``
=================  ===================  ===============================
"""
from __future__ import annotations

from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

__all__ = [
    "DnCNN",
    "UnfoldedISTA",
    "UnfoldedFISTA",
    "UnfoldedCP",
    "UnfoldedScCP",
    "MODELS",
    "build_model",
    "count_parameters",
]


def _conv(c_in: int, c_out: int, bias: bool = False) -> nn.Conv2d:
    return nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=bias)


def count_parameters(model: nn.Module) -> int:
    """Number of trainable scalars in ``model``."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# --------------------------------------------------------------------------- #
# Black-box baseline
# --------------------------------------------------------------------------- #
class DnCNN(nn.Module):
    """DnCNN (Zhang et al., 2017) as re-implemented for the paper.

    ``K`` hidden conv+BN+ReLU blocks of width ``F`` between an input and an
    output convolution, with a global residual connection.

    Args:
        K: number of hidden blocks (total depth is ``K + 2`` convolutions).
        F: number of feature channels.
        channels: image channels.
        bn_eps: epsilon of the batch-norm layers. The original code called
            ``nn.BatchNorm2d(F, F)``, whose second positional argument is
            ``eps``, so the released weights were trained with ``eps = F``.
            ``None`` (default) keeps that value so the released weights
            reproduce; pass ``1e-5`` for the standard setting when training
            from scratch.
    """

    def __init__(self, K: int = 9, F: int = 13, channels: int = 3, bn_eps: float | None = None):
        super().__init__()
        self.K, self.F = K, F
        eps = float(F) if bn_eps is None else bn_eps
        self.conv = nn.ModuleList(
            [_conv(channels, F, bias=True)]
            + [_conv(F, F, bias=True) for _ in range(K)]
            + [_conv(F, channels, bias=True)]
        )
        self.bn = nn.ModuleList(nn.BatchNorm2d(F, eps=eps) for _ in range(K))
        for conv in self.conv[:-1]:
            nn.init.kaiming_normal_(conv.weight, nonlinearity="relu")
        for bn in self.bn:
            nn.init.constant_(bn.weight, 1.25 * F ** 0.5)

    def forward(self, z: Tensor) -> Tensor:
        h = F.relu(self.conv[0](z))
        for conv, bn in zip(self.conv[1:-1], self.bn):
            h = F.relu(bn(conv(h)))
        return self.conv[-1](h) + z


# --------------------------------------------------------------------------- #
# Unfolded networks
# --------------------------------------------------------------------------- #
class _Unfolded(nn.Module):
    """Shared storage: one analysis conv ``D1[k]`` and one synthesis conv
    ``D2[k]`` per layer, all 3x3 and bias-free."""

    def __init__(self, K: int, F: int, channels: int = 3):
        super().__init__()
        if K < 1:
            raise ValueError(f"K must be >= 1, got {K}")
        self.K, self.F = K, F
        self.D1 = nn.ModuleList(_conv(channels, F) for _ in range(K))
        self.D2 = nn.ModuleList(_conv(F, channels) for _ in range(K))
        # He initialisation of every operator. (The original code only
        # initialised the first K of the 2K convolutions this way; this has
        # no effect on released weights, only on training from scratch.)
        for conv in (*self.D1, *self.D2):
            nn.init.kaiming_normal_(conv.weight, nonlinearity="relu")


class UnfoldedFISTA(_Unfolded):
    """Deep-FISTA-GD (Network 1): FISTA on the dual problem, unrolled.

    For k = 0..K-1, with u_{-1} = u_0 = D1[0] z::

        y_k     = (1 + a_k) u_k - a_k u_{k-1}
        u_{k+1} = hardtanh( (Id - D1[k] D2[k]) y_k + D1[k] z )

    and the output is ``x = z - D2[K-1] u_K``. The inertial weights a_k are
    learned (one per layer from k = 1; at k = 0 the inertial term vanishes).
    """

    def __init__(self, K: int, F: int, channels: int = 3):
        super().__init__(K, F, channels)
        self.alpha = nn.Parameter(torch.ones(K - 1))

    def inertia(self, k: int) -> Tensor | float:
        return self.alpha[k - 1]

    def step(self, k: int, u: Tensor, u_prev: Tensor) -> Tensor:
        """Linear part of layer k (pre-activation, without the ``D1[k] z`` bias)."""
        if k == 0:
            y = u  # u == u_prev, the inertial term is zero
        else:
            a = self.inertia(k)
            y = (1 + a) * u - a * u_prev
        return y - self.D1[k](self.D2[k](y))

    def _dual_iterates(self, z: Tensor):
        u = u_prev = self.D1[0](z)
        for k in range(self.K):
            u, u_prev = F.hardtanh(self.step(k, u, u_prev) + self.D1[k](z)), u
            yield k, u

    def forward(self, z: Tensor) -> Tensor:
        for _, u in self._dual_iterates(z):
            pass
        return z - self.D2[-1](u)

    def iterates(self, z: Tensor) -> list[Tensor]:
        """Image estimate after each layer, ``z - D2[k] u_{k+1}`` (the primal
        point associated with the current dual iterate). The last one is the
        network output. For inspection; ``forward`` does not compute them."""
        return [z - self.D2[k](u) for k, u in self._dual_iterates(z)]


class UnfoldedISTA(UnfoldedFISTA):
    """Deep-ISTA-GD: Deep-FISTA-GD with all inertial weights fixed to 0."""

    def __init__(self, K: int, F: int, channels: int = 3):
        _Unfolded.__init__(self, K, F, channels)

    def inertia(self, k: int) -> float:
        return 0.0


class UnfoldedCP(_Unfolded):
    """Deep-CP-GD (Network 2, gamma = 0): Chambolle-Pock, unrolled.

    For k = 0..K-1, with x_{-1} = x_0 = z and u_0 = D1[0] z::

        u_{k+1} = hardtanh( u_k + D1[k] e_k )
        x_{k+1} = (s_k z + x_k - s_k D2[k] u_{k+1}) / (1 + s_k)

    with a learned primal step s_k per layer. The output is x_K.

    Args:
        extrapolation: how ``e_k`` is formed from the two last primal iterates.
            ``"paper"``: e_k = 2 x_k - x_{k-1}, the Chambolle-Pock
            extrapolation (eq. (4) of the paper with alpha_k = 1).
            ``"legacy"`` (default): e_k = x_k - x_{k-1}, which is what the
            original code computes and what the released ``unfolded_CP``
            weights were trained with. See AUDIT.md.
    """

    def __init__(
        self,
        K: int,
        F: int,
        channels: int = 3,
        extrapolation: Literal["legacy", "paper"] = "legacy",
    ):
        super().__init__(K, F, channels)
        if extrapolation not in ("legacy", "paper"):
            raise ValueError(f"unknown extrapolation {extrapolation!r}")
        self.extrapolation = extrapolation
        self.sigma = nn.Parameter(torch.ones(K))

    def step_sizes(self) -> Tensor:
        """Primal step sizes s_0..s_{K-1}."""
        return self.sigma

    def extrapolate(self, k: int, x: Tensor, x_prev: Tensor, coeffs: Tensor) -> Tensor:
        if self.extrapolation == "legacy":
            return x - x_prev
        return 2 * x - x_prev

    def extrapolation_coeffs(self, steps: Tensor) -> Tensor:
        """Inertial coefficients alpha_k (unused by plain CP)."""
        return torch.ones_like(steps)

    def forward(self, z: Tensor) -> Tensor:
        return self.iterates(z)[-1]

    def iterates(self, z: Tensor) -> list[Tensor]:
        """Primal iterates x_1, ..., x_K; the last one is the network output."""
        steps = self.step_sizes()
        coeffs = self.extrapolation_coeffs(steps)
        x = x_prev = z
        u = self.D1[0](z)
        out = []
        for k in range(self.K):
            u = F.hardtanh(u + self.D1[k](self.extrapolate(k, x, x_prev, coeffs)))
            s = steps[k]
            x, x_prev = (s / (s + 1)) * z + (1 / (1 + s)) * x - (s / (s + 1)) * self.D2[k](u), x
            out.append(x)
        return out


class UnfoldedScCP(UnfoldedCP):
    """Deep-ScCP-GD (Network 2, gamma = 1): accelerated Chambolle-Pock that
    exploits the strong convexity of the data term.

    Only the first primal step s_0 is learned; the others follow the schedule
    of [Chambolle & Pock 2011, Alg. 2] as written in eq. (4) of the paper::

        alpha_k = 1 / sqrt(1 + 2 gamma s_k),   s_{k+1} = alpha_k s_k

    and the extrapolation is e_k = (1 + alpha_k) x_k - alpha_k x_{k-1}.

    The original implementation (``unfolded_CP_v2``) wrote this schedule into
    the parameters in place during ``forward`` and left the last coefficient
    alpha_{K-1} as a free parameter; here it is computed, without side
    effects. On the released sigma = 50 weights the difference is 0.007 dB.
    """

    def __init__(self, K: int, F: int, channels: int = 3, gamma: float = 1.0):
        _Unfolded.__init__(self, K, F, channels)
        self.extrapolation = "accelerated"
        self.gamma = gamma
        self.sigma0 = nn.Parameter(torch.ones(()))

    def step_sizes(self) -> Tensor:
        steps = [self.sigma0]
        for _ in range(self.K - 1):
            steps.append(steps[-1] / torch.sqrt(1 + 2 * self.gamma * steps[-1]))
        return torch.stack(steps)

    def extrapolation_coeffs(self, steps: Tensor) -> Tensor:
        return 1 / torch.sqrt(1 + 2 * self.gamma * steps)

    def extrapolate(self, k: int, x: Tensor, x_prev: Tensor, coeffs: Tensor) -> Tensor:
        a = coeffs[k]
        return (1 + a) * x - a * x_prev


MODELS: dict[str, type[nn.Module]] = {
    "DnCNN": DnCNN,
    "unfolded_ISTA": UnfoldedISTA,
    "unfolded_FISTA": UnfoldedFISTA,
    "unfolded_CP": UnfoldedCP,
    "unfolded_ScCP": UnfoldedScCP,
}

#: Names that appear in the original code and in ``checkpoints/*/config.txt``.
LEGACY_ALIASES = {"unfolded_CP_v3": "unfolded_CP", "unfolded_CP_v2": "unfolded_ScCP"}


def build_model(name: str, K: int, F: int, **kwargs) -> nn.Module:
    """Instantiate a model from its name (paper-code names and legacy aliases accepted)."""
    name = LEGACY_ALIASES.get(name, name)
    try:
        cls = MODELS[name]
    except KeyError:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(MODELS)}") from None
    return cls(K=K, F=F, **kwargs)
