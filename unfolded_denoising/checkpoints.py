"""Loading and saving weights.

Two formats are handled:

* **Weights files** (``pretrained/*.pt``, written by :func:`save_weights`): a
  dict with the model name, ``K``, ``F``, the noise level and a
  ``state_dict``. They contain tensors and plain Python values only, so they
  load with ``torch.load(..., weights_only=True)``: no code runs on load.
* **Legacy experiment checkpoints** (``checkpoints/**/checkpoint.pth.tar``,
  written by the original ``nntools.Experiment``): optimiser state, training
  history and a state_dict whose keys follow the original classes.
  :func:`convert_legacy_state_dict` maps them to this package's modules.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .models import LEGACY_ALIASES, build_model

# The legacy training history stores PSNR values as numpy scalars. Allowing
# exactly these globals keeps ``weights_only=True`` (no arbitrary code).
try:  # numpy >= 2
    from numpy._core.multiarray import scalar as _np_scalar
except ImportError:  # numpy < 2
    from numpy.core.multiarray import scalar as _np_scalar

_LEGACY_SAFE_GLOBALS = [
    (_np_scalar, "numpy.core.multiarray.scalar"),
    np.dtype,
    type(np.dtype(np.float64)),
    type(np.dtype(np.float32)),
]


def save_weights(model: nn.Module, path: str | Path, name: str,
                 model_kwargs: dict | None = None, **meta) -> None:
    """Write a weights-only file for ``model`` (see module docstring).

    ``model_kwargs`` are the extra constructor arguments (e.g.
    ``{"extrapolation": "paper"}``); ``meta`` is free-form information such
    as the noise level the model was trained for.
    """
    payload = {"model": name, "K": model.K, "F": model.F, "model_kwargs": model_kwargs or {}, **meta,
               "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()}}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_weights(path: str | Path, map_location: str | torch.device = "cpu", **model_kwargs) -> nn.Module:
    """Build the model stored in a weights file and load its parameters."""
    payload = torch.load(path, map_location=map_location, weights_only=True)
    kwargs = {**payload.get("model_kwargs", {}), **model_kwargs}
    model = build_model(payload["model"], payload["K"], payload["F"], **kwargs)
    model.load_state_dict(payload["state_dict"])
    return model.eval()


def load_legacy_checkpoint(path: str | Path) -> dict:
    """Read an original ``checkpoint.pth.tar`` without unpickling arbitrary code."""
    with torch.serialization.safe_globals(_LEGACY_SAFE_GLOBALS):
        return torch.load(path, map_location="cpu", weights_only=True)


def convert_legacy_state_dict(name: str, state: dict, K: int) -> dict:
    """Map a legacy state_dict (``conv.{2k}``/``conv.{2k+1}`` interleaved) to
    this package's layout (``D1.{k}``/``D2.{k}``).

    * FISTA: ``multip[0:K-1]`` -> ``alpha``; ``multip[K-1]`` was never used by
      the original forward pass and is dropped.
    * ScCP: ``sigma[0]`` -> ``sigma0``; the other ``sigma`` / ``alpha`` entries
      were overwritten by the forward pass from ``sigma[0]`` and are dropped.
    """
    name = LEGACY_ALIASES.get(name, name)
    if name == "DnCNN":
        return dict(state)
    out = {}
    for key, value in state.items():
        m = re.fullmatch(r"conv\.(\d+)\.weight", key)
        if m:
            i = int(m.group(1))
            out[f"D{1 + i % 2}.{i // 2}.weight"] = value
    if name == "unfolded_FISTA":
        out["alpha"] = state["multip"][: K - 1].clone()
    elif name == "unfolded_CP":
        out["sigma"] = state["sigma"].clone()
    elif name == "unfolded_ScCP":
        out["sigma0"] = state["sigma"][0].clone()
    return out


def parse_legacy_config(config_txt: str | Path) -> dict:
    """Extract model name, noise level and batch size from a legacy ``config.txt``."""
    text = Path(config_txt).read_text()
    model = re.search(r"^Net\((\w+)\(", text, re.M).group(1)
    sigma = int(re.search(r"TrainSet\(.*sigma=(\d+)\)", text).group(1))
    batch = int(re.search(r"^BatchSize\((\d+)\)", text, re.M).group(1))
    return {"model": LEGACY_ALIASES.get(model, model), "sigma": sigma, "batch_size": batch}


def infer_legacy_shape(name: str, state: dict) -> tuple[int, int]:
    """Return ``(K, F)`` of a legacy state_dict."""
    name = LEGACY_ALIASES.get(name, name)
    n_conv = sum(1 for k in state if re.fullmatch(r"conv\.\d+\.weight", k))
    F = state["conv.0.weight"].shape[0]
    K = n_conv - 2 if name == "DnCNN" else n_conv // 2
    return K, F
