"""Minimal training / evaluation loop (replaces the original ``nntools.Experiment``)."""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .metrics import psnr


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device) -> dict:
    """Mean MSE and mean per-image PSNR over the whole loader."""
    model.eval()
    mse_sum, psnr_sum, n = 0.0, 0.0, 0
    for noisy, clean, _ in loader:
        noisy, clean = noisy.to(device), clean.to(device)
        out = model(noisy)
        mse_sum += ((out - clean) ** 2).flatten(1).mean(1).sum().item()
        psnr_sum += psnr(out, clean).sum().item()
        n += noisy.shape[0]
    return {"loss": mse_sum / n, "psnr": psnr_sum / n}


def train(model: nn.Module, train_loader: DataLoader, test_loader: DataLoader, *,
          epochs: int, lr: float, out_dir: str | Path, device, eval_every: int = 1) -> list[dict]:
    """Adam + MSE, as in the paper. Writes ``last.pt`` (resumable),
    ``history.json`` and ``best.pt`` (weights only, best test PSNR) to ``out_dir``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history, start, best = [], 0, -float("inf")
    resume = out_dir / "last.pt"
    if resume.exists():
        state = torch.load(resume, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        history, start = state["history"], state["epoch"]
        best = max((h["test_psnr"] for h in history if "test_psnr" in h), default=best)
        print(f"resuming from epoch {start}")

    loss_fn = nn.MSELoss()
    for epoch in range(start, epochs):
        model.train()
        t0, loss_sum, n = time.time(), 0.0, 0
        for noisy, clean, _ in train_loader:
            noisy, clean = noisy.to(device), clean.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(noisy), clean)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * noisy.shape[0]
            n += noisy.shape[0]
        record = {"epoch": epoch + 1, "train_loss": loss_sum / n, "time": time.time() - t0}
        if (epoch + 1) % eval_every == 0 or epoch + 1 == epochs:
            metrics = evaluate(model, test_loader, device)
            record.update(test_loss=metrics["loss"], test_psnr=metrics["psnr"])
            if metrics["psnr"] > best:
                best = metrics["psnr"]
                torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()},
                           out_dir / "best_state_dict.pt")
        history.append(record)
        print(" | ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in record.items()))
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "history": history, "epoch": epoch + 1}, resume)
        (out_dir / "history.json").write_text(json.dumps(history, indent=1))
    return history
