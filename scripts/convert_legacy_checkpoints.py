"""Convert original experiment checkpoints into weights-only files.

    python scripts/convert_legacy_checkpoints.py checkpoints/unfolded_ScCP/*/ --out pretrained

For each folder (holding ``checkpoint.pth.tar`` and ``config.txt``) writes
``<out>/<model>_K<K>_F<F>_sigma<sigma>.pt``, loadable with
``unfolded_denoising.checkpoints.load_weights``. The training history is kept
as a list of dicts of floats (``train_loss``, ``test_loss``, ``test_psnr_last_batch``).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from unfolded_denoising.checkpoints import (convert_legacy_state_dict, infer_legacy_shape,  # noqa: E402
                                            load_legacy_checkpoint, parse_legacy_config, save_weights)
from unfolded_denoising.models import build_model  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--out", type=Path, default=Path("pretrained"))
    args = p.parse_args()
    for folder in args.folders:
        cfg = parse_legacy_config(folder / "config.txt")
        ckpt = load_legacy_checkpoint(folder / "checkpoint.pth.tar")
        K, F = infer_legacy_shape(cfg["model"], ckpt["Net"])
        model = build_model(cfg["model"], K, F)
        model.load_state_dict(convert_legacy_state_dict(cfg["model"], ckpt["Net"], K))
        history = [{"train_loss": float(tr["loss"]), "test_loss": float(te["loss"]),
                    "test_psnr_last_batch": float(te["PSNR"])} for tr, te, *_ in ckpt["History"]]
        dst = args.out / f"{cfg['model']}_K{K}_F{F}_sigma{cfg['sigma']}.pt"
        save_weights(model, dst, cfg["model"], sigma=cfg["sigma"], epochs=len(history),
                     batch_size=cfg["batch_size"], source=str(folder), history=history)
        print(f"{folder} -> {dst} ({len(history)} epochs)")


if __name__ == "__main__":
    main()
