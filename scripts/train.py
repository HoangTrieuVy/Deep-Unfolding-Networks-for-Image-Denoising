"""Train one network.

    python scripts/train.py --model unfolded_ScCP --K 13 --F 21 --sigma 50 \
        --epochs 500 --batch-size 10 --lr 1e-4

Settings of the paper (Section III): Adam, lr 1e-4, 500 epochs, batch size 10,
180x180 training crops, 320x320 test crops, K=13 / |F|=21 for the unfolded
networks and K=9 / |F|=13 for DnCNN.
"""
import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from unfolded_denoising.checkpoints import save_weights  # noqa: E402
from unfolded_denoising.data import NoisyBSDSDataset  # noqa: E402
from unfolded_denoising.models import MODELS, build_model, count_parameters  # noqa: E402
from unfolded_denoising.training import seed_everything, train  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=sorted(MODELS))
    p.add_argument("--K", type=int, default=13, help="number of unfolded layers (DnCNN: hidden blocks)")
    p.add_argument("--F", type=int, default=21, help="number of feature channels |F|")
    p.add_argument("--sigma", type=int, required=True, help="noise level of the dataset (0..255 scale)")
    p.add_argument("--root", default="data/BSDS500/data/images")
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--train-size", type=int, nargs=2, default=(180, 180))
    p.add_argument("--test-size", type=int, nargs=2, default=(320, 320))
    p.add_argument("--cp-extrapolation", choices=["legacy", "paper"], default="legacy",
                   help="unfolded_CP only, see UnfoldedCP")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--out", default="runs", help="output folder")
    args = p.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    kwargs = {"extrapolation": args.cp_extrapolation} if args.model == "unfolded_CP" else {}
    model = build_model(args.model, args.K, args.F, **kwargs).to(device)
    n_params = count_parameters(model)
    run = Path(args.out) / f"{args.model}_K{args.K}_F{args.F}_sigma{args.sigma}_bs{args.batch_size}_seed{args.seed}"
    print(f"{args.model}: {n_params} parameters, device {device}, output {run}")

    train_set = NoisyBSDSDataset(args.root, "train", args.train_size, args.sigma)
    test_set = NoisyBSDSDataset(args.root, "test", args.test_size, args.sigma)
    gen = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, drop_last=True,
                              num_workers=args.workers, generator=gen, pin_memory=device.type == "cuda")
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False,
                             num_workers=args.workers, pin_memory=device.type == "cuda")

    train(model, train_loader, test_loader, epochs=args.epochs, lr=args.lr, out_dir=run, device=device)
    model.load_state_dict(torch.load(run / "best_state_dict.pt", map_location=device, weights_only=True))
    save_weights(model, run / "best.pt", args.model, model_kwargs=kwargs, sigma=args.sigma)
    print(f"best weights: {run / 'best.pt'}")


if __name__ == "__main__":
    main()
