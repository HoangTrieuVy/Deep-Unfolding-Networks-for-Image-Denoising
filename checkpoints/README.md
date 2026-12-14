# Original experiment checkpoints

These folders were written by the original training code (`nntools.Experiment`,
commit `a5cb9c9`). Each holds `config.txt` (the experiment settings as text)
and `checkpoint.pth.tar` (network weights, Adam state and the per-epoch
history). They are kept as the record of the paper's experiments.

**For inference use `../pretrained/` instead**: the same weights for the six
headline models, as weights-only files. To convert other folders:

```bash
python scripts/convert_legacy_checkpoints.py checkpoints/compare_diff_K/<folder>/ --out pretrained
```

Do not open these files with `torch.load(..., weights_only=False)`: that runs
any code stored in the pickle. `unfolded_denoising.checkpoints.load_legacy_checkpoint`
reads them with an allow-list.

Model names inside `config.txt` predate a renaming:
`unfolded_CP_v2` = Deep-ScCP-GD (`unfolded_ScCP`), `unfolded_CP_v3` = Deep-CP-GD
(`unfolded_CP`). Folder names use the old `C` (= |F|) and `D` (= K) in
`compare_diff_K/`. The PSNR values stored in the history are computed on the
last test batch only (AUDIT.md, H1).

| folder | epochs | note |
|---|---|---|
| `DnCNN/*sigma_50*`, `unfolded_{ISTA,CP,ScCP}/*` | 500 | released models, σ = 50 |
| `DnCNN/*sigma_25*` | 1000 | σ = 25 |
| `unfolded_FISTA/*F21_K13*` | 100 | under-trained (AUDIT.md, H4) |
| `unfolded_FISTA/*F10_K10*` | 4 | aborted run |
| `compare_diff_K/*` | 500 / 502 | K = 33, \|F\| = 24 (DnCNN K = 8), σ = 40 / 50, batch 6 / 10 / 15 |
| `compare_diff_K/*CP_v3*param_42801` | 2 | aborted run |
