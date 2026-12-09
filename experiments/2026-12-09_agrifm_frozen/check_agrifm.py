"""Gates of the AgriFM arm before any fit: the weights load, the shapes, the precision, the cost, the decoder size,
and whether the pretrained features carry more crop information than the same network at random weights.

Fits nothing. Every input goes through the K-shot datamodule exactly as the fit reads it (AgriFM's bands in its
order, its pretraining statistics). It writes ``check/<chip set>.json`` beside this file and prints it:

1. ``load``: tensors loaded strictly from ``AgriFM.pth``, missing and unexpected keys (both must be empty), and the
   keys left out (the Landsat and MODIS stems).
2. ``shapes``: the four feature maps on a batch of training chips; ``ground_m``, the cell size of each.
3. ``fp16_vs_fp32_cosine``: mean cosine similarity per level of the features under 16-bit autocast, the fit's
   precision, against float32.
4. ``timing``: seconds per chip and peak GPU memory of the frozen forward pass at batch 4.
5. ``params``: the parameter counts of the full model as the fit builds it; the decoder must be the token-grid
   arms' 12,869,376 and the head 1,300, the encoder must have nothing trainable.
6. ``probe``: per cell of each level (40, 80, 160 and 320 m), fitted on the training chips and scored on the test
   chips, a nearest class centroid and a logistic regression, both on standardised features: AgriFM's weights,
   the same network at random weights, and the normalised composites averaged over the cell. A sanity test of the
   weights, not a result: an encoder that loaded nothing scores as the random one. The centroid breaks on a
   feature with an outlying scale, as AgriFM's 160 m level has (one channel holds a tenth of the summed absolute
   mean), so the logistic regression is the one to read.

With ``--normalisation chips`` the inputs take the chip set's statistics instead of AgriFM's, and the file is
``check/<chip set>_chips.json``.

    poetry run python experiments/2026-12-09_agrifm_frozen/check_agrifm.py --chips data/eurocrops_chips/EE_2021_rev_mini
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / "pyproject.toml").exists())
sys.path[:0] = [str(HERE), str(REPO / "src")]

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402


def _batches(dm, split: str):
    loader = {"train": dm.train_dataloader, "test": dm.test_dataloader}[split]()
    for batch in loader:
        batch = dm.aug(batch)
        yield batch["image"], batch["mask"]


def _cell_labels(mask: np.ndarray, cell: int, n_classes: int, min_share: float = 0.5) -> np.ndarray:
    """Majority class of each ``cell`` x ``cell`` block of a 10 m mask; -1 where under half of it is labelled."""
    g = mask.shape[0] // cell
    m = mask.reshape(g, cell, g, cell).transpose(0, 2, 1, 3).reshape(g * g, -1)
    out = np.full(g * g, -1, np.int64)
    for i, v in enumerate(m):
        v = v[v >= 0]
        if v.size >= min_share * m.shape[1]:
            out[i] = np.bincount(v, minlength=n_classes).argmax()
    return out


def _macro_f1(pred, te_y) -> float:
    f1 = []
    for c in np.unique(te_y):
        tp = ((pred == c) & (te_y == c)).sum()
        p, r = tp / max((pred == c).sum(), 1), tp / max((te_y == c).sum(), 1)
        f1.append(0.0 if tp == 0 else 2 * p * r / (p + r))
    return round(float(np.mean(f1)), 4)


def _probe_scores(tr_x, tr_y, te_x, te_y, max_train: int = 20000) -> dict:
    """Nearest class centroid and logistic regression on standardised features: Macro-F1 over the test classes."""
    from sklearn.linear_model import LogisticRegression

    mu, sd = tr_x.mean(0), tr_x.std(0) + 1e-6
    tr_x, te_x = (tr_x - mu) / sd, (te_x - mu) / sd
    classes = np.unique(tr_y)
    cent = np.stack([tr_x[tr_y == c].mean(0) for c in classes])
    d2 = (te_x ** 2).sum(1, keepdims=True) - 2 * te_x @ cent.T + (cent ** 2).sum(1)[None]
    idx = np.random.default_rng(0).permutation(len(tr_y))[:max_train]
    logreg = LogisticRegression(max_iter=300, C=0.1).fit(tr_x[idx], tr_y[idx])
    return {"centroid_macro_f1": _macro_f1(classes[d2.argmin(1)], te_y),
            "logreg_macro_f1": _macro_f1(logreg.predict(te_x), te_y),
            "n_train": int(len(tr_y)), "n_test": int(len(te_y)), "classes_test": int(len(np.unique(te_y)))}


def _random_encoder(agrifm_arm, seed: int = 0):
    """The same network at random weights, initialised as upstream initialises it (truncated normal, std 0.02)."""
    torch.manual_seed(seed)
    enc = agrifm_arm.AgriFMEncoder(pretrained=False)

    def init(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    enc.apply(init)
    return enc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--chips", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--normalisation", choices=["backbone", "chips"], default="backbone")
    args = ap.parse_args()
    chips = args.chips if args.chips.is_absolute() else Path.cwd() / args.chips

    import agrifm_arm

    agrifm_arm.register()
    from gfm4agri.benchmark.segmentation import build_task, count_params
    from gfm4agri.benchmark.segmentation_data import EuroCropsSegDataModule
    from gfm4agri.pipeline.config import resolve_split

    report: dict = {"chips": str(chips.relative_to(REPO)) if chips.is_relative_to(REPO) else str(chips)}
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Strict load.
    enc = agrifm_arm.AgriFMEncoder(pretrained=True)
    lr = enc.load_report
    report["load"] = {"loaded": lr["loaded"], "missing": lr["missing"], "unexpected": lr["unexpected"],
                      "skipped": lr["skipped"],
                      "encoder_params": sum(p.numel() for p in enc.parameters()),
                      "out_channels": enc.out_channels}
    assert not lr["missing"] and not lr["unexpected"], "the checkpoint did not load strictly"

    # The datamodule exactly as the fit builds it.
    split_dir = resolve_split(chips, None)
    dm = EuroCropsSegDataModule(chips, "agrifm_s2", normalisation=args.normalisation, batch_size=4,
                                num_workers=args.num_workers, augment=False, split_dir=split_dir)
    dm.setup("fit")
    dm.setup("test")
    report["bands"], report["n_timesteps"] = list(dm.bands), dm.n_timesteps
    report["normalisation"] = {"mode": args.normalisation, "means": dm.norm_means, "stds": dm.norm_stds}
    n_classes = len(dm.class_names)

    # 2 to 4. Shapes, precision and cost on one batch of training chips.
    enc = enc.to(dev).eval()
    x, _ = next(_batches(dm, "train"))
    x = x.to(dev)
    other = tuple(d for d in range(x.dim()) if d != 1)
    report["input"] = {"shape": list(x.shape), "layout": "(B, C, T, H, W)",
                       "normalised_band_mean": np.round(x.float().mean(other).cpu().numpy(), 3).tolist(),
                       "normalised_band_std": np.round(x.float().std(other).cpu().numpy(), 3).tolist()}
    timing = {}
    for prec, on in (("fp32", False), ("fp16", True)):
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        with torch.no_grad(), torch.autocast(dev.type, dtype=torch.float16, enabled=on):
            feats = enc(x)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(5):
                feats = enc(x)
            if dev.type == "cuda":
                torch.cuda.synchronize()
        timing[prec] = {"s_per_chip": round((time.perf_counter() - t0) / (5 * x.shape[0]), 4),
                        "peak_gb_batch4": round(torch.cuda.max_memory_allocated() / 1e9, 2)
                        if dev.type == "cuda" else None}
        if prec == "fp32":
            ref = [f.float() for f in feats]
    report["shapes"] = [list(f.shape) for f in ref]
    report["ground_m"] = [int(2240 / f.shape[-1]) for f in ref]
    report["fp16_vs_fp32_cosine"] = [round(float(nn.functional.cosine_similarity(
        a.flatten(1), b.float().flatten(1)).mean()), 5) for a, b in zip(ref, feats)]
    report["finite"] = all(bool(torch.isfinite(f).all()) for f in feats)
    report["timing"] = timing

    # 5. The full model as the fit builds it.
    task = build_task("agrifm_s2", num_classes=n_classes, class_names=dm.class_names, bands=list(dm.bands),
                      n_timesteps=dm.n_timesteps, ignore_index=dm.manifest["ignore_index"])
    report["params"] = count_params(task)
    with torch.no_grad():
        out = task.model.to(dev).eval()(x[:1]).output
    report["model_output_shape"] = list(out.shape)
    del task

    # 6. Pretrained against random weights, and the composites themselves.
    rnd = _random_encoder(agrifm_arm).to(dev).eval()
    levels = (("40m", 4, 0), ("80m", 8, 1), ("160m", 16, 2), ("320m", 32, 3))
    data = {}
    for split in ("train", "test"):
        rows = {f"{tag}_{lvl}": [] for tag in ("agrifm", "random", "composites") for lvl, _, _ in levels}
        labs = {lvl: [] for lvl, _, _ in levels}
        for xb, mb in _batches(dm, split):
            xb = xb.to(dev)
            with torch.no_grad(), torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                fp, fr = enc(xb), rnd(xb)
            for b in range(xb.shape[0]):
                mask = mb[b].numpy()
                for lvl, cell, k in levels:
                    lab = _cell_labels(mask, cell, n_classes)
                    keep = lab >= 0
                    labs[lvl].append(lab[keep])
                    for tag, f in (("agrifm", fp), ("random", fr)):
                        rows[f"{tag}_{lvl}"].append(f[k][b].float().flatten(1).T.cpu().numpy()[keep])
                    g = mask.shape[0] // cell
                    c, t = xb.shape[1], xb.shape[2]
                    comp = (xb[b].float().reshape(c * t, g, cell, g, cell).mean((2, 4))
                            .reshape(c * t, -1).T.cpu().numpy())
                    rows[f"composites_{lvl}"].append(comp[keep])
        data[split] = ({k: np.concatenate(v) for k, v in rows.items()},
                       {k: np.concatenate(v) for k, v in labs.items()})
    probe = {}
    for key in data["train"][0]:
        lvl = key.rsplit("_", 1)[1]
        probe[key] = _probe_scores(data["train"][0][key], data["train"][1][lvl],
                                   data["test"][0][key], data["test"][1][lvl])
    report["probe"] = probe

    suffix = "" if args.normalisation == "backbone" else f"_{args.normalisation}"
    out_path = args.out or HERE / "check" / f"{chips.name}{suffix}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"-> {out_path}")


if __name__ == "__main__":
    main()
