"""TESSERA v2's version of the network: its frozen embedding averaged over each parcel, classified by the parcel MLP.

TESSERA v2 has no spatial decoder in its crop-only pipeline (a per-pixel MLP on the embedding), so its "decoder +
classification head" is the parcel-mean MLP of ``experiments/2026-12-09_parcel_classification`` (decision 14 of the
transfer plan, 10 December 2026):

* **features:** each chip is encoded once by the frozen TESSERA v2 Medium (the core's raster encoder, run on the
  chip's composites), and its 128 dimensions are summed over every (chip, parcel) piece's labelled pixels with a
  finite embedding. Nothing else is kept of the raster: a parcel mean is the same whatever way the chip is flipped or
  rotated, so the D4 augmentation of the crop-only pipeline changes nothing here. The pieces are written in chunks to
  the results folder, so an interrupted job resumes and later tests need no new encoding;
* **parcel vectors:** a parcel's vector is the mean over its pieces in the chips of one set: the fit's training chips,
  the pool's validation chips, or one zone's test chips;
* **the head:** 12-09's MLP (512, 256; ReLU, batch norm, dropout 0.2) on vectors standardised with the statistics of
  every labelled parcel of the fit's training chips (no label used for them), AdamW at a constant rate, batches of 32
  parcels, ``updates`` steps, the last state scored and the state of lowest validation loss scored as the check.
"""

from __future__ import annotations

import copy
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

RULE = ("one prediction per parcel: the frozen TESSERA v2 embedding averaged over the parcel's labelled pixels in the "
        "set's chips, classified by the parcel MLP")
CHUNK = 500


# --------------------------------------------------------------------------------------------- features

def chip_pieces(emb: np.ndarray, mask: np.ndarray, parcels: np.ndarray) -> dict:
    """Per (parcel) piece of one chip: label, labelled pixels, pixels with a finite embedding, and their sum."""
    c = emb.shape[0]
    lab = (mask >= 0) & (parcels > 0)
    if not lab.any():
        return {"parcel_id": np.zeros(0, np.int64), "label": np.zeros(0, np.int16),
                "count": np.zeros(0, np.int64), "nvalid": np.zeros(0, np.int64), "sums": np.zeros((0, c), np.float32)}
    pid = parcels[lab].astype(np.int64)
    uniq, inv = np.unique(pid, return_inverse=True)
    count = np.bincount(inv, minlength=len(uniq))
    x = emb[:, lab].T.astype(np.float64)                          # (pixels, c)
    ok = np.isfinite(x).all(1)
    nvalid = np.bincount(inv[ok], minlength=len(uniq))
    sums = np.zeros((len(uniq), c))
    np.add.at(sums, inv[ok], x[ok])
    labels = mask[lab].astype(np.int64)
    lo = np.full(len(uniq), 99, np.int64)
    hi = np.full(len(uniq), -1, np.int64)
    np.minimum.at(lo, inv, labels)
    np.maximum.at(hi, inv, labels)
    if (lo != hi).any():
        raise ValueError("a parcel piece carries more than one class")
    return {"parcel_id": uniq, "label": lo.astype(np.int16), "count": count.astype(np.int64),
            "nvalid": nvalid.astype(np.int64), "sums": sums.astype(np.float32)}


def encode_pieces(backbone: str, chips: Path, chip_ids: list[str], feat_dir: Path, *, batch: int, log=print) -> None:
    """Encode every chip of ``chip_ids`` not yet in ``feat_dir`` and write its pieces, ``CHUNK`` chips per file."""
    import rasterio

    from gfm4agri.benchmark.backbones import get_backbone
    from gfm4agri.benchmark.segmentation_data import load_manifest
    from gfm4agri.pipeline.raster_cache import ENCODERS

    feat_dir.mkdir(parents=True, exist_ok=True)
    have = set()
    for f in sorted(feat_dir.glob("chunk_*.npz")):
        have.update(np.load(f)["chips"].tolist())
    todo = [c for c in chip_ids if c not in have]
    log(f"tessera features: {len(chip_ids) - len(todo)} of {len(chip_ids)} chips already pooled in {feat_dir}")
    if not todo:
        return
    spec = get_backbone(backbone)
    encoder = ENCODERS[spec.computed["encoder"]](spec, load_manifest(chips), batch)
    src = chips / "chips"
    start = len(list(feat_dir.glob("chunk_*.npz")))
    t0 = time.time()
    for ci, i in enumerate(range(0, len(todo), CHUNK)):
        part = todo[i:i + CHUNK]
        rows = {"chips": np.array(part), "piece_chip": [], "parcel_id": [], "label": [], "count": [], "nvalid": [],
                "sums": []}
        for j, cid in enumerate(part):
            emb = np.asarray(encoder.encode(encoder.read(src, cid)), np.float32)
            with rasterio.open(src / f"{cid}.mask.tif") as m, rasterio.open(src / f"{cid}.parcels.tif") as p:
                mask, par = m.read(1).astype(np.int64), p.read(1).astype(np.int64)
            pc = chip_pieces(emb, mask, par)
            rows["piece_chip"].append(np.full(len(pc["parcel_id"]), j, np.int32))
            for k in ("parcel_id", "label", "count", "nvalid", "sums"):
                rows[k].append(pc[k])
        out = {k: (np.concatenate(v) if k != "chips" else v) for k, v in rows.items()}
        tmp = feat_dir / f"chunk_{start + ci:04d}.part.npz"
        np.savez(tmp, **out)
        tmp.replace(feat_dir / f"chunk_{start + ci:04d}.npz")
        done = i + len(part)
        el = time.time() - t0
        log(f"  {done} / {len(todo)} chips encoded and pooled, {el / 60:.1f} min, {el / done:.2f} s per chip")
    del encoder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class Pieces:
    """Every piece of the feature folder, with the chip it lies in."""

    def __init__(self, feat_dir: Path) -> None:
        chips, parts = [], {k: [] for k in ("parcel_id", "label", "count", "nvalid", "sums")}
        chip_of = []
        for f in sorted(feat_dir.glob("chunk_*.npz")):
            z = np.load(f)
            names = z["chips"]
            chip_of.append(names[z["piece_chip"]])
            for k in parts:
                parts[k].append(z[k])
            chips.extend(names.tolist())
        self.chip = np.concatenate(chip_of) if chip_of else np.zeros(0, str)
        for k, v in parts.items():
            setattr(self, k, np.concatenate(v) if v else np.zeros(0))
        self.chips = set(chips)

    def vectors(self, chip_ids, parcel_ids=None) -> dict:
        """Parcel vectors over the pieces in ``chip_ids`` (optionally only ``parcel_ids``): ``ids`` (sorted),
        ``X`` (mean over pixels with a finite embedding; NaN without any), ``ref``, ``npix``."""
        missing = set(chip_ids) - self.chips
        if missing:
            raise ValueError(f"{len(missing)} chips have no pooled features, e.g. {sorted(missing)[:3]}")
        sel = np.isin(self.chip, np.asarray(list(chip_ids)))
        if parcel_ids is not None:
            sel &= np.isin(self.parcel_id, parcel_ids)
        pid = self.parcel_id[sel]
        ids, inv = np.unique(pid, return_inverse=True)
        sums = np.zeros((len(ids), self.sums.shape[1]))
        np.add.at(sums, inv, self.sums[sel].astype(np.float64))
        if self.nvalid.ndim == 2:                  # raw bands (raw_bands.py): a finite count per channel
            nvalid = np.zeros((len(ids), self.nvalid.shape[1]))
            np.add.at(nvalid, inv, self.nvalid[sel].astype(np.float64))
        else:                                      # an embedding: pixels whose every dimension is finite
            nvalid = np.bincount(inv, weights=self.nvalid[sel], minlength=len(ids))[:, None]
        npix = np.bincount(inv, weights=self.count[sel], minlength=len(ids)).astype(np.int64)
        ref = np.full(len(ids), -1, np.int64)
        ref[inv] = self.label[sel]
        with np.errstate(invalid="ignore", divide="ignore"):
            x = (sums / nvalid).astype(np.float32)
        return {"ids": ids, "X": x, "ref": ref, "npix": npix}


# --------------------------------------------------------------------------------------------- head and fit

class ParcelHead(nn.Module):
    """12-09's parcel MLP without the token-grid squeeze: (512, 256), ReLU, batch norm, dropout, linear out."""

    def __init__(self, in_dim: int, n_classes: int, hidden=(512, 256), dropout: float = 0.2) -> None:
        super().__init__()
        layers, c = [], in_dim
        for h in hidden:
            layers += [nn.Linear(c, h), nn.ReLU(), nn.BatchNorm1d(h), nn.Dropout(dropout)]
            c = h
        self.mlp = nn.Sequential(*layers)
        self.out = nn.Linear(c, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.mlp(x))


def standardiser(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xs = np.asarray(x, np.float64)
    mu = np.nanmean(xs, 0)
    sd = np.nanstd(xs, 0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    sd = np.where(np.isfinite(sd) & (sd > 1e-6), sd, 1.0)
    return mu.astype(np.float32), sd.astype(np.float32)


def _tensor(x: np.ndarray, mu, sd, device) -> torch.Tensor:
    t = torch.from_numpy(np.asarray(x, np.float32)).to(device)
    return torch.nan_to_num((t - torch.from_numpy(mu).to(device)) / torch.from_numpy(sd).to(device), nan=0.0)


@torch.no_grad()
def _prob(net: nn.Module, x: torch.Tensor) -> np.ndarray:
    net.eval()
    return torch.cat([torch.softmax(net(x[i:i + 8192]), 1) for i in range(0, len(x), 8192)]).cpu().numpy() \
        if len(x) else np.zeros((0, net.out.out_features), np.float32)


def fit(train: dict, stats_x: np.ndarray, val: dict, tests: dict, n_classes: int, *, hidden, dropout, lr,
        weight_decay, batch_size: int, updates: int, val_every: int, seed: int, device=None, log=print) -> dict:
    """Fit on ``train`` (``X``, ``ref``), check on ``val`` every ``val_every`` steps, score every test set with the
    last state and with the state of lowest validation loss. ``tests`` maps a zone to a vector dict."""
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed)
    np.random.seed(seed)
    mu, sd = standardiser(stats_x)
    x_tr, y_tr = _tensor(train["X"], mu, sd, device), torch.from_numpy(train["ref"]).to(device)
    x_va, y_va = _tensor(val["X"], mu, sd, device), torch.from_numpy(val["ref"]).to(device)
    net = ParcelHead(x_tr.shape[1], n_classes, tuple(hidden), float(dropout)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    loss_fn = nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(seed)
    n = len(y_tr)
    bs = min(int(batch_size), n)
    if bs < 2:
        raise ValueError(f"{n} training parcels: batch norm needs two")
    history, best = [], {"loss": float("inf"), "step": None, "state": None}
    step, t0, tot, cnt = 0, time.time(), 0.0, 0
    while step < updates:
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n - bs + 1, bs):
            net.train()
            idx = perm[i:i + bs].to(device)
            loss = loss_fn(net(x_tr[idx]), y_tr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            tot += float(loss.detach()) * len(idx)
            cnt += len(idx)
            if step % val_every == 0 or step == updates:
                p = _prob(net, x_va)
                vl = float(nn.functional.nll_loss(torch.log(torch.from_numpy(p).clamp_min(1e-12)),
                                                  torch.from_numpy(val["ref"]))) if len(p) else float("nan")
                history.append({"step": step, "train_loss": tot / max(cnt, 1), "val_loss": vl})
                tot, cnt = 0.0, 0
                if vl < best["loss"]:
                    best = {"loss": vl, "step": step, "state": copy.deepcopy(net.state_dict())}
            if step >= updates:
                break
    fit_s = time.time() - t0
    last_state = {k: v.detach().cpu().half() for k, v in net.state_dict().items()}
    out = {"last": {}, "val_chosen": {}}
    for z, te in tests.items():
        out["last"][z] = _prob(net, _tensor(te["X"], mu, sd, device))
    if best["state"] is not None:
        net.load_state_dict(best["state"])
        for z, te in tests.items():
            out["val_chosen"][z] = _prob(net, _tensor(te["X"], mu, sd, device))
    return {"prob": out, "history": history, "best_step": best["step"], "best_val_loss": best["loss"],
            "fit_seconds": round(fit_s, 1), "steps": step, "last_state": last_state,
            "params": int(sum(p.numel() for p in net.parameters())), "standardiser": {"mu": mu, "sd": sd}}
