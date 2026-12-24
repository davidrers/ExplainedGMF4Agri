"""The raw-band baseline beside TESSERA: 12-09's parcel-mean MLP on the raw monthly S2 + S1 values (user, 21 Dec 2026).

There is no encoder. Each chip's twelve monthly Sentinel-2 composites (12 bands, reflectance x 10,000) and Sentinel-1
RTC (2 bands) are stacked month-major into 168 channels (month m holds S2 at ``14 m .. 14 m + 11`` and S1 at
``14 m + 12, 14 m + 13``), the order the U-Net baseline reads, and summed per (chip, parcel) piece over its labelled
pixels. Each channel is summed over the pixels where it is finite, as in ``experiments/2026-12-09_parcel_classification``:
the S2 composites have their gaps filled across months, an S1 value can be missing. The pieces go into the chunk files
TESSERA's route writes (``tessera_head.CHUNK`` chips per file; ``nvalid`` here holds a count per channel), so
``tessera_head.Pieces`` reads both and the fit is TESSERA's own, ``tessera_head.fit``: the same MLP, standardisation,
32 parcels per update and 10,000 updates. The two arms differ only in the input vector: 128 TESSERA dimensions or 168
raw values.
"""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from tessera_head import CHUNK

NETWORK = "parcel-mean MLP on the raw monthly S2 + S1 values (12-09's baseline)"
RULE = ("one prediction per parcel: the raw monthly S2 + S1 values averaged over the parcel's labelled pixels in the "
        "set's chips, each channel over its finite values, classified by the parcel MLP")


def read_stack(src: Path, cid: str, *, s2_bands: int = 12, n_months: int = 12) -> np.ndarray:
    """The chip's ``(n_months * (s2_bands + S1 bands), H, W)`` float32 stack, month-major, S2 then S1 each month."""
    import rasterio

    with rasterio.open(Path(src) / f"{cid}_merged.tif") as s:
        s2 = s.read().astype(np.float32)
    with rasterio.open(Path(src) / f"{cid}_s1rtc.tif") as s:
        s1 = s.read().astype(np.float32)
    h, w = s2.shape[-2:]
    x = np.concatenate([s2.reshape(n_months, s2_bands, h, w), s1.reshape(n_months, -1, h, w)], axis=1)
    return x.reshape(-1, h, w)


def stack_pieces(x: np.ndarray, mask: np.ndarray, parcels: np.ndarray) -> dict:
    """Per parcel piece of one chip: label, labelled pixels, and per channel the finite values' count and sum."""
    c = x.shape[0]
    lab = (mask >= 0) & (parcels > 0)
    if not lab.any():
        return {"parcel_id": np.zeros(0, np.int64), "label": np.zeros(0, np.int16), "count": np.zeros(0, np.int64),
                "nvalid": np.zeros((0, c), np.uint16), "sums": np.zeros((0, c), np.float32)}
    pid = parcels[lab].astype(np.int64)
    order = np.argsort(pid, kind="stable")
    pid = pid[order]
    uniq, start, count = np.unique(pid, return_index=True, return_counts=True)
    v = x[:, lab].T[order].astype(np.float64)                     # (pixels, c), grouped by parcel
    fin = np.isfinite(v)
    sums = np.add.reduceat(np.where(fin, v, 0.0), start, axis=0)
    nvalid = np.add.reduceat(fin.astype(np.int64), start, axis=0)
    labels = mask[lab].astype(np.int64)[order]
    lo, hi = np.minimum.reduceat(labels, start), np.maximum.reduceat(labels, start)
    if (lo != hi).any():
        raise ValueError("a parcel piece carries more than one class")
    return {"parcel_id": uniq, "label": lo.astype(np.int16), "count": count.astype(np.int64),
            "nvalid": nvalid.astype(np.uint16), "sums": sums.astype(np.float32)}


def _chunk(args) -> dict:
    """Pieces of a list of chips (one worker's share of a chunk)."""
    import rasterio

    src, part, s2_bands, n_months = args
    rows = {"piece_chip": [], "parcel_id": [], "label": [], "count": [], "nvalid": [], "sums": []}
    for j, cid in part:
        x = read_stack(src, cid, s2_bands=s2_bands, n_months=n_months)
        with rasterio.open(src / f"{cid}.mask.tif") as m, rasterio.open(src / f"{cid}.parcels.tif") as p:
            mask, par = m.read(1).astype(np.int64), p.read(1).astype(np.int64)
        pc = stack_pieces(x, mask, par)
        rows["piece_chip"].append(np.full(len(pc["parcel_id"]), j, np.int32))
        for k in ("parcel_id", "label", "count", "nvalid", "sums"):
            rows[k].append(pc[k])
    return rows


def pool_pieces(chips: Path, chip_ids: list[str], feat_dir: Path, *, workers: int = 16, log=print) -> None:
    """Pool every chip of ``chip_ids`` not yet in ``feat_dir`` into chunk files of ``CHUNK`` chips, in parallel."""
    import json

    feat_dir.mkdir(parents=True, exist_ok=True)
    have = set()
    for f in sorted(feat_dir.glob("chunk_*.npz")):
        have.update(np.load(f)["chips"].tolist())
    todo = [c for c in chip_ids if c not in have]
    log(f"raw bands: {len(chip_ids) - len(todo)} of {len(chip_ids)} chips already pooled in {feat_dir}")
    if not todo:
        return
    man = json.loads((Path(chips) / "manifest.json").read_text())
    s2_bands, n_months = len(man["imagery"]["band_names"]), int(man["imagery"]["n_months"])
    src = Path(chips) / "chips"
    start = len(list(feat_dir.glob("chunk_*.npz")))
    t0 = time.time()
    with ProcessPoolExecutor(int(workers)) as ex:
        for ci, i in enumerate(range(0, len(todo), CHUNK)):
            part = list(enumerate(todo[i:i + CHUNK]))
            shares = [part[w::workers] for w in range(workers) if part[w::workers]]
            out = {"chips": np.array([c for _, c in part])}
            got = list(ex.map(_chunk, [(src, s, s2_bands, n_months) for s in shares]))
            for k in ("piece_chip", "parcel_id", "label", "count", "nvalid", "sums"):
                out[k] = np.concatenate([a for g in got for a in g[k]])
            tmp = feat_dir / f"chunk_{start + ci:04d}.part.npz"
            np.savez(tmp, **out)
            tmp.replace(feat_dir / f"chunk_{start + ci:04d}.npz")
            done = i + len(part)
            el = time.time() - t0
            log(f"  {done} / {len(todo)} chips pooled, {el / 60:.1f} min, {el / done:.2f} s per chip")
