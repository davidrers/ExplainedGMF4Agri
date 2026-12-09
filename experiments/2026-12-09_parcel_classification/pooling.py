"""One vector per parcel: the frozen features of every arm averaged over the parcel's labelled pixels.

A parcel's pixels are those that vote in the core's parcel score (``gfm4agri.benchmark.parcel_metrics``): its pixels
in the chips of one split with a class of the scheme (``mask >= 0``, ``parcels > 0``). A parcel cut by chip edges is
pooled over every chip of the split it touches, through the global identifier of ``<chip>.parcels.tif``; a parcel
reaching outside the split is pooled over the part inside it. Three inputs:

* **dense**, a ``(C, H, W)`` map at 10 m: TESSERA v2 and AlphaEarth embeddings, or the baseline's raw monthly S2 + S1
  composites. Each channel is averaged over the parcel's pixels where it is finite, so a month never observed in one
  pixel leaves out only that pixel's value of that month.
* **tokens**, a ``(C, h, w)`` token grid at 140 to 160 m (TerraMind, THOR, Prithvi; the encoder layers stacked on
  ``C``). The grid is stretched to the chip's 10 m grid bilinearly (``align_corners=False``, as
  ``torch.nn.functional.interpolate``) and averaged over the parcel's pixels. That is computed without the stretched
  map: every 10 m pixel is a fixed mix of at most four tokens, so a parcel's mean is its tokens weighted by
  ``A_y^T M A_x`` (:func:`bilinear_matrix`), ``M`` the parcel's pixels.

:class:`Accumulator` sums the chips of one split per parcel; :func:`pool_split` runs it over a split with loader
workers reading and reducing the chips.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

__all__ = ["Accumulator", "bilinear_matrix", "chip_parcel_sums_dense", "chip_parcel_sums_tokens", "pool_split"]


def bilinear_matrix(n_in: int, n_out: int) -> np.ndarray:
    """``(n_out, n_in)``: the weights of 1-D linear interpolation from ``n_in`` to ``n_out`` cells.

    As PyTorch's ``align_corners=False``: output cell ``i`` reads the source at ``(i + 0.5) n_in / n_out - 0.5``,
    clamped at 0, between its floor and the next cell (clamped at the last).
    """
    a = np.zeros((n_out, n_in), np.float64)
    src = np.maximum((np.arange(n_out) + 0.5) * (n_in / n_out) - 0.5, 0.0)
    i0 = np.floor(src).astype(np.int64)
    i0 = np.minimum(i0, n_in - 1)
    i1 = np.minimum(i0 + 1, n_in - 1)
    lam = src - i0
    np.add.at(a, (np.arange(n_out), i0), 1.0 - lam)
    np.add.at(a, (np.arange(n_out), i1), lam)
    return a.astype(np.float32)


def _index(mask: np.ndarray, parcels: np.ndarray):
    """The labelled pixels of a chip: ``(sel, ids, inv, npix, ref)``; one class per parcel is checked."""
    sel = (mask >= 0) & (parcels > 0)
    ids, inv, npix = np.unique(parcels[sel], return_inverse=True, return_counts=True)
    inv = inv.ravel()
    labels = mask[sel].astype(np.int64)
    ref = np.full(len(ids), -1, np.int64)
    ref[inv] = labels
    if not np.array_equal(ref[inv], labels):
        raise ValueError("a parcel carries more than one class in the mask")
    return sel, ids.astype(np.int64), inv, npix.astype(np.int64), ref


def chip_parcel_sums_dense(x: np.ndarray, mask: np.ndarray, parcels: np.ndarray):
    """Per-parcel sums of a ``(C, H, W)`` map over the finite values: ``(ids, sums, counts, npix, ref)``.

    ``sums`` and ``counts`` are ``(P, C)``: the sum and the number of finite values of each channel.
    """
    sel, ids, inv, npix, ref = _index(mask, parcels)
    c = x.shape[0]
    if not len(ids):
        return ids, np.zeros((0, c), np.float64), np.zeros((0, c), np.int64), npix, ref
    v = x[:, sel].astype(np.float64)                            # (C, n)
    finite = np.isfinite(v)
    v = np.where(finite, v, 0.0)
    onehot = np.zeros((len(ids), v.shape[1]), np.float64)
    onehot[inv, np.arange(v.shape[1])] = 1.0
    return ids, onehot @ v.T, (onehot @ finite.T.astype(np.float64)).round().astype(np.int64), npix, ref


def chip_parcel_sums_tokens(feats: np.ndarray, mask: np.ndarray, parcels: np.ndarray):
    """Per-parcel sums of a ``(C, h, w)`` token grid stretched to the label grid: ``(ids, sums, counts, npix, ref)``.

    ``counts`` is ``(P, 1)``, the parcel's pixels: every pixel's bilinear weights sum to one.
    """
    sel, ids, inv, npix, ref = _index(mask, parcels)
    c, h, w = feats.shape
    H, W = mask.shape
    if not len(ids):
        return ids, np.zeros((0, c), np.float32), np.zeros((0, 1), np.int64), npix, ref
    ay, ax = bilinear_matrix(h, H), bilinear_matrix(w, W)       # (H, h), (W, w)
    m = np.zeros((len(ids), H * W), np.float32)
    m[inv, np.flatnonzero(sel)] = 1.0
    wts = np.einsum("ia,pij,jb->pab", ay, m.reshape(len(ids), H, W), ax, optimize=True)   # (P, h, w)
    sums = wts.reshape(len(ids), h * w) @ feats.reshape(c, h * w).astype(np.float32).T   # (P, C)
    return ids, sums, npix[:, None].copy(), npix, ref


class Accumulator:
    """Per-parcel sums over the chips of a split, for the parcels in ``wanted`` (others are ignored)."""

    def __init__(self, wanted: np.ndarray, channels: int, per_channel: bool) -> None:
        self.ids = np.unique(np.asarray(wanted, np.int64))
        n = len(self.ids)
        self.sums = np.zeros((n, channels), np.float32)
        self.counts = np.zeros((n, channels if per_channel else 1), np.int64)
        self.npix = np.zeros(n, np.int64)
        self.ref = np.full(n, -1, np.int64)

    def add(self, ids, sums, counts, npix, ref) -> None:
        ids = np.asarray(ids, np.int64)
        pos = np.searchsorted(self.ids, ids)
        ok = (pos < len(self.ids)) & (self.ids[np.minimum(pos, len(self.ids) - 1)] == ids)
        if not ok.any():
            return
        pos, ref = pos[ok], np.asarray(ref)[ok]
        self.sums[pos] += np.asarray(sums, np.float32)[ok]      # a chip holds each parcel once
        self.counts[pos] += np.asarray(counts)[ok]
        self.npix[pos] += np.asarray(npix)[ok]
        seen = self.ref[pos] >= 0
        if (self.ref[pos][seen] != ref[seen]).any():
            raise ValueError("a parcel carries different classes in different chips")
        self.ref[pos] = ref

    def result(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(mean, npix, ref)``; the mean is NaN where a channel had no finite value (in place of the sums)."""
        with np.errstate(invalid="ignore", divide="ignore"):
            np.divide(self.sums, self.counts, out=self.sums)
        self.sums[np.broadcast_to(self.counts == 0, self.sums.shape)] = np.nan
        return self.sums, self.npix, self.ref


class _ChipReducer:
    """A map-style dataset: chip ``i`` read by ``read(chip_id) -> (x, mask, parcels)`` and reduced per parcel."""

    def __init__(self, chip_ids: list[str], read: Callable, kind: str) -> None:
        self.ids, self.read, self.kind = list(chip_ids), read, kind

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int):
        x, mask, parcels = self.read(self.ids[i])
        f = chip_parcel_sums_tokens if self.kind == "tokens" else chip_parcel_sums_dense
        return f(x, mask, parcels)


def pool_split(chip_ids: list[str], read: Callable, kind: str, wanted: np.ndarray, channels: int, *,
               workers: int = 8, log=print) -> dict:
    """Every parcel of ``wanted`` averaged over the chips of a split: ``{"ids", "X", "npix", "ref"}``.

    ``X`` is float16, NaN where a channel was never finite; parcels without a labelled pixel are dropped.
    """
    from torch.utils.data import DataLoader

    acc = Accumulator(wanted, channels, per_channel=(kind == "dense"))
    loader = DataLoader(_ChipReducer(chip_ids, read, kind), batch_size=None, shuffle=False, num_workers=workers,
                        persistent_workers=False)
    step = max(1, len(chip_ids) // 10)
    for i, part in enumerate(loader):
        acc.add(*(np.asarray(p) for p in part))
        if (i + 1) % step == 0:
            log(f"  pooled {i + 1}/{len(chip_ids)} chips")
    mean, npix, ref = acc.result()
    keep = (npix > 0) & (ref >= 0)
    return {"ids": acc.ids[keep], "X": mean[keep].astype(np.float16), "npix": npix[keep], "ref": ref[keep]}


def save_split(folder: Path, d: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for k, v in d.items():
        tmp = folder / f"{k}.tmp.npy"
        np.save(tmp, v)
        tmp.replace(folder / f"{k}.npy")


def load_split(folder: Path, mmap: bool = False) -> dict:
    return {k: np.load(folder / f"{k}.npy", mmap_mode="r" if (mmap and k == "X") else None)
            for k in ("ids", "X", "npix", "ref")}
