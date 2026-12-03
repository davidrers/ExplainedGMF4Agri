"""The chain of the U-Net baseline: a chip's monthly composites to the crop score of each of its fields.

The model explained is the baseline of the two-head workflow at K = 100 %: PRUE's U-Net (EfficientNet-B7, from
ImageNet) with its border head and crop head, trained end to end on the 12 monthly Sentinel-2 composites (12 bands)
and Sentinel-1 composites (VV, VH) stacked on 168 channels (`configs/arms_borders/unet_b7_s2s1.yaml`,
`results/2026-11-09_borders_all_arms/EE_2021_rev/unet_b7_s2s1/P100_draw0_seed0/best.pt`). The input is built as
`gfm4agri.borders.data.StackChips` builds it: missing values take the band mean, every channel is standardised with
the chip set's statistics, months are stacked month-major (channel = month * 14 + feature). The core is imported, not
changed.

**The input of one pixel** is held as ``X`` ``(12 months, 14 features)`` in raw units: the 12 Sentinel-2 bands in the
chip set's order (B01 B02 B03 B04 B05 B06 B07 B08 B8A B09 B11 B12, reflectance x 10,000) and VV, VH in dB. The score,
the field's interior and the species are those of the TESSERA runs (`experiments/2026-11-26_xai_tessera_blocks`).
There is no drop: the network has no notion of a missing frame, so only the mean replacement applies.
"""

from __future__ import annotations

import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / "pyproject.toml").exists())
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

CELL = REPO / "results/2026-11-09_borders_all_arms/EE_2021_rev/unet_b7_s2s1/P100_draw0_seed0"
ARM_FILE = REPO / "configs/arms_borders/unet_b7_s2s1.yaml"
CHIPS = REPO / "data/eurocrops_chips/EE_2021_rev"
NAME = HERE.name
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
FEATURES = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12", "VV", "VH"]
NF = len(FEATURES)
BAND_GROUPS = {"Visible": [1, 2, 3], "Red-edge": [4, 5, 6], "NIR": [7, 8], "SWIR": [10, 11], "VV": [12], "VH": [13]}
ATMOSPHERIC = [0, 9]                                  # B01, B09: not read by TESSERA, no AUC map
WINDOWS = [(i, i + 3) for i in range(10)]
MIN_INTERIOR = 20
TESSERA_FEATURES = ["B04", "B02", "B03", "B08", "B8A", "B05", "B06", "B07", "B11", "B12", "VV", "VH"]


def window_name(w: tuple[int, int]) -> str:
    return f"{MONTHS[w[0]]}-{MONTHS[w[1] - 1]}"


def results_dir() -> Path:
    return REPO / "results" / NAME / "EE_2021_rev"


def species_of_classes(class_names: list[str]) -> tuple[list[str], np.ndarray]:
    with open(REPO / "docs/research/transferability/crop_classes.csv") as f:
        table = {r["hcat"]: r["species"] for r in csv.DictReader(f)}
    names = [table[c] for c in class_names]
    species = list(dict.fromkeys(names))
    return species, np.array([species.index(n) for n in names])


def statistics() -> tuple[np.ndarray, np.ndarray]:
    """The chip set's per-feature means and stds, as the stack loader uses them ``(14,)``."""
    man = json.loads((CHIPS / "manifest.json").read_text())
    s1 = json.loads((CHIPS / "s1_rtc.json").read_text())["normalisation"]
    return (np.array(man["normalisation"]["means"] + s1["means"], np.float32),
            np.array(man["normalisation"]["stds"] + s1["stds"], np.float32))


def read_chip(chip: str) -> dict:
    """One chip: ``X`` ``(P, 12, 14)`` raw (NaN where never observed), ``mask``, ``parcels``, ``hw``."""
    import rasterio

    with rasterio.open(CHIPS / "chips" / f"{chip}_merged.tif") as s:
        s2 = s.read().astype(np.float32)
    with rasterio.open(CHIPS / "chips" / f"{chip}_s1rtc.tif") as s:
        s1 = s.read().astype(np.float32)
    h, w = s2.shape[-2:]
    x = np.concatenate([s2.reshape(12, 12, h, w), s1.reshape(12, 2, h, w)], axis=1)       # (12, 14, H, W)
    X = np.moveaxis(x.reshape(12, NF, h * w), -1, 0)                                         # (P, 12, 14)
    with rasterio.open(CHIPS / "chips" / f"{chip}.mask.tif") as m, \
         rasterio.open(CHIPS / "chips" / f"{chip}.parcels.tif") as p:
        mask, parcels = m.read(1).astype(np.int64), p.read(1).astype(np.int64)
    return {"chip": chip, "X": X, "mask": mask, "parcels": parcels, "hw": (h, w)}


def chip_fields(mask: np.ndarray, parcels: np.ndarray, min_interior: int = MIN_INTERIOR) -> list[dict]:
    """The labelled fields of a chip with ``min_interior`` interior pixels or more (as the TESSERA runs)."""
    from scipy import ndimage

    same = ndimage.minimum_filter(parcels, 3, mode="nearest") == ndimage.maximum_filter(parcels, 3, mode="nearest")
    flat, lab = parcels.ravel(), mask.ravel()
    inner = same.ravel() & (flat > 0)
    out = []
    for fid in np.unique(flat[flat > 0]):
        pix = np.flatnonzero(flat == fid)
        cls = lab[pix]
        cls = cls[cls >= 0]
        if not len(cls):
            continue
        interior = pix[inner[pix]]
        if len(interior) >= min_interior:
            out.append({"field": int(fid), "cls": int(np.bincount(cls).argmax()), "pixels": pix, "interior": interior})
    return out


@dataclass
class Model:
    net: object
    means: np.ndarray
    stds: np.ndarray
    device: object
    class_names: list[str]
    species: list[str]
    species_idx: np.ndarray


def load_model(device=None) -> Model:
    import torch
    import yaml

    from gfm4agri.borders.networks import UNetJoint

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    arm = yaml.safe_load(ARM_FILE.read_text())
    names = json.loads((CELL / "results.json").read_text())["class_names"]
    c = arm["crop"]
    net = UNetJoint(12 * NF, len(names), encoder=arm["unet"]["encoder"], weights=None, hidden=c["hidden"],
                    dropout=float(c["dropout"]), head_dropout=float(c["head_dropout"]))
    net.load_state_dict(torch.load(CELL / "best.pt", map_location="cpu", weights_only=False)["net"])
    net = net.to(device).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    m, s = statistics()
    species, sidx = species_of_classes(names)
    return Model(net, m, s, device, names, species, sidx)


def standardise(model: Model, X: np.ndarray) -> np.ndarray:
    """Raw ``(..., 12, 14)`` -> standardised, a missing value taking the band mean (as ``StackChips``)."""
    X = np.where(np.isfinite(X), X, model.means)
    return ((X - model.means) / model.stds).astype(np.float32)


def to_maps(Xs: np.ndarray, hw) -> np.ndarray:
    """Standardised ``(P, 12, 14)`` -> ``(168, H, W)``, month-major."""
    return Xs.reshape(len(Xs), 12 * NF).T.reshape(12 * NF, *hw)


def crop_logp(model: Model, x, precision: str = "32"):
    """Log-softmax of the crop head ``(B, K, H, W)`` for standardised input ``(B, 168, H, W)`` (torch)."""
    import torch

    with torch.autocast(model.device.type, dtype=torch.bfloat16,
                        enabled=precision.startswith("bf16") and model.device.type == "cuda"):
        _, crop = model.net(x)
    return torch.log_softmax(crop.float(), 1)


def field_scores(model: Model, logp, interior: np.ndarray):
    """``(K + S,)``: the interior mean of each class's and each species' log-probability (as the TESSERA runs)."""
    import torch

    lp = logp[:, torch.as_tensor(interior, device=logp.device)]
    sidx = torch.as_tensor(model.species_idx, device=lp.device)
    sp = torch.stack([torch.logsumexp(lp[sidx == s], 0) for s in range(len(model.species))])
    return torch.cat([lp.mean(1), sp.mean(1)])


def load_mean_field() -> np.ndarray:
    return np.load(results_dir() / "step0" / "mean_field.npz")["baseline"].astype(np.float32)


def cells_of(months=None, features=None) -> np.ndarray:
    c = np.zeros((12, NF), bool)
    m = slice(None) if months is None else list(months)
    f = slice(None) if features is None else list(features)
    c[np.ix_(np.arange(12)[m], np.arange(NF)[f])] = True
    return c


def apply(X: np.ndarray, cells: np.ndarray, mean: np.ndarray) -> np.ndarray:
    """``X`` ``(n, 12, 14)`` with ``cells`` replaced by the mean field (the only replacement for this model)."""
    X = X.copy()
    if cells.any():
        X[:, cells] = mean[cells]
    return X


class Evaluator:
    """Scores a chip's fields with their own pixels replaced, every other pixel observed: one network pass per field."""

    def __init__(self, model: Model, chip: dict, fields: list[dict], precision: str = "32", net_batch: int = 8):
        import torch

        self.m, self.chip, self.fields = model, chip, fields
        self.precision, self.net_batch = precision, int(net_batch)
        self.h, self.w = chip["hw"]
        self.base = torch.from_numpy(to_maps(standardise(model, chip["X"]), chip["hw"])).to(model.device)
        self.rows = np.concatenate([f["pixels"] for f in fields])
        self.span = np.cumsum([0] + [len(f["pixels"]) for f in fields])

    def field_input(self) -> np.ndarray:
        return self.chip["X"][self.rows]

    def same_for_all(self, cells: np.ndarray, op: str = "mean", mean=None) -> np.ndarray:
        if op != "mean":
            raise ValueError("the baseline has only the mean replacement")
        return apply(self.field_input(), cells, mean)

    def field_scores(self, Xf: np.ndarray | None):
        """``Xf`` ``(len(rows), 12, 14)`` raw: every field's pixels replaced in its own pass; None = observed."""
        import torch

        out = []
        xs = None if Xf is None else torch.from_numpy(standardise(self.m, Xf).reshape(len(Xf), -1)).to(self.m.device)
        with torch.no_grad():
            for i0 in range(0, len(self.fields), self.net_batch):
                idx = range(i0, min(i0 + self.net_batch, len(self.fields)))
                maps = self.base.repeat(len(idx), 1, 1, 1).reshape(len(idx), 12 * NF, -1)
                if xs is not None:
                    for k, i in enumerate(idx):
                        pix = torch.as_tensor(self.fields[i]["pixels"], device=maps.device)
                        maps[k][:, pix] = xs[self.span[i]:self.span[i + 1]].T
                lp = crop_logp(self.m, maps.reshape(len(idx), 12 * NF, self.h, self.w), self.precision)
                lp = lp.reshape(len(idx), lp.shape[1], -1)
                out += [field_scores(self.m, lp[k], self.fields[i]["interior"]) for k, i in enumerate(idx)]
        return torch.stack(out).cpu().numpy()

    def chip_scores(self, X: np.ndarray):
        """The whole chip replaced (``X`` ``(P, 12, 14)`` raw): one pass scores every field."""
        import torch

        x = torch.from_numpy(to_maps(standardise(self.m, X), self.chip["hw"])).to(self.m.device)[None]
        with torch.no_grad():
            lp = crop_logp(self.m, x, self.precision)[0]
            lp = lp.reshape(lp.shape[0], -1)
            return torch.stack([field_scores(self.m, lp, f["interior"]) for f in self.fields]).cpu().numpy()
