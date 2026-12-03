"""The chain of a crop-only TESSERA model: monthly composites -> TESSERA v2 Medium -> standardised embedding -> per-pixel
MLP -> the crop score of each field. One country per process, chosen by ``XAI_RUN`` (``PT`` or ``EE``).

* ``PT``: Portugal's in-country model of the transfer plan (`experiments/2026-12-03_transfer_pt_fr`, K = 100 %): 21
  species directly.
* ``EE``: Estonia's crop-only TESSERA arm of the main workflow (`results/kshot/EE_2021_rev`, K = 100 %): 20 classes
  summed into species, as the other XAI runs. It is the like-for-like reference for Portugal.

The head is a per-pixel MLP (1 x 1 convolutions only; checked: changing one pixel changes only that pixel's output),
so a field's score depends only on its own interior pixels: those are the only pixels encoded, and field scope is
exact. The embedding is standardised with the statistics the fit stored (``results.json`` ``normalisation``). The
encoder, the score, the replacements (mean, drop) and the index swap are those of
`experiments/2026-11-26_xai_tessera_blocks`; the core is imported, not changed.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / "pyproject.toml").exists())
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

RUN = os.environ.get("XAI_RUN", "PT")
RUNS = {
    "PT": {"cell": REPO / "results/transfer_pt_fr/PT_2021_transfer_country/tessera_v2_medium/P100_draw0_seed0",
           "chips": REPO / "data/eurocrops_chips/PT_2021_transfer_country"},
    "EE": {"cell": REPO / "results/kshot/EE_2021_rev/tessera_v2_medium/P100_draw0_seed0",
           "chips": REPO / "data/eurocrops_chips/EE_2021_rev"},
}
CELL, CHIPS = RUNS[RUN]["cell"], RUNS[RUN]["chips"]
STUDENT_SHA = "3823be7db9d9cfc93f3c2a47c7699be82821ab4e1117d4d2befdb746941ee96e"
NAME = HERE.name
YEAR = 2021
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
FEATURES = ["B04", "B02", "B03", "B08", "B8A", "B05", "B06", "B07", "B11", "B12", "VV", "VH"]
S2, S1 = slice(0, 10), slice(10, 12)
BAND_GROUPS = {"Visible": [0, 1, 2], "Red-edge": [5, 6, 7], "NIR": [3, 4], "SWIR": [8, 9], "VV": [10], "VH": [11]}
WINDOWS = [(i, i + 3) for i in range(10)]
MIN_INTERIOR = 20
ENCODE_BATCH = 16384


def window_name(w) -> str:
    return f"{MONTHS[w[0]]}-{MONTHS[w[1] - 1]}"


def results_dir() -> Path:
    return REPO / "results" / NAME / RUN


def split_dir() -> Path:
    cfg = json.loads((CELL / "results.json").read_text())["config"]["data"]["split"]
    return REPO / cfg


def species_of_classes(class_names: list[str]) -> tuple[list[str], np.ndarray]:
    """Species per class: the transfer plan's classes are species already; Estonia's HCAT classes are summed."""
    with open(REPO / "docs/research/transferability/crop_classes.csv") as f:
        table = {r["hcat"]: r["species"] for r in csv.DictReader(f)}
    names = [table.get(c, c.replace("_", " ")) for c in class_names]
    species = list(dict.fromkeys(names))
    return species, np.array([species.index(n) for n in names])


def read_chip(chip: str) -> dict:
    """``X`` ``(P, 12, 12)`` in TESSERA's band order (S1 in dB, NaN where never observed), ``mask``, ``parcels``."""
    import rasterio

    from gfm4agri.embeddings import tessera_v2 as tv

    man = json.loads((CHIPS / "manifest.json").read_text())
    s2, s1, hw = tv.chip_inputs(CHIPS / "chips", chip, man["imagery"]["band_names"], 12)
    with rasterio.open(CHIPS / "chips" / f"{chip}.mask.tif") as m, \
         rasterio.open(CHIPS / "chips" / f"{chip}.parcels.tif") as p:
        mask, parcels = m.read(1).astype(np.int64), p.read(1).astype(np.int64)
    return {"chip": chip, "X": np.concatenate([s2, s1], axis=2), "mask": mask, "parcels": parcels, "hw": hw}


def chip_fields(mask, parcels, min_interior: int = MIN_INTERIOR) -> list[dict]:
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
    student: object
    head: object
    means: np.ndarray
    stds: np.ndarray
    device: object
    class_names: list[str]
    species: list[str]
    species_idx: np.ndarray
    doy: np.ndarray


def _predictor(device):
    """The core's FitPredictor for the cell. Estonia's fit read its embeddings from a cluster-local cache that does not
    exist on the hub; the predictor needs only that cache's side file to build the head, so it is pointed at the
    hub's Estonian cache of the same backbone (the head's weights come from the checkpoint either way)."""
    import yaml

    from gfm4agri.benchmark import evaluation as ev

    class Predictor(ev.FitPredictor):
        def __init__(self, fit_dir, device, image_root):
            self.fit_dir = Path(fit_dir)
            self.cfg = yaml.safe_load((self.fit_dir / "config.yaml").read_text())
            self.cfg["data"]["image_root"] = str(image_root)
            self.results = json.loads((self.fit_dir / "results.json").read_text())
            self.two_stage = str(self.results.get("workflow", "")).startswith("two-stage")
            self.device = device
            d = self.cfg["data"]
            self.root = REPO / d["root"]
            self.split_dir = REPO / d["split"] if d.get("split") else None
            self.image_root = Path(image_root)
            self.class_names = self.results["class_names"]
            self._build()

    cfg = yaml.safe_load((CELL / "config.yaml").read_text())
    root = Path(cfg["data"]["image_root"])
    root = root if root.is_absolute() else REPO / root
    if not (root / "tessera_v2_medium.json").exists():
        root = REPO / "data/embeddings/tessera_v2_medium" / f"{CHIPS.name}_mini"
    return Predictor(CELL, str(device), root)


def load_model(device=None) -> Model:
    import torch

    from gfm4agri.benchmark.evaluation import FitPredictor
    from gfm4agri.embeddings import tessera_v2 as tv

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    student = tv.load_student("medium", tv.WEIGHTS, STUDENT_SHA).to(device).eval()
    for p in student.parameters():
        p.requires_grad_(False)
    head = _predictor(device).model.eval()
    for p in head.parameters():
        p.requires_grad_(False)
    r = json.loads((CELL / "results.json").read_text())
    names = r["class_names"]
    species, sidx = species_of_classes(names)
    return Model(student, head, np.asarray(r["normalisation"]["means"], np.float32),
                 np.asarray(r["normalisation"]["stds"], np.float32), device, names, species, sidx, tv.month_doy(YEAR))


def encode(model: Model, X: np.ndarray, precision: str = "32", batch: int | None = None) -> np.ndarray:
    """``(P, 128)`` standardised embeddings of ``X`` ``(P, 12, 12)``."""
    from gfm4agri.embeddings import tessera_v2 as tv

    emb = tv.encode_pixels(model.student, X[..., S2], X[..., S1], model.doy, model.device, precision,
                           batch or ENCODE_BATCH)
    return ((np.nan_to_num(emb, nan=0.0) - model.means) / model.stds).astype(np.float32)


def head_logp(model: Model, emb, precision: str = "32"):
    """Log-softmax ``(K, P)`` of the per-pixel head for standardised embeddings ``(P, 128)`` (torch in, torch out)."""
    import torch

    x = emb.T.reshape(1, emb.shape[1], -1, 1)
    with torch.autocast(model.device.type, dtype=torch.float16,
                        enabled=precision.startswith("16") and model.device.type == "cuda"):
        out = model.head(x).output
    return torch.log_softmax(out.float(), 1)[0, :, :, 0]


def rows_scores(model: Model, lp):
    """``(K + S,)``: the mean over a field's interior rows of each class's and each species' log-probability."""
    import torch

    sidx = torch.as_tensor(model.species_idx, device=lp.device)
    sp = torch.stack([torch.logsumexp(lp[sidx == s], 0) for s in range(len(model.species))])
    return torch.cat([lp.mean(1), sp.mean(1)])


def load_mean_field() -> np.ndarray:
    return np.load(results_dir() / "step0" / "mean_field.npz")["baseline"].astype(np.float32)


def cells_of(months=None, features=None) -> np.ndarray:
    c = np.zeros((12, 12), bool)
    m = slice(None) if months is None else list(months)
    f = slice(None) if features is None else list(features)
    c[np.ix_(np.arange(12)[m], np.arange(12)[f])] = True
    return c


def apply(X: np.ndarray, cells: np.ndarray, op: str, mean: np.ndarray | None = None) -> np.ndarray:
    """As the TESSERA runs: *mean* takes the mean field; *drop* marks whole frames not observed."""
    X = X.copy()
    if not cells.any():
        return X
    if op == "mean":
        X[:, cells] = mean[cells]
        return X
    s2, s1 = cells[:, S2], cells[:, S1]
    if ((s2.any(1) & ~s2.all(1)) | (s1.any(1) & ~s1.all(1))).any():
        raise ValueError("drop removes whole frames only")
    X[:, s2.all(1), :10] = 0.0
    X[:, s1.all(1), 10:] = np.nan
    return X


class Evaluator:
    """A chip's fields through the per-pixel head: only their interior pixels are encoded and scored."""

    def __init__(self, model: Model, chip: dict, fields: list[dict], precision: str = "32", net_batch: int = 0):
        self.m, self.chip, self.fields, self.precision = model, chip, fields, precision
        self.rows = np.concatenate([f["interior"] for f in fields])
        self.span = np.cumsum([0] + [len(f["interior"]) for f in fields])
        self.base = encode(model, chip["X"][self.rows], precision)

    def field_input(self) -> np.ndarray:
        return self.chip["X"][self.rows]

    def same_for_all(self, cells, op, mean=None) -> np.ndarray:
        return apply(self.field_input(), cells, op, mean)

    def field_scores(self, Xf: np.ndarray | None, emb: np.ndarray | None = None):
        import torch

        emb = self.base if (Xf is None and emb is None) else (encode(self.m, Xf, self.precision) if emb is None else emb)
        with torch.no_grad():
            lp = head_logp(self.m, torch.from_numpy(emb).to(self.m.device), self.precision)
            return torch.stack([rows_scores(self.m, lp[:, self.span[i]:self.span[i + 1]])
                                for i in range(len(self.fields))]).cpu().numpy()
