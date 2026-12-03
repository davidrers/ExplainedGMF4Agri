"""The two models of the experiment, reloaded from their cells and split into a trunk and the crop head.

Both are cells of the two-head workflow at K = 100 % (``results/2026-11-09_borders_all_arms/EE_2021_rev``), the
checkpoints the XAI runs explain:

* ``tessera_v2_medium``: frozen TESSERA v2 Medium run on the monthly composites, standardised with the training-chip
  statistics the fit used (``reference/tessera_embedding_stats.json``, recomputed by
  ``experiments/2026-11-20_xai_tessera/step0.py``, whose chain check passed), then PRUE's U-Net with its two heads.
* ``unet_b7_s2s1``: the baseline, PRUE's U-Net from ImageNet on the 168 stacked S2 + S1 channels, read by the core's
  :class:`gfm4agri.borders.data.StackChips` under the statistics of the model's own chip set.

Both networks are :class:`gfm4agri.borders.networks.UNetJoint`: the crop head (:class:`~gfm4agri.borders.networks.
CropHead`: two 1 x 1 layers with ReLU, batch norm and dropout 0.2, then dropout and a 1 x 1 convolution) reads the
input and the U-Net's 16 last features. The trunk (U-Net encoder and decoder) has no dropout, so it runs once per
chip and only the crop head is sampled for MC dropout. The core is imported, not changed.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / "pyproject.toml").exists())
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

CELLS = REPO / "results/2026-11-09_borders_all_arms/EE_2021_rev"
CELL = "P100_draw0_seed0"
ARMS = {"tessera_v2_medium": {"label": "TESSERA v2", "input": "raster"},
        "unet_b7_s2s1": {"label": "PRUE (baseline)", "input": "stack"}}
#: The model's own chip set: the statistics it was trained under, whatever chip set is read.
MODEL_CHIPS = REPO / "data/eurocrops_chips/EE_2021_rev"
WORLDCOVER = REPO / "data/worldcover/EE_2021_rev/worldcover.npz"
SPLIT = "blocks4_buf1600_seed0__6b0eb4cb"
STUDENT_SHA = "3823be7db9d9cfc93f3c2a47c7699be82821ab4e1117d4d2befdb746941ee96e"
TESSERA_STATS = HERE / "reference" / "tessera_embedding_stats.json"
YEAR = 2021
NAME = HERE.name


def cell_dir(arm: str) -> Path:
    return CELLS / arm / CELL


def results_dir(chips: Path) -> Path:
    return REPO / "results" / NAME / Path(chips).name


@dataclass
class Model:
    arm: str
    kind: str
    net: object
    device: object
    class_names: list[str]
    encoder: object = None
    means: np.ndarray | None = None
    stds: np.ndarray | None = None

    @property
    def n_classes(self) -> int:
        return len(self.class_names)


def load(arm: str, device=None, encode_batch: int = 16384) -> Model:
    """The network of ``best.pt`` (and for TESSERA the frozen student and the fit's statistics), in eval mode."""
    import torch
    import yaml

    from gfm4agri.borders.networks import UNetJoint

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    kind = ARMS[arm]["input"]
    cfg = yaml.safe_load((REPO / "configs/arms_borders" / f"{arm}.yaml").read_text())
    res = json.loads((cell_dir(arm) / "results.json").read_text())
    names = res["class_names"]
    c = cfg["crop"]
    channels = 128 if kind == "raster" else int(res["input"]["channels"])
    net = UNetJoint(channels, len(names), encoder=cfg["unet"]["encoder"], weights=None, hidden=c["hidden"],
                    dropout=float(c["dropout"]), head_dropout=float(c["head_dropout"]))
    net.load_state_dict(torch.load(cell_dir(arm) / "best.pt", map_location="cpu", weights_only=False)["net"])
    net = net.to(device).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    m = Model(arm, kind, net, device, names)
    if kind == "raster":
        from gfm4agri.embeddings import tessera_v2 as tv

        man = json.loads((MODEL_CHIPS / "manifest.json").read_text())
        m.encoder = tv.ChipEncoder("medium", STUDENT_SHA, tv.WEIGHTS, band_names=man["imagery"]["band_names"],
                                   n_months=12, year=YEAR, precision="bf16-mixed", batch=encode_batch)
        st = json.loads(TESSERA_STATS.read_text())
        m.means = np.asarray(st["means"], np.float32)[:, None, None]
        m.stds = np.asarray(st["stds"], np.float32)[:, None, None]
    return m


def set_dropout(model: Model, on: bool) -> None:
    """Dropout of the crop head on (MC sampling) or off; every other module, batch norm included, stays in eval."""
    from torch import nn

    model.net.eval()
    for mod in model.net.crop_head.modules():
        if isinstance(mod, nn.Dropout):
            mod.train(on)


# ------------------------------------------------------------------------------------------------------ chips

class ChipReader:
    """A torch ``Dataset`` of whole chips: the arm's raw input, the crop mask and the parcel ids.

    ``raster``: TESSERA's inputs (S2 ``(P, 12, 10)`` DN, S1 ``(P, 12, 2)`` dB), encoded on the GPU by the caller.
    ``stack``: the core's ``StackChips`` item (168 standardised channels) under the model chip set's statistics.
    """

    def __init__(self, ids: list[str], chips: Path, kind: str) -> None:
        self.ids, self.chips, self.kind = list(ids), Path(chips), kind
        self.chip_dir = self.chips / "chips"
        if kind == "stack":
            from gfm4agri.benchmark.segmentation_data import load_manifest
            from gfm4agri.borders.data import StackChips

            man = load_manifest(MODEL_CHIPS)
            s1 = json.loads((MODEL_CHIPS / "s1_rtc.json").read_text())["normalisation"]
            self.stack = StackChips(self.ids, self.chip_dir, len(man["imagery"]["band_names"]),
                                    man["normalisation"]["means"], man["normalisation"]["stds"], s1["means"],
                                    s1["stds"], int(man["imagery"]["n_months"]), labels_dir=self.chip_dir,
                                    worldcover=WORLDCOVER)
        else:
            self.band_names = json.loads((MODEL_CHIPS / "manifest.json").read_text())["imagery"]["band_names"]

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int) -> dict:
        from gfm4agri.benchmark.parcel_metrics import read_parcels

        cid = self.ids[i]
        parcels = read_parcels(self.chip_dir, cid).astype(np.int64)
        if self.kind == "stack":
            it = self.stack[i]
            return {"chip": cid, "x": it["image"].numpy(), "mask": it["mask"].numpy().astype(np.int64),
                    "parcels": parcels}
        import rasterio

        from gfm4agri.embeddings import tessera_v2 as tv

        s2, s1, hw = tv.chip_inputs(self.chip_dir, cid, self.band_names, 12)
        with rasterio.open(self.chip_dir / f"{cid}.mask.tif") as src:
            mask = src.read(1).astype(np.int64)
        return {"chip": cid, "s2": s2, "s1": s1, "hw": hw, "mask": mask, "parcels": parcels}


def collate(items: list[dict]) -> list[dict]:
    return items


def inputs(model: Model, items: list[dict]):
    """``(B, C, H, W)`` float32 on the device: the network's input for a batch of chips."""
    import torch

    if model.kind == "stack":
        x = np.stack([it["x"] for it in items])
    else:
        maps = []
        for it in items:
            emb = np.asarray(model.encoder.encode((it["s2"], it["s1"], it["hw"])), np.float32)    # (128, H, W)
            maps.append((np.nan_to_num(emb, nan=0.0) - model.means) / model.stds)
        x = np.stack(maps).astype(np.float32)
    return torch.from_numpy(x).to(model.device, non_blocking=True)


def trunk(model: Model, x):
    """The crop head's input ``(B, C + 16, H, W)``: the network input and the U-Net's last features, as
    ``UNetJoint.forward`` concatenates them (bf16 autocast, as the fit predicted)."""
    import torch

    net = model.net
    with torch.no_grad(), torch.autocast(model.device.type, dtype=torch.bfloat16,
                                         enabled=model.device.type == "cuda"):
        dec = net.unet.decoder(net.unet.encoder(x))
        return torch.cat([x.to(dec.dtype), dec], dim=1)


def head_probs(model: Model, feats):
    """Softmax of the crop head ``(B, K, H, W)`` float32, in the dropout state :func:`set_dropout` left.

    With dropout on, PyTorch's ``nn.Dropout`` draws an independent mask for every element, so every pixel is scored
    by a different sampled network (the **per-pixel** MC variant)."""
    import torch

    with torch.no_grad(), torch.autocast(model.device.type, dtype=torch.bfloat16,
                                         enabled=model.device.type == "cuda"):
        logits = model.net.crop_head(feats)
    return torch.softmax(logits.float(), dim=1)


def _head_layers(model: Model) -> list:
    return [*model.net.crop_head.mlp, *model.net.crop_head.head]


def dropout_masks(model: Model, passes: int, seed: int) -> list[list]:
    """Per pass, one mask per dropout layer of the crop head over its **channels** (kept units scaled by 1 / (1 - p),
    as ``nn.Dropout``), drawn from a CPU generator seeded with ``seed``. A pass's masks are shared by every pixel of
    every chip: each pass is one sampled network (the **shared** MC variant), the same networks for every partition."""
    import torch
    from torch import nn

    g = torch.Generator().manual_seed(int(seed))
    layers, ch = [], None
    for mod in _head_layers(model):
        if isinstance(mod, nn.Conv2d):
            ch = mod.out_channels
        elif isinstance(mod, nn.Dropout):
            layers.append((float(mod.p), int(ch)))
    out = []
    for _ in range(int(passes)):
        out.append([((torch.rand(c, generator=g) >= p).float() / (1.0 - p)).to(model.device) for p, c in layers])
    return out


def head_probs_shared(model: Model, feats, masks: list):
    """Softmax of the crop head ``(B, K, H, W)`` with one pass's channel ``masks`` in place of its dropout layers
    (every other layer in eval mode, batch norm included)."""
    import torch
    from torch import nn

    x, i = feats, 0
    with torch.no_grad(), torch.autocast(model.device.type, dtype=torch.bfloat16,
                                         enabled=model.device.type == "cuda"):
        for mod in _head_layers(model):
            if isinstance(mod, nn.Dropout):
                x = x * masks[i].to(x.dtype)[None, :, None, None]
                i += 1
            else:
                x = mod(x)
    return torch.softmax(x.float(), dim=1)
