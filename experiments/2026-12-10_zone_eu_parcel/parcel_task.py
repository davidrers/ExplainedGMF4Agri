"""The crop-only model with its segmentation head replaced by a parcel classification head.

Everything up to the decoder is the crop-only arm's, built by the core so that the architecture is that of the
crop-only fit by construction:

* **token-grid arms** (TerraMind, THOR, Prithvi): the neck (``ChannelBottleneck`` + ``LearnedInterpolateToPyramidal``)
  and the 12.9 M UNet decoder of :func:`gfm4agri.benchmark.cached.build_cached_model`, fed the cached encoder
  features (all eight D4 variants for training, as the crop-only fit draws them). The decoder ends at 40 m
  (64 channels on 56 x 56).
* **the U-Net baseline**: encoder and decoder of the core :class:`gfm4agri.benchmark.scratch_unet.ScratchUNet`,
  trained from scratch on the S2 + S1 stack (16 channels at 10 m).

Only the head changes. The crop-only head is a 1 x 1 convolution on every pixel, its 40 m scores stretched bilinearly
to 10 m. Here the decoder's feature map is stretched the same way, its labelled pixels are averaged inside each
parcel, and an MLP (the parcel head of ``experiments/2026-12-09_parcel_classification``) classifies the average.

* **Training** works chip by chip, so a parcel cut by a chip edge enters as one piece per chip. Each piece is averaged
  over its own pixels, classified, and its cross-entropy weighted by its share of the parcel's training pixels, so
  every parcel weighs one in total, as in the parcel score.
* **Validation and test** sum each parcel's pixels over every chip it touches before classifying, so each parcel is
  classified once from all its pixels, as in the earlier parcel experiment. The checkpoint is the epoch of lowest
  validation loss per parcel.

The parcel raster travels beside the mask as its own int64 tensor (parcel ids exceed 2**24, beyond what a float
mask holds exactly) and gets the same flip and rotation as the mask and the image.

Copied unchanged from ``experiments/2026-12-10_parcel_head_on_decoder`` (the network of decision 14 of the transfer
plan), except that the training loaders keep their worker processes between epochs: under a budget of k parcels per
species a training set holds a few dozen to a few thousand chips, so 10,000 updates run through hundreds of short
epochs, and a worker pool started anew for each would cost more than the updates.

**Parcels-first batches** (a spec's ``batch_parcels``, added 21 December 2026; off by default, so the first grid's
path is unchanged). An update holds a fixed number of drawn parcels instead of a fixed number of chips, as TESSERA's
parcel table does: :class:`ParcelBatchSampler` shuffles the drawn parcels each pass, takes them ``batch_size`` at a
time (the last partial batch dropped, as in ``tessera_head.fit``), and loads every training chip holding a piece of
them. Each chip's mask keeps only that update's parcels (:func:`restrict`), so other drawn parcels in a loaded chip
wait for their own update. The pieces of a parcel are then joined into one whole-parcel mean
(:func:`whole_parcel_means`) and the loss is the plain mean cross-entropy over the update's parcels, the form of the
validation and test passes and of TESSERA's loop.

**Long rounds** (a spec's ``updates_per_round`` and ``prefetch_batches``, added 22 December 2026; speed only). The
loader hands batch j of a round to worker j mod W and drains at the round's end, so with one pass per round a fit of
90 parcels (2 batches a pass) kept 2 of 16 workers busy and restarted every 2 updates: 2.4 h against 1.1 h at k = 250.
A round of many passes keeps every worker busy. The parcels and chips of each update come from the sampler and stay as
they were, but the random flip of each chip came from its worker's generator and would change with the worker, so the
sampler draws it instead, from the same worker streams a one-pass round would use (:func:`worker_generators`). A fit
therefore sees the same tensors in the same order either way; ``test_parcel_batches.py`` compares them.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import lightning.pytorch as pl

from gfm4agri.benchmark.cached import (
    EMB_SUFFIX,
    IDENTITY,
    CachedFeatureDataModule,
    CachedFeatureDataset,
    apply_d4,
    variant_name,
)
from gfm4agri.benchmark.segmentation_data import (
    AUGMENT_SYMMETRIES,
    EuroCropsSegDataModule,
    SparseParcelSegmentationDataset,
    split_chip_dir,
)

MASK_SUFFIX, PARCELS_SUFFIX = ".mask.tif", ".parcels.tif"
#: The rule recorded beside every parcel score of this experiment.
RULE = ("one prediction per parcel: the crop-only decoder's features, stretched bilinearly to 10 m, averaged over "
        "the parcel's labelled pixels in every test chip it touches, classified by the parcel MLP")


# --------------------------------------------------------------------------------------------- split filter

def fast_split_filter() -> None:
    """Swap TerraTorch's split-list filter for an exact match on the chip id at the start of each file name.

    TerraTorch keeps a file when any listed chip id is a substring of its name, testing every name against every id:
    on the 64,972 chips of ``EU_2021_zones9`` (about 325,000 files in one folder) that is some 10**9 comparisons per
    datamodule set-up, and the runner sets one up per fit, per test zone and per encoded variant. Chip ids lead every
    file name of a chip set (``<id>_merged.tif``, ``<id>.mask.tif``), so a prefix lookup in a set keeps the same files.
    An empty line in a split list, which TerraTorch's test would match against every file, matches none here.
    """
    import os

    import terratorch.datasets.generic_pixel_wise_dataset as gpw

    def filter_valid_files(files, valid_files=None, ignore_extensions=False, allow_substring=True):
        if valid_files is None:
            return sorted(files)
        valid = {str(v).strip() for v in valid_files if str(v).strip()}
        if ignore_extensions:
            valid = {os.path.splitext(v)[0] for v in valid}
        lengths = sorted({len(v) for v in valid})

        def keep(f) -> bool:
            b = os.path.basename(f)
            if ignore_extensions:
                b = os.path.splitext(b)[0]
            if not allow_substring:
                return b in valid
            return any(b[:n] in valid for n in lengths)

        return sorted(f for f in files if keep(f))

    gpw.filter_valid_files = filter_valid_files


# --------------------------------------------------------------------------------------------- flips and turns

def d4_torch(t: torch.Tensor, k: int, flip: bool) -> torch.Tensor:
    """``(..., H, W)`` tensor under ``k`` quarter turns, then a horizontal flip.

    The same operations as the core's ``apply_d4`` on ``(H, W, ...)`` arrays (``np.rot90`` over the first two axes,
    then reversing the second), applied over the last two dimensions.
    """
    t = torch.rot90(t, k, dims=(-2, -1))
    return torch.flip(t, dims=(-1,)) if flip else t


# --------------------------------------------------------------------------------------------- pooling

def pool_fragments(feats: torch.Tensor, mask: torch.Tensor, parcels: torch.Tensor) -> dict | None:
    """Sum the features of every (chip, parcel) piece over its labelled pixels.

    ``feats`` is ``(B, C, H, W)``, ``mask`` and ``parcels`` ``(B, H, W)``. A pixel counts when its mask holds a class
    (``>= 0``; unlabelled, buffered and undrawn pixels carry the ignore index -1) and its parcel id is positive.
    Returns ``{"chip", "parcel", "sums" (N, C) float32, "counts", "label"}``, or ``None`` without any such pixel.
    Every pixel of a piece must carry the same class.
    """
    b, c, h, w = feats.shape
    valid = (mask >= 0) & (parcels > 0)
    if not bool(valid.any()):
        return None
    chip = torch.arange(b, device=feats.device).view(b, 1, 1).expand(b, h, w)[valid]
    pid = parcels[valid].long()
    lab = mask[valid].long()
    big = int(pid.max().item()) + 1
    uniq, inv = torch.unique(chip.long() * big + pid, return_inverse=True)
    n = len(uniq)
    x = feats.permute(0, 2, 3, 1)[valid].float()
    sums = torch.zeros(n, c, device=feats.device, dtype=torch.float32).index_add_(0, inv, x)
    counts = torch.bincount(inv, minlength=n)
    lo = torch.zeros(n, dtype=torch.long, device=feats.device).scatter_reduce(0, inv, lab, "amin", include_self=False)
    hi = torch.zeros(n, dtype=torch.long, device=feats.device).scatter_reduce(0, inv, lab, "amax", include_self=False)
    if not torch.equal(lo, hi):
        raise ValueError(f"{int((lo != hi).sum())} parcel pieces carry more than one class in the mask")
    return {"chip": uniq // big, "parcel": uniq % big, "sums": sums, "counts": counts, "label": lo}


def whole_parcel_means(fr: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Join the pieces of :func:`pool_fragments` into one mean per parcel over all chips of the batch.

    Returns ``(ids, means (P, C), labels, pixels)``, parcels in increasing id order.
    """
    ids, inv = torch.unique(fr["parcel"], return_inverse=True)
    p = len(ids)
    sums = torch.zeros(p, fr["sums"].shape[1], device=fr["sums"].device, dtype=torch.float32).index_add_(
        0, inv, fr["sums"])
    counts = torch.zeros(p, dtype=torch.long, device=ids.device).index_add_(0, inv, fr["counts"])
    lo = torch.zeros(p, dtype=torch.long, device=ids.device).scatter_reduce(0, inv, fr["label"], "amin",
                                                                            include_self=False)
    hi = torch.zeros(p, dtype=torch.long, device=ids.device).scatter_reduce(0, inv, fr["label"], "amax",
                                                                            include_self=False)
    if not torch.equal(lo, hi):
        raise ValueError("a parcel carries different classes in different chips")
    return ids, sums / counts[:, None], lo, counts


class ParcelAccumulator:
    """Whole-parcel feature sums over the chips of one split, for the parcels listed in ``ids`` (sorted)."""

    def __init__(self, ids: np.ndarray, channels: int, device) -> None:
        self.ids = torch.as_tensor(np.asarray(ids, np.int64), device=device)
        p = len(self.ids)
        self.sums = torch.zeros(p, channels, dtype=torch.float64, device=device)
        self.counts = torch.zeros(p, dtype=torch.long, device=device)
        self.label = torch.full((p,), -1, dtype=torch.long, device=device)

    def add(self, fr: dict | None) -> None:
        if fr is None:
            return
        pos = torch.searchsorted(self.ids, fr["parcel"])
        ok = (pos < len(self.ids)) & (self.ids[pos.clamp(max=len(self.ids) - 1)] == fr["parcel"])
        if not bool(ok.all()):
            raise ValueError(f"{int((~ok).sum())} parcel pieces belong to no parcel of the split")
        prev = self.label[pos]
        if bool(((prev >= 0) & (prev != fr["label"])).any()):
            raise ValueError("a parcel carries different classes in different chips")
        self.sums.index_add_(0, pos, fr["sums"].double())
        self.counts.index_add_(0, pos, fr["counts"])
        self.label[pos] = fr["label"]

    def result(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """``(ids, means, labels, pixels)`` of the parcels with at least one labelled pixel."""
        keep = self.counts > 0
        means = (self.sums[keep] / self.counts[keep, None]).float()
        return self.ids[keep], means, self.label[keep], self.counts[keep]


# --------------------------------------------------------------------------------------------- networks

class ParcelMLP(nn.Module):
    """The parcel head: batch norm on the input (in place of the earlier experiment's standardisation, since the
    input is now a learned feature), then the crop-only MLP (512, 256; ReLU, batch norm, dropout)."""

    def __init__(self, in_dim: int, n_classes: int, hidden=(512, 256), dropout: float = 0.2) -> None:
        super().__init__()
        layers, d = [nn.BatchNorm1d(in_dim)], in_dim
        for hdim in hidden:
            layers += [nn.Linear(d, hdim), nn.ReLU(), nn.BatchNorm1d(hdim), nn.Dropout(dropout)]
            d = hdim
        layers.append(nn.Linear(d, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CachedDecoderFeatures(nn.Module):
    """The crop-only token-grid model from the cache point to the decoder output, without the 1 x 1 head."""

    def __init__(self, neck: nn.Module, decoder: nn.Module, channel_list: list[int], out_size) -> None:
        super().__init__()
        self.neck, self.decoder = neck, decoder
        self.channel_list, self.out_size = list(channel_list), tuple(out_size)
        self.out_channels = int(decoder.out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = list(torch.split(x, self.channel_list, dim=1))
        feats = self.neck(feats, image_size=self.out_size)
        return self.decoder([f.clone() for f in feats])


class ScratchUNetFeatures(nn.Module):
    """Encoder and decoder of the crop-only U-Net baseline, without its head."""

    def __init__(self, unet: nn.Module) -> None:
        super().__init__()
        self.encoder, self.decoder, self.in_channels = unet.encoder, unet.decoder, unet.in_channels
        with torch.no_grad():
            was = self.training
            self.eval()
            self.out_channels = int(self._run(torch.zeros(1, self.in_channels, 32, 32)).shape[1])
            self.train(was)

    def _run(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 5:
            # (B, C, T, H, W) -> (B, T * C, H, W), month m and band c at channel m * C + c, as ScratchUNet does.
            x = x.transpose(1, 2).flatten(1, 2)
        if x.shape[1] != self.in_channels:
            raise ValueError(f"expected {self.in_channels} input channels, got {x.shape[1]}")
        return self._run(x)


def build_token_features(backbone: str, *, class_names, bands, n_timesteps, channel_list, ignore_index,
                         head_dropout) -> CachedDecoderFeatures:
    from gfm4agri.benchmark.cached import build_cached_model

    m = build_cached_model(backbone, num_classes=len(class_names), class_names=class_names, bands=bands,
                           n_timesteps=n_timesteps, channel_list=channel_list, ignore_index=ignore_index,
                           head_dropout=head_dropout)
    return CachedDecoderFeatures(m.neck, m.decoder, channel_list, m.out_size)


def build_unet_features(backbone: str, *, class_names, bands, n_timesteps, ignore_index, lr, weight_decay,
                        head_dropout, loss) -> ScratchUNetFeatures:
    from gfm4agri.benchmark.segmentation import build_task

    task = build_task(backbone, num_classes=len(class_names), class_names=class_names, bands=bands,
                      n_timesteps=n_timesteps, ignore_index=ignore_index, lr=lr, weight_decay=weight_decay,
                      head_dropout=head_dropout, loss=loss)
    return ScratchUNetFeatures(task.model)


# --------------------------------------------------------------------------------------------- task

class ParcelTask(pl.LightningModule):
    """Decoder features, averaged per parcel, classified by the parcel MLP; one loss term per parcel."""

    def __init__(self, net: nn.Module, class_names: list[str], *, lr: float, weight_decay: float, hidden, dropout,
                 train_ids: np.ndarray, train_pixels: np.ndarray, eval_ids: dict, out_size=(224, 224),
                 whole_parcels: bool = False) -> None:
        super().__init__()
        self.net = net
        #: parcels-first batches: every piece of a parcel is in the batch, so train on whole-parcel means
        self.whole_parcels = bool(whole_parcels)
        self.class_names = list(class_names)
        self.head = ParcelMLP(net.out_channels, len(class_names), tuple(hidden), float(dropout))
        self.lr, self.weight_decay = float(lr), float(weight_decay)
        self.out_size = tuple(out_size)
        order = np.argsort(train_ids)
        self._train_ids = np.asarray(train_ids, np.int64)[order]
        self._train_px = np.asarray(train_pixels, np.int64)[order]
        self.eval_ids = {k: np.asarray(v, np.int64) for k, v in eval_ids.items()}
        self._acc: ParcelAccumulator | None = None
        self.test_result: dict | None = None
        self._tids = self._tpx = None

    # features and pieces
    def features(self, x: torch.Tensor) -> torch.Tensor:
        f = self.net(x)
        if tuple(f.shape[-2:]) != self.out_size:
            f = F.interpolate(f, size=self.out_size, mode="bilinear")
        return f

    def fragments(self, batch: dict) -> dict | None:
        return pool_fragments(self.features(batch["image"]), batch["mask"], batch["parcels"])

    def _train_total(self, parcel: torch.Tensor) -> torch.Tensor:
        if self._tids is None or self._tids.device != parcel.device:
            self._tids = torch.as_tensor(self._train_ids, device=parcel.device)
            self._tpx = torch.as_tensor(self._train_px, device=parcel.device)
        pos = torch.searchsorted(self._tids, parcel).clamp(max=len(self._tids) - 1)
        if not bool((self._tids[pos] == parcel).all()):
            raise ValueError("a training piece belongs to no trainable parcel")
        return self._tpx[pos]

    # training
    def training_step(self, batch, batch_idx):
        fr = self.fragments(batch)
        if self.whole_parcels:
            if fr is None:
                raise ValueError("a parcels-first batch without any labelled pixel")
            ids, x, y, _ = whole_parcel_means(fr)
            if len(ids) < 2:                         # batch norm needs two samples
                return None
            loss = F.cross_entropy(self.head(x).float(), y)
            self.log("train/loss", loss, on_step=False, on_epoch=True, batch_size=len(ids))
            self.log("train/parcels", float(len(ids)), on_step=False, on_epoch=True)
            self.log("train/chips", float(batch["mask"].shape[0]), on_step=False, on_epoch=True)
            return loss
        if fr is None or len(fr["parcel"]) < 2:      # batch norm needs two samples
            return None
        logits = self.head(fr["sums"] / fr["counts"][:, None])
        ce = F.cross_entropy(logits.float(), fr["label"], reduction="none")
        w = fr["counts"].float() / self._train_total(fr["parcel"]).float()
        loss = (w * ce).sum() / w.sum()
        self.log("train/loss", loss, on_step=False, on_epoch=True, batch_size=len(w))
        self.log("train/pieces", float(len(w)), on_step=False, on_epoch=True, reduce_fx="sum")
        return loss

    # validation and test: whole parcels
    def _start(self, split: str) -> None:
        self._acc = ParcelAccumulator(self.eval_ids[split], self.net.out_channels, self.device)

    def _finish(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, torch.Tensor]:
        ids, x, y, npix = self._acc.result()
        logits = self.head(x).float()
        loss = F.cross_entropy(logits, y)
        prob = torch.softmax(logits, 1)
        self._acc = None
        return ids.cpu().numpy(), y.cpu().numpy(), prob.cpu().numpy(), npix.cpu().numpy(), loss

    def on_validation_epoch_start(self) -> None:
        self._start("val")

    def validation_step(self, batch, batch_idx):
        self._acc.add(self.fragments(batch))

    def on_validation_epoch_end(self) -> None:
        from gfm4agri.benchmark.parcel_metrics import score_parcels

        ids, y, prob, _, loss = self._finish()
        f1 = score_parcels(prob, y, self.class_names)["macro_f1"]
        self.log("val/loss", loss)
        self.log("val/F1_Score", float(f1))
        self.log("val/parcels", float(len(ids)))

    def on_test_epoch_start(self) -> None:
        self._start("test")

    def test_step(self, batch, batch_idx):
        self._acc.add(self.fragments(batch))

    def on_test_epoch_end(self) -> None:
        from gfm4agri.benchmark.parcel_metrics import score_parcels

        ids, y, prob, npix, loss = self._finish()
        self.test_result = {"parcel_id": ids, "ref": y, "pred": prob.argmax(1), "prob": prob.astype(np.float16),
                            "npix": npix}
        self.log("test/loss", loss)
        self.log("test/F1_Score", float(score_parcels(prob, y, self.class_names)["macro_f1"]))

    def configure_optimizers(self):
        return torch.optim.AdamW([p for p in self.parameters() if p.requires_grad], lr=self.lr,
                                 weight_decay=self.weight_decay)


# --------------------------------------------------------------------------------------------- data

def _read_int(path: str) -> np.ndarray:
    import rasterio

    with rasterio.open(path) as src:
        return src.read(1).astype(np.int64)


def restrict(mask, parcels, targets, ignore_index: int):
    """``mask`` with every pixel outside the ``targets`` parcels set to the ignore index (NumPy or torch)."""
    if isinstance(mask, torch.Tensor):
        keep = torch.isin(parcels, torch.as_tensor(list(targets), dtype=parcels.dtype, device=parcels.device))
        return torch.where(keep, mask, torch.full_like(mask, ignore_index))
    return np.where(np.isin(parcels, np.asarray(targets, np.int64)), mask, ignore_index)


def worker_generators(num_workers: int) -> list[torch.Generator]:
    """The PyTorch generators the workers of a DataLoader created right now would start from.

    Called where the loader calls ``iter`` on its batch sampler, just before it draws its base seed from the default
    generator: the same draw is made here and undone. ``seed_everything(workers=True)`` makes Lightning reseed each
    worker, which is followed too.
    """
    import os

    from lightning.fabric.utilities.seed import pl_worker_init_function
    from lightning.pytorch.utilities.seed import isolate_rng

    out = []
    with isolate_rng():            # the GPU's generator too: manual_seed resets it, and dropout draws from it
        base = int(torch.empty((), dtype=torch.int64).random_().item())
        for w in range(num_workers):
            torch.manual_seed(base + w)
            if int(os.environ.get("PL_SEED_WORKERS", 0)):
                pl_worker_init_function(w, rank=0)
            g = torch.Generator()
            g.set_state(torch.get_rng_state())
            out.append(g)
    return out


class ParcelBatchSampler:
    """Parcels-first batches: each yields ``[(chip index, targets), ...]`` for ``batch_size`` drawn parcels.

    ``parcel_ids[i]`` lies in the dataset chips ``chips[i]``. Each pass shuffles the parcels with a generator seeded
    once from ``seed`` and takes them ``batch_size`` at a time, the last partial batch dropped, as ``tessera_head.fit``
    does; a batch is every chip holding a piece of its parcels, each chip once, and every item carries the batch's
    parcels so that the dataset masks the chip to them. ``chip_counts`` records the chips of every batch yielded.

    One iteration is one pass, or, after :meth:`long_rounds`, several passes on end; items then also carry the index
    of the chip's random flip, ``(chip index, targets, variant)``.
    """

    def __init__(self, parcel_ids: np.ndarray, chips: list[np.ndarray], *, batch_size: int, seed: int) -> None:
        self.parcel_ids = np.asarray(parcel_ids, np.int64)
        self.chips = [np.asarray(c, np.int64) for c in chips]
        if len(self.chips) != len(self.parcel_ids):
            raise ValueError("one chip list per parcel")
        self.batch_size = min(int(batch_size), len(self.parcel_ids))
        if self.batch_size < 2:
            raise ValueError(f"{len(self.parcel_ids)} training parcels: batch norm needs two")
        self.gen = torch.Generator().manual_seed(int(seed))
        self.chip_counts: list[int] = []
        self.passes, self.num_workers, self.n_variants = 1, 0, 0
        self._streams: list[torch.Generator] | None = None

    def long_rounds(self, updates: int, *, num_workers: int, n_variants: int) -> None:
        """Rounds of whole passes, at least ``updates`` updates long, for a loader of ``num_workers`` workers over a
        dataset drawing one of ``n_variants`` flips per chip (1 or less: none drawn)."""
        if num_workers < 1:
            raise ValueError("long rounds are for a loader with workers")
        self.passes = max(1, -(-int(updates) // self.per_pass))
        self.num_workers, self.n_variants = int(num_workers), int(n_variants)

    @property
    def per_pass(self) -> int:
        return len(self.parcel_ids) // self.batch_size

    def __len__(self) -> int:
        return self.passes * self.per_pass

    def __iter__(self):
        # not a generator function: the worker streams must be read at the call, before the loader draws its base seed
        if self.n_variants > 1 and self._streams is None:
            self._streams = worker_generators(self.num_workers)
        return self._batches()

    def _batches(self):
        n, bs = len(self.parcel_ids), self.batch_size
        for _ in range(self.passes):
            perm = torch.randperm(n, generator=self.gen).numpy()
            for j, i in enumerate(range(0, n - bs + 1, bs)):
                sel = perm[i:i + bs]
                targets = tuple(sorted(int(p) for p in self.parcel_ids[sel]))
                chips = np.unique(np.concatenate([self.chips[q] for q in sel]))
                self.chip_counts.append(len(chips))
                if self._streams is None:
                    yield [(int(c), targets) for c in chips]
                else:
                    g = self._streams[j % self.num_workers]
                    yield [(int(c), targets, int(torch.randint(self.n_variants, (), generator=g))) for c in chips]


def train_chip_ids(ds) -> list[str]:
    """The chip ids of a training dataset in its index order, for either data path."""
    if hasattr(ds, "chip_ids"):
        return list(ds.chip_ids)
    return [Path(str(f)).name[: -len(MASK_SUFFIX)] for f in ds.segmentation_mask_files]


def n_flips(ds) -> int:
    """How many symmetries a training dataset draws from per chip, for either data path."""
    if hasattr(ds, "variants"):
        return len(ds.variants)
    return len(AUGMENT_SYMMETRIES) if ds.d4 else 1


def _unpack(index):
    """(chip, target parcels or None, flip index or None) of a dataset index."""
    return (*index, None)[:3] if isinstance(index, tuple) else (index, None, None)


class ParcelCachedDataset(CachedFeatureDataset):
    """The core cached dataset, also returning the parcel raster under the same D4 variant as the mask.

    An index ``(i, targets)`` (parcels-first batches) masks chip ``i`` to the ``targets`` parcels alone.
    """

    def __getitem__(self, index) -> dict:
        i, targets, v = _unpack(index)
        cid = self.chip_ids[i]
        # As the core: one of the cached variants drawn from PyTorch's generator, the identity for evaluation.
        if v is None:
            v = int(torch.randint(len(self.variants), ()).item()) if len(self.variants) > 1 else 0
        k, flip = self.variants[v]
        vdir = self.cache_dir / variant_name(k, flip)
        feats = [np.load(vdir / f"layer_{layer:02d}" / f"{cid}{EMB_SUFFIX}") for layer in range(self.n_layers)]
        mask = _read_int(str(self.label_dir / f"{cid}{MASK_SUFFIX}"))
        ids = _read_int(str(self.label_dir / f"{cid}{PARCELS_SUFFIX}"))
        if targets is not None:
            mask = restrict(mask, ids, targets, self.ignore_index)
        elif self.keep is not None:
            mask = np.where(np.isin(ids, self.keep), mask, self.ignore_index)
        mask, ids = apply_d4(mask, k, flip), apply_d4(ids, k, flip)
        x = np.concatenate(feats, axis=0).astype(np.float32)
        return {"image": torch.from_numpy(x), "mask": torch.from_numpy(mask), "parcels": torch.from_numpy(ids),
                "filename": cid}


def _persistent_loader(ds, batch_size: int, num_workers: int, collate_fn=None, batch_sampler=None,
                       prefetch: int = 1):
    from torch.utils.data import DataLoader

    kw = {"collate_fn": collate_fn} if collate_fn is not None else {}
    if batch_sampler is not None:
        # a parcels-first batch is ~35 chips (about 1.2 GB for the U-Net's 168-band stack): each batch in flight per
        # worker takes about 20 GB of shared memory over 16 workers (the spec's ``prefetch_batches``, default one)
        if num_workers > 0:
            kw["prefetch_factor"] = int(prefetch)
        return DataLoader(ds, batch_sampler=batch_sampler, num_workers=num_workers,
                          persistent_workers=num_workers > 0, **kw)
    return DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=num_workers,
                      persistent_workers=num_workers > 0, **kw)


class ParcelCachedDataModule(CachedFeatureDataModule):
    """The core cached datamodule over :class:`ParcelCachedDataset`."""

    #: a :class:`ParcelBatchSampler` for parcels-first batches, else ``None`` (batches of ``batch_size`` chips)
    batch_sampler = None
    prefetch = 1

    def train_dataloader(self):
        return _persistent_loader(self.train_dataset, self.batch_size, self.num_workers,
                                  batch_sampler=self.batch_sampler, prefetch=self.prefetch)

    def _dataset(self, split: str, train: bool) -> ParcelCachedDataset:
        variants = ([(int(v[1]), v.endswith("f")) for v in self.train_variants] if train else [IDENTITY])
        return ParcelCachedDataset(
            self.cache_dir, split_chip_dir(self.root, split, self.split_dir), self._ids(split), self.n_layers,
            variants=variants, keep_parcel_ids=self.keep_parcel_ids if train else None,
            ignore_index=self.ignore_index)


_reads = 0


def release_closed_files(every: int = 12) -> None:
    """Free the rasters a loader worker has finished with; call once per chip read, acts in workers only.

    TerraTorch opens each raster with ``rioxarray`` and never closes it, and the open file sits in a reference cycle
    that only Python's cyclic collector frees. A worker rarely runs a full collection, so an end-to-end fit's workers
    grew to 8 to 11 GB each and the node killed one (U-Net, EU, k = 250, 23 December 2026). ``gc.freeze`` leaves what
    the worker was forked with out of the collections, which keeps them short.
    """
    global _reads
    if torch.utils.data.get_worker_info() is None:
        return
    import gc

    if _reads == 0:
        gc.freeze()
    _reads += 1
    if _reads % every == 0:
        gc.collect()


class ParcelSegDataset(SparseParcelSegmentationDataset):
    """The core end-to-end dataset, also returning the parcel raster.

    The datamodule builds it without TerraTorch's D4 transform; the symmetry is drawn here instead, from PyTorch's
    generator as the core does, and applied to image, mask and parcels alike. An index ``(i, targets)``
    (parcels-first batches) masks chip ``i`` to the ``targets`` parcels alone.
    """

    d4: bool = False

    def __getitem__(self, index) -> dict:
        release_closed_files()
        index, targets, v = _unpack(index)
        item = super().__getitem__(index)
        mf = str(self.segmentation_mask_files[index])
        parcels = torch.from_numpy(_read_int(mf[: -len(MASK_SUFFIX)] + PARCELS_SUFFIX))
        mask = item["mask"].long()
        if targets is not None:
            mask = restrict(mask, parcels, targets, int(getattr(self, "no_label_replace", -1)))
        if self.d4:
            k, flip = AUGMENT_SYMMETRIES[int(torch.randint(len(AUGMENT_SYMMETRIES), ()).item()) if v is None else v]
            item["image"] = d4_torch(item["image"], k, flip).contiguous()
            mask, parcels = d4_torch(mask, k, flip), d4_torch(parcels, k, flip)
        item["mask"], item["parcels"] = mask.contiguous(), parcels.contiguous()
        return item


class ParcelSegDataModule(EuroCropsSegDataModule):
    """The core end-to-end datamodule over :class:`ParcelSegDataset`, with the D4 draw moved into the dataset."""

    def __init__(self, *args, augment: bool = True, **kwargs) -> None:
        super().__init__(*args, augment=False, **kwargs)
        self.dataset_class = ParcelSegDataset
        self.d4 = bool(augment)

    def setup(self, stage: str) -> None:
        super().setup(stage)
        if getattr(self, "train_dataset", None) is not None:
            self.train_dataset.d4 = self.d4

    #: a :class:`ParcelBatchSampler` for parcels-first batches, else ``None`` (batches of ``batch_size`` chips)
    batch_sampler = None
    prefetch = 1

    def train_dataloader(self):
        return _persistent_loader(self.train_dataset, self.batch_size, self.num_workers, self.collate_fn,
                                  batch_sampler=self.batch_sampler, prefetch=self.prefetch)


class StepTimer(pl.Callback):
    """Wall time of the training updates, split into waiting for the loader and the update itself (the GPU is
    synchronised at the end of each update); the validation passes are left out."""

    def __init__(self) -> None:
        self.wait = self.step = 0.0
        self.n = 0
        self._end = self._start = None

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx) -> None:
        import time

        self._start = time.perf_counter()
        if self._end is not None:
            self.wait += self._start - self._end

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        import time

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._end = time.perf_counter()
        self.step += self._end - self._start
        self.n += 1

    def on_validation_start(self, trainer, pl_module) -> None:
        self._end = None

    def summary(self) -> dict:
        n = max(self.n, 1)
        return {"updates_timed": self.n, "loader_wait_s": round(self.wait, 1), "update_s": round(self.step, 1),
                "loader_wait_share": round(self.wait / max(self.wait + self.step, 1e-9), 3),
                "seconds_per_update": round((self.wait + self.step) / n, 4)}
