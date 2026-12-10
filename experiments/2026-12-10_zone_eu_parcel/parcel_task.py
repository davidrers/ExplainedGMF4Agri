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
"""

from __future__ import annotations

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
                 train_ids: np.ndarray, train_pixels: np.ndarray, eval_ids: dict, out_size=(224, 224)) -> None:
        super().__init__()
        self.net = net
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


class ParcelCachedDataset(CachedFeatureDataset):
    """The core cached dataset, also returning the parcel raster under the same D4 variant as the mask."""

    def __getitem__(self, i: int) -> dict:
        cid = self.chip_ids[i]
        # As the core: one of the cached variants drawn from PyTorch's generator, the identity for evaluation.
        k, flip = (self.variants[int(torch.randint(len(self.variants), ()).item())]
                   if len(self.variants) > 1 else self.variants[0])
        vdir = self.cache_dir / variant_name(k, flip)
        feats = [np.load(vdir / f"layer_{layer:02d}" / f"{cid}{EMB_SUFFIX}") for layer in range(self.n_layers)]
        mask = _read_int(str(self.label_dir / f"{cid}{MASK_SUFFIX}"))
        ids = _read_int(str(self.label_dir / f"{cid}{PARCELS_SUFFIX}"))
        if self.keep is not None:
            mask = np.where(np.isin(ids, self.keep), mask, self.ignore_index)
        mask, ids = apply_d4(mask, k, flip), apply_d4(ids, k, flip)
        x = np.concatenate(feats, axis=0).astype(np.float32)
        return {"image": torch.from_numpy(x), "mask": torch.from_numpy(mask), "parcels": torch.from_numpy(ids),
                "filename": cid}


def _persistent_loader(ds, batch_size: int, num_workers: int, collate_fn=None):
    from torch.utils.data import DataLoader

    kw = {"collate_fn": collate_fn} if collate_fn is not None else {}
    return DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=num_workers,
                      persistent_workers=num_workers > 0, **kw)


class ParcelCachedDataModule(CachedFeatureDataModule):
    """The core cached datamodule over :class:`ParcelCachedDataset`."""

    def train_dataloader(self):
        return _persistent_loader(self.train_dataset, self.batch_size, self.num_workers)

    def _dataset(self, split: str, train: bool) -> ParcelCachedDataset:
        variants = ([(int(v[1]), v.endswith("f")) for v in self.train_variants] if train else [IDENTITY])
        return ParcelCachedDataset(
            self.cache_dir, split_chip_dir(self.root, split, self.split_dir), self._ids(split), self.n_layers,
            variants=variants, keep_parcel_ids=self.keep_parcel_ids if train else None,
            ignore_index=self.ignore_index)


class ParcelSegDataset(SparseParcelSegmentationDataset):
    """The core end-to-end dataset, also returning the parcel raster.

    The datamodule builds it without TerraTorch's D4 transform; the symmetry is drawn here instead, from PyTorch's
    generator as the core does, and applied to image, mask and parcels alike.
    """

    d4: bool = False

    def __getitem__(self, index: int) -> dict:
        item = super().__getitem__(index)
        mf = str(self.segmentation_mask_files[index])
        parcels = torch.from_numpy(_read_int(mf[: -len(MASK_SUFFIX)] + PARCELS_SUFFIX))
        mask = item["mask"].long()
        if self.d4:
            k, flip = AUGMENT_SYMMETRIES[int(torch.randint(len(AUGMENT_SYMMETRIES), ()).item())]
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

    def train_dataloader(self):
        return _persistent_loader(self.train_dataset, self.batch_size, self.num_workers, self.collate_fn)
