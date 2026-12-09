"""AgriFM as a token-grid arm of the K-shot workflow: weights, encoder, projection neck and registry entry.

What this file adds, all registered at run time by ``run.py`` and nothing written into the core:

* ``agrifm_s2``, a TerraTorch backbone: AgriFM's Sentinel-2 stem and its shared Video Swin backbone
  (``agrifm_swin.py``), loaded strictly from the released ``AgriFM.pth``. It takes the twelve monthly composites
  as ``(B, 10, 12, 224, 224)`` and returns the four stage outputs before merging: 384 channels at 56 x 56 (40 m),
  512 at 28 x 28 (80 m), 512 at 14 x 14 (160 m) and 1024 at 7 x 7 (320 m). Three temporal tokens at the first stage
  (four months each), two at the second, one after.
* ``AgriFMPyramid``, a TerraTorch neck: a 1 x 1 convolution with batch normalisation and GELU per level, to 192,
  384, 768 and 768 channels. Those are the shapes ``LearnedInterpolateToPyramidal`` hands the UNet decoder in the
  other token-grid arms, so the decoder is theirs to the parameter (12,869,376), protocol D21.
* ``SPEC``, the ``BackboneSpec`` of the arm: the token-grid group, AgriFM's ten bands in its order, and its
  pretraining statistics.

**The released code does not load the released checkpoint.** Every key of ``AgriFM.pth`` carries an ``encoder.``
prefix the upstream loader never strips, and the Sentinel-2 stem is stored as ``S2_patch_emd.weights`` of shape
(128, 10, 4, 4, 4), where the released configuration builds ``patch_emd.proj.weight`` with a (4, 2, 2) kernel.
mmengine loads with ``strict=False``, so the upstream path ends with a randomly initialised encoder and no error.
:func:`agrifm_state_dict` maps the keys and the load here is strict. The stem kernel is read as (time, height,
width), the axis order of ``Conv3d`` and of every other 3D tensor of the model; its three sizes are equal, so the
shape alone cannot confirm it.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import torch
from terratorch.models.necks import Neck
from torch import nn

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / "pyproject.toml").exists())
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from agrifm_swin import AgriFMSwin3D, PatchEmbed3D, stage_frames  # noqa: E402

__all__ = ["AGRIFM_BANDS", "SPEC", "AgriFMEncoder", "AgriFMPyramid", "agrifm_state_dict", "register"]

#: The released checkpoint, from https://glass.hku.hk/casual/AgriFM/ (git-ignored), and its published SHA-256.
WEIGHTS = REPO / "data" / "weights" / "agrifm" / "AgriFM.pth"
WEIGHTS_SHA256 = "3a8f4b43f466933c5607916c48f8cf9f17230f449f09e4efb7790ece3278d6a8"

#: AgriFM's Sentinel-2 bands in its order: B2, B3, B4, B8, B5, B6, B7, B8A, B11, B12. The paper lists the bands in
#: numeric order; this order is read from the released statistics (index 3 is the NIR-like band, mean 5207, std
#: 2973) and agrees with rs-embed's reading of the official example data. B1 and B9 are not used.
AGRIFM_BANDS = ("BLUE", "GREEN", "RED", "NIR_BROAD", "RED_EDGE_1", "RED_EDGE_2", "RED_EDGE_3", "NIR_NARROW",
                "SWIR_1", "SWIR_2")
#: The pretraining statistics of ``configs/cropland_mapping.py`` upstream, reflectance x 10000, in AGRIFM_BANDS
#: order. They are those of raw, unmasked scenes, clouds included; the chips' cloud-free composites sit at the low
#: end of them (blue about 400 against a mean of 4179).
AGRIFM_MEAN = [4179.192015478227, 4065.9106675194444, 3957.274910960156, 5207.452475253116, 4327.12234687,
               4873.16102239, 5049.1637925, 5111.07806856, 3056.86349163, 2490.9675032]
AGRIFM_STD = [4041.5212325268735, 3691.003119315892, 3629.331318356375, 2973.5178530908756, 3569.73343885,
              3085.9151435, 2937.56005119, 2806.04462314, 1808.30013156, 1694.20220774]
#: Channels per level the neck hands the decoder: those of LearnedInterpolateToPyramidal after a 768 bottleneck.
PYRAMID_OUT = [192, 384, 768, 768]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def agrifm_state_dict(path: Path = WEIGHTS) -> tuple[dict, list[str]]:
    """The checkpoint mapped onto :class:`AgriFMEncoder`, and the keys left out (the Landsat and MODIS stems)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: download AgriFM.pth from https://glass.hku.hk/casual/AgriFM/ "
                                "and check its SHA-256")
    got = _sha256(path)
    if got != WEIGHTS_SHA256:
        raise ValueError(f"{path} has SHA-256 {got}, the published checkpoint {WEIGHTS_SHA256}")
    sd = torch.load(path, map_location="cpu", weights_only=True)
    out, skipped = {}, []
    for k, v in sd.items():
        if k.startswith("encoder.backbone."):
            out["backbone." + k[len("encoder.backbone."):]] = v
        elif k == "encoder.S2_patch_emd.weights":
            out["patch_emd.proj.weight"] = v
        elif k == "encoder.S2_patch_emd.bias":
            out["patch_emd.proj.bias"] = v
        elif k.startswith(("encoder.HLSL30_patch_emd.", "encoder.Modis_patch_emd.")):
            skipped.append(k)
        else:
            raise KeyError(f"unexpected key {k!r} in {path}")
    return out, skipped


class AgriFMEncoder(nn.Module):
    """AgriFM's Sentinel-2 stem and shared backbone, as a TerraTorch backbone returning a list of feature maps."""

    def __init__(self, pretrained: bool = True, num_frames: int = 12, weights: Path | str = WEIGHTS) -> None:
        super().__init__()
        self.num_frames = num_frames
        self.patch_emd = PatchEmbed3D(kernel=(4, 4, 4), in_chans=len(AGRIFM_BANDS), embed_dim=128)
        # Stochastic depth off: the encoder is frozen, and in an end-to-end fit it sits in training mode.
        self.backbone = AgriFMSwin3D(embed_dim=128, depths=(2, 2, 18, 2), num_heads=(4, 8, 16, 32),
                                     window_size=(8, 7, 7), drop_path_rate=0.0, mean_frame_down=True)
        frames = stage_frames(num_frames, kernel_t=self.patch_emd.kernel[0])
        self.out_channels = [d * t for d, t in zip(self.backbone.dims, frames)]
        self.load_report: dict = {"pretrained": bool(pretrained)}
        if pretrained:
            sd, skipped = agrifm_state_dict(weights)
            res = self.load_state_dict(sd, strict=True)
            self.load_report.update(loaded=len(sd), skipped=skipped, missing=list(res.missing_keys),
                                    unexpected=list(res.unexpected_keys))

    def forward(self, x: torch.Tensor, **kwargs) -> list[torch.Tensor]:
        if x.dim() != 5 or x.shape[1] != len(AGRIFM_BANDS):
            raise ValueError(f"AgriFM takes (B, {len(AGRIFM_BANDS)}, T, H, W), got {tuple(x.shape)}")
        return self.backbone(self.patch_emd(x))


class AgriFMPyramid(Neck):
    """Per level, a 1 x 1 convolution, batch normalisation and GELU to the decoder's input widths."""

    def __init__(self, channel_list: list[int], out_channels: list[int] | None = None) -> None:
        super().__init__(list(channel_list))
        self.out_channels = list(out_channels or PYRAMID_OUT)
        if len(self.out_channels) != len(self.channel_list):
            raise ValueError(f"{len(self.channel_list)} levels in, {len(self.out_channels)} widths out")
        self.proj = nn.ModuleList(
            nn.Sequential(nn.Conv2d(c, o, kernel_size=1, bias=False), nn.BatchNorm2d(o), nn.GELU())
            for c, o in zip(self.channel_list, self.out_channels))

    def forward(self, features: list[torch.Tensor], **kwargs) -> list[torch.Tensor]:
        return [p(f) for p, f in zip(self.proj, features)]

    def process_channel_list(self, channel_list: list[int]) -> list[int]:
        return list(self.out_channels)


def agrifm_s2(pretrained: bool = True, num_frames: int = 12, **kwargs) -> AgriFMEncoder:
    """TerraTorch backbone constructor, named by ``backbone: agrifm_s2``."""
    if kwargs:
        raise TypeError(f"agrifm_s2 takes no arguments {sorted(kwargs)}")
    return AgriFMEncoder(pretrained=pretrained, num_frames=num_frames)


def _stats(bands: list[str]) -> tuple[list[float], list[float]]:
    missing = [b for b in bands if b not in AGRIFM_BANDS]
    if missing:
        raise KeyError(f"AgriFM was not pretrained on {missing}")
    return ([AGRIFM_MEAN[AGRIFM_BANDS.index(b)] for b in bands],
            [AGRIFM_STD[AGRIFM_BANDS.index(b)] for b in bands])


def _model_args(bands: list[str], n_timesteps: int) -> dict:
    if tuple(bands) != AGRIFM_BANDS:
        raise ValueError(f"AgriFM needs its bands in its order {AGRIFM_BANDS}, got {bands}")
    return {
        "backbone": "agrifm_s2",
        "backbone_pretrained": True,
        # Twelve monthly composites as twelve frames: the stem's temporal kernel of 4 makes three temporal tokens.
        # AgriFM was pretrained on 16 frames drawn from a year of 5-day scenes, four tokens at the stem.
        "backbone_num_frames": n_timesteps,
        # AgriFM is hierarchical: its four stages are the pyramid, and only their widths are projected.
        "necks": [{"name": "AgriFMPyramid", "out_channels": PYRAMID_OUT}],
    }


def _spec():
    from gfm4agri.benchmark.backbones import BackboneSpec

    return BackboneSpec(
        name="agrifm_s2", resolution_group="token_grid", model_args=_model_args, stats=_stats,
        input_bands=AGRIFM_BANDS,
        notes="AgriFM (Li et al. 2025), Video Swin at Swin-B widths, "
              "Sentinel-2 stem, frozen; the four stage outputs before merging (40, 80, 160, 320 m), each projected "
              "by a 1 x 1 convolution to the token-grid UNet's input widths")


SPEC = None


def register() -> None:
    """Put the backbone and the neck in TerraTorch's registries and the spec in the thesis registry, once."""
    global SPEC
    from terratorch.registry import TERRATORCH_BACKBONE_REGISTRY, TERRATORCH_NECK_REGISTRY

    from gfm4agri.benchmark import backbones

    if "agrifm_s2" not in TERRATORCH_BACKBONE_REGISTRY:
        TERRATORCH_BACKBONE_REGISTRY.register(agrifm_s2)
    if "AgriFMPyramid" not in TERRATORCH_NECK_REGISTRY:
        TERRATORCH_NECK_REGISTRY.register(AgriFMPyramid)
    if SPEC is None:
        SPEC = _spec()
    backbones.BACKBONES.setdefault("agrifm_s2", SPEC)
