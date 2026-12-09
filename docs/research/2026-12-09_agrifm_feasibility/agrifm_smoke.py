"""AgriFM feasibility smoke test: load the public checkpoint without mmcv, run real chips, measure.

Not part of the pipeline and fits nothing. It answers four questions:

1. What does the released loading path (``PretrainingSwinTransformer3DEncoder`` with the released
   ``configs/cropland_mapping.py``) actually load from the released ``AgriFM.pth``?
2. Does a direct mapping load every encoder tensor, strictly?
3. What does the encoder give on the chip set's twelve monthly composites: shapes, memory, speed?
4. Do the pretrained features carry more crop information than the same network at random weights?
   A nearest-centroid check on the pilot chips, a sanity test of the weights, not a result.

Usage (repository root):
    poetry run python -I <this file> --agrifm-src <clone of flyakon/AgriFM> \
        --weights data/weights/agrifm/AgriFM.pth --chips data/eurocrops_chips/EE_2021_rev_mini
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

#: AgriFM's Sentinel-2 order, inferred from the released statistics (index 3 is NIR-like) and the
#: official example data, as rs-embed reads it; the paper lists B2..B7, B8, B8A, B11, B12.
AGRIFM_BANDS = ("BLUE", "GREEN", "RED", "NIR_BROAD", "RED_EDGE_1", "RED_EDGE_2", "RED_EDGE_3",
                "NIR_NARROW", "SWIR_1", "SWIR_2")
CHIP_BANDS = ("COASTAL_AEROSOL", "BLUE", "GREEN", "RED", "RED_EDGE_1", "RED_EDGE_2", "RED_EDGE_3",
              "NIR_BROAD", "NIR_NARROW", "WATER_VAPOR", "SWIR_1", "SWIR_2")
N_MONTHS = 12
#: configs/cropland_mapping.py of flyakon/AgriFM, in AGRIFM_BANDS order.
MEAN = [4179.192015478227, 4065.9106675194444, 3957.274910960156, 5207.452475253116, 4327.12234687,
        4873.16102239, 5049.1637925, 5111.07806856, 3056.86349163, 2490.9675032]
STD = [4041.5212325268735, 3691.003119315892, 3629.331318356375, 2973.5178530908756, 3569.73343885,
       3085.9151435, 2937.56005119, 2806.04462314, 1808.30013156, 1694.20220774]
BACKBONE_CFG = dict(pretrained=None, pretrained2d=False, embed_dim=128, depths=[2, 2, 18, 2],
                    num_heads=[4, 8, 16, 32], window_size=(8, 7, 7), out_indices=(0, 1, 2, 3),
                    mlp_ratio=4., qkv_bias=True, qk_scale=None, drop_rate=0., attn_drop_rate=0.,
                    drop_path_rate=0.2, patch_norm=False, frozen_stages=-1, use_checkpoint=False,
                    downsample_steps=((2, 2, 2),) * 4, feature_fusion="cat", mean_frame_down=True)
LOAD_REPORT: dict = {}


# --- the mm* imports of the upstream file, stubbed -------------------------------------------------
class _Registry:
    def __init__(self):
        self.classes = {}

    def register_module(self, *args, **kwargs):
        def deco(cls):
            self.classes[cls.__name__] = cls
            return cls
        return deco

    def build(self, cfg):
        cfg = dict(cfg)
        return self.classes[cfg.pop("type")](**cfg)


class _BaseModel(nn.Module):
    def __init__(self, data_preprocessor=None, init_cfg=None):
        nn.Module.__init__(self)


def _mmengine_load_checkpoint(model, filename, map_location="cpu", strict=False, logger=None,
                              revise_keys=((r"^module\.", ""),)):
    """mmengine.runner.load_checkpoint as it behaves at strict=False: exact key match after the
    regex revisions, shape mismatches skipped, missing and unexpected keys only logged."""
    ck = torch.load(filename, map_location="cpu", weights_only=True)
    sd = ck.get("state_dict", ck)
    for p, r in revise_keys:
        sd = {re.sub(p, r, k): v for k, v in sd.items()}
    own = model.state_dict()
    matched = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
    LOAD_REPORT.update(
        model_tensors=len(own), checkpoint_tensors=len(sd), loaded=len(matched),
        shape_mismatch=sorted(k for k in sd if k in own and own[k].shape != sd[k].shape),
        missing_examples=sorted(k for k in own if k not in matched)[:5],
        unexpected_examples=sorted(k for k in sd if k not in own)[:5])
    model.load_state_dict(matched, strict=False)


def import_upstream(src: Path):
    reg = _Registry()
    mods = {
        "mmseg": {}, "mmseg.models": {}, "mmseg.models.builder": {"BACKBONES": reg, "MODELS": reg},
        "mmseg.registry": {}, "mmseg.registry.registry": {"MODELS": reg, "TRANSFORMS": reg},
        "mmengine": {}, "mmengine.model": {"BaseModule": _BaseModel, "BaseModel": _BaseModel},
        "mmengine.runner": {"load_checkpoint": _mmengine_load_checkpoint},
    }
    for name, attrs in mods.items():
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m
    spec = importlib.util.spec_from_file_location(
        "agrifm_vst", src / "AgriFM" / "models" / "video_swin_transformer.py")
    vst = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vst)
    return vst


# --- the encoder ----------------------------------------------------------------------------------
def build_encoder(vst, patch_size):
    emb = vst.SwinPatchEmbed3D(patch_size=patch_size, in_chans=10, embed_dim=128)
    enc = vst.PretrainingSwinTransformer3DEncoder.__new__(vst.PretrainingSwinTransformer3DEncoder)
    _BaseModel.__init__(enc)
    enc.patch_emd = emb
    enc.backbone = vst.SwinTransformer3D(patch_size=patch_size, **BACKBONE_CFG)
    return enc


def direct_state(path: Path) -> dict:
    """The released checkpoint mapped onto the encoder: the shared backbone and the S2 stem."""
    sd = torch.load(path, map_location="cpu", weights_only=True)
    out = {}
    for k, v in sd.items():
        if k.startswith("encoder.backbone."):
            out["backbone." + k[len("encoder.backbone."):]] = v
        elif k == "encoder.S2_patch_emd.weights":
            out["patch_emd.proj.weight"] = v
        elif k == "encoder.S2_patch_emd.bias":
            out["patch_emd.proj.bias"] = v
    return out


def pyramid(vst, enc, x):
    """Every stage's output before its patch merging, months stacked on channels ('cat'), as a
    hierarchical encoder hands a feature pyramid to a decoder. The released forward returns the
    merged tokens instead, one stage late."""
    z = enc.patch_emd(x)                                     # (B, C, T', H', W')
    feats = []
    for layer in enc.backbone.layers:
        b, c, d, h, w = z.shape
        ws, ss = vst.get_window_size((d, h, w), layer.window_size, layer.shift_size)
        t = z.permute(0, 2, 3, 4, 1)
        dp, hp, wp = (int(np.ceil(s / k)) * k for s, k in zip((d, h, w), ws))
        mask = vst.compute_mask(dp, hp, wp, ws, ss, t.device)
        for blk in layer.blocks:
            t = blk(t, mask)
        t = t.view(b, d, h, w, -1)
        if layer.downsample is None:
            t = enc.backbone.norm(t)                         # the released final LayerNorm
        feats.append(t.permute(0, 4, 1, 2, 3).reshape(b, -1, h, w))   # (B, C x T, H, W)
        if layer.downsample is not None:
            t = layer.downsample(t)
        z = t.permute(0, 4, 1, 2, 3)
    return feats


# --- chips ----------------------------------------------------------------------------------------
def read_chip(chips: Path, chip_id: str):
    import rasterio

    idx = [CHIP_BANDS.index(b) for b in AGRIFM_BANDS]
    with rasterio.open(chips / "chips" / f"{chip_id}_merged.tif") as src:
        s2 = src.read().astype(np.float32).reshape(N_MONTHS, len(CHIP_BANDS), 224, 224)[:, idx]
    with rasterio.open(chips / "chips" / f"{chip_id}.mask.tif") as src:
        mask = src.read(1).astype(np.int64)
    finite = np.isfinite(s2)
    z = (s2 - np.array(MEAN, np.float32)[None, :, None, None]) / np.array(STD, np.float32)[None, :, None, None]
    return np.where(finite, z, 0.0).astype(np.float32), mask, float(1 - finite.mean()), s2


def split_ids(chips: Path) -> dict[str, list[str]]:
    sdir = next((chips / "splits").iterdir())
    return {s: Path(sdir / f"{s}_data.txt").read_text().split() for s in ("training", "test")}


def cell_labels(mask: np.ndarray, cell: int, n_classes: int, min_share: float = 0.5) -> np.ndarray:
    """Majority class of each ``cell`` x ``cell`` block of the 10 m mask; -1 where under half is labelled."""
    g = 224 // cell
    m = mask.reshape(g, cell, g, cell).transpose(0, 2, 1, 3).reshape(g, g, -1)
    out = np.full((g, g), -1, np.int64)
    for i in range(g):
        for j in range(g):
            v = m[i, j][m[i, j] >= 0]
            if v.size >= min_share * m.shape[-1]:
                out[i, j] = np.bincount(v, minlength=n_classes).argmax()
    return out


def centroid_score(tr_x, tr_y, te_x, te_y):
    """Nearest class centroid on standardised features: accuracy and Macro-F1 over test classes."""
    mu, sd = tr_x.mean(0), tr_x.std(0) + 1e-6
    tr_x, te_x = (tr_x - mu) / sd, (te_x - mu) / sd
    classes = np.unique(tr_y)
    cent = np.stack([tr_x[tr_y == c].mean(0) for c in classes])
    d2 = (te_x ** 2).sum(1, keepdims=True) - 2 * te_x @ cent.T + (cent ** 2).sum(1)[None]
    pred = classes[d2.argmin(1)]
    f1 = []
    for c in np.unique(te_y):
        tp = ((pred == c) & (te_y == c)).sum()
        p, r = tp / max((pred == c).sum(), 1), tp / max((te_y == c).sum(), 1)
        f1.append(0.0 if tp == 0 else 2 * p * r / (p + r))
    return float((pred == te_y).mean()), float(np.mean(f1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agrifm-src", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--chips", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    report: dict = {}
    vst = import_upstream(args.agrifm_src)

    # 1. The released loading path, with the released config's (4, 2, 2) patch.
    official = vst.PretrainingSwinTransformer3DEncoder(
        patch_emd_cfg=dict(type="SwinPatchEmbed3D", patch_size=(4, 2, 2), in_chans=10, embed_dim=128),
        backbone_cfg=dict(type="SwinTransformer3D", patch_size=(4, 2, 2), **BACKBONE_CFG),
        init_cfg=dict(type="pretrained", checkpoint=str(args.weights)))
    report["released_loader"] = dict(LOAD_REPORT)

    # 2. The direct mapping, strictly, with the checkpoint's own (4, 4, 4) patch.
    sd = direct_state(args.weights)
    enc = build_encoder(vst, (4, 4, 4))
    res = enc.load_state_dict(sd, strict=True)
    report["direct_mapping"] = dict(loaded=len(sd), missing=list(res.missing_keys),
                                    unexpected=list(res.unexpected_keys),
                                    encoder_params_M=round(sum(p.numel() for p in enc.parameters()) / 1e6, 2),
                                    patch_kernel=list(sd["patch_emd.proj.weight"].shape))
    del official

    # 3. Real chips: shapes, memory, speed.
    dev = torch.device("cuda")
    enc = enc.to(dev).eval()
    ids = split_ids(args.chips)
    x0 = np.stack([read_chip(args.chips, c)[0] for c in ids["training"][:4]])
    xb = torch.from_numpy(x0).to(dev)                        # (B, T, C, H, W)
    shapes, timing = {}, {}
    for prec, dtype in (("fp32", torch.float32), ("bf16", torch.bfloat16)):
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad(), torch.autocast("cuda", dtype=dtype, enabled=dtype != torch.float32):
            feats = pyramid(vst, enc, xb)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(5):
                feats = pyramid(vst, enc, xb)
            torch.cuda.synchronize()
        timing[prec] = dict(s_per_chip=round((time.perf_counter() - t0) / (5 * xb.shape[0]), 4),
                            peak_GB_batch4=round(torch.cuda.max_memory_allocated() / 1e9, 2))
        shapes[prec] = [list(f.shape) for f in feats]
        if prec == "fp32":
            ref = [f.float() for f in feats]
            with torch.no_grad():
                rel = enc.backbone(enc.patch_emd(xb))
            report["released_forward_shapes"] = dict(
                encoder_features=list(rel["encoder_features"].shape),
                features_list=[list(f.shape) for f in rel["features_list"]])
    report["pyramid_shapes"] = shapes["fp32"]
    report["pyramid_ground_m"] = [int(2240 / s[-1]) for s in shapes["fp32"]]
    report["bf16_vs_fp32_cosine"] = [round(float(nn.functional.cosine_similarity(
        a.flatten(1), b.float().flatten(1)).mean()), 5) for a, b in zip(ref, feats)]
    report["timing"] = timing
    per_chip_MB = sum(np.prod(s[1:]) for s in shapes["fp32"]) * 2 / 1e6
    report["cache_fp16_MB_per_chip"] = round(per_chip_MB, 2)
    report["cache_fp16_GB_EE_2021_rev_D4"] = round(per_chip_MB * (4898 * 8 + 769 + 1475) / 1e3, 1)

    # 4. Pretrained against random weights, and the raw composites: nearest centroid per cell.
    rnd = build_encoder(vst, (4, 4, 4))
    torch.manual_seed(0)
    rnd.backbone.apply(lambda m: (nn.init.trunc_normal_(m.weight, std=.02) if isinstance(m, nn.Linear)
                                  else None))
    rnd = rnd.to(dev).eval()
    n_classes = 20
    data = {}
    for split in ("training", "test"):
        rows = {"pre_40m": [], "pre_160m": [], "rnd_40m": [], "rnd_160m": [], "raw_40m": [], "raw_160m": []}
        labs = {"40m": [], "160m": []}
        nan_share = []
        for cid in ids[split]:
            z, mask, nan, _ = read_chip(args.chips, cid)
            nan_share.append(nan)
            xt = torch.from_numpy(z[None]).to(dev)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                fp, fr = pyramid(vst, enc, xt), pyramid(vst, rnd, xt)
            for lvl, cell, k in (("40m", 4, 0), ("160m", 16, 2)):
                lab = cell_labels(mask, cell, n_classes).ravel()
                keep = lab >= 0
                labs[lvl].append(lab[keep])
                for tag, f in (("pre", fp), ("rnd", fr)):
                    rows[f"{tag}_{lvl}"].append(f[k][0].float().flatten(1).T.cpu().numpy()[keep])
                g = 224 // cell
                raw = z.reshape(N_MONTHS * 10, g, cell, g, cell).mean((2, 4)).reshape(N_MONTHS * 10, -1).T
                rows[f"raw_{lvl}"].append(raw[keep])
        data[split] = ({k: np.concatenate(v) for k, v in rows.items()},
                       {k: np.concatenate(v) for k, v in labs.items()}, float(np.mean(nan_share)))
    probe = {}
    for key in data["training"][0]:
        lvl = key.split("_")[1]
        acc, mf1 = centroid_score(data["training"][0][key], data["training"][1][lvl],
                                  data["test"][0][key], data["test"][1][lvl])
        probe[key] = dict(acc=round(acc, 3), macro_f1=round(mf1, 3), dims=int(data["training"][0][key].shape[1]))
    report["centroid_probe"] = probe
    report["probe_cells"] = {s: {lvl: int(len(v)) for lvl, v in data[s][1].items()} for s in data}
    report["nan_share"] = {s: round(data[s][2], 4) for s in data}
    print(json.dumps(report, indent=1))
    if args.out:
        args.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
