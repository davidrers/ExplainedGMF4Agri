"""The cached route of AgriFM gives what its encoder, neck and decoder give when run directly."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / "pyproject.toml").exists())
_spec = importlib.util.spec_from_file_location("agrifm_zones_run", HERE / "run.py")
az = importlib.util.module_from_spec(_spec)
sys.modules["agrifm_zones_run"] = az
_spec.loader.exec_module(az)

MINI = REPO / "data" / "eurocrops_chips" / "EU_2021_zones9_mini"


def test_flat_vector_gives_the_same_pyramid():
    torch.manual_seed(0)
    maps = [torch.randn(2, c, g, g) for c, g in az.LEVELS]
    direct = az.agrifm_arm.AgriFMPyramid([c for c, _ in az.LEVELS]).eval()
    flat = az.AgriFMPyramidFromFlat([sum(az.SIZES)]).eval()
    flat.load_state_dict(direct.state_dict())
    x = az.AgriFMFlatten([c for c, _ in az.LEVELS])(maps)
    assert [tuple(t.shape) for t in x] == [(2, 1_756_160, 1, 1)]
    for a, b in zip(direct(maps), flat(x), strict=True):
        assert torch.equal(a, b)


def test_only_the_projections_are_trainable():
    from gfm4agri.benchmark.backbones import get_backbone
    from gfm4agri.benchmark.cached import split_at_cache_point

    az.apply_overrides()
    args = get_backbone("agrifm_s2").model_args(list(az.agrifm_arm.AGRIFM_BANDS), 12)
    frozen, trainable = split_at_cache_point(args)
    assert [n["name"] for n in frozen] == ["AgriFMFlatten"]
    assert [n["name"] for n in trainable] == ["AgriFMPyramidFromFlat"]


def test_spec_is_the_other_patch_models_run():
    ours, theirs = (yaml.safe_load(p.read_text()) for p in (HERE / "experiment.yaml", az.ZONES / "p32.yaml"))
    assert {k for k in ours.keys() | theirs.keys() if ours.get(k) != theirs.get(k)} == {"name", "arms"}


@pytest.mark.skipif(not (MINI.exists() and az.agrifm_arm.WEIGHTS.exists() and torch.cuda.is_available()),
                    reason="needs the zone pilot set, AgriFM's weights and a GPU")
def test_cache_equals_the_encoder_run_directly(tmp_path):
    from gfm4agri.benchmark.cached import generate_embeddings, variant_name
    from gfm4agri.benchmark.segmentation_data import EuroCropsSegDataModule

    zr = az.apply_overrides()
    import parcel_task as pt

    pt.fast_split_filter()
    split = next((MINI / "splits").iterdir())
    L = zr.Layout(MINI, split)
    lists = {s: L.chips_of(s)[:2] for s in ("train", "val", "test")}
    sdir = zr.write_split(tmp_path / "split", lists, split)
    rec = generate_embeddings("agrifm_s2", MINI, tmp_path / "cache", batch_size=2, num_workers=2, split_dir=sdir)
    assert rec["channel_list"] == [1_756_160] and rec["cache_point"] == ["AgriFMFlatten"]

    dm = EuroCropsSegDataModule(MINI, "agrifm_s2", batch_size=1, num_workers=0, augment=False, split_dir=sdir)
    dm.setup("fit")
    net = pt.build_token_features("agrifm_s2", class_names=L.class_names, bands=dm.bands, n_timesteps=dm.n_timesteps,
                                  channel_list=rec["channel_list"], ignore_index=-1, head_dropout=0.1).cuda().eval()
    # neck 1,454,208 and decoder 12,869,376, as in the Estonian run; the encoder is not among them
    assert sum(p.numel() for p in net.parameters() if p.requires_grad) == 1_454_208 + 12_869_376
    encoder = az.agrifm_arm.AgriFMEncoder().cuda().eval()
    direct_neck = az.agrifm_arm.AgriFMPyramid([c for c, _ in az.LEVELS]).cuda().eval()
    direct_neck.load_state_dict(net.neck[0].state_dict())
    for i, f in enumerate(dm.train_dataset.image_files):
        cid = Path(f).name.removesuffix("_merged.tif")
        batch = dm.train_dataset[i]
        image = dm.aug({"image": batch["image"][None].cuda().float()})["image"]
        for k, flip in ((0, False), (1, True), (3, False)):
            stored = np.load(tmp_path / "cache" / variant_name(k, flip) / "layer_00" / f"{cid}_merged_embedding.npy")
            assert stored.dtype == np.float16 and np.isfinite(stored).all()
            with torch.no_grad(), torch.autocast("cuda", torch.float16):
                levels = encoder(pt.d4_torch(image, k, flip))
                want = net.decoder(direct_neck([v.float() for v in levels])).float()
                got = net(torch.from_numpy(stored.astype(np.float32))[None].cuda()).float()
            start = 0
            for v in levels:
                part = torch.from_numpy(stored[start:start + v[0].numel()].astype(np.float32)).cuda().flatten()
                start += v[0].numel()
                assert torch.cosine_similarity(part, v[0].float().flatten(), dim=0) > 0.9999
            assert torch.cosine_similarity(got.flatten(), want.flatten(), dim=0) > 0.9999
