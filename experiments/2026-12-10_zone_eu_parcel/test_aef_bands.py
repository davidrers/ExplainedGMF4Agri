"""Checks of the AlphaEarth arm: its reader gives the core's pixels, its pieces are the parcel means of the core's chip
rasters, a missing tile stops it, and the runner picks its pooler.

    poetry run pytest -q experiments/2026-12-10_zone_eu_parcel/test_aef_bands.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / "pyproject.toml").exists())
sys.path[:0] = [str(HERE), str(REPO / "src")]

import aef_bands as ab  # noqa: E402
import tessera_head as th  # noqa: E402

EE = REPO / "data" / "eurocrops_chips" / "EE_2021_rev_mini"      # its AlphaEarth rasters were written by the core
TILES = REPO / ab.TILES
needs_data = pytest.mark.skipif(not (EE.exists() and (TILES / "2021" / "tiles.json").exists()),
                                reason="needs the Estonian pilot set and its AlphaEarth tiles")


def _chips(n):
    man = json.loads((EE / "manifest.json").read_text())
    here = {f.name[: -len("_alphaearth.tif")] for f in (EE / "chips").glob("*_alphaearth.tif")}   # the pilot's own
    chips = [c for c in man["chips"] if c["chip_id"] in here]
    return man, chips[:: max(1, len(chips) // n)][:n]


@needs_data
def test_reader_gives_the_core_rasters():
    import rasterio

    man, chips = _chips(4)
    store = ab.Store(TILES, 2021, max_open=1)                     # one handle: closing and reopening is covered too
    for c in chips:
        x, _ = store.read_chip(tuple(c["bounds_3035"]), man["grid"]["crs"], 2021)
        with rasterio.open(EE / "chips" / f"{c['chip_id']}_alphaearth.tif") as s:
            np.testing.assert_array_equal(x, s.read())


@needs_data
def test_pieces_are_parcel_means_and_chunks_resume(tmp_path):
    import rasterio

    _, chips = _chips(4)
    ids = [c["chip_id"] for c in chips]
    ab.pool_pieces(EE, ids[:3], tmp_path, workers=2, log=lambda *_: None)
    ab.pool_pieces(EE, ids, tmp_path, workers=2, log=lambda *_: None)      # adds only the fourth chip
    p = th.Pieces(tmp_path)
    assert p.chips == set(ids) and len(list(tmp_path.glob("chunk_*.npz"))) == 2
    seen = 0
    for cid in ids:
        rd = lambda s: rasterio.open(EE / "chips" / f"{cid}{s}")  # noqa: E731
        with rd("_alphaearth.tif") as a, rd(".mask.tif") as m, rd(".parcels.tif") as q:
            x, mask, par = a.read(), m.read(1), q.read(1)
        v = p.vectors([cid])
        for i, pid in list(enumerate(v["ids"]))[:20]:
            sel = (par == pid) & (mask >= 0)
            assert v["npix"][i] == sel.sum() and v["ref"][i] == mask[sel][0]
            np.testing.assert_allclose(v["X"][i], x[:, sel].mean(1), rtol=1e-4, atol=1e-6)
            seen += 1
    assert seen > 20


@needs_data
def test_a_missing_tile_stops_the_reader(tmp_path):
    (tmp_path / "2021").mkdir()
    (tmp_path / "2021" / "tiles.json").write_text((TILES / "2021" / "tiles.json").read_text())
    man, chips = _chips(1)
    with pytest.raises(FileNotFoundError):
        ab.Store(tmp_path, 2021).read_chip(tuple(chips[0]["bounds_3035"]), man["grid"]["crs"], 2021)


def test_runner_picks_the_pooler():
    import importlib

    import run
    from gfm4agri.pipeline.config import CONFIGS, arm_dirs

    arm = run.load_arm_any("mlp_alphaearth_v1", arm_dirs(HERE / "aef.yaml", CONFIGS))
    assert arm["route"] == "stack" and importlib.import_module(arm["pooler"]) is ab
    src = (HERE / "run.py").read_text()                          # and the runner uses it, for pooling and for the record
    assert "pooler.pool_pieces(" in src and "rule = pooler.NETWORK" in src and ab.NETWORK
    assert "pooler" not in run.load_arm_any("mlp_raw_s2s1", arm_dirs(HERE / "raw.yaml", CONFIGS))


def test_spec_is_the_raw_band_grid_with_another_input():
    import yaml

    a, b = (yaml.safe_load((HERE / f).read_text()) for f in ("aef.yaml", "raw.yaml"))
    assert {k for k in b if a[k] != b[k]} == {"name", "arms"}
