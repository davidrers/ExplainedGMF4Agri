"""The experiment's split filter keeps exactly the files TerraTorch's own filter keeps."""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / "pyproject.toml").exists())
sys.path[:0] = [str(HERE), str(REPO / "src")]


def test_fast_filter_matches_terratorch():
    from terratorch.datasets.utils import filter_valid_files as original

    import parcel_task as pt
    import terratorch.datasets.generic_pixel_wise_dataset as gpw

    ids = [f"{c}_{x:05d}_{y:05d}" for c in ("DE", "EE", "PT") for x in (1805, 1806) for y in (1420, 1421, 1423)]
    files = [f"/x/chips/{i}{s}" for i in ids for s in ("_merged.tif", ".mask.tif", "_s1rtc.tif", ".parcels.tif")]
    listed = {i.strip() for i in ids[::3] + [ids[4]]}           # the dataset strips each line first
    saved = gpw.filter_valid_files
    try:
        pt.fast_split_filter()
        for grep in ("_merged.tif", ".mask.tif"):
            fs = [f for f in files if f.endswith(grep)]
            assert gpw.filter_valid_files(fs, listed) == original(fs, listed)
        assert gpw.filter_valid_files(files, None) == sorted(files)
        assert gpw.filter_valid_files(files, [""]) == []      # an empty line selects nothing
    finally:
        gpw.filter_valid_files = saved
