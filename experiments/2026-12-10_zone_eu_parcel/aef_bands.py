"""AlphaEarth beside TESSERA and the raw bands: the parcel-mean MLP on the precomputed annual embedding (user, 24 Dec 2026).

AlphaEarth Foundations V1 publishes one 64-dimensional vector per 10 m pixel for each calendar year; nothing is encoded
here. Each chip is cut from the 2021 tiles by the core's own rule (``gfm4agri.embeddings.alphaearth``: the tile's
de-quantised values taken by nearest neighbour onto the chip's EPSG:3035 grid, a chip near a UTM zone edge filled from
the neighbouring zone), and summed per (chip, parcel) piece over its labelled pixels with a finite embedding, exactly as
TESSERA's 128 dimensions are (``tessera_head.chip_pieces``). No chip raster is written: only the pieces are kept, in
the chunk files ``tessera_head.Pieces`` reads. The fit is then TESSERA's own, ``tessera_head.fit``: the same MLP,
standardisation, 32 parcels per update and 10,000 updates, so the three arms differ only in the input vector.

The tiles must be on disk first (a chip that needs a missing one raises):

    poetry run python scripts/hub/fetch_alphaearth_tiles.py --root data/eurocrops_chips/EU_2021_zones9 --workers 4
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from gfm4agri.embeddings.alphaearth import MARGIN_PX, N_DIMS, AlphaEarthStore, dequantise
from tessera_head import CHUNK, chip_pieces

NETWORK = "parcel-mean MLP on the precomputed AlphaEarth V1 annual embedding"
TILES = Path("data") / "alphaearth" / "aef_v1_annual"
KEYS = ("piece_chip", "parcel_id", "label", "count", "nvalid", "sums")
GROUP = 16                                  # chips per task: about one 4 x 4 block, which shares its tile blocks


class Store(AlphaEarthStore):
    """The core's reader with its tiles kept open, so neighbouring chips share the blocks GDAL has decoded. A tile
    block is 1,024 pixels in each of 64 bands, and the core, which reopens the tile per chip, decodes it again for
    each of the 16 chips of a block. ``_read_tile`` is the core's apart from the opening (``test_aef_bands.py``)."""

    def __init__(self, tile_dir: Path | str, year: int, max_open: int = 6) -> None:
        super().__init__(tile_dir, year)
        self._open: dict = {}
        self.max_open = max_open

    def _dataset(self, path: Path):
        import rasterio

        if path not in self._open:
            if not path.exists():
                raise FileNotFoundError(f"{path} is listed but not on disk; run "
                                        "scripts/hub/fetch_alphaearth_tiles.py for this chip set")
            while len(self._open) >= self.max_open:
                self._open.pop(next(iter(self._open))).close()
            self._open[path] = rasterio.open(path)
        return self._open[path]

    def _read_tile(self, tile, bounds, crs, xs, ys, size_px, pixel_m):
        import math

        from affine import Affine
        from rasterio.warp import Resampling, reproject
        from rasterio.windows import Window

        src = self._dataset(self.dir / tile.key)
        xmin, _, _, ymax = bounds
        out = np.full((N_DIMS, size_px, size_px), np.nan, dtype=np.float32)
        a, _, c, _, e, f = tuple(src.transform)[:6]
        c0, c1 = sorted(((min(xs) - c) / a, (max(xs) - c) / a))
        r0, r1 = sorted(((min(ys) - f) / e, (max(ys) - f) / e))
        col0, col1 = max(math.floor(c0) - MARGIN_PX, 0), min(math.ceil(c1) + MARGIN_PX, src.width)
        row0, row1 = max(math.floor(r0) - MARGIN_PX, 0), min(math.ceil(r1) + MARGIN_PX, src.height)
        if row0 >= row1 or col0 >= col1:
            return out
        emb = dequantise(src.read(window=Window(col0, row0, col1 - col0, row1 - row0)))
        if e > 0:                                             # bottom-up tile: flip to north-up
            emb = np.ascontiguousarray(emb[:, ::-1])
            src_transform = Affine(a, 0, c + col0 * a, 0, -e, f + row1 * e)
        else:
            src_transform = Affine(a, 0, c + col0 * a, 0, e, f + row0 * e)
        reproject(emb, out, src_transform=src_transform, src_crs=src.crs,
                  dst_transform=Affine(pixel_m, 0, xmin, 0, -pixel_m, ymax), dst_crs=crs,
                  resampling=Resampling.nearest, src_nodata=np.nan, dst_nodata=np.nan)
        return out


_STORE: Store | None = None


def _init(tile_dir: str, year: int) -> None:
    global _STORE
    import rasterio

    env = rasterio.Env(GDAL_CACHEMAX=1024)                    # MB; one tile block of 64 bands is 64 MB
    env.__enter__()
    _STORE = Store(tile_dir, year)


def _group(args) -> dict:
    """Pieces of a few neighbouring chips."""
    import rasterio

    src, crs, year, part = args
    rows = {k: [] for k in KEYS} | {"nodata": []}
    for j, cid, bounds in part:
        emb, info = _STORE.read_chip(tuple(bounds), crs, year)
        with rasterio.open(src / f"{cid}.mask.tif") as m, rasterio.open(src / f"{cid}.parcels.tif") as p:
            mask, par = m.read(1).astype(np.int64), p.read(1).astype(np.int64)
        pc = chip_pieces(emb, mask, par)
        rows["piece_chip"].append(np.full(len(pc["parcel_id"]), j, np.int32))
        for k in KEYS[1:]:
            rows[k].append(pc[k])
        rows["nodata"].append(info["nodata_share"])
    return rows


def pool_pieces(chips: Path, chip_ids: list[str], feat_dir: Path, *, workers: int = 16, log=print,
                tile_dir: Path | str | None = None) -> None:
    """Pool every chip of ``chip_ids`` not yet in ``feat_dir`` into chunk files of ``CHUNK`` chips, in parallel."""
    feat_dir.mkdir(parents=True, exist_ok=True)
    have = set()
    for f in sorted(feat_dir.glob("chunk_*.npz")):
        if ".part" not in f.name:
            have.update(np.load(f)["chips"].tolist())
    man = json.loads((Path(chips) / "manifest.json").read_text())
    rec = {c["chip_id"]: c for c in man["chips"]}
    todo = [c for c in chip_ids if c not in have]
    log(f"AlphaEarth: {len(chip_ids) - len(todo)} of {len(chip_ids)} chips already pooled in {feat_dir}")
    if not todo:
        return
    # neighbours together, whatever their country: by 4 x 4 block of the grid
    todo.sort(key=lambda c: (rec[c]["col"] // 4, rec[c]["row"] // 4, c))
    repo = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
    tile_dir = Path(tile_dir) if tile_dir else repo / TILES
    year, crs, src = int(man["year"]), man["grid"]["crs"], Path(chips) / "chips"
    start = len([f for f in feat_dir.glob("chunk_*.npz") if ".part" not in f.name])
    t0 = time.time()
    with ProcessPoolExecutor(int(workers), initializer=_init, initargs=(str(tile_dir), year)) as ex:
        for ci, i in enumerate(range(0, len(todo), CHUNK)):
            part = [(j, c, rec[c]["bounds_3035"]) for j, c in enumerate(todo[i:i + CHUNK])]
            got = list(ex.map(_group, [(src, crs, year, part[g:g + GROUP]) for g in range(0, len(part), GROUP)]))
            out = {"chips": np.array([c for _, c, _ in part])}
            for k in KEYS:
                out[k] = np.concatenate([a for g in got for a in g[k]])
            nodata = np.array([v for g in got for v in g["nodata"]])
            tmp = feat_dir / f"chunk_{start + ci:04d}.part.npz"
            np.savez(tmp, **out)
            tmp.replace(feat_dir / f"chunk_{start + ci:04d}.npz")
            done, el = i + len(part), time.time() - t0
            log(f"  {done} / {len(todo)} chips pooled, {el / 60:.1f} min, {el / done:.2f} s per chip; "
                f"{int((nodata > 0).sum())} chips with pixels without an embedding (at most {nodata.max():.1%})")
