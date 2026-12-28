"""Cut the AlphaEarth 2021 embeddings to the sample's chips: ``<chip>_alphaearth.tif`` in ``EU18_2021_delin/chips``.

Added on 28 December 2026. The first run of this experiment left AlphaEarth out because its tiles had not been fetched
for these countries; the download of 24 December for the nine GAEZ zones (``EU_2021_zones9``) covers every tile the
sample needs. Run in the Poetry environment, before ``predict_arms.py --arms alphaearth_v1``::

    poetry run python experiments/2026-11-26_delineation_countries/export_alphaearth.py [--workers 16]

The reader and the writer are the core's (``AlphaEarthStore``, ``export_chips``), as for Estonia. Only the statistics
differ from a normal export: the sidecar ``alphaearth_v1.json`` carries **Estonia's** (the training chips of
``EE_2021_rev``), under which the decoder was trained, as the sample's manifest and ``s1_rtc.json`` do for the
composites. A chip already on disk is skipped.
"""

from __future__ import annotations

import argparse
import json
import sys

import common as C

sys.path.insert(0, str(C.ROOT / "scripts" / "hub"))
TILES = C.ROOT / "data" / "alphaearth" / "aef_v1_annual"
EE_SIDECAR = C.ROOT / "data" / "eurocrops_chips" / "EE_2021_rev" / "alphaearth_v1.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    from build_alphaearth_chips import spec
    from gfm4agri.embeddings.alphaearth import AlphaEarthStore
    from gfm4agri.embeddings.export import export_chips

    man = json.loads((C.CHIPS / "manifest.json").read_text())
    year, grid = man["year"], man["grid"]

    def make_reader():
        store = AlphaEarthStore(TILES, year)
        return lambda c: store.read_chip(tuple(c["bounds_3035"]), grid["crs"], year, size_px=grid["chip_px"],
                                         pixel_m=grid["pixel_m"])

    export_chips(spec(year, TILES), C.CHIPS, make_reader, workers=args.workers)
    side = C.CHIPS / "alphaearth_v1.json"
    rec = json.loads(side.read_text())
    ee = json.loads(EE_SIDECAR.read_text())["normalisation"]
    rec["normalisation"] = {**ee, "computed_on": f"{ee['computed_on']} of EE_2021_rev (Estonia), not this sample"}
    side.write_text(json.dumps(rec, indent=2))
    nod = [r["nodata_share"] for r in rec["chips"]]
    print(f"{len(nod)} chips, nodata share max {max(nod)}, chips with any {sum(n > 0 for n in nod)}")


if __name__ == "__main__":
    main()
