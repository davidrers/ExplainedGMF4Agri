"""Cross-zone tests (Q2 of the transfer plan): every zone model, as it was trained, scored on all 9 zones' test sets.

    poetry run python experiments/2026-12-10_zone_eu_parcel/crosszone.py --chips data/eurocrops_chips/EU_2021_zones9 \
        --arm tessera_v2_medium
    poetry run python experiments/2026-12-10_zone_eu_parcel/crosszone.py --chips data/eurocrops_chips/EU_2021_zones9 \
        --arm mlp_raw_s2s1 -e experiments/2026-12-10_zone_eu_parcel/raw.yaml

The grid tested each zone model on its own zone only, and the EU model on every zone. This script reloads each zone
model's last state (``last_state.pt``, kept for this) and predicts every zone's test parcels, its home zone included,
without a refit:

* **TESSERA v2:** the parcel head on the pooled frozen embedding of ``<arm>/features/`` (every test chip is there),
  standardised with the statistics stored beside the state.
* **The raw-band MLP** (22 December 2026) goes the same way: the same head on its pooled raw bands.
* **The home zone is scored again** and set against the stored predictions: the state is kept in float16, so a few
  parcels may change class, and the check reports how many (at most 0.03 % of a zone's parcels in the TESSERA pass
  of 18 December 2026). The report keeps the grid's home scores, so they match the earlier report.
* **The U-Net:** the zone models of the chosen budgets are rebuilt from their states and run together, each test
  chip read once (``--k 10``: 27 models, on the hub's GPU).

Writes ``results/<experiment>_cross/<chips>/<arm>/<pool>/k<k>_draw<d>/predictions.npz`` in the layout of the grid's
(zone, parcel, reference, pixels, ``prob_last``) and a ``results.json`` with the check and provenance; the report
scores them. Nothing of the grid's results is changed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / "pyproject.toml").exists())
sys.path[:0] = [str(HERE), str(REPO / "src")]

import draw as dr  # noqa: E402
from run import Layout, _git, fingerprint, save_predictions, tag  # noqa: E402

from gfm4agri.pipeline.config import load_experiment, resolve_split  # noqa: E402

ZONE_POOLS = [str(z) for z in dr.ZONES]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def tessera_models(cells: list[Path], exp: dict, n_classes: int):
    """Each cell's parcel head in float32 with its standardiser, from ``last_state.pt``."""
    import torch

    import tessera_head as th

    for cell in cells:
        st = torch.load(cell / "last_state.pt", map_location="cpu", weights_only=False)
        mu, sd = st.pop("_mu").numpy(), st.pop("_sd").numpy()
        net = th.ParcelHead(len(mu), n_classes, tuple(exp["head"]["hidden"]), float(exp["head"]["dropout"]))
        net.load_state_dict({k: v.float() for k, v in st.items()})
        yield cell, net, mu, sd


def score_tessera(args, exp: dict, L: Layout, src: Path, out: Path, prov: dict) -> list[dict]:
    import torch

    import tessera_head as th

    pieces = th.Pieces(src / "features")
    sets = {z: pieces.vectors(L.chips_of("test", z)) for z in dr.ZONES}
    print(f"test parcel vectors: " + ", ".join(f"z{z} {len(s['ids'])}" for z, s in sets.items()), flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cells = [src / p / tag(k, d) for p in ZONE_POOLS for k in exp["budgets_k"] for d in exp["draws"]]
    rows = []
    for cell, net, mu, sd in tessera_models(cells, exp, len(L.class_names)):
        net = net.to(device)
        prob = {z: th._prob(net, th._tensor(s["X"], mu, sd, device)) for z, s in sets.items()}
        rows.append(_write(cell, out, sets, prob, prov))
    return rows


def score_unet(args, exp: dict, L: Layout, chips: Path, split_dir: Path, src: Path, out: Path, prov: dict
               ) -> list[dict]:
    """Every chosen U-Net zone model on every zone: each test chip is read once and passed through all models."""
    import torch

    import parcel_task as pt
    from gfm4agri.pipeline.config import CONFIGS, arm_dirs, load_arm
    from run import write_split

    arm = load_arm(args.arm, CONFIGS, arm_dirs(Path(args.experiment).resolve(), CONFIGS))
    m, dcfg = arm["model"], arm["data"]
    ks = args.k or exp["budgets_k"]
    cells = [src / p / tag(k, d) for p in ZONE_POOLS for k in ks for d in exp["draws"]]
    device = torch.device("cuda")
    scratch = REPO / "data" / "scratch" / f"{exp['name']}_cross"
    tasks, dm0 = [], None
    for zi, z in enumerate(dr.ZONES):
        zchips = L.chips_of("test", z)[: args.probe or None]
        zdir = write_split(scratch / f"split_z{z}", {"train": zchips, "val": zchips, "test": zchips}, split_dir)
        dm = pt.ParcelSegDataModule(chips, m["backbone"], normalisation=dcfg["normalisation"], batch_size=args.batch,
                                    num_workers=args.workers, augment=False, split_dir=zdir)
        dm.setup("test")
        if not tasks:
            for cell in cells:
                net = pt.build_unet_features(m["backbone"], class_names=L.class_names, bands=dm.bands,
                                             n_timesteps=dm.n_timesteps, ignore_index=dm.manifest["ignore_index"],
                                             lr=m["lr"], weight_decay=m["weight_decay"],
                                             head_dropout=m["head_dropout"], loss=m["loss"])
                task = pt.ParcelTask(net, L.class_names, lr=m["lr"], weight_decay=m["weight_decay"],
                                     hidden=exp["head"]["hidden"], dropout=exp["head"]["dropout"],
                                     train_ids=np.zeros(1, np.int64), train_pixels=np.ones(1, np.int64),
                                     eval_ids={"test": np.zeros(0, np.int64)})
                st = torch.load(cell / "last_state.pt", map_location="cpu", weights_only=False)
                task.load_state_dict({k: v.float() for k, v in st.items()})
                tasks.append(task.to(device).eval())
            sets = {c: {} for c in range(len(cells))}
            probs = {c: {} for c in range(len(cells))}
        # the normalisation the core datamodule applies in ``on_after_batch_transfer``, which runs only under a
        # Lightning trainer: without it the U-Net sees raw bands (the first pass of 18 December agreed with the
        # grid on 11 % of the home parcels)
        aug = dm._valid_attribute("test_aug", "aug")
        ids = L.parcels_in(zchips)
        for t in tasks:
            t.eval_ids["test"] = ids
            t._start("test")
        t0, n = time.time(), 0
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for batch in dm.test_dataloader():
                batch = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
                batch = aug(batch)
                if getattr(dm, "modality_split", None):
                    batch["image"] = dm.split_modalities(batch["image"])
                for t in tasks:
                    t._acc.add(t.fragments(batch))
                n += len(batch["image"])
        for c, t in enumerate(tasks):
            with torch.no_grad():
                pid, ref, prob, npix, _ = t._finish()
            sets[c][z] = {"ids": pid, "ref": ref, "npix": npix}
            probs[c][z] = prob
        print(f"zone {z}: {n} chips, {len(ids)} parcels through {len(tasks)} models in "
              f"{(time.time() - t0) / 60:.1f} min", flush=True)
        if not args.probe:                       # check each model on its home zone as soon as it is scored
            for c, cell in enumerate(cells):
                if cell.parts[-2] == str(z):
                    print(f"  {cell.parts[-2]} {cell.name}: home agrees on "
                          f"{_agreement(cell, z, sets[c][z]['ids'], probs[c][z]):.5f}", flush=True)
    if args.probe:
        return []
    rows = []
    for c, cell in enumerate(cells):
        # every model saw the same parcels: one set of ids per zone
        rows.append(_write(cell, out, sets[c], probs[c], prov))
    return rows


def _agreement(cell: Path, home: int, ids: np.ndarray, prob: np.ndarray) -> float:
    """Share of the home parcels given the grid's class; raises below 0.995."""
    stored = np.load(cell / "predictions.npz")
    s = stored["zone"] == home
    if not np.array_equal(stored["parcel_id"][s], ids):
        raise RuntimeError(f"{cell}: the home test parcels differ from the grid's")
    agree = float((stored["prob_last"][s].astype(np.float32).argmax(1) == prob.argmax(1)).mean())
    if agree < 0.995:
        raise RuntimeError(f"{cell}: the reloaded state agrees with the grid on {agree:.4f} of the home parcels")
    return agree


def _write(cell: Path, out: Path, sets: dict, prob: dict, prov: dict) -> dict:
    """Save one model's predictions on every zone, and check its home zone against the grid's stored predictions."""
    arm, pool, tg = cell.parts[-3], cell.parts[-2], cell.name
    home = int(pool)
    stored = np.load(cell / "predictions.npz")
    s = stored["zone"] == home
    if not np.array_equal(stored["parcel_id"][s], sets[home]["ids"]):
        raise RuntimeError(f"{cell}: the home test parcels differ from the grid's")
    old = stored["prob_last"][s].astype(np.float32).argmax(1)
    new = prob[home].argmax(1)
    agree = float((old == new).mean())
    if agree < 0.995:
        raise RuntimeError(f"{cell}: the reloaded state agrees with the grid on {agree:.4f} of the home parcels")
    dest = out / arm / pool / tg
    dest.mkdir(parents=True, exist_ok=True)
    save_predictions(dest / "predictions.npz", sets, prob, {})
    rec = {"arm": arm, "pool": pool, "k": int(tg[1:].split("_")[0]), "draw": int(tg.split("draw")[1]),
           "source_state": str(cell.relative_to(REPO) / "last_state.pt"),
           "source_state_sha256": _sha(cell / "last_state.pt"),
           "home_check": {"zone": home, "parcels": int(s.sum()), "same_class": agree,
                          "changed": int((old != new).sum())},
           "test_fingerprints": {str(z): fingerprint(v["ids"], v["npix"]) for z, v in sets.items()},
           "provenance": prov}
    (dest / "results.json").write_text(json.dumps(rec, indent=1))
    print(f"  {arm} {pool} {tg}: home agrees on {agree:.5f} ({rec['home_check']['changed']} parcels changed)",
          flush=True)
    return rec


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--chips", required=True)
    p.add_argument("--arm", required=True, choices=["tessera_v2_medium", "mlp_raw_s2s1", "mlp_alphaearth_v1",
                                                     "unet_r18_scratch_s2s1"])
    p.add_argument("--k", type=int, nargs="*", help="budgets to score (default: all); the U-Net is scored at k = 10")
    p.add_argument("--batch", type=int, default=8, help="U-Net: test chips per batch")
    p.add_argument("--workers", type=int, default=16, help="U-Net: data loader workers")
    p.add_argument("--probe", type=int, default=0, help="U-Net: time this many chips per zone, write nothing")
    p.add_argument("-e", "--experiment", default=str(HERE / "experiment.yaml"))
    p.add_argument("--split", default=None)
    args = p.parse_args(argv)
    exp = load_experiment(Path(args.experiment).resolve())
    chips = Path(args.chips) if Path(args.chips).is_absolute() else Path.cwd() / args.chips
    split_dir = resolve_split(chips, args.split)
    L = Layout(chips, split_dir)
    src = REPO / "results" / exp["name"] / chips.name / args.arm
    out = REPO / "results" / f"{exp['name']}_cross" / chips.name
    prov = {"experiment": exp["name"], "entry": str(Path(__file__).resolve().relative_to(REPO)),
            "chip_set": str(chips.relative_to(REPO)) if chips.is_relative_to(REPO) else str(chips),
            "split": split_dir.name, "draws_sha256": L.draws_sha256, "git_commit": _git("rev-parse", "HEAD"),
            "git_dirty": bool(_git("status", "--porcelain")), "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    t0 = time.time()
    if args.arm in ("tessera_v2_medium", "mlp_raw_s2s1", "mlp_alphaearth_v1"):
        rows = score_tessera(args, exp, L, src, out, prov)
    else:
        rows = score_unet(args, exp, L, chips, split_dir, src, out, prov)
    if not rows:
        return
    changed = [r["home_check"]["same_class"] for r in rows]
    print(f"{len(rows)} models scored on {len(dr.ZONES)} zones in {(time.time() - t0) / 60:.1f} min; home agreement "
          f"{min(changed):.5f} to {max(changed):.5f}", flush=True)


if __name__ == "__main__":
    main()
