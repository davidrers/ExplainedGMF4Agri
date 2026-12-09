"""Entry script of the parcel classification experiment: pool every arm's frozen features per parcel, fit the head.

The command line is that of ``scripts/run_kshot.py``, so ``scripts/cluster/submit.sh`` runs this file as one Slurm job
per arm (it passes ``--arms``, ``--machine cluster`` and ``--scratch``):

    poetry run python experiments/2026-12-09_parcel_classification/run.py \\
        -e experiments/2026-12-09_parcel_classification/experiment.yaml --chips data/eurocrops_chips/EE_2021_rev_mini [--dry-run]
    ... --summarise                      # summary.csv from the finished cells

An arm file (``arms_parcel/<arm>.yaml``) names the crop-only arm whose encoder and inputs it reads (``kshot_arm``:
backbone, normalisation, precision) and its input:

* ``token``: the cached features of a token-grid encoder, **identity variant only** (one encoder pass per chip, no D4
  copies). A complete cache in the cache root whose record matches the run is read as it is (its ``k0`` variant);
  otherwise the core's ``generate_embeddings`` encodes every chip of the split once into
  ``<scratch>/<backbone>/<chip set>_identity``, which a cluster job deletes when it ends.
* ``raster``: a 10 m embedding: TESSERA v2 from the core's raster cache (reused or computed as the crop-only runner
  does), AlphaEarth from the chip set.
* ``stack``: the raw monthly S2 + S1 composites of the chip set, 12 months x (12 + 2) bands, month-major.

Per arm the pooled vectors of the training, validation and test parcels are written once to
``results/<name>/<chip set>/<arm>/features/<split>/`` (kept for later use) and reused by every cell; a cell
(``P<k>_draw<d>_seed<s>/``) with ``results.json`` and ``predictions_test.npz`` is skipped.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shutil
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / "pyproject.toml").exists())
sys.path[:0] = [str(HERE), str(REPO / "src")]

from gfm4agri.pipeline.config import (CONFIGS, arm_dirs, encode_batch_size, load_arm, load_experiment,  # noqa: E402
                                      load_machine, repo_relative, resolve_split)

INPUTS = ("token", "raster", "stack")
SPLITS = ("train", "val", "test")
PREDICTIONS = "predictions_test.npz"


def _say(msg: str) -> None:
    print(f"[parcel {dt.datetime.now():%m-%d %H:%M:%S}] {msg}", flush=True)


def _git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True).stdout.strip()


# ------------------------------------------------------------------------------------------------- spec and arms

def load(spec: Path) -> tuple[dict, dict]:
    exp = load_experiment(spec)
    if exp.get("workflow") != "parcel":
        raise SystemExit(f"{spec}: not a parcel classification spec (workflow: {exp.get('workflow')!r})")
    search = arm_dirs(spec, CONFIGS)
    arms = {}
    for a in exp["arms"]:
        f = spec.parent / "arms_parcel" / f"{a}.yaml"
        arm = yaml.safe_load(f.read_text())
        if arm.get("input") not in INPUTS:
            raise SystemExit(f"{f}: input must be one of {INPUTS}")
        arm["_file"] = repo_relative(f)
        arm["_kshot"] = load_arm(arm["kshot_arm"], CONFIGS, search)
        arms[a] = arm
    return exp, arms


# ------------------------------------------------------------------------------------------------------ readers

def _labels(labels_dir: Path, cid: str):
    import rasterio

    with rasterio.open(labels_dir / f"{cid}.mask.tif") as m, rasterio.open(labels_dir / f"{cid}.parcels.tif") as p:
        return m.read(1).astype(np.int64), p.read(1).astype(np.int64)


class TokenReader:
    def __init__(self, cache_dir: Path, n_layers: int, labels_dir: Path) -> None:
        self.cache_dir, self.n_layers, self.labels_dir = Path(cache_dir), int(n_layers), Path(labels_dir)

    def __call__(self, cid: str):
        from gfm4agri.benchmark.cached import EMB_SUFFIX, IDENTITY, variant_name

        v = self.cache_dir / variant_name(*IDENTITY)
        x = np.concatenate([np.load(v / f"layer_{i:02d}" / f"{cid}{EMB_SUFFIX}") for i in range(self.n_layers)],
                           axis=0).astype(np.float32)
        return (x, *_labels(self.labels_dir, cid))


class RasterReader:
    def __init__(self, raster_dir: Path, suffix: str, labels_dir: Path) -> None:
        self.raster_dir, self.suffix, self.labels_dir = Path(raster_dir), suffix, Path(labels_dir)

    def __call__(self, cid: str):
        import rasterio

        with rasterio.open(self.raster_dir / "chips" / f"{cid}{self.suffix}") as s:
            x = s.read().astype(np.float32)
        return (x, *_labels(self.labels_dir, cid))


class StackReader:
    def __init__(self, chips_dir: Path, s2_bands: int, n_months: int, labels_dir: Path) -> None:
        self.chips_dir, self.s2_bands, self.n_months = Path(chips_dir), int(s2_bands), int(n_months)
        self.labels_dir = Path(labels_dir)

    def __call__(self, cid: str):
        import rasterio

        with rasterio.open(self.chips_dir / f"{cid}_merged.tif") as s:
            s2 = s.read().astype(np.float32)
        with rasterio.open(self.chips_dir / f"{cid}_s1rtc.tif") as s:
            s1 = s.read().astype(np.float32)
        t, (h, w) = self.n_months, s2.shape[-2:]
        x = np.concatenate([s2.reshape(t, self.s2_bands, h, w), s1.reshape(t, -1, h, w)], axis=1)
        return (x.reshape(-1, h, w), *_labels(self.labels_dir, cid))


# ------------------------------------------------------------------------------------------------------ sources

def _identity_cache_ok(d: Path, chips: Path, split_dir: Path, backbone: str, norm: str, prec: str,
                       ids: dict) -> tuple[bool, str]:
    from gfm4agri.benchmark.cached import EMB_SUFFIX, IDENTITY, variant_name
    from gfm4agri.benchmark.segmentation_data import manifest_sha256, read_split

    f = d / "cache.json"
    if not f.exists():
        return False, "no cache.json"
    r = json.loads(f.read_text())
    want = {"backbone": backbone, "manifest_sha256": manifest_sha256(chips),
            "split": read_split(split_dir)["config_hash"], "normalisation": norm, "precision": prec}
    got = {"backbone": r.get("backbone"), "manifest_sha256": r.get("manifest_sha256"),
           "split": (r.get("split") or {}).get("config_hash"), "normalisation": r.get("normalisation"),
           "precision": r.get("precision")}
    bad = [k for k in want if want[k] != got[k]]
    if bad:
        return False, f"record differs on {bad}"
    k0 = variant_name(*IDENTITY)
    if k0 not in r.get("train_variants", []):
        return False, f"no {k0} variant"
    folder = d / k0 / f"layer_{len(r['encoder_layers']) - 1:02d}"
    have = {p.name[: -len(EMB_SUFFIX)] for p in folder.glob(f"*{EMB_SUFFIX}")} if folder.is_dir() else set()
    missing = sum(c not in have for s in SPLITS for c in ids[s])
    return (missing == 0, "complete" if missing == 0 else f"{missing} chips missing")


def source_for(arm: dict, chips: Path, split_dir: Path, ids: dict, cache_root: Path, scratch: Path, mach: dict,
               machine: str, dry_run: bool = False) -> dict:
    """What the arm's chips are read from: ``{"kind", "read", "channel_list", "describe"}`` (no ``read`` in a dry run)."""
    from gfm4agri.benchmark.backbones import get_backbone
    from gfm4agri.benchmark.segmentation_data import load_manifest

    core = arm["_kshot"]
    backbone = core["model"]["backbone"]
    spec = get_backbone(backbone)
    labels = chips / "chips"
    if arm["input"] == "token":
        from gfm4agri.benchmark.cached import IDENTITY, generate_embeddings

        norm, prec = core["data"]["normalisation"], core["trainer"]["precision"]
        found = cache_root / backbone / chips.name
        ok, why = _identity_cache_ok(found, chips, split_dir, backbone, norm, prec, ids)
        target = found if ok else scratch / backbone / f"{chips.name}_identity"
        if not ok:
            ok2, why2 = _identity_cache_ok(target, chips, split_dir, backbone, norm, prec, ids)
            action = "reuse" if ok2 else f"compute ({found.name}: {why}; {target.name}: {why2})"
        else:
            action = "reuse"
        desc = {"input": "token", "backbone": backbone, "cache_dir": str(target), "cache": action}
        if dry_run:
            return {"kind": "tokens", "describe": desc}
        if action != "reuse":
            target.mkdir(parents=True, exist_ok=True)
            free = shutil.disk_usage(target).free / 1e9
            need = float(arm.get("cache_gb", 0))
            if free < need:
                raise SystemExit(f"{backbone}: {free:.0f} GB free under {target}, about {need:.0f} GB needed")
            _say(f"{backbone}: encoding every chip once into {target} ({free:.0f} GB free, about {need:.0f} GB)")
            generate_embeddings(backbone, chips, target, normalisation=norm, variants=[IDENTITY],
                                batch_size=encode_batch_size(core, mach, machine),
                                num_workers=mach["encode_num_workers"], precision=prec, split_dir=split_dir)
        rec = json.loads((target / "cache.json").read_text())
        desc |= {"channel_list": rec["channel_list"], "feature_size": rec["feature_size"],
                 "encoder_layers": rec["encoder_layers"], "encode_seconds": rec.get("encode_seconds")}
        return {"kind": "tokens", "read": TokenReader(target, len(rec["channel_list"]), labels),
                "channel_list": list(rec["channel_list"]), "describe": desc}
    if arm["input"] == "raster":
        if spec.computed:
            from gfm4agri.pipeline.raster_cache import build_raster_cache, resolve_raster_cache

            d = resolve_raster_cache(cache_root, scratch, backbone, chips, split_dir)
            desc = {"input": "raster", "backbone": backbone, "dir": str(d.cache_dir), "cache": d.action}
            if dry_run:
                return {"kind": "dense", "describe": desc | {"reason": d.reason}}
            if d.action == "stop":
                raise SystemExit(f"{d.cache_dir} does not match the run; pass --scratch")
            if d.action == "compute":
                _say(f"{backbone} raster: encoding into {d.cache_dir} ({d.reason})")
                build_raster_cache(backbone, chips, split_dir, d.cache_dir,
                                   batch=encode_batch_size(core, mach, machine))
            rdir = Path(d.cache_dir)
            side = json.loads((rdir / f"{spec.representation}.json").read_text())
        else:
            rdir = chips
            side = json.loads((chips / f"{spec.representation}.json").read_text())
            desc = {"input": "raster", "backbone": backbone, "dir": str(chips), "cache": "chip set"}
            if dry_run:
                return {"kind": "dense", "describe": desc}
        c = len(side["normalisation"]["means"])
        return {"kind": "dense", "read": RasterReader(rdir, side["file_suffix"], labels), "channel_list": [c],
                "describe": desc | {"channels": c, "suffix": side["file_suffix"]}}
    man = load_manifest(chips)
    nb, nm = len(man["imagery"]["band_names"]), int(man["imagery"]["n_months"])
    n_s1 = len(json.loads((chips / "s1_rtc.json").read_text())["normalisation"]["means"])
    c = (nb + n_s1) * nm
    desc = {"input": "stack", "backbone": backbone, "dir": str(chips), "cache": "chip set", "channels": c,
            "layout": f"month-major, {nm} months x ({nb} S2 + {n_s1} S1) bands, raw values"}
    if dry_run:
        return {"kind": "dense", "describe": desc}
    return {"kind": "dense", "read": StackReader(chips / "chips", nb, nm, labels), "channel_list": [c],
            "describe": desc}


# ---------------------------------------------------------------------------------------------------- features

def wanted_parcels(chips: Path, split_dir: Path, ids: dict) -> dict:
    """The parcels of each split's chips, from ``chip_parcels.parquet``; training less those the buffer withholds."""
    import pandas as pd

    table = pd.read_parquet(chips / "chip_parcels.parquet", columns=["chip_id", "parcel_id"])
    out = {}
    for s in SPLITS:
        p = np.unique(table.loc[table["chip_id"].isin(set(ids[s])), "parcel_id"].to_numpy(np.int64))
        if s == "train":
            p = np.setdiff1d(p, np.load(split_dir / "buffer_parcels.npy"))
        out[s] = p
    return out


def features_for(arm_name: str, arm: dict, feat_dir: Path, chips: Path, split_dir: Path, ids: dict, wanted: dict,
                 cache_root: Path, scratch: Path, mach: dict, machine: str) -> tuple[dict, dict]:
    """The pooled vectors of every split (written once, then read), and their record."""
    import pooling

    meta_f = feat_dir / "meta.json"
    if meta_f.exists():
        meta = json.loads(meta_f.read_text())
        return {s: pooling.load_split(feat_dir / s) for s in SPLITS}, meta
    src = source_for(arm, chips, split_dir, ids, cache_root, scratch, mach, machine)
    channels = int(sum(src["channel_list"]))
    feats = {}
    for s in SPLITS:
        _say(f"{arm_name}: pooling {len(wanted[s])} {s} parcels over {len(ids[s])} chips ({channels} features)")
        d = pooling.pool_split(ids[s], src["read"], src["kind"], wanted[s], channels,
                               workers=int(mach["num_workers"]), log=_say)
        nan_rows = int(np.isnan(d["X"]).all(1).sum())
        _say(f"{arm_name}: {s}: {len(d['ids'])} parcels with labelled pixels, {nan_rows} without any finite value")
        pooling.save_split(feat_dir / s, d)
        feats[s] = d
    meta = {"arm": arm_name, "created": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
            "source": src["describe"], "kind": src["kind"], "channel_list": src["channel_list"],
            "n_parcels": {s: int(len(feats[s]["ids"])) for s in SPLITS},
            "pooling": pooling.__doc__.split("\n\n")[0], "git_commit": _git("rev-parse", "HEAD")}
    meta_f.write_text(json.dumps(meta, indent=2, default=str))
    return feats, meta


# ---------------------------------------------------------------------------------------------------------- run

def summarise(out_root: Path):
    import pandas as pd

    rows = []
    for f in sorted(out_root.glob("*/P*_draw*_seed*/results.json")):
        r = json.loads(f.read_text())
        m = r["parcel_metrics"]
        rows.append({"arm": r["run"], "pct": r["label_budget"]["pct"], "draw": r["label_budget"]["draw_seed"],
                     "seed": r["seed"], "best_epoch": r["best_epoch"], "best_val_loss": r["best_val_loss"],
                     "best_val_macro_f1": r["best_val_macro_f1"], "parcel_macro_f1": m["macro_f1"],
                     "parcel_accuracy": m["accuracy"], "parcel_kappa": m["kappa"],
                     "n_train": r["n_parcels"]["train_drawn"], "n_test": r["n_parcels"]["test"],
                     "params": r["params"], "fit_s": r["fit_seconds"],
                     "git_commit": r["provenance"]["git_commit"]})
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["arm", "pct", "seed"], ascending=[True, False, True])
    out_root.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_root / "summary.csv", index=False)
    return df


def run(args) -> None:
    from gfm4agri.benchmark.segmentation_data import draw_support, load_manifest, manifest_sha256, split_list

    spec = Path(args.experiment).resolve()
    exp, arms = load(spec)
    if args.arms:
        unknown = set(args.arms) - set(arms)
        if unknown:
            raise SystemExit(f"arms {sorted(unknown)} are not in the spec")
        arms = {a: arms[a] for a in args.arms}
    chips = Path(args.chips) if Path(args.chips).is_absolute() else Path.cwd() / args.chips
    split_dir = resolve_split(chips, args.split)
    mach = load_machine(args.machine)
    out_root = REPO / "results" / exp["name"] / chips.name
    if args.summarise:
        df = summarise(out_root)
        _say(f"summary of {len(df)} cells -> {out_root / 'summary.csv'}")
        return
    cache_root = Path(args.cache_root or mach["cache_root"])
    cache_root = cache_root if cache_root.is_absolute() else REPO / cache_root
    scratch = Path(args.scratch) if args.scratch else cache_root
    man = load_manifest(chips)
    class_names = [c["name"] for c in man["classes"]]
    ids = {s: split_list(chips, s, split_dir).read_text().split() for s in SPLITS}
    # the chip-set check: every chip of the split has its labels on disk
    missing = [c for s in SPLITS for c in ids[s]
               if not (chips / "chips" / f"{c}.mask.tif").exists() or not (chips / "chips" / f"{c}.parcels.tif").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} chips of the split have no labels in {chips / 'chips'}, e.g. {missing[:3]}")
    wanted = wanted_parcels(chips, split_dir, ids)
    prov = {"experiment": exp["name"], "experiment_file": repo_relative(spec), "workflow": "parcel",
            "entry": repo_relative(Path(sys.argv[0]).resolve()), "chip_set": repo_relative(chips),
            "split": split_dir.name, "git_commit": _git("rev-parse", "HEAD"),
            "git_dirty": bool(_git("status", "--porcelain")), "machine": args.machine, "host": socket.gethostname()}
    _say(f"{exp['name']} on {chips.name} ({split_dir.name}): chips train/val/test {[len(ids[s]) for s in SPLITS]}, "
         f"parcels {[len(wanted[s]) for s in SPLITS]}; arms {list(arms)}, budgets {exp['budgets_pct']}, seeds "
         f"{exp['seeds']}, {exp['epochs']} epochs, commit {prov['git_commit'][:8]}"
         + (" (dirty tree)" if prov["git_dirty"] else ""))

    import head as parcel_head

    for arm_name, arm in arms.items():
        feat_dir = out_root / arm_name / "features"
        cells = [(p, int(d), int(s)) for p in exp["budgets_pct"] for d in exp["draws"] for s in exp["seeds"]]
        todo = [c for c in cells if not ((out_root / arm_name / f"P{c[0]:g}_draw{c[1]}_seed{c[2]}" / "results.json")
                                         .exists() and (out_root / arm_name / f"P{c[0]:g}_draw{c[1]}_seed{c[2]}"
                                                        / PREDICTIONS).exists())]
        if args.dry_run:
            if (feat_dir / "meta.json").exists():
                where = f"features on disk ({feat_dir})"
            else:
                where = json.dumps(source_for(arm, chips, split_dir, ids, cache_root, scratch, mach, args.machine,
                                              dry_run=True)["describe"])
            _say(f"{arm_name} ({arm['kshot_arm']}, {arm['input']}): {where}")
            for c in cells:
                tag = f"P{c[0]:g}_draw{c[1]}_seed{c[2]}"
                _say(f"  {tag}: {'fit' if c in todo else 'done'}")
            continue
        if not todo:
            _say(f"{arm_name}: every cell done")
            continue
        feats, meta = features_for(arm_name, arm, feat_dir, chips, split_dir, ids, wanted, cache_root, scratch,
                                   mach, args.machine)
        for pct, draw, seed in todo:
            cell = out_root / arm_name / f"P{pct:g}_draw{draw}_seed{seed}"
            cell.mkdir(parents=True, exist_ok=True)
            keep, support = draw_support(chips, pct, draw, split_dir=split_dir)
            cfg = {"head": exp["head"], "optim": exp["optim"], "epochs": int(exp["epochs"])}
            _say(f"{arm_name} {cell.name}: fit")
            rec = parcel_head.fit_cell(feats, keep, meta["channel_list"], class_names, cfg, seed=seed,
                                       device=args.device, log=_say)
            pred = rec.pop("_pred")
            np.savez(cell / PREDICTIONS, **pred)
            res = {"run": arm_name, "workflow": "parcel classification on mean-pooled frozen features",
                   "created": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"), "config": cfg,
                   "kshot_arm": arm["kshot_arm"], "input": meta["source"],
                   "country": man.get("country"), "year": man.get("year"),
                   "chip_manifest_sha256": manifest_sha256(chips), "split": split_dir.name,
                   "label_budget": {"mode": "pct", "pct": pct, "draw_seed": draw}, "seed": seed,
                   "support": support, "class_names": class_names, "checkpoint_rule": "lowest validation loss",
                   **rec, "provenance": prov | {"arm_file": arm["_file"],
                                                "kshot_arm_file": repo_relative(Path(arm["_kshot"]["_file"]))}}
            (cell / "results.json").write_text(json.dumps(res, indent=2, default=str))
        df = summarise(out_root)
        _say(f"summary of {len(df)} cells -> {out_root / 'summary.csv'}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("-e", "--experiment", required=True)
    p.add_argument("--chips", required=True)
    p.add_argument("--split", default=None)
    p.add_argument("--arms", nargs="+", default=None)
    p.add_argument("--machine", default="hub")
    p.add_argument("--cache-root", default=None)
    p.add_argument("--scratch", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--summarise", action="store_true")
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
