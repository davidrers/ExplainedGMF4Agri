"""Entry script: the crop-only K-shot pipeline with the segmentation head replaced by a parcel classification head.

The command line is that of ``scripts/run_kshot.py``, so ``scripts/cluster/submit.sh`` runs this file as one Slurm job
per arm (it passes ``--arms``, ``--machine cluster`` and ``--scratch``):

    poetry run python experiments/2026-12-10_parcel_head_on_decoder/run.py \\
        -e experiments/2026-12-10_parcel_head_on_decoder/experiment.yaml --chips data/eurocrops_chips/EE_2021_rev_mini [--dry-run]
    ... --summarise                      # summary.csv from the finished cells

The arms are the crop-only arms of ``configs/arms/`` as they are: their route, data, optimiser, precision and batch.
A token-grid arm (``route: cache``) reuses or computes its feature cache exactly as the core runner does (all eight
D4 variants of the training chips); the U-Net baseline (``route: end_to_end``) is trained from the chip set.
``parcel_task.py`` holds the model, the head and the data. A cell (``P<k>_draw<d>_seed<s>/``) with ``results.json``
and ``predictions_test.npz`` is skipped; a cell that fails in a DataLoader worker's shared memory (seen when another
job ends on the same node) is cleared and fitted again, up to twice.
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import json
import shutil
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / "pyproject.toml").exists())
sys.path[:0] = [str(HERE), str(REPO / "src")]

from gfm4agri.pipeline.config import (CONFIGS, arm_dirs, compose, encode_batch_size, load_arm,  # noqa: E402
                                      load_experiment, load_machine, plan_cells, repo_relative, resolve_split)

SPLITS = ("train", "val", "test")
PREDICTIONS = "predictions_test.npz"
ROUTES = ("cache", "end_to_end")
RETRIES = 2


def _say(msg: str) -> None:
    print(f"[parcel-dec {dt.datetime.now():%m-%d %H:%M:%S}] {msg}", flush=True)


def _git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True).stdout.strip()


# ------------------------------------------------------------------------------------------------------ parcels

def split_ids(chips: Path, split_dir: Path) -> dict[str, list[str]]:
    from gfm4agri.benchmark.segmentation_data import split_list

    return {s: split_list(chips, s, split_dir).read_text().split() for s in SPLITS}


def eval_parcels(chips: Path, ids: dict) -> dict[str, np.ndarray]:
    """The parcels of the validation and test chips (``chip_parcels.parquet``), sorted."""
    import pandas as pd

    table = pd.read_parquet(chips / "chip_parcels.parquet", columns=["chip_id", "parcel_id"])
    return {s: np.unique(table.loc[table["chip_id"].isin(set(ids[s])), "parcel_id"].to_numpy(np.int64))
            for s in ("val", "test")}


def _chip_counts(labels: Path, cid: str) -> tuple[np.ndarray, np.ndarray]:
    import rasterio

    with rasterio.open(labels / f"{cid}.mask.tif") as m, rasterio.open(labels / f"{cid}.parcels.tif") as p:
        mask, par = m.read(1), p.read(1).astype(np.int64)
    sel = (mask >= 0) & (par > 0)
    return np.unique(par[sel], return_counts=True)


def train_pixel_totals(chips: Path, split_dir: Path, ids: dict, workers: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Labelled pixels of every training parcel over all training chips, read from the rasters themselves (so the
    weight of a piece is exactly its share of what the pooling sees), less the parcels the buffer withholds."""
    labels = chips / "chips"
    with ThreadPoolExecutor(max_workers=workers) as ex:
        parts = list(ex.map(lambda c: _chip_counts(labels, c), ids["train"]))
    pid = np.concatenate([p[0] for p in parts])
    cnt = np.concatenate([p[1] for p in parts])
    uniq, inv = np.unique(pid, return_inverse=True)
    tot = np.bincount(inv, weights=cnt).astype(np.int64)
    keep = ~np.isin(uniq, np.load(split_dir / "buffer_parcels.npy"))
    return uniq[keep], tot[keep]


# ------------------------------------------------------------------------------------------------------ one cell

def _history(cell: Path) -> list[dict]:
    import pandas as pd

    logs = sorted(cell.glob("logs/version_*/metrics.csv"))
    if not logs:
        return []
    m = pd.read_csv(logs[-1])
    rows = {}
    for _, r in m.iterrows():
        e = int(r["epoch"]) + 1
        row = rows.setdefault(e, {"epoch": e})
        for k_csv, k in (("train/loss", "train_loss"), ("train/pieces", "train_pieces"), ("val/loss", "val_loss"),
                         ("val/F1_Score", "val_macro_f1"), ("val/parcels", "val_parcels")):
            if k_csv in r and pd.notna(r[k_csv]):
                row[k] = float(r[k_csv])
    return [rows[e] for e in sorted(rows) if len(rows[e]) > 1]     # the test pass logs a row of its own


def _params(module) -> dict:
    def n(mod, trainable=True):
        return int(sum(p.numel() for p in mod.parameters() if (p.requires_grad or not trainable)))
    return {"decoder_trainable": n(module.net), "head_trainable": n(module.head),
            "trainable_total": n(module), "decoder_total": n(module.net, trainable=False)}


def fit_cell(arm: dict, cfg: dict, cell, *, chips: Path, split_dir: Path, cache_dir: Path | None, totals,
             evals: dict, head_cfg: dict, num_workers: int, out: Path) -> dict:
    import lightning.pytorch as pl
    import torch

    import parcel_task as pt
    from gfm4agri.benchmark.parcel_metrics import score_parcels
    from gfm4agri.benchmark.segmentation_data import EuroCropsSegDataModule, draw_support

    pl.seed_everything(cfg["seed"], workers=True)
    m, t, d = cfg["model"], cfg["trainer"], cfg["data"]
    keep, support = draw_support(chips, cell.pct, cell.draw, split_dir=split_dir)
    effective = d["batch_size"] * t.get("accumulate_grad_batches", 1)
    extra = {}
    if arm["route"] == "cache":
        # As the core's fit_cached: the whole effective batch in one step, no accumulation.
        dm = pt.ParcelCachedDataModule(chips, cache_dir, batch_size=effective, num_workers=num_workers,
                                       keep_parcel_ids=keep, split_dir=split_dir)
        dm.setup("fit")
        if dm.cache["backbone"] != m["backbone"]:
            raise ValueError(f"cache {cache_dir} holds {dm.cache['backbone']}, the arm wants {m['backbone']}")
        probe = EuroCropsSegDataModule(chips, m["backbone"], normalisation=d["normalisation"], batch_size=1,
                                       num_workers=0, augment=False, split_dir=split_dir)
        net = pt.build_token_features(m["backbone"], class_names=dm.class_names, bands=probe.bands,
                                      n_timesteps=probe.n_timesteps, channel_list=dm.cache["channel_list"],
                                      ignore_index=dm.ignore_index, head_dropout=m["head_dropout"])
        accumulate = 1
        extra["feature_cache"] = {k: dm.cache.get(k) for k in ("cache_point", "encoder_layers", "channel_list",
                                                               "feature_size", "train_variants", "eval_variant")}
        extra["feature_cache"] |= {"dir": str(cache_dir), "train_variants_drawn": dm.train_variants}
    else:
        dm = pt.ParcelSegDataModule(chips, m["backbone"], normalisation=d["normalisation"],
                                    batch_size=d["batch_size"], num_workers=num_workers, augment=d["augment"],
                                    keep_parcel_ids=keep, split_dir=split_dir)
        dm.setup("fit")
        net = pt.build_unet_features(m["backbone"], class_names=dm.class_names, bands=dm.bands,
                                     n_timesteps=dm.n_timesteps, ignore_index=dm.manifest["ignore_index"],
                                     lr=m["lr"], weight_decay=m["weight_decay"], head_dropout=m["head_dropout"],
                                     loss=m["loss"])
        accumulate = t.get("accumulate_grad_batches", 1)
    task = pt.ParcelTask(net, dm.class_names, lr=m["lr"], weight_decay=m["weight_decay"],
                         hidden=head_cfg["hidden"], dropout=head_cfg["dropout"], train_ids=totals[0],
                         train_pixels=totals[1], eval_ids=evals)
    params = _params(task)
    _say(f"  train chips {len(dm.train_dataset)}, val chips {len(dm.val_dataset)}, drawn parcels {len(keep)}; "
         f"trainable {params['trainable_total']:,} (decoder {params['decoder_trainable']:,}, "
         f"head {params['head_trainable']:,}); decoder output {net.out_channels} channels")
    ckpt = pl.callbacks.ModelCheckpoint(dirpath=out / "checkpoints", monitor="val/loss", mode="min",
                                        filename="best-loss", save_weights_only=True)
    trainer = pl.Trainer(accelerator="auto", devices=1, precision=t["precision"], max_epochs=t["max_epochs"],
                         log_every_n_steps=t["log_every_n_steps"], accumulate_grad_batches=accumulate,
                         callbacks=[ckpt], logger=pl.loggers.CSVLogger(out, name="logs"), default_root_dir=out,
                         deterministic="warn", enable_progress_bar=False, num_sanity_val_steps=0)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    trainer.fit(task, datamodule=dm)
    fit_s = time.time() - t0
    trainer.test(task, datamodule=dm, ckpt_path=ckpt.best_model_path)
    peak = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    pred = task.test_result
    metrics = score_parcels(pred["prob"].astype(np.float32), pred["ref"], dm.class_names)
    metrics["rule"] = pt.RULE
    hist = _history(out)
    scored = [h for h in hist if "val_loss" in h]
    best = min(scored, key=lambda h: h["val_loss"]) if scored else {}
    return {"pred": pred, "rec": {
        "class_names": dm.class_names, "label_budget": {"mode": "pct", "pct": cell.pct, "draw_seed": cell.draw,
                                                         "support": support},
        "chips": {"train": len(dm.train_dataset), "val": len(dm.val_dataset), "test": len(dm.test_dataset)},
        "n_parcels": {"train_drawn": int(len(keep)), "val": int(len(evals["val"])), "test": int(len(pred["ref"]))},
        "effective_batch": effective, "accumulate_grad_batches": accumulate, "params": params,
        "best_checkpoint": ckpt.best_model_path, "best_epoch": best.get("epoch"),
        "best_val_loss": best.get("val_loss"), "best_val_macro_f1": best.get("val_macro_f1"),
        "history": hist, "fit_seconds": round(fit_s, 1), "peak_gpu_gb": round(peak, 2),
        "parcel_metrics": metrics, **extra}}


# ------------------------------------------------------------------------------------------------------ run

def summarise(out_root: Path):
    import pandas as pd

    rows = []
    for f in sorted(out_root.glob("*/P*_draw*_seed*/results.json")):
        r = json.loads(f.read_text())
        pm = r["parcel_metrics"]
        rows.append({"arm": r["run"], "pct": r["label_budget"]["pct"], "draw": r["label_budget"]["draw_seed"],
                     "seed": r["seed"], "best_epoch": r["best_epoch"], "best_val_loss": r["best_val_loss"],
                     "best_val_macro_f1": r["best_val_macro_f1"], "parcel_macro_f1": pm["macro_f1"],
                     "parcel_accuracy": pm["accuracy"], "parcel_kappa": pm["kappa"],
                     "n_train": r["n_parcels"]["train_drawn"], "n_test": r["n_parcels"]["test"],
                     "trainable": r["params"]["trainable_total"], "fit_h": round(r["fit_seconds"] / 3600, 3),
                     "attempt": r.get("attempt"), "git_commit": r["provenance"]["git_commit"]})
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(["arm", "pct", "seed"], ascending=[True, False, True])
    out_root.mkdir(parents=True, exist_ok=True)
    tmp = out_root / f"summary.csv.{__import__('os').getpid()}"     # jobs of other arms write at once
    df.to_csv(tmp, index=False)
    tmp.replace(out_root / "summary.csv")
    return df


def _shared_memory_failure(e: BaseException) -> bool:
    text = f"{type(e).__name__}: {e}"
    return isinstance(e, RuntimeError) and ("shared memory" in text or "DataLoader worker" in text)


def run(args) -> None:
    from gfm4agri.benchmark.segmentation_data import load_manifest, manifest_sha256
    from gfm4agri.pipeline.runner import check_chipset

    spec = Path(args.experiment).resolve()
    exp = load_experiment(spec)
    if exp.get("workflow") != "parcel_decoder":
        raise SystemExit(f"{spec}: not a parcel-head-on-decoder spec (workflow: {exp.get('workflow')!r})")
    chips = Path(args.chips) if Path(args.chips).is_absolute() else Path.cwd() / args.chips
    split_dir = resolve_split(chips, args.split)
    out_root = REPO / "results" / exp["name"] / chips.name
    if args.summarise:
        df = summarise(out_root)
        _say(f"summary of {len(df)} cells -> {out_root / 'summary.csv'}")
        return
    mach = load_machine(args.machine)
    cells = plan_cells(exp, args.arms)
    search = arm_dirs(spec, CONFIGS)
    arms = {a: load_arm(a, CONFIGS, search) for a in dict.fromkeys(c.arm for c in cells)}
    bad = [a for a, c in arms.items() if c["route"] not in ROUTES]
    if bad:
        raise SystemExit(f"arms {bad}: route must be one of {ROUTES} (the 10 m arms ran in the earlier experiment)")
    problems = check_chipset(chips, split_dir, arms)
    if problems:
        raise SystemExit("chip set check failed:\n  " + "\n  ".join(problems))
    cache_root = Path(args.cache_root or mach["cache_root"])
    cache_root = cache_root if cache_root.is_absolute() else REPO / cache_root
    scratch = Path(args.scratch) if args.scratch else cache_root
    ids = split_ids(chips, split_dir)
    man = load_manifest(chips)
    prov = {"experiment": exp["name"], "experiment_file": repo_relative(spec), "workflow": "parcel_decoder",
            "entry": repo_relative(Path(sys.argv[0]).resolve()), "chip_set": repo_relative(chips),
            "split": split_dir.name, "git_commit": _git("rev-parse", "HEAD"),
            "git_dirty": bool(_git("status", "--porcelain")), "machine": args.machine, "host": socket.gethostname()}
    scratch.mkdir(parents=True, exist_ok=True)
    _say(f"{exp['name']} on {chips.name} ({split_dir.name}): chips train/val/test {[len(ids[s]) for s in SPLITS]}; "
         f"{len(cells)} cells; {shutil.disk_usage(scratch).free / 1e9:.0f} GB free under {scratch}; "
         f"commit {prov['git_commit'][:8]}" + (" (dirty tree)" if prov["git_dirty"] else ""))

    totals = evals = None
    for arm_name, arm in arms.items():
        mine = [c for c in cells if c.arm == arm_name]
        done = lambda c: all((out_root / arm_name / c.tag / f).exists() for f in ("results.json", PREDICTIONS))  # noqa: E731
        todo = [c for c in mine if not done(c)]
        backbone = arm["model"]["backbone"]
        decision = None
        if arm["route"] == "cache":
            from gfm4agri.pipeline.cache import resolve_cache

            decision = resolve_cache(cache_root, scratch, backbone, chips, split_dir, arm["data"]["normalisation"],
                                     arm["trainer"]["precision"])
            _say(f"{arm_name}: cache {decision.action} {decision.cache_dir} ({decision.reason})"
                 + "".join(f"\n    {m}" for m in decision.mismatches))
            if decision.action == "stop" and todo:
                raise SystemExit(f"{arm_name}: {decision.cache_dir} does not match the run; pass --scratch")
        _say(f"{arm_name} ({arm['route']}): {len(mine) - len(todo)} of {len(mine)} cells finished")
        if args.dry_run:
            for c in mine:
                _say(f"  {c.tag}: {'done' if done(c) else 'fit'}")
            continue
        if not todo:
            continue
        if decision is not None and decision.action == "compute":
            from gfm4agri.benchmark.cached import generate_embeddings

            _say(f"{arm_name}: encoding into {decision.cache_dir}")
            generate_embeddings(backbone, chips, decision.cache_dir, normalisation=arm["data"]["normalisation"],
                                batch_size=encode_batch_size(arm, mach, args.machine),
                                num_workers=mach["encode_num_workers"], precision=arm["trainer"]["precision"],
                                split_dir=split_dir)
            gc.collect()
        if totals is None:
            totals = train_pixel_totals(chips, split_dir, ids, workers=int(mach["num_workers"]))
            evals = eval_parcels(chips, ids)
            _say(f"training parcels with labelled pixels {len(totals[0])}; validation {len(evals['val'])}, "
                 f"test {len(evals['test'])} parcels listed")
        for c in todo:
            cell = out_root / arm_name / c.tag
            cfg = compose(arm_name, arm, exp, mach, chips, split_dir, c, out_root)
            cfg["head"] = dict(exp["head"])
            for attempt in range(1, RETRIES + 2):
                if cell.exists():
                    shutil.rmtree(cell)          # a refit starts from an empty cell: no stale checkpoint or log
                cell.mkdir(parents=True)
                _say(f"{arm_name} {c.tag}: fit (attempt {attempt})")
                try:
                    res = fit_cell(arm, cfg, c, chips=chips, split_dir=split_dir,
                                   cache_dir=decision.cache_dir if decision else None, totals=totals, evals=evals,
                                   head_cfg=exp["head"], num_workers=int(mach["num_workers"]), out=cell)
                    break
                except Exception as e:  # noqa: BLE001
                    if attempt <= RETRIES and _shared_memory_failure(e):
                        _say(f"{arm_name} {c.tag}: {type(e).__name__} in a DataLoader worker ({e}); fitting again")
                        gc.collect()
                        continue
                    raise
            np.savez(cell / PREDICTIONS, **res["pred"])
            rec = {"run": arm_name, "workflow": "crop-only model, segmentation head replaced by a parcel "
                                                "classification head", "created":
                   dt.datetime.now(dt.UTC).isoformat(timespec="seconds"), "config": cfg, "route": arm["route"],
                   "backbone": backbone, "frozen_encoder": arm["route"] == "cache",
                   "country": man.get("country"), "year": man.get("year"),
                   "chip_manifest_sha256": manifest_sha256(chips), "split": split_dir.name, "seed": c.seed,
                   "checkpoint_rule": "lowest validation loss per parcel", "attempt": attempt, **res["rec"],
                   "provenance": prov | {"arm_file": repo_relative(Path(arm["_file"]))}}
            (cell / "results.json").write_text(json.dumps(rec, indent=2, default=str))
            pm = res["rec"]["parcel_metrics"]
            _say(f"{arm_name} {c.tag}: best epoch {rec['best_epoch']}, test parcel Macro-F1 {pm['macro_f1']:.3f} "
                 f"over {pm['n_parcels']} parcels")
            gc.collect()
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
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--summarise", action="store_true")
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
