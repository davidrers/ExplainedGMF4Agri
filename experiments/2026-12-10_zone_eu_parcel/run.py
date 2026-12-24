"""Entry script of the first paper runs: 9 zone models and one EU model, decoder + parcel classification network.

The command line is that of ``scripts/run_kshot.py``, so ``scripts/cluster/submit.sh`` runs this file as one Slurm job
per entry of its arm list (it passes ``--arms``, ``--machine cluster`` and ``--scratch``). An entry is an arm, for
all pools, or ``<arm>@<pool>[,<pool>...]`` for some (pools are the zones 11 .. 24 and ``EU``):

    poetry run python experiments/2026-12-10_zone_eu_parcel/run.py \\
        -e experiments/2026-12-10_zone_eu_parcel/experiment.yaml --chips data/eurocrops_chips/EU_2021_zones9_mini [--dry-run]
    bash scripts/cluster/submit.sh experiments/2026-12-10_zone_eu_parcel/experiment.yaml EU_2021_zones9 \\
        terramind_v1_large_s2s1@EU terramind_v1_large_s2s1@21 ...
    ... --summarise                      # summary.csv from the finished cells

What a job does, per arm route:

* **cache** (TerraMind, THOR, Prithvi): encodes, with the core's ``generate_embeddings``, the job's chips into its
  scratch: every training chip of every fit of the job in the eight D4 variants, the validation and test chips in the
  identity. Then, per fit, the 12-10 network (``parcel_task.py``: the crop-only neck and 12.9 M UNet decoder, parcel
  pooling, the parcel MLP) is trained on the cached features of the fit's training chips.
* **end_to_end** (the U-Net baseline): the same network on the ResNet-18 U-Net, trained from the chip set.
* **raster** (TESSERA v2): each chip encoded once and pooled per parcel into ``<arm>/features/`` (``tessera_head.py``),
  then the parcel-mean MLP per fit.

On the cluster (or with ``--stage``) a cache or end-to-end job first copies the inputs, masks and parcel rasters of its
chips to the node's scratch and reads them from there: the encoder reads each training chip in eight variants, and the
U-Net reads every test chip twice per fit, which would otherwise come from the shared home storage (about 12 MB per
chip). The copies are byte for byte, so nothing in a result changes.

Every fit (``<arm>/<pool>/k<k>_draw<d>/``) trains on the parcels ``draw.py`` drew for its pool, budget and draw, for
``updates`` optimiser steps whatever the budget, with no validation label entering the fit: the last state is scored,
and the state of lowest validation loss over the pool's validation parcels (checked every ``val_every`` steps) is
scored beside it as the check of decision 14. A zone model is tested on its zone's test chips, the EU model on each
zone's test chips in turn, each zone's parcels pooled over that zone's chips only, so the two models are scored on the
same parcels with the same pixels. The cell keeps ``results.json``, ``predictions.npz`` (zone, parcel, reference, both
rules' probabilities, pixels) and the last trainable state in float16 (``last_state.pt``); the validation-chosen
checkpoint lives in the scratch and is deleted once scored.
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
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / "pyproject.toml").exists())
sys.path[:0] = [str(HERE), str(REPO / "src")]

import draw as dr  # noqa: E402
from gfm4agri.pipeline.config import (CONFIGS, arm_dirs, encode_batch_size, load_arm, load_experiment,  # noqa: E402
                                      load_machine, repo_relative, resolve_split)

ROUTES = ("cache", "end_to_end", "raster", "stack")


def load_arm_any(name: str, search: list[Path]) -> dict:
    """An arm file: the core's ``load_arm`` for a backbone of the registry; a ``stack`` arm (the raw-band baseline,
    which has no backbone) is read as it stands."""
    import yaml

    path = next((d / f"{name}.yaml" for d in search if (d / f"{name}.yaml").exists()), None)
    if path is not None:
        raw = yaml.safe_load(path.read_text())
        if raw.get("route") == "stack":
            return raw | {"_file": str(path)}
    return load_arm(name, CONFIGS, search)


def chipset_view(arms: dict) -> dict:
    """The arms as the core's chip-set check sees them: a stack arm by the arm whose chip files it reads."""
    return {a: ({"model": {"backbone": arm["reads"]}} if arm["route"] == "stack" else arm) for a, arm in arms.items()}
ATTEMPTS = 3
#: DataLoader failures that come from outside the fit: on the cluster a job's end clears the node's /dev/shm, which
#: holds the batches the other jobs' loader workers hand over (four jobs of the first grid failed so, 11-12 Dec 2026)
TRANSIENT = ("shared memory file", "DataLoader worker", "unexpectedly")


def failure(e: BaseException) -> str:
    """First and last line of an error: a worker's error is a whole traceback whose last line names the cause."""
    lines = str(e).strip().splitlines() or [type(e).__name__]
    return " ... ".join(line.strip()[:240] for line in dict.fromkeys((lines[0], lines[-1])))


def transient(e: BaseException) -> bool:
    """Whether ``e`` (or an exception it was raised from) is a loader failure worth a fresh attempt at the fit."""
    while e is not None:
        if isinstance(e, RuntimeError) and any(s in str(e) for s in TRANSIENT):
            return True
        e = e.__cause__ or e.__context__
    return False
STAGED = ("_merged.tif", "_s1rtc.tif", ".mask.tif", ".parcels.tif")


def _fast_filter() -> None:
    import parcel_task as pt

    pt.fast_split_filter()
PRED = "predictions.npz"
LISTS = {"train": "training", "val": "validation", "test": "test"}
#: Cache bytes per chip and variant (crop-only caches of EE_2021: 0.8 TB and 1.3 TB over 7,402 chips x 8 variants).
CACHE_GB_PER_CHIP = {"terramind_v1_large_s2s1": 0.0135, "thor_v1_large_s2s1": 0.0135, "prithvi_eo_v2_600_tl": 0.022}


def _say(msg: str) -> None:
    print(f"[zone-eu {dt.datetime.now():%m-%d %H:%M:%S}] {msg}", flush=True)


def _git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True).stdout.strip()


# ------------------------------------------------------------------------------------------------------ layout

class Layout:
    """The chip set's chips by split and zone, its parcel table and the draws."""

    def __init__(self, chips: Path, split_dir: Path) -> None:
        import pandas as pd

        self.chips, self.split_dir = chips, split_dir
        cells = pd.read_csv(split_dir / "chips.csv")
        self.cells = cells
        cp = pd.read_parquet(chips / "chip_parcels.parquet")
        self.cp = cp.merge(cells[["chip_id", "split", "zone"]], on="chip_id")
        self.draws = dr.load_draws(split_dir)
        self.draws_sha256 = dr.sha256(split_dir / "draws.parquet")
        self.class_names = [c["name"] for c in json.loads((chips / "manifest.json").read_text())["classes"]]
        self._train_cp = self.cp[self.cp.split == "train"]

    def chips_of(self, split: str, zone: int | None = None) -> list[str]:
        c = self.cells[self.cells.split == split]
        if zone is not None:
            c = c[c.zone == int(zone)]
        return sorted(c.chip_id)

    def val_chips(self, pool: str) -> list[str]:
        return self.chips_of("val", None if pool == "EU" else int(pool))

    def test_sets(self, pool: str) -> dict[int, list[str]]:
        zones = dr.ZONES if pool == "EU" else (int(pool),)
        return {z: self.chips_of("test", z) for z in zones}

    def train_chips(self, parcel_ids: np.ndarray) -> list[str]:
        t = self._train_cp
        return sorted(t.loc[t.parcel_id.isin(parcel_ids), "chip_id"].unique())

    def train_totals(self, parcel_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t = self._train_cp[self._train_cp.parcel_id.isin(parcel_ids)]
        tot = t.groupby("parcel_id").pixels.sum()
        return tot.index.to_numpy(np.int64), tot.to_numpy(np.int64)

    def parcels_in(self, chip_ids: list[str]) -> np.ndarray:
        return np.unique(self.cp.loc[self.cp.chip_id.isin(set(chip_ids)), "parcel_id"].to_numpy(np.int64))

    def drawn_summary(self, keep: np.ndarray) -> dict:
        t = self._train_cp[self._train_cp.parcel_id.isin(keep)]
        per = t.groupby("class_index").agg(parcels=("parcel_id", "nunique"), pixels=("pixels", "sum"))
        return {self.class_names[int(k)]: {"parcels": int(r.parcels), "ha": round(float(r.pixels) * 0.01, 2)}
                for k, r in per.iterrows()}


def stage(chips: Path, ids: list[str], dest: Path, workers: int = 16) -> Path:
    """Copy the chip set's metadata and the given chips' rasters (links followed) to ``dest``; return it."""
    from concurrent.futures import ThreadPoolExecutor

    (dest / "chips").mkdir(parents=True, exist_ok=True)
    for f in ("manifest.json", "s1_rtc.json", "chip_parcels.parquet"):
        shutil.copy2(chips / f, dest / f)

    def one(cid: str) -> None:
        for s in STAGED:
            d = dest / "chips" / f"{cid}{s}"
            if not d.exists():
                tmp = d.with_name(d.name + ".part")
                shutil.copyfile(chips / "chips" / f"{cid}{s}", tmp)
                tmp.replace(d)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, ids))
    return dest


def write_split(sdir: Path, lists: dict[str, list[str]], base: Path) -> Path:
    """A split directory the core datamodules read: the three chip lists, the base split's buffer and record."""
    sdir.mkdir(parents=True, exist_ok=True)
    for split, fname in LISTS.items():
        (sdir / f"{fname}_data.txt").write_text("\n".join(lists[split]) + "\n")
    shutil.copy2(base / "buffer_parcels.npy", sdir / "buffer_parcels.npy")
    shutil.copy2(base / "split.json", sdir / "split.json")
    return sdir


def parse_jobs(exp: dict, entries: list[str] | None) -> list[tuple[str, list[str]]]:
    pools = [str(p) for p in exp["pools"]]
    out = []
    for e in entries or exp["arms"]:
        arm, _, ps = e.partition("@")
        if arm not in exp["arms"]:
            raise SystemExit(f"arm {arm} is not in the experiment ({exp['arms']})")
        chosen = ps.replace("+", ",").split(",") if ps else pools   # "+" in job entries: sbatch's --export splits ","
        bad = sorted(set(chosen) - set(pools))
        if bad:
            raise SystemExit(f"pools {bad} are not in the experiment ({pools})")
        out.append((arm, chosen))
    return out


def fits_of(exp: dict, pools: list[str]) -> list[tuple[str, int, int]]:
    """A job's fits in the order they run: per pool, draw by draw, k ascending; with ``largest_k_first`` in the spec,
    the largest k of every draw first (k descending, then draw), so each job's first fit measures the costliest cell."""
    if exp.get("largest_k_first"):
        ks = sorted((int(k) for k in exp["budgets_k"]), reverse=True)
        return [(p, k, int(d)) for p in pools for k in ks for d in exp["draws"]]
    return [(p, int(k), int(d)) for p in pools for d in exp["draws"] for k in exp["budgets_k"]]


def tag(k: int, d: int) -> str:
    return f"k{k}_draw{d}"


# ------------------------------------------------------------------------------------------------------ scoring

def score_sets(prob: dict, refs: dict, class_names) -> dict:
    from gfm4agri.benchmark.parcel_metrics import score_parcels

    return {str(z): score_parcels(np.asarray(p, np.float32), refs[z], class_names) for z, p in prob.items()}


def fingerprint(ids: np.ndarray, npix: np.ndarray) -> str:
    """The test parcels of one zone and their pixels, as a short hash: equal for two fits scored on the same
    parcels with the same pixels (the paired check), without loading their predictions."""
    import hashlib

    return hashlib.sha256(np.asarray(ids, np.int64).tobytes() + np.asarray(npix, np.int64).tobytes()).hexdigest()[:16]


def _fingerprints_npz(path: Path) -> dict[str, str]:
    z = np.load(path)
    return {str(int(v)): fingerprint(z["parcel_id"][z["zone"] == v], z["npix"][z["zone"] == v])
            for v in np.unique(z["zone"])}


def save_predictions(path: Path, sets: dict, prob_last: dict, prob_val: dict) -> None:
    """One table over the test zones: zone, parcel, reference, both rules' probabilities, pixels."""
    zs = list(sets)
    cols = {"zone": np.concatenate([np.full(len(sets[z]["ids"]), z, np.int16) for z in zs]),
            "parcel_id": np.concatenate([sets[z]["ids"] for z in zs]).astype(np.int64),
            "ref": np.concatenate([sets[z]["ref"] for z in zs]).astype(np.int16),
            "npix": np.concatenate([sets[z]["npix"] for z in zs]).astype(np.int64),
            "prob_last": np.concatenate([prob_last[z] for z in zs]).astype(np.float16)}
    if prob_val:
        cols["prob_val"] = np.concatenate([prob_val[z] for z in zs]).astype(np.float16)
    np.savez(path, **cols)


# ------------------------------------------------------------------------------------------------------ decoder fit

def _history(cell: Path) -> list[dict]:
    import pandas as pd

    logs = sorted(cell.glob("logs/version_*/metrics.csv"))
    if not logs:
        return []
    m = pd.read_csv(logs[-1])
    out = []
    for _, r in m.iterrows():
        row = {"step": int(r["step"]), "epoch": int(r["epoch"])}
        for k_csv, k in (("train/loss", "train_loss"), ("val/loss", "val_loss"), ("val/F1_Score", "val_macro_f1")):
            if k_csv in r and pd.notna(r[k_csv]):
                row[k] = float(r[k_csv])
        if len(row) > 2:
            out.append(row)
    return out


def parcel_sampler(L, keep: np.ndarray, chip_order: list[str], *, batch_size: int, seed: int):
    """The parcels-first batches of a fit: its drawn parcels with training pixels, each with the positions in
    ``chip_order`` (the training dataset's chips) of every training chip holding a piece of it."""
    import parcel_task as pt

    ids, _ = L.train_totals(keep)
    pos = {c: i for i, c in enumerate(chip_order)}
    t = L._train_cp[L._train_cp.parcel_id.isin(ids)]
    missing = sorted(set(t.chip_id) - set(pos))
    if missing:
        raise ValueError(f"{len(missing)} training chips of drawn parcels are not in the dataset, e.g. {missing[:3]}")
    by = t.groupby("parcel_id").chip_id.apply(lambda s: np.array(sorted({pos[c] for c in s}), np.int64))
    return pt.ParcelBatchSampler(ids, [by[p] for p in ids], batch_size=batch_size, seed=seed)


def fit_decoder_cell(arm: dict, exp: dict, L: Layout, pool: str, k: int, d: int, *, root: Path,
                     cache_dir: Path | None, scratch: Path, out: Path, num_workers: int) -> dict:
    import lightning.pytorch as pl
    import torch

    import parcel_task as pt
    from gfm4agri.benchmark.segmentation_data import EuroCropsSegDataModule

    seed = int(d)
    pl.seed_everything(seed, workers=True)
    m, t, dcfg = arm["model"], arm["trainer"], arm["data"]
    keep = dr.drawn(L.draws, pool, k, d)
    train, val, tests = L.train_chips(keep), L.val_chips(pool), L.test_sets(pool)
    work = scratch / "cells" / arm["_name"] / pool / tag(k, d)
    if work.exists():
        shutil.rmtree(work)
    sdir = write_split(work / "split", {"train": train, "val": val, "test": next(iter(tests.values()))},
                       L.split_dir)
    effective = dcfg["batch_size"] * t.get("accumulate_grad_batches", 1)

    def datamodule(split_dir: Path, keep_ids):
        if arm["route"] == "cache":
            return pt.ParcelCachedDataModule(root, cache_dir, batch_size=effective, num_workers=num_workers,
                                             keep_parcel_ids=keep_ids, split_dir=split_dir)
        return pt.ParcelSegDataModule(root, m["backbone"], normalisation=dcfg["normalisation"],
                                      batch_size=dcfg["batch_size"], num_workers=num_workers,
                                      augment=dcfg["augment"], keep_parcel_ids=keep_ids, split_dir=split_dir)

    dm = datamodule(sdir, keep)
    dm.setup("fit")
    if arm["route"] == "cache":
        if dm.cache["backbone"] != m["backbone"]:
            raise ValueError(f"cache {cache_dir} holds {dm.cache['backbone']}, the arm wants {m['backbone']}")
        probe = EuroCropsSegDataModule(root, m["backbone"], normalisation=dcfg["normalisation"], batch_size=1,
                                       num_workers=0, augment=False, split_dir=sdir)
        net = pt.build_token_features(m["backbone"], class_names=dm.class_names, bands=probe.bands,
                                      n_timesteps=probe.n_timesteps, channel_list=dm.cache["channel_list"],
                                      ignore_index=dm.ignore_index, head_dropout=m["head_dropout"])
        accumulate = 1
    else:
        net = pt.build_unet_features(m["backbone"], class_names=dm.class_names, bands=dm.bands,
                                     n_timesteps=dm.n_timesteps, ignore_index=dm.manifest["ignore_index"],
                                     lr=m["lr"], weight_decay=m["weight_decay"], head_dropout=m["head_dropout"],
                                     loss=m["loss"])
        accumulate = t.get("accumulate_grad_batches", 1)
    totals = L.train_totals(keep)
    # parcels-first batches (spec ``batch_parcels``): a fixed number of drawn parcels per update, one update per batch
    bp = exp.get("batch_parcels")
    sampler = timer = None
    if bp:
        sampler = parcel_sampler(L, keep, pt.train_chip_ids(dm.train_dataset), batch_size=int(bp), seed=seed)
        dm.batch_sampler = sampler
        # speed only (22 December 2026): the same batches, handed out in long rounds and prepared further ahead
        dm.prefetch = int(exp.get("prefetch_batches", 1))
        if exp.get("updates_per_round"):
            sampler.long_rounds(int(exp["updates_per_round"]), num_workers=num_workers,
                                n_variants=pt.n_flips(dm.train_dataset))
        accumulate, effective = 1, sampler.batch_size
        timer = pt.StepTimer()
    head = exp["head"]
    task = pt.ParcelTask(net, dm.class_names, lr=m["lr"], weight_decay=m["weight_decay"], hidden=head["hidden"],
                         dropout=head["dropout"], train_ids=totals[0], train_pixels=totals[1],
                         eval_ids={"val": L.parcels_in(val), "test": np.zeros(0, np.int64)}, whole_parcels=bool(bp))
    n_params = int(sum(p.numel() for p in task.parameters() if p.requires_grad))
    _say(f"  {pool} {tag(k, d)}: {len(keep)} drawn parcels in {len(dm.train_dataset)} training chips; "
         f"{len(dm.val_dataset)} validation chips; test zones {list(tests)}; trainable {n_params:,}"
         + (f"; {effective} parcels per update" if bp else f"; {effective} chips per update"))
    ckpt = pl.callbacks.ModelCheckpoint(dirpath=work / "ckpt", monitor="val/loss", mode="min", filename="val-best",
                                        save_weights_only=True)
    trainer = pl.Trainer(accelerator="auto", devices=1, precision=t["precision"], max_steps=int(exp["updates"]),
                         max_epochs=-1, val_check_interval=int(exp["val_every"]) * accumulate,
                         check_val_every_n_epoch=None, log_every_n_steps=50, accumulate_grad_batches=accumulate,
                         callbacks=[ckpt] + ([timer] if timer else []), logger=pl.loggers.CSVLogger(out, name="logs"),
                         default_root_dir=work, deterministic="warn", enable_progress_bar=False,
                         num_sanity_val_steps=0, use_distributed_sampler=not bp)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    trainer.fit(task, datamodule=dm)
    fit_s = time.time() - t0
    steps = int(trainer.global_step)
    tester = pl.Trainer(accelerator="auto", devices=1, precision=t["precision"], logger=False,
                        enable_checkpointing=False, enable_progress_bar=False)

    def test_all() -> tuple[dict, dict]:
        sets, prob = {}, {}
        for z, chips in tests.items():
            zdir = write_split(work / f"split_z{z}", {"train": train, "val": val, "test": chips}, L.split_dir)
            dmz = datamodule(zdir, None)
            task.eval_ids["test"] = L.parcels_in(chips)
            tester.test(task, datamodule=dmz, verbose=False)
            r = task.test_result
            sets[z] = {"ids": r["parcel_id"], "ref": r["ref"], "npix": r["npix"]}
            prob[z] = r["prob"]
        return sets, prob

    sets, prob_last = test_all()
    state = {k_: v.detach().cpu().half() for k_, v in task.state_dict().items() if not k_.startswith("_")}
    torch.save(state, out / "last_state.pt")
    prob_val, best_step = {}, None
    if ckpt.best_model_path:
        sd = torch.load(ckpt.best_model_path, map_location="cpu", weights_only=False)["state_dict"]
        task.load_state_dict(sd)
        sets_v, prob_val = test_all()
        for z in sets:
            if not np.array_equal(sets[z]["ids"], sets_v[z]["ids"]):
                raise RuntimeError("the two test passes saw different parcels")
    hist = _history(out)
    scored = [h for h in hist if "val_loss" in h]
    if scored:
        best_step = min(scored, key=lambda h: h["val_loss"])["step"]
    peak = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    shutil.rmtree(work, ignore_errors=True)
    extra = {}
    if bp:
        cc = np.asarray(sampler.chip_counts, float)
        extra = {"batch_unit": "parcels", "chips_per_update": {"mean": round(float(cc.mean()), 2),
                                                               "max": int(cc.max()), "min": int(cc.min())},
                 "timing": timer.summary()}
    return {"sets": sets, "prob_last": prob_last, "prob_val": prob_val, "rec": extra | {
        "n_parcels": {"train_drawn": int(len(keep)), "train_with_pixels": int(len(totals[0])),
                      "val": int(len(task.eval_ids["val"]))},
        "chips": {"train": len(dm.train_dataset), "val": len(dm.val_dataset),
                  "test": {str(z): len(c) for z, c in tests.items()}},
        "effective_batch": effective, "accumulate_grad_batches": accumulate, "steps": steps,
        "trainable_params": n_params, "val_chosen_step": best_step,
        "val_chosen_loss": None if ckpt.best_model_score is None else float(ckpt.best_model_score),
        "history": hist, "fit_seconds": round(fit_s, 1), "peak_gpu_gb": round(peak, 2)}}


# ------------------------------------------------------------------------------------------------------ TESSERA fit

def fit_tessera_cell(arm: dict, exp: dict, L: Layout, pool: str, k: int, d: int, pieces, *, out: Path) -> dict:
    import torch

    import tessera_head as th

    keep = dr.drawn(L.draws, pool, k, d)
    train, val, tests = L.train_chips(keep), L.val_chips(pool), L.test_sets(pool)
    tr = pieces.vectors(train, keep)
    stats = pieces.vectors(train)["X"]                 # every labelled parcel of the fit's chips, no label used
    va = pieces.vectors(val)
    sets = {z: pieces.vectors(c) for z, c in tests.items()}
    h = exp["tessera_head"]
    res = th.fit(tr, stats, va, sets, len(L.class_names), hidden=exp["head"]["hidden"],
                 dropout=exp["head"]["dropout"], lr=h["lr"], weight_decay=h["weight_decay"],
                 batch_size=h["batch_size"], updates=int(exp["updates"]), val_every=int(exp["val_every"]),
                 seed=int(d), log=_say)
    torch.save(res["last_state"] | {"_mu": torch.from_numpy(res["standardiser"]["mu"]),
                                    "_sd": torch.from_numpy(res["standardiser"]["sd"])}, out / "last_state.pt")
    _say(f"  {pool} {tag(k, d)}: {len(tr['ids'])} training parcels, {len(va['ids'])} validation, "
         f"test {sum(len(s['ids']) for s in sets.values())}; {res['steps']} steps in {res['fit_seconds']:.0f} s")
    return {"sets": sets, "prob_last": res["prob"]["last"], "prob_val": res["prob"]["val_chosen"], "rec": {
        "n_parcels": {"train_drawn": int(len(keep)), "train_with_pixels": int(len(tr["ids"])),
                      "val": int(len(va["ids"]))},
        "chips": {"train": len(train), "val": len(val), "test": {str(z): len(c) for z, c in tests.items()}},
        "effective_batch": int(h["batch_size"]), "batch_unit": "parcels", "steps": res["steps"],
        "trainable_params": res["params"], "val_chosen_step": res["best_step"],
        "val_chosen_loss": res["best_val_loss"], "history": res["history"], "fit_seconds": res["fit_seconds"]}}


# ------------------------------------------------------------------------------------------------------ summary

def summarise(out_root: Path):
    import pandas as pd

    rows, prints = [], {}
    for f in sorted(out_root.glob("*/*/k*_draw*/results.json")):
        try:                     # another job may be writing a cell; it is read at the next summary
            r = json.loads(f.read_text())
            fp = r.get("test_fingerprints") or _fingerprints_npz(f.parent / PRED)
        except Exception as e:  # noqa: BLE001
            _say(f"summary: {f.parent.relative_to(out_root)} skipped ({type(e).__name__})")
            continue
        prints[(r["arm"], r["pool"], r["k"], r["draw"])] = fp
        for z, m in r["tests"]["last"].items():
            mv = r["tests"].get("val_chosen", {}).get(z, {})
            rows.append({"arm": r["arm"], "pool": r["pool"], "k": r["k"], "draw": r["draw"], "test_zone": int(z),
                         "home": r["pool"] == z, "parcel_macro_f1": m["macro_f1"], "parcel_accuracy": m["accuracy"],
                         "val_chosen_macro_f1": mv.get("macro_f1"), "val_chosen_accuracy": mv.get("accuracy"),
                         "val_chosen_step": r["val_chosen_step"], "n_test": m["n_parcels"],
                         "n_train": r["n_parcels"]["train_drawn"], "train_chips": r["chips"]["train"],
                         "steps": r["steps"], "fit_h": round(r["fit_seconds"] / 3600, 3),
                         "git_commit": r["provenance"]["git_commit"]})
    df = pd.DataFrame(rows)
    if not df.empty:
        # paired check: a zone model and the EU model saw the same parcels with the same pixels in that zone
        ok = []
        for _, r in df.iterrows():
            a = prints.get((r.arm, str(r.test_zone), r.k, r.draw), {}).get(str(r.test_zone))
            b = prints.get((r.arm, "EU", r.k, r.draw), {}).get(str(r.test_zone))
            ok.append(None if a is None or b is None else a == b)
        df["paired_ok"] = ok
        df = df.sort_values(["arm", "test_zone", "k", "draw", "pool"])
    out_root.mkdir(parents=True, exist_ok=True)
    tmp = out_root / f"summary.csv.{__import__('os').getpid()}"
    df.to_csv(tmp, index=False)
    tmp.replace(out_root / "summary.csv")
    return df


# ------------------------------------------------------------------------------------------------------ run

def run(args) -> None:
    from gfm4agri.benchmark.segmentation_data import manifest_sha256

    spec = Path(args.experiment).resolve()
    exp = load_experiment(spec)
    if exp.get("workflow") != "zone_eu_parcel":
        raise SystemExit(f"{spec}: not a zone/EU parcel spec (workflow: {exp.get('workflow')!r})")
    chips = Path(args.chips) if Path(args.chips).is_absolute() else Path.cwd() / args.chips
    split_dir = resolve_split(chips, args.split)
    out_root = REPO / "results" / exp["name"] / chips.name
    if args.summarise:
        df = summarise(out_root)
        _say(f"summary of {len(df)} rows -> {out_root / 'summary.csv'}")
        return
    mach = load_machine(args.machine)
    _fast_filter()
    jobs = parse_jobs(exp, args.arms)
    search = arm_dirs(spec, CONFIGS)
    L = Layout(chips, split_dir)
    scratch = Path(args.scratch) if args.scratch else REPO / "data" / "scratch" / exp["name"]
    scratch.mkdir(parents=True, exist_ok=True)
    prov = {"experiment": exp["name"], "experiment_file": repo_relative(spec), "workflow": exp["workflow"],
            "entry": repo_relative(Path(sys.argv[0]).resolve()), "chip_set": repo_relative(chips),
            "split": split_dir.name, "draws_sha256": L.draws_sha256, "git_commit": _git("rev-parse", "HEAD"),
            "git_dirty": bool(_git("status", "--porcelain")), "machine": args.machine, "host": socket.gethostname()}
    _say(f"{exp['name']} on {chips.name} ({split_dir.name}), draws {L.draws_sha256[:12]}; "
         f"{shutil.disk_usage(scratch).free / 1e9:.0f} GB free under {scratch}; commit {prov['git_commit'][:8]}"
         + (" (dirty tree)" if prov["git_dirty"] else ""))

    from gfm4agri.pipeline.runner import check_chipset

    arms = {a: load_arm_any(a, search) for a, _ in jobs}
    problems = check_chipset(chips, split_dir, chipset_view(arms))
    if problems:
        raise SystemExit("chip set check failed:\n  " + "\n  ".join(problems))
    for arm_name, pools in jobs:
        arm = arms[arm_name]
        arm["_name"] = arm_name
        if arm["route"] not in ROUTES:
            raise SystemExit(f"{arm_name}: route {arm['route']} not handled")
        backbone = arm["model"]["backbone"]
        fits = fits_of(exp, pools)
        done = lambda p, k, d: all((out_root / arm_name / p / tag(k, d) / f).exists()  # noqa: E731
                                   for f in ("results.json", PRED))
        todo = [f for f in fits if not done(*f)]
        # a job encodes and copies only what its unfinished fits read
        left = sorted({p for p, _, _ in todo})
        train_union = sorted({c for p, k, d in todo for c in L.train_chips(dr.drawn(L.draws, p, k, d))})
        val_union = sorted({c for p in left for c in L.val_chips(p)})
        test_union = sorted({c for p in left for cs in L.test_sets(p).values() for c in cs})
        need = ""
        if arm["route"] == "cache":
            gb = CACHE_GB_PER_CHIP.get(backbone, 0.02) * (8 * len(train_union) + len(val_union) + len(test_union))
            need = f"; cache about {gb:,.0f} GB"
        _say(f"{arm_name} ({arm['route']}) pools {pools}: {len(fits) - len(todo)} of {len(fits)} fits finished; "
             f"chips: training {len(train_union):,}, validation {len(val_union):,}, test {len(test_union):,}{need}")
        if args.dry_run:
            for p, k, d in fits:
                keep = dr.drawn(L.draws, p, k, d)
                _say(f"  {p} {tag(k, d)}: {'done' if done(p, k, d) else 'fit'}; {len(keep)} parcels, "
                     f"{len(L.train_chips(keep))} training chips")
            continue
        if not todo:
            continue

        cache_dir = pieces = None
        root = chips
        if arm["route"] in ("cache", "end_to_end") and (args.stage or args.machine == "cluster"):
            ids = sorted(set(train_union) | set(val_union) | set(test_union))
            t0 = time.time()
            root = stage(chips, ids, scratch / "chipset" / chips.name, workers=int(mach["num_workers"]))
            _say(f"{arm_name}: {len(ids):,} chips staged into {root} in {(time.time() - t0) / 60:.1f} min")
        if arm["route"] == "cache":
            from gfm4agri.benchmark.cached import generate_embeddings

            cache_dir = scratch / "cache" / backbone / f"{chips.name}_{'_'.join(pools)}"
            jdir = write_split(scratch / "cache" / f"split_{arm_name}_{'_'.join(pools)}",
                               {"train": train_union, "val": val_union, "test": test_union}, split_dir)
            free = shutil.disk_usage(scratch).free / 1e9
            want = CACHE_GB_PER_CHIP.get(backbone, 0.02) * (8 * len(train_union) + len(val_union) + len(test_union))
            if free < 1.1 * want:
                raise SystemExit(f"{arm_name}: {free:.0f} GB free under {scratch}, about {want:.0f} GB needed")
            _say(f"{arm_name}: encoding into {cache_dir}")
            generate_embeddings(backbone, root, cache_dir, normalisation=arm["data"]["normalisation"],
                                batch_size=encode_batch_size(arm, mach, args.machine),
                                num_workers=mach["encode_num_workers"], precision=arm["trainer"]["precision"],
                                split_dir=jdir)
            gc.collect()
        elif arm["route"] == "raster":
            import tessera_head as th

            feat_dir = out_root / arm_name / "features"
            th.encode_pieces(backbone, chips, sorted(set(train_union) | set(val_union) | set(test_union)), feat_dir,
                             batch=encode_batch_size(arm, mach, args.machine), log=_say)
            pieces = th.Pieces(feat_dir)
        elif arm["route"] == "stack":
            import raw_bands as rb
            import tessera_head as th

            feat_dir = out_root / arm_name / "features"
            rb.pool_pieces(chips, sorted(set(train_union) | set(val_union) | set(test_union)), feat_dir,
                           workers=int(mach["num_workers"]), log=_say)
            pieces = th.Pieces(feat_dir)

        for p, k, d in todo:
            cell = out_root / arm_name / p / tag(k, d)
            if cell.exists():
                shutil.rmtree(cell)          # a refit starts from an empty cell
            cell.mkdir(parents=True)
            _say(f"{arm_name} {p} {tag(k, d)}: fit")
            for attempt in range(1, ATTEMPTS + 1):
                try:
                    if arm["route"] == "raster":
                        res = fit_tessera_cell(arm, exp, L, p, k, d, pieces, out=cell)
                        rule = "parcel-mean MLP on the frozen TESSERA v2 embedding (12-09)"
                    elif arm["route"] == "stack":
                        res = fit_tessera_cell(arm, exp, L, p, k, d, pieces, out=cell)
                        rule = "parcel-mean MLP on the raw monthly S2 + S1 values (12-09's baseline)"
                    else:
                        res = fit_decoder_cell(arm, exp, L, p, k, d, root=root, cache_dir=cache_dir,
                                               scratch=scratch, out=cell, num_workers=int(mach["num_workers"]))
                        rule = "crop-only decoder + parcel pooling + parcel MLP (12-10)"
                    break
                except RuntimeError as e:
                    if attempt == ATTEMPTS or not transient(e):
                        raise
                    _say(f"{arm_name} {p} {tag(k, d)}: attempt {attempt} failed in a data loader "
                         f"({failure(e)}); the fit starts again")
                    shutil.rmtree(cell, ignore_errors=True)
                    cell.mkdir(parents=True)
                    gc.collect()
                    if "torch" in sys.modules:
                        sys.modules["torch"].cuda.empty_cache()
            refs = {z: s["ref"] for z, s in res["sets"].items()}
            tests = {"last": score_sets(res["prob_last"], refs, L.class_names),
                     "val_chosen": score_sets(res["prob_val"], refs, L.class_names) if res["prob_val"] else {}}
            save_predictions(cell / PRED, res["sets"], res["prob_last"], res["prob_val"])
            keep = dr.drawn(L.draws, p, k, d)
            rec = {"arm": arm_name, "pool": p, "k": k, "draw": d, "seed": d, "route": arm["route"],
                   "backbone": backbone, "network": rule, "created": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                   "class_names": L.class_names, "label_budget": {"mode": "k per species", "k": k, "draw": d,
                                                                   "rule": "decision 18: spread, nested (draw.py)",
                                                                   "drawn": L.drawn_summary(keep)},
                   "schedule": {"updates": int(exp["updates"]), "val_every": int(exp["val_every"]),
                                "scored": "last state; the validation-chosen state as the check",
                                "batch_parcels": exp.get("batch_parcels"),
                                "updates_per_round": exp.get("updates_per_round"),
                                "prefetch_batches": exp.get("prefetch_batches", 1)},
                   "arm_config": {k_: v for k_, v in arm.items() if not k_.startswith("_")}, "head": exp["head"],
                   "chip_manifest_sha256": manifest_sha256(chips), **res["rec"], "tests": tests,
                   "test_fingerprints": {str(z): fingerprint(s["ids"], s["npix"]) for z, s in res["sets"].items()},
                   "provenance": prov | {"arm_file": repo_relative(Path(arm["_file"]))}}
            tmp = cell / "results.json.part"
            tmp.write_text(json.dumps(rec, indent=1, default=str))
            tmp.replace(cell / "results.json")
            homes = ", ".join(f"z{z} {m['macro_f1']:.3f}" for z, m in tests["last"].items())
            _say(f"{arm_name} {p} {tag(k, d)}: parcel Macro-F1 (last) {homes}")
            gc.collect()
        df = summarise(out_root)
        _say(f"summary of {len(df)} rows -> {out_root / 'summary.csv'}")
        if cache_dir is not None:
            shutil.rmtree(cache_dir, ignore_errors=True)
        if root != chips:
            shutil.rmtree(root, ignore_errors=True)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("-e", "--experiment", required=True)
    p.add_argument("--chips", required=True)
    p.add_argument("--split", default=None)
    p.add_argument("--arms", nargs="+", default=None, help="arms, or <arm>@<pool>[+<pool>...]")
    p.add_argument("--machine", default="hub")
    p.add_argument("--cache-root", default=None, help="unused: every job encodes its own chips")
    p.add_argument("--scratch", default=None)
    p.add_argument("--stage", action="store_true", help="copy the job's chips to the scratch first (always on the cluster)")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--summarise", action="store_true")
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
