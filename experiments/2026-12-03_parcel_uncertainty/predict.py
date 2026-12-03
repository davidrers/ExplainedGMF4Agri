"""Step 1, on the GPU: each model's crop probabilities, deterministic and under MC dropout, pooled per parcel.

For every chip of the validation and test partitions the trunk runs once; the crop head then runs once with dropout
off (the deterministic prediction, as the fit predicted) and ``passes`` times with its dropout on (MC dropout), in
two variants: **shared** (each pass one sampled network: one channel mask per dropout layer, the same for every
pixel of every chip; the primary result) and **per-pixel** (PyTorch's ``nn.Dropout``, an independent mask per
element, so every pixel meets a different network and the noise averages out within a parcel).
Every pass is reduced at once to **parcel sums**: for each parcel, the sum of the softmax vectors of its labelled
pixels (``mask >= 0`` and ``parcels > 0``, the pixels the protocol D28 parcel scores vote with), pooled over every
chip of the partition the parcel touches through the global id of ``<chip>.parcels.tif``. Dividing by the pixel
count gives the parcel's probability vector (the soft vote). The hard votes of D28 (pixel argmax counts) are kept
beside them. No per-pass pixel map is stored.

**Chain check** (test partition, set before any run): the deterministic pixel argmax must equal the stored
``predictions_test.npz`` on at least 99.0 % of the labelled pixels, the parcels' majority class on at least 99.5 %
of the parcels, and the parcel Macro-F1 of the hard votes must be within 0.005 of the cell's ``results.json``. A
model that fails is reported and not analysed.

Writes ``results/<name>/<chip set>/<arm>/{val,test}_parcels.npz`` and ``chain.json``.

    poetry run python experiments/2026-12-03_parcel_uncertainty/predict.py --chips data/eurocrops_chips/EE_2021_rev_mini
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import time
from pathlib import Path

import numpy as np
import yaml

import models

N_BINS = 15


def _say(msg: str) -> None:
    print(f"[predict {dt.datetime.now():%m-%d %H:%M:%S}] {msg}", flush=True)


def split_ids(chips: Path, split: str) -> list[str]:
    from gfm4agri.benchmark.segmentation_data import split_list

    return split_list(chips, split, chips / "splits" / models.SPLIT).read_text().split()


def chip_blocks(chips: Path) -> dict[str, str]:
    with open(chips / "splits" / models.SPLIT / "chips.csv") as f:
        return {r["chip_id"]: r["block_id"] for r in csv.DictReader(f)}


def run_split(model: models.Model, chips: Path, split: str, masks: list, batch: int, workers: int, seed: int,
              limit: int | None, stored: dict | None) -> tuple[dict, dict | None]:
    """Parcel sums of one partition, and for the test partition the chain-check counts."""
    import torch
    from torch.utils.data import DataLoader

    ids = split_ids(chips, split)
    if limit:
        ids = ids[:limit]
    blocks = chip_blocks(chips)
    k = model.n_classes
    loader = DataLoader(models.ChipReader(ids, chips, model.kind), batch_size=batch, shuffle=False,
                        num_workers=workers, collate_fn=models.collate, prefetch_factor=4 if workers else None)
    torch.manual_seed(seed)
    rows = {"pid": [], "chip": [], "npix": [], "ref": [], "det": [], "vote": [], "mc": [], "mc_pixel": []}
    pix_bins = np.zeros((3, N_BINS))                       # count, sum confidence, sum correct (deterministic)
    check = {"pixels_same": 0, "pixels": 0} if stored is not None else None
    t0, done = time.time(), 0
    for items in loader:
        x = models.inputs(model, items)
        feats = models.trunk(model, x)
        models.set_dropout(model, False)
        det = models.head_probs(model, feats)                                         # (B, K, H, W)
        mask = torch.from_numpy(np.stack([it["mask"] for it in items])).to(model.device)
        par = torch.from_numpy(np.stack([it["parcels"] for it in items])).to(model.device)
        sel = (mask >= 0) & (par > 0)                                                 # (B, H, W)
        # local parcel index per labelled pixel: (chip in batch, parcel id) -> row
        bidx = torch.arange(len(items), device=model.device)[:, None, None].expand_as(par)[sel]
        key = bidx * (int(par.max()) + 1) + par[sel]
        ukey, inv = torch.unique(key, return_inverse=True)
        n_loc = len(ukey)
        npix = torch.bincount(inv, minlength=n_loc)
        ref = torch.zeros(n_loc, dtype=torch.long, device=model.device).scatter_(0, inv, mask[sel])

        def pool(prob):                                                               # (B, K, H, W) -> (n_loc, K)
            v = prob.permute(0, 2, 3, 1)[sel]                                         # (N, K)
            return torch.zeros(n_loc, k, device=model.device, dtype=torch.float64).index_add_(0, inv, v.double())

        det_sum = pool(det)
        pred = det.argmax(1)
        vote = torch.zeros(n_loc, k, dtype=torch.long, device=model.device)
        vote.index_put_((inv, pred[sel]), torch.ones_like(inv), accumulate=True)
        conf = det.max(1).values[sel]
        b = torch.clamp((conf * N_BINS).long(), max=N_BINS - 1)
        hit = (pred[sel] == mask[sel]).double()
        pix_bins[0] += torch.bincount(b, minlength=N_BINS).cpu().numpy()
        pix_bins[1] += torch.zeros(N_BINS, dtype=torch.float64, device=model.device).index_add_(
            0, b, conf.double()).cpu().numpy()
        pix_bins[2] += torch.zeros(N_BINS, dtype=torch.float64, device=model.device).index_add_(
            0, b, hit).cpu().numpy()
        mc = torch.stack([pool(models.head_probs_shared(model, feats, m)) for m in masks], dim=1)  # (n_loc, P, K)
        models.set_dropout(model, True)
        mc_pixel = torch.stack([pool(models.head_probs(model, feats)) for _ in masks], dim=1)
        models.set_dropout(model, False)
        if check is not None:
            sp = torch.from_numpy(np.stack([stored[it["chip"]] for it in items])).to(model.device).long()
            check["pixels_same"] += int((sp[sel] == pred[sel]).sum())
            check["pixels"] += int(sel.sum())
            svote = torch.zeros(n_loc, k, dtype=torch.long, device=model.device)
            svote.index_put_((inv, sp[sel]), torch.ones_like(inv), accumulate=True)
            rows.setdefault("svote", []).append(svote.cpu().numpy())
        bsz = int(par.max()) + 1
        loc_chip = (ukey // bsz).cpu().numpy()
        rows["pid"].append((ukey % bsz).cpu().numpy())
        rows["chip"].append(np.array([items[i]["chip"] for i in loc_chip]))
        rows["npix"].append(npix.cpu().numpy())
        rows["ref"].append(ref.cpu().numpy())
        rows["det"].append(det_sum.cpu().numpy())
        rows["vote"].append(vote.cpu().numpy())
        rows["mc"].append(mc.float().cpu().numpy())
        rows["mc_pixel"].append(mc_pixel.float().cpu().numpy())
        done += len(items)
        if done % (20 * batch) < batch or done == len(ids):
            el = time.time() - t0
            _say(f"{model.arm} {split}: {done}/{len(ids)} chips, {el / done:.2f} s/chip, "
                 f"ETA {el / done * (len(ids) - done) / 60:.0f} min")
    cat = {k_: np.concatenate(v) for k_, v in rows.items()}
    out = pool_parcels(cat, blocks, k)
    out["pixel_bins"] = pix_bins
    out["n_chips"] = np.array(len(ids))
    return out, check


def pool_parcels(cat: dict, blocks: dict[str, str], k: int) -> dict:
    """Rows of (chip, parcel) summed per parcel id; a parcel's block is that of the chip holding most of its pixels."""
    pid = cat["pid"]
    uid, inv = np.unique(pid, return_inverse=True)
    n = len(uid)

    def add(a):
        out = np.zeros((n,) + a.shape[1:], a.dtype if a.dtype.kind != "f" else np.float64)
        np.add.at(out, inv, a)
        return out

    ref = np.zeros(n, np.int64)
    ref[inv] = cat["ref"]
    if not (ref[inv] == cat["ref"]).all():
        raise ValueError("a parcel carries different classes in different chips")
    order = np.lexsort((-cat["npix"], inv))                          # per parcel, its biggest piece first
    first = order[np.r_[True, inv[order][1:] != inv[order][:-1]]]
    block = np.empty(n, object)
    block[inv[first]] = [blocks[c] for c in cat["chip"][first]]
    out = {"ids": uid, "npix": add(cat["npix"]), "ref": ref, "block": block.astype(str), "det": add(cat["det"]),
           "vote": add(cat["vote"]), "mc": add(cat["mc"].astype(np.float64)).astype(np.float32),
           "mc_pixel": add(cat["mc_pixel"].astype(np.float64)).astype(np.float32)}
    if "svote" in cat:
        out["svote"] = add(cat["svote"])
    return out


def macro_f1(pred: np.ndarray, ref: np.ndarray, names: list[str]) -> float:
    from gfm4agri.benchmark.parcel_metrics import score_parcels

    votes = np.zeros((len(pred), len(names)), np.int64)
    votes[np.arange(len(pred)), pred] = 1
    return float(score_parcels(votes, ref, names)["macro_f1"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--chips", type=Path, default=models.MODEL_CHIPS)
    ap.add_argument("--arms", nargs="+", default=list(models.ARMS))
    ap.add_argument("--splits", nargs="+", default=["val", "test"])
    ap.add_argument("--limit", type=int, default=None, help="first N chips of each partition (smoke test)")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    cfg = yaml.safe_load((models.HERE / "experiment.yaml").read_text())
    mc = cfg["mc_dropout"]
    chips = Path(args.chips).resolve()
    for arm in args.arms:
        out_dir = models.results_dir(chips) / arm
        out_dir.mkdir(parents=True, exist_ok=True)
        model = models.load(arm, encode_batch=int(cfg["encode_batch"]))
        masks = models.dropout_masks(model, int(mc["passes"]), int(mc["seed"]))
        res = json.loads((models.cell_dir(arm) / "results.json").read_text())
        _say(f"{arm}: {model.n_classes} classes, {mc['passes']} MC passes, chips {chips.name}")
        for split in args.splits:
            f = out_dir / f"{split}_parcels.npz"
            if f.exists() and not args.limit:
                _say(f"{arm} {split}: {f.name} exists, skipped")
                continue
            stored = None
            if split == "test":
                z = np.load(models.cell_dir(arm) / "predictions_test.npz")
                stored = dict(zip(z["ids"].tolist(), z["pred"]))
            t0 = time.time()
            out, check = run_split(model, chips, split, masks, int(cfg["batch"][model.kind]),
                                   args.workers, int(mc["seed"]), args.limit, stored)
            np.savez_compressed(f, class_names=np.array(model.class_names), passes=np.array(mc["passes"]),
                                **{k: v for k, v in out.items() if k != "svote"})
            _say(f"{arm} {split}: {len(out['ids'])} parcels in {(time.time() - t0) / 60:.1f} min -> {f}")
            if check is not None:
                hard = out["vote"].argmax(1)
                shard = out["svote"].argmax(1)
                ours = macro_f1(hard, out["ref"], model.class_names)
                full = not args.limit and chips == models.MODEL_CHIPS.resolve()
                ch = {"pixel_agreement": check["pixels_same"] / check["pixels"], "pixels": check["pixels"],
                      "parcel_agreement": float((hard == shard).mean()), "parcels": int(len(hard)),
                      "parcel_macro_f1_rebuilt": ours, "parcel_macro_f1_stored_preds":
                      macro_f1(shard, out["ref"], model.class_names),
                      "parcel_macro_f1_results_json": float(res["parcel_metrics"]["macro_f1"]),
                      "criteria": cfg["chain_check"], "full_test_set": bool(full), "chips": chips.name,
                      "limit": args.limit}
                cc = cfg["chain_check"]
                ok = ch["pixel_agreement"] >= cc["pixels"] and ch["parcel_agreement"] >= cc["parcels"]
                if full:
                    ok &= abs(ours - ch["parcel_macro_f1_results_json"]) <= cc["macro_f1"]
                ch["passed"] = bool(ok)
                (out_dir / ("chain.json" if not args.limit else "chain_smoke.json")).write_text(
                    json.dumps(ch, indent=1))
                _say(f"{arm} chain check: pixels {ch['pixel_agreement']:.4f}, parcels {ch['parcel_agreement']:.4f}, "
                     f"parcel Macro-F1 {ours:.4f} (stored preds {ch['parcel_macro_f1_stored_preds']:.4f}, "
                     f"results.json {ch['parcel_macro_f1_results_json']:.4f}) -> {'PASS' if ok else 'FAIL'}")
        del model
        import torch

        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
