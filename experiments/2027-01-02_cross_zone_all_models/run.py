"""Every zone model of the patch models and the U-Net, as it was trained, scored on the test parcels of all 9 zones.

    poetry run python experiments/2027-01-02_cross_zone_all_models/run.py \\
        -e experiments/2027-01-02_cross_zone_all_models/experiment.yaml --chips data/eurocrops_chips/EU_2021_zones9 \\
        --arms terramind_v1_large_s2s1 [--probe 64]

The zone and EU experiments tested each zone model on its own zone. TESSERA, AlphaEarth and the raw bands were also
tested on the other zones, from pooled vectors (``crosszone.py`` there). The five models here have a decoder, so their
test chips have to pass through it: each test chip is read once, goes once through the frozen encoder, and the encoder's
output goes through the 27 stored decoders (9 zones x 3 draws, ``last_state.pt``). Nothing is trained.

* **The same numbers as the fits.** The features are rounded to float16 as the fits' cache stored them, the decoders run
  under the same 16-bit autocast, and a zone's parcels are pooled over that zone's chips only.
* **The check.** Every model is also scored on its home zone, where it must give the class of the stored predictions
  to at least 99.5 % of the parcels, on the same parcels with the same reference and pixels; otherwise the run stops.
* **Resuming.** Each zone's probabilities are kept until the model is finished, and a finished zone is not run again.

Writes ``results/<name>/<chips>/<arm>/<pool>/k<k>_draw<d>/`` with ``predictions.npz`` (the fits' layout) and
``results.json`` (the check and the provenance).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / "pyproject.toml").exists())
ZONES_EXP = REPO / "experiments" / "2026-12-10_zone_eu_parcel"
for _p in (ZONES_EXP, REPO / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

MIN_AGREE = 0.995


def zone_runner():
    """The zone experiment's ``run.py``, with AgriFM registered by its own experiment's entry script."""
    spec = importlib.util.spec_from_file_location("agrifm_run", REPO / "experiments" / "2026-12-30_agrifm_zones" / "run.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["agrifm_run"] = mod
    spec.loader.exec_module(mod)
    return mod.apply_overrides()


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _git(*a: str) -> str:
    return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True).stdout.strip()


# ------------------------------------------------------------------------------------------------------ pooling

class SharedPool:
    """Whole-parcel feature sums of several models over the same chips.

    The arithmetic is ``parcel_task``'s (``pool_fragments``, then ``ParcelAccumulator``): a float32 sum per chip and
    parcel, added up in float64 over the chips. The pixels and parcels are the same for every model, so they are sorted
    once per batch; the sums lie in main memory, because 27 models times 640,000 parcels do not fit on the GPU.
    """

    def __init__(self, ids: np.ndarray, channels: int, n_models: int) -> None:
        self.ids = torch.as_tensor(np.asarray(ids, np.int64))
        self.c, self.m = channels, n_models
        self.sums = torch.zeros(len(ids), n_models * channels, dtype=torch.float64)
        self.counts = torch.zeros(len(ids), dtype=torch.long)
        self.label = torch.full((len(ids),), -1, dtype=torch.long)

    def begin(self, mask: torch.Tensor, parcels: torch.Tensor) -> bool:
        b, h, w = mask.shape
        self._valid = (mask >= 0) & (parcels > 0)
        if not bool(self._valid.any()):
            return False
        chip = torch.arange(b, device=mask.device).view(b, 1, 1).expand(b, h, w)[self._valid]
        pid, lab = parcels[self._valid].long(), mask[self._valid].long()
        big = int(pid.max().item()) + 1
        uniq, self._inv = torch.unique(chip.long() * big + pid, return_inverse=True)
        n = len(uniq)
        zeros = lambda: torch.zeros(n, dtype=torch.long, device=mask.device)  # noqa: E731
        lo = zeros().scatter_reduce(0, self._inv, lab, "amin", include_self=False)
        hi = zeros().scatter_reduce(0, self._inv, lab, "amax", include_self=False)
        if not torch.equal(lo, hi):
            raise ValueError("a parcel piece carries more than one class in the mask")
        self._n = n
        self._parcel, self._lab = (uniq % big).cpu(), lo.cpu()
        self._cnt = torch.bincount(self._inv, minlength=n).cpu()
        self._parts = []
        return True

    def add(self, feats: torch.Tensor) -> None:
        """One model's ``(B, C, H, W)`` features for the batch of :meth:`begin`, in the models' order."""
        x = feats.permute(0, 2, 3, 1)[self._valid].float()
        self._parts.append(torch.zeros(self._n, self.c, device=x.device).index_add_(0, self._inv, x))

    def end(self) -> None:
        if len(self._parts) != self.m:
            raise ValueError(f"{len(self._parts)} models added, {self.m} expected")
        pos = torch.searchsorted(self.ids, self._parcel)
        if not bool((self.ids[pos.clamp(max=len(self.ids) - 1)] == self._parcel).all()):
            raise ValueError("a parcel piece belongs to no parcel of the zone")
        prev = self.label[pos]
        if bool(((prev >= 0) & (prev != self._lab)).any()):
            raise ValueError("a parcel carries different classes in different chips")
        self.sums.index_add_(0, pos, torch.cat(self._parts, 1).cpu().double())
        self.counts.index_add_(0, pos, self._cnt)
        self.label[pos] = self._lab

    def result(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[torch.Tensor]]:
        keep = self.counts > 0
        means = (self.sums[keep] / self.counts[keep, None]).float()
        return (self.ids[keep].numpy(), self.label[keep].numpy(), self.counts[keep].numpy(),
                list(means.split(self.c, dim=1)))


# ------------------------------------------------------------------------------------------------------ networks

def frozen_encoder(backbone: str, dm, precision: str, scratch: Path):
    """The encoder and frozen necks as the fits' cache was written: ``batch -> (B, C, h, w)``, channels per layer."""
    from gfm4agri.benchmark import cached

    args = cached.embedding_model_args(backbone, dm.bands, dm.n_timesteps)
    first = args["necks"][0] if args["necks"] else {}
    layers = list(first.get("indices", [-1])) if first.get("name") == "SelectIndices" else [-1]
    task = cached._coords_task_class()(model_args=dict(args), output_dir=str(scratch / "_unused"), layers=layers,
                                       output_format="tiff", has_cls=False).cuda().eval()
    if "16" not in precision:
        raise ValueError("the fits' features were stored in float16")

    def encode(batch: dict) -> list[torch.Tensor]:
        coords = {k: batch[k] for k in task._KEYS if k in batch}
        out = task(batch["image"], **coords)
        return [f.half() for f in (out if isinstance(out, list) else [out])]

    return encode


def half_weights(net: nn.Module) -> nn.Module:
    """The convolutions and linear layers in float16: what autocast casts them to at every call, done once."""
    for m in net.modules():
        if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):
            m.half()
    return net


def load_models(zr, pt, arm: dict, exp: dict, dm, cells: list[Path], class_names: list[str], channels: list[int] | None):
    """The stored decoders (on the GPU) and parcel heads of ``cells``."""
    m = arm["model"]
    if arm["route"] == "cache":
        net = pt.build_token_features(m["backbone"], class_names=class_names, bands=dm.bands, n_timesteps=dm.n_timesteps,
                                      channel_list=channels, ignore_index=dm.manifest["ignore_index"],
                                      head_dropout=m["head_dropout"])
    else:
        net = pt.build_unet_features(m["backbone"], class_names=class_names, bands=dm.bands, n_timesteps=dm.n_timesteps,
                                     ignore_index=dm.manifest["ignore_index"], lr=m["lr"],
                                     weight_decay=m["weight_decay"], head_dropout=m["head_dropout"], loss=m["loss"])
    proto = pt.ParcelTask(net, class_names, lr=m["lr"], weight_decay=m["weight_decay"], hidden=exp["head"]["hidden"],
                          dropout=exp["head"]["dropout"], train_ids=np.zeros(1, np.int64),
                          train_pixels=np.ones(1, np.int64), eval_ids={})
    nets, heads = [], []
    for cell in cells:
        t = copy.deepcopy(proto)
        st = torch.load(cell / "last_state.pt", map_location="cpu", weights_only=False)
        t.load_state_dict({k: v.float() for k, v in st.items()}, strict=True)
        t.eval()
        heads.append(t.head)
        nets.append(half_weights(t.net).cuda())
    return nets, heads


# ------------------------------------------------------------------------------------------------------ run

def home_check(cell: Path, home: int, part: dict, prob: np.ndarray) -> dict:
    """The reloaded model against the stored predictions on its home zone; raises if they differ."""
    old = np.load(cell / "predictions.npz")
    s = old["zone"] == home
    for key, new in (("parcel_id", part["ids"]), ("ref", part["ref"]), ("npix", part["npix"])):
        if not np.array_equal(old[key][s].astype(np.int64), np.asarray(new, np.int64)):
            raise RuntimeError(f"{cell}: {key} of the home test parcels differs from the stored predictions")
    a, b = old["prob_last"][s].astype(np.float32), prob.astype(np.float32)
    same = a.argmax(1) == b.argmax(1)
    if same.mean() < MIN_AGREE:
        raise RuntimeError(f"{cell}: the reloaded model agrees on {same.mean():.4f} of its home parcels")
    return {"zone": home, "parcels": int(s.sum()), "same_class": float(same.mean()), "changed": int((~same).sum()),
            "largest_probability_difference": float(np.abs(a - b).max())}


def run_arm(name: str, args, exp: dict, zr, L, chips: Path, split_dir: Path) -> None:
    import draw as dr
    import parcel_task as pt
    from gfm4agri.pipeline.config import CONFIGS, arm_dirs, load_arm

    agri = [REPO / "experiments" / "2026-12-30_agrifm_zones" / "arms_run"]
    arm = load_arm(name, CONFIGS, [*agri, *arm_dirs(ZONES_EXP / "p32.yaml", CONFIGS)])
    bb, prec = arm["model"]["backbone"], arm["trainer"]["precision"]
    src = REPO / "results" / exp["sources"][name] / chips.name / name
    out = REPO / "results" / exp["name"] / chips.name / name
    cells = [src / str(z) / zr.tag(k, d) for z in dr.ZONES for k in (args.k or exp["budgets_k"]) for d in exp["draws"]]
    if all((out / c.parts[-2] / c.name / "results.json").exists() for c in cells) and not args.probe:
        print(f"{name}: finished already", flush=True)
        return
    missing = [c for c in cells if not (c / "last_state.pt").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} trained states are missing, e.g. {missing[0]}")
    scratch = Path(args.scratch) / exp["name"] / name
    parts_dir = out / "parts"
    encode = nets = heads = None
    parts, checks = {}, {}
    zones = sorted(dr.ZONES, key=lambda z: len(L.chips_of("test", z)))      # the smallest first: its check comes soon
    for z in zones:
        pf = parts_dir / f"z{z}_k{'-'.join(map(str, args.k or exp['budgets_k']))}.npz"
        zchips = L.chips_of("test", z)[: args.probe or None]
        if pf.exists() and not args.probe:
            p = np.load(pf)
            parts[z] = {k: p[k] for k in p.files}
        else:
            zdir = zr.write_split(scratch / f"split_z{z}", {"train": zchips, "val": zchips, "test": zchips}, split_dir)
            dm = pt.ParcelSegDataModule(chips, bb, normalisation=arm["data"]["normalisation"], batch_size=args.batch,
                                        num_workers=args.workers, augment=False, split_dir=zdir)
            dm.setup("test")
            # Lightning calls this after moving a batch, and only under a trainer: normalisation, then the modalities
            aug = dm._valid_attribute("test_aug", "aug")
            pool, t0, n, t_enc, t_dec = None, time.time(), 0, 0.0, 0.0
            ids = L.parcels_in(zchips)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                for batch in dm.test_dataloader():
                    batch = {k: (v.cuda(non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}
                    batch = aug(batch)
                    if dm.modality_split:
                        batch["image"] = dm.split_modalities(batch["image"])
                    t1 = time.time()
                    if arm["route"] == "cache":
                        if encode is None:
                            encode = frozen_encoder(bb, dm, prec, scratch)
                        f = encode(batch)
                        channels = [int(x.shape[1]) for x in f]
                        x = torch.cat(f, 1).float()
                    else:
                        x, channels = batch["image"], None
                    if args.probe:
                        torch.cuda.synchronize()
                    t2 = time.time()
                    t_enc += t2 - t1
                    if nets is None:
                        nets, heads = load_models(zr, pt, arm, exp, dm, cells, L.class_names, channels)
                        t2 = time.time()
                    if pool is None:
                        pool = SharedPool(ids, nets[0].out_channels, len(nets))
                    if pool.begin(batch["mask"], batch["parcels"]):
                        for net in nets:
                            g = net(x)
                            if tuple(g.shape[-2:]) != (224, 224):
                                g = nn.functional.interpolate(g, size=(224, 224), mode="bilinear")
                            pool.add(g)
                        pool.end()
                    n += len(batch["mask"])
                    t_dec += time.time() - t2
            pid, ref, npix, means = pool.result()
            with torch.no_grad():
                prob = np.stack([np.concatenate([torch.softmax(h.cuda()(q.cuda()).float(), 1).cpu().numpy()
                                                 for q in mm.split(200_000)]) for h, mm in zip(heads, means)])
            mins = (time.time() - t0) / 60
            print(f"{name} zone {z}: {n} chips, {len(pid)} parcels, {len(cells)} models in {mins:.1f} min "
                  f"(encoder {t_enc / 60:.1f}, decoders {t_dec / 60:.1f}; "
                  f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB)", flush=True)
            if args.probe:
                return
            parts[z] = {"ids": pid, "ref": ref, "npix": npix, "prob": prob.astype(np.float16)}
        for i, c in enumerate(cells):
            if c.parts[-2] == str(z):
                checks[c] = home_check(c, z, parts[z], parts[z]["prob"][i])
                print(f"  {c.parts[-2]} {c.name}: same class on {checks[c]['same_class']:.5f} of the home parcels",
                      flush=True)
        if not pf.exists():
            parts_dir.mkdir(parents=True, exist_ok=True)
            tmp = pf.with_suffix(".part.npz")
            np.savez(tmp, **parts[z])
            tmp.replace(pf)
    prov = {"experiment": exp["name"], "entry": str(Path(__file__).resolve().relative_to(REPO)), "chip_set": chips.name,
            "split": split_dir.name, "draws_sha256": L.draws_sha256, "git_commit": _git("rev-parse", "HEAD"),
            "git_dirty": bool(_git("status", "--porcelain")), "host": socket.gethostname(),
            "gpu": torch.cuda.get_device_name(0), "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    for i, c in enumerate(cells):
        dest = out / c.parts[-2] / c.name
        dest.mkdir(parents=True, exist_ok=True)
        zr.save_predictions(dest / "predictions.npz", {z: parts[z] for z in dr.ZONES},
                            {z: parts[z]["prob"][i] for z in dr.ZONES}, {})
        rec = {"arm": name, "pool": c.parts[-2], "k": int(c.name[1:].split("_")[0]), "draw": int(c.name.split("draw")[1]),
               "source_state": f"results/{exp['sources'][name]}/{chips.name}/{name}/{c.parts[-2]}/{c.name}/last_state.pt",
               "source_state_sha256": _sha(c / "last_state.pt"), "home_check": checks[c],
               "test_fingerprints": {str(z): zr.fingerprint(p["ids"], p["npix"]) for z, p in parts.items()},
               "provenance": prov}
        (dest / "results.json").write_text(json.dumps(rec, indent=1))
    shutil.rmtree(parts_dir)
    shutil.rmtree(scratch, ignore_errors=True)
    print(f"{name}: {len(cells)} models on {len(zones)} zones written to {out}", flush=True)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-e", "--experiment", default=str(HERE / "experiment.yaml"))
    p.add_argument("--chips", required=True)
    p.add_argument("--arms", nargs="+")
    p.add_argument("--k", type=int, nargs="*")
    p.add_argument("--batch", type=int, default=4, help="chips per batch")
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--probe", type=int, default=0, help="time this many chips of the smallest zone, write nothing")
    p.add_argument("--machine", default="hub", help="recorded by the host name; accepted for scripts/cluster/submit.sh")
    p.add_argument("--scratch", default=str(REPO / "data" / "scratch"))
    args = p.parse_args(argv)
    import yaml

    from gfm4agri.pipeline.config import resolve_split

    zr = zone_runner()
    zr._fast_filter()
    exp = yaml.safe_load(Path(args.experiment).read_text())
    chips = Path(args.chips) if Path(args.chips).is_absolute() else REPO / args.chips
    split_dir = resolve_split(chips, None)
    L = zr.Layout(chips, split_dir)
    for a in args.arms or exp["arms"]:
        run_arm(a, args, exp, zr, L, chips, split_dir)


if __name__ == "__main__":
    main()
