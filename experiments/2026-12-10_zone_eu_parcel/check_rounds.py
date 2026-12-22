"""Do long loader rounds reproduce a fit exactly? A 24-update TerraMind fit on EE_2021_rev_mini through Lightning, with
one-pass rounds twice (the control) and long rounds once: every batch hashed, every loss compared (22 December 2026).

    poetry run python experiments/2026-12-10_zone_eu_parcel/check_rounds.py     # from the repository root, on a GPU
"""
import hashlib, sys, warnings, logging
warnings.filterwarnings("ignore")
sys.path[:0] = ["experiments/2026-12-10_zone_eu_parcel", "src"]
from pathlib import Path
import numpy as np, torch, lightning.pytorch as pl
import parcel_task as pt
from gfm4agri.pipeline.config import resolve_split
from gfm4agri.benchmark.segmentation_data import EuroCropsSegDataModule
logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
R = Path("data/eurocrops_chips/EE_2021_rev_mini"); C = Path("data/embeddings/terramind_v1_large_s2s1/EE_2021_rev_mini")
B = "terramind_v1_large_s2s1"; W = 4

def fit(long, dev):
    pl.seed_everything(0, workers=True)
    dm = pt.ParcelCachedDataModule(R, C, batch_size=1, num_workers=W, split_dir=resolve_split(R)); dm.setup("fit")
    probe = EuroCropsSegDataModule(R, B, normalisation="chips", batch_size=1, num_workers=0, augment=False, split_dir=resolve_split(R))
    net = pt.build_token_features(B, class_names=dm.class_names, bands=probe.bands, n_timesteps=probe.n_timesteps,
                                  channel_list=dm.cache["channel_list"], ignore_index=dm.ignore_index, head_dropout=0.1)
    ds = dm.train_dataset
    where, px = {}, {}
    for i, c in enumerate(ds.chip_ids):
        m = pt._read_int(str(ds.label_dir / f"{c}.mask.tif")); p = pt._read_int(str(ds.label_dir / f"{c}.parcels.tif"))
        u, n = np.unique(p[(m >= 0) & (p > 0)], return_counts=True)
        for a, k in zip(u[n > 30][:3], n[n > 30][:3]):
            where.setdefault(int(a), []).append(i); px[int(a)] = px.get(int(a), 0) + int(k)
    ids = np.array(sorted(where))[:26]
    s = pt.ParcelBatchSampler(ids, [np.array(where[int(i)]) for i in ids], batch_size=8, seed=0)   # 3 updates a pass
    if long: s.long_rounds(500, num_workers=W, n_variants=pt.n_flips(ds))
    dm.batch_sampler = s
    val = np.array(sorted({int(v) for c in dm.val_dataset.chip_ids for v in np.unique(pt._read_int(str(dm.val_dataset.label_dir / f"{c}.parcels.tif"))) if v > 0}))
    task = pt.ParcelTask(net, dm.class_names, lr=1e-4, weight_decay=0.05, hidden=(512, 256), dropout=0.2, train_ids=ids,
                         train_pixels=np.array([px[int(i)] for i in ids]), eval_ids={"val": val}, whole_parcels=True)
    H, Ls, V = [], [], []
    class Rec(pl.Callback):
        def on_train_batch_start(self, tr, m, b, i):
            h = hashlib.sha1()
            for k in ("image", "mask", "parcels"): h.update(b[k].cpu().contiguous().numpy().tobytes())
            H.append(h.hexdigest()[:10])
        def on_train_batch_end(self, tr, m, o, b, i): Ls.append(float(o["loss"]))
        def on_validation_end(self, tr, m): V.append(float(tr.callback_metrics["val/loss"]))
    pl.Trainer(accelerator="gpu", devices=1, precision="16-mixed", max_steps=24, max_epochs=-1, val_check_interval=10,
               check_val_every_n_epoch=None, callbacks=[Rec()], logger=False, enable_checkpointing=False,
               deterministic="warn", enable_progress_bar=False, num_sanity_val_steps=0, use_distributed_sampler=False,
               enable_model_summary=False).fit(task, datamodule=dm)
    return H, Ls, V
out = {n: fit(l, 0) for n, l in (("old", False), ("old again", False), ("new", True))}
o = out["old"]
for n, (H, L, V) in out.items():
    first = next((i for i, (a, b) in enumerate(zip(L, o[1])) if a != b), None)
    print(f"{n}: {len(H)} updates ({len(set(H))} distinct); batches equal to old: {sum(a == b for a, b in zip(H, o[0]))}; first loss that differs: update {first}; "
          f"losses {[round(x, 5) for x in L[:4]]} ... {[round(x, 5) for x in L[-2:]]}; val {V}", flush=True)
