"""The parcel classification head and its fit: one parcel vector in, one crop class out.

**The head** is the crop-only workflow's per-pixel MLP (``gfm4agri.benchmark.decoders.PixelMLPDecoder``: hidden layers
of 512 and 256, each followed by ReLU, batch normalisation and dropout, then a linear layer to the classes), applied to
a parcel's vector instead of a pixel's. A token-grid arm's vector holds four encoder layers of ``months x width``
features (49,152 for TerraMind and THOR, 61,440 for Prithvi); as in the crop-only workflow, each layer is first
squeezed to 768 features by the core's ``ChannelBottleneck`` (here a linear layer without bias, batch normalisation
and GELU, the 1 x 1 convolution of the core on a vector), and the four squeezed layers are concatenated into the MLP.

**The fit**: inputs standardised with the statistics of every training parcel (no label is used for them; NaN, a
channel never observed, enters at the mean), cross-entropy with each parcel counted once, AdamW at a constant rate,
shuffled batches from a generator seeded by the cell's seed, ``epochs`` passes over the drawn parcels, and the state
of lowest validation loss over all validation parcels kept for the test. The test parcels are scored by the core's
``score_parcels``, the same per-class F1, Macro-F1, accuracy and kappa as the crop-only workflow's parcel scores.
"""

from __future__ import annotations

import copy
import time

import numpy as np
import torch
from torch import nn

__all__ = ["ParcelHead", "fit_cell"]

RULE = "the parcel's frozen features averaged over its labelled pixels in the test chips, classified by an MLP"


class ParcelHead(nn.Module):
    def __init__(self, channel_list: list[int], n_classes: int, *, hidden=(512, 256), dropout: float = 0.2,
                 bottleneck: int | None = None) -> None:
        super().__init__()
        self.channel_list = [int(c) for c in channel_list]
        if bottleneck:
            self.squeeze = nn.ModuleList(nn.Sequential(nn.Linear(c, bottleneck, bias=False),
                                                       nn.BatchNorm1d(bottleneck), nn.GELU())
                                         for c in self.channel_list)
            c = bottleneck * len(self.channel_list)
        else:
            self.squeeze = None
            c = sum(self.channel_list)
        layers = []
        for h in hidden:
            layers += [nn.Linear(c, h), nn.ReLU(), nn.BatchNorm1d(h), nn.Dropout(dropout)]
            c = h
        self.mlp = nn.Sequential(*layers)
        self.out = nn.Linear(c, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.squeeze is not None:
            x = torch.cat([s(p) for s, p in zip(self.squeeze, torch.split(x, self.channel_list, dim=1))], dim=1)
        return self.out(self.mlp(x))


def _stats(x: np.ndarray, chunk: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel mean and standard deviation over the rows, ignoring NaN, in chunks (float64)."""
    c = x.shape[1]
    s, s2, n = np.zeros(c), np.zeros(c), np.zeros(c)
    for i in range(0, len(x), chunk):
        b = np.asarray(x[i:i + chunk], np.float64)
        f = np.isfinite(b)
        b = np.where(f, b, 0.0)
        s += b.sum(0)
        s2 += (b * b).sum(0)
        n += f.sum(0)
    n = np.maximum(n, 1)
    mu = s / n
    sd = np.sqrt(np.maximum(s2 / n - mu * mu, 0.0))
    sd[sd < 1e-6] = 1.0
    return mu.astype(np.float32), sd.astype(np.float32)


class _Rows:
    """Rows of a float16 matrix, standardised on the device batch by batch (the matrix on the GPU when it fits)."""

    def __init__(self, x: np.ndarray, mu: np.ndarray, sd: np.ndarray, device: torch.device) -> None:
        t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float16))
        fits = device.type == "cuda" and t.numel() * 2 < 0.6 * torch.cuda.mem_get_info(device)[0]
        self.x = t.to(device) if fits else t.pin_memory() if device.type == "cuda" else t
        self.mu, self.sd = torch.from_numpy(mu).to(device), torch.from_numpy(sd).to(device)
        self.device = device

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, idx: torch.Tensor) -> torch.Tensor:
        b = self.x[idx.to(self.x.device)].to(self.device, non_blocking=True).float()
        return torch.nan_to_num((b - self.mu) / self.sd, nan=0.0)


@torch.no_grad()
def _predict(net: nn.Module, rows: _Rows, batch: int = 4096) -> np.ndarray:
    net.eval()
    out = []
    for i in range(0, len(rows), batch):
        idx = torch.arange(i, min(i + batch, len(rows)))
        out.append(torch.softmax(net(rows[idx]), dim=1).float().cpu())
    return torch.cat(out).numpy()


def fit_cell(feats: dict, keep: np.ndarray, channel_list: list[int], class_names: list[str], cfg: dict, *,
             seed: int, device: str | None = None, log=print) -> dict:
    """Train on the drawn training parcels, keep the state of lowest validation loss, score the test parcels.

    ``feats[split]`` holds ``ids``, ``X`` (float16), ``npix`` and ``ref`` of the split's parcels (:mod:`pooling`).
    Returns the record of the cell: history, best epoch, parcel scores, and the test predictions under ``_pred``.
    """
    from gfm4agri.benchmark.parcel_metrics import score_parcels

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_classes = len(class_names)
    tr, va, te = feats["train"], feats["val"], feats["test"]
    sel = np.isin(tr["ids"], keep)
    mu, sd = _stats(tr["X"])                             # every training parcel: no label needed
    x_tr = _Rows(np.asarray(tr["X"])[sel], mu, sd, device)
    y_tr = torch.from_numpy(tr["ref"][sel]).to(device)
    x_va, y_va = _Rows(va["X"], mu, sd, device), torch.from_numpy(va["ref"]).to(device)
    x_te = _Rows(te["X"], mu, sd, device)
    h = cfg["head"]
    net = ParcelHead(channel_list, n_classes, hidden=tuple(h["hidden"]), dropout=float(h["dropout"]),
                     bottleneck=h.get("bottleneck") if len(channel_list) > 1 else None).to(device)
    o = cfg["optim"]
    opt = torch.optim.AdamW(net.parameters(), lr=float(o["lr"]), weight_decay=float(o["weight_decay"]))
    loss_fn = nn.CrossEntropyLoss()
    bs, epochs = int(h["batch_size"]), int(cfg["epochs"])
    gen = torch.Generator().manual_seed(seed)
    n_params = sum(p.numel() for p in net.parameters())
    present = np.unique(tr["ref"][sel])
    log(f"  {int(sel.sum())} training parcels of {len(sel)} ({len(present)} classes), {len(y_va)} validation, "
        f"{len(te['ids'])} test; {n_params / 1e6:.2f} M parameters; batch {bs}, {epochs} epochs, "
        f"{len(x_tr) // bs} steps each")

    history, best, best_state = [], {"loss": float("inf"), "epoch": None}, None
    t0 = time.time()
    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(len(x_tr), generator=gen)
        tot, n = 0.0, 0
        for i in range(0, len(perm) - bs + 1, bs):          # whole batches only: batch norm needs two or more
            idx = perm[i:i + bs]
            loss = loss_fn(net(x_tr[idx]), y_tr[idx.to(device)])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += float(loss.detach()) * len(idx)
            n += len(idx)
        p_va = _predict(net, x_va)
        v_loss = float(nn.functional.nll_loss(torch.log(torch.from_numpy(p_va).clamp_min(1e-12)),
                                              y_va.cpu()))
        v_f1 = score_parcels(p_va, va["ref"], class_names)["macro_f1"]
        history.append({"epoch": ep, "train_loss": tot / max(n, 1), "val_loss": v_loss, "val_macro_f1": v_f1})
        if v_loss < best["loss"]:
            best = {"loss": v_loss, "epoch": ep, "val_macro_f1": v_f1}
            best_state = copy.deepcopy(net.state_dict())
        if ep in (1, 5, 10, 20, 30, 40, epochs):
            log(f"  epoch {ep}: train loss {tot / max(n, 1):.3f}, val loss {v_loss:.3f}, val Macro-F1 {v_f1:.3f}")
    fit_s = time.time() - t0
    net.load_state_dict(best_state)
    p_te = _predict(net, x_te)
    metrics = score_parcels(p_te, te["ref"], class_names)
    metrics["rule"] = RULE
    log(f"  best epoch {best['epoch']} (val loss {best['loss']:.3f}, val Macro-F1 {best['val_macro_f1']:.3f}); "
        f"test parcel Macro-F1 {metrics['macro_f1']:.3f}, accuracy {metrics['accuracy']:.3f}")
    return {"best_epoch": best["epoch"], "best_val_loss": best["loss"], "best_val_macro_f1": best["val_macro_f1"],
            "history": history, "params": n_params, "fit_seconds": round(fit_s, 1),
            "n_parcels": {"train_drawn": int(sel.sum()), "train_all": int(len(sel)), "val": int(len(y_va)),
                          "test": int(len(te["ids"]))},
            "standardisation": "every training parcel's vector, per channel; NaN at the mean",
            "parcel_metrics": metrics,
            "_pred": {"parcel_id": te["ids"], "ref": te["ref"], "pred": p_te.argmax(1).astype(np.int16),
                      "prob": p_te.astype(np.float16), "npix": te["npix"]}}
