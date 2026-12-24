"""The runner's job entries and its staging of chips to the scratch."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / "pyproject.toml").exists())
sys.path[:0] = [str(HERE), str(REPO / "src")]

import run  # noqa: E402

EXP = {"arms": ["a", "b"], "pools": ["11", "21", "EU"]}


def test_job_entries():
    assert run.parse_jobs(EXP, None) == [("a", ["11", "21", "EU"]), ("b", ["11", "21", "EU"])]
    assert run.parse_jobs(EXP, ["a@21+11", "b@EU", "b"]) == [("a", ["21", "11"]), ("b", ["EU"]),
                                                            ("b", ["11", "21", "EU"])]
    assert run.parse_jobs(EXP, ["a@21,11"]) == [("a", ["21", "11"])]
    with pytest.raises(SystemExit):
        run.parse_jobs(EXP, ["a@24"])
    with pytest.raises(SystemExit):
        run.parse_jobs(EXP, ["c@21"])


def test_stage_follows_links(tmp_path):
    parent = tmp_path / "XX_2021_transfer" / "chips"
    parent.mkdir(parents=True)
    root = tmp_path / "set"
    (root / "chips").mkdir(parents=True)
    for f in ("manifest.json", "s1_rtc.json", "chip_parcels.parquet"):
        (root / f).write_text(f)
    for cid in ("XX_1_1", "XX_1_2"):
        for s in ("_merged.tif", "_s1rtc.tif"):
            (parent / f"{cid}{s}").write_bytes(f"{cid}{s}".encode())
            os.symlink(os.path.relpath(parent / f"{cid}{s}", root / "chips"), root / "chips" / f"{cid}{s}")
        for s in (".mask.tif", ".parcels.tif"):
            (root / "chips" / f"{cid}{s}").write_bytes(f"own {cid}{s}".encode())
    dest = run.stage(root, ["XX_1_2"], tmp_path / "scratch" / "set", workers=2)
    got = sorted(p.name for p in (dest / "chips").iterdir())
    assert got == sorted(f"XX_1_2{s}" for s in run.STAGED)
    for s in run.STAGED:
        f = dest / "chips" / f"XX_1_2{s}"
        assert not f.is_symlink() and f.read_bytes() == (root / "chips" / f"XX_1_2{s}").read_bytes()
    assert (dest / "manifest.json").read_text() == "manifest.json"
    assert run.stage(root, ["XX_1_2"], dest, workers=2) == dest          # a second call finds them in place


def test_fingerprint_matches_saved_predictions(tmp_path):
    import numpy as np

    sets = {21: {"ids": np.array([3, 7, 9]), "ref": np.array([0, 1, 2]), "npix": np.array([10, 4, 6])},
            24: {"ids": np.array([5]), "ref": np.array([1]), "npix": np.array([8])}}
    prob = {z: np.full((len(s["ids"]), 3), 1 / 3) for z, s in sets.items()}
    run.save_predictions(tmp_path / "p.npz", sets, prob, {})
    fp = run._fingerprints_npz(tmp_path / "p.npz")
    assert fp == {str(z): run.fingerprint(s["ids"], s["npix"]) for z, s in sets.items()}
    assert run.fingerprint([3, 7, 9], [10, 4, 6]) != run.fingerprint([3, 7, 9], [10, 4, 5])


def test_transient_loader_failures():
    shm = RuntimeError("could not unlink the shared memory file /torch_1_2_3 : No such file or directory (2)")
    worker = RuntimeError("DataLoader worker (pid(s) 736774) exited unexpectedly")
    assert run.transient(shm) and run.transient(worker)
    try:
        try:
            raise shm
        except RuntimeError as inner:
            raise ValueError("wrapped") from inner
    except ValueError as outer:
        assert run.transient(outer)
    assert not run.transient(RuntimeError("CUDA out of memory"))
    assert not run.transient(ValueError("a parcel carries two classes"))


def test_fit_order():
    exp = {"draws": [0, 1], "budgets_k": [10, 250]}
    assert run.fits_of(exp, ["EU"]) == [("EU", 10, 0), ("EU", 250, 0), ("EU", 10, 1), ("EU", 250, 1)]
    exp["largest_k_first"] = True
    assert run.fits_of(exp, ["EU", "21"]) == [("EU", 250, 0), ("EU", 250, 1), ("EU", 10, 0), ("EU", 10, 1),
                                              ("21", 250, 0), ("21", 250, 1), ("21", 10, 0), ("21", 10, 1)]


def test_a_loader_failure_names_its_cause():
    """The last line of a real worker's error reaches the log; a one-line or empty error does not break it."""
    import torch

    class Broken(torch.utils.data.Dataset):
        def __len__(self):
            return 1

        def __getitem__(self, i):
            raise RuntimeError("unable to mmap 24 bytes")

    with pytest.raises(RuntimeError) as err:
        next(iter(torch.utils.data.DataLoader(Broken(), num_workers=1)))
    assert run.failure(err.value).startswith("Caught RuntimeError in DataLoader worker")
    assert run.failure(err.value).endswith("unable to mmap 24 bytes")
    assert run.failure(RuntimeError("one line")) == "one line"
    assert run.failure(RuntimeError()) == "RuntimeError"
