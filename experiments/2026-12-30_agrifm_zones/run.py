"""Entry script: AgriFM on the zone and EU label samples of ``experiments/2026-12-10_zone_eu_parcel``.

The runner, the label draws, the parcel classifier, the training and the scoring are that experiment's own files,
imported and not copied, so AgriFM is fitted and scored by the code that fitted the other patch models. The encoder and
its projection neck come from ``experiments/2026-12-09_agrifm_frozen``. ``apply_overrides`` adds what joins the two:

* **The cache.** AgriFM's four levels lie on four grids, and the core's feature cache holds one. ``AgriFMFlatten``, a
  neck without weights, writes the levels one after the other into a single vector per chip, which the cache stores as
  one layer of 1 x 1 cells; ``AgriFMPyramidFromFlat`` cuts the vector back into the four levels and applies the same
  projections as before. The first counts as frozen and the second as trainable, so the cache point lies between them.
* **The arm file** is read from ``arms_run/`` (the core tests check an ``arms/`` folder against the core registry, which
  does not hold AgriFM).

The command line is the zone experiment's:

    poetry run python experiments/2026-12-30_agrifm_zones/run.py -e experiments/2026-12-30_agrifm_zones/pilot.yaml \\
        --chips data/eurocrops_chips/EU_2021_zones9_mini [--dry-run]
    CPUS=16 bash scripts/cluster/submit.sh experiments/2026-12-30_agrifm_zones/experiment.yaml EU_2021_zones9 \\
        agrifm_s2@EU agrifm_s2@21 ...
"""

from __future__ import annotations

import dataclasses
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / "pyproject.toml").exists())
ZONES = REPO / "experiments" / "2026-12-10_zone_eu_parcel"
AGRIFM = REPO / "experiments" / "2026-12-09_agrifm_frozen"
for p in (REPO / "src", AGRIFM, ZONES):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import torch  # noqa: E402
from terratorch.models.necks import Neck  # noqa: E402

import agrifm_arm  # noqa: E402

#: The four levels on a 224 x 224 chip: channels and cells across.
LEVELS = ((384, 56), (512, 28), (512, 14), (1024, 7))
SIZES = [c * g * g for c, g in LEVELS]
#: Bytes of one chip and variant in float16, in GB, for the runner's check of the free disk space.
CACHE_GB = 2 * sum(SIZES) / 1e9


class AgriFMFlatten(Neck):
    """The four levels as one map of 1 x 1 cells, level after level. No weights."""

    def __init__(self, channel_list: list[int]) -> None:
        super().__init__(list(channel_list))
        if list(channel_list) != [c for c, _ in LEVELS]:
            raise ValueError(f"levels of {channel_list} channels, expected {[c for c, _ in LEVELS]}")

    def forward(self, features: list[torch.Tensor], **kwargs) -> list[torch.Tensor]:
        got = [tuple(f.shape[1:]) for f in features]
        if got != [(c, g, g) for c, g in LEVELS]:
            raise ValueError(f"levels of shape {got}, expected {LEVELS}")
        return [torch.cat([f.flatten(1) for f in features], dim=1)[:, :, None, None]]

    def process_channel_list(self, channel_list: list[int]) -> list[int]:
        return [sum(SIZES)]


class AgriFMPyramidFromFlat(agrifm_arm.AgriFMPyramid):
    """``AgriFMPyramid`` on the vector of :class:`AgriFMFlatten`."""

    def __init__(self, channel_list: list[int], out_channels: list[int] | None = None) -> None:
        if list(channel_list) != [sum(SIZES)]:
            raise ValueError(f"expected one map of {sum(SIZES)} channels, got {channel_list}")
        super().__init__([c for c, _ in LEVELS], out_channels)

    def forward(self, features: list[torch.Tensor], **kwargs) -> list[torch.Tensor]:
        parts = torch.split(features[0].flatten(1), SIZES, dim=1)
        return super().forward([x.unflatten(1, (c, g, g)) for x, (c, g) in zip(parts, LEVELS)], **kwargs)


def _model_args(bands: list[str], n_timesteps: int) -> dict:
    args = agrifm_arm._model_args(bands, n_timesteps)
    return args | {"necks": [{"name": "AgriFMFlatten"},
                             {"name": "AgriFMPyramidFromFlat", "out_channels": agrifm_arm.PYRAMID_OUT}]}


def load_zone_run():
    """The zone experiment's ``run.py`` under its own module name (this file is called ``run.py`` too)."""
    if "zone_run" in sys.modules:
        return sys.modules["zone_run"]
    spec = importlib.util.spec_from_file_location("zone_run", ZONES / "run.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["zone_run"] = mod
    spec.loader.exec_module(mod)
    return mod


def apply_overrides():
    """Register AgriFM with its cacheable necks and let the zone runner find its arm; returns the runner."""
    from terratorch.registry import TERRATORCH_NECK_REGISTRY

    from gfm4agri.benchmark import backbones, cached

    agrifm_arm.register()
    for neck in (AgriFMFlatten, AgriFMPyramidFromFlat):
        if neck.__name__ not in TERRATORCH_NECK_REGISTRY:
            TERRATORCH_NECK_REGISTRY.register(neck)
    # Without this the core would take the untrained projections for frozen ones and store their output.
    cached.TRAINABLE_NECKS.add("AgriFMPyramidFromFlat")
    backbones.BACKBONES["agrifm_s2"] = dataclasses.replace(agrifm_arm.SPEC, model_args=_model_args)

    zone_run = load_zone_run()
    zone_run.CACHE_GB_PER_CHIP["agrifm_s2"] = CACHE_GB
    if not getattr(zone_run, "_agrifm", False):
        core_arm_dirs = zone_run.arm_dirs
        zone_run.arm_dirs = lambda *a, **kw: [HERE / "arms_run", *core_arm_dirs(*a, **kw)]
        zone_run._agrifm = True
    return zone_run


if __name__ == "__main__":
    apply_overrides().main()
