"""``load_arm`` of ``src/gfm4agri/pipeline/config.py``, copied with one change: a frozen encoder of the
Sentinel-2 stack may be fitted end to end when its spec asks for it.

The core sends every frozen Sentinel-2 encoder through the feature cache, which stores every selected layer on one
grid. AgriFM's four levels lie on four grids (56, 28, 14 and 7 cells across), so its arm runs end to end with the
encoder frozen; ``SemanticSegmentationTask`` freezes it as it does for the cache route's end-to-end model.
"""

from __future__ import annotations

from pathlib import Path

from gfm4agri.pipeline.config import CONFIGS, _yaml

#: Frozen encoders fitted end to end rather than from a feature cache.
END_TO_END_FROZEN = {"agrifm_s2"}


def load_arm(name: str, configs: Path = CONFIGS, search: list[Path] | None = None) -> dict:
    """``<dir>/<name>.yaml`` from the first of ``search`` holding it (default the core's
    ``configs/arms/``), checked against the backbone registry."""
    from gfm4agri.benchmark.backbones import get_backbone

    dirs = search or [Path(configs) / "arms"]
    path = next((d / f"{name}.yaml" for d in dirs if (d / f"{name}.yaml").exists()), None)
    if path is None:
        raise FileNotFoundError(f"arm {name!r} not found in {[str(d) for d in dirs]}")
    arm = _yaml(path)
    arm["_file"] = str(path)
    spec = get_backbone(arm["model"]["backbone"])
    # A model trained from scratch has nothing frozen to cache: the stack is fitted end to end.
    if spec.scratch or spec.name in END_TO_END_FROZEN:          # changed: AgriFM is fitted end to end
        want = "end_to_end"
    else:
        want = "cache" if spec.representation == "s2_monthly" else "raster"
    if arm["route"] != want:
        raise ValueError(f"arm {name}: route {arm['route']!r}, but {spec.name} needs {want!r}")
    if spec.scratch and arm["data"]["normalisation"] != "chips":
        raise ValueError(f"arm {name}: {spec.name} has no pretraining statistics; use 'chips'")
    return arm
