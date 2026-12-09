"""Entry script of the AgriFM experiment: the K-shot runner with AgriFM registered as a token-grid arm.

Nothing of the core is changed. ``apply_overrides`` imports ``agrifm_arm`` and calls its ``register``, which adds
the ``agrifm_s2`` backbone and the ``AgriFMPyramid`` neck to TerraTorch's registries and the ``agrifm_s2`` spec to
``gfm4agri.benchmark.backbones.BACKBONES``. The arm is fitted end to end with the encoder frozen: its pyramid has a
different grid at every level, which the feature cache of the other token-grid arms (one grid for all layers) does
not hold, and ``config_agrifm.load_arm``, a copy of the core's with that one change, accepts the route. The arm file
is in ``arms_run/``, put first on the arm search path, because the core tests check the arms of an experiment's
``arms/`` against the core registry, which does not hold AgriFM (as ``experiments/2026-10-14_unet_baseline`` does). The command line is that of scripts/run_kshot.py:

    poetry run python experiments/2026-12-09_agrifm_frozen/run.py \
        -e experiments/2026-12-09_agrifm_frozen/experiment.yaml --chips data/eurocrops_chips/EE_2021_rev_mini
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / "pyproject.toml").exists())
sys.path[:0] = [str(HERE), str(REPO / "src"), str(REPO / "scripts")]


def apply_overrides() -> None:
    """Register AgriFM, and let its frozen encoder be fitted end to end, before the runner looks anything up."""
    import agrifm_arm
    import config_agrifm
    import gfm4agri.pipeline.config as config
    import gfm4agri.pipeline.runner as runner

    agrifm_arm.register()
    # The runner imported ``load_arm`` and ``arm_dirs`` by name, so both references of each are replaced.
    config.load_arm = runner.load_arm = config_agrifm.load_arm
    core_arm_dirs = config.arm_dirs
    config.arm_dirs = runner.arm_dirs = (
        lambda experiment, configs=config.CONFIGS: [HERE / "arms_run", *core_arm_dirs(experiment, configs)])


if __name__ == "__main__":
    apply_overrides()
    import run_kshot

    run_kshot.main()
