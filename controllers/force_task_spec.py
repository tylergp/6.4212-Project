"""Numpy-only parameters and start sampler of the force insertion task.

Kept free of Drake imports so dataset tools, trial generation and tests can
use it; controllers/force_task.py builds the simulation side on top of it.
"""

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class ForceTaskConfig:
    control_dt: float = 0.005
    timeout: float = 30.0
    force_limit: float = 30.0
    goal_depth: float = 0.040
    lateral_tolerance: float = 0.0005
    command_depth_margin: float = 0.001
    insertion_force: float = 2.5
    start_gap: float = 0.001
    offset_range: tuple = (0.00075, 0.0025)
    tilt_range_deg: tuple = (1.0, 5.0)

    def to_dict(self):
        return {k: (list(v) if isinstance(v, tuple) else v)
                for k, v in asdict(self).items()}


FORCE_TASK = ForceTaskConfig()
CONTROLLER_METHODS = ("rcc", "anisotropic", "unload", "dither", "guided_search")


def sample_force_reset(rng, config=FORCE_TASK, offset_range=None, tilt_range_deg=None):
    """Same distribution as controllers.alignment.sample_alignment_reset.

    (Uniform radius and direction for the offset; uniform tilt magnitude and
    axis direction.) The draw order matches it, so a seed gives the same
    starts as compare_force_methods.py with the same seed.
    """
    lo, hi = offset_range or config.offset_range
    tlo, thi = np.deg2rad(tilt_range_deg or config.tilt_range_deg)
    radius = rng.uniform(lo, hi)
    angle = rng.uniform(0, 2 * np.pi)
    tilt = rng.uniform(tlo, thi)
    tilt_axis = rng.uniform(0, 2 * np.pi)
    rng.uniform(0, 0)  # target-error radius draw of sample_alignment_reset (unused)
    rng.uniform(0, 2 * np.pi)  # target-error angle draw (unused)
    return {
        "start_gap": float(config.start_gap),
        "lateral_offset": (float(radius * np.cos(angle)), float(radius * np.sin(angle))),
        "rotation_offset": (float(tilt * np.cos(tilt_axis)),
                            float(tilt * np.sin(tilt_axis)), 0.0),
    }
