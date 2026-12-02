"""Numpy-only parameters and start sampler of the alignment task.

The alignment task is the first phase of controllers/overall_controller.py:
the peg starts 20-30 mm to the side of the socket, tilted 3-10 degrees, at a
10 mm hover height above the entrance, and must settle upright over the
*estimated* entrance (position within 0.05 mm, height within 0.15 mm,
rotation within 0.25 degrees, nearly at rest, held 0.2 s). The estimate has a
fixed per-trial radial bias of 0.6-1.0 mm from the true entrance, which the
later insertion phase has to absorb. Settings match the overall controller's
alignment phase (200 Hz, 20 mm/s, 15 s), so an alignment policy can later be
chained with the 200 Hz force-insertion policy.

Kept free of Drake imports; controllers/alignment_task.py builds the
simulation side on top of Daniel's AlignmentEnv.
"""

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class AlignmentTaskConfig:
    control_dt: float = 0.005  # 200 Hz, as in overall_controller.py
    timeout: float = 15.0  # ALIGNMENT_TIMEOUT_S in overall_controller.py
    max_speed: float = 0.020  # ALIGNMENT_SPEED_MM_S
    height: float = 0.010  # DEFAULT_HEIGHT_MM
    offset_range: tuple = (0.020, 0.030)  # DEFAULT_START_OFFSET_RANGE_MM
    tilt_range_deg: tuple = (3.0, 10.0)  # DEFAULT_START_TILT_RANGE_DEG
    target_error_range: tuple = (0.0006, 0.0010)  # radial bias of the estimate

    def to_dict(self):
        return {k: (list(v) if isinstance(v, tuple) else v)
                for k, v in asdict(self).items()}


ALIGNMENT_TASK = AlignmentTaskConfig()


def sample_alignment_task_reset(rng, config=ALIGNMENT_TASK, offset_range=None,
                                tilt_range_deg=None, target_error_range=None):
    """Same draws, in the same order, as controllers.alignment.sample_alignment_reset."""
    start_radius = rng.uniform(*(offset_range or config.offset_range))
    start_angle = rng.uniform(0, 2 * np.pi)
    tilt = rng.uniform(*np.deg2rad(tilt_range_deg or config.tilt_range_deg))
    tilt_axis = rng.uniform(0, 2 * np.pi)
    error_radius = rng.uniform(*(target_error_range or config.target_error_range))
    error_angle = rng.uniform(0, 2 * np.pi)
    return {
        "start_gap": float(config.height),
        "lateral_offset": (float(start_radius * np.cos(start_angle)),
                           float(start_radius * np.sin(start_angle))),
        "rotation_offset": (float(tilt * np.cos(tilt_axis)),
                            float(tilt * np.sin(tilt_axis)), 0.0),
        "target_offset": (float(error_radius * np.cos(error_angle)),
                          float(error_radius * np.sin(error_angle))),
    }
