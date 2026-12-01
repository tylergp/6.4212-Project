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


class CommandPerturbation:
    """Smooth, bounded random nudges added to executed commands (DART-style).

    An Ornstein-Uhlenbeck process (time constant tau) passed through a
    first-order low-pass filter (time constant smoothing), scaled so the
    filtered offset o(t) has stationary standard deviation sigma per component: world-frame translation
    (translation_std on x/y, axial_factor times that on z; 0 by default, since
    axial motion in contact is force-controlled) and a small world-frame
    rotation vector (rotation_std_deg about x/y, none about the peg's axis).

    Each step the executed command is the expert's command plus the
    *increment* o(t) - o(t - dt). The expert always works from the executed
    command (its normal reference), so the increments accumulate into an offset
    of about o(t): bounded by sigma and mean-reverting. The recorded label is
    the expert's command from the actual, perturbed state, the same relabeling
    as in DAgger.
    """

    def __init__(self, translation_std=0.00015, rotation_std_deg=0.15, tau=0.3,
                 axial_factor=0.0, smoothing=0.15):
        self.std = np.r_[translation_std, translation_std, axial_factor * translation_std,
                         np.deg2rad(rotation_std_deg), np.deg2rad(rotation_std_deg), 0.0]
        self.tau = float(tau)
        self.smoothing = float(smoothing)
        # Low-passing an OU process of std s gives std s * sqrt(tau / (tau + smoothing)).
        self._input_std = self.std * np.sqrt((self.tau + self.smoothing) / self.tau)
        self.reset(np.random.default_rng(0))

    def to_dict(self):
        return {"translation_std_m": float(self.std[0]),
                "axial_std_m": float(self.std[2]),
                "rotation_std_deg": float(np.rad2deg(self.std[3])), "tau_s": self.tau,
                "smoothing_s": self.smoothing,
                "mode": "increments of an OU offset, expert reference = executed command"}

    def reset(self, rng):
        self.rng = rng
        self._raw = np.zeros(6)
        self.state = np.zeros(6)  # filtered offset; ramps up from zero over ~tau

    def step(self, dt):
        a = np.exp(-dt / self.tau)
        self._raw = (a * self._raw
                     + np.sqrt(1.0 - a * a) * self._input_std * self.rng.standard_normal(6))
        self.state = self.state + (1.0 - np.exp(-dt / self.smoothing)) * (self._raw - self.state)
        return self.state

    def apply(self, pose, dt):
        """Copy of a 4x4 world pose nudged by this step's noise increment."""
        from learning.pose_utils import so3_exp
        previous = self.state.copy()
        delta = self.step(dt) - previous
        out = np.array(pose, dtype=float)
        out[:3, 3] += delta[:3]
        out[:3, :3] = so3_exp(delta[3:]) @ out[:3, :3]
        return out
