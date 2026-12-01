"""One definition of the contact-rich insertion task, shared by every method.

This mirrors the settings of the published controller comparison
(results/controller_comparison/*/trials.json, run by
evaluation/compare_force_methods.py) so that demonstrations, learned policies
and the classical controller are run under identical conditions:

    control_dt 5 ms (200 Hz), timeout 30 s, force abort 30 N, goal depth 40 mm,
    success = first peg/table contact (seat_on_table), command depth capped
    1 mm past the goal along the *estimated* socket axis, lateral tolerance
    0.5 mm, contact controller drive 2.5 N.

Starts: 1 mm above the entrance, uniform radial offset 0.75-2.5 mm in a uniform
direction, uniform tilt 1-5 degrees about a uniform horizontal axis.

Biased estimate: the controller is told the socket is where the misaligned
peg starts, i.e. its estimated entrance frame is the start's lateral offset
and tilt applied to the true entrance. Contact with the chamfer corrects the
error. The learned policy receives the same estimate (observe() key
socket_estimate_pose); the true socket_pose is for evaluation only.

This module deliberately leaves controllers/direct_insertion.py,
controllers/contact_insertion.py and controllers/alignment.py untouched:
evaluation/controller_comparison.py checks their hashes before reusing the
published reports.
"""

import numpy as np
from pydrake.all import AngleAxis, RigidTransform, RotationMatrix

from controllers.contact_insertion import ContactInsertionController
from controllers.direct_insertion import DirectInsertionEnv, run_episode
from controllers.force_task_spec import (  # noqa: F401  (re-exported)
    CONTROLLER_METHODS, FORCE_TASK, ForceTaskConfig, sample_force_reset,
)


class ForceTaskEnv(DirectInsertionEnv):
    """DirectInsertionEnv configured as the force task; observe() adds the estimate."""

    def __init__(self, meshcat=None, config=FORCE_TASK):
        super().__init__(meshcat)
        self.task_config = config
        self.control_dt = config.control_dt
        self.timeout = config.timeout
        self.force_limit = config.force_limit
        self.goal_depth = config.goal_depth
        self.lateral_tolerance = config.lateral_tolerance
        self.require_lateral_alignment = False
        self.seat_on_table = True
        self.command_depth_margin = config.command_depth_margin
        self.socket_estimate_pose = RigidTransform(self.X_WS)

    def estimated_socket(self, reset):
        """Biased entrance estimate for a reset: its offset and tilt."""
        vector = np.asarray(reset.get("rotation_offset", (0.0, 0.0, 0.0)), dtype=float)
        angle = float(np.linalg.norm(vector))
        rotation = self.tip_rotation
        if angle > 1e-12:
            rotation = RotationMatrix(AngleAxis(angle, vector / angle)) @ rotation
        offset = np.asarray(reset.get("lateral_offset", (0.0, 0.0)), dtype=float)
        return RigidTransform(rotation, self.socket_entrance + np.r_[offset, 0.0])

    def begin_trial(self, reset):
        """Set the estimate and the command-depth cap for one trial."""
        self.socket_estimate_pose = self.estimated_socket(reset)
        self.command_limit_pose = self.socket_estimate_pose
        return self.socket_estimate_pose

    def observe(self):
        info = super().observe()
        info["socket_estimate_pose"] = self.socket_estimate_pose.GetAsMatrix4()
        return info


class ContactInsertionExpert:
    """Our act(obs)/reset() interface around Cameron's ContactInsertionController.

    The wrapped controller sees only tip_pose, command_pose and contact_wrench
    (as in compare_force_methods.SensorInterface) plus the biased estimate.
    It is rebuilt for each trial in begin_trial(). For demonstrations it also
    logs the previous command it received and its internal phase/mode per step.
    """

    MODES = {"insert": 0, "unload": 1, "dither": 2}
    PHASES = {"insert": 0, "approach": 1}

    def __init__(self, env, method="anisotropic"):
        if set(method.split("+")) - set(CONTROLLER_METHODS):
            raise ValueError(f"unknown contact controller method {method!r}")
        self.env = env
        self.method = method
        self.controller = None
        self.log = None

    def begin_trial(self, estimate):
        env = self.env
        self.controller = ContactInsertionController(
            env.control_dt, estimate, env.goal_depth + env.command_depth_margin,
            self.method, insertion_force=env.task_config.insertion_force,
            seating_depth=env.goal_depth)

    def reset(self):
        self.controller.reset()
        self.log = {"previous_command_pose": [], "expert_mode": [], "expert_phase": []}

    def act(self, obs):
        self.log["previous_command_pose"].append(np.asarray(obs["command_pose"]).copy())
        command = self.controller.act({key: obs[key] for key in (
            "tip_pose", "command_pose", "contact_wrench")})
        self.log["expert_mode"].append(self.MODES.get(self.controller.mode, -1))
        self.log["expert_phase"].append(self.PHASES.get(self.controller.phase, -1))
        return command

    @property
    def recoveries(self):
        return self.controller.recoveries if self.controller else 0


def run_force_episode(env, controller, reset, record=False):
    """One trial of the force task for any controller (expert or learned).

    Sets the trial's estimate and command cap, rebuilds the classical
    controller if that is what runs, then calls run_episode.
    """
    estimate = env.begin_trial(reset)
    if hasattr(controller, "begin_trial"):
        controller.begin_trial(estimate)
    return run_episode(env, controller, reset["start_gap"],
                       tuple(reset.get("lateral_offset", (0.0, 0.0))),
                       record=record,
                       rotation_offset=tuple(reset.get("rotation_offset", (0.0, 0.0, 0.0))))
