"""The alignment task for behavior cloning, on top of Daniel's AlignmentEnv.

Settings are in controllers/alignment_task_spec.py and match the alignment
phase of controllers/overall_controller.py: 200 Hz control, 20 mm/s, 15 s,
10 mm hover height, starts 20-30 mm away and tilted 3-10 degrees, and an
estimated entrance biased 0.6-1.0 mm from the true one.

As in the force task, the classical controller (ClassicalAlignmentExpert) and
the learned policy aim at the *estimated* entrance; observe() exposes it as
socket_estimate_pose, and socket_pose is the true entrance (evaluation only),
the same convention as OverallEnv.

This file is new so that controllers/alignment.py, which
evaluation/controller_comparison.py hash-checks, stays unchanged.
"""

import numpy as np
from pydrake.all import RigidTransform

from controllers.alignment import AlignmentEnv, ClassicalAlignmentExpert
from controllers.alignment_task_spec import (  # noqa: F401  (re-exported)
    ALIGNMENT_TASK, AlignmentTaskConfig, sample_alignment_task_reset,
)
from controllers.direct_insertion import run_episode


class AlignmentTaskEnv(AlignmentEnv):
    """AlignmentEnv at the overall controller's alignment settings."""

    def __init__(self, meshcat=None, config=ALIGNMENT_TASK):
        super().__init__(meshcat)
        self.task_config = config
        self.control_dt = config.control_dt
        self.timeout = config.timeout
        self.max_speed = config.max_speed
        self.max_step_translation = self.max_speed * self.control_dt
        self.max_step_rotation = self.max_angular_speed * self.control_dt
        self._target_offset = (0.0, 0.0)
        self.socket_estimate_pose = RigidTransform(self.true_socket_pose)

    def estimated_socket(self, reset):
        offset = np.asarray(reset.get("target_offset", (0.0, 0.0)), dtype=float)
        return RigidTransform(self.tip_rotation, self.socket_entrance + np.r_[offset, 0.0])

    def begin_trial(self, reset):
        """Store the trial's estimate bias (used by the next reset) and return it."""
        self._target_offset = tuple(reset.get("target_offset", (0.0, 0.0)))
        return self.estimated_socket(reset)

    def reset(self, start_gap=0.010, lateral_offset=(0.003, 0.0),
              rotation_offset=(0.0, 0.0, 0.0), target_offset=None):
        if target_offset is None:
            target_offset = self._target_offset
        super().reset(start_gap=start_gap, lateral_offset=lateral_offset,
                      rotation_offset=rotation_offset, target_offset=target_offset)
        # AlignmentEnv stores the estimate in X_WS; keep it separately and make
        # socket_pose the physical truth, as OverallEnv does.
        self.socket_estimate_pose = RigidTransform(self.X_WS)
        self.X_WS = RigidTransform(self.true_socket_pose)
        return self._measure()[0]

    def observe(self):
        info = super().observe()
        info["socket_estimate_pose"] = self.socket_estimate_pose.GetAsMatrix4()
        return info

    def alignment_errors(self):
        """Final XY error to the estimated hover target (m) and rotation error (deg)."""
        info = self.observe()
        return (float(np.linalg.norm(info["alignment_position_error"][:2])),
                float(np.rad2deg(np.linalg.norm(info["alignment_rotation_error"]))))


class AlignmentExpert:
    """Our act(obs)/reset() interface around Daniel's ClassicalAlignmentExpert.

    Logs, per step, the command in force when observing (what a learned
    policy sees) and the expert's command (the label). With a
    CommandPerturbation (noise injection), the robot executes the expert's
    command plus a small smooth nudge; the expert keeps working from the
    executed command, as in the force task.
    """

    def __init__(self, env, perturbation=None):
        self.env = env
        self.expert = ClassicalAlignmentExpert(env)
        self.perturbation = perturbation
        self.log = None

    recoveries = 0

    def begin_trial(self, estimate):
        pass

    def reset(self):
        self.expert.reset()
        self.log = {"previous_command_pose": [], "expert_command_pose": [],
                    "expert_mode": [], "expert_phase": []}

    def act(self, obs):
        self.log["previous_command_pose"].append(np.asarray(obs["command_pose"]).copy())
        command = np.asarray(self.expert.act(obs))
        self.log["expert_command_pose"].append(command.copy())
        self.log["expert_mode"].append(-1)
        self.log["expert_phase"].append(0)  # alignment
        if self.perturbation is not None:
            return self.perturbation.apply(command, self.env.control_dt)
        return command


def run_alignment_task_episode(env, controller, reset, record=False):
    """One alignment trial for any controller (expert, learned, or relabeling)."""
    estimate = env.begin_trial(reset)
    if hasattr(controller, "begin_trial"):
        controller.begin_trial(estimate)
    summary, fields = run_episode(
        env, controller, reset["start_gap"], tuple(reset["lateral_offset"]),
        record=record, rotation_offset=tuple(reset.get("rotation_offset", (0.0, 0.0, 0.0))))
    position_error, rotation_error = env.alignment_errors()
    summary["final_alignment_error_mm"] = position_error * 1000.0
    summary["final_rotation_error_deg"] = rotation_error
    return summary, fields
