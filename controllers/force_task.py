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
    CONTROLLER_METHODS, FORCE_TASK, CommandPerturbation, ForceTaskConfig,
    sample_force_reset,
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

    With a CommandPerturbation (noise-injected collection), the robot executes
    the expert's command plus a small noise increment. The expert always works
    from the executed command, as it normally does, and its command is logged
    as the label (log["expert_command_pose"]): the expert's answer for the
    state the robot is actually in. (An earlier version kept a separate
    "clean" reference; the controller's clip of its target to within
    +0.1/-0.2 mm of the measured tip then ratcheted that reference away from
    the hole, so no episode succeeded.)
    """

    MODES = {"insert": 0, "unload": 1, "dither": 2}
    PHASES = {"insert": 0, "approach": 1}

    def __init__(self, env, method="anisotropic", perturbation=None):
        if set(method.split("+")) - set(CONTROLLER_METHODS):
            raise ValueError(f"unknown contact controller method {method!r}")
        self.env = env
        self.method = method
        self.perturbation = perturbation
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
        self.log = {"previous_command_pose": [], "expert_command_pose": [],
                    "expert_mode": [], "expert_phase": []}

    def act(self, obs):
        executed = np.asarray(obs["command_pose"]).copy()
        self.log["previous_command_pose"].append(executed)
        command = np.asarray(self.controller.act({
            "tip_pose": obs["tip_pose"], "command_pose": executed,
            "contact_wrench": obs["contact_wrench"]}))
        self.log["expert_command_pose"].append(command.copy())
        self.log["expert_mode"].append(self.MODES.get(self.controller.mode, -1))
        self.log["expert_phase"].append(self.PHASES.get(self.controller.phase, -1))
        if self.perturbation is not None:
            return self.perturbation.apply(command, self.env.control_dt)
        return command

    @property
    def recoveries(self):
        return self.controller.recoveries if self.controller else 0


class RelabelingController:
    """DAgger: execute a learned policy while the expert labels every state.

    Each step the expert is queried on the state the policy actually reached
    (its reference is the executed command, as for any controller), and its
    command is logged as the label; the robot executes the policy's command,
    or with probability beta per episode the expert's (DAgger's beta mixing).
    """

    def __init__(self, expert, policy, beta=0.0, rng=None):
        self.expert = expert
        self.policy = policy
        self.beta = float(beta)
        self.rng = rng or np.random.default_rng(0)
        self.use_expert = False

    @property
    def log(self):
        return self.expert.log

    @property
    def recoveries(self):
        return self.expert.recoveries

    def begin_trial(self, estimate):
        self.expert.begin_trial(estimate)
        self.use_expert = bool(self.rng.random() < self.beta)

    def reset(self):
        self.expert.reset()
        self.policy.reset()

    def act(self, obs):
        label = self.expert.act(obs)
        command = self.policy.act(obs)
        return label if self.use_expert else command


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
