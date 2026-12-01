"""Align, then insert in one continuous trial (preview by default).

From the repository root, with the project environment activated:
    python controllers/overall_controller.py --episodes 5
    python controllers/overall_controller.py --insertion force --target-error-range-mm 0.6 1.0
    python controllers/overall_controller.py --save-data --headless --episodes 20

Target error is a fixed XY bias sampled ONCE per episode: uniform radius in
the supplied range, uniform direction in [0, 2*pi). It is not Gaussian noise
or an independent error on each axis. Both phases use the same estimate;
the physical socket stays fixed. Zero range gives an unbiased target.

Alignment holds the initial hover height while correcting XY and rotation.
Insertion uses either straight axial proportional control or Cameron's
contact controller. Force insertion first approaches to 1 mm above the
estimated entrance, then enables the contact controller. No simulator,
joint state, velocity or command reference is reset between phases.

The current repository's goal is 40 mm insertion, seated against the table.
Success requires measured depth AND peg/table contact, not just a command
reaching its target. Failed alignments abort rather than starting insertion.
Recorded episodes include both phases and failures, plus phase labels.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import uuid

import numpy as np
from pydrake.all import RigidTransform, RotationMatrix, StartMeshcat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from controllers.alignment import (
    AlignmentEnv, ClassicalAlignmentExpert, sample_alignment_reset,
)
from controllers.contact_insertion import ContactInsertionController
from controllers.direct_insertion import DirectInsertionEnv, save_episode
from controllers.force_task_spec import CONTROLLER_METHODS, FORCE_TASK
from learning.pose_utils import so3_log


# Edit defaults here, or override them with the matching command-line flags.
DEFAULT_INSERTION = "base"                 # "base" or "force"
DEFAULT_TARGET_ERROR_RANGE_MM = (0.0, 0.0)  # Try (0.6, 1.0) for contact trials.
DEFAULT_START_OFFSET_RANGE_MM = (20.0, 30.0)
DEFAULT_START_TILT_RANGE_DEG = (3.0, 10.0)
DEFAULT_HEIGHT_MM = 10.0
ALIGNMENT_SPEED_MM_S = 20.0
INSERTION_SPEED_MM_S = 5.0
ALIGNMENT_TIMEOUT_S = 15.0
INSERTION_TIMEOUT_S = 45.0                 # Includes the free-space approach.
CONTROL_DT = FORCE_TASK.control_dt         # 0.005 s / 200 Hz for both phases.
PHASE_NAMES = ("alignment", "insertion")
EXPERT_PHASE_NAMES = ("alignment", "free_approach", "base_insertion",
                      "force_insertion", "force_seating")
OBSERVATION_NAMES = (
    "target_error_x_m", "target_error_y_m", "target_error_z_m",
    "rotation_error_x_rad", "rotation_error_y_rad", "rotation_error_z_rad",
    "wx_rad_s", "wy_rad_s", "wz_rad_s", "vx_m_s", "vy_m_s", "vz_m_s",
    "phase_0_alignment_1_insertion",
)


class OverallEnv(AlignmentEnv):
    """Reuse the existing physics; switch phase without calling reset()."""

    def __init__(self, meshcat=None, insertion="base"):
        if insertion not in ("base", "force"):
            raise ValueError("insertion must be 'base' or 'force'")
        super().__init__(meshcat)
        self.insertion = insertion
        self.control_dt = CONTROL_DT
        self.insertion_goal_depth = FORCE_TASK.goal_depth
        self.phase = 0
        self.alignment_completed_at = None
        self.socket_estimate_pose = RigidTransform(self.true_socket_pose)

    def reset(self, **reset):
        self.phase = 0
        self.alignment_completed_at = None
        self.timeout = ALIGNMENT_TIMEOUT_S
        self.max_speed = ALIGNMENT_SPEED_MM_S / 1000
        self.max_step_translation = self.max_speed * self.control_dt
        self.max_step_rotation = self.max_angular_speed * self.control_dt
        self.command_depth_margin = 0.0
        self.command_limit_pose = None
        self.require_lateral_alignment = True
        self.seat_on_table = False
        super().reset(**reset)
        self.socket_estimate_pose = RigidTransform(self.X_WS)
        # Unlike the older alignment script, socket_pose remains physical
        # truth. Policies receive socket_estimate_pose, as in force_task.py.
        self.X_WS = RigidTransform(self.true_socket_pose)
        return self._measure()[0]

    def observe(self):
        info = super().observe()
        estimate = self.socket_estimate_pose
        target = self.alignment_target_pose
        if self.phase == 1:
            target = RigidTransform(
                estimate.rotation(), estimate.translation()
                + self.insertion_goal_depth * estimate.rotation().matrix()[:, 2],
            )
        pose = info["tip_pose"]
        info.update(
            socket_pose=self.true_socket_pose.GetAsMatrix4(),
            socket_estimate_pose=estimate.GetAsMatrix4(),
            task_target_pose=target.GetAsMatrix4(), phase=self.phase,
            task_position_error=target.translation() - pose[:3, 3],
            task_rotation_error=so3_log(target.rotation().matrix() @ pose[:3, :3].T),
        )
        return info

    @staticmethod
    def observation_vector(info):
        return np.r_[info["task_position_error"], info["task_rotation_error"],
                     info["tip_velocity"], info["phase"]]

    def _limit_command(self, requested):
        if self.phase == 0:
            return super()._limit_command(requested)
        # Insertion must release the alignment controller's fixed-height lock.
        return DirectInsertionEnv._limit_command(self, requested)

    def step_pose(self, command):
        previous = self.command_pose.GetAsMatrix4()
        if self.phase == 0:
            _, done, info = super().step_pose(command)
            if done and info["success"]:
                self.alignment_completed_at = self.context.get_time()
                self.phase = 1
                self.goal_depth = self.insertion_goal_depth
                self.timeout = self.alignment_completed_at + INSERTION_TIMEOUT_S
                self.max_speed = INSERTION_SPEED_MM_S / 1000
                self.max_step_translation = self.max_speed * self.control_dt
                self.max_step_rotation = 0.01
                self.command_depth_margin = FORCE_TASK.command_depth_margin
                self.command_limit_pose = self.socket_estimate_pose
                self.require_lateral_alignment = False
                self.seat_on_table = True
                self.stable_time = 0.0
                self.finished = done = False
                info.update(self.observe())
                info.update(success=False, reason="running")
        else:
            _, done, info = DirectInsertionEnv.step_pose(self, command)
        applied = info["applied_command_pose"]
        info["applied_action"] = np.r_[
            (applied[:3, 3] - previous[:3, 3]) / self.control_dt,
            so3_log(applied[:3, :3] @ previous[:3, :3].T) / self.control_dt,
        ]
        return self.observation_vector(info), done, info


class OverallExpert:
    """Two-phase expert; no true socket pose is used to correct target bias."""

    def __init__(self, env, force_method="anisotropic"):
        if set(force_method.split("+")) - set(CONTROLLER_METHODS):
            raise ValueError(f"Unknown force method: {force_method}")
        self.env = env
        self.force_method = force_method
        self.alignment = ClassicalAlignmentExpert(env)
        self.reset()

    def reset(self):
        self.alignment.reset()
        self.contact = None
        self.expert_phase = 0
        self.expert_mode = -1

    def _axial_command(self, obs, target_depth):
        env = self.env
        estimate = env.socket_estimate_pose
        axis = estimate.rotation().matrix()[:, 2]
        depth = float(axis @ (obs["tip_pose"][:3, 3] - estimate.translation()))
        speed = np.clip(2.0 * (target_depth - depth), 0.0, env.max_speed)
        # Keep the handoff's XY/orientation reference; move only along the
        # estimated insertion axis. Do not secretly correct to the true hole.
        previous = np.asarray(obs["command_pose"])
        p = previous[:3, 3] + env.control_dt * speed * axis
        command_depth = float(axis @ (p - estimate.translation()))
        if command_depth > target_depth:
            p -= (command_depth - target_depth) * axis
        return RigidTransform(RotationMatrix(previous[:3, :3]), p).GetAsMatrix4()

    def act(self, obs):
        env = self.env
        self.expert_mode = -1
        if env.phase == 0:
            self.expert_phase = 0
            return self.alignment.act(obs)
        if env.insertion == "base":
            self.expert_phase = 2
            # A small allowed overtravel produces measurable seating contact.
            return self._axial_command(obs, env.goal_depth + env.command_depth_margin)
        estimate = env.socket_estimate_pose
        axis = estimate.rotation().matrix()[:, 2]
        depth = float(axis @ (obs["tip_pose"][:3, 3] - estimate.translation()))
        if self.contact is None and depth < -FORCE_TASK.start_gap:
            self.expert_phase = 1
            return self._axial_command(obs, -FORCE_TASK.start_gap + 0.0001)
        if self.contact is None:
            self.contact = ContactInsertionController(
                env.control_dt, estimate, env.goal_depth + env.command_depth_margin,
                self.force_method, insertion_force=FORCE_TASK.insertion_force,
                seating_depth=env.goal_depth,
            )
        command = self.contact.act({key: obs[key] for key in
                                   ("tip_pose", "command_pose", "contact_wrench")})
        self.expert_phase = 4 if self.contact.phase == "approach" else 3
        self.expert_mode = {"insert": 0, "unload": 1, "dither": 2}[self.contact.mode]
        return command


def run_overall_episode(env, expert, reset, record=False):
    """One simulator reset per episode; every successful alignment inserts."""
    observation = env.reset(**reset)
    expert.reset()
    fields = {} if record else None
    peak_force = peak_insertion_force = 0.0
    done = False
    after = env.observe()
    after.update(success=False, reason="running")
    while not done:
        before = env.observe()
        try:
            command = expert.act(before)
            next_observation, done, after = env.step_pose(command)
        except RuntimeError as error:
            after = env.observe()
            after.update(success=False, reason=f"error: {error}")
            env.finished = True
            if fields and fields.get("dones"):
                fields["dones"][-1] = True
            break
        peak_force = max(peak_force, before["pin_contact_force_norm"],
                         after["pin_contact_force_norm"])
        peak_insertion_force = max(peak_insertion_force, before["pin_contact_force_norm"])
        if not after["success"]:  # Exclude the terminal seating impact.
            peak_insertion_force = max(peak_insertion_force, after["pin_contact_force_norm"])
        if fields is not None:
            row = {
                "observations": observation, "next_observations": next_observation,
                "actions": after["applied_action"], "timestamps": before["time"],
                "dones": done, "phase": before["phase"], "next_phase": after["phase"],
                "expert_phase": expert.expert_phase, "expert_mode": expert.expert_mode,
                "command_pose": after["applied_command_pose"],
                "previous_command_pose": before["command_pose"],
                "task_target_pose": before["task_target_pose"],
                "next_joint_positions": after["joint_positions"],
                "next_tip_pose": after["tip_pose"], "next_depth": after["depth"],
                "next_axial_force": after["axial_force"],
                **{key: before[key] for key in (
                    "joint_positions", "joint_velocities", "tip_pose", "tip_velocity",
                    "contact_wrench", "depth", "axial_force", "lateral_error",
                )},
            }
            for name, value in row.items():
                fields.setdefault(name, []).append(value)
        observation = next_observation
    if fields is not None:
        fields["socket_estimate_pose"] = env.socket_estimate_pose.GetAsMatrix4()
        fields["true_socket_pose"] = env.true_socket_pose.GetAsMatrix4()
    end_time = float(env.context.get_time())
    transition = env.alignment_completed_at
    summary = {
        "success": bool(after["success"]), "reason": after["reason"],
        "failed_phase": None if after["success"] else PHASE_NAMES[env.phase],
        "alignment_completed": transition is not None,
        "alignment_time": transition,
        "insertion_time": None if transition is None else end_time - transition,
        "end_time": end_time, "steps": int(env.steps),
        "final_depth": float(after["depth"]),
        "final_lateral_error": float(after["lateral_error"]),
        "final_table_contact_force": float(after["peg_table_contact_force_norm"]),
        "peak_force": float(peak_force), "peak_insertion_force": float(peak_insertion_force),
        "recoveries": expert.contact.recoveries if expert.contact else 0,
    }
    return summary, fields


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--insertion", choices=("base", "force"), default=DEFAULT_INSERTION)
    parser.add_argument("--force-method", default="anisotropic",
                        help="Contact features joined with '+': " + ", ".join(CONTROLLER_METHODS))
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--height-mm", type=float, default=DEFAULT_HEIGHT_MM)
    parser.add_argument("--start-offset-range-mm", nargs=2, type=float,
                        default=DEFAULT_START_OFFSET_RANGE_MM, metavar=("MIN", "MAX"))
    parser.add_argument("--start-tilt-range-deg", nargs=2, type=float,
                        default=DEFAULT_START_TILT_RANGE_DEG, metavar=("MIN", "MAX"))
    parser.add_argument("--target-error-range-mm", nargs=2, type=float,
                        default=DEFAULT_TARGET_ERROR_RANGE_MM, metavar=("MIN", "MAX"),
                        help="Uniform radial XY target bias per trial in mm; default 0 0.")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--save-data", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "data/overall")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    if not np.isfinite(args.height_mm) or not 5 <= args.height_mm <= 30:
        parser.error("--height-mm must be between 5 and 30")
    for name, values, maximum in (
        ("start offset", args.start_offset_range_mm, 30.0),
        ("start tilt", args.start_tilt_range_deg, 20.0),
        ("target error", args.target_error_range_mm, 5.0),
    ):
        if not np.all(np.isfinite(values)) or not 0 <= values[0] <= values[1] <= maximum:
            parser.error(f"{name}: require 0 <= MIN <= MAX <= {maximum}")
    if set(args.force_method.split("+")) - set(CONTROLLER_METHODS):
        parser.error("--force-method must use the listed contact features")
    meshcat = None if args.headless else StartMeshcat()
    env = OverallEnv(meshcat, args.insertion)
    expert = OverallExpert(env, args.force_method)
    output = None
    if args.save_data:
        output = args.output / (time.strftime("run_%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8])
        output.mkdir(parents=True, exist_ok=False)
    print(f"{'Saving data' if output else 'Preview only'}; insertion={args.insertion}; "
          f"radial target error={tuple(args.target_error_range_mm)} mm", flush=True)
    if meshcat is not None:
        print(f"Open Meshcat: {meshcat.web_url()}", flush=True)
        input("Open the URL, then press Enter to start the trials. ")
    rng = np.random.default_rng(args.seed)
    summaries = []
    for index in range(args.episodes):
        reset = sample_alignment_reset(
            rng, args.height_mm / 1000, np.array(args.start_offset_range_mm) / 1000,
            np.deg2rad(args.start_tilt_range_deg), np.array(args.target_error_range_mm) / 1000,
        )
        summary, fields = run_overall_episode(env, expert, reset, record=output is not None)
        summaries.append(summary)
        if output is not None:
            sources = [Path(__file__).resolve()] + [ROOT / name for name in (
                "controllers/alignment.py", "controllers/direct_insertion.py",
                "controllers/contact_insertion.py", "controllers/force_task_spec.py",
                "simulation/iiwa_peg.py", "simulation/socket_model.py",
                "assets/peg.sdf", "assets/socket.sdf", "assets/socket_sector.obj",
                "assets/table.sdf",
            )]
            save_episode(env, fields, summary, output / f"episode_{index:04d}.npz", {
                "task": "alignment_insertion", "controller": "OverallExpert",
                "insertion": args.insertion, "contact_method": args.force_method,
                "seed": args.seed, "episode_index": index,
                **{key: np.asarray(value).tolist() for key, value in reset.items()},
                "target_error_range_mm": list(args.target_error_range_mm),
                "start_offset_range_mm": list(args.start_offset_range_mm),
                "start_tilt_range_deg": list(args.start_tilt_range_deg),
                "observation_names": OBSERVATION_NAMES,
                "action_names": ("vx_m_s", "vy_m_s", "vz_m_s", "wx_rad_s", "wy_rad_s", "wz_rad_s"),
                "action_bounds": {"linear_norm": ALIGNMENT_SPEED_MM_S / 1000,
                                  "angular_norm": env.max_angular_speed},
                "phase_names": PHASE_NAMES, "expert_phase_names": EXPERT_PHASE_NAMES,
                "goal_depth": env.insertion_goal_depth,
                "socket_pose_semantics": "Physical truth; controller uses socket_estimate_pose",
                "success_definition": "True depth within 1 mm of 40 mm AND peg/table contact >= 0.1 N",
                "alignment_timeout_s": ALIGNMENT_TIMEOUT_S,
                "insertion_timeout_s": INSERTION_TIMEOUT_S,
                "task_config": {
                    "control_dt": CONTROL_DT, "goal_depth": env.insertion_goal_depth,
                    "alignment_speed_m_s": ALIGNMENT_SPEED_MM_S / 1000,
                    "alignment_position_gain_s_inv": expert.alignment.position_gain,
                    "alignment_rotation_gain_s_inv": expert.alignment.rotation_gain,
                    "insertion_speed_m_s": INSERTION_SPEED_MM_S / 1000,
                    "alignment_timeout_s": ALIGNMENT_TIMEOUT_S,
                    "insertion_timeout_s": INSERTION_TIMEOUT_S,
                    "force_limit_n": env.force_limit,
                    "force_controller_reference_config": FORCE_TASK.to_dict(),
                },
                "command_limits_by_phase": {
                    "alignment": {"translation_m_per_step": ALIGNMENT_SPEED_MM_S / 1000 * CONTROL_DT,
                                  "rotation_rad_per_step": env.max_angular_speed * CONTROL_DT},
                    "insertion": {"translation_m_per_step": INSERTION_SPEED_MM_S / 1000 * CONTROL_DT,
                                  "rotation_rad_per_step": 0.01},
                },
                "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in sources},
            })
        error = np.linalg.norm(reset["target_offset"]) * 1000
        print(f"Trial {index + 1}/{args.episodes}: {summary['reason']}; "
              f"aligned={summary['alignment_completed']}; target error={error:.3f} mm; "
              f"depth={summary['final_depth'] * 1000:.2f} mm; "
              f"time={summary['end_time']:.2f} s", flush=True)
    print(f"Successful full trials: {sum(s['success'] for s in summaries)}/{args.episodes}")
    if output is not None:
        (output / "run.json").write_text(json.dumps({
            "arguments": {key: str(value) if isinstance(value, Path) else value
                          for key, value in vars(args).items()},
            "phase_names": PHASE_NAMES, "trials": summaries,
        }, indent=2))
        print(f"Saved episodes: {output}")
    if meshcat is not None:
        input("Press Enter to close Meshcat. ")


if __name__ == "__main__":
    main()
