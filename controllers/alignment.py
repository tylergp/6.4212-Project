"""Align a tilted, laterally offset pin above the socket and record demonstrations.

Run from the repository root with the project virtual environment active:
    python controllers/alignment.py --episodes 5
    python controllers/alignment.py --save-data --headless --episodes 5
    python controllers/alignment.py --target-error-range-mm 0.6 1.0

Default starts have 2--5 mm radial displacement and 3--10 degrees of tilt.
The pin tip stays 10 mm above the entrance while x/y position and orientation
converge. The target defaults to the true hole center. Optional target error
is one fixed radial XY bias per trial, sampled uniformly in radius and angle.

Reuses controllers/direct_insertion.py (pose-command interface, schema 2).
ClassicalAlignmentExpert.act(obs) returns a commanded world tip pose (4x4),
the same action interface used by the repo's learned policies. Gripper opening,
robot dynamics, contacts, torque limits and pin attachment come from that env.

AlignmentEnv.observe() additionally exposes alignment_target_pose,
alignment_position_error and alignment_rotation_error. socket_pose is the
ESTIMATED entrance pose provided to the controller/learning pipeline;
true_socket_pose is the physical entrance pose, reserved for evaluation.
Both coincide when --target-error-range-mm is 0 0 (the default).

Saved episodes retain the pose/wrench/joint fields consumed by
learning/build_dataset.py. command_pose (T,4,4) is the existing pipeline's
behavior-cloning label. Additional fields observations (T,12) and actions
(T,6) encode [position error, rotation-vector error, measured angular velocity,
measured linear velocity] and applied command velocity [vx,vy,vz,wx,wy,wz].
All vectors are world-expressed, using meters, seconds, radians and newtons.
Success means settled alignment above the estimated entrance.
"""

import argparse
import hashlib
from pathlib import Path
import sys
import time
import uuid

import numpy as np
from pydrake.all import InverseKinematics, RigidTransform, RotationMatrix, Solve, StartMeshcat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from controllers.direct_insertion import DirectInsertionEnv, save_episode
from learning.pose_utils import so3_exp, so3_log


class AlignmentEnv(DirectInsertionEnv):
    """The shared IIWA physics/controller with alignment-specific reset and success."""

    def __init__(self, meshcat=None):
        super().__init__(meshcat)
        self.max_speed = 0.020
        self.max_lateral_offset = 0.030
        self.position_tolerance = 0.00005
        self.height_tolerance = 0.00015
        self.rotation_tolerance = np.deg2rad(0.25)
        self.angular_velocity_tolerance = 0.01
        self.max_angular_speed = 0.35
        self.max_step_translation = self.max_speed * self.control_dt
        self.max_step_rotation = self.max_angular_speed * self.control_dt
        self.true_socket_pose = RigidTransform(self.X_WS)
        self.alignment_target_pose = RigidTransform(
            self.tip_rotation, self.socket_entrance - 0.010 * self.insertion_axis
        )
        self._start_rotation = self.tip_rotation

    def _joint_target(self, position, previous_q):
        """Full IK initializes the requested tilted tip pose, with fingers fixed."""
        ik = InverseKinematics(self.plant, self.kinematic_context)
        target = np.asarray(position, dtype=float)
        ik.AddPositionConstraint(self.tip, np.zeros(3), self.world,
                                 target - 1e-6, target + 1e-6)
        ik.AddOrientationConstraint(self.world, self._start_rotation,
                                    self.tip, RotationMatrix(), 0.001)
        for index in self.plant.GetJointIndices(self.wsg):
            joint = self.plant.get_joint(index)
            if joint.num_positions() == 1:
                i = joint.position_start()
                ik.prog().AddBoundingBoxConstraint(
                    previous_q[i], previous_q[i], ik.q()[i:i + 1]
                )
        ik.prog().AddQuadraticErrorCost(np.eye(previous_q.size), previous_q, ik.q())
        ik.prog().SetInitialGuess(ik.q(), previous_q)
        result = Solve(ik.prog())
        if not result.is_success():
            raise RuntimeError(f"Could not initialize tilted pin at {target}")
        return result.GetSolution(ik.q())

    def reset(self, start_gap=0.010, lateral_offset=(0.003, 0.0),
              rotation_offset=(0.0, 0.0, 0.0), target_offset=(0.0, 0.0)):
        """Reset with a world XY start offset, rotation vector, and target bias."""
        rotation_offset = np.asarray(rotation_offset, dtype=float)
        target_offset = np.asarray(target_offset, dtype=float)
        if (rotation_offset.shape != (3,) or not np.all(np.isfinite(rotation_offset))
                or np.linalg.norm(rotation_offset) > np.deg2rad(20.0) + 1e-12):
            raise ValueError("rotation_offset must be a finite rotation vector <= 20 deg")
        if (target_offset.shape != (2,) or not np.all(np.isfinite(target_offset))
                or np.linalg.norm(target_offset) > 0.005 + 1e-12):
            raise ValueError("target_offset must be a finite XY pair with norm <= 5 mm")
        if not 0.005 <= start_gap <= 0.030:
            raise ValueError("Alignment start_gap must be between 5 and 30 mm")
        if not np.all(np.isfinite(np.asarray(lateral_offset))):
            raise ValueError("lateral_offset must contain finite values")
        self.goal_depth = -float(start_gap)
        self._start_rotation = RotationMatrix(so3_exp(rotation_offset)) @ self.tip_rotation
        estimated_entrance = self.socket_entrance + np.r_[target_offset, 0.0]
        self.X_WS = RigidTransform(self.tip_rotation, estimated_entrance)
        self.alignment_target_pose = RigidTransform(
            self.tip_rotation, estimated_entrance - start_gap * self.insertion_axis
        )
        self._alignment_stable_time = 0.0
        super().reset(start_gap=start_gap, lateral_offset=lateral_offset)
        # Start the reference at the measured tilted pose, avoiding an initial
        # jump to the upright reference created by the insertion reset routine.
        self.command_pose = self.tip.CalcPoseInWorld(self.plant_context)
        self.diagram.ForcedPublish(self.context)
        return self._measure()[0]

    def observe(self):
        info = super().observe()
        target = self.alignment_target_pose
        pose = np.asarray(info["tip_pose"])
        info.update(
            true_socket_pose=self.true_socket_pose.GetAsMatrix4(),
            alignment_target_pose=target.GetAsMatrix4(),
            alignment_position_error=target.translation() - pose[:3, 3],
            alignment_rotation_error=so3_log(target.rotation().matrix() @ pose[:3, :3].T),
        )
        return info

    @staticmethod
    def observation_vector(info):
        return np.concatenate([
            info["alignment_position_error"], info["alignment_rotation_error"],
            info["tip_velocity"],
        ])

    def _measure(self):
        info = self.observe()
        return self.observation_vector(info), info

    def _limit_command(self, requested):
        # The alignment phase maintains one fixed pin-tip height.
        p = requested.translation().copy()
        p[2] = self.alignment_target_pose.translation()[2]
        return super()._limit_command(RigidTransform(requested.rotation(), p))

    def step_pose(self, command):
        previous_command = self.command_pose.GetAsMatrix4()
        _, _, info = super().step_pose(command)
        error = info["alignment_position_error"]
        angular_error = np.linalg.norm(info["alignment_rotation_error"])
        twist = info["tip_velocity"]
        settled = (
            np.linalg.norm(error[:2]) <= self.position_tolerance
            and abs(error[2]) <= self.height_tolerance
            and angular_error <= self.rotation_tolerance
            and np.linalg.norm(twist[3:]) <= self.velocity_tolerance
            and np.linalg.norm(twist[:3]) <= self.angular_velocity_tolerance
        )
        self._alignment_stable_time = (
            self._alignment_stable_time + self.control_dt if settled else 0.0
        )
        success = self._alignment_stable_time >= self.hold_time - 1e-9
        reason = "running"
        if info["pin_contact_force_norm"] > self.force_limit:
            reason, success = "force_limit", False
        elif success:
            reason = "success"
        elif self.context.get_time() >= self.timeout - 1e-9:
            reason = "timeout"
        self.finished = reason != "running"
        applied = info["applied_command_pose"]
        applied_velocity = np.r_[
            (applied[:3, 3] - previous_command[:3, 3]) / self.control_dt,
            so3_log(applied[:3, :3] @ previous_command[:3, :3].T) / self.control_dt,
        ]
        info.update(success=success, reason=reason, applied_action=applied_velocity)
        return self.observation_vector(info), self.finished, info


class ClassicalAlignmentExpert:
    """Proportional XY/rotation feedback with bounded linear and angular speeds."""

    def __init__(self, env, position_gain=4.0, rotation_gain=4.0):
        self.env = env
        self.position_gain = position_gain
        self.rotation_gain = rotation_gain

    def reset(self):
        pass

    def act(self, obs):
        env = self.env
        error = np.asarray(obs["alignment_position_error"])
        velocity = self.position_gain * error
        speed = np.linalg.norm(velocity)
        if speed > env.max_speed:
            velocity *= env.max_speed / speed
        if np.linalg.norm(error[:2]) <= env.position_tolerance / 2:
            velocity[:2] = 0.0
        omega = self.rotation_gain * obs["alignment_rotation_error"]
        angular_speed = np.linalg.norm(omega)
        if angular_speed > env.max_angular_speed:
            omega *= env.max_angular_speed / angular_speed
        if np.linalg.norm(obs["alignment_rotation_error"]) <= env.rotation_tolerance / 2:
            omega = np.zeros(3)
        previous = np.asarray(obs["command_pose"])
        p = previous[:3, 3] + velocity * env.control_dt
        p[2] = env.alignment_target_pose.translation()[2]
        rotation = so3_exp(omega * env.control_dt) @ previous[:3, :3]
        return RigidTransform(RotationMatrix(rotation), p).GetAsMatrix4()


def run_alignment_episode(env, expert, reset, record=False):
    observation = env.reset(**reset)
    expert.reset()
    fields = None
    if record:
        names = (
            "observations", "actions", "next_observations", "timestamps", "dones",
            "joint_positions", "next_joint_positions", "joint_velocities",
            "depth", "next_depth", "axial_force", "next_axial_force", "lateral_error",
            "tip_pose", "next_tip_pose", "command_pose", "tip_velocity", "contact_wrench",
            "alignment_target_pose", "true_socket_pose",
            "alignment_position_error", "alignment_rotation_error",
        )
        fields = {name: [] for name in names}
    peak_force = 0.0
    done = False
    after = env.observe()
    while not done:
        before = env.observe()
        try:
            next_observation, done, after = env.step_pose(expert.act(before))
        except RuntimeError as error:
            after = env.observe()
            after.update(success=False, reason=f"error: {error}")
            env.finished = True
            if fields is not None and fields["dones"]:
                fields["dones"][-1] = True
            break
        peak_force = max(peak_force, before["pin_contact_force_norm"],
                         after["pin_contact_force_norm"])
        if fields is not None:
            row = {
                "observations": observation.copy(), "actions": after["applied_action"],
                "next_observations": next_observation.copy(),
                "timestamps": before["time"], "dones": done,
                "next_joint_positions": after["joint_positions"],
                "next_depth": after["depth"], "next_axial_force": after["axial_force"],
                "next_tip_pose": after["tip_pose"],
                "command_pose": after["applied_command_pose"],
            }
            for name in fields:
                fields[name].append(row[name] if name in row else before[name])
        observation = next_observation
    summary = {
        "success": bool(after["success"]), "reason": after["reason"],
        "end_time": float(env.context.get_time()),
        "completion_time": (float(env.context.get_time() - env.hold_time)
                            if after["success"] else float("nan")),
        "peak_force": float(peak_force), "final_depth": float(after["depth"]),
        "final_lateral_error": float(after["lateral_error"]),
        "final_alignment_error": float(np.linalg.norm(after["alignment_position_error"][:2])),
        "final_rotation_error_deg": float(np.rad2deg(
            np.linalg.norm(after["alignment_rotation_error"]))),
        "steps": int(env.steps),
    }
    return summary, fields


def sample_alignment_reset(rng, height, offset_range, tilt_range, target_error_range):
    start_radius = rng.uniform(*offset_range)
    start_angle = rng.uniform(0, 2 * np.pi)
    tilt = rng.uniform(*tilt_range)
    tilt_axis = rng.uniform(0, 2 * np.pi)
    error_radius = rng.uniform(*target_error_range)
    error_angle = rng.uniform(0, 2 * np.pi)
    return {
        "start_gap": height,
        "lateral_offset": (start_radius * np.cos(start_angle), start_radius * np.sin(start_angle)),
        "rotation_offset": (tilt * np.cos(tilt_axis), tilt * np.sin(tilt_axis), 0.0),
        "target_offset": (error_radius * np.cos(error_angle), error_radius * np.sin(error_angle)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--save-data", action="store_true")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--height-mm", type=float, default=10.0)
    parser.add_argument("--start-offset-range-mm", nargs=2, type=float, default=[20.0, 30.0])
    parser.add_argument("--start-tilt-range-deg", nargs=2, type=float, default=[3.0, 10.0])
    parser.add_argument("--target-error-range-mm", nargs=2, type=float, default=[0.0, 0.0],
                        help="Fixed per-trial radial XY target error; e.g. 0.6 1.0.")
    parser.add_argument("--output", type=Path, default=ROOT / "data/alignment")
    args = parser.parse_args()
    if args.episodes < 1 or not np.isfinite(args.height_mm) or not 5 <= args.height_mm <= 30:
        parser.error("Use a positive episode count and a height between 5 and 30 mm")
    for name, values, maximum in (
        ("start offset", args.start_offset_range_mm, 30.0),
        ("start tilt", args.start_tilt_range_deg, 20.0),
        ("target error", args.target_error_range_mm, 5.0),
    ):
        if not np.all(np.isfinite(values)) or not 0 <= values[0] <= values[1] <= maximum:
            parser.error(f"{name} range must satisfy 0 <= MIN <= MAX <= {maximum}")
    meshcat = None if args.headless else StartMeshcat()
    env = AlignmentEnv(meshcat)
    expert = ClassicalAlignmentExpert(env)
    output = None
    if args.save_data:
        output = args.output / (time.strftime("run_%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8])
        output.mkdir(parents=True, exist_ok=False)
    print("Data saving enabled." if args.save_data else "Preview mode.", flush=True)
    if meshcat is not None:
        print(f"Open Meshcat: {meshcat.web_url()}", flush=True)
        input("Open the URL, then press Enter to start alignment. ")
    rng = np.random.default_rng(args.seed)
    successes = 0
    for episode in range(args.episodes):
        reset = sample_alignment_reset(
            rng, args.height_mm / 1000, np.array(args.start_offset_range_mm) / 1000,
            np.deg2rad(args.start_tilt_range_deg), np.array(args.target_error_range_mm) / 1000,
        )
        summary, fields = run_alignment_episode(env, expert, reset, record=args.save_data)
        name = f"episode_{episode:04d}"
        if output is not None:
            sources = (Path(__file__).resolve(), ROOT / "controllers/direct_insertion.py",
                       ROOT / "simulation/iiwa_peg.py", ROOT / "assets/peg.sdf")
            save_episode(env, fields, summary, output / f"{name}.npz", {
                "task": "alignment", "controller": "ClassicalAlignmentExpert",
                "seed": args.seed, "episode_index": episode,
                **{key: np.asarray(value).tolist() for key, value in reset.items()},
                "observation_names": ["error_x_m", "error_y_m", "error_z_m",
                    "rotation_error_x_rad", "rotation_error_y_rad", "rotation_error_z_rad",
                    "wx_rad_s", "wy_rad_s", "wz_rad_s", "vx_m_s", "vy_m_s", "vz_m_s"],
                "action_names": ["vx_m_s", "vy_m_s", "vz_m_s", "wx_rad_s", "wy_rad_s", "wz_rad_s"],
                "action_bounds": {"lower": [-env.max_speed] * 3 + [-env.max_angular_speed] * 3,
                                  "upper": [env.max_speed] * 3 + [env.max_angular_speed] * 3},
                "pose_action": "command_pose: world peg-tip pose; existing pipeline training label",
                "socket_pose_semantics": "Estimated entrance; true_socket_pose stores physical truth",
                "frames": {"T": "peg_tip", "S": "estimated socket entrance, +Z inward", "W": "world"},
                "success_definition": "Settled XY and orientation alignment at the hover height",
                "position_tolerance": env.position_tolerance,
                "rotation_tolerance": env.rotation_tolerance,
                "angular_velocity_tolerance": env.angular_velocity_tolerance,
                "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in sources},
            })
        print(f"{name}: {summary['reason']}, "
              f"target XY error={summary['final_alignment_error'] * 1000:.4f} mm, "
              f"rotation error={summary['final_rotation_error_deg']:.3f} deg, "
              f"true-hole offset={summary['final_lateral_error'] * 1000:.3f} mm, "
              f"steps={summary['steps']}", flush=True)
        successes += summary["success"]
    print(f"Successful alignments: {successes}/{args.episodes}")
    if output is not None:
        print(f"Saved episodes in {output}")
    if meshcat is not None:
        input("Press Enter to close Meshcat. ")


if __name__ == "__main__":
    main()
