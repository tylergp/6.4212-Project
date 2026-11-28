"""Preview aligned insertion or save expert demonstrations in Drake.

From the repository root, with the project environment activated:
    python controllers/direct_insertion.py
    python controllers/direct_insertion.py --save-data --headless --episodes 5

Saving is off by default. --save-data writes one dataset per episode.
--headless independently controls whether Meshcat is shown.

Uses ASSEMBLY and add_socket from simulation/iiwa_peg.py and assets/peg.sdf.
The existing socket is 20 mm tall, its entrance is at world z = 0.020 m,
and its center is world (0.55, 0). Positive depth and action point downward.
The pin remains welded to the WSG body. The gripper fingers stay 20 mm apart.

Policy interface:
    observation = [remaining_depth_m, measured_axial_velocity_m_per_s]
    action = [desired_axial_velocity_m_per_s], clipped to [0, max_speed]
Observations use measured physics state. Actions are commands, not measurements.
The arm controller maintains lateral position and orientation while following
the integrated axial command. IK supplies joint targets; inverse dynamics
and PD feedback supply effort-limited torques to the simulated plant.

With --save-data, each episode is a .npz with observations (T,2), actions (T,1),
next_observations (T,2), timestamps (T,), dones (T,), joint_positions (T,7),
next_joint_positions (T,7), depth (T,), next_depth (T,), axial_force (T,),
next_axial_force (T,), success (scalar), and metadata_json (JSON string).
All quantities use SI units. The force sign is positive for resistance to
insertion; only forces on the pin's collision body are included.

Teammate use:
    env = DirectInsertionEnv(meshcat=None)
    obs = env.reset(start_gap=0.01)
    obs, done, info = env.step([0.003])
Keep this same reset/step controller when replacing expert_action with a policy.
"""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import time
import uuid

import numpy as np
from manipulation.utils import ConfigureParser
from pydrake.all import (
    AddMultibodyPlantSceneGraph,
    ContactModel,
    DiagramBuilder,
    DiscreteContactApproximation,
    InverseDynamicsController,
    InverseKinematics,
    JacobianWrtVariable,
    MeshcatVisualizer,
    Parser,
    RotationMatrix,
    Saturation,
    Simulator,
    Solve,
    StartMeshcat,
)
from pydrake.multibody.parsing import (
    LoadModelDirectivesFromString,
    ProcessModelDirectives,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from simulation.iiwa_peg import ASSEMBLY, add_socket


class DirectInsertionEnv:
    """One-axis policy interface around a controlled, dynamic IIWA assembly."""

    def __init__(self, meshcat=None):
        self.control_dt = 0.020
        self.max_speed = 0.005
        self.goal_depth = 0.015
        self.depth_tolerance = 0.00015
        self.velocity_tolerance = 0.0005
        self.hold_time = 0.20
        self.timeout = 15.0
        self.force_limit = 20.0
        self.socket_entrance = np.array([0.55, 0.0, 0.020])
        self.insertion_axis = np.array([0.0, 0.0, -1.0])
        self.meshcat = meshcat

        builder = DiagramBuilder()
        self.plant, scene_graph = AddMultibodyPlantSceneGraph(builder, 0.001)
        self.plant.set_contact_model(ContactModel.kPoint)
        self.plant.set_discrete_contact_approximation(
            DiscreteContactApproximation.kSap
        )
        parser = Parser(self.plant)
        ConfigureParser(parser)
        parser.package_map().Add("project_assets", str(ROOT / "assets"))
        ProcessModelDirectives(LoadModelDirectivesFromString(ASSEMBLY), parser)
        add_socket(self.plant, parser)
        self.plant.Finalize()

        self.iiwa = self.plant.GetModelInstanceByName("iiwa")
        self.wsg = self.plant.GetModelInstanceByName("wsg")
        self.peg = self.plant.GetModelInstanceByName("peg")
        self.tip = self.plant.GetFrameByName("peg_tip", self.peg)
        self.peg_body = self.plant.GetBodyByName("peg_body", self.peg)
        self.world = self.plant.world_frame()
        arm_joints = [self.plant.GetJointByName(f"iiwa_joint_{i}", self.iiwa)
                      for i in range(1, 8)]
        self.arm_q_indices = [joint.position_start() for joint in arm_joints]
        self.arm_v_indices = [joint.velocity_start() for joint in arm_joints]
        self.tip_rotation = RotationMatrix.MakeXRotation(np.pi)

        # Include both arm and fingers, and the pin's welded mass, in dynamics.
        n = self.plant.num_positions()
        self.controller = builder.AddSystem(
            InverseDynamicsController(
                self.plant, kp=np.full(n, 400.0),
                ki=np.zeros(n), kd=np.full(n, 40.0),
                has_reference_acceleration=False,
            )
        )
        effort_limits = builder.AddSystem(Saturation(
            min_value=self.plant.GetEffortLowerLimits(),
            max_value=self.plant.GetEffortUpperLimits(),
        ))
        builder.Connect(self.plant.get_state_output_port(),
                        self.controller.get_input_port_estimated_state())
        builder.Connect(self.controller.get_output_port_control(),
                        effort_limits.get_input_port())
        builder.Connect(effort_limits.get_output_port(),
                        self.plant.get_actuation_input_port())
        if meshcat is not None:
            MeshcatVisualizer.AddToBuilder(builder, scene_graph, meshcat)
        self.diagram = builder.Build()

        # Full IK initializes the arm. Differential IK then advances its
        # reference continuously, preserving the redundant arm's posture.
        self.kinematic_context = self.plant.CreateDefaultContext()
        self.plant.SetPositions(self.kinematic_context, self.iiwa,
                               [0.0, 0.4, 0.0, -1.6, 0.0, 1.2, 0.0])
        self.plant.SetPositions(self.kinematic_context, self.wsg, [-0.010, 0.010])
        self.seed = self.plant.GetPositions(self.kinematic_context).copy()
        self.ik = InverseKinematics(self.plant, self.kinematic_context)
        self.position_constraint = self.ik.AddPositionConstraint(
            self.tip, np.zeros(3), self.world, np.zeros(3), np.zeros(3)
        ).evaluator()
        self.ik.AddOrientationConstraint(
            self.world, self.tip_rotation,
            self.tip, RotationMatrix(), 0.001,
        )
        for joint_index in self.plant.GetJointIndices(self.wsg):
            joint = self.plant.get_joint(joint_index)
            if joint.num_positions() == 1:
                i = joint.position_start()
                self.ik.prog().AddBoundingBoxConstraint(
                    self.seed[i], self.seed[i], self.ik.q()[i:i + 1]
                )
        self.posture_cost = self.ik.prog().AddQuadraticErrorCost(
            np.eye(n), self.seed, self.ik.q()
        ).evaluator()
        self.finished = True

    def _joint_target(self, depth, previous_q):
        target = self.socket_entrance + depth * self.insertion_axis
        # 1 micron target tolerance is well below the 0.5 mm radial clearance.
        self.position_constraint.UpdateLowerBound(target - 1e-6)
        self.position_constraint.UpdateUpperBound(target + 1e-6)
        # Follow the previous joint solution to avoid redundant-arm posture
        # jumps that can disrupt a submillimeter insertion trajectory.
        self.posture_cost.UpdateCoefficients(
            2.0 * np.eye(previous_q.size), -2.0 * previous_q,
            float(previous_q @ previous_q),
        )
        self.ik.prog().SetInitialGuess(self.ik.q(), previous_q)
        result = Solve(self.ik.prog())
        if not result.is_success():
            raise RuntimeError(f"IK failed at commanded depth {depth:.6f} m")
        q = result.GetSolution(self.ik.q())
        return q

    def _advance_joint_target(self, depth):
        """One differential-IK step along the fixed Cartesian insertion line."""
        self.plant.SetPositions(self.kinematic_context, self.q_command)
        pose = self.tip.CalcPoseInWorld(self.kinematic_context)
        target = self.socket_entrance + depth * self.insertion_axis
        rotation_error = (
            self.tip_rotation @ pose.rotation().inverse()
        ).ToAngleAxis()
        pose_error = np.concatenate([
            rotation_error.angle() * rotation_error.axis(),
            target - pose.translation(),
        ])
        jacobian = self.plant.CalcJacobianSpatialVelocity(
            self.kinematic_context, JacobianWrtVariable.kV,
            self.tip, np.zeros(3), self.world, self.world,
        )[:, self.arm_v_indices]
        joint_increment = np.linalg.lstsq(jacobian, pose_error, rcond=1e-6)[0]
        if np.max(np.abs(joint_increment)) > 0.02:
            raise RuntimeError("Differential IK requested an excessive joint step")
        q_next = self.q_command.copy()
        q_next[self.arm_q_indices] += joint_increment
        if (np.any(q_next < self.plant.GetPositionLowerLimits())
                or np.any(q_next > self.plant.GetPositionUpperLimits())):
            raise RuntimeError("Differential IK reached a joint position limit")
        return q_next

    def _measure(self):
        position = self.tip.CalcPoseInWorld(self.plant_context).translation()
        relative = position - self.socket_entrance
        depth = float(self.insertion_axis @ relative)
        lateral = np.linalg.norm(relative - depth * self.insertion_axis)
        jacobian = self.plant.CalcJacobianTranslationalVelocity(
            self.plant_context, JacobianWrtVariable.kV,
            self.tip, np.zeros(3), self.world, self.world,
        )
        velocity = float(self.insertion_axis @ (
            jacobian @ self.plant.GetVelocities(self.plant_context)
        ))
        contacts = self.plant.get_contact_results_output_port().Eval(
            self.plant_context
        )
        force = np.zeros(3)
        for i in range(contacts.num_point_pair_contacts()):
            contact = contacts.point_pair_contact_info(i)
            if contact.bodyB_index() == self.peg_body.index():
                force += contact.contact_force()
            elif contact.bodyA_index() == self.peg_body.index():
                force -= contact.contact_force()
        observation = np.array([self.goal_depth - depth, velocity])
        return observation, {
            "depth": depth,
            "lateral_error": float(lateral),
            "axial_force": float(-self.insertion_axis @ force),
            "pin_contact_force_norm": float(np.linalg.norm(force)),
            "joint_positions": self.plant.GetPositions(
                self.plant_context, self.iiwa
            ).copy(),
        }

    def reset(self, start_gap=0.010):
        """Start centered above the hole with zero joint velocities."""
        if not 0.001 <= start_gap <= 0.030:
            raise ValueError("start_gap must be between 0.001 and 0.030 m")
        self.simulator = Simulator(self.diagram)
        self.context = self.simulator.get_mutable_context()
        self.plant_context = self.plant.GetMyMutableContextFromRoot(self.context)
        self.controller_context = self.controller.GetMyMutableContextFromRoot(
            self.context
        )
        self.q_command = self._joint_target(-start_gap, self.seed)
        self.plant.SetPositions(self.plant_context, self.q_command)
        self.plant.SetVelocities(self.plant_context,
                                 np.zeros(self.plant.num_velocities()))
        self.controller.get_input_port_desired_state().FixValue(
            self.controller_context,
            np.concatenate([self.q_command, np.zeros_like(self.q_command)]),
        )
        self.simulator.set_target_realtime_rate(
            0.0 if self.meshcat is None else 1.0
        )
        self.simulator.Initialize()
        self.diagram.ForcedPublish(self.context)
        self.command_depth = -start_gap
        self.steps = 0
        self.stable_time = 0.0
        self.finished = False
        return self._measure()[0]

    def expert_action(self, observation):
        """Command downward speed proportional to remaining measured depth."""
        error = float(observation[0])
        speed = 0.0 if error <= self.depth_tolerance else np.clip(
            2.0 * error, 0.0, self.max_speed
        )
        return np.array([speed])

    def step(self, action):
        """Apply one axial command and return next_observation, done, info."""
        if self.finished:
            raise RuntimeError("Call reset() before stepping a finished episode")
        action = np.asarray(action, dtype=float)
        if action.size != 1 or not np.all(np.isfinite(action)):
            raise ValueError("action must contain one finite axial velocity")
        speed = float(np.clip(action.item(), 0.0, self.max_speed))
        target_depth = min(self.goal_depth,
                           self.command_depth + speed * self.control_dt)
        applied_speed = (target_depth - self.command_depth) / self.control_dt
        q_next = self._advance_joint_target(target_depth)
        q_velocity = (q_next - self.q_command) / self.control_dt
        self.controller.get_input_port_desired_state().FixValue(
            self.controller_context, np.concatenate([q_next, q_velocity])
        )
        self.q_command = q_next
        self.command_depth = target_depth
        self.steps += 1
        self.simulator.AdvanceTo(self.steps * self.control_dt)
        observation, info = self._measure()
        if not np.all(np.isfinite(observation)):
            raise RuntimeError("Nonfinite simulation state")

        settled = (
            abs(observation[0]) <= self.depth_tolerance
            and abs(observation[1]) <= self.velocity_tolerance
            and info["lateral_error"] <= 0.0001
            and applied_speed <= 1e-10
        )
        self.stable_time = self.stable_time + self.control_dt if settled else 0.0
        success = self.stable_time >= self.hold_time - 1e-9
        excessive_force = info["pin_contact_force_norm"] > self.force_limit
        timed_out = self.context.get_time() >= self.timeout - 1e-9
        self.finished = success or excessive_force or timed_out
        reason = "running"
        if success:
            reason = "success"
        elif excessive_force:
            reason = "force_limit"
        elif timed_out:
            reason = "timeout"
        info.update(success=success, reason=reason,
                    applied_action=np.array([applied_speed]))
        return observation, self.finished, info


def collect_episode(env, start_gap, destination, seed):
    """Run one trial, recording training data only when destination is a Path."""
    observation = env.reset(start_gap)
    fields = None
    if destination is not None:
        fields = {name: [] for name in (
            "observations", "actions", "next_observations", "timestamps", "dones",
            "joint_positions", "next_joint_positions", "depth", "next_depth",
            "axial_force", "next_axial_force", "lateral_error",
        )}
    done = False
    while not done:
        if fields is not None:
            _, before = env._measure()
            timestamp = env.context.get_time()
        next_observation, done, after = env.step(env.expert_action(observation))
        if fields is not None:
            row = {
                "observations": observation.copy(),
                "actions": after["applied_action"],
                "next_observations": next_observation.copy(),
                "timestamps": timestamp, "dones": done,
                "joint_positions": before["joint_positions"],
                "next_joint_positions": after["joint_positions"],
                "depth": before["depth"], "next_depth": after["depth"],
                "axial_force": before["axial_force"],
                "next_axial_force": after["axial_force"],
                "lateral_error": after["lateral_error"],
            }
            for name, value in row.items():
                fields[name].append(value)
        observation = next_observation

    if destination is None:
        print(f"Preview: {after['reason']}, "
              f"depth={after['depth'] * 1000:.3f} mm, "
              f"steps={env.steps}", flush=True)
        return after["success"]

    metadata = {
        "schema_version": 1,
        "observation_names": ["remaining_depth_m", "axial_velocity_m_per_s"],
        "action_names": ["desired_axial_velocity_m_per_s"],
        "action_bounds": [0.0, env.max_speed],
        "action_normalization": "none; values are in physical SI units",
        "control_dt": env.control_dt,
        "physics_dt": env.plant.time_step(),
        "goal_depth": env.goal_depth,
        "start_gap": float(start_gap), "seed": seed,
        "socket_entrance_world": env.socket_entrance.tolist(),
        "insertion_axis_world": env.insertion_axis.tolist(),
        "depth_tolerance": env.depth_tolerance,
        "velocity_tolerance": env.velocity_tolerance,
        "hold_time": env.hold_time, "force_limit": env.force_limit,
        "terminal_reason": after["reason"],
        "expert_gain_per_second": 2.0,
        "drake_version": importlib.metadata.version("drake"),
        "manipulation_version": importlib.metadata.version("manipulation"),
        "source_sha256": {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (Path(__file__).resolve(),
                         ROOT / "simulation/iiwa_peg.py", ROOT / "assets/peg.sdf")
        },
    }
    with destination.open("xb") as stream:
        np.savez_compressed(
            stream, **{key: np.asarray(value) for key, value in fields.items()},
            success=np.bool_(after["success"]),
            metadata_json=json.dumps(metadata),
        )
    print(f"{destination.name}: {after['reason']}, "
          f"depth={after['depth'] * 1000:.3f} mm, "
          f"steps={len(fields['actions'])}", flush=True)
    return after["success"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--save-data", action="store_true",
                        help="Save episode datasets. Default is preview only.")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=ROOT / "data/direct_insertion",
                        help="Dataset parent directory when --save-data is set.")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    meshcat = None if args.headless else StartMeshcat()
    env = DirectInsertionEnv(meshcat)
    output = None
    if args.save_data:
        output = args.output / (
            time.strftime("run_%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
        )
        output.mkdir(parents=True, exist_ok=False)
    print("Data saving enabled." if args.save_data else "Preview mode.")
    if meshcat is not None:
        print(f"Open Meshcat: {meshcat.web_url()}", flush=True)
        input("Open the URL, then press Enter to start insertion. ")
    rng = np.random.default_rng(args.seed)
    successes = 0
    for episode in range(args.episodes):
        gap = float(rng.uniform(0.005, 0.020))
        destination = None if output is None else output / f"episode_{episode:04d}.npz"
        successes += collect_episode(
            env, gap, destination, args.seed
        )
    if output is not None:
        print(f"Saved {args.episodes} episodes in {output}")
    print(f"Successful insertions: {successes}/{args.episodes}")
    if meshcat is not None:
        input("Press Enter to close Meshcat. ")


if __name__ == "__main__":
    main()
