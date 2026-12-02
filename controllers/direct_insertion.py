"""Preview aligned insertion or save expert demonstrations in Drake.

From the repository root, with the project environment activated:
    python controllers/direct_insertion.py
    python controllers/direct_insertion.py --save-data --headless --episodes 5

Saving is off by default. --save-data writes one dataset per episode.
--headless independently controls whether Meshcat is shown.

Uses ASSEMBLY and add_socket from simulation/iiwa_peg.py and assets/peg.sdf.
The socket is 40 mm tall, its entrance is at world z = 0.040 m,
and its center is world (0.55, 0). Positive depth and action point downward.
The pin is welded to the WSG body with the fingers positioned at its surface.

Two command interfaces with one low-level controller:
    step_pose(X_WT_cmd)  commanded peg-tip pose, a 4x4 matrix or RigidTransform.
                         This is the interface used by the classical expert and
                         by learned policies (learning/policy_runtime.py).
    step([speed])        the original one-axis interface: desired axial speed
                         in m/s, clipped to [0, max_speed]. It is converted into
                         a pose command that keeps the current lateral position
                         and orientation, so existing callers behave as before.
Every pose command passes through the same environment limits: at most
max_step_translation / max_step_rotation of change per control step, and no
commanded depth past goal_depth (a hard stop). Differential IK supplies joint
targets; inverse dynamics and PD feedback supply effort-limited torques.

observation (legacy 2-vector) = [remaining_depth_m, measured_axial_velocity_m_per_s]
env.observe() returns the full measured state as a dict; see observe().

Success is defined only by the measured physical state, so classical and
learned controllers are judged identically: remaining depth within
depth_tolerance, axial speed within velocity_tolerance and lateral error within
lateral_tolerance, held continuously for hold_time.

With --save-data, each episode is a .npz (schema_version 2) containing the
version-1 fields (observations (T,2), actions (T,1), next_observations (T,2),
timestamps (T,), dones (T,), joint_positions (T,7), next_joint_positions (T,7),
depth (T,), next_depth (T,), axial_force (T,), next_axial_force (T,),
lateral_error (T,)) plus
    tip_pose (T,4,4)          measured W_X_T at the step's start time
    next_tip_pose (T,4,4)     measured W_X_T after the step
    command_pose (T,4,4)      the commanded W_X_T applied during the step
                              (the action label for behavior cloning)
    tip_velocity (T,6)        measured spatial velocity of T in W, [w; v]
    contact_wrench (T,6)      contact wrench on the peg about the tip origin,
                              expressed in W, [torque; force]
    joint_velocities (T,7)
    socket_pose (4,4)         W_X_S, constant for the episode
    success (scalar), metadata_json (JSON string).
Row k pairs the measurement at time k*control_dt with the command chosen from
it. All quantities use SI units. axial_force is positive for resistance to
insertion; only forces on the pin's collision body are included.

Teammate use:
    env = DirectInsertionEnv(meshcat=None)
    obs = env.reset(start_gap=0.01)
    obs, done, info = env.step([0.003])          # one-axis interface
    expert = ClassicalInsertionExpert(env)
    obs, done, info = env.step_pose(expert.act(env.observe()))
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
from pydrake.geometry import Meshcat
from manipulation.utils import ConfigureParser
from pydrake.all import (
    AddMultibodyPlantSceneGraph,
    AngleAxis,
    ContactModel,
    DiagramBuilder,
    DiscreteContactApproximation,
    InverseDynamicsController,
    InverseKinematics,
    JacobianWrtVariable,
    MeshcatVisualizer,
    Parser,
    RigidTransform,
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
from simulation.iiwa_peg import ASSEMBLY, GRIPPER_POSITIONS, SOCKET_DEPTH, SOCKET_ENTRANCE, add_socket

SCHEMA_VERSION = 2
DEFAULT_START_GAP_RANGE = (0.005, 0.020)


def as_rigid_transform(pose):
    """Accept a RigidTransform or a 4x4 homogeneous matrix."""
    if isinstance(pose, RigidTransform):
        return pose
    matrix = np.asarray(pose, dtype=float)
    if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
        raise ValueError("pose must be a finite 4x4 matrix or a RigidTransform")
    return RigidTransform(RotationMatrix(matrix[:3, :3]), matrix[:3, 3])


class DirectInsertionEnv:
    """Pose-commanded interface around a controlled, dynamic IIWA assembly."""

    def __init__(self, meshcat=None):
        self.control_dt = 0.020
        self.max_speed = 0.005
        self.goal_depth = SOCKET_DEPTH
        self.command_depth_margin = 0.0
        self.depth_tolerance = 0.00015
        self.velocity_tolerance = 0.0005
        self.lateral_tolerance = 0.0001
        self.require_lateral_alignment = True
        self.seat_on_table = False
        self.table_contact_min_force = 0.1
        self.hold_time = 0.20
        self.timeout = 30.0
        self.force_limit = 30.0
        # Environment limits applied to every pose command (expert or learned)
        self.max_step_translation = 0.001  # m per control step
        self.max_step_rotation = 0.01  # rad per control step
        self.max_lateral_offset = 0.005  # m,
        self.socket_entrance = np.array(SOCKET_ENTRANCE)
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
        self.table_body = self.plant.GetBodyByName("link", self.plant.GetModelInstanceByName("table"))
        self.world = self.plant.world_frame()
        arm_joints = [self.plant.GetJointByName(f"iiwa_joint_{i}", self.iiwa)
                      for i in range(1, 8)]
        self.arm_q_indices = [joint.position_start() for joint in arm_joints]
        self.arm_v_indices = [joint.velocity_start() for joint in arm_joints]
        self.tip_rotation = RotationMatrix.MakeXRotation(np.pi)
        # Socket entrance frame S - aligned tip orientation, +Z into the hole
        self.X_WS = RigidTransform(self.tip_rotation, self.socket_entrance)
        self.command_limit_pose = None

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
        self.plant.SetPositions(self.kinematic_context, self.wsg, GRIPPER_POSITIONS)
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

    def depth_of(self, position):
        """Signed depth of a world point past the entrance along the axis."""
        return float(self.insertion_axis @ (np.asarray(position) - self.socket_entrance))

    def lateral_of(self, position):
        """World-frame lateral displacement of a point from the socket axis."""
        relative = np.asarray(position) - self.socket_entrance
        return relative - (self.insertion_axis @ relative) * self.insertion_axis

    @property
    def command_depth(self):
        return self.depth_of(self.command_pose.translation())

    def _joint_target(self, position, previous_q, rotation=None):
        """Full IK for an aligned tip orientation at a world position."""
        target = np.asarray(position, dtype=float)
        if rotation is not None:
            ik = InverseKinematics(self.plant, self.kinematic_context)
            ik.AddPositionConstraint(self.tip, np.zeros(3), self.world,
                                     target - 1e-6, target + 1e-6)
            ik.AddOrientationConstraint(self.world, rotation, self.tip,
                                        RotationMatrix(), 1e-5)
            for index in self.plant.GetJointIndices(self.wsg):
                joint = self.plant.get_joint(index)
                if joint.num_positions() == 1:
                    i = joint.position_start()
                    ik.prog().AddBoundingBoxConstraint(
                        previous_q[i], previous_q[i], ik.q()[i:i + 1])
            ik.prog().AddQuadraticErrorCost(np.eye(previous_q.size), previous_q, ik.q())
            ik.prog().SetInitialGuess(ik.q(), previous_q)
            result = Solve(ik.prog())
            if not result.is_success():
                raise RuntimeError("IK failed for the tilted insertion start")
            return result.GetSolution(ik.q())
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
            raise RuntimeError(f"IK failed for tip position {target}")
        return result.GetSolution(self.ik.q())

    def _advance_joint_target(self, X_WT_target):
        """One differential-IK step from the commanded joints toward a pose."""
        self.plant.SetPositions(self.kinematic_context, self.q_command)
        pose = self.tip.CalcPoseInWorld(self.kinematic_context)
        rotation_error = (
            X_WT_target.rotation() @ pose.rotation().inverse()
        ).ToAngleAxis()
        pose_error = np.concatenate([
            rotation_error.angle() * rotation_error.axis(),
            X_WT_target.translation() - pose.translation(),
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

    def _limit_command(self, X_WT_requested):
        """Apply the environment's per-step and depth limits to a command."""
        previous = self.command_pose
        p_prev = previous.translation()
        p = np.array(X_WT_requested.translation(), dtype=float)
        limit_axis = self.insertion_axis
        limit_depth = self.depth_of(p)
        if self.command_limit_pose is not None:
            limit_axis = self.command_limit_pose.rotation().matrix()[:, 2]
            limit_depth = float(limit_axis @ (p - self.command_limit_pose.translation()))
        overshoot = limit_depth - (self.goal_depth + self.command_depth_margin)
        if overshoot > 0.0:
            p = p - overshoot * limit_axis
        delta = p - p_prev
        distance = float(np.linalg.norm(delta))
        if distance > self.max_step_translation:
            p = p_prev + delta * (self.max_step_translation / distance)

        R_prev = previous.rotation()
        relative = (R_prev.inverse() @ X_WT_requested.rotation()).ToAngleAxis()
        if relative.angle() > self.max_step_rotation:
            R = R_prev @ RotationMatrix(
                AngleAxis(self.max_step_rotation, relative.axis())
            )
        else:
            R = X_WT_requested.rotation()
        return RigidTransform(R, p)

    def observe(self):
        """Measured state (plus the last command) as a dict of numpy values.

        This is the observation interface shared by the classical expert and
        learned policies. Keys:
            time, joint_positions (7), joint_velocities (7),
            tip_pose (4,4) W_X_T, tip_velocity (6) [w; v] of T in W,
            contact_wrench (6) [torque about tip; force] on the peg in W,
            socket_pose (4,4) W_X_S (privileged state),
            command_pose (4,4) last commanded W_X_T,
            depth, remaining_depth, axial_velocity, lateral_error,
            axial_force, pin_contact_force_norm.
        """
        X_WT = self.tip.CalcPoseInWorld(self.plant_context)
        position = X_WT.translation()
        depth = self.depth_of(position)
        lateral = float(np.linalg.norm(self.lateral_of(position)))
        V_WT = self.tip.CalcSpatialVelocityInWorld(self.plant_context)
        tip_velocity = np.concatenate([V_WT.rotational(), V_WT.translational()])
        velocity = float(self.insertion_axis @ V_WT.translational())

        contacts = self.plant.get_contact_results_output_port().Eval(
            self.plant_context
        )
        force = np.zeros(3)
        torque = np.zeros(3)
        table_force = np.zeros(3)
        for i in range(contacts.num_point_pair_contacts()):
            contact = contacts.point_pair_contact_info(i)
            # contact_force() is the force on body B, applied at the contact point
            if contact.bodyB_index() == self.peg_body.index():
                f = contact.contact_force()
            elif contact.bodyA_index() == self.peg_body.index():
                f = -contact.contact_force()
            else:
                continue
            force += f
            if (contact.bodyA_index() == self.table_body.index()
                    or contact.bodyB_index() == self.table_body.index()):
                table_force += f
            torque += np.cross(contact.contact_point() - position, f)

        return {
            "time": float(self.context.get_time()),
            "joint_positions": self.plant.GetPositions(
                self.plant_context, self.iiwa
            ).copy(),
            "joint_velocities": self.plant.GetVelocities(
                self.plant_context, self.iiwa
            ).copy(),
            "tip_pose": X_WT.GetAsMatrix4(),
            "tip_velocity": tip_velocity,
            "contact_wrench": np.concatenate([torque, force]),
            "socket_pose": self.X_WS.GetAsMatrix4(),
            "command_pose": self.command_pose.GetAsMatrix4(),
            "depth": depth,
            "remaining_depth": self.goal_depth - depth,
            "axial_velocity": velocity,
            "lateral_error": lateral,
            "axial_force": float(-self.insertion_axis @ force),
            "pin_contact_force_norm": float(np.linalg.norm(force)),
            "peg_table_contact_force_norm": float(np.linalg.norm(table_force)),
        }

    def _measure(self):
        """Legacy (observation, info) pair; info is observe()."""
        info = self.observe()
        observation = np.array([info["remaining_depth"], info["axial_velocity"]])
        return observation, info


    def reset(self, start_gap=0.010, lateral_offset=(0.0, 0.0),
              rotation_offset=(0.0, 0.0, 0.0)):
        """Start above the hole, at rest, with an aligned tip orientation.

        start_gap: height of the tip above the entrance along the axis (m).
        lateral_offset: world (x, y) offset of the tip from the socket axis (m).
        rotation_offset: world rotation vector applied to the aligned pose (rad).
        """
        if not 0.001 <= start_gap <= 0.030:
            raise ValueError("start_gap must be between 0.001 and 0.030 m")
        lateral_offset = np.asarray(lateral_offset, dtype=float)
        rotation_offset = np.asarray(rotation_offset, dtype=float)
        if (rotation_offset.shape != (3,) or not np.all(np.isfinite(rotation_offset))
                or np.linalg.norm(rotation_offset) > np.deg2rad(20)):
            raise ValueError("rotation_offset must be finite with magnitude <= 20 degrees")
        if (lateral_offset.shape != (2,)
                or np.linalg.norm(lateral_offset) > self.max_lateral_offset):
            raise ValueError("lateral_offset must be a world (x, y) pair with "
                             f"norm <= {self.max_lateral_offset} m")
        self.simulator = Simulator(self.diagram)
        self.context = self.simulator.get_mutable_context()
        self.plant_context = self.plant.GetMyMutableContextFromRoot(self.context)
        self.controller_context = self.controller.GetMyMutableContextFromRoot(
            self.context
        )
        start = (self.socket_entrance - start_gap * self.insertion_axis
                 + np.array([lateral_offset[0], lateral_offset[1], 0.0]))
        angle = np.linalg.norm(rotation_offset)
        rotation = self.tip_rotation
        if angle > 1e-12:
            rotation = RotationMatrix(AngleAxis(angle, rotation_offset / angle)) @ rotation
            self.q_command = self._joint_target(start, self.seed, rotation=rotation)
        else:
            self.q_command = self._joint_target(start, self.seed)
        self.command_pose = RigidTransform(rotation, start)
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
        self.steps = 0
        self.stable_time = 0.0
        self.finished = False
        return self._measure()[0]

    def expert_action(self, observation):
        """Legacy one-axis expert: downward speed proportional to remaining depth."""
        error = float(observation[0])
        speed = 0.0 if error <= self.depth_tolerance else np.clip(
            2.0 * error, 0.0, self.max_speed
        )
        return np.array([speed])

    def step(self, action):
        """Apply one axial speed command; keeps lateral position and rotation."""
        if self.finished:
            raise RuntimeError("Call reset() before stepping a finished episode")
        action = np.asarray(action, dtype=float)
        if action.size != 1 or not np.all(np.isfinite(action)):
            raise ValueError("action must contain one finite axial velocity")
        speed = float(np.clip(action.item(), 0.0, self.max_speed))
        target_depth = min(self.goal_depth,
                           self.command_depth + speed * self.control_dt)
        p = (self.command_pose.translation()
             + (target_depth - self.command_depth) * self.insertion_axis)
        return self.step_pose(RigidTransform(self.command_pose.rotation(), p))

    def step_pose(self, X_WT_cmd):
        """Apply one commanded tip pose for control_dt; return obs, done, info."""
        if self.finished:
            raise RuntimeError("Call reset() before stepping a finished episode")
        requested = as_rigid_transform(X_WT_cmd)
        command = self._limit_command(requested)
        previous_position = self.command_pose.translation()
        q_next = self._advance_joint_target(command)
        q_velocity = (q_next - self.q_command) / self.control_dt
        self.controller.get_input_port_desired_state().FixValue(
            self.controller_context, np.concatenate([q_next, q_velocity])
        )
        self.q_command = q_next
        self.command_pose = command
        self.steps += 1
        self.simulator.AdvanceTo(self.steps * self.control_dt)
        observation, info = self._measure()
        if not np.all(np.isfinite(observation)):
            raise RuntimeError("Nonfinite simulation state")

        seated = abs(info["remaining_depth"]) <= self.depth_tolerance
        if self.seat_on_table:
            seated = (abs(info["remaining_depth"]) <= 0.001
                      and info["peg_table_contact_force_norm"] >= self.table_contact_min_force)
        if self.seat_on_table:
            success = seated
        else:
            settled = (
                seated
                and abs(info["axial_velocity"]) <= self.velocity_tolerance
                and (not self.require_lateral_alignment
                     or info["lateral_error"] <= self.lateral_tolerance)
            )
            self.stable_time = self.stable_time + self.control_dt if settled else 0.0
            success = self.stable_time >= self.hold_time - 1e-9
        excessive_force = info["pin_contact_force_norm"] > self.force_limit
        if self.seat_on_table and success:
            excessive_force = False  # First table contact is the terminal seating event.
        else:
            success = success and not excessive_force
        timed_out = self.context.get_time() >= self.timeout - 1e-9
        self.finished = success or excessive_force or timed_out
        reason = "running"
        if success:
            reason = "success"
        elif excessive_force:
            reason = "force_limit"
        elif timed_out:
            reason = "timeout"
        displacement = command.translation() - previous_position
        info.update(
            success=success, reason=reason,
            applied_action=np.array([
                float(self.insertion_axis @ displacement) / self.control_dt
            ]),
            applied_command_pose=command.GetAsMatrix4(),
            command_clipped=not command.IsNearlyEqualTo(requested, 1e-12),
        )
        return observation, self.finished, info


class ClassicalInsertionExpert:
    """Privileged-state expert that commands tip poses.

    It moves the commanded tip laterally onto the socket axis (at most
    max_lateral_speed), holds at least align_clearance above the entrance until
    aligned, and descends at a speed proportional to the measured remaining
    depth, as the original one-axis expert did. With zero lateral offset it
    reproduces the original expert's commands exactly.
    """

    def __init__(self, env, depth_gain=2.0, max_lateral_speed=0.002,
                 align_tolerance=0.00005, align_clearance=0.002):
        self.env = env
        self.depth_gain = depth_gain
        self.max_lateral_speed = max_lateral_speed
        self.align_tolerance = align_tolerance
        self.align_clearance = align_clearance

    def reset(self):
        pass

    def act(self, obs):
        env = self.env
        dt = env.control_dt
        p_cmd = np.asarray(obs["command_pose"])[:3, 3]
        depth_cmd = env.depth_of(p_cmd)
        lateral = env.lateral_of(p_cmd)
        lateral_norm = float(np.linalg.norm(lateral))
        max_move = self.max_lateral_speed * dt
        if lateral_norm > max_move:
            lateral_next = lateral * (1.0 - max_move / lateral_norm)
        else:
            lateral_next = np.zeros(3)

        error = float(obs["remaining_depth"])
        speed = 0.0 if error <= env.depth_tolerance else float(np.clip(
            self.depth_gain * error, 0.0, env.max_speed
        ))
        target_depth = min(env.goal_depth, depth_cmd + speed * dt)
        if np.linalg.norm(lateral_next) > self.align_tolerance:
            target_depth = min(target_depth,
                               max(depth_cmd, -self.align_clearance))
        p = env.socket_entrance + target_depth * env.insertion_axis + lateral_next
        return RigidTransform(env.tip_rotation, p).GetAsMatrix4()


class ForceFeedbackInsertionExpert(ClassicalInsertionExpert):
    """Damped force/torque admittance for chamfer capture and insertion.

    Contact compliance operates throughout insertion, including rotations about
    X/Y. Axial reference lead is limited to avoid winding up against a blockage.
    """

    def __init__(self, env, force_target=3.0, chamfer_capture=False):
        super().__init__(env)
        if not np.isfinite(force_target) or not 0 < force_target < env.force_limit:
            raise ValueError("force_target must lie between zero and the force limit")
        self.force_target = float(force_target)
        self.chamfer_capture = chamfer_capture
        self.lateral_damping = 1000.0  # N s/m
        self.rotation_damping = 0.3  # N m s/rad
        self.centering_gain = 1.0  # 1/s
        self.orientation_gain = 1.0  # 1/s
        self.max_lateral_speed = 0.002  # m/s
        self.max_angular_speed = 0.15  # rad/s
        self.compliance_point_offset = 0.020  # m ahead of the peg tip
        self.max_reference_lead = 0.00005  # m
        self.reset()

    def reset(self):
        self.filtered_wrench = np.zeros(6)
        self.contact_seen = False
        self.lateral_velocity = np.zeros(3)

    def act(self, obs):
        env = self.env
        dt = env.control_dt
        socket = as_rigid_transform(obs["socket_pose"])
        axis = socket.rotation().matrix()[:, 2]
        entrance = socket.translation()
        def depth_of(position):
            return float(axis @ (position - entrance))

        def lateral_of(position):
            delta = position - entrance
            return delta - axis * float(axis @ delta)
        pose = as_rigid_transform(obs["tip_pose"])
        depth = depth_of(pose.translation())
        remaining_depth = env.goal_depth - depth
        alpha = dt / (0.01 + dt)
        self.filtered_wrench += alpha * (
            np.asarray(obs["contact_wrench"]) - self.filtered_wrench
        )
        torque, force = self.filtered_wrench[:3], self.filtered_wrench[3:]
        self.contact_seen |= float(obs["pin_contact_force_norm"]) > 0.1
        lateral_force = force - axis * float(axis @ force)
        centering_gain = 0.0 if self.contact_seen else self.centering_gain
        if self.chamfer_capture and not self.contact_seen and depth < 0.003:
            centering_gain = 0.0
        lateral_velocity = (
            -centering_gain * lateral_of(pose.translation())
            + lateral_force / self.lateral_damping
        )
        force_squared = float(force @ force)
        if force_squared > 0.04:
            pressure_center = np.cross(force, torque) / force_squared
            pressure_center -= axis * float(axis @ pressure_center)
            lateral_velocity -= 0.5 * pressure_center
        speed = np.linalg.norm(lateral_velocity)
        if speed > self.max_lateral_speed:
            lateral_velocity *= self.max_lateral_speed / speed
        self.lateral_velocity += dt / (0.03 + dt) * (
            lateral_velocity - self.lateral_velocity)
        lateral_velocity = self.lateral_velocity

        resistance = max(0.0, -float(axis @ np.asarray(obs["contact_wrench"])[3:]), -float(axis @ force))
        free_speed = min(0.002, max(0.0, 2.0 * remaining_depth))
        if self.chamfer_capture and depth < 0.003:
            free_speed = min(free_speed, 0.0005)
        axial_speed = np.clip(free_speed - resistance * 0.001 / self.force_target,
                              -0.002, 0.002)
        rotation_error = (socket.rotation() @ pose.rotation().inverse()).ToAngleAxis()
        orientation_gain = 0.0 if self.contact_seen else self.orientation_gain
        if self.chamfer_capture and not self.contact_seen and depth < 0.003:
            orientation_gain = 0.0
        pivot_offset = self.compliance_point_offset * axis
        pivot_torque = torque - np.cross(pivot_offset, force)
        omega = (orientation_gain * rotation_error.angle() * rotation_error.axis()
                 + pivot_torque / self.rotation_damping)
        omega_norm = np.linalg.norm(omega)
        if omega_norm > self.max_angular_speed:
            omega *= self.max_angular_speed / omega_norm
            omega_norm = self.max_angular_speed
        reference = as_rigid_transform(obs["command_pose"])
        rotation = reference.rotation()
        if omega_norm > 1e-12:
            rotation = RotationMatrix(AngleAxis(omega_norm * dt, omega / omega_norm)) @ rotation
        position = reference.translation() + dt * (lateral_velocity + axial_speed * axis)
        position -= dt * np.cross(omega, pivot_offset)
        lead = depth_of(position) - depth
        if lead > self.max_reference_lead:
            position -= axis * (lead - self.max_reference_lead)
        return RigidTransform(rotation, position).GetAsMatrix4()


RECORD_KEYS = (
    "observations", "actions", "next_observations", "timestamps", "dones",
    "joint_positions", "next_joint_positions", "depth", "next_depth",
    "axial_force", "next_axial_force", "lateral_error",
    "tip_pose", "next_tip_pose", "command_pose", "tip_velocity",
    "contact_wrench", "joint_velocities",
)


def run_episode(env, controller, start_gap, lateral_offset=(0.0, 0.0),
                record=False, rotation_offset=(0.0, 0.0, 0.0)):
    """Run one closed-loop trial with any controller exposing act(obs)->pose.

    Returns (summary, fields). fields is None unless record is True.
    Controller exceptions (e.g. IK failures from an infeasible command) end
    the trial as a failure with reason "error: ...".
    """
    observation = env.reset(start_gap, lateral_offset, rotation_offset=rotation_offset)
    if hasattr(controller, "reset"):
        controller.reset()
    fields = {name: [] for name in RECORD_KEYS} if record else None
    peak_force = 0.0
    peak_insertion_force = 0.0
    done = False
    after = env.observe()
    after.update(success=False, reason="running")
    while not done:
        before = env.observe()
        try:
            command = controller.act(before)
            next_observation, done, after = env.step_pose(command)
        except RuntimeError as error:
            after = env.observe()
            after.update(success=False, reason=f"error: {error}")
            env.finished = True
            break
        peak_force = max(peak_force, before["pin_contact_force_norm"],
                         after["pin_contact_force_norm"])
        peak_insertion_force = max(peak_insertion_force, before["pin_contact_force_norm"])
        if not (env.seat_on_table and after["success"]):
            peak_insertion_force = max(peak_insertion_force, after["pin_contact_force_norm"])
        if fields is not None:
            row = {
                "observations": observation.copy(),
                "actions": after["applied_action"],
                "next_observations": next_observation.copy(),
                "timestamps": before["time"], "dones": done,
                "joint_positions": before["joint_positions"],
                "next_joint_positions": after["joint_positions"],
                "depth": before["depth"], "next_depth": after["depth"],
                "axial_force": before["axial_force"],
                "next_axial_force": after["axial_force"],
                "lateral_error": after["lateral_error"],
                "tip_pose": before["tip_pose"],
                "next_tip_pose": after["tip_pose"],
                "command_pose": after["applied_command_pose"],
                "tip_velocity": before["tip_velocity"],
                "contact_wrench": before["contact_wrench"],
                "joint_velocities": before["joint_velocities"],
            }
            for name, value in row.items():
                fields[name].append(value)
        observation = next_observation

    end_time = env.context.get_time()
    summary = {
        "final_table_contact_force": after["peg_table_contact_force_norm"],
        "success": bool(after["success"]),
        "reason": after["reason"],
        "end_time": float(end_time),
        "completion_time": (float(end_time - (0.0 if env.seat_on_table else env.hold_time))
                            if after["success"] else float("nan")),
        "peak_force": float(peak_force),
        "peak_insertion_force": float(peak_insertion_force),
        "final_depth": float(after["depth"]),
        "final_lateral_error": float(after["lateral_error"]),
        "steps": int(env.steps),
    }
    return summary, fields


def save_episode(env, fields, summary, destination, episode_metadata):
    """Write one recorded episode as a schema-version-2 .npz."""
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "observation_names": ["remaining_depth_m", "axial_velocity_m_per_s"],
        "action_names": ["desired_axial_velocity_m_per_s"],
        "action_bounds": [0.0, env.max_speed],
        "action_normalization": "none; values are in physical SI units",
        "pose_action": "command_pose: commanded W_X_T (4x4) applied for one control_dt",
        "frames": {"T": "peg_tip", "S": "socket entrance, +Z into hole",
                   "W": "world"},
        "control_dt": env.control_dt,
        "physics_dt": env.plant.time_step(),
        "goal_depth": env.goal_depth,
        "socket_entrance_world": env.socket_entrance.tolist(),
        "insertion_axis_world": env.insertion_axis.tolist(),
        "depth_tolerance": env.depth_tolerance,
        "velocity_tolerance": env.velocity_tolerance,
        "lateral_tolerance": env.lateral_tolerance,
        "hold_time": env.hold_time, "force_limit": env.force_limit,
        "max_step_translation": env.max_step_translation,
        "max_step_rotation": env.max_step_rotation,
        "terminal_reason": summary["reason"],
        "summary": summary,
        "expert_gain_per_second": 2.0,
        "drake_version": importlib.metadata.version("drake"),
        "manipulation_version": importlib.metadata.version("manipulation"),
        "source_sha256": {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (Path(__file__).resolve(),
                         ROOT / "simulation/iiwa_peg.py", ROOT / "assets/peg.sdf")
        },
        **episode_metadata,
    }
    with destination.open("xb") as stream:
        np.savez_compressed(
            stream, **{key: np.asarray(value) for key, value in fields.items()},
            socket_pose=env.X_WS.GetAsMatrix4(),
            success=np.bool_(summary["success"]),
            metadata_json=json.dumps(metadata),
        )


def sample_reset(rng, start_gap_range=DEFAULT_START_GAP_RANGE,
                 lateral_offset_max=0.0):
    """Draw one reset configuration.

    With lateral_offset_max == 0 only the start gap is drawn, so a given seed
    yields the same start gaps as the original one-axis collector.
    """
    gap = float(rng.uniform(*start_gap_range))
    offset = (0.0, 0.0)
    if lateral_offset_max > 0.0:
        radius = lateral_offset_max * np.sqrt(rng.uniform())
        angle = rng.uniform(0.0, 2.0 * np.pi)
        offset = (float(radius * np.cos(angle)), float(radius * np.sin(angle)))
    return {"start_gap": gap, "lateral_offset": offset}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--controller", choices=("position", "force"),
                        default="position")
    parser.add_argument("--force-target", type=float, default=3.0,
                        help="Axial resistance threshold for compliance, in N.")
    parser.add_argument("--chamfer-capture", action="store_true",
                        help="Retain lateral offset and tilt until contact, then guide insertion.")
    parser.add_argument("--start-tilt-range-deg", type=float, nargs=2, default=[0.0, 0.0],
                        help="Random initial tilt magnitude about world X/Y, in degrees.")
    parser.add_argument("--save-data", action="store_true",
                        help="Save episode datasets. Default is preview only.")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--start-gap-range", type=float, nargs=2,
                        default=list(DEFAULT_START_GAP_RANGE), metavar=("MIN", "MAX"),
                        help="Uniform start-gap range in m (default 0.005 0.020).")
    parser.add_argument("--lateral-offset-max", type=float, default=0.0,
                        help="Max world-xy start offset in m (default 0: centered).")
    parser.add_argument("--output", type=Path, default=ROOT / "data/direct_insertion",
                        help="Dataset parent directory when --save-data is set.")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    tilt_min, tilt_max = args.start_tilt_range_deg
    if not np.all(np.isfinite([tilt_min, tilt_max])) or not 0 <= tilt_min <= tilt_max <= 20:
        parser.error("Tilt range must satisfy 0 <= MIN <= MAX <= 20 degrees")
    meshcat = None if args.headless else StartMeshcat()
    env = DirectInsertionEnv(meshcat)
    if meshcat is not None:
        camera = Meshcat.PerspectiveCamera()
        camera.near = 0.0001
        camera.far = 10.0
        camera.fov = 45.0
        meshcat.SetCamera(camera)

        meshcat.SetCameraPose(
            [0.580, -0.040, 0.075],
            [0.550,  0.000, 0.025],
        )
    if args.controller == "force":
        env.control_dt = 0.005
        env.timeout = 25.0
    expert = (ForceFeedbackInsertionExpert(env, args.force_target, args.chamfer_capture)
              if args.controller == "force" else ClassicalInsertionExpert(env))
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
        reset = sample_reset(rng, args.start_gap_range, args.lateral_offset_max)
        if tilt_max > 0:
            tilt = np.deg2rad(rng.uniform(tilt_min, tilt_max))
            angle = rng.uniform(0, 2 * np.pi)
            reset["rotation_offset"] = (tilt * np.cos(angle), tilt * np.sin(angle), 0.0)
        summary, fields = run_episode(env, expert, record=output is not None,
                                      **reset)
        name = f"episode_{episode:04d}"
        if output is not None:
            destination = output / f"{name}.npz"
            save_episode(env, fields, summary, destination, {
                "seed": args.seed, "episode_index": episode,
                "start_gap": reset["start_gap"],
                "lateral_offset": list(reset["lateral_offset"]),
                "rotation_offset": list(reset.get("rotation_offset", (0.0, 0.0, 0.0))),
                "start_gap_range": list(args.start_gap_range),
                "lateral_offset_max": args.lateral_offset_max,
                "controller": type(expert).__name__,
                "force_target": (expert.force_target
                                 if args.controller == "force" else None),
                "chamfer_capture": args.chamfer_capture,
            })
        print(f"{name}: {summary['reason']}, "
              f"depth={summary['final_depth'] * 1000:.3f} mm, "
              f"peak force={summary['peak_force']:.2f} N, "
              f"steps={summary['steps']}", flush=True)
        successes += summary["success"]
    if output is not None:
        print(f"Saved {args.episodes} episodes in {output}")
    print(f"Successful insertions: {successes}/{args.episodes}")
    if meshcat is not None:
        input("Press Enter to close Meshcat. ")


if __name__ == "__main__":
    main()
