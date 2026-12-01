"""Contact insertion variants with no access to the physical socket pose."""

import numpy as np
from pydrake.all import AngleAxis, RigidTransform, RotationMatrix


class ContactInsertionController:
    def __init__(self, dt, estimated_socket, goal_depth, method, insertion_force=2.5,
                 seating_depth=None):
        self.dt = dt
        self.socket = RigidTransform(estimated_socket)
        self.goal_depth = goal_depth
        self.insertion_force = insertion_force
        self.seating_depth = goal_depth if seating_depth is None else seating_depth
        self.approach_distance = 0.001
        self.approach_speed = 0.00035
        self.bulk_speed = 0.0025
        self.features = set(method.split("+"))
        self.reset()

    def reset(self):
        self.wrench = np.zeros(6)
        self.time = 0.0
        self.window_time = 0.0
        self.window_depth = None
        self.mode = "insert"
        self.mode_start = 0.0
        self.recoveries = 0
        self.recovery_events = []
        self.phase = "insert"
        self.phase_events = []
        self.contact_seen = False
        self.rotation_equilibrium = self.socket.rotation()
        self.position_equilibrium = self.socket.translation().copy()
        self.search_direction = np.zeros(3)
        self.recovery_direction = np.zeros(3)

    def act(self, obs):
        dt = self.dt
        self.time += dt
        measured = RigidTransform(RotationMatrix(obs["tip_pose"][:3, :3]), obs["tip_pose"][:3, 3])
        reference = RigidTransform(RotationMatrix(obs["command_pose"][:3, :3]), obs["command_pose"][:3, 3])
        R = self.socket.rotation().matrix()
        axis = R[:, 2]
        depth = float(axis @ (measured.translation() - self.socket.translation()))
        self.wrench += dt / (0.01 + dt) * (obs["contact_wrench"] - self.wrench)
        force, torque = self.wrench[3:], self.wrench[:3]
        if self.phase == "insert" and depth >= self.seating_depth - self.approach_distance:
            self.phase = "approach"
            self.phase_events.append({"time_s": self.time, "phase": self.phase})
        force_squared = float(force @ force)
        if force_squared > 0.04:
            pressure_center = np.cross(force, torque) / force_squared
            pressure_center -= axis * float(axis @ pressure_center)
            distance = np.linalg.norm(pressure_center)
            if distance > 0.0001:
                self.search_direction = -pressure_center / distance
        self.contact_seen |= np.linalg.norm(obs["contact_wrench"]) > 0.1
        if self.window_depth is None:
            self.window_depth = depth
        if self.time - self.window_time >= 1.0:
            stalled = self.contact_seen and depth - self.window_depth < 0.0001
            if stalled and self.mode == "insert":
                if "unload" in self.features:
                    self.mode = "unload"
                elif "dither" in self.features:
                    self.mode = "dither"
                if self.mode != "insert":
                    self.mode_start = self.time
                    self.recoveries += 1
                    self.recovery_events.append({"time_s": self.time, "mode": self.mode})
                    self.recovery_direction = self.search_direction.copy()
            self.window_time = self.time
            self.window_depth = depth

        elapsed = self.time - self.mode_start
        if self.mode == "unload" and elapsed >= 0.6:
            self.mode = "dither" if "dither" in self.features else "insert"
            self.mode_start = self.time
            self.window_time = self.time
            self.window_depth = depth
        elif self.mode == "dither" and elapsed >= 2.0:
            self.mode = "insert"
            self.window_time = self.time
            self.window_depth = depth

        remaining = max(0.0, self.goal_depth - depth)
        drive = min(self.insertion_force, 2000.0 * remaining)
        if depth < 0.003:
            drive = min(drive, 0.5)
        if self.mode == "unload":
            drive = 0.0
            reference = measured
            self.rotation_equilibrium = measured.rotation()
            self.position_equilibrium = measured.translation().copy()
        elif self.mode == "dither":
            drive = min(drive, 0.5)

        offset = 0.020 * axis if "rcc" in self.features else np.zeros(3)
        pivot_torque = torque - np.cross(offset, force)
        # Finite stiffness limits drift while still yielding to contact loads.
        # Both rest directions come exclusively from the biased estimate.
        pivot = measured.translation() + offset
        relative = pivot - self.position_equilibrium
        lateral_error = relative - axis * float(axis @ relative)
        orientation_error = (self.rotation_equilibrium @ measured.rotation().inverse()).ToAngleAxis()
        spring_force = -5.0 * lateral_error
        spring_torque = 0.03 * orientation_error.angle() * orientation_error.axis()
        if self.mode == "unload":
            spring_force = np.zeros(3)
            spring_torque = np.zeros(3)
        damping = np.array([150., 150., 1000.]) if "anisotropic" in self.features else np.full(3, 1000.)
        angular_damping = np.array([0.3, 0.3, 3.0]) if "anisotropic" in self.features else np.full(3, 0.3)
        velocity = R @ ((R.T @ (force + spring_force + drive * axis)) / damping)
        omega = R @ ((R.T @ (pivot_torque + spring_torque)) / angular_damping)
        if (self.mode == "unload" and "guided_search" in self.features
                and np.linalg.norm(force) < 1.0):
            velocity += 0.0005 * self.recovery_direction
        if self.mode == "dither":
            phase = 2 * np.pi * (self.time - self.mode_start)
            velocity += 2 * np.pi * 0.0002 * (np.cos(phase) * R[:, 0] + np.sin(phase) * R[:, 1])
            omega += 2 * np.pi * np.deg2rad(0.3) * (np.sin(phase) * R[:, 0] + np.cos(phase) * R[:, 1])
        velocity *= min(1.0, self.bulk_speed / max(np.linalg.norm(velocity), 1e-12))
        if self.phase == "approach":
            axial_velocity = float(axis @ velocity)
            velocity += (min(axial_velocity, self.approach_speed) - axial_velocity) * axis
        omega *= min(1.0, 0.1 / max(np.linalg.norm(omega), 1e-12))
        position = reference.translation() + dt * (velocity - np.cross(omega, offset))
        # Bound stored reference energy in contact, including lateral windup.
        delta = position - measured.translation()
        axial = float(axis @ delta)
        lateral = delta - axial * axis
        lateral *= min(1.0, 0.0005 / max(np.linalg.norm(lateral), 1e-12))
        position = measured.translation() + lateral + np.clip(axial, -0.0002, 0.0001) * axis
        angle = np.linalg.norm(omega) * dt
        rotation = reference.rotation()
        if angle > 1e-12:
            rotation = RotationMatrix(AngleAxis(angle, omega / np.linalg.norm(omega))) @ rotation
        error = (rotation @ measured.rotation().inverse()).ToAngleAxis()
        if error.angle() > 0.02:
            rotation = RotationMatrix(AngleAxis(0.02, error.axis())) @ measured.rotation()
        return RigidTransform(rotation, position).GetAsMatrix4()
