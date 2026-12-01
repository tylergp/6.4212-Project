"""Force-only contact correction with a fixed biased socket estimate."""

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from pydrake.all import AngleAxis, RigidTransform, RotationMatrix, StartMeshcat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from controllers.alignment import sample_alignment_reset
from controllers.direct_insertion import (
    DirectInsertionEnv, ForceFeedbackInsertionExpert, run_episode,
)


class BiasedForceController:
    def __init__(self, env, estimated_socket):
        # Pass task settings, not the simulation or its true geometry, to the controller.
        settings = SimpleNamespace(control_dt=env.control_dt,
                                   goal_depth=env.goal_depth, force_limit=env.force_limit)
        self.controller = ForceFeedbackInsertionExpert(settings, chamfer_capture=True)
        self.estimated_socket = estimated_socket

    def reset(self):
        self.controller.reset()

    def act(self, measured):
        # All pose errors, depth and axial directions are derived from the estimate.
        observed = {key: measured[key] for key in (
            "tip_pose", "command_pose", "contact_wrench", "pin_contact_force_norm")}
        observed["socket_pose"] = self.estimated_socket
        return self.controller.act(observed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=12)
    parser.add_argument("--seed", type=int, default=7100)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--output", type=Path, default=ROOT / "results/biased_force_capture.json")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be positive")
    rng = np.random.default_rng(args.seed)
    meshcat = StartMeshcat() if args.watch else None
    env = DirectInsertionEnv(meshcat)
    env.control_dt = 0.005
    env.timeout = 30.0
    env.lateral_tolerance = 0.0005  # Physical radial clearance of the bore.
    if meshcat:
        meshcat.SetCameraPose([0.85, -0.5, 0.35], [0.55, 0, 0.05])
        print(f"Open MeshCat: {meshcat.web_url()}", flush=True)
        input("Press Enter to start. ")
    rows = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for i in range(args.episodes):
        reset = sample_alignment_reset(
            rng, 0.001, (0.00075, 0.0025), np.deg2rad([1.0, 5.0]), (0, 0))
        reset.pop("target_offset")
        vector = np.asarray(reset["rotation_offset"])
        rotation = RotationMatrix(AngleAxis(np.linalg.norm(vector), vector / np.linalg.norm(vector)))
        estimated_rotation = rotation @ env.tip_rotation
        # Use the same translation/tilt error for the perceived hole and the approach.
        estimated_entrance = env.socket_entrance + np.r_[reset["lateral_offset"], 0.0]
        estimated_socket = RigidTransform(estimated_rotation, estimated_entrance)
        env.command_limit_pose = estimated_socket
        controller = BiasedForceController(env, estimated_socket.GetAsMatrix4())
        summary, _ = run_episode(env, controller, **reset)
        obs = env.observe()
        tilt = float(np.rad2deg(np.arccos(np.clip(
            obs["tip_pose"][:3, 2] @ env.insertion_axis, -1, 1))))
        if not np.isfinite(summary["completion_time"]):
            summary["completion_time"] = None
        rows.append({"trial": i, **{key: np.asarray(value).tolist() for key, value in reset.items()},
                     "estimated_socket_pose": estimated_socket.GetAsMatrix4().tolist(),
                     **summary, "final_tilt_deg": tilt,
                     "contact_seen": bool(controller.controller.contact_seen)})
        report = {"experiment": "biased estimate, force/torque-only correction after contact",
                  "seed": args.seed, "offset_range_mm": [0.75, 2.5],
                  "tilt_range_deg": [1, 5], "control_dt": env.control_dt,
                  "timeout": env.timeout, "force_limit": env.force_limit,
                  "lateral_tolerance": env.lateral_tolerance, "trials": rows}
        args.output.write_text(json.dumps(report, indent=2))
        print(f"{i:02d}: {summary['reason']}, peak={summary['peak_force']:.2f} N, "
              f"depth={summary['final_depth']*1000:.2f} mm, tilt={tilt:.2f} deg", flush=True)
    print(f"Successes: {sum(row['success'] for row in rows)}/{len(rows)}", flush=True)
    if meshcat:
        input("Press Enter to close MeshCat. ")


if __name__ == "__main__":
    main()
