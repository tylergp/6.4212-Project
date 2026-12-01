"""Randomized offset/tilt insertion trials using the alignment task's sampler."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from pydrake.all import StartMeshcat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from controllers.alignment import sample_alignment_reset
from controllers.direct_insertion import (
    DirectInsertionEnv, ForceFeedbackInsertionExpert, run_episode,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=None)
    parser.add_argument("--seed", type=int, default=4100)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--replay", type=Path, nargs="+",
                        help="Rerun starting conditions saved in result reports.")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    if args.episodes is not None and args.episodes < 1:
        parser.error("--episodes must be positive")
    rng = np.random.default_rng(args.seed)
    if args.replay:
        resets = [
            {key: trial[key] for key in ("start_gap", "lateral_offset", "rotation_offset")}
            for path in args.replay for trial in json.loads(path.read_text())["trials"]
        ]
        if args.episodes is not None:
            resets = resets[:args.episodes]
    else:
        resets = []
        for _ in range(args.episodes or 12):
            reset = sample_alignment_reset(
                rng, 0.001, (0.00075, 0.0025), np.deg2rad([1.0, 5.0]), (0.0, 0.0)
            )
            reset.pop("target_offset")
            resets.append(reset)
    if not resets:
        parser.error("No starting conditions to replay")
    output = args.output or ROOT / "results" / (
        "force_capture_replay.json" if args.replay or args.watch else "force_capture.json"
    )
    if args.replay and output.resolve() in [path.resolve() for path in args.replay]:
        parser.error("Choose an output path different from the replay inputs")
    meshcat = StartMeshcat() if args.watch else None
    env = DirectInsertionEnv(meshcat)
    env.control_dt = 0.005
    env.timeout = 25.0
    controller = ForceFeedbackInsertionExpert(env, chamfer_capture=True)
    rows = []
    sources = ("controllers/direct_insertion.py", "controllers/alignment.py",
               "simulation/iiwa_peg.py", "assets/peg.sdf", "assets/socket.sdf",
               "assets/socket_sector.obj", "assets/table.sdf")
    hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in sources}
    output.parent.mkdir(parents=True, exist_ok=True)
    if meshcat is not None:
        meshcat.SetCameraPose([0.85, -0.5, 0.35], [0.55, 0, 0.05])
        print(f"Open MeshCat: {meshcat.web_url()}", flush=True)
        input(f"Press Enter to watch {len(resets)} trials. ")
    for i, reset in enumerate(resets):
        if meshcat is not None:
            print(f"Starting trial {i + 1}/{len(resets)}", flush=True)
        summary, _ = run_episode(env, controller, **reset)
        obs = env.observe()
        tip_axis = obs["tip_pose"][:3, 2]
        tilt = float(np.rad2deg(np.arccos(np.clip(tip_axis @ env.insertion_axis, -1, 1))))
        # The common environment checks seating, velocity and lateral error.
        # Also require the seated peg axis to be within 1 degree of the bore.
        summary["success"] = bool(summary["success"] and tilt < 1.0)
        if not np.isfinite(summary["completion_time"]):
            summary["completion_time"] = None
        if summary["reason"] == "success" and not summary["success"]:
            summary["reason"] = "orientation_tolerance"
        rows.append({
            "trial": i, **{key: np.asarray(value).tolist() for key, value in reset.items()},
            **summary, "final_tilt_deg": tilt,
            "contact_seen": bool(controller.contact_seen),
        })
        report = {
            "seed": args.seed, "control_dt": env.control_dt,
            "timeout": env.timeout, "force_target": controller.force_target,
            "force_limit": env.force_limit,
            "offset_range_mm": [0.75, 2.5], "tilt_range_deg": [1.0, 5.0],
            "source_sha256": hashes,
            "trials": rows,
        }
        # Save after each episode so an interrupted batch retains its results.
        output.write_text(json.dumps(report, indent=2))
        print(f"{i:02d}: {summary['reason']}, peak={summary['peak_force']:.2f} N, "
              f"time={summary['end_time']:.2f} s, tilt={tilt:.3f} deg", flush=True)
    print(f"Successes: {sum(row['success'] for row in rows)}/{len(rows)}", flush=True)
    print(f"Saved {output}")
    if meshcat is not None:
        input("Press Enter to close MeshCat. ")


if __name__ == "__main__":
    main()
