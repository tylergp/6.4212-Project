"""Compare isolated force-control methods on identical biased starts."""

import argparse
import hashlib
import html
import importlib.metadata
import json
import os
from pathlib import Path
import sys

import numpy as np
from pydrake.all import AngleAxis, RigidTransform, RotationMatrix, StartMeshcat

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from controllers.alignment import sample_alignment_reset
from controllers.contact_insertion import ContactInsertionController
from controllers.direct_insertion import DirectInsertionEnv, run_episode


class SensorInterface:
    def __init__(self, controller):
        self.controller = controller

    def reset(self):
        self.controller.reset()

    def act(self, obs):
        return self.controller.act({key: obs[key] for key in (
            "tip_pose", "command_pose", "contact_wrench")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", default=["rcc", "anisotropic", "unload", "dither"])
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--seed", type=int, default=7100)
    parser.add_argument("--force-limit", type=float, default=30.0)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--goal-depth-mm", type=float, default=40.0)
    parser.add_argument("--insertion-force", type=float, default=2.5)
    parser.add_argument("--success-criterion", choices=["table-contact", "depth-settled", "depth-lateral-settled"],
                        default="table-contact")
    parser.add_argument("--replay-report", type=Path)
    parser.add_argument("--trial", type=int, help="One-based trial number from --replay-report.")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--record-dir", type=Path,
                        help="Save standalone animated Meshcat HTML replays.")
    parser.add_argument("--video-dir", type=Path, help="Export trial MP4s and preview images.")
    parser.add_argument("--trajectory-dir", type=Path, help="Save local trajectory arrays.")
    parser.add_argument("--github-report", action="store_true", help="Write a README table, CSV and video gallery.")
    parser.add_argument("--output", type=Path, default=ROOT / "results/force_methods.json")
    args = parser.parse_args()
    if not np.isfinite(args.force_limit) or args.force_limit <= 0 or not np.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("Force limit and timeout must be finite positive numbers")
    if not np.isfinite(args.goal_depth_mm) or not 0 < args.goal_depth_mm <= 50:
        parser.error("Goal depth must be between 0 and 50 mm")
    if not np.isfinite(args.insertion_force) or not 0 < args.insertion_force < args.force_limit:
        parser.error("Insertion drive must be positive and below the force abort threshold")
    if args.episodes < 1 or any(set(m.split("+")) - {"rcc", "anisotropic", "unload", "dither", "guided_search"} for m in args.methods):
        parser.error("Use positive episodes and methods rcc, anisotropic, unload, dither (or + combinations)")
    rng = np.random.default_rng(args.seed)
    resets = []
    for _ in range(args.episodes):
        reset = sample_alignment_reset(rng, 0.001, (0.00075, 0.0025), np.deg2rad([1, 5]), (0, 0))
        reset.pop("target_offset")
        resets.append(reset)
    trial_ids = list(range(len(resets)))
    if args.trial is not None and args.replay_report is None:
        parser.error("--trial requires --replay-report")
    if args.replay_report:
        if args.output.resolve() == args.replay_report.resolve():
            parser.error("Save rerun results separately from the original report")
        original = json.loads(args.replay_report.read_text())
        trials = original["trials"]
        if args.trial is not None:
            trials = [row for row in trials if row["trial"] == args.trial - 1]
        if not trials:
            parser.error("No matching trials in replay report")
        resets = [row["reset"] for row in trials]
        trial_ids = [row["trial"] for row in trials]
    meshcat = StartMeshcat() if args.watch or args.record_dir else None
    env = DirectInsertionEnv(meshcat)
    if args.record_dir and not args.watch:
        # Keep periodic visualization recording, without throttling offline trials.
        env.meshcat = None
    env.control_dt = 0.005
    env.timeout = args.timeout
    env.force_limit = args.force_limit
    env.goal_depth = args.goal_depth_mm / 1000.0
    env.lateral_tolerance = 0.0005
    env.require_lateral_alignment = args.success_criterion == "depth-lateral-settled"
    env.seat_on_table = args.success_criterion == "table-contact"
    env.command_depth_margin = 0.001 if env.seat_on_table else 0.0
    video_renderer = None
    if args.video_dir:
        from evaluation.trial_video import TrialVideoRenderer
        video_renderer = TrialVideoRenderer(env)
    inspector = env.diagram.GetSubsystemByName("scene_graph").model_inspector()
    friction = {}
    for name in ("peg_body", "socket_body"):
        ids = env.plant.GetCollisionGeometriesForBody(env.plant.GetBodyByName(name))
        values = [inspector.GetProximityProperties(g).GetProperty(
            "material", "coulomb_friction") for g in ids]
        friction[name] = {"collision_count": len(ids), "coefficients": sorted(set(
            (v.static_friction(), v.dynamic_friction()) for v in values))}

    # if meshcat:
    #     meshcat.SetCameraPose([0.70, -0.22, 0.16], [0.55, 0, 0.025])
    if meshcat is not None:
        camera = meshcat.PerspectiveCamera()
        camera.near = 0.0001
        camera.far = 10.0
        camera.fov = 45.0
        meshcat.SetCamera(camera)

        meshcat.SetCameraPose(
            [0.580, -0.040, 0.075],  # Close, above and beside the peg
            [0.550,  0.000, 0.025],  # Look downward into the hole
        )

    if args.watch:
        print(f"Open MeshCat: {meshcat.web_url()}", flush=True)
        input("Press Enter to start. ")
    if args.record_dir:
        args.record_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    sources = [ROOT / name for name in (
        "controllers/contact_insertion.py", "controllers/direct_insertion.py",
        "controllers/alignment.py", "evaluation/compare_force_methods.py",
        "assets/peg.sdf", "assets/peg_visual.obj", "assets/socket.sdf", "assets/socket_sector.obj",
        "pyproject.toml", "uv.lock",
        "assets/table.sdf", "simulation/iiwa_peg.py")]
    if args.video_dir:
        sources.append(ROOT / "evaluation/trial_video.py")
    if args.github_report:
        sources.append(ROOT / "evaluation/publish_results.py")
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for method in args.methods:
        for i, reset in zip(trial_ids, resets):
            vector = np.asarray(reset["rotation_offset"])
            rotation = RotationMatrix(AngleAxis(np.linalg.norm(vector), vector / np.linalg.norm(vector))) @ env.tip_rotation
            estimate = RigidTransform(rotation, env.socket_entrance + np.r_[reset["lateral_offset"], 0])
            env.command_limit_pose = estimate
            controller = ContactInsertionController(env.control_dt, estimate,
                env.goal_depth + env.command_depth_margin, method,
                insertion_force=args.insertion_force, seating_depth=env.goal_depth)
            if args.record_dir:
                meshcat.DeleteRecording()
                meshcat.StartRecording(frames_per_second=60)
            summary, fields = run_episode(env, SensorInterface(controller),
                record=bool(args.video_dir or args.trajectory_dir), **reset)
            if not np.isfinite(summary["completion_time"]):
                summary["completion_time"] = None
            obs = env.observe()
            tilt = np.rad2deg(np.arccos(np.clip(obs["tip_pose"][:3, 2] @ env.insertion_axis, -1, 1)))
            rows.append({"method": method, "trial": i, **summary,
                         "final_tilt_deg": float(tilt), "recoveries": controller.recoveries,
                         "recovery_events": controller.recovery_events,
                         "phase_events": controller.phase_events,
                         "contact_seen": bool(controller.contact_seen),
                         "reset": {k: np.asarray(v).tolist() for k, v in reset.items()}})
            if args.trajectory_dir:
                args.trajectory_dir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(args.trajectory_dir / f"trial_{i + 1:02d}.npz",
                                    summary_json=json.dumps(rows[-1]), **fields)
            if video_renderer:
                video_path = args.video_dir / f"trial_{i + 1:02d}.mp4"
                print(f"Rendering trial {i + 1} video", flush=True)
                video_renderer.write(video_path, fields, rows[-1])
                rows[-1]["video"] = Path(os.path.relpath(video_path, args.output.parent)).as_posix()
            if args.record_dir:
                meshcat.StopRecording()
                meshcat.PublishRecording()
                replay_name = f"{method.replace('+', '_')}_trial_{i + 1:02d}.html"
                (args.record_dir / replay_name).write_text(meshcat.StaticHtml(), encoding="utf-8")
                rows[-1]["recording"] = replay_name
                links = "\n".join(
                    f'<li><a target="replay" href="{html.escape(row["recording"], quote=True)}">'
                    f'Trial {row["trial"] + 1}: {html.escape(row["reason"])} '
                    f'— peak {row["peak_force"]:.1f} N</a></li>' for row in rows)
                (args.record_dir / "index.html").write_text(
                    '<!doctype html><meta charset="utf-8"><title>Insertion replays</title>'
                    '<style>body{font:16px system-ui;margin:20px;background:#eef1f5}'
                    'iframe{width:100%;height:76vh;border:0;background:white}li{margin:8px}</style>'
                    '<h2>Insertion trial replays</h2>'
                    f'<p>Seed {args.seed}. Force abort {env.force_limit:g} N; timeout {env.timeout:g} s. '
                    f'Target depth {args.goal_depth_mm:g} mm. '
                    f'Success: {html.escape(args.success_criterion)}. '
                    'Uniform radial start errors: 0.75–2.5 mm and 1–5° tilt. '
                    'Connector friction (static, dynamic): '
                    f'{html.escape(str(friction["peg_body"]["coefficients"]))}. '
                    'Drag to orbit; scroll to zoom. Animation controls are inside each replay.</p>'
                    f'<ul>{links}</ul><iframe name="replay" src="{html.escape(rows[0]["recording"], quote=True)}"></iframe>',
                    encoding="utf-8")
            args.output.write_text(json.dumps({"seed": args.seed, "source_sha256": hashes,
                "connector_friction_static_dynamic": friction,
                "package_versions": {name: importlib.metadata.version(name) for name in ("drake", "manipulation")},
                "physics_time_step": env.plant.time_step(),
                "contact_model": "point", "discrete_contact_approximation": "SAP",
                "start_distribution": "uniform radius and direction; simultaneous XY translation and XY tilt",
                "replay_source": str(args.replay_report) if args.replay_report else None,
                "success_criterion": args.success_criterion,
                "goal_depth": env.goal_depth,
                "insertion_force": args.insertion_force,
                "final_approach_distance": controller.approach_distance,
                "final_approach_speed": controller.approach_speed,
                "bulk_speed_limit": controller.bulk_speed,
                "velocity_tolerance": env.velocity_tolerance,
                "hold_time": 0.0 if env.seat_on_table else env.hold_time,
                "table_contact_min_force": env.table_contact_min_force,
                "command_depth_margin": env.command_depth_margin,
                "timeout": env.timeout, "control_dt": env.control_dt,
                "offset_range_mm": [0.75, 2.5], "tilt_range_deg": [1, 5],
                "depth_tolerance": env.depth_tolerance, "lateral_tolerance": env.lateral_tolerance,
                "force_limit": env.force_limit, "trials": rows}, indent=2))
            if args.github_report:
                from evaluation.publish_results import write_report
                write_report(args.output)
            print(f"{method} {i}: {summary['reason']}, depth={summary['final_depth']*1000:.2f} mm, "
                  f"peak={summary['peak_force']:.2f} N, tilt={tilt:.2f}, recoveries={controller.recoveries}", flush=True)
    print(f"Successes: {sum(row['success'] for row in rows)}/{len(rows)}", flush=True)
    if args.watch:
        input("Press Enter to close MeshCat. ")


if __name__ == "__main__":
    main()
