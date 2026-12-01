"""Build a GitHub trial table, CSV, and local video gallery from a result JSON."""

import argparse
import csv
import html
import json
from pathlib import Path

import numpy as np

METHOD_LABELS = {
    "rcc": "Remote-center compliance",
    "anisotropic": "Anisotropic damping",
    "unload": "Unload and retry",
    "dither": "Dither recovery",
    "anisotropic+unload": "Anisotropic damping + unload",
    "rcc+anisotropic+unload": "Remote-center + anisotropic damping + unload",
    "anisotropic+unload+dither": "Anisotropic damping + unload + dither",
    "anisotropic+unload+guided_search": "Anisotropic damping + unload + guided recovery",
}

METHOD_DESCRIPTIONS = {
    "rcc": "Virtual compliance center 20 mm beyond the peg tip, with uniform translational damping.",
    "anisotropic": "Lower sideways damping and lower tilt damping allow contact-driven alignment.",
    "unload": "Uniform translational damping; stalled insertion unloads and resets the wrench equilibrium before retrying.",
    "dither": "Uniform translational damping; stalled insertion adds 0.2 mm translational and 0.3 degree rotational oscillations at 1 Hz.",
    "anisotropic+unload": "Directional compliance with unloading and equilibrium reset on a stall.",
    "rcc+anisotropic+unload": "Virtual remote-center compliance with directional damping and unloading on a stall.",
    "anisotropic+unload+dither": "Directional compliance with unloading followed by oscillatory recovery on a stall.",
    "anisotropic+unload+guided_search": "Directional compliance with unloading and a contact-moment-guided sideways correction on a stall.",
}


def write_report(path):
    path = Path(path)
    report = json.loads(path.read_text())
    trials = report["trials"]
    method = trials[0]["method"]
    label = METHOD_LABELS.get(method, method)
    title = f"{label}: insertion trials"
    rows = []
    table = []
    cards = []
    for trial in trials:
        number = trial["trial"] + 1
        xy = np.asarray(trial["reset"]["lateral_offset"]) * 1000
        rotation = np.rad2deg(trial["reset"]["rotation_offset"])
        events = trial.get("recovery_events", [])
        recovery = ", ".join(f'{event["time_s"]:.2f}s' for event in events)
        recovery_label = f'{trial["recoveries"]}: {recovery}' if events else "No"
        solve = trial["end_time"] if trial["success"] else None
        video = trial.get("video", "")
        rows.append({
            "trial": number, "initial_x_error_mm": xy[0], "initial_y_error_mm": xy[1],
            "initial_position_error_mm": np.linalg.norm(xy),
            "initial_rx_error_deg": rotation[0], "initial_ry_error_deg": rotation[1],
            "initial_rotation_error_deg": np.linalg.norm(rotation),
            "success": trial["success"], "result": trial["reason"],
            "peak_force_N": trial["peak_insertion_force"], "time_to_solve_s": solve,
            "trial_duration_s": trial["end_time"], "final_depth_mm": 1000 * trial["final_depth"],
            "recovery_count": trial["recoveries"], "recovery_times_s": recovery,
            "video": video,
        })
        solve_text = f"{solve:.2f}" if solve is not None else "—"
        status = "Pass" if trial["success"] else trial["reason"]
        table.append(
            f'| {number:02d} | [{xy[0]:+.2f}, {xy[1]:+.2f}] ({np.linalg.norm(xy):.2f}) '
            f'| [{rotation[0]:+.2f}, {rotation[1]:+.2f}] ({np.linalg.norm(rotation):.2f}) '
            f'| {trial["peak_insertion_force"]:.2f} '
            f'| {solve_text} | {1000*trial["final_depth"]:.2f} '
            f'| {status} | {recovery_label} | [Watch MP4]({video}) |')
        safe_video = html.escape(video, quote=True)
        cards.append(
            f'<article><h3>Trial {number:02d}: {html.escape(status)}</h3>'
            f'<p>Initial position error {np.linalg.norm(xy):.2f} mm; tilt {np.linalg.norm(rotation):.2f}°; '
            f'peak force {trial["peak_insertion_force"]:.2f} N; '
            f'solve {solve_text} s; recovery {recovery_label}</p>'
            f'<video controls preload="none" poster="{safe_video.replace(".mp4", ".jpg")}" src="{safe_video}"></video></article>')
    successes = [trial for trial in trials if trial["success"]]
    mean_time = np.mean([trial["end_time"] for trial in successes]) if successes else None
    mean_text = f"{mean_time:.2f} s" if mean_time is not None else "not reached"
    content = [
        f"# {title}", "",
        f'**{len(successes)}/{len(trials)} successful**. Mean successful solve time: {mean_text}. '
        f'Highest insertion force: {max(trial["peak_insertion_force"] for trial in trials):.2f} N.', "",
        f'Target insertion depth: **{1000*report["goal_depth"]:.1f} mm**; socket depth: **40 mm**. '
        f'Timeout: **{report["timeout"]:g} s**; force abort before table contact: **{report["force_limit"]:g} N**. '
        'The force abort is checked at control steps; measured peaks can exceed its threshold.', "",
        f'Controller: **{label}**, implemented as a Cartesian admittance variant. '
        f'{METHOD_DESCRIPTIONS.get(method, "")} '
        f'Nominal axial drive: {report["insertion_force"]:g} N after the entrance; '
        '0.5 N near the entrance. Friction: static 0.3, dynamic 0.2. Peg and gripper weld unchanged.', "",
        f'Travel speed is capped at {1000*report["bulk_speed_limit"]:g} mm/s, '
        f'reducing to {1000*report["final_approach_speed"]:g} mm/s over the last '
        f'{1000*report["final_approach_distance"]:g} mm according to the biased pose estimate. '
        'Peak force is the sampled norm of net contact force on the peg.', "",
        f'Seed {report["seed"]}; the same 20 saved starting errors as the earlier shallow-insertion batch. '
        'Each start combines a uniform 0.75–2.5 mm radial XY offset and a uniform 1–5° tilt about a random XY axis. '
        'Position/rotation errors below are **initial** signed XY translation and XY rotation-vector components, '
        'with their magnitudes in parentheses.', "",
        'Success: the peg contacts the tabletop at the bottom of the socket '
        f'(at least {report["table_contact_min_force"]:.1f} N of peg-to-table force), '
        'with depth within 1 mm of the 40 mm bottom. The trial ends immediately; no settling hold is required. '
        'The reported peak force and 30 N abort apply only before table contact. '
        'The exposed tip-to-gripper length is about 41.9 mm, leaving about 1.9 mm clearance when bottomed. '
        f'A fixed {1000*report["command_depth_margin"]:g} mm command margin beyond nominal seating '
        'allows contact despite the biased pose estimate; no true pose is used to correct the motion. '
        'Lateral offset and tilt are diagnostics, not additional pass conditions. '
        'Solve time is time to first qualifying table contact; failed trials have no solve time. '
        'The controller uses robot pose, contact wrench and a fixed biased socket estimate; '
        'true socket pose is reserved for scoring.', "",
        '[CSV](trials.csv) · [Raw results and source hashes](trials.json). '
        'MP4s show each simulated trial at real-time playback speed, with recovery periods highlighted.', "",
        '| Trial | Position [x,y] (norm), mm | Rotation [rx,ry] (norm), ° | Peak force, N | Solve time, s | Final depth, mm | Result | Recovery start(s) | Video |',
        '| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- |', *table, "",
    ]
    (path.parent / "README.md").write_text("\n".join(content), encoding="utf-8")
    with (path.parent / "trials.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (path.parent / "index.html").write_text(
        f'<!doctype html><meta charset="utf-8"><title>{html.escape(title)}</title>'
        '<style>body{font:16px system-ui;max-width:1000px;margin:24px auto;background:#eef1f5}'
        'article{background:white;padding:16px;margin:20px 0;border-radius:10px}'
        'video{width:100%;max-width:800px}</style>'
        f'<h1>{html.escape(label)}: {len(successes)}/{len(trials)} successful</h1>'
        f'<p>Target {1000*report["goal_depth"]:g} mm; timeout {report["timeout"]:g} s; force abort {report["force_limit"]:g} N.</p>'
        + "\n".join(cards), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    write_report(parser.parse_args().report)
