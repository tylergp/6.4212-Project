"""Run paired controller variants with the published simulation and starting errors."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation.publish_results import METHOD_DESCRIPTIONS, METHOD_LABELS, write_report

INDIVIDUALS = ["rcc", "anisotropic", "unload", "dither"]
COMBINATIONS = ["anisotropic+unload", "rcc+anisotropic+unload", "anisotropic+unload+dither"]
REFERENCE_METHOD = "anisotropic+unload+guided_search"
CORE_SOURCES = [
    "controllers/contact_insertion.py", "controllers/direct_insertion.py",
    "controllers/alignment.py", "simulation/iiwa_peg.py", "assets/peg.sdf",
    "assets/peg_visual.obj", "assets/socket.sdf", "assets/socket_sector.obj", "assets/table.sdf",
]
COMMON_SETTINGS = [
    "seed", "package_versions", "physics_time_step", "contact_model",
    "discrete_contact_approximation", "connector_friction_static_dynamic",
    "success_criterion", "goal_depth", "insertion_force", "final_approach_distance",
    "final_approach_speed", "bulk_speed_limit", "hold_time", "table_contact_min_force",
    "command_depth_margin", "timeout", "control_dt", "force_limit",
]


def slug(method):
    return method.replace("+", "_")


def validate(report, reference):
    if len(report["trials"]) != len(reference["trials"]):
        raise ValueError("Expected the same 20 trials for every controller")
    for key in COMMON_SETTINGS:
        if report[key] != reference[key]:
            raise ValueError(f"Simulation setting changed: {key}")
    for name in CORE_SOURCES:
        digest = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        if report["source_sha256"][name] != reference["source_sha256"][name] or digest != reference["source_sha256"][name]:
            raise ValueError(f"Simulation/controller source changed: {name}")
    for trial, original in zip(report["trials"], reference["trials"]):
        if trial["trial"] != original["trial"] or trial["reset"] != original["reset"]:
            raise ValueError("Starting errors changed")


def metrics(report):
    trials = report["trials"]
    solved = [row for row in trials if row["success"]]
    return {
        "successes": len(solved), "trials": len(trials),
        "mean_solve_s": sum(row["end_time"] for row in solved) / len(solved) if solved else None,
        "max_insertion_force_N": max(row["peak_insertion_force"] for row in trials),
        "force_aborts": sum(row["reason"] == "force_limit" for row in trials),
        "timeouts": sum(row["reason"] == "timeout" for row in trials),
        "recovery_trials": sum(row["recoveries"] > 0 for row in trials),
        "total_recoveries": sum(row["recoveries"] for row in trials),
    }


def write_index(output, reference_path, reports, status):
    table = []
    summary = []
    combined = []
    methods = INDIVIDUALS + COMBINATIONS + [REFERENCE_METHOD]
    for method in methods:
        label = METHOD_LABELS[method]
        report = reports.get(method)
        details = (Path(os.path.relpath(reference_path.parent, output)).as_posix()
                   if method == REFERENCE_METHOD else slug(method))
        if report is None:
            table.append(f"| {label} | {status[method]} | — | — | — | — | — | [Results]({details}/README.md) |")
            continue
        item = {"method": method, "label": label, **metrics(report), "report": f"{details}/trials.json"}
        summary.append(item)
        mean = f'{item["mean_solve_s"]:.2f}' if item["mean_solve_s"] is not None else "—"
        table.append(f'| {label} | {item["successes"]}/{item["trials"]} | {mean} '
                     f'| {item["max_insertion_force_N"]:.2f} | {item["force_aborts"]} '
                     f'| {item["timeouts"]} | {item["recovery_trials"]} | [Trials + videos]({details}/README.md) |')
        for row in report["trials"]:
            combined.append({
                "controller": method, "trial": row["trial"] + 1,
                "initial_x_error_mm": 1000 * row["reset"]["lateral_offset"][0],
                "initial_y_error_mm": 1000 * row["reset"]["lateral_offset"][1],
                "initial_rx_error_rad": row["reset"]["rotation_offset"][0],
                "initial_ry_error_rad": row["reset"]["rotation_offset"][1],
                "success": row["success"], "result": row["reason"],
                "peak_force_N": row["peak_insertion_force"],
                "time_to_solve_s": row["end_time"] if row["success"] else None,
                "trial_duration_s": row["end_time"], "recovery_count": row["recoveries"],
                "recovery_times_s": ";".join(f'{e["time_s"]:.3f}' for e in row["recovery_events"]),
                "video": f'{details}/{row["video"]}',
            })
    complete = all(status[method] == "complete" for method in methods)
    lines = [
        "# Controller comparison", "",
        "Four individual variants, followed by three combinations, each tested on the **same 20 saved starts**. "
        "The existing 20-run guided-recovery controller is included as the reference; its results and videos are reused unchanged.", "",
        "All variants use Cartesian admittance. Only the selected compliance/recovery features differ. "
        "Geometry, weld, friction (0.3 static / 0.2 dynamic), 40 mm socket, 30 s timeout, "
        "30 N insertion-phase abort, drive, final-approach limits, and starting errors match the reference. "
        "Success is first table contact. Bottom impact is excluded from reported peak force.", "",
        "Mean solve time includes **successful trials only**. Recovery trials counts attempts that used any stall-recovery routine.", "",
        "| Controller | Success | Mean solve, s | Max peak force, N | Force aborts | Timeouts | Recovery trials | Details |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |", *table, "",
        "[All trial metrics (CSV)](all_trials.csv) · [Summary data](summary.json)", "",
        "## Controller variants", "",
    ]
    lines.extend(f"- **{METHOD_LABELS[method]}:** {METHOD_DESCRIPTIONS[method]}" for method in methods)
    lines.extend(["", "Reproduce in the Drake environment:", "", "```bash",
                  "python evaluation/controller_comparison.py --workers 4", "```", ""])
    if not complete:
        lines.insert(2, "**Benchmark in progress.**\n")
    (output / "README.md").write_text("\n".join(lines), encoding="utf-8")
    (output / "summary.json").write_text(json.dumps({"complete": complete, "status": status,
        "reference": str(reference_path.relative_to(ROOT)), "methods": summary}, indent=2))
    if combined:
        with (output / "all_trials.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(combined[0]))
            writer.writeheader()
            writer.writerows(combined)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--reference", type=Path,
                        default=ROOT / "results/controller_comparison/anisotropic_unload_guided_search/trials.json")
    parser.add_argument("--output", type=Path, default=ROOT / "results/controller_comparison")
    args = parser.parse_args()
    if not 1 <= args.workers <= 4:
        parser.error("Use 1–4 workers")
    reference_path = args.reference.resolve()
    reference = json.loads(reference_path.read_text())
    validate(reference, reference)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    reports = {REFERENCE_METHOD: reference}
    status = {method: "pending" for method in INDIVIDUALS + COMBINATIONS}
    status[REFERENCE_METHOD] = "complete"
    logs = ROOT / "results/_controller_comparison_logs"
    logs.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")

    def run(method):
        folder = output / slug(method)
        path = folder / "trials.json"
        if path.exists():
            existing = json.loads(path.read_text())
            if len(existing["trials"]) == 20:
                validate(existing, reference)
                write_report(path)
                return existing
        command = [sys.executable, str(ROOT / "evaluation/compare_force_methods.py"),
            "--methods", method, "--seed", str(reference["seed"]),
            "--force-limit", str(reference["force_limit"]), "--timeout", str(reference["timeout"]),
            "--goal-depth-mm", str(1000 * reference["goal_depth"]),
            "--insertion-force", str(reference["insertion_force"]),
            "--success-criterion", reference["success_criterion"],
            "--replay-report", str(reference_path.relative_to(ROOT)),
            "--trajectory-dir", str(ROOT / "results/_controller_comparison_trajectories" / slug(method)),
            "--video-dir", str(folder / "videos"), "--github-report", "--output", str(path)]
        with (logs / f"{slug(method)}.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True, encoding="utf-8")
            for line in process.stdout:
                log.write(line)
                log.flush()
                if line.startswith(method + " "):
                    print(line.rstrip(), flush=True)
            if process.wait() != 0:
                raise RuntimeError(f"{method} failed; inspect {log.name}")
        report = json.loads(path.read_text())
        validate(report, reference)
        report["comparison_runner_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        report["comparison_workers"] = args.workers
        report["thread_environment"] = {key: env[key] for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
        path.write_text(json.dumps(report, indent=2))
        write_report(path)
        return report

    write_index(output, reference_path, reports, status)
    for group in (INDIVIDUALS, COMBINATIONS):
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {}
            for method in group:
                status[method] = "running"
                futures[pool.submit(run, method)] = method
            write_index(output, reference_path, reports, status)
            for future in as_completed(futures):
                method = futures[future]
                reports[method] = future.result()
                status[method] = "complete"
                write_index(output, reference_path, reports, status)
                m = metrics(reports[method])
                print(f'COMPLETED {method}: {m["successes"]}/{m["trials"]}', flush=True)
    print(f"Saved comparison to {output}", flush=True)


if __name__ == "__main__":
    main()
