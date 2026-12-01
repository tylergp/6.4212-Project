"""Consolidate recorded episodes into one training dataset.

Reads schema-version-2 episode files written by learning/collect_demos.py (or
controllers/direct_insertion.py --save-data), keeps successful episodes,
splits train/validation by episode, and writes

    <output>/dataset.npz     all steps at the recorded rate, concatenated
    <output>/manifest.json   task, sources, counts, split, collection settings

Nothing is downsampled or normalized here: the training script chooses the
stride, observation features and horizons, and computes normalization
statistics from the training episodes, so one dataset serves many runs.
Per-step arrays are stored as float32; constant per-episode poses (true and
estimated socket entrance) are stored once per episode.

Relabeled episodes (noise-injected or DAgger collection, metadata
"relabeled": true) are kept even when unsuccessful, because every recorded
label is the expert's command for a state that was actually visited; use
--drop-failed-relabeled to exclude them. Plain expert episodes are kept only
when successful (unless --include-failures).

Example, from the repository root:
    python learning/build_dataset.py data/force_demos/run_* --output data/datasets/force_v1
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from learning.dataset import derive_previous_commands

# Per-step arrays copied from each episode (all have leading dimension T).
STEP_KEYS = (
    "timestamps", "tip_pose", "command_pose", "tip_velocity", "contact_wrench",
    "joint_positions", "joint_velocities", "depth", "lateral_error",
    "axial_force",
)
OPTIONAL_STEP_KEYS = ("previous_command_pose", "expert_mode", "expert_phase")
FLOAT64_KEYS = ("timestamps",)


def find_episode_files(paths):
    files = []
    for path in map(Path, paths):
        if path.is_dir():
            files += sorted(path.glob("episode_*.npz"))
        elif path.suffix == ".npz":
            files.append(path)
        else:
            raise FileNotFoundError(f"not an episode file or directory: {path}")
    if not files:
        raise FileNotFoundError("no episode_*.npz files found")
    return files


def load_episode(path):
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(str(data["metadata_json"]))
        if metadata.get("schema_version", 1) < 2:
            raise ValueError(f"{path} uses schema version 1; recollect with the "
                             "current collectors")
        episode = {key: np.asarray(data[key]) for key in STEP_KEYS}
        for key in OPTIONAL_STEP_KEYS:
            if key in data.files:
                episode[key] = np.asarray(data[key])
        if "previous_command_pose" not in episode:
            episode["previous_command_pose"] = derive_previous_commands(
                episode["command_pose"], episode["tip_pose"],
                np.array([len(episode["timestamps"])]))
        episode["socket_pose_episode"] = np.asarray(data["socket_pose"])
        episode["socket_estimate_pose_episode"] = np.asarray(
            data["socket_estimate_pose"] if "socket_estimate_pose" in data.files
            else data["socket_pose"])
        success = bool(data["success"])
    metadata.setdefault("task", "base")
    return episode, success, metadata


def split_episodes(num_episodes, val_fraction, seed):
    rng = np.random.default_rng(seed)
    order = rng.permutation(num_episodes)
    num_val = int(round(val_fraction * num_episodes))
    if num_episodes > 1:
        num_val = min(max(num_val, 1 if val_fraction > 0 else 0), num_episodes - 1)
    val = np.zeros(num_episodes, dtype=bool)
    val[order[:num_val]] = True
    return val


def build(paths, output, val_fraction=0.1, split_seed=0, include_failures=False,
          keep_failed_relabeled=True):
    files = find_episode_files(paths)
    episodes, sources, metadatas, skipped = [], [], [], []
    for path in files:
        episode, success, metadata = load_episode(path)
        relabeled = bool(metadata.get("relabeled"))
        if not success and not include_failures and not (relabeled and keep_failed_relabeled):
            skipped.append(str(path))
            continue
        episodes.append(episode)
        sources.append(str(path))
        metadatas.append(metadata)
    if not episodes:
        raise RuntimeError("no successful episodes to build a dataset from")

    control_dts = {round(m["control_dt"], 9) for m in metadatas}
    if len(control_dts) != 1:
        raise ValueError(f"episodes mix control_dt values {sorted(control_dts)}")
    tasks = {m["task"] for m in metadatas}
    if len(tasks) != 1:
        raise ValueError(f"episodes mix tasks {sorted(tasks)}")

    step_keys = list(STEP_KEYS) + [k for k in OPTIONAL_STEP_KEYS
                                   if all(k in e for e in episodes)]
    arrays = {}
    for key in step_keys:
        value = np.concatenate([e[key] for e in episodes])
        if value.dtype.kind == "f" and key not in FLOAT64_KEYS:
            value = value.astype(np.float32)
        arrays[key] = value
    for key in ("socket_pose_episode", "socket_estimate_pose_episode"):
        arrays[key] = np.stack([e[key] for e in episodes]).astype(np.float32)
    lengths = np.array([len(e["timestamps"]) for e in episodes])
    arrays["episode_ends"] = np.cumsum(lengths)
    arrays["val_episode_mask"] = split_episodes(len(episodes), val_fraction, split_seed)

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "dataset.npz", **arrays)

    def sha(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    example = dict(metadatas[0])
    manifest = {
        "task": metadatas[0]["task"],
        "task_config": example.get("task_config"),
        "controller": example.get("controller"),
        "contact_method": example.get("contact_method"),
        "num_episodes": len(episodes),
        "num_steps": int(lengths.sum()),
        "episode_lengths": lengths.tolist(),
        "num_val_episodes": int(arrays["val_episode_mask"].sum()),
        "num_relabeled_episodes": sum(bool(m.get("relabeled")) for m in metadatas),
        "num_noise_episodes": sum(bool(m.get("noise")) for m in metadatas),
        "num_dagger_episodes": sum(bool(m.get("dagger")) for m in metadatas),
        "num_failed_kept": sum(not m.get("summary", {}).get("success", True)
                               for m in metadatas),
        "val_fraction": val_fraction,
        "split_seed": split_seed,
        "include_failures": include_failures,
        "control_dt": metadatas[0]["control_dt"],
        "schema_version": metadatas[0]["schema_version"],
        "seeds": sorted({m.get("seed") for m in metadatas if m.get("seed") is not None}),
        "sources": [{"path": s, "sha256": sha(s),
                     "start_gap": m.get("start_gap"),
                     "lateral_offset": m.get("lateral_offset"),
                     "rotation_offset": m.get("rotation_offset"),
                     "success": m.get("summary", {}).get("success")}
                    for s, m in zip(sources, metadatas)],
        "skipped_unsuccessful": skipped,
        "collection_metadata_example": example,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("inputs", nargs="+",
                        help="Run directories or episode_*.npz files.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--include-failures", action="store_true",
                        help="Keep unsuccessful plain expert episodes (normally discarded).")
    parser.add_argument("--drop-failed-relabeled", action="store_true",
                        help="Discard unsuccessful noise-injected / DAgger episodes too.")
    args = parser.parse_args()
    manifest = build(args.inputs, args.output, args.val_fraction,
                     args.split_seed, args.include_failures,
                     keep_failed_relabeled=not args.drop_failed_relabeled)
    size_mb = (args.output / "dataset.npz").stat().st_size / 1e6
    print(f"Wrote {args.output}/dataset.npz ({size_mb:.0f} MB): task {manifest['task']}, "
          f"{manifest['num_episodes']} episodes ({manifest['num_val_episodes']} validation), "
          f"{manifest['num_steps']} steps at {1 / manifest['control_dt']:.0f} Hz; "
          f"{manifest['num_noise_episodes']} noise-injected, "
          f"{manifest['num_dagger_episodes']} DAgger, "
          f"{manifest['num_failed_kept']} failed relabeled kept; "
          f"skipped {len(manifest['skipped_unsuccessful'])} unsuccessful.")


if __name__ == "__main__":
    main()
