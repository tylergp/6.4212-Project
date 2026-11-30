"""Consolidate recorded episodes into one training dataset.

Reads schema-version-2 episode files written by
`controllers/direct_insertion.py --save-data`, keeps successful episodes,
splits train/validation by episode, and writes

    <output>/dataset.npz     all steps at the recorded rate (50 Hz), concatenated
    <output>/manifest.json   sources, counts, split, and collection metadata

Nothing is downsampled or normalized here: the training script chooses the
stride, observation features and horizons, and computes normalization
statistics from the training episodes, so one dataset serves many runs.

Example, from the repository root:
    python learning/build_dataset.py data/direct_insertion/run_* \
        --output data/datasets/base_v1
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Per-step arrays copied from each episode (all have leading dimension T).
STEP_KEYS = (
    "timestamps", "tip_pose", "command_pose", "tip_velocity", "contact_wrench",
    "joint_positions", "joint_velocities", "depth", "lateral_error",
    "axial_force",
)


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
                             "current controllers/direct_insertion.py")
        episode = {key: np.asarray(data[key]) for key in STEP_KEYS}
        T = len(episode["timestamps"])
        episode["socket_pose"] = np.broadcast_to(data["socket_pose"], (T, 4, 4)).copy()
        success = bool(data["success"])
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


def build(paths, output, val_fraction=0.1, split_seed=0, include_failures=False):
    files = find_episode_files(paths)
    episodes, sources, metadatas, skipped = [], [], [], []
    for path in files:
        episode, success, metadata = load_episode(path)
        if not success and not include_failures:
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

    arrays = {key: np.concatenate([e[key] for e in episodes])
              for key in STEP_KEYS + ("socket_pose",)}
    lengths = np.array([len(e["timestamps"]) for e in episodes])
    arrays["episode_ends"] = np.cumsum(lengths)
    arrays["val_episode_mask"] = split_episodes(len(episodes), val_fraction, split_seed)

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "dataset.npz", **arrays)

    def sha(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    manifest = {
        "num_episodes": len(episodes),
        "num_steps": int(lengths.sum()),
        "episode_lengths": lengths.tolist(),
        "num_val_episodes": int(arrays["val_episode_mask"].sum()),
        "val_fraction": val_fraction,
        "split_seed": split_seed,
        "include_failures": include_failures,
        "control_dt": metadatas[0]["control_dt"],
        "schema_version": metadatas[0]["schema_version"],
        "sources": [{"path": s, "sha256": sha(s),
                     "start_gap": m.get("start_gap"),
                     "lateral_offset": m.get("lateral_offset"),
                     "success": m.get("summary", {}).get("success")}
                    for s, m in zip(sources, metadatas)],
        "skipped_unsuccessful": skipped,
        "collection_metadata_example": metadatas[0],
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
                        help="Keep unsuccessful episodes (normally discarded).")
    args = parser.parse_args()
    manifest = build(args.inputs, args.output, args.val_fraction,
                     args.split_seed, args.include_failures)
    print(f"Wrote {args.output}/dataset.npz: {manifest['num_episodes']} episodes "
          f"({manifest['num_val_episodes']} validation), {manifest['num_steps']} steps; "
          f"skipped {len(manifest['skipped_unsuccessful'])} unsuccessful.")


if __name__ == "__main__":
    main()
