# Robotic Electrical Connector Assembly

MIT 6.4212 final project comparing classical force-feedback control with
behavior cloning for connector insertion in Drake. Vision is the primary
extension after the state-based system works.

[Controller comparison on the same 20 starts](results/controller_comparison/README.md)

Reproduce the force-control trials in the Drake environment (`uv sync --group eval`):

```bash
python evaluation/compare_force_methods.py --methods anisotropic+unload+guided_search --episodes 20 --seed 9100 --video-dir results/controller_comparison/anisotropic_unload_guided_search/videos --github-report --output results/controller_comparison/anisotropic_unload_guided_search/trials.json
```

## Repository layout

| Folder | Purpose |
| --- | --- |
| `simulation/` | Drake scene construction, cameras, contact configuration, and episode resets |
| `assets/` | Robot/connector models, meshes, and scene configuration files |
| `controllers/` | Classical alignment, insertion, recovery, and shared robot command interface |
| `learning/` | Demonstration collection, dataset loading, behavior cloning, and policy execution |
| `evaluation/` | Shared trial runner, metrics, experiment configurations, and analysis |
| `notebooks/` | Exploratory work and visual inspection; reusable code belongs in the folders above |
| `docs/` | Project scope, setup instructions, design decisions, and report/video planning |
| `data/` | Local demonstration datasets; generated contents are ignored by Git |
| `results/` | Local experiment outputs and checkpoints; generated contents are ignored by Git |
| `utils/` | Existing course utilities; retain their current import paths |

## Initial implementation milestones

1. Reproducible Drake setup and a visible IIWA/connector/socket scene.
2. Ideal insertion and a blocked insertion with force/depth logging.
3. Classical force-feedback control under randomized misalignment.
4. Demonstration collection and a state-based behavior-cloning baseline.
5. Matched evaluation, then vision integration.

Install the environment with `uv sync` (add `--group train --group eval --group dev`
for the learning pipeline). Run the insertion simulation with
`python controllers/direct_insertion.py`. The behavior-cloning pipeline
(demonstrations → dataset → training → evaluation) is described in
`learning/README.md`. Shared observation/action conventions are in
`docs/interfaces.md`.

The starter peg can be previewed in an environment with Drake installed:

```bash
python simulation/preview_peg.py
```

See `simulation/README.md` for robot attachment and `assets/README.md` for
dimensions and coordinate frames.

Keep source code and small configuration files in Git. Keep generated datasets
and checkpoints outside commits. Selected trial videos and results live in
`results/controller_comparison/`.
