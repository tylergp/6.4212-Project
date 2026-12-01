# Controllers

Classical approach/alignment/insertion/recovery logic and the shared low-level
robot command interface belong here. Both classical and learned commands should
use the same action conventions, limits, and robot interface.

`direct_insertion.py` contains `DirectInsertionEnv` (pose-commanded via
`step_pose`, plus the original one-axis `step`), `ClassicalInsertionExpert`,
and `run_episode`, the trial loop shared with learned policies. See
`docs/interfaces.md` for the observation/action contract.


`force_task.py` (with numpy-only settings in `force_task_spec.py`) defines the
force-insertion task used for behavior cloning: `ForceTaskEnv`, the
`ContactInsertionExpert` adapter around `contact_insertion.py`, and
`run_force_episode`. It is a separate file so that the sources checked by
`evaluation/controller_comparison.py` stay unchanged.
