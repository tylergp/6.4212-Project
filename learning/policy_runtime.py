"""Run a trained policy as a receding-horizon controller in the Drake env.

ChunkedPolicyController has the same act(obs) -> commanded W_X_T interface as
controllers.direct_insertion.ClassicalInsertionExpert, so evaluation runs both
through the same run_episode loop (this replaces the LeafSystem wrapper in the
pipeline notes; the env's reset/step loop plays the role of the diagram).

Every policy_dt = stride * control_dt (a "coarse step"):
  1. Compute observation features from env.observe() (learning/features.py)
     and push them into an obs_horizon-long history.
  2. If no targets remain, sample a chunk: normalized noise -> network ->
     unnormalize -> H relative poses G_t X_G(t+j) via Gram-Schmidt -> world
     targets W_X_G(t+j) = W_X_Gt G_t X_G(t+j), all relative to the single
     measured tip pose W_X_Gt at sampling time. Keep the first action_horizon.
  3. Pop the next target and move the command toward it over the stride
     control steps (linear translation, geodesic rotation), reaching it at the
     end of the coarse step, as in the training labels (learning/dataset.py).

Temporal ensembling (temporal_ensemble=True, from ACT, Zhao et al. 2023):
sample a new chunk at every coarse step, and command the weighted average of
every stored prediction for the current step. Prediction i (0 = oldest) gets
weight exp(-ensemble_decay * i). This keeps the reaction time of replanning
every step while averaging out the switching between alternative plans that
otherwise stalls the peg (seen as timeouts at action_horizon 1).
"""

from collections import deque
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from learning.dataset import Normalizer
from learning.features import compute_features, single_step_record
from learning.pose_utils import average_poses, compose, interpolate_pose, vec9_to_pose


def load_policy(checkpoint_path, device=None):
    """Return (policy, normalizer, config) from a policy_*.pt checkpoint."""
    import torch
    from learning.train_policy import build_policy, default_device

    device = torch.device(device) if device else default_device()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    policy = build_policy(config)
    policy.load_state_dict(checkpoint["model_state"])
    policy.to(device).eval()
    return policy, Normalizer.from_dict(checkpoint["normalizer"]), config


class ChunkExecutor:
    """Receding-horizon timing, independent of any network (numpy only).

    sample_fn(obs_history (Ho, D), measured W_X_T (4,4)) must return the H
    predicted relative targets as (H, 9) vectors in physical units.
    """

    def __init__(self, sample_fn, obs_keys, obs_horizon, stride, action_horizon,
                 temporal_ensemble=False, ensemble_decay=0.01):
        self.sample_fn = sample_fn
        self.obs_keys = tuple(obs_keys)
        self.obs_horizon = int(obs_horizon)
        self.stride = int(stride)
        self.action_horizon = int(action_horizon)
        self.temporal_ensemble = bool(temporal_ensemble)
        self.ensemble_decay = float(ensemble_decay)
        self.reset()

    def reset(self):
        self.history = deque(maxlen=self.obs_horizon)
        # Wrench samples of the current policy step, for contact_wrench_mean.
        self.wrench_window = deque(maxlen=self.stride)
        self.queue = deque()
        self.step_count = 0
        self.segment = None  # (start pose, end pose)
        self.last_chunk_world = None  # all H predicted targets, for visualization
        self.coarse_step = 0
        self.predictions = deque()  # (coarse step sampled, (H, 4, 4) world targets)

    def _predict(self, measured):
        actions = self.sample_fn(np.stack(self.history), measured)
        world = compose(measured[None], vec9_to_pose(actions))
        self.last_chunk_world = world
        return world

    def _ensembled_target(self, measured):
        t = self.coarse_step
        self.predictions.append((t, self._predict(measured)))
        while t - self.predictions[0][0] >= len(self.predictions[-1][1]):
            self.predictions.popleft()
        candidates = [world[t - s] for s, world in self.predictions]  # oldest first
        weights = np.exp(-self.ensemble_decay * np.arange(len(candidates)))
        return average_poses(candidates, weights)

    def act(self, obs):
        substep = self.step_count % self.stride
        if "contact_wrench" in obs:
            self.wrench_window.append(np.asarray(obs["contact_wrench"], dtype=float))
        if substep == 0:
            if self.wrench_window:
                obs = dict(obs, contact_wrench_mean=np.mean(self.wrench_window, axis=0))
            features = compute_features(single_step_record(obs), self.obs_keys)[0]
            if not self.history:
                self.history.extend([features] * self.obs_horizon)
            else:
                self.history.append(features)
            measured = np.asarray(obs["tip_pose"])
            if self.temporal_ensemble:
                target = self._ensembled_target(measured)
            else:
                if not self.queue:
                    self.queue.extend(self._predict(measured)[:self.action_horizon])
                target = self.queue.popleft()
            self.segment = (np.asarray(obs["command_pose"]), target)
            self.coarse_step += 1
        self.step_count += 1
        start, end = self.segment
        return interpolate_pose(start, end, (substep + 1) / self.stride)


class ChunkedPolicyController(ChunkExecutor):
    """Receding-horizon wrapper: obs dict in, commanded tip pose (4x4) out."""

    def __init__(self, checkpoint_path, action_horizon=None, num_inference_steps=None,
                 device=None, seed=0, control_dt=0.02, temporal_ensemble=False,
                 ensemble_decay=0.01):
        self.policy, self.normalizer, self.config = load_policy(checkpoint_path, device)
        self.device = next(self.policy.parameters()).device
        if abs(self.config["control_dt"] - control_dt) > 1e-9:
            raise ValueError(f"policy trained at control_dt={self.config['control_dt']} "
                             f"but env uses {control_dt}")
        action_horizon = int(action_horizon or self.config["action_horizon"])
        if not 1 <= action_horizon <= int(self.config["pred_horizon"]):
            raise ValueError("action_horizon must be between 1 and pred_horizon")
        self.num_inference_steps = num_inference_steps
        self.seed = seed
        import torch
        self.generator = torch.Generator(device=self.device)
        self.episode = 0
        super().__init__(self._sample, self.config["obs_keys"],
                         self.config["obs_horizon"], self.config["stride"],
                         action_horizon, temporal_ensemble, ensemble_decay)

    def reset(self):
        """Clear history and queued targets; reseed so trials are repeatable."""
        super().reset()
        self.generator.manual_seed(self.seed + self.episode)
        self.episode += 1

    def _sample(self, history, measured_pose):
        import torch
        nobs = torch.as_tensor(self.normalizer.normalize(history[None], "obs"),
                               dtype=torch.float32, device=self.device)
        nact = self.policy.sample(nobs, self.generator, self.num_inference_steps)
        return self.normalizer.unnormalize(nact[0].cpu().numpy(), "action")
