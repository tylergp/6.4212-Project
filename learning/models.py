"""Networks and training objectives for behavior cloning (PyTorch).

Three policy types share one interface:
    policy.compute_loss(nobs, nactions) -> scalar loss
    policy.sample(nobs, generator) -> normalized action chunks (B, H, A)
where nobs is (B, Ho, D) and nactions is (B, H, A), both normalized to [-1, 1].

    mlp            MLP regression with squared error (the proposal's baseline).
                   Predicts the conditional mean, so it averages multimodal
                   demonstrations (BC notes section 1).
    flow_matching  Velocity field v(x_tau, tau, o) on the straight path
                   x_tau = (1 - tau) z + tau a, trained to match a - z, and
                   sampled with Euler steps from noise (BC notes section 2).
    diffusion      DDPM epsilon prediction (Chi et al.), sampled with DDIM.

ConditionalUnet1D re-implements the temporal U-Net of Diffusion Policy
(Chi et al., RSS 2023; github.com/real-stanford/diffusion_policy, MIT license),
the architecture of the Push-T checkpoint used in Problem Set 5.
"""

import math

import torch
from torch import nn
import torch.nn.functional as F

POLICY_TYPES = ("mlp", "flow_matching", "diffusion")


# ----------------------------------------------------------------------
# Temporal U-Net (Diffusion Policy)
# ----------------------------------------------------------------------

class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        half = self.dim // 2
        scale = math.log(10000) / (half - 1)
        freqs = torch.exp(torch.arange(half, device=x.device) * -scale)
        args = x.float()[:, None] * freqs[None, :]
        return torch.cat((args.sin(), args.cos()), dim=-1)


class Downsample1d(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.Conv1d(dim, dim, 3, 2, 1)

    def forward(self, x):
        return self.conv(x)


class Upsample1d(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.ConvTranspose1d(dim, dim, 4, 2, 1)

    def forward(self, x):
        return self.conv(x)


class Conv1dBlock(nn.Module):
    """Conv1d -> GroupNorm -> Mish."""

    def __init__(self, in_channels, out_channels, kernel_size, n_groups=8):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size // 2),
            nn.GroupNorm(n_groups, out_channels),
            nn.Mish(),
        )

    def forward(self, x):
        return self.block(x)


class ConditionalResidualBlock1D(nn.Module):
    """Two conv blocks with FiLM conditioning (per-channel scale and bias)."""

    def __init__(self, in_channels, out_channels, cond_dim, kernel_size=3,
                 n_groups=8, cond_predict_scale=True):
        super().__init__()
        self.blocks = nn.ModuleList([
            Conv1dBlock(in_channels, out_channels, kernel_size, n_groups),
            Conv1dBlock(out_channels, out_channels, kernel_size, n_groups),
        ])
        self.out_channels = out_channels
        self.cond_predict_scale = cond_predict_scale
        cond_channels = out_channels * 2 if cond_predict_scale else out_channels
        self.cond_encoder = nn.Sequential(nn.Mish(), nn.Linear(cond_dim, cond_channels))
        self.residual_conv = (nn.Conv1d(in_channels, out_channels, 1)
                              if in_channels != out_channels else nn.Identity())

    def forward(self, x, cond):
        out = self.blocks[0](x)
        embed = self.cond_encoder(cond)
        if self.cond_predict_scale:
            embed = embed.reshape(embed.shape[0], 2, self.out_channels, 1)
            out = embed[:, 0] * out + embed[:, 1]
        else:
            out = out + embed.unsqueeze(-1)
        out = self.blocks[1](out)
        return out + self.residual_conv(x)


class ConditionalUnet1D(nn.Module):
    """Denoiser / velocity network over an action sequence (B, H, input_dim)."""

    def __init__(self, input_dim, global_cond_dim, diffusion_step_embed_dim=256,
                 down_dims=(256, 512, 1024), kernel_size=5, n_groups=8,
                 cond_predict_scale=True):
        super().__init__()
        all_dims = [input_dim] + list(down_dims)
        start_dim = down_dims[0]
        dsed = diffusion_step_embed_dim
        self.diffusion_step_encoder = nn.Sequential(
            SinusoidalPosEmb(dsed), nn.Linear(dsed, dsed * 4), nn.Mish(),
            nn.Linear(dsed * 4, dsed),
        )
        cond_dim = dsed + global_cond_dim
        in_out = list(zip(all_dims[:-1], all_dims[1:]))

        def block(i, o):
            return ConditionalResidualBlock1D(i, o, cond_dim, kernel_size, n_groups,
                                              cond_predict_scale)

        mid_dim = all_dims[-1]
        self.mid_modules = nn.ModuleList([block(mid_dim, mid_dim), block(mid_dim, mid_dim)])
        self.down_modules = nn.ModuleList()
        for ind, (dim_in, dim_out) in enumerate(in_out):
            is_last = ind >= len(in_out) - 1
            self.down_modules.append(nn.ModuleList([
                block(dim_in, dim_out), block(dim_out, dim_out),
                Downsample1d(dim_out) if not is_last else nn.Identity(),
            ]))
        self.up_modules = nn.ModuleList()
        for ind, (dim_in, dim_out) in enumerate(reversed(in_out[1:])):
            is_last = ind >= len(in_out) - 1
            self.up_modules.append(nn.ModuleList([
                block(dim_out * 2, dim_in), block(dim_in, dim_in),
                Upsample1d(dim_in) if not is_last else nn.Identity(),
            ]))
        self.final_conv = nn.Sequential(
            Conv1dBlock(start_dim, start_dim, kernel_size, n_groups),
            nn.Conv1d(start_dim, input_dim, 1),
        )
        self.num_downsamples = len(in_out) - 1

    def forward(self, sample, timestep, global_cond):
        """sample (B, H, input_dim); timestep (B,) or scalar; global_cond (B, G)."""
        x = sample.moveaxis(-1, -2)
        if not torch.is_tensor(timestep):
            timestep = torch.tensor([timestep], device=sample.device)
        timestep = timestep.to(sample.device).reshape(-1).expand(sample.shape[0])
        cond = torch.cat([self.diffusion_step_encoder(timestep), global_cond], dim=-1)
        skips = []
        for resnet, resnet2, downsample in self.down_modules:
            x = resnet2(resnet(x, cond), cond)
            skips.append(x)
            x = downsample(x)
        for mid in self.mid_modules:
            x = mid(x, cond)
        for resnet, resnet2, upsample in self.up_modules:
            x = torch.cat((x, skips.pop()), dim=1)
            x = resnet2(resnet(x, cond), cond)
            x = upsample(x)
        return self.final_conv(x).moveaxis(-1, -2)


class MLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden=(512, 512, 512)):
        super().__init__()
        layers, d = [], in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.Mish()]
            d = h
        layers.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ----------------------------------------------------------------------
# Policies
# ----------------------------------------------------------------------

class BCPolicy(nn.Module):
    """Wraps a network with its training loss and sampler."""

    def __init__(self, policy_type, obs_dim, action_dim, obs_horizon, pred_horizon,
                 down_dims=(256, 512, 1024), mlp_hidden=(512, 512, 512),
                 flow_steps=10, diffusion_train_steps=100,
                 diffusion_inference_steps=16):
        super().__init__()
        if policy_type not in POLICY_TYPES:
            raise ValueError(f"policy_type must be one of {POLICY_TYPES}")
        self.policy_type = policy_type
        self.obs_dim, self.action_dim = obs_dim, action_dim
        self.obs_horizon, self.pred_horizon = obs_horizon, pred_horizon
        self.flow_steps = flow_steps
        self.diffusion_inference_steps = diffusion_inference_steps
        cond_dim = obs_dim * obs_horizon
        if policy_type == "mlp":
            self.net = MLP(cond_dim, action_dim * pred_horizon, mlp_hidden)
        else:
            factor = 2 ** (len(down_dims) - 1)
            if pred_horizon % factor:
                raise ValueError(f"pred_horizon must be divisible by {factor} "
                                 f"for down_dims={tuple(down_dims)}")
            self.net = ConditionalUnet1D(action_dim, cond_dim, down_dims=tuple(down_dims))
        if policy_type == "diffusion":
            from diffusers import DDIMScheduler, DDPMScheduler
            self.noise_scheduler = DDPMScheduler(
                num_train_timesteps=diffusion_train_steps,
                beta_schedule="squaredcos_cap_v2", clip_sample=True,
                prediction_type="epsilon",
            )
            self.inference_scheduler = DDIMScheduler.from_config(
                self.noise_scheduler.config)

    def _cond(self, nobs):
        return nobs.flatten(start_dim=1)

    def compute_loss(self, nobs, nactions):
        cond = self._cond(nobs)
        B = nactions.shape[0]
        if self.policy_type == "mlp":
            pred = self.net(cond).reshape(nactions.shape)
            return F.mse_loss(pred, nactions)
        noise = torch.randn_like(nactions)
        if self.policy_type == "flow_matching":
            tau = torch.rand(B, device=nactions.device)
            x_tau = (1 - tau)[:, None, None] * noise + tau[:, None, None] * nactions
            # Scale tau so the sinusoidal embedding resolves it (as for t in 0..999).
            velocity = self.net(x_tau, tau * 1000.0, cond)
            return F.mse_loss(velocity, nactions - noise)
        timesteps = torch.randint(0, self.noise_scheduler.config.num_train_timesteps,
                                  (B,), device=nactions.device).long()
        noisy = self.noise_scheduler.add_noise(nactions, noise, timesteps)
        return F.mse_loss(self.net(noisy, timesteps, cond), noise)

    @torch.no_grad()
    def sample(self, nobs, generator=None, num_steps=None):
        cond = self._cond(nobs)
        B = nobs.shape[0]
        shape = (B, self.pred_horizon, self.action_dim)
        if self.policy_type == "mlp":
            return self.net(cond).reshape(shape)
        x = torch.randn(shape, generator=generator, device=nobs.device)
        if self.policy_type == "flow_matching":
            M = num_steps or self.flow_steps
            for k in range(M):
                tau = torch.full((B,), k / M, device=nobs.device)
                x = x + self.net(x, tau * 1000.0, cond) / M
            return x
        scheduler = self.inference_scheduler
        scheduler.set_timesteps(num_steps or self.diffusion_inference_steps)
        for t in scheduler.timesteps:
            eps = self.net(x, t, cond)
            x = scheduler.step(eps, t, x, generator=generator).prev_sample
        return x
