"""
Proximal Policy Optimization from Scratch in PyTorch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - GaussianPolicy
import math
import torch
import torch.nn as nn


def mlp(in_dim, out_dim, hidden=64):
    """Linear -> Tanh -> Linear -> Tanh -> Linear."""

    m = nn.Sequential(nn.Linear(in_dim, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, out_dim))
    return m


def gaussian_log_prob(mean, log_std, actions):
    """Log-density of actions under independent Gaussians, summed over the last dimension."""
    a = -0.5*((actions-mean)/torch.exp(log_std))**2 - log_std - 0.5*math.log(2*math.pi)
    return torch.sum(a, dim=-1)

class GaussianPolicy(nn.Module):
    """Mean from a 64-64 tanh network, a state-independent learned log standard deviation."""

    def __init__(self, obs_dim, act_dim, hidden=64):
        super().__init__()
        self.mean_net = mlp(obs_dim, act_dim, hidden)
        self.log_std = nn.Parameter(torch.zeros(act_dim))

    def forward(self, obs):
        mean = self.mean_net(obs)
        log_std = torch.zeros_like(mean) + self.log_std
        return mean, log_std

    def log_prob(self, obs, actions):
        return gaussian_log_prob(*self(obs), actions)

    def sample(self, obs, generator=None):
        mean, log_std = self(obs)
        return mean + torch.exp(log_std) * torch.randn(mean.shape, generator=generator)

# Step 2 - gaussian_kl
import torch


def gaussian_kl(mean_old, log_std_old, mean, log_std):
    """KL[old || new] per row, summed over action dimensions."""
    
    var = torch.exp(log_std)**2
    var_old = torch.exp(log_std_old)**2


    kl = log_std - log_std_old + (var_old + (mean_old - mean)**2)/(2*var) - 0.5

    return kl.sum(dim=-1)

# Step 3 - collect_segments
import torch


def collect_segments(env, obs, policy, value_fn, T, generator=None):
    """Run the old policy for T steps in every actor; return (batch dict, last observation)."""
    
    obs_l, act_l, rew_l, val_l, adv_l, logp_l, done_l = [], [], [], [], [], [], []

    with torch.no_grad():
        for _ in range(T):

            o = torch.as_tensor(obs, dtype=torch.float32)
            a = policy.sample(o, generator)

            obs_l.append(o)
            act_l.append(a)

            logp_l.append(policy.log_prob(o,a))
            val_l.append(value_fn(o))

            obs, r, d = env.step(a.numpy())

            rew_l.append(torch.as_tensor(r, dtype=torch.float32))
            done_l.append(torch.as_tensor(d, dtype=torch.float32))

        val_l.append(value_fn(torch.as_tensor(obs, dtype=torch.float32)))

    batch = {
        "obs": torch.stack(obs_l),
        "actions": torch.stack(act_l),
        "log_probs": torch.stack(logp_l),
        "rewards": torch.stack(rew_l),
        "dones": torch.stack(done_l),
        "values": torch.stack(val_l),
    }

    return batch, obs

