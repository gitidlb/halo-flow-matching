#!/usr/bin/env python3
import os
import sys
import json
import logging
import numpy as np

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:False"

import torch
import torch.nn as nn
from tqdm import tqdm
from models.utils import get_config
from models.model import UNet3DModel
from torch_ema import ExponentialMovingAverage


class CICConditionEncoder(nn.Module):
    def __init__(self, in_channels=1, out_channels=16):
        super().__init__()
        self.proj = nn.Conv3d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.proj(x)


task_id = int(sys.argv[1])
cosmo_dir = str(sys.argv[2])
checkpoint_path = str(sys.argv[3])
sampler = str(sys.argv[4]).lower() if len(sys.argv) > 4 else "euler"
steps = int(sys.argv[5]) if len(sys.argv) > 5 else 50

assert sampler in ["euler", "heun"], "sampler must be 'euler' or 'heun'"

config = get_config("./configs/cic_fair.json")
Nside  = int(config.data.image_size)
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


obs_ids = list(range(10))
samples_per_obs = 10
sample_batch = 1

data_path = os.path.join(config.model.workdir, cosmo_dir)
obs_path = os.path.join(data_path, "observation.npy")
truth_path = os.path.join(data_path, "truth.npy")

obs_np = np.load(obs_path).astype(np.float32)
truth_np = np.load(truth_path).astype(np.float32) if os.path.isfile(truth_path) else None

print("Loaded observation shape:", obs_np.shape)
if truth_np is not None:
    print("Loaded truth shape:", truth_np.shape)

if obs_np.ndim == 3:
    obs_np = obs_np[None, None, ...]
elif obs_np.ndim == 4:
    if obs_np.shape[0] == 1 and obs_np.shape[1] == Nside:
        obs_np = obs_np[:, None, ...]
    else:
        obs_np = obs_np[:, None, ...]
elif obs_np.ndim == 5 and obs_np.shape[1] == 1:
    pass
else:
    raise ValueError(
        f"Unexpected observation shape {obs_np.shape}; "
        "expected (D,H,W), (1,D,H,W), (N,D,H,W), or (N,1,D,H,W)."
    )

if obs_np.shape[0] < len(obs_ids):
    raise ValueError(
        f"Need at least {len(obs_ids)} observations, but found {obs_np.shape[0]}."
    )

obs_np = obs_np[:len(obs_ids)]

print("Using observation tensor shape:", obs_np.shape)
print("Checkpoint:", checkpoint_path)

model = UNet3DModel(config).to(DEVICE)
cic_encoder = CICConditionEncoder(in_channels=1, out_channels=16).to(DEVICE)

ema = ExponentialMovingAverage(
    list(model.parameters()) + list(cic_encoder.parameters()),
    decay=config.model.ema_rate,
)

if not os.path.isfile(checkpoint_path):
    raise FileNotFoundError(f"No checkpoint found at {checkpoint_path}")

loaded_state = torch.load(checkpoint_path, map_location=DEVICE)

if "model" not in loaded_state:
    raise KeyError(f"Checkpoint missing key 'model'. Keys={list(loaded_state.keys())}")
if "cic_encoder" not in loaded_state:
    raise KeyError(f"Checkpoint missing key 'cic_encoder'. Keys={list(loaded_state.keys())}")
if "ema" not in loaded_state:
    raise KeyError(f"Checkpoint missing key 'ema'. Keys={list(loaded_state.keys())}")

model.load_state_dict(loaded_state["model"], strict=True)
cic_encoder.load_state_dict(loaded_state["cic_encoder"], strict=True)
ema.load_state_dict(loaded_state["ema"])

init_epoch = int(loaded_state.get("epoch", -1))
logging.warning(f"Loaded checkpoint from {checkpoint_path} epoch={init_epoch}")

model.eval()
cic_encoder.eval()


@torch.no_grad()
def build_cond(obs_1ch_np, B):
    raw_cond = torch.from_numpy(obs_1ch_np).to(DEVICE)
    raw_cond = raw_cond.unsqueeze(0)
    raw_cond = raw_cond.repeat(B, 1, 1, 1, 1).contiguous()

    with torch.amp.autocast("cuda"):
        cond_grid = cic_encoder(raw_cond)

    return cond_grid


@torch.no_grad()
def v_theta(x, t, cond_grid):
    B_cur = x.shape[0]

    if not torch.is_tensor(t):
        t_vec = torch.full(
            (B_cur,),
            float(t),
            device=DEVICE,
            dtype=torch.float32,
        )
    else:
        t_vec = t.to(DEVICE).float()
        if t_vec.ndim == 0:
            t_vec = t_vec.expand(B_cur)

    model_input = torch.cat([x, cond_grid], dim=1)

    expected_c = int(config.data.num_input_channels)
    if model_input.shape[1] != expected_c:
        raise RuntimeError(
            f"Expected {expected_c} input channels, got {model_input.shape[1]}"
        )

    with torch.amp.autocast("cuda"):
        return model(model_input, t_vec)


@torch.no_grad()
def euler_step(x, t, dt, cond_grid):
    return x + dt * v_theta(x, t, cond_grid)


@torch.no_grad()
def heun_step(x, t, dt, cond_grid):
    k1 = v_theta(x, t, cond_grid)
    x_pred = x + dt * k1
    t_next = min(float(t) + float(dt), 1.0)
    k2 = v_theta(x_pred, t_next, cond_grid)
    return x + 0.5 * dt * (k1 + k2)


def save_metadata(path, obs_ids, sampler, steps, samples_per_obs, sample_batch, checkpoint_path):
    meta = {
        "obs_ids": obs_ids,
        "sampler": sampler,
        "steps": steps,
        "samples_per_obs": samples_per_obs,
        "sample_batch": sample_batch,
        "checkpoint": checkpoint_path,
        "image_size": Nside,
        "raw_condition_channels": 1,
        "encoded_condition_channels": 16,
        "model_input_channels": int(config.data.num_input_channels),
        "cosmo_dir": cosmo_dir,
        "ema_used": True,
        "condition_noise_used": False,
        "time_grid": "t=(i+0.5)/steps, t_next=min(t+dt,1.0)",
    }

    with open(path, "w") as f:
        json.dump(meta, f, indent=2)


dt = 1.0 / float(steps)
n_obs = len(obs_ids)

samples_all = np.zeros(
    (n_obs, samples_per_obs, 1, Nside, Nside, Nside),
    dtype=np.float32,
)

print(f"Sampling begins: Fair CIC-CFM 1ch | sampler={sampler}, steps={steps}")
print(f"samples_per_obs={samples_per_obs}, sample_batch={sample_batch}")

with torch.no_grad(), ema.average_parameters():
    for obs_idx in tqdm(range(n_obs), desc="Observations"):
        obs_this = obs_np[obs_idx]

        generated = 0
        while generated < samples_per_obs:
            cur_batch = min(sample_batch, samples_per_obs - generated)

            cond_grid = build_cond(obs_this, cur_batch)

            x = torch.randn(
                (cur_batch, 1, Nside, Nside, Nside),
                device=DEVICE,
            )

            for i in tqdm(
                range(steps),
                leave=False,
                desc=f"ODE steps for obs {obs_ids[obs_idx]}",
            ):
                t = (i + 0.5) / float(steps)

                if sampler == "euler":
                    x = euler_step(x, t, dt, cond_grid)
                else:
                    x = heun_step(x, t, dt, cond_grid)

                if not torch.isfinite(x).all():
                    raise RuntimeError(
                        f"NaN/Inf detected during sampling at "
                        f"obs={obs_idx}, step={i}, t={t}"
                    )

            x_np = x.detach().float().cpu().numpy()
            samples_all[obs_idx, generated:generated + cur_batch] = x_np
            generated += cur_batch

            del x, cond_grid, x_np

            if torch.cuda.is_available():
                torch.cuda.empty_cache()


posterior_mean = samples_all.mean(axis=1)
posterior_std  = samples_all.std(axis=1, ddof=0)

samples_flat = samples_all.reshape(-1, 1, Nside, Nside, Nside)

samples_path = os.path.join(data_path, f"sample{task_id}.npy")
mean_path    = os.path.join(data_path, f"posterior_mean{task_id}.npy")
std_path     = os.path.join(data_path, f"posterior_std{task_id}.npy")
meta_path    = os.path.join(data_path, f"posterior_meta{task_id}.json")
bundle_path  = os.path.join(data_path, f"posterior_bundle{task_id}.npz")

np.save(samples_path, samples_flat)
np.save(mean_path, posterior_mean)
np.save(std_path, posterior_std)

np.savez_compressed(
    bundle_path,
    samples=samples_all,
    posterior_mean=posterior_mean,
    posterior_std=posterior_std,
    obs_ids=np.array(obs_ids, dtype=np.int32),
)

save_metadata(
    meta_path,
    obs_ids=obs_ids,
    sampler=sampler,
    steps=steps,
    samples_per_obs=samples_per_obs,
    sample_batch=sample_batch,
    checkpoint_path=checkpoint_path,
)

print("\nDone.")
print("samples_all shape    :", samples_all.shape)
print("samples_flat shape   :", samples_flat.shape)
print("posterior_mean shape :", posterior_mean.shape)
print("posterior_std shape  :", posterior_std.shape)
print("sample mean/std/min/max:", samples_flat.mean(), samples_flat.std(), samples_flat.min(), samples_flat.max())
print("Saved:")
print(" ", samples_path)
print(" ", mean_path)
print(" ", std_path)
print(" ", bundle_path)
print(" ", meta_path)