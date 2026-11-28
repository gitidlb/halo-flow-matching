#!/usr/bin/env python3
"""Sample the 1-channel CIC-CFM model for one or more CIC halo grids.

Selector examples:
  1991
  1990:1999
  9631,5023,32671,2201,23885,9972,22112,26982,1148,1382
"""

import json
import os
import sys
import numpy as np

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import torch
from torch_ema import ExponentialMovingAverage
from tqdm import tqdm
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

from models.model import UNet3DModel
from models.utils import get_config


if len(sys.argv) < 5:
    raise SystemExit(
        "Usage: python sample_cic_1ch_bsq.py TASK_ID HALO_DIR OUT_DIR CHECKPOINT "
        "[euler|heun] [steps] [sim_id|start:end|id,id,...] [samples_per_observation]"
    )

task_id = int(sys.argv[1])
halo_dir = str(sys.argv[2])
out_dir = str(sys.argv[3])
checkpoint_path = str(sys.argv[4])
sampler = str(sys.argv[5]).lower() if len(sys.argv) > 5 else "euler"
steps = int(sys.argv[6]) if len(sys.argv) > 6 else 100
obs_selector = sys.argv[7] if len(sys.argv) > 7 else None
samples_per_obs = int(sys.argv[8]) if len(sys.argv) > 8 else 10

if sampler not in ("euler", "heun"):
    raise ValueError("sampler must be 'euler' or 'heun'")
if steps <= 0 or samples_per_obs <= 0:
    raise ValueError("steps and samples_per_observation must be positive")


def parse_obs_selector(selector):
    """Parse one ID, an inclusive range, or a comma-separated ID list."""
    if selector is None:
        return None
    selector = selector.strip()
    if "," in selector:
        ids = [int(item.strip()) for item in selector.split(",") if item.strip()]
        if not ids:
            raise ValueError("No simulation IDs were provided.")
        if len(set(ids)) != len(ids):
            raise ValueError("Simulation IDs must not be repeated.")
        return ids
    if ":" in selector:
        start_text, end_text = selector.split(":", 1)
        start_id, end_id = int(start_text), int(end_text)
        if end_id < start_id:
            raise ValueError("Range end must be >= range start")
        return list(range(start_id, end_id + 1))
    return [int(selector)]


config = get_config("./configs/cic_1ch.json")
Nside = int(config.data.image_size)
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
expected_c = int(config.data.num_input_channels)
if expected_c != 2:
    raise ValueError(f"Expected two U-Net channels (x_t + CIC), got {expected_c}")

obs_ids = parse_obs_selector(obs_selector) or list(range(1710, 1720))
halo_files = [os.path.join(halo_dir, f"halo_lh_{sim_id:04d}.npy") for sim_id in obs_ids]
for path in halo_files:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Missing CIC halo grid: {path}")
if not os.path.isfile(checkpoint_path):
    raise FileNotFoundError(f"No checkpoint found at {checkpoint_path}")
os.makedirs(out_dir, exist_ok=True)

print("Checkpoint:", checkpoint_path)
print("Condition noise: disabled during sampling")
print(('Euler: t=(i+0.5)/steps; dt=1/steps' if sampler == "euler" else 'Heun: t0=max(i/steps,float32_eps), t1=(i+1)/steps; dt=1/steps'))
print("Found", len(halo_files), "CIC halo observations")

model = UNet3DModel(config).to(DEVICE)
ema = ExponentialMovingAverage(model.parameters(), decay=float(getattr(config.model, "ema_rate", 0.999)))
checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
for key in ("model", "ema"):
    if key not in checkpoint:
        raise KeyError(f"Checkpoint missing key '{key}'. Keys={list(checkpoint.keys())}")
model.load_state_dict(checkpoint["model"], strict=True)
ema.load_state_dict(checkpoint["ema"])
model.eval()
print(f"Loaded checkpoint epoch={checkpoint.get('epoch', -1)}")


def load_cic_grid(path):
    arr = np.load(path).astype(np.float32)
    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.shape != (Nside, Nside, Nside):
        raise ValueError(f"Expected ({Nside},{Nside},{Nside}), got {arr.shape} in {path}")
    return arr[None, ...]


@torch.no_grad()
def build_condition(cic_1ch):
    return torch.from_numpy(cic_1ch).to(DEVICE, non_blocking=True).unsqueeze(0).contiguous()


@torch.no_grad()
def velocity(x, t, cond):
    batch_size = x.shape[0]
    if not torch.is_tensor(t):
        t = torch.full((batch_size,), float(t), device=DEVICE, dtype=torch.float32)
    else:
        t = t.to(DEVICE, dtype=torch.float32)
        if t.ndim == 0:
            t = t.expand(batch_size)
    model_input = torch.cat([x, cond], dim=1)
    if model_input.shape[1] != expected_c:
        raise RuntimeError(f"Expected {expected_c} U-Net channels, got {model_input.shape[1]}")
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"):
        return model(model_input, t)


@torch.no_grad()
def euler_step(x, t, dt, cond):
    return x + dt * velocity(x, t, cond)


@torch.no_grad()
def heun_step(x, t0, t1, dt, cond):
    k1 = velocity(x, t0, cond)
    x_pred = x + dt * k1
    k2 = velocity(x_pred, t1, cond)
    return x + 0.5 * dt * (k1 + k2)


def save_metadata(path):
    metadata = {
        "obs_ids": obs_ids, "halo_dir": halo_dir, "sampler": sampler,
        "steps": steps, "samples_per_obs": samples_per_obs, "sample_batch": 1,
        "checkpoint": checkpoint_path, "image_size": Nside,
        "condition_channels": 1, "model_input_channels": expected_c,
        "ema_used": True, "condition_noise_used": False,
        "time_grid": ('Euler: t=(i+0.5)/steps; dt=1/steps' if sampler == "euler" else 'Heun: t0=max(i/steps,float32_eps), t1=(i+1)/steps; dt=1/steps'),
    }
    with open(path, "w") as stream:
        json.dump(metadata, stream, indent=2)


dt = 1.0 / float(steps)
samples_all = np.zeros((len(obs_ids), samples_per_obs, 1, Nside, Nside, Nside), dtype=np.float32)
print(f"Sampling: CIC-CFM 1ch | sampler={sampler}, steps={steps}")
print(f"samples_per_obs={samples_per_obs}, sample_batch=1")

with torch.no_grad(), ema.average_parameters():
    for obs_index, halo_path in enumerate(tqdm(halo_files, desc="Observations")):
        cic = load_cic_grid(halo_path)
        print(f"Loaded CIC grid: {os.path.basename(halo_path)}")
        print("  sim_id:", obs_ids[obs_index])
        print("  mean/std:", float(cic.mean()), float(cic.std()))
        for sample_index in range(samples_per_obs):
            condition = build_condition(cic)
            x = torch.randn((1, 1, Nside, Nside, Nside), device=DEVICE)
            for step in tqdm(range(steps), leave=False, desc=f"ODE steps for sim {obs_ids[obs_index]}"):
                t = (step + 0.5) / float(steps)
                if sampler == "euler":
                    x = euler_step(x, t, dt, condition)
                else:
                    t0 = max(step / float(steps), float(np.finfo(np.float32).eps))
                    t1 = (step + 1) / float(steps)
                    t = t0
                    x = heun_step(x, t0, t1, dt, condition)
                if not torch.isfinite(x).all():
                    raise RuntimeError(f"NaN/Inf: sim={obs_ids[obs_index]}, sample={sample_index}, step={step}, t={t}")
            samples_all[obs_index, sample_index] = x.detach().float().cpu().numpy()[0]
            del x, condition
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

posterior_mean = samples_all.mean(axis=1)
posterior_std = samples_all.std(axis=1, ddof=0)
samples_flat = samples_all.reshape(-1, 1, Nside, Nside, Nside)
samples_path = os.path.join(out_dir, f"sample{task_id}.npy")
mean_path = os.path.join(out_dir, f"posterior_mean{task_id}.npy")
std_path = os.path.join(out_dir, f"posterior_std{task_id}.npy")
meta_path = os.path.join(out_dir, f"posterior_meta{task_id}.json")
bundle_path = os.path.join(out_dir, f"posterior_bundle{task_id}.npz")
np.save(samples_path, samples_flat)
np.save(mean_path, posterior_mean)
np.save(std_path, posterior_std)
np.savez_compressed(bundle_path, samples=samples_all, posterior_mean=posterior_mean,
                    posterior_std=posterior_std, obs_ids=np.asarray(obs_ids, dtype=np.int32))
save_metadata(meta_path)

print("\nDone.")
print("samples_all shape    :", samples_all.shape)
print("samples_flat shape   :", samples_flat.shape)
print("posterior_mean shape :", posterior_mean.shape)
print("posterior_std shape  :", posterior_std.shape)
print("sample mean/std/min/max:", samples_flat.mean(), samples_flat.std(), samples_flat.min(), samples_flat.max())
print("Saved:")
for path in (samples_path, mean_path, std_path, bundle_path, meta_path):
    print(" ", path)
