#!/usr/bin/env python3
import os
import sys
import json
import contextlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np

# Use PyTorch's current allocator setting.  Do not overwrite a value supplied
# by the Slurm job environment.
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import torch
from tqdm import tqdm
from torch_geometric.data import Data
from torch_ema import ExponentialMovingAverage

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

from models.utils import get_config
from models.model import UNet3DModel
from models.halo_condition_gnn import HaloConditionEncoder

# Set HALOFM_DISABLE_CUDNN=1 in the sampling command if cuDNN 3-D convolutions
# become unstable during a long run.  This uses PyTorch's CUDA convolution path
# instead; it is slower but does not alter the checkpoint or sampling method.
if os.environ.get("HALOFM_DISABLE_CUDNN", "0") == "1":
    torch.backends.cudnn.enabled = False
    print("cuDNN disabled for stable sampling")


task_id = int(sys.argv[1])
graph_dir = str(sys.argv[2])
out_dir = str(sys.argv[3])
ckpt_path = str(sys.argv[4])
sampler = str(sys.argv[5]).lower() if len(sys.argv) > 5 else "euler"
steps = int(sys.argv[6]) if len(sys.argv) > 6 else 100
# Optional arguments let you sample one chosen validation simulation without
# editing the script: ... euler 50 1710 10
obs_selector = sys.argv[7] if len(sys.argv) > 7 else None
samples_per_obs_arg = int(sys.argv[8]) if len(sys.argv) > 8 else 10

assert sampler in ["euler", "heun"], "sampler must be 'euler' or 'heun'"

config_path = "./configs/gnn_massonly.json"
config = get_config(config_path)
with open(config_path) as handle:
    config_dict = json.load(handle)
Nside  = int(config.data.image_size)
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# Set HALOFM_DISABLE_AMP=1 to run the encoder and U-Net in FP32.
# This is a stability fallback for repeated 3-D inference on the A100.
USE_AMP = (
    DEVICE.type == "cuda"
    and os.environ.get("HALOFM_DISABLE_AMP", "0") != "1"
)


def autocast_context():
    if USE_AMP:
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()

os.makedirs(out_dir, exist_ok=True)
if steps <= 0:
    raise ValueError("steps must be positive")
for stem, ext in (("sample", "npy"), ("posterior_mean", "npy"),
                  ("posterior_std", "npy"), ("posterior_meta", "json"),
                  ("posterior_bundle", "npz")):
    path = os.path.join(out_dir, f"{stem}{task_id}.{ext}")
    if os.path.exists(path):
        raise FileExistsError(f"Output already exists: {path}; use another output directory")
if USE_AMP and not torch.cuda.is_bf16_supported():
    raise RuntimeError("BF16 unsupported; set HALOFM_DISABLE_AMP=1 for FP32")

n_gnn_layers = int(getattr(config.model, "n_gnn_layers", 0))
if n_gnn_layers != 2:
    raise ValueError(
        "Mass-only GNN requires config.model.n_gnn_layers=2."
    )


print("Checkpoint:", ckpt_path)
print("n_gnn_layers:", n_gnn_layers)
print("EMA: enabled for UNet")
print("Condition noise: disabled during sampling")
print(('Euler: t=(i+0.5)/steps; dt=1/steps' if sampler == "euler" else 'Heun: t0=max(i/steps,float32_eps), t1=(i+1)/steps; dt=1/steps'))
print("AMP:", "bfloat16" if USE_AMP else "disabled (FP32)")


# ----------------- Sampling settings -----------------
def parse_obs_selector(selector):
    if selector is None:
        return None

    selector = selector.strip()

    # Comma-separated IDs, e.g. 9631,5023,32671
    if "," in selector:
        return [int(item.strip()) for item in selector.split(",")]

    if ":" in selector:
        start_text, end_text = selector.split(":", 1)
        start_id, end_id = int(start_text), int(end_text)

        if end_id < start_id:
            raise ValueError("Range end must be >= range start")

        return list(range(start_id, end_id + 1))

    return [int(selector)]


selected_ids = parse_obs_selector(obs_selector)

if selected_ids is not None:
    obs_ids = selected_ids
    graph_files = [
        os.path.join(graph_dir, f"sim{sim_id:04d}.pt")
        for sim_id in obs_ids
    ]

elif "bsq" in graph_dir.lower() or "bsq" in out_dir.lower():
    obs_ids = [9631, 5023, 32671, 2201, 23885, 9972, 22112, 26982, 1148, 1382]

    if "manual_low_high_10" in graph_dir:
        graph_files = [os.path.join(graph_dir, f"sim{sim_id}.pt") for sim_id in obs_ids]
    else:
        graph_files = [os.path.join(graph_dir, f"sim{sim_id:04d}.pt") for sim_id in obs_ids]

elif "fiducial" in graph_dir.lower() or "fiducial" in out_dir.lower():
    obs_ids = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]

    if "processed/halo_graphs" in graph_dir:
        graph_files = [os.path.join(graph_dir, f"sim{sim_id}.pt") for sim_id in obs_ids]
    else:
        graph_files = [os.path.join(graph_dir, f"sim{sim_id:04d}.pt") for sim_id in obs_ids]

else:
    # Corrected 1900-simulation split: validation IDs are 1710--1899.
    obs_ids = list(range(1710, 1720))
    graph_files = [os.path.join(graph_dir, f"sim{sim_id}.pt") for sim_id in obs_ids]

if samples_per_obs_arg <= 0:
    raise ValueError("samples_per_obs must be a positive integer")

samples_per_obs = samples_per_obs_arg
sample_batch = 1

for f in graph_files:
    if not os.path.isfile(f):
        raise FileNotFoundError(f"Missing graph file: {f}")

print("Found", len(graph_files), "graph observations")


expected_c = int(config.data.num_input_channels)
cond_channels = expected_c - 1
if expected_c != 17 or int(config.data.num_output_channels) != 1:
    raise ValueError("Expected 17 U-Net input channels and one output channel")

if cond_channels <= 0:
    raise ValueError(
        f"config.data.num_input_channels must be >= 2, got {expected_c}"
    )


# ----------------- Infer node feature dimension -----------------
obj0 = torch.load(graph_files[0], map_location="cpu", weights_only=False)
if not isinstance(obj0, dict):
    raise TypeError(f"Expected dict in {graph_files[0]}, got {type(obj0)}")

for k in ["pos", "x_scalar", "edge_index"]:
    if k not in obj0:
        raise KeyError(f"Missing key '{k}' in {graph_files[0]}. keys={list(obj0.keys())}")

x_scalar0 = obj0["x_scalar"].to(torch.float32)
x0 = x_scalar0
if x0.ndim != 2 or x0.shape[1] != 1 or not torch.isfinite(x0).all():
    raise ValueError("Expected exactly one finite log-mass feature per halo")
node_in_dim = int(x0.shape[1])


# ----------------- Build models -----------------
model = UNet3DModel(config).to(DEVICE)

halo_encoder = HaloConditionEncoder(
    node_in_dim=node_in_dim,
    emb_dim=128,
    cond_channels=cond_channels,
    grid_size=Nside,
    use_sum=True,
    use_mean=False,
    use_logcount=True,
    # Must match training: edge attributes are [dx, dy, dz, r].
    edge_dim=4,
    edge_chunk=75000,
    use_layer_checkpoint=True,
    n_gnn_layers=n_gnn_layers,
).to(DEVICE)

ema = ExponentialMovingAverage(
    model.parameters(),
    decay=float(getattr(config.model, "ema_rate", 0.999)),
)


# ----------------- Load checkpoint -----------------
if not os.path.isfile(ckpt_path):
    raise FileNotFoundError(f"No checkpoint found at {ckpt_path}")

ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

if "model" not in ckpt:
    raise KeyError(f"Checkpoint missing key 'model'. Keys={list(ckpt.keys())}")

if "halo_encoder" not in ckpt:
    raise KeyError(f"Checkpoint missing key 'halo_encoder'. Keys={list(ckpt.keys())}")

if "ema" not in ckpt:
    raise KeyError(f"Checkpoint missing key 'ema'. Keys={list(ckpt.keys())}")

checkpoint_n_gnn_layers = int(ckpt.get("n_gnn_layers", n_gnn_layers))
if checkpoint_n_gnn_layers != n_gnn_layers:
    raise ValueError(
        "GNN-layer mismatch: checkpoint has "
        f"n_gnn_layers={checkpoint_n_gnn_layers}, but config has "
        f"n_gnn_layers={n_gnn_layers}. Use the same gnn_massonly.json used for training."
    )

if ckpt["halo_encoder"]["encoder.node_proj.0.weight"].shape[1] != 1:
    raise ValueError("Checkpoint is not a one-feature mass-only encoder")
if ckpt.get("node_features", "log10_mass_only") != "log10_mass_only":
    raise ValueError("Checkpoint feature metadata does not match mass-only input")
model.load_state_dict(ckpt["model"], strict=True)
halo_encoder.load_state_dict(ckpt["halo_encoder"], strict=True)
ema.load_state_dict(ckpt["ema"])

print(f"Loaded checkpoint epoch={ckpt.get('epoch', -1)}")

model.eval()
halo_encoder.eval()


def load_graph(graph_pt: str) -> Data:
    obj = torch.load(graph_pt, map_location="cpu", weights_only=False)

    if not isinstance(obj, dict):
        raise TypeError(f"Expected dict in {graph_pt}, got {type(obj)}")

    for k in ["pos", "x_scalar", "edge_index"]:
        if k not in obj:
            raise KeyError(f"Missing key '{k}' in {graph_pt}. keys={list(obj.keys())}")

    pos = obj["pos"].to(torch.float32)
    x_scalar = obj["x_scalar"].to(torch.float32)
    edge_index = obj["edge_index"].to(torch.long)


    edge_vec = obj.get("edge_vec", None)
    edge_len = obj.get("edge_len", None)

    edge_attr = None
    if edge_vec is not None and edge_len is not None:
        edge_attr = torch.cat(
            [edge_vec.to(torch.float32), edge_len.to(torch.float32)],
            dim=1,
        )
    else:
        edge_attr = obj.get("edge_attr", None)
        if edge_attr is not None:
            edge_attr = edge_attr.to(torch.float32)

    if edge_attr is None or edge_attr.ndim != 2 or edge_attr.shape[1] != 4:
        got = None if edge_attr is None else tuple(edge_attr.shape)
        raise RuntimeError(
            f"Graph {graph_pt} must provide exactly 4 edge attributes "
            f"[dx, dy, dz, r], but got {got}."
        )

    x = x_scalar
    if x.ndim != 2 or x.shape[1] != 1 or not torch.isfinite(x).all():
        raise ValueError("Expected exactly one finite log-mass feature per halo")
    if not torch.isfinite(pos).all() or not torch.isfinite(edge_attr).all():
        raise ValueError("Non-finite positions or edge attributes")

    graph = Data(
        pos=pos,
        x=x,
        edge_index=edge_index,
        edge_attr=edge_attr,
    ).to(DEVICE)

    return graph


@torch.no_grad()
def build_cond_grid(graph: Data, B: int):
    if not hasattr(graph, "batch") or graph.batch is None:
        graph.batch = torch.zeros(
            graph.pos.size(0),
            device=graph.pos.device,
            dtype=torch.long,
        )

    with autocast_context():
        cond = halo_encoder(graph)

    if cond.shape[1] != cond_channels:
        raise RuntimeError(
            f"cond_grid channels mismatch: got {cond.shape[1]}, expected {cond_channels}"
        )

    # IMPORTANT: no condition noise during sampling
    cond = cond.repeat(B, 1, 1, 1, 1).contiguous()
    return cond


@torch.no_grad()
def v_theta(x, t, cond):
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

    inp = torch.cat([x, cond], dim=1)

    if inp.shape[1] != expected_c:
        raise RuntimeError(
            f"UNet expects {expected_c} channels, got {inp.shape[1]}"
        )

    with autocast_context():
        return model(inp, t_vec)


@torch.no_grad()
def euler_step(x, t, dt, cond):
    return x + dt * v_theta(x, t, cond)


@torch.no_grad()
def heun_step(x, t0, t1, dt, cond):
    k1 = v_theta(x, t0, cond)
    x_pred = x + dt * k1
    k2 = v_theta(x_pred, t1, cond)
    return x + 0.5 * dt * (k1 + k2)


def save_metadata(path, obs_ids, sampler, steps, samples_per_obs, sample_batch, ckpt_path):
    meta = {
        "obs_ids": obs_ids,
        "node_features": "log10_mass_only",
        "positions": "stored redshift-space positions retained",
        "edge_attributes": ["dx", "dy", "dz", "r"],
        "use_sum": True,
        "use_mean": False,
        "use_logcount": True,
        "config_path": config_path,
        "config": config_dict,
        "checkpoint_epoch_zero_based": int(ckpt.get("epoch", -1)),
        "posterior_std_ddof": 0,
        "amp_dtype": "bfloat16" if USE_AMP else "float32",
        "sampler": sampler,
        "steps": steps,
        "samples_per_obs": samples_per_obs,
        "sample_batch": sample_batch,
        "checkpoint": ckpt_path,
        "image_size": Nside,
        "cond_channels": cond_channels,
        "expected_input_channels": expected_c,
        "n_gnn_layers": n_gnn_layers,
        "ema_used": True,
        "ema_scope": "UNet only, same as old sampling code",
        "condition_noise_used": False,
        "time_grid": ('Euler: t=(i+0.5)/steps; dt=1/steps' if sampler == "euler" else 'Heun: t0=max(i/steps,float32_eps), t1=(i+1)/steps; dt=1/steps'),
    }

    with open(path, "w") as f:
        json.dump(meta, f, indent=2)


# ----------------- Sampling loop -----------------
dt = 1.0 / float(steps)

print(f"Sampling: sampler={sampler}, steps={steps}")
print(f"Condition channels: {cond_channels} | total UNet input channels={expected_c}")
print(f"samples_per_obs={samples_per_obs}, sample_batch={sample_batch}")

n_obs = len(graph_files)

samples_all = np.zeros(
    (n_obs, samples_per_obs, 1, Nside, Nside, Nside),
    dtype=np.float32,
)

with torch.no_grad(), ema.average_parameters():
    for obs_idx, graph_pt in enumerate(tqdm(graph_files, desc="Observations")):
        graph = load_graph(graph_pt)

        print(f"\nLoaded graph: {os.path.basename(graph_pt)}")
        print("  sim_id:", obs_ids[obs_idx])
        print("  nodes:", graph.pos.shape[0], "features:", graph.x.shape[1])
        print("  edges:", graph.edge_index.shape[1])
        print("  edge_attr:", tuple(graph.edge_attr.shape))

        # The halo condition depends only on this observation, not on the
        # random IC sample. Build it once and reuse it for every posterior draw.
        # This avoids repeatedly invoking the large GNN/CIC aggregator.
        cond_grid_one = build_cond_grid(graph, B=1)
        generated = 0

        while generated < samples_per_obs:
            cur_batch = min(sample_batch, samples_per_obs - generated)

            cond_grid = (
                cond_grid_one
                if cur_batch == 1
                else cond_grid_one.repeat(cur_batch, 1, 1, 1, 1).contiguous()
            )

            x = torch.randn(
                (cur_batch, 1, Nside, Nside, Nside),
                device=DEVICE,
            )

            for i in tqdm(
                range(steps),
                leave=False,
                desc=f"ODE steps for sim {obs_ids[obs_idx]}",
            ):
                t = (i + 0.5) / float(steps)

                if sampler == "euler":
                    x = euler_step(x, t, dt, cond_grid)
                else:
                    t0 = max(i / float(steps), float(np.finfo(np.float32).eps))
                    t1 = (i + 1) / float(steps)
                    t = t0
                    x = heun_step(x, t0, t1, dt, cond_grid)

                if not torch.isfinite(x).all():
                    raise RuntimeError(
                        f"NaN/Inf detected during sampling at "
                        f"obs={obs_idx}, sim_id={obs_ids[obs_idx]}, step={i}, t={t}"
                    )

            x_np = x.detach().float().cpu().numpy()
            samples_all[obs_idx, generated:generated + cur_batch] = x_np
            generated += cur_batch

            del x, cond_grid, x_np

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        del cond_grid_one, graph

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


posterior_mean = samples_all.mean(axis=1)
posterior_std  = samples_all.std(axis=1, ddof=0)

samples_flat = samples_all.reshape(-1, 1, Nside, Nside, Nside)

samples_path = os.path.join(out_dir, f"sample{task_id}.npy")
mean_path    = os.path.join(out_dir, f"posterior_mean{task_id}.npy")
std_path     = os.path.join(out_dir, f"posterior_std{task_id}.npy")
meta_path    = os.path.join(out_dir, f"posterior_meta{task_id}.json")
bundle_path  = os.path.join(out_dir, f"posterior_bundle{task_id}.npz")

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
    ckpt_path=ckpt_path,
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
