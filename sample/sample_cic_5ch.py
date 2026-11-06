#!/usr/bin/env python3
"""Sample a trained five-channel CIC-CFM model.

Run from the HaloFM repository root.

Selector examples:
    1990
    1990:1999
    9631,5023,32671,2201,23885,9972,22112,26982,1148,1382
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch_ema import ExponentialMovingAverage
from tqdm import tqdm


# Allow execution as: python sample/sample_cic_5ch.py
SCRIPT_DIR = Path(__file__).resolve().parent
for root in (SCRIPT_DIR, SCRIPT_DIR.parent):
    if (root / "models").is_dir():
        sys.path.insert(0, str(root))
        break

# Locate the repository models when launched as a script.
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

from models.model import UNet3DModel
from models.utils import get_config


def parse_obs_selector(selector):
    """Parse a single ID, an inclusive range, or a comma-separated list."""
    selector = selector.strip()

    if "," in selector:
        ids = [
            int(item.strip())
            for item in selector.split(",")
            if item.strip()
        ]
    elif ":" in selector:
        start_text, end_text = selector.split(":", 1)
        start_id = int(start_text)
        end_id = int(end_text)

        if end_id < start_id:
            raise ValueError("Range end must be >= range start.")

        ids = list(range(start_id, end_id + 1))
    else:
        ids = [int(selector)]

    if not ids:
        raise ValueError("No simulation IDs provided.")
    if any(sim_id < 0 for sim_id in ids):
        raise ValueError("Simulation IDs must be non-negative.")
    if len(set(ids)) != len(ids):
        raise ValueError("Simulation IDs must not repeat.")

    return ids


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)

    # Same positional argument order as the previous sampling script.
    parser.add_argument("task_id", type=int)
    parser.add_argument("halo_dir")
    parser.add_argument("out_dir")
    parser.add_argument("checkpoint")
    parser.add_argument(
        "sampler",
        nargs="?",
        choices=["euler", "heun"],
        default="euler",
    )
    parser.add_argument("steps", nargs="?", type=int, default=100)
    parser.add_argument(
        "obs_selector",
        nargs="?",
        default="1990:1999",
    )
    parser.add_argument(
        "samples_per_observation",
        nargs="?",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--config",
        default="./configs/cic_5ch.json",
    )
    parser.add_argument(
        "--filename-pattern",
        default="halo_lh_5ch_{sim_id:04d}.npy",
    )
    parser.add_argument(
        "--amp-dtype",
        choices=["float16", "bfloat16", "float32"],
        default="float16",
        help="Default matches the supplied five-channel training config.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    if args.steps <= 0:
        parser.error("steps must be positive.")
    if args.samples_per_observation <= 0:
        parser.error("samples_per_observation must be positive.")
    if args.seed < 0:
        parser.error("--seed must be non-negative.")

    return args


def load_cic_grid(path, nside):
    """Read the already-preprocessed five-channel observation."""
    arr = np.load(path, allow_pickle=False)

    expected_shape = (5, nside, nside, nside)
    if arr.shape != expected_shape:
        raise ValueError(
            f"{path}: expected {expected_shape}, got {arr.shape}"
        )

    arr = np.ascontiguousarray(arr, dtype=np.float32)

    if not np.isfinite(arr).all():
        raise ValueError(f"NaN/Inf in observation: {path}")

    # Do not normalize, rescale, or add noise here.
    return arr


def main():
    args = parse_args()

    config = get_config(args.config)
    with open(args.config) as handle:
        config_dict = json.load(handle)

    nside = int(config.data.image_size)
    expected_channels = int(config.data.num_input_channels)

    if expected_channels != 6:
        raise ValueError(
            "Five-channel CIC sampling requires "
            "num_input_channels=6: one x_t channel + five CIC channels."
        )
    if int(config.data.num_output_channels) != 1:
        raise ValueError("Expected one output velocity-field channel.")

    device = torch.device(
        "cuda:0" if torch.cuda.is_available() else "cpu"
    )

    amp_enabled = (
        device.type == "cuda"
        and args.amp_dtype != "float32"
    )
    amp_dtype = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[args.amp_dtype]

    if (
        amp_enabled
        and args.amp_dtype == "bfloat16"
        and not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError(
            "This GPU does not support bfloat16. "
            "Use --amp-dtype float16 or float32."
        )

    obs_ids = parse_obs_selector(args.obs_selector)
    halo_dir = Path(args.halo_dir)
    out_dir = Path(args.out_dir)
    checkpoint_path = Path(args.checkpoint)

    halo_files = [
        halo_dir / args.filename_pattern.format(sim_id=sim_id)
        for sim_id in obs_ids
    ]

    for path in halo_files:
        if not path.is_file():
            raise FileNotFoundError(f"Missing CIC grid: {path}")

    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    out_dir.mkdir(parents=True, exist_ok=True)

    output_paths = {
        "samples": out_dir / f"sample{args.task_id}.npy",
        "mean": out_dir / f"posterior_mean{args.task_id}.npy",
        "std": out_dir / f"posterior_std{args.task_id}.npy",
        "metadata": out_dir / f"posterior_meta{args.task_id}.json",
        "bundle": out_dir / f"posterior_bundle{args.task_id}.npz",
    }

    # Avoid accidentally overwriting a completed sampling run.
    for path in output_paths.values():
        if path.exists():
            raise FileExistsError(
                f"Output already exists: {path}. "
                "Use another output directory or task_id."
            )

    model = UNet3DModel(config).to(device)
    ema = ExponentialMovingAverage(
        model.parameters(),
        decay=float(getattr(config.model, "ema_rate", 0.999)),
    )

    # Load onto CPU to avoid placing optimizer state on the GPU.
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    for key in ("model", "ema"):
        if key not in checkpoint:
            raise KeyError(
                f"Checkpoint missing '{key}'. "
                f"Available keys: {list(checkpoint.keys())}"
            )

    if checkpoint.get("condition_channels", 5) != 5:
        raise ValueError("Checkpoint is not a five-channel CIC model.")

    model.load_state_dict(checkpoint["model"], strict=True)
    ema.load_state_dict(checkpoint["ema"])
    checkpoint_epoch = int(checkpoint.get("epoch", -1))
    del checkpoint

    model.eval()
    dt = 1.0 / args.steps

    print("Checkpoint:", checkpoint_path)
    print("Checkpoint epoch (zero-based):", checkpoint_epoch)
    print("Device:", device)
    print("Condition channels: 5 | U-Net input channels: 6")
    print("Observation normalization: unchanged from saved grids")
    print("Conditioning noise: disabled")
    print("EMA: enabled")
    print("Sampler:", args.sampler)
    print("Integration steps:", args.steps)
    print("Samples per observation:", args.samples_per_observation)
    print("Observation IDs:", obs_ids)
    print("AMP:", args.amp_dtype if amp_enabled else "disabled")

    @torch.no_grad()
    def velocity(x, t, condition):
        time_tensor = torch.full(
            (x.shape[0],),
            float(t),
            device=device,
            dtype=torch.float32,
        )

        model_input = torch.cat([x, condition], dim=1)

        if model_input.shape[1] != expected_channels:
            raise RuntimeError(
                f"Expected {expected_channels} input channels, "
                f"got {model_input.shape[1]}"
            )

        # CPU runs use FP32.
        if amp_enabled:
            with torch.amp.autocast(
                "cuda",
                dtype=amp_dtype,
            ):
                prediction = model(model_input, time_tensor)
        else:
            prediction = model(model_input, time_tensor)

        # Accumulate ODE updates in FP32.
        return prediction.float()

    samples_all = np.empty(
        (
            len(obs_ids),
            args.samples_per_observation,
            1,
            nside,
            nside,
            nside,
        ),
        dtype=np.float32,
    )

    with torch.no_grad(), ema.average_parameters():
        for obs_index, (sim_id, halo_path) in enumerate(
            tqdm(
                list(zip(obs_ids, halo_files)),
                desc="Observations",
            )
        ):
            cic = load_cic_grid(halo_path, nside)

            # Compute/copy the fixed condition once per observation.
            condition = (
                torch.from_numpy(cic)
                .unsqueeze(0)
                .to(device)
                .contiguous()
            )

            print(f"\nLoaded sim {sim_id}: {halo_path}")
            for channel in range(5):
                print(
                    f"  channel {channel}: "
                    f"mean={cic[channel].mean():.6g}, "
                    f"std={cic[channel].std():.6g}"
                )

            # Independent, reproducible noise for each simulation.
            # Keeping ID selection/order different does not change its seed.
            simulation_seed = args.seed + sim_id
            generator = torch.Generator(device=device)
            generator.manual_seed(simulation_seed)

            for sample_index in tqdm(
                range(args.samples_per_observation),
                desc=f"Samples for sim {sim_id}",
                leave=False,
            ):
                x = torch.randn(
                    (1, 1, nside, nside, nside),
                    device=device,
                    dtype=torch.float32,
                    generator=generator,
                )

                for step in range(args.steps):
                    if args.sampler == "euler":
                        # Preserve the previous Euler midpoint-time convention.
                        t = (step + 0.5) / args.steps
                        x = x + dt * velocity(x, t, condition)

                    else:
                        # Standard Heun stages at interval endpoints.
                        # Avoid log(0) in the first time embedding.
                        t0 = max(
                            step / args.steps,
                            float(np.finfo(np.float32).eps),
                        )
                        t1 = (step + 1) / args.steps

                        k1 = velocity(x, t0, condition)
                        x_predict = x + dt * k1
                        k2 = velocity(x_predict, t1, condition)

                        x = x + 0.5 * dt * (k1 + k2)

                    if not torch.isfinite(x).all():
                        raise RuntimeError(
                            f"NaN/Inf: sim={sim_id}, "
                            f"sample={sample_index}, step={step}"
                        )

                samples_all[obs_index, sample_index] = (
                    x[0].float().cpu().numpy()
                )
                del x

            del condition

    posterior_mean = samples_all.mean(axis=1)
    posterior_std = samples_all.std(axis=1, ddof=0)

    # Observation-major order, same as the previous script:
    # all samples of obs 0, then all samples of obs 1, ...
    samples_flat = samples_all.reshape(
        -1, 1, nside, nside, nside
    )

    np.save(output_paths["samples"], samples_flat)
    np.save(output_paths["mean"], posterior_mean)
    np.save(output_paths["std"], posterior_std)

    np.savez_compressed(
        output_paths["bundle"],
        samples=samples_all,
        posterior_mean=posterior_mean,
        posterior_std=posterior_std,
        obs_ids=np.asarray(obs_ids, dtype=np.int32),
    )

    metadata = {
        "obs_ids": obs_ids,
        "halo_dir": str(halo_dir.resolve()),
        "halo_files": [str(path.resolve()) for path in halo_files],
        "filename_pattern": args.filename_pattern,
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_epoch_zero_based": checkpoint_epoch,
        "config_path": str(Path(args.config).resolve()),
        "config": config_dict,
        "sampler": args.sampler,
        "steps": args.steps,
        "samples_per_obs": args.samples_per_observation,
        "sample_batch": 1,
        "image_size": nside,
        "condition_channels": 5,
        "model_input_channels": 6,
        "ema_used": True,
        "condition_noise_used": False,
        "observation_transform": "none; saved channels used directly",
        "generated_field_units": "standardized IC field",
        "posterior_std_ddof": 0,
        "sample_order": "observation-major",
        "seed_base": args.seed,
        "seed_per_observation": {
            str(sim_id): args.seed + sim_id
            for sim_id in obs_ids
        },
        "amp_dtype": args.amp_dtype if amp_enabled else "float32",
        "time_grid": (
            "Euler: t=(i+0.5)/steps"
            if args.sampler == "euler"
            else "Heun endpoint stages; first t=0 replaced by float32 epsilon"
        ),
    }

    with open(output_paths["metadata"], "w") as handle:
        json.dump(metadata, handle, indent=2)

    print("\nDone.")
    print("samples_all shape:", samples_all.shape)
    print("samples_flat shape:", samples_flat.shape)
    print("posterior_mean shape:", posterior_mean.shape)
    print("posterior_std shape:", posterior_std.shape)
    print(
        "Sample mean/std/min/max:",
        float(samples_flat.mean()),
        float(samples_flat.std()),
        float(samples_flat.min()),
        float(samples_flat.max()),
    )
    print("Saved:")
    for path in output_paths.values():
        print(" ", path)


if __name__ == "__main__":
    main()