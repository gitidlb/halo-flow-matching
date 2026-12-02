#!/usr/bin/env python3
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch_ema import ExponentialMovingAverage
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.model import UNet3DModel
from models.utils import get_config


class CICConditionEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Conv3d(5, 16, kernel_size=1)

    def forward(self, x):
        return self.proj(x)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--halo-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--sim-id", type=int, default=1999)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--n-samples", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.steps <= 0 or args.n_samples <= 0 or args.seed < 0:
        parser.error("steps and n-samples must be positive; seed non-negative.")
    if not torch.cuda.is_available():
        raise RuntimeError("Run this sampler inside a GPU allocation.")

    device = torch.device("cuda:0")
    os.environ["HALOFM_CONFIG"] = str(Path(args.config).resolve())
    config = get_config(args.config)

    assert int(config.data.num_input_channels) == 17
    assert int(config.data.num_output_channels) == 1
    nside = int(config.data.image_size)

    halo_path = Path(args.halo_dir) / f"halo_lh_5ch_{args.sim_id:04d}.npy"
    raw = np.load(halo_path).astype(np.float32)
    assert raw.shape == (5, nside, nside, nside), raw.shape
    assert np.isfinite(raw).all(), "Non-finite CIC input."

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    names = (
        "sample0.npy", "posterior_mean0.npy", "posterior_std0.npy",
        "posterior_bundle0.npz", "posterior_meta0.json",
    )
    if any((out / name).exists() for name in names):
        raise FileExistsError("Output files already exist; choose a new out-dir.")

    checkpoint = torch.load(
        args.checkpoint, map_location="cpu", weights_only=False
    )
    assert checkpoint["condition_channels"] == 16
    assert checkpoint["raw_condition_channels"] == 5
    assert checkpoint["conditioning_noise_location"] == "after_projection"

    model = UNet3DModel(config).to(device)
    encoder = CICConditionEncoder().to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    encoder.load_state_dict(checkpoint["cic_encoder"], strict=True)

    ema = ExponentialMovingAverage(
        list(model.parameters()) + list(encoder.parameters()),
        decay=float(config.model.ema_rate),
    )
    ema.load_state_dict(checkpoint["ema"])
    stored_epoch = int(checkpoint["epoch"])
    del checkpoint

    model.eval()
    encoder.eval()

    raw = torch.from_numpy(raw).unsqueeze(0).to(device)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    dt = 1.0 / args.steps
    samples = np.empty(
        (1, args.n_samples, 1, nside, nside, nside),
        dtype=np.float32,
    )

    print("Checkpoint:", args.checkpoint)
    print("Displayed epoch:", stored_epoch + 1)
    print("Simulation:", args.sim_id)
    print("EMA: U-Net and projector")
    print("Conditioning noise: disabled")
    print("Euler steps:", args.steps)

    with torch.no_grad(), ema.average_parameters():
        with torch.amp.autocast("cuda", dtype=torch.float16):
            condition = encoder(raw)

        assert condition.shape == (1, 16, nside, nside, nside)
        assert torch.isfinite(condition).all()

        for draw in tqdm(range(args.n_samples), desc="Samples"):
            x = torch.randn(
                (1, 1, nside, nside, nside),
                device=device,
                generator=generator,
            )
            for step in range(args.steps):
                t = (step + 0.5) / args.steps
                t_vec = torch.full(
                    (1,), t, device=device, dtype=torch.float32
                )
                inputs = torch.cat([x, condition], dim=1)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    velocity = model(inputs, t_vec)
                x = x + dt * velocity
                if not torch.isfinite(x).all():
                    raise RuntimeError(
                        f"NaN/Inf: draw={draw}, step={step}, t={t}"
                    )
            samples[0, draw] = x[0].float().cpu().numpy()

    mean = samples.mean(axis=1)
    std = samples.std(axis=1, ddof=0)
    np.save(out / "sample0.npy", samples.reshape(-1, 1, nside, nside, nside))
    np.save(out / "posterior_mean0.npy", mean)
    np.save(out / "posterior_std0.npy", std)
    np.savez_compressed(
        out / "posterior_bundle0.npz",
        samples=samples,
        posterior_mean=mean,
        posterior_std=std,
        obs_ids=np.array([args.sim_id], dtype=np.int32),
    )

    metadata = dict(
        obs_ids=[args.sim_id],
        checkpoint=str(Path(args.checkpoint).resolve()),
        checkpoint_epoch_index=stored_epoch,
        config=str(Path(args.config).resolve()),
        halo_file=str(halo_path.resolve()),
        sampler="euler",
        steps=args.steps,
        samples_per_obs=args.n_samples,
        sample_batch=1,
        seed=args.seed,
        image_size=nside,
        raw_condition_channels=5,
        encoded_condition_channels=16,
        model_input_channels=17,
        ema_used=True,
        ema_scope="U-Net and CIC projector",
        condition_noise_used=False,
        training_conditioning_noise_location="after_projection",
        time_grid="t=(i+0.5)/steps",
        amp_dtype="float16",
    )
    (out / "posterior_meta0.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    print("Saved:", out.resolve())
    print("Samples shape:", samples.shape)


if __name__ == "__main__":
    main()
