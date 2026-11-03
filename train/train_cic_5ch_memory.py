#!/usr/bin/env python3
"""Train direct five-channel CIC-CFM with DDP, EMA, W&B, and resumable checkpoints.

Run from the HaloFM repository root with torchrun. Observation files must already
contain [count overdensity, mass overdensity, vx/vscale, vy/vscale, vz/vscale].
Only the target IC field is standardized here; observation channels are unchanged.
"""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
import random
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch_ema import ExponentialMovingAverage
from tqdm import tqdm

# Support both train/train_cic_5ch.py and a script placed at the repository root.
_script_dir = Path(__file__).resolve().parent
for _root in (_script_dir, _script_dir.parent):
    if (_root / "models").is_dir():
        sys.path.insert(0, str(_root))
        break
from models.model import UNet3DModel
from models.utils import get_config


class CICICDataset(Dataset):
    def __init__(self, halo_dir, target_path, sim_ids, grid_size=128,
                 target_offset=0, filename_pattern="halo_lh_5ch_{sim_id:04d}.npy"):
        self.halo_dir = Path(halo_dir)
        self.target_path = str(target_path)
        self.sim_ids = list(sim_ids)
        self.grid_size = int(grid_size)
        self.target_offset = int(target_offset)
        self.filename_pattern = filename_pattern
        self._targets = None
        targets = np.load(self.target_path, mmap_mode="r", allow_pickle=False)
        spatial = (self.grid_size,) * 3
        if targets.shape[1:] not in (spatial, (1,) + spatial):
            raise ValueError(f"Unexpected IC array shape: {targets.shape}")
        for sim_id in self.sim_ids:
            path = self.halo_dir / self.filename_pattern.format(sim_id=sim_id)
            if not path.is_file():
                raise FileNotFoundError(f"Missing observation: {path}")
            index = sim_id - self.target_offset
            if index < 0 or index >= len(targets):
                raise IndexError(f"IC index {index} out of range for sim {sim_id}")
        del targets

    def __len__(self):
        return len(self.sim_ids)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_targets"] = None
        return state

    def __getitem__(self, index):
        sim_id = self.sim_ids[index]
        path = self.halo_dir / self.filename_pattern.format(sim_id=sim_id)
        observation = np.load(path, allow_pickle=False)
        expected = (5,) + (self.grid_size,) * 3
        if observation.shape != expected:
            raise ValueError(f"{path}: expected {expected}, got {observation.shape}")
        observation = np.array(observation, dtype=np.float32, copy=True, order="C")
        if self._targets is None:
            self._targets = np.load(self.target_path, mmap_mode="r", allow_pickle=False)
        target = np.array(self._targets[sim_id - self.target_offset],
                          dtype=np.float32, copy=True, order="C")
        if target.ndim == 3:
            target = target[None, ...]
        if not np.isfinite(observation).all() or not np.isfinite(target).all():
            raise ValueError(f"Non-finite data in sim {sim_id}")
        # Same per-realization target normalization as the supplied 1ch script.
        target = (target - target.mean()) / (target.std() + 1e-6)
        return torch.from_numpy(observation), torch.from_numpy(target)


def atomic_save(payload, path):
    tmp = str(path) + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)


def save_plot(history, path):
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot([h["epoch"] for h in history], [h["train_loss"] for h in history], label="Train")
    ax.plot([h["epoch"] for h in history], [h["val_loss"] for h in history], label="Validation")
    ax.set(xlabel="Epoch", ylabel="CFM loss", title="CIC-CFM 5ch Training and Validation Loss")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def run_epoch(loader, model, optimizer, ema, scaler, device, epoch,
              train, noise_sigma, grad_clip, amp_dtype, is_main):
    model.train(train)
    loader.sampler.set_epoch(epoch)
    totals = torch.zeros(2, device=device, dtype=torch.float64)
    progress = tqdm(loader, desc=f"{'Train' if train else 'Val'} {epoch + 1}",
                    disable=not is_main)
    with torch.set_grad_enabled(train):
        for observation, target in progress:
            observation = observation.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            if train and noise_sigma > 0:
                observation = observation + noise_sigma * torch.randn_like(observation)
            batch = target.shape[0]
            # Keep log(time) finite. Matches the original uniform sampling except t=0.
            t = torch.rand(batch, device=device).clamp_min(torch.finfo(torch.float32).eps)
            t_grid = t[:, None, None, None, None]
            x0 = torch.randn_like(target)
            xt = (1.0 - t_grid) * x0 + t_grid * target
            velocity_target = target - x0
            inputs = torch.cat([xt, observation], dim=1)
            if inputs.shape[1] != 6:
                raise RuntimeError(f"Expected 6 U-Net input channels, got {inputs.shape[1]}")
            if train:
                optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                prediction = model(inputs, t)
                loss = (prediction.float() - velocity_target).square().mean()
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch + 1}")
            if train:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                # Do not update EMA when FP16 scaling skips an optimizer step.
                if scaler.get_scale() >= old_scale:
                    ema.update()
            totals[0] += loss.detach().double() * batch
            totals[1] += batch
            if is_main:
                progress.set_postfix(loss=f"{loss.item():.4e}")
    dist.all_reduce(totals, op=dist.ReduceOp.SUM)
    return (totals[0] / totals[1]).item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="./configs/cic_5ch.json")
    parser.add_argument("--resume", default=None,
                        help="A five-channel checkpoint path, or 'latest'.")
    parser.add_argument("--wandb-project", default=os.environ.get("WANDB_PROJECT", "HaloFM-Reconstruction"))
    parser.add_argument("--wandb-entity", default=os.environ.get("WANDB_ENTITY"))
    parser.add_argument("--wandb-run-name", default=None)
    parser.add_argument("--wandb-mode", choices=["online", "offline", "disabled"],
                        default=os.environ.get("WANDB_MODE", "online"))
    parser.add_argument("--memory-only", action="store_true",
                        help="Run measured epochs without saving checkpoints or modifying training logs.")
    parser.add_argument("--measure-epochs", type=int, default=1,
                        help="Number of epochs for --memory-only, even after a completed checkpoint.")
    parser.add_argument("--memory-out-dir", default=None,
                        help="Directory for timestamped memory CSV, JSONL, and text reports.")
    args = parser.parse_args()
    if args.measure_epochs < 1:
        parser.error("--measure-epochs must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required. Launch with torchrun on an allocated GPU node.")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", init_method="env://")
    device = torch.device(f"cuda:{local_rank}")
    rank, world_size = dist.get_rank(), dist.get_world_size()
    is_main = rank == 0
    wandb_run = None
    try:
        config = get_config(args.config)
        with open(args.config) as handle:
            config_dict = json.load(handle)
        if int(config.data.num_input_channels) != 6:
            raise ValueError("Direct 5ch CIC requires num_input_channels=6 (xt + 5 conditions).")
        if int(config.data.num_output_channels) != 1:
            raise ValueError("The velocity field must have one output channel.")
        seed = int(config.seed) + rank
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = True
        amp_name = getattr(config.training, "amp_dtype", "float16")
        if amp_name not in ("float16", "bfloat16"):
            raise ValueError("amp_dtype must be float16 or bfloat16")
        amp_dtype = getattr(torch, amp_name)
        if amp_name == "bfloat16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("This GPU does not support bfloat16; use float16.")
        scaler = torch.amp.GradScaler("cuda", enabled=amp_name == "float16")
        workdir = Path(config.model.workdir)
        run_tag = "halo5ch_CIC_CFM_90%train_10%val_1900samples"
        checkpoint_dir = workdir / f"checkpoints_{run_tag}"
        if is_main:
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
        dist.barrier()
        resume_path = None
        if args.resume:
            resume_path = checkpoint_dir / "checkpoint_latest.pth" if args.resume == "latest" else Path(args.resume)
            if not resume_path.is_file():
                raise FileNotFoundError(resume_path)

        base = Path(config.data.path)
        def resolve(value):
            path = Path(value)
            return path if path.is_absolute() else base / path
        halo_dir = resolve(config.data.halo_dir)
        target_path = resolve(config.data.target_file)
        train_start = int(config.data.train_start)
        val_start = int(config.data.val_start)
        val_end = int(config.data.val_end)
        if not train_start < val_start < val_end:
            raise ValueError("Require train_start < val_start < val_end (exclusive ends).")
        dataset_kwargs = dict(halo_dir=halo_dir, target_path=target_path,
                              grid_size=int(config.data.image_size),
                              target_offset=int(getattr(config.data, "target_offset", 0)),
                              filename_pattern=config.data.halo_filename_pattern)
        train_dataset = CICICDataset(sim_ids=range(train_start, val_start), **dataset_kwargs)
        val_dataset = CICICDataset(sim_ids=range(val_start, val_end), **dataset_kwargs)
        train_sampler = DistributedSampler(train_dataset, shuffle=True, drop_last=True,
                                           seed=int(config.seed))
        # Retain the original validation sampler; it pads when len(val) % GPUs != 0.
        val_sampler = DistributedSampler(val_dataset, shuffle=False, drop_last=False)
        workers = int(getattr(config.training, "num_workers", 0))
        loader_kwargs = dict(batch_size=int(config.training.batch_size),
                             num_workers=workers, pin_memory=True)
        if workers > 0:
            loader_kwargs.update(persistent_workers=True, prefetch_factor=1,
                                 multiprocessing_context="spawn")
        train_loader = DataLoader(train_dataset, sampler=train_sampler, **loader_kwargs)
        val_loader = DataLoader(val_dataset, sampler=val_sampler, **loader_kwargs)
        model = DDP(UNet3DModel(config).to(device), device_ids=[local_rank],
                    find_unused_parameters=False)
        optimizer = torch.optim.Adam(model.parameters(), lr=float(config.optim.lr),
                                     betas=(float(config.optim.beta1), 0.999),
                                     eps=float(config.optim.eps),
                                     weight_decay=float(config.optim.weight_decay))
        ema = ExponentialMovingAverage(model.module.parameters(), decay=float(config.model.ema_rate))
        history, best_val, start_epoch = [], float("inf"), 0
        saved_wandb_id = None
        if resume_path:
            checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False)
            if checkpoint.get("condition_channels", 5) != 5:
                raise ValueError("Resume requires a five-channel checkpoint.")
            model.module.load_state_dict(checkpoint["model"], strict=True)
            optimizer.load_state_dict(checkpoint["optimizer"])
            ema.load_state_dict(checkpoint["ema"])
            if "scaler" in checkpoint:
                scaler.load_state_dict(checkpoint["scaler"])
            history = checkpoint.get("history", [])
            best_val = float(checkpoint.get("best_val", checkpoint.get("val_loss", float("inf"))))
            start_epoch = int(checkpoint["epoch"]) + 1
            saved_wandb_id = checkpoint.get("wandb_run_id")
            del checkpoint
        if is_main:
            if not args.memory_only and not resume_path:
                with open(workdir / f"stdout_{run_tag}.txt", "w") as handle:
                    handle.write("Epoch,TrainLoss,ValLoss\n")
            if not args.memory_only:
                with open(workdir / "config_used.json", "w") as handle:
                    json.dump(config_dict, handle, indent=2)
            print(f"Training observations: {len(train_dataset)}; validation: {len(val_dataset)}")
            print(f"Halo files: {halo_dir}\nIC array: {target_path}")
            print(f"GPUs: {world_size}; batch/GPU: {config.training.batch_size}; "
                  f"global batch: {world_size * int(config.training.batch_size)}")
            print(f"Input channels: 6; condition channels: 5; AMP: {amp_name}")
            print(f"Checkpoints: {checkpoint_dir}; starting epoch: {start_epoch + 1}")
            if len(val_dataset) % world_size:
                print("Note: validation sampler pads with repeated observations across ranks.")
            if args.wandb_mode != "disabled" and not args.memory_only:
                import wandb
                wandb_run = wandb.init(project=args.wandb_project, entity=args.wandb_entity,
                                       name=args.wandb_run_name or run_tag,
                                       id=saved_wandb_id,
                                       resume="allow" if saved_wandb_id else None,
                                       mode=args.wandb_mode,
                                       config={**config_dict, "run_tag": run_tag,
                                               "batch_size_per_gpu": int(config.training.batch_size),
                                               "world_size": world_size,
                                               "effective_batch_size": world_size * int(config.training.batch_size),
                                               "resume_checkpoint": str(resume_path) if resume_path else None})
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") if is_main else None
        stamp_list = [stamp]
        dist.broadcast_object_list(stamp_list, src=0)
        report_dir = Path(args.memory_out_dir) if args.memory_out_dir else workdir / "memory_reports"
        report_base = report_dir / ("CIC_5ch_" + stamp_list[0])
        if is_main:
            report_dir.mkdir(parents=True, exist_ok=True)
            print(f"Memory report files: {report_base}.csv / .jsonl / .txt", flush=True)
            if args.memory_only:
                print("Measurement-only mode: optimizer updates run in memory; no checkpoints or training logs are written.", flush=True)
        dist.barrier()
        end_epoch = start_epoch + args.measure_epochs if args.memory_only else int(config.training.n_epochs)
        for epoch in range(start_epoch, end_epoch):
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            epoch_start = time.perf_counter()
            common = dict(model=model, optimizer=optimizer, ema=ema, scaler=scaler,
                          device=device, epoch=epoch,
                          noise_sigma=float(getattr(config.data, "noise_sigma", 0.0)),
                          grad_clip=float(config.optim.grad_clip), amp_dtype=amp_dtype,
                          is_main=is_main)
            train_loss = run_epoch(train_loader, train=True, **common)
            torch.cuda.synchronize(device)
            train_peak = torch.cuda.max_memory_allocated(device)
            train_reserved = torch.cuda.max_memory_reserved(device)
            torch.cuda.reset_peak_memory_stats(device)
            val_loss = run_epoch(val_loader, train=False, **common)
            torch.cuda.synchronize(device)
            epoch_seconds = time.perf_counter() - epoch_start
            val_peak = torch.cuda.max_memory_allocated(device)
            val_reserved = torch.cuda.max_memory_reserved(device)
            local_stats = torch.tensor([train_peak, val_peak, train_reserved, val_reserved],
                                       dtype=torch.float64, device=device)
            gathered = [torch.empty_like(local_stats) for _ in range(world_size)]
            dist.all_gather(gathered, local_stats)
            times = torch.tensor(epoch_seconds, dtype=torch.float64, device=device)
            dist.all_reduce(times, op=dist.ReduceOp.MAX)
            if is_main:
                per_rank = [v.cpu().tolist() for v in gathered]
                record = {
                    "model": "CIC-CFM-5ch", "epoch": epoch + 1,
                    "world_size": world_size,
                    "batch_per_gpu": int(config.training.batch_size),
                    "global_batch": world_size * int(config.training.batch_size),
                    "grid_size": int(config.data.image_size), "amp_dtype": amp_name,
                    "gpu_name": torch.cuda.get_device_name(device),
                    "train_observations": len(train_dataset), "val_observations": len(val_dataset),
                    "train_val_seconds_max_rank": times.item(),
                    "train_peak_allocated_gib_max_rank": max(v[0] for v in per_rank) / 1024**3,
                    "val_peak_allocated_gib_max_rank": max(v[1] for v in per_rank) / 1024**3,
                    "train_val_peak_allocated_gib_max_rank": max(max(v[:2]) for v in per_rank) / 1024**3,
                    "train_val_peak_reserved_gib_max_rank": max(max(v[2:]) for v in per_rank) / 1024**3,
                    "resume_checkpoint": str(resume_path) if resume_path else None,
                    "config_path": str(Path(args.config).resolve()),
                    "measurement_only": args.memory_only,
                }
                with open(str(report_base) + ".csv", "a", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(record))
                    if handle.tell() == 0:
                        writer.writeheader()
                    writer.writerow(record)
                with open(str(report_base) + ".jsonl", "a") as handle:
                    json.dump({**record, "per_rank_bytes_train_val_allocated_reserved": per_rank,
                               "config": config_dict,
                               "scope": "Train+validation, includes model/EMA/optimizer tensors; excludes checkpoint serialization. Reserved memory includes allocator cache."}, handle)
                    handle.write("\n")
                message = (
                    f"Epoch {epoch + 1} | CIC-CFM-5ch | {world_size} GPUs | "
                    f"batch/GPU={config.training.batch_size} | AMP={amp_name}\n"
                    f"  Peak allocated per GPU (maximum across ranks): "
                    f"train={record['train_peak_allocated_gib_max_rank']:.3f} GiB; "
                    f"validation={record['val_peak_allocated_gib_max_rank']:.3f} GiB; "
                    f"combined={record['train_val_peak_allocated_gib_max_rank']:.3f} GiB\n"
                    f"  Peak reserved per GPU: {record['train_val_peak_reserved_gib_max_rank']:.3f} GiB\n"
                    f"  Train+validation time (slowest rank): {times.item():.2f} s\n"
                )
                print(message, flush=True)
                with open(str(report_base) + ".txt", "a") as handle:
                    handle.write(message + "\n")
                if wandb_run:
                    wandb_run.log({"memory/" + key: value for key, value in record.items()
                                   if "gib" in key})
            if args.memory_only:
                dist.barrier()
                continue
            if is_main:
                print(f"Epoch {epoch + 1}: train={train_loss:.6f} val={val_loss:.6f} "
                      f"train+val time={epoch_seconds / 60:.2f} min", flush=True)
                with open(workdir / f"stdout_{run_tag}.txt", "a") as handle:
                    handle.write(f"{epoch + 1},{train_loss:.8f},{val_loss:.8f}\n")
                history.append(dict(epoch=epoch + 1, train_loss=train_loss,
                                    val_loss=val_loss, epoch_seconds=epoch_seconds))
                np.save(workdir / f"loss_history_{run_tag}.npy", history, allow_pickle=True)
                save_plot(history, workdir / f"loss_curve_{run_tag}.png")
                is_best = val_loss < best_val
                if is_best:
                    best_val = val_loss
                payload = dict(model=model.module.state_dict(), optimizer=optimizer.state_dict(),
                               ema=ema.state_dict(), scaler=scaler.state_dict(), epoch=epoch,
                               train_loss=train_loss, val_loss=val_loss, best_val=best_val,
                               history=history, wandb_run_id=wandb_run.id if wandb_run else saved_wandb_id,
                               run_tag=run_tag, condition_channels=5, config=config_dict,
                               world_size=world_size)
                atomic_save(payload, checkpoint_dir / "checkpoint_latest.pth")
                if is_best:
                    atomic_save(payload, checkpoint_dir / "checkpoint_best.pth")
                    print(f"New best checkpoint: epoch {epoch + 1}", flush=True)
                if (epoch + 1) % 10 == 0:
                    atomic_save(payload, checkpoint_dir / f"checkpoint_{epoch + 1}.pth")
                if wandb_run:
                    wandb_run.log({"epoch": epoch + 1, "loss/train": train_loss,
                                   "loss/validation": val_loss, "loss/best_validation": best_val,
                                   "time/epoch_seconds": epoch_seconds,
                                   "time/epoch_minutes": epoch_seconds / 60,
                                   "learning_rate": optimizer.param_groups[0]["lr"]}, step=epoch + 1)
            dist.barrier()
    finally:
        if wandb_run is not None:
            wandb_run.finish()
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
