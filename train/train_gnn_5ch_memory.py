#!/usr/bin/env python3
import os
import argparse
import time
import csv
import json
from datetime import datetime, timezone

MODEL_LABEL = "GNN-CFM-5ch"
AMP_DTYPE = None

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import logging
import numpy as np
import matplotlib.pyplot as plt
import torch
from tqdm import tqdm
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch_ema import ExponentialMovingAverage
import torch.amp
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader as PyGDataLoader

from models.utils import get_config
from models.model import UNet3DModel
from models.halo_condition_gnn import HaloConditionEncoder

torch.backends.cudnn.benchmark = True


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train an GNN-conditioned CFM model on mass-velocity halo graphs."
    )
    parser.add_argument(
        "--resume",
        default=None,
        help="Checkpoint to resume. Use 'latest' to resume checkpoint_latest.pth.",
    )
    parser.add_argument(
        "--config",
        default="./configs/gnn.json",
        help="Path to the GNN configuration JSON file.",
    )
    parser.add_argument(
        "--run-tag",
        default="gnn_5feature",
        help="Unique name used for GNN checkpoints, logs, and the default W&B run name.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help="Per-GPU batch size. Start with 1 for the message-passing model.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=8,
        help="DataLoader workers per GPU process.",
    )
    parser.add_argument(
        "--wandb-project",
        default=os.environ.get("WANDB_PROJECT", "HaloFM-Reconstruction"),
    )
    parser.add_argument("--wandb-entity", default=os.environ.get("WANDB_ENTITY"))
    parser.add_argument("--wandb-run-name", default=None)
    parser.add_argument(
        "--wandb-mode",
        choices=("online", "offline", "disabled"),
        default=os.environ.get("WANDB_MODE", "online"),
    )
    parser.add_argument("--memory-only", action="store_true", required=True)
    parser.add_argument("--measure-epochs", type=int, default=1)
    parser.add_argument("--memory-out-dir", required=True)
    parser.add_argument("--amp-dtype", choices=["bfloat16", "float16"], default="bfloat16")
    parser.add_argument("--val-batch-size", type=int, default=None)
    return parser.parse_args()


def setup_ddp():
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl", init_method="env://")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    return local_rank


def cleanup_ddp():
    if dist.is_initialized():
        dist.destroy_process_group()


def ddp_mean(value, device):
    t = torch.tensor([value], device=device, dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    t /= dist.get_world_size()
    return float(t.item())


def save_loss_plot(history, out_path):
    if len(history) == 0:
        return

    epochs = [h["epoch"] for h in history]
    train_losses = [h["train_loss"] for h in history]
    val_losses = [h["val_loss"] for h in history]

    plt.figure(figsize=(8, 6))
    plt.plot(epochs, train_losses, label="Train Loss")
    plt.plot(epochs, val_losses, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def atomic_torch_save(payload, path):
    """Avoid leaving a corrupt checkpoint if the job ends while saving."""
    tmp_path = f"{path}.tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def resolve_resume_path(resume_arg, checkpoint_dir):
    if resume_arg is None:
        return None
    if resume_arg == "latest":
        resume_arg = os.path.join(checkpoint_dir, "checkpoint_latest.pth")
    if not os.path.isfile(resume_arg):
        raise FileNotFoundError(f"Resume checkpoint not found: {resume_arg}")
    return resume_arg


class HaloGraphICDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        graphs_dir: str,
        z127_memmap,
        sim_ids,
        sim_start_offset: int = 0,
        per_sample_norm: bool = True,
    ):
        self.graphs_dir = graphs_dir
        self.z127 = z127_memmap
        self.sim_ids = list(sim_ids)
        self.sim_start_offset = int(sim_start_offset)
        self.per_sample_norm = bool(per_sample_norm)

    def __len__(self):
        return len(self.sim_ids)

    def __getitem__(self, idx):
        sim_id = int(self.sim_ids[idx])
        gpath = os.path.join(self.graphs_dir, f"sim{sim_id:04d}.pt")
        obj = torch.load(gpath, map_location="cpu", weights_only=False)

        pos = obj["pos"].to(torch.float32)
        x_scalar = obj["x_scalar"].to(torch.float32)
        edge_index = obj["edge_index"].to(torch.long)

        x_vector = obj.get("x_vector", None)
        if x_vector is not None:
            x = torch.cat([x_scalar, x_vector.to(torch.float32)], dim=1)
        else:
            x = x_scalar

        edge_vec = obj.get("edge_vec", None)
        edge_len = obj.get("edge_len", None)

        if edge_vec is not None and edge_len is not None:
            edge_attr = torch.cat(
                [edge_vec.to(torch.float32), edge_len.to(torch.float32)],
                dim=1,
            )
        else:
            edge_attr = obj.get("edge_attr", None)
            if edge_attr is not None:
                edge_attr = edge_attr.to(torch.float32)

        graph = Data(
            pos=pos,
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
        )

        local_idx = sim_id - self.sim_start_offset
        x1_np = self.z127[local_idx].astype(np.float32, copy=False)

        if self.per_sample_norm:
            mu = float(x1_np.mean())
            sig = float(x1_np.std()) + 1e-6
            x1_np = (x1_np - mu) / sig

        x1 = torch.from_numpy(np.array(x1_np, copy=False))[None, ...]
        return graph, x1


def train_one_epoch(
    training_loader,
    model,
    halo_encoder,
    optimizer,
    ema,
    scaler,
    epoch,
    config,
    DEVICE,
    is_main_process,
):
    model.train()
    halo_encoder.train()
    training_loader.sampler.set_epoch(epoch)

    avg_loss, counter = 0.0, 0
    progress_bar = tqdm(
        training_loader,
        desc=f"Train {epoch + 1}",
        disable=not is_main_process,
    )

    expected_c = int(config.data.num_input_channels)

    for _, batch in enumerate(progress_bar):
        graph_batch, x1 = batch

        graph_batch = graph_batch.to(DEVICE)
        x1 = x1.to(DEVICE, non_blocking=True)
        B = x1.size(0)

        with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
            cond_grid = halo_encoder(graph_batch)

        del graph_batch

        # Keep conditioning noise during training only.
        if getattr(config.data, "noise_sigma", 0.0) > 0.0:
            cond_grid = cond_grid + float(config.data.noise_sigma) * torch.randn_like(cond_grid)

        t = torch.rand((B,), device=DEVICE)
        t_view = t[:, None, None, None, None]

        x0 = torch.randn_like(x1)
        x_t = (1.0 - t_view) * x0 + t_view * x1
        v_target = x1 - x0

        inputs = torch.cat([x_t, cond_grid], dim=1)

        if inputs.shape[1] != expected_c:
            raise RuntimeError(
                f"Expected {expected_c} input channels, got {inputs.shape[1]}"
            )

        del x_t, cond_grid, x0, x1

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
            v_pred = model(inputs, t)
            loss = torch.mean((v_pred - v_target) ** 2)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)

        if float(getattr(config.optim, "grad_clip", 0.0)) > 0:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                float(config.optim.grad_clip),
            )
            torch.nn.utils.clip_grad_norm_(
                halo_encoder.parameters(),
                float(config.optim.grad_clip),
            )

        scaler.step(optimizer)
        scaler.update()
        ema.update()

        del v_pred, v_target, inputs

        avg_loss += float(loss.item())
        counter += 1

        if is_main_process:
            progress_bar.set_postfix(train_loss=f"{loss.item():.3e}")

    local_mean = avg_loss / max(counter, 1)
    global_mean = ddp_mean(local_mean, DEVICE)
    return global_mean


@torch.no_grad()
def validate_one_epoch(
    validation_loader,
    model,
    halo_encoder,
    epoch,
    config,
    DEVICE,
    is_main_process,
):
    model.eval()
    halo_encoder.eval()
    validation_loader.sampler.set_epoch(epoch)

    avg_loss, counter = 0.0, 0
    progress_bar = tqdm(
        validation_loader,
        desc=f"Val   {epoch + 1}",
        disable=not is_main_process,
    )

    expected_c = int(config.data.num_input_channels)

    for _, batch in enumerate(progress_bar):
        graph_batch, x1 = batch

        graph_batch = graph_batch.to(DEVICE)
        x1 = x1.to(DEVICE, non_blocking=True)
        B = x1.size(0)

        with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
            cond_grid = halo_encoder(graph_batch)

        del graph_batch

        # IMPORTANT:
        # No conditioning noise during validation.

        t = torch.rand((B,), device=DEVICE)
        t_view = t[:, None, None, None, None]

        x0 = torch.randn_like(x1)
        x_t = (1.0 - t_view) * x0 + t_view * x1
        v_target = x1 - x0

        inputs = torch.cat([x_t, cond_grid], dim=1)

        if inputs.shape[1] != expected_c:
            raise RuntimeError(
                f"Expected {expected_c} input channels, got {inputs.shape[1]}"
            )

        del x_t, cond_grid, x0, x1

        with torch.amp.autocast("cuda", dtype=AMP_DTYPE):
            v_pred = model(inputs, t)
            loss = torch.mean((v_pred - v_target) ** 2)

        del v_pred, v_target, inputs

        avg_loss += float(loss.item())
        counter += 1

        if is_main_process:
            progress_bar.set_postfix(val_loss=f"{loss.item():.3e}")

    local_mean = avg_loss / max(counter, 1)
    global_mean = ddp_mean(local_mean, DEVICE)
    return global_mean


if __name__ == "__main__":
    local_rank = setup_ddp()
    DEVICE = torch.device(f"cuda:{local_rank}")
    is_main_process = local_rank == 0
    args = parse_args()
    if args.measure_epochs < 1 or args.num_workers < 0:
        raise ValueError("measure-epochs must be positive and num-workers nonnegative")
    AMP_DTYPE = torch.bfloat16 if args.amp_dtype == "bfloat16" else torch.float16

    config = get_config(args.config)
    if args.batch_size is None:
        args.batch_size = int(config.training.batch_size)
    if args.val_batch_size is None:
        args.val_batch_size = args.batch_size
    if args.batch_size < 1 or args.val_batch_size < 1:
        raise ValueError("Batch sizes must be positive")

    n_gnn_layers = int(getattr(config.model, "n_gnn_layers", 0))

    workdir = config.model.workdir

    run_tag = args.run_tag

    if n_gnn_layers <= 0:
        raise ValueError(
            "This is the GNN trainer, but config.model.n_gnn_layers is "
            f"{n_gnn_layers}. Set it to a positive integer (for example 2 or 3)."
        )

    checkpoint_dir = os.path.join(
        workdir,
        f"checkpoints_{run_tag}",
    )

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    dist.barrier()

    z127_path = os.path.join(config.data.path, "quijote128_z127_train_1900.npy")
    z127_mem = np.load(z127_path, mmap_mode="r")

    graphs_dir = os.path.join(config.data.path, "halo_graphs_mass_velocity_k8")

    # 1710 training simulations + 190 validation simulations.
    train_ids = range(0, 1710)
    val_ids = range(1710, 1900)

    train_dataset = HaloGraphICDataset(
        graphs_dir=graphs_dir,
        z127_memmap=z127_mem,
        sim_ids=train_ids,
        sim_start_offset=0,
        per_sample_norm=True,
    )

    val_dataset = HaloGraphICDataset(
        graphs_dir=graphs_dir,
        z127_memmap=z127_mem,
        sim_ids=val_ids,
        sim_start_offset=0,
        per_sample_norm=True,
    )

    train_sampler = DistributedSampler(
        train_dataset,
        shuffle=True,
        drop_last=True,
    )

    val_sampler = DistributedSampler(
        val_dataset,
        shuffle=False,
        drop_last=False,
    )

    training_loader = PyGDataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
    )

    validation_loader = PyGDataLoader(
        val_dataset,
        batch_size=args.val_batch_size,
        sampler=val_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
    )

    if is_main_process:
        g0, _ = train_dataset[0]
        node_in_dim_val = int(g0.x.shape[1])
        edge_dim_val = 0 if g0.edge_attr is None else int(g0.edge_attr.shape[1])
    else:
        node_in_dim_val = 0
        edge_dim_val = 0

    node_in_dim_t = torch.tensor(
        [node_in_dim_val],
        device=DEVICE,
        dtype=torch.int32,
    )

    dist.broadcast(node_in_dim_t, src=0)
    node_in_dim = int(node_in_dim_t.item())

    edge_dim_t = torch.tensor(
        [edge_dim_val],
        device=DEVICE,
        dtype=torch.int32,
    )
    dist.broadcast(edge_dim_t, src=0)
    edge_dim = int(edge_dim_t.item())

    if edge_dim != 4:
        raise ValueError(
            f"Expected 4 edge attributes (dx, dy, dz, r), but found {edge_dim}. "
            "Check the halo_graphs_mass_velocity_k8 graph files."
        )

    cond_channels = int(config.data.num_input_channels) - 1

    if cond_channels <= 0:
        raise ValueError(
            f"config.data.num_input_channels must be >= 2, got {config.data.num_input_channels}"
        )

    model = UNet3DModel(config).to(DEVICE)

    if hasattr(model, "enable_gradient_checkpointing"):
        model.enable_gradient_checkpointing()

    model = DDP(model, device_ids=[local_rank])

    halo_encoder = HaloConditionEncoder(
        node_in_dim=node_in_dim,
        emb_dim=128,
        cond_channels=cond_channels,
        grid_size=128,
        use_sum=True,
        use_mean=False,
        use_logcount=True,
        edge_dim=edge_dim,
        edge_chunk=75000,
        use_layer_checkpoint=True,
        n_gnn_layers=n_gnn_layers,
    ).to(DEVICE)

    halo_encoder = DDP(halo_encoder, device_ids=[local_rank])

    if is_main_process:
        unet_params = sum(
            p.numel() for p in model.parameters() if p.requires_grad
        )
        encoder_params = sum(
            p.numel() for p in halo_encoder.parameters() if p.requires_grad
        )

        print(f"U-Net trainable parameters:      {unet_params:,}")
        print(f"Halo encoder parameters:         {encoder_params:,}")
        print(f"Total trainable parameters:      {unet_params + encoder_params:,}")

    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(halo_encoder.parameters()),
        lr=float(config.optim.lr),
    )

    ema = ExponentialMovingAverage(
        model.module.parameters(),
        decay=float(getattr(config.model, "ema_rate", 0.999)),
    )

    scaler = torch.amp.GradScaler("cuda", enabled=(args.amp_dtype == "float16"))

    history = []
    best_val = float("inf")
    start_epoch = 0

    resume_path = resolve_resume_path(args.resume, checkpoint_dir)
    if resume_path is not None:
        checkpoint = torch.load(resume_path, map_location="cpu")
        model.module.load_state_dict(checkpoint["model"])
        halo_encoder.module.load_state_dict(checkpoint["halo_encoder"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        ema.load_state_dict(checkpoint["ema"])
        if "scaler" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler"])
        history = checkpoint.get("history", [])
        best_val = float(checkpoint.get("best_val", checkpoint.get("val_loss", float("inf"))))
        start_epoch = int(checkpoint["epoch"]) + 1
        if is_main_process:
            logging.info(f"Resuming from {resume_path} at epoch {start_epoch + 1}.")


    # Measurement-only: checkpoint, history, plots and W&B are never written.
    if resume_path is None:
        raise ValueError("Supply --resume latest or an explicit trained checkpoint.")
    report_dir = os.path.abspath(args.memory_out_dir)
    stamp = [datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") if is_main_process else None]
    dist.broadcast_object_list(stamp, src=0)
    prefix = os.path.join(report_dir, MODEL_LABEL + "_" + stamp[0])
    if is_main_process:
        os.makedirs(report_dir, exist_ok=True)
        print("Measurement only: existing checkpoints and training logs are read-only.", flush=True)
        print("Report prefix:", prefix, flush=True)

    def phase_peak():
        torch.cuda.synchronize(DEVICE)
        return [torch.cuda.max_memory_allocated(DEVICE),
                torch.cuda.max_memory_reserved(DEVICE)]

    for epoch in range(start_epoch, start_epoch + args.measure_epochs):
        dist.barrier()
        torch.cuda.synchronize(DEVICE)
        torch.cuda.reset_peak_memory_stats(DEVICE)
        epoch_start = time.perf_counter()
        train_loss = train_one_epoch(
            training_loader, model, halo_encoder, optimizer, ema, scaler,
            epoch, config, DEVICE, is_main_process,
        )
        train_peak = phase_peak()
        torch.cuda.reset_peak_memory_stats(DEVICE)
        val_loss = validate_one_epoch(
            validation_loader, model, halo_encoder, epoch,
            config, DEVICE, is_main_process,
        )
        val_peak = phase_peak()
        epoch_seconds = time.perf_counter() - epoch_start
        values = torch.tensor(train_peak + val_peak, device=DEVICE, dtype=torch.int64)
        rank_values = [torch.zeros_like(values) for _ in range(dist.get_world_size())]
        dist.all_gather(rank_values, values)
        elapsed = torch.tensor(epoch_seconds, device=DEVICE, dtype=torch.float64)
        dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        rows = [v.cpu().tolist() for v in rank_values]
        gib = float(1024 ** 3)
        record = dict(
            model=MODEL_LABEL, epoch=epoch + 1,
            world_size=dist.get_world_size(), batch_per_gpu=args.batch_size,
            global_batch=args.batch_size * dist.get_world_size(),
            validation_batch_per_gpu=args.val_batch_size,
            num_workers_per_rank=args.num_workers,
            grid_size=int(config.data.image_size), amp_dtype=args.amp_dtype,
            gpu_name=torch.cuda.get_device_name(DEVICE), n_gnn_layers=n_gnn_layers,
            train_observations=len(train_dataset), val_observations=len(val_dataset),
            train_val_seconds_max_rank=float(elapsed.item()),
            train_peak_allocated_gib_max_rank=max(r[0] for r in rows) / gib,
            val_peak_allocated_gib_max_rank=max(r[2] for r in rows) / gib,
            train_val_peak_allocated_gib_max_rank=max(max(r[0], r[2]) for r in rows) / gib,
            train_val_peak_reserved_gib_max_rank=max(max(r[1], r[3]) for r in rows) / gib,
            resume_checkpoint=os.path.abspath(resume_path), config_path=os.path.abspath(args.config),
            measurement_only=True, cudnn_benchmark=torch.backends.cudnn.benchmark,
            allocator_config=os.environ.get("PYTORCH_ALLOC_CONF"),
        )
        if is_main_process:
            with open(prefix + ".csv", "a", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(record))
                if handle.tell() == 0:
                    writer.writeheader()
                writer.writerow(record)
            detail = dict(record, train_loss=train_loss, validation_loss=val_loss,
                          per_rank_peak_bytes=rows,
                          per_rank_column_order=["train_allocated", "train_reserved", "val_allocated", "val_reserved"],
                          scope="Train and validation including encoder/aggregation, U-Net, optimizer and EMA; excludes checkpoint serialization. Validation is not standalone inference.")
            with open(prefix + ".jsonl", "a") as handle:
                handle.write(json.dumps(detail) + "\n")
            message = (
                f"Epoch {epoch + 1} | {MODEL_LABEL} | {args.amp_dtype} | "
                f"batch/GPU={args.batch_size}, global={record['global_batch']}\n"
                f"Peak training allocated per GPU (max rank): {record['train_peak_allocated_gib_max_rank']:.3f} GiB\n"
                f"Peak validation allocated per GPU (max rank): {record['val_peak_allocated_gib_max_rank']:.3f} GiB\n"
                f"Peak reserved per GPU (max rank): {record['train_val_peak_reserved_gib_max_rank']:.3f} GiB\n"
                f"Train + validation time (slowest rank): {float(elapsed.item()):.3f} s\n"
                f"Checkpoint was read only: {resume_path}\n"
            )
            print(message, flush=True)
            with open(prefix + ".txt", "a") as handle:
                handle.write(message + "\n")
        dist.barrier()
    cleanup_ddp()
