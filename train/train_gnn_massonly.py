#!/usr/bin/env python3
import os
import argparse
import json
from pathlib import Path
import sys
import time

os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

import logging
import numpy as np
import matplotlib
matplotlib.use("Agg")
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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

from models.utils import get_config
from models.model import UNet3DModel
from models.halo_condition_gnn import HaloConditionEncoder

torch.backends.cudnn.benchmark = True


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train mass-only GNN-CFM using log-mass, RSD positions, and geometric edges."
    )
    parser.add_argument(
        "--resume",
        default=None,
        help="Checkpoint to resume. Use 'latest' to resume checkpoint_latest.pth.",
    )
    parser.add_argument(
        "--config",
        default="./configs/gnn_massonly.json",
        help="Path to the GNN configuration JSON file.",
    )
    parser.add_argument(
        "--run-tag",
        default="gnn_massonly",
        help="Unique name used for GNN checkpoints, logs, and the default W&B run name.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help="Per-GPU training and validation batch size.",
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

        # Only log10 halo mass is supplied as a node feature.
        x = x_scalar

        if x.ndim != 2 or x.shape[1] != 1:
            raise ValueError(
                f"Expected log-mass-only input, got {tuple(x.shape)}"
            )
        if not torch.isfinite(x).all():
            raise ValueError(f"Non-finite mass features in {gpath}")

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

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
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

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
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

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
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

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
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
    is_main_process = dist.get_rank() == 0
    args = parse_args()

    # Keep the environment override and explicit path consistent.
    os.environ["HALOFM_CONFIG"] = args.config
    config = get_config(args.config)
    with open(args.config) as handle:
        config_dict = json.load(handle)
    if args.batch_size <= 0 or args.num_workers < 0:
        raise ValueError("batch-size must be positive; num-workers must be nonnegative.")
    config.training.batch_size = args.batch_size
    config_dict["training"]["batch_size"] = args.batch_size
    if int(config.data.num_input_channels) != 17:
        raise ValueError("Expected 17 U-Net inputs: one field plus 16 conditioning channels.")
    if int(config.data.num_output_channels) != 1:
        raise ValueError("Expected one output channel.")


    n_gnn_layers = int(getattr(config.model, "n_gnn_layers", 0))

    workdir = config.model.workdir

    run_tag = args.run_tag

    if n_gnn_layers != 2:
        raise ValueError(
            "This is the GNN trainer, but config.model.n_gnn_layers is "
            f"{n_gnn_layers}. This experiment requires two message-passing layers."
        )

    checkpoint_dir = os.path.join(
        workdir,
        f"checkpoints_{run_tag}",
    )

    if is_main_process:
        os.makedirs(checkpoint_dir, exist_ok=True)

        with open(os.path.join(workdir, "config_used.json"), "w") as handle:
            json.dump(config_dict, handle, indent=2)

        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s - %(levelname)s - %(message)s",
        )

        loss_log_path = os.path.join(
            workdir,
            f"stdout_{run_tag}.txt",
        )

        history_path = os.path.join(
            workdir,
            f"loss_history_{run_tag}.npy",
        )

        plot_path = os.path.join(
            workdir,
            f"loss_curve_{run_tag}.png",
        )

        if not args.resume or not os.path.exists(loss_log_path):
            with open(loss_log_path, "w") as f:
                f.write("Epoch,TrainLoss,ValLoss\n")

    # All ranks wait until rank 0 has created the checkpoint directory.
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
        batch_size=args.batch_size,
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

    if node_in_dim != 1:
        raise ValueError(
            f"Mass-only GNN requires one node feature, got {node_in_dim}"
        )

    if is_main_process:
        print("Node input: log10 halo mass only; no velocity features.")
        print("RSD positions and geometric edge attributes are retained.")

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

    scaler = torch.amp.GradScaler("cuda")

    history = []
    best_val = float("inf")
    start_epoch = 0

    resume_path = resolve_resume_path(args.resume, checkpoint_dir)
    if resume_path is not None:
        checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False)
        if checkpoint.get("node_features") != "log10_mass_only":
            raise ValueError("Resume requires a checkpoint from this mass-only trainer.")
        if checkpoint.get("n_gnn_layers") != n_gnn_layers:
            raise ValueError("Checkpoint GNN depth does not match.")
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

    # Only rank 0 communicates with W&B. The saved run ID reconnects a
    # restarted Slurm job to the same loss curves.
    wandb_run = None
    wandb_run_id = None
    if is_main_process and args.wandb_mode != "disabled":
        try:
            import wandb

            saved_wandb_id = checkpoint.get("wandb_run_id") if resume_path is not None else None
            wandb_run = wandb.init(
                project=args.wandb_project,
                entity=args.wandb_entity,
                name=args.wandb_run_name or run_tag,
                id=saved_wandb_id,
                resume="allow" if saved_wandb_id else None,
                mode=args.wandb_mode,
                config={
                    "run_tag": run_tag,
                    "model_type": "GNN",
                    "node_features": "log10_mass_only",
                    "node_in_dim": node_in_dim,
                    "edge_dim": edge_dim,
                    "noise_sigma": float(config.data.noise_sigma),
                    "use_logcount": True,
                    "training_config": config_dict,
                    "n_gnn_layers": n_gnn_layers,
                    "batch_size_per_gpu": args.batch_size,
                    "world_size": dist.get_world_size(),
                    "effective_batch_size": args.batch_size * dist.get_world_size(),
                    "config_path": args.config,
                    "learning_rate": float(config.optim.lr),
                    "epochs": int(config.training.n_epochs),
                    "input_channels": int(config.data.num_input_channels),
                    "resume_checkpoint": resume_path,
                },
            )
            wandb_run_id = wandb_run.id
        except ImportError as exc:
            raise ImportError("Install wandb in the Rivanna environment: pip install wandb") from exc

    if is_main_process:
        logging.info(f"Running ablation with n_gnn_layers = {n_gnn_layers}")
        logging.info(f"Training samples: {len(train_dataset)}")
        logging.info(f"Validation samples: {len(val_dataset)}")

    for epoch in range(start_epoch, int(config.training.n_epochs)):
        epoch_start = time.perf_counter()
        train_loss = train_one_epoch(
            training_loader=training_loader,
            model=model,
            halo_encoder=halo_encoder,
            optimizer=optimizer,
            ema=ema,
            scaler=scaler,
            epoch=epoch,
            config=config,
            DEVICE=DEVICE,
            is_main_process=is_main_process,
        )

        val_loss = validate_one_epoch(
            validation_loader=validation_loader,
            model=model,
            halo_encoder=halo_encoder,
            epoch=epoch,
            config=config,
            DEVICE=DEVICE,
            is_main_process=is_main_process,
        )
        epoch_seconds = time.perf_counter() - epoch_start

        if is_main_process:
            logging.info(
                f"Epoch {epoch + 1} - Train Loss: {train_loss:.6f} - Val Loss: {val_loss:.6f}"
            )

            with open(loss_log_path, "a") as f:
                f.write(f"{epoch + 1},{train_loss:.8f},{val_loss:.8f}\n")

            history.append(
                {
                    "epoch": epoch + 1,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "n_gnn_layers": n_gnn_layers,
                }
            )

            np.save(history_path, history, allow_pickle=True)
            save_loss_plot(history, plot_path)

            is_best = val_loss < best_val
            if is_best:
                best_val = val_loss

            ckpt = dict(
                model=model.module.state_dict(),
                halo_encoder=halo_encoder.module.state_dict(),
                optimizer=optimizer.state_dict(),
                ema=ema.state_dict(),
                scaler=scaler.state_dict(),
                epoch=epoch,
                train_loss=train_loss,
                val_loss=val_loss,
                best_val=best_val,
                history=history,
                n_gnn_layers=n_gnn_layers,
                wandb_run_id=wandb_run_id,
                run_tag=run_tag,
                config=config_dict,
                node_features="log10_mass_only",
                node_in_dim=node_in_dim,
                edge_dim=edge_dim,
                noise_sigma=float(config.data.noise_sigma),
                use_logcount=True,
                world_size=dist.get_world_size(),
                batch_size_per_gpu=args.batch_size,
            )

            atomic_torch_save(
                ckpt,
                os.path.join(checkpoint_dir, "checkpoint_latest.pth"),
            )

            if is_best:
                atomic_torch_save(
                    ckpt,
                    os.path.join(checkpoint_dir, "checkpoint_best.pth"),
                )
                logging.info(
                    f"New best model saved at epoch {epoch + 1} with val loss {val_loss:.6f}"
                )

            if (epoch + 1) % 10 == 0:
                atomic_torch_save(
                    ckpt,
                    os.path.join(checkpoint_dir, f"checkpoint_{epoch + 1}.pth"),
                )

            if wandb_run is not None:
                wandb_run.log(
                    {
                        "epoch": epoch + 1,
                        "loss/train": train_loss,
                        "loss/validation": val_loss,
                        "loss/best_validation": best_val,
                        "time/epoch_seconds": epoch_seconds,
                        "time/epoch_minutes": epoch_seconds / 60.0,
                        "learning_rate": optimizer.param_groups[0]["lr"],
                    },
                    step=epoch + 1,
                )

        # Rank 0 must finish the checkpoint write before all ranks begin the
        # next epoch, so a restart always sees a complete checkpoint.
        dist.barrier()

    if is_main_process and wandb_run is not None:
        wandb_run.finish()

    cleanup_ddp()
