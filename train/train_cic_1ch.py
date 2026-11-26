#!/usr/bin/env python3
import os
import argparse
import logging
import time
import numpy as np
import matplotlib.pyplot as plt
import torch
from tqdm import tqdm
from torch.utils.data import TensorDataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch_ema import ExponentialMovingAverage
import torch.amp

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

from models.utils import get_config
from models.model import UNet3DModel

torch.backends.cudnn.benchmark = True


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train the 1-channel CIC conditional flow-matching model."
    )
    parser.add_argument(
        "--resume",
        default=None,
        help="Checkpoint to resume. Use 'latest' to resume checkpoint_latest.pth.",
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
    dist.init_process_group(backend="nccl", init_method="env://")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return local_rank


def cleanup_ddp():
    dist.destroy_process_group()


def ddp_mean(value, device):
    t = torch.tensor([value], device=device, dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    t /= dist.get_world_size()
    return float(t.item())


def save_loss_plot(history, out_path):
    if not history:
        return

    epochs = [h["epoch"] for h in history]
    train_losses = [h["train_loss"] for h in history]
    val_losses = [h["val_loss"] for h in history]

    plt.figure(figsize=(8, 6))
    plt.plot(epochs, train_losses, label="Train Loss")
    plt.plot(epochs, val_losses, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("CIC-CFM 1ch Training and Validation Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def atomic_torch_save(payload, path):
    """Prevent a partially written checkpoint if the job ends during saving."""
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


local_rank = setup_ddp()
DEVICE = torch.device(f"cuda:{local_rank}")
is_main_process = local_rank == 0
args = parse_args()

config = get_config("./configs/cic_1ch.json")

# Every DDP rank needs these paths to load the same checkpoint.
run_tag = "halo1ch_CIC_CFM_90%train_10%val_1900samples"
checkpoint_dir = os.path.join(
    config.model.workdir,
    f"checkpoints_{run_tag}",
)

if is_main_process:
    print("Using DistributedDataParallel (DDP) for training.")
    print("Number of GPUs:", dist.get_world_size())

    os.makedirs(checkpoint_dir, exist_ok=True)

    loss_log_path = os.path.join(
        config.model.workdir,
        f"stdout_{run_tag}.txt",
    )
    history_path = os.path.join(
        config.model.workdir,
        f"loss_history_{run_tag}.npy",
    )
    plot_path = os.path.join(
        config.model.workdir,
        f"loss_curve_{run_tag}.png",
    )

    logging.basicConfig(
        filename=loss_log_path,
        filemode="a" if args.resume else "w",
        level=logging.INFO,
        format="%(levelname)s - %(filename)s - %(asctime)s - %(message)s",
    )

    if not args.resume or not os.path.exists(loss_log_path):
        with open(loss_log_path, "w") as f:
            f.write("Epoch,TrainLoss,ValLoss\n")

# Wait until GPU 0 has created the checkpoint directory.
dist.barrier()

scaler = torch.amp.GradScaler("cuda")


def train_one_epoch(training_loader, model, optimizer, ema, scaler, epoch):
    model.train()
    training_loader.sampler.set_epoch(epoch)

    avg_loss = 0.0
    counter = 0

    progress_bar = tqdm(
        training_loader,
        desc=f"Train {epoch + 1}",
        disable=not is_main_process,
    )

    expected_c = int(config.data.num_input_channels)

    for data_list in progress_bar:
        input_data = data_list[0].to(DEVICE, non_blocking=True)
        x1 = data_list[1].to(DEVICE, non_blocking=True)
        batch_size = x1.size(0)

        if getattr(config.data, "noise_sigma", 0.0) > 0.0:
            input_data = input_data + float(
                config.data.noise_sigma
            ) * torch.randn_like(input_data)

        t = torch.rand((batch_size,), device=DEVICE)
        t_view = t[:, None, None, None, None]

        x0 = torch.randn_like(x1)
        x_t = (1.0 - t_view) * x0 + t_view * x1
        v_target = x1 - x0

        inputs = torch.cat([x_t, input_data], dim=1)

        if inputs.shape[1] != expected_c:
            raise RuntimeError(
                f"Expected {expected_c} input channels, "
                f"got {inputs.shape[1]}"
            )

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda"):
            v_pred = model(inputs, t)
            loss = torch.mean((v_pred - v_target) ** 2)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)

        if float(getattr(config.optim, "grad_clip", 0.0)) > 0:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                float(config.optim.grad_clip),
            )

        scaler.step(optimizer)
        scaler.update()
        ema.update()

        avg_loss += float(loss.item())
        counter += 1

        if is_main_process:
            progress_bar.set_postfix(train_loss=f"{loss.item():.3e}")

    return ddp_mean(avg_loss / max(counter, 1), DEVICE)


@torch.no_grad()
def validate_one_epoch(validation_loader, model, epoch):
    model.eval()
    validation_loader.sampler.set_epoch(epoch)

    avg_loss = 0.0
    counter = 0

    progress_bar = tqdm(
        validation_loader,
        desc=f"Val   {epoch + 1}",
        disable=not is_main_process,
    )

    expected_c = int(config.data.num_input_channels)

    for data_list in progress_bar:
        input_data = data_list[0].to(DEVICE, non_blocking=True)
        x1 = data_list[1].to(DEVICE, non_blocking=True)
        batch_size = x1.size(0)

        t = torch.rand((batch_size,), device=DEVICE)
        t_view = t[:, None, None, None, None]

        x0 = torch.randn_like(x1)
        x_t = (1.0 - t_view) * x0 + t_view * x1
        v_target = x1 - x0

        inputs = torch.cat([x_t, input_data], dim=1)

        if inputs.shape[1] != expected_c:
            raise RuntimeError(
                f"Expected {expected_c} input channels, "
                f"got {inputs.shape[1]}"
            )

        with torch.amp.autocast("cuda"):
            v_pred = model(inputs, t)
            loss = torch.mean((v_pred - v_target) ** 2)

        avg_loss += float(loss.item())
        counter += 1

        if is_main_process:
            progress_bar.set_postfix(val_loss=f"{loss.item():.3e}")

    return ddp_mean(avg_loss / max(counter, 1), DEVICE)


if is_main_process:
    logging.info("Loading 1-channel CIC-CFM data...")

halo_path = os.path.join(
    config.data.path,
    "quijote128_halo_1ch_train_1900.npy",
)
z127_path = os.path.join(
    config.data.path,
    "quijote128_z127_train_1900.npy",
)

input_np = np.load(halo_path).astype(np.float32)
label_np = np.load(z127_path).astype(np.float32)

label_np = (
    label_np - np.mean(label_np, axis=(1, 2, 3), keepdims=True)
) / (
    np.std(label_np, axis=(1, 2, 3), keepdims=True) + 1e-6
)

input_data = torch.from_numpy(input_np)[:, None, ...]
label_data = torch.from_numpy(label_np)[:, None, ...]

train_input = input_data[:1710]
train_label = label_data[:1710]

val_input = input_data[1710:1900]
val_label = label_data[1710:1900]

train_dataset = TensorDataset(train_input, train_label)
val_dataset = TensorDataset(val_input, val_label)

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

training_loader = DataLoader(
    train_dataset,
    batch_size=config.training.batch_size,
    sampler=train_sampler,
    num_workers=0,
    pin_memory=True,
)

validation_loader = DataLoader(
    val_dataset,
    batch_size=config.training.batch_size,
    sampler=val_sampler,
    num_workers=0,
    pin_memory=True,
)

model = UNet3DModel(config).to(DEVICE)
model = DDP(
    model,
    device_ids=[local_rank],
    find_unused_parameters=False,
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=config.optim.lr,
    betas=(config.optim.beta1, 0.999),
    eps=config.optim.eps,
    weight_decay=config.optim.weight_decay,
)

ema = ExponentialMovingAverage(
    model.module.parameters(),
    decay=config.model.ema_rate,
)

history = []
best_val = float("inf")
start_epoch = 0

resume_path = resolve_resume_path(args.resume, checkpoint_dir)

if resume_path is not None:
    checkpoint = torch.load(resume_path, map_location="cpu")

    model.module.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    ema.load_state_dict(checkpoint["ema"])

    if "scaler" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler"])

    history = checkpoint.get("history", [])
    best_val = float(
        checkpoint.get(
            "best_val",
            checkpoint.get("val_loss", float("inf")),
        )
    )
    start_epoch = int(checkpoint["epoch"]) + 1

    if is_main_process:
        print(f"Resuming from {resume_path} at epoch {start_epoch + 1}.")

wandb_run = None
wandb_run_id = None

if is_main_process and args.wandb_mode != "disabled":
    try:
        import wandb

        saved_wandb_id = (
            checkpoint.get("wandb_run_id")
            if resume_path is not None
            else None
        )

        wandb_run = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=args.wandb_run_name or run_tag,
            id=saved_wandb_id,
            resume="allow" if saved_wandb_id else None,
            mode=args.wandb_mode,
            config={
                "run_tag": run_tag,
                "batch_size_per_gpu": int(config.training.batch_size),
                "world_size": dist.get_world_size(),
                "effective_batch_size": (
                    int(config.training.batch_size)
                    * dist.get_world_size()
                ),
                "learning_rate": float(config.optim.lr),
                "epochs": int(config.training.n_epochs),
                "input_channels": int(config.data.num_input_channels),
                "resume_checkpoint": resume_path,
            },
        )
        wandb_run_id = wandb_run.id

    except ImportError as exc:
        raise ImportError(
            "Install wandb in the Rivanna environment: pip install wandb"
        ) from exc


for epoch in range(start_epoch, int(config.training.n_epochs)):
    epoch_start = time.perf_counter()

    train_loss = train_one_epoch(
        training_loader,
        model,
        optimizer,
        ema,
        scaler,
        epoch,
    )
    val_loss = validate_one_epoch(
        validation_loader,
        model,
        epoch,
    )

    epoch_seconds = time.perf_counter() - epoch_start

    if is_main_process:
        logging.info(
            f"Epoch {epoch + 1} - "
            f"Train Loss: {train_loss:.6f} - "
            f"Val Loss: {val_loss:.6f}"
        )

        with open(loss_log_path, "a") as f:
            f.write(f"{epoch + 1},{train_loss:.8f},{val_loss:.8f}\n")

        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "val_loss": val_loss,
            }
        )

        np.save(history_path, history, allow_pickle=True)
        save_loss_plot(history, plot_path)

        is_best = val_loss < best_val
        if is_best:
            best_val = val_loss

        checkpoint_to_save = {
            "optimizer": optimizer.state_dict(),
            "model": model.module.state_dict(),
            "ema": ema.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "best_val": best_val,
            "history": history,
            "wandb_run_id": wandb_run_id,
            "run_tag": run_tag,
        }

        atomic_torch_save(
            checkpoint_to_save,
            os.path.join(checkpoint_dir, "checkpoint_latest.pth"),
        )

        if is_best:
            atomic_torch_save(
                checkpoint_to_save,
                os.path.join(checkpoint_dir, "checkpoint_best.pth"),
            )

        if (epoch + 1) % 10 == 0:
            atomic_torch_save(
                checkpoint_to_save,
                os.path.join(
                    checkpoint_dir,
                    f"checkpoint_{epoch + 1}.pth",
                ),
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

    # All GPUs wait while GPU 0 writes the checkpoint.
    dist.barrier()

if is_main_process:
    logging.info("Training complete.")

    if wandb_run is not None:
        wandb_run.finish()

cleanup_ddp()
