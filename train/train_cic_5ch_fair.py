#!/usr/bin/env python3
import os
import logging
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from tqdm import tqdm
from torch.utils.data import TensorDataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch_ema import ExponentialMovingAverage
import torch.amp

from models.utils import get_config
from models.model import UNet3DModel

torch.backends.cudnn.benchmark = True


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
    plt.title("Fair CIC-CFM 5ch Training and Validation Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


class CICConditionEncoder(nn.Module):
    def __init__(self, in_channels=5, out_channels=16):
        super().__init__()
        self.proj = nn.Conv3d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.proj(x)


local_rank = setup_ddp()
DEVICE = torch.device(f"cuda:{local_rank}")
is_main_process = local_rank == 0

config = get_config("./configs/cic_fair.json")

if is_main_process:
    print("Using DistributedDataParallel (DDP) for training.")
    print("Number of GPUs:", dist.get_world_size())

    run_tag = "halo5ch_CIC_CFM_700train_70val_fairchannel_test"
    checkpoint_dir = os.path.join(config.model.workdir, f"checkpoints_{run_tag}")
    os.makedirs(checkpoint_dir, exist_ok=True)

    loss_log_path = os.path.join(config.model.workdir, f"stdout_{run_tag}.txt")
    history_path = os.path.join(config.model.workdir, f"loss_history_{run_tag}.npy")
    plot_path = os.path.join(config.model.workdir, f"loss_curve_{run_tag}.png")

    logging.basicConfig(
        filename=loss_log_path,
        filemode="w",
        level=logging.INFO,
        format="%(levelname)s - %(filename)s - %(asctime)s - %(message)s",
    )

    with open(loss_log_path, "w") as f:
        f.write("Epoch,TrainLoss,ValLoss\n")

scaler = torch.amp.GradScaler("cuda")


def train_one_epoch(training_loader, model, cic_encoder, optimizer, ema, scaler, epoch):
    model.train()
    cic_encoder.train()
    training_loader.sampler.set_epoch(epoch)

    avg_loss = 0.0
    counter = 0
    expected_c = int(config.data.num_input_channels)

    progress_bar = tqdm(
        training_loader,
        desc=f"Train {epoch + 1}",
        disable=not is_main_process,
    )

    for _, data_list in enumerate(progress_bar):
        input_data = data_list[0].to(DEVICE, non_blocking=True)
        x1 = data_list[1].to(DEVICE, non_blocking=True)
        B = x1.size(0)

        # Training noise only
        if getattr(config.data, "noise_sigma", 0.0) > 0.0:
            input_data = input_data + float(config.data.noise_sigma) * torch.randn_like(input_data)

        t = torch.rand((B,), device=DEVICE)
        t_view = t[:, None, None, None, None]

        x0 = torch.randn_like(x1)
        x_t = (1.0 - t_view) * x0 + t_view * x1
        v_target = x1 - x0

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda"):
            cond_grid = cic_encoder(input_data)
            inputs = torch.cat([x_t, cond_grid], dim=1)

            if inputs.shape[1] != expected_c:
                raise RuntimeError(
                    f"Expected {expected_c} input channels, got {inputs.shape[1]}"
                )

            v_pred = model(inputs, t)
            loss = torch.mean((v_pred - v_target) ** 2)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)

        if float(getattr(config.optim, "grad_clip", 0.0)) > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(config.optim.grad_clip))
            torch.nn.utils.clip_grad_norm_(cic_encoder.parameters(), float(config.optim.grad_clip))

        scaler.step(optimizer)
        scaler.update()
        ema.update()

        avg_loss += float(loss.item())
        counter += 1

        if is_main_process:
            progress_bar.set_postfix(train_loss=f"{loss.item():.3e}")

    return ddp_mean(avg_loss / max(counter, 1), DEVICE)


@torch.no_grad()
def validate_one_epoch(validation_loader, model, cic_encoder, epoch):
    model.eval()
    cic_encoder.eval()
    validation_loader.sampler.set_epoch(epoch)

    avg_loss = 0.0
    counter = 0
    expected_c = int(config.data.num_input_channels)

    progress_bar = tqdm(
        validation_loader,
        desc=f"Val   {epoch + 1}",
        disable=not is_main_process,
    )

    for _, data_list in enumerate(progress_bar):
        input_data = data_list[0].to(DEVICE, non_blocking=True)
        x1 = data_list[1].to(DEVICE, non_blocking=True)
        B = x1.size(0)

        # IMPORTANT: no noise during validation

        t = torch.rand((B,), device=DEVICE)
        t_view = t[:, None, None, None, None]

        x0 = torch.randn_like(x1)
        x_t = (1.0 - t_view) * x0 + t_view * x1
        v_target = x1 - x0

        with torch.amp.autocast("cuda"):
            cond_grid = cic_encoder(input_data)
            inputs = torch.cat([x_t, cond_grid], dim=1)

            if inputs.shape[1] != expected_c:
                raise RuntimeError(
                    f"Expected {expected_c} input channels, got {inputs.shape[1]}"
                )

            v_pred = model(inputs, t)
            loss = torch.mean((v_pred - v_target) ** 2)

        avg_loss += float(loss.item())
        counter += 1

        if is_main_process:
            progress_bar.set_postfix(val_loss=f"{loss.item():.3e}")

    return ddp_mean(avg_loss / max(counter, 1), DEVICE)


if is_main_process:
    logging.info("Loading Fair CIC-CFM 5-channel data...")

halo_path = os.path.join(config.data.path, "quijote128_halo_5ch_train_770.npy")
z127_path = os.path.join(config.data.path, "quijote128_z127_train_770.npy")

input_np = np.load(halo_path).astype(np.float32)
label_np = np.load(z127_path).astype(np.float32)

label_mean = np.mean(label_np, axis=(1, 2, 3), keepdims=True)
label_std = np.std(label_np, axis=(1, 2, 3), keepdims=True) + 1e-8
label_np = (label_np - label_mean) / label_std

input_data = torch.from_numpy(input_np)
label_data = torch.from_numpy(label_np)[:, None, ...]

train_dataset = TensorDataset(input_data[:700], label_data[:700])
val_dataset = TensorDataset(input_data[700:770], label_data[700:770])

train_sampler = DistributedSampler(train_dataset, shuffle=True, drop_last=True)
val_sampler = DistributedSampler(val_dataset, shuffle=False, drop_last=False)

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
model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)

cic_encoder = CICConditionEncoder(in_channels=5, out_channels=16).to(DEVICE)
cic_encoder = DDP(cic_encoder, device_ids=[local_rank], find_unused_parameters=False)

optimizer = torch.optim.Adam(
    list(model.parameters()) + list(cic_encoder.parameters()),
    lr=config.optim.lr,
    betas=(config.optim.beta1, 0.999),
    eps=config.optim.eps,
    weight_decay=config.optim.weight_decay,
)

ema = ExponentialMovingAverage(
    list(model.module.parameters()) + list(cic_encoder.module.parameters()),
    decay=config.model.ema_rate,
)

history = []
best_val = float("inf")

for epoch in range(int(config.training.n_epochs)):
    train_loss = train_one_epoch(training_loader, model, cic_encoder, optimizer, ema, scaler, epoch)
    val_loss = validate_one_epoch(validation_loader, model, cic_encoder, epoch)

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
            }
        )

        np.save(history_path, history, allow_pickle=True)
        save_loss_plot(history, plot_path)

        ckpt = dict(
            optimizer=optimizer.state_dict(),
            model=model.module.state_dict(),
            cic_encoder=cic_encoder.module.state_dict(),
            ema=ema.state_dict(),
            scaler=scaler.state_dict(),
            epoch=epoch,
            train_loss=train_loss,
            val_loss=val_loss,
            history=history,
        )

        torch.save(ckpt, os.path.join(checkpoint_dir, "checkpoint_latest.pth"))

        if val_loss < best_val:
            best_val = val_loss
            torch.save(ckpt, os.path.join(checkpoint_dir, "checkpoint_best.pth"))

        if (epoch + 1) % 10 == 0:
            torch.save(ckpt, os.path.join(checkpoint_dir, f"checkpoint_{epoch + 1}.pth"))

if is_main_process:
    logging.info("Training complete.")

cleanup_ddp()