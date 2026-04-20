# train.py
# Run: python train.py

import os
import time
import math

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from config import cfg
from data import ModelNet40SSL
from models import DGCNN, ProjectionHead, SSLModel
from utils import PointCloudAugmentation, CombinedLoss


def save_checkpoint(state, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(state, path)
    print(f"  [Checkpoint] Saved -> {path}")


def load_checkpoint(model, optimizer, path):
    ckpt = torch.load(path, map_location=cfg.device)
    model.load_state_dict(ckpt["model_state"])
    optimizer.load_state_dict(ckpt["optimizer_state"])
    print(f"  [Checkpoint] Resumed from epoch {ckpt['epoch']}")
    return ckpt["epoch"] + 1


def get_scheduler(optimizer):
    def lr_lambda(epoch):
        if epoch < cfg.warmup_epochs:
            return float(epoch + 1) / float(max(1, cfg.warmup_epochs))
        progress = float(epoch - cfg.warmup_epochs) / \
                   float(max(1, cfg.num_epochs - cfg.warmup_epochs))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train():
    print("=" * 60)
    print("  Geometry-SSL: Self-Supervised 3D Representation")
    print("=" * 60)
    print(f"  Device       : {cfg.device}")
    if cfg.device.type == "cuda":
        for i in range(torch.cuda.device_count()):
            name = torch.cuda.get_device_name(i)
            mem  = torch.cuda.get_device_properties(i).total_memory // 1024 ** 2
            print(f"  GPU {i}        : {name} ({mem} MB)")
    print(f"  Batch size   : {cfg.batch_size}")
    print(f"  Epochs       : {cfg.num_epochs}")
    print(f"  emb_dims     : {cfg.emb_dims}")
    print(f"  lambda local : {cfg.local_loss_weight}")
    print("=" * 60)

    os.makedirs(cfg.log_dir,        exist_ok=True)
    os.makedirs(cfg.checkpoint_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=cfg.log_dir)

    # ── Dataset ───────────────────────────────────────────────────────
    augmentation  = PointCloudAugmentation()
    train_dataset = ModelNet40SSL(
        root       = cfg.data_root,
        split      = "train",
        num_points = cfg.num_points,
        transform  = augmentation,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size  = cfg.batch_size,
        shuffle     = True,
        num_workers = cfg.num_workers,
        pin_memory  = (cfg.device.type == "cuda"),
        drop_last   = True,
    )
    print(f"\n  Training samples : {len(train_dataset)}")
    print(f"  Batches / epoch  : {len(train_loader)}\n")

    # ── Model ─────────────────────────────────────────────────────────
    encoder   = DGCNN(
        k        = cfg.k_neighbors,
        emb_dims = cfg.emb_dims,
        dropout  = cfg.dropout_rate,
    )
    projector = ProjectionHead(
        input_dim  = cfg.emb_dims,
        hidden_dim = cfg.proj_hidden_dim,
        output_dim = cfg.proj_output_dim,
    )
    model = SSLModel(encoder=encoder, projector=projector).to(cfg.device)

    if torch.cuda.device_count() > 1:
        print(f"  Using {torch.cuda.device_count()} GPUs (DataParallel)\n")
        model = nn.DataParallel(model)

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable parameters: {num_params:,}")

    # ── Loss / Optimiser / Scheduler ──────────────────────────────────
    criterion = CombinedLoss(lambda_local=cfg.local_loss_weight)
    optimizer = optim.AdamW(
        model.parameters(),
        lr           = cfg.learning_rate,
        weight_decay = cfg.weight_decay,
    )
    scheduler = get_scheduler(optimizer)

    start_epoch = 0
    if cfg.resume_checkpoint and os.path.exists(cfg.resume_checkpoint):
        start_epoch = load_checkpoint(model, optimizer, cfg.resume_checkpoint)

    # ── Training loop ─────────────────────────────────────────────────
    print("\n  Starting training...\n")

    for epoch in range(start_epoch, cfg.num_epochs):
        model.train()

        sum_total  = 0.0
        sum_global = 0.0
        sum_local  = 0.0
        t0         = time.time()

        for batch_idx, (view1, view2, orig, _labels) in enumerate(train_loader):

            view1 = view1.to(cfg.device, non_blocking=True)
            view2 = view2.to(cfg.device, non_blocking=True)
            orig  = orig.to(cfg.device,  non_blocking=True)

            _, z1 = model(view1)
            _, z2 = model(view2)

            loss, l_g, l_l = criterion(z1, z2, orig, view1, view2)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            sum_total  += loss.item()
            sum_global += l_g.item()
            sum_local  += l_l.item()

            if (batch_idx + 1) % 50 == 0:
                print(
                    f"  Ep [{epoch+1:>3}/{cfg.num_epochs}]"
                    f"  Batch [{batch_idx+1:>4}/{len(train_loader)}]"
                    f"  Loss {loss.item():.4f}"
                    f"  (G:{l_g.item():.4f}"
                    f"  L:{l_l.item():.4f})"
                )

        scheduler.step()

        n          = len(train_loader)
        avg_total  = sum_total  / n
        avg_global = sum_global / n
        avg_local  = sum_local  / n
        lr_now     = scheduler.get_last_lr()[0]
        elapsed    = time.time() - t0

        print(
            f"\n  -- Epoch {epoch+1:>3} complete --"
            f"  Total: {avg_total:.4f}"
            f"  Global: {avg_global:.4f}"
            f"  Local: {avg_local:.4f}"
            f"  LR: {lr_now:.6f}"
            f"  Time: {elapsed:.1f}s\n"
        )

        writer.add_scalar("Loss/total",  avg_total,  epoch)
        writer.add_scalar("Loss/global", avg_global, epoch)
        writer.add_scalar("Loss/local",  avg_local,  epoch)
        writer.add_scalar("LR",          lr_now,     epoch)

        if (epoch + 1) % cfg.save_every == 0 or (epoch + 1) == cfg.num_epochs:
            ckpt_path = os.path.join(
                cfg.checkpoint_dir, f"epoch_{epoch+1:04d}.pth")
            save_checkpoint({
                "epoch":           epoch,
                "model_state":     model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "loss":            avg_total,
            }, ckpt_path)

    writer.close()
    print("\n  Training complete!")
    print(f"  Checkpoints : {cfg.checkpoint_dir}")
    print(f"  TensorBoard : tensorboard --logdir {cfg.log_dir}")


if __name__ == "__main__":
    train()