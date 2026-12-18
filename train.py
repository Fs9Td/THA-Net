"""Train THA-Net on EV-UAV using one or more GPUs."""

import argparse
import json
import os
import random
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import spconv.pytorch as spconv

from data import EVUAVDataset, collate_ev_uav
from models import THANet
from utils.config import load_config
from utils.losses import thanet_loss
from utils.metrics import EVUAVMetrics


def parse_args():
    parser = argparse.ArgumentParser(description="Train THA-Net on EV-UAV.")
    parser.add_argument("--config", default="configs/THA-Net.yaml",
                        help="Path to the YAML configuration file.")
    parser.add_argument("--data-root", default="",
                        help="Override data.root with the path to the EV-UAV dataset.")
    parser.add_argument("--distributed", action="store_true",
                        help="Compatibility flag. The launcher sets the world size automatically.")
    parser.add_argument("--resume", default="",
                        help="Resume training from a checkpoint, such as outputs/latest.pth.")
    parser.add_argument("--epochs", type=int, default=0,
                        help="Total training epochs. Use 0 to keep the configured value.")
    parser.add_argument("--max-steps", type=int, default=0,
                        help="Maximum steps per epoch. Use 0 for the full epoch.")
    parser.add_argument("--output-dir", default="",
                        help="Override the directory for logs and checkpoints.")
    parser.add_argument("--no-amp", action="store_true", help="Disable automatic mixed precision.")
    parser.add_argument("--max-events", type=int, default=0,
                        help="Override the event limit per training sequence.")
    parser.add_argument("--workers", type=int, default=-1,
                        help="Override the number of data loader workers.")
    return parser.parse_args()


def setup_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def init_distributed():
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    # Bind each process to its GPU before initializing NCCL.
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    if distributed and not dist.is_initialized():
        # Allow GPUs without peer-to-peer access. Set NCCL_P2P_DISABLE to override this default.
        os.environ.setdefault("NCCL_P2P_DISABLE", "1")
        os.environ.setdefault("NCCL_SHM_DISABLE", "1")
        dist.init_process_group(backend="nccl", init_method="env://")
    rank = dist.get_rank() if dist.is_initialized() else 0
    return distributed, rank, local_rank, world_size


def move_batch(batch, device):
    # Move tensors to the GPU and keep sequence names on the host.
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def make_sparse_input(batch, device, spatial_shape):
    coords = batch["voxel_coords"].to(device, non_blocking=True).int()
    features = batch["voxel_features"].to(device, non_blocking=True).float()
    batch_size = int(batch["batch_size"].item())
    return spconv.SparseConvTensor(features, coords, spatial_shape, batch_size)


def event_probabilities(output, batch):
    voxel_probability = output["voxel_probability"].squeeze(1)
    mapping = batch["event_to_voxel"].to(voxel_probability.device, non_blocking=True)
    return voxel_probability[mapping]


def update_metrics(metrics, probabilities, batch):
    probabilities = probabilities.detach().float().cpu()
    labels = batch["labels"].detach().float().cpu()
    coords = batch["event_coords"].detach().cpu()
    instance_ids = batch["instance_ids"].detach().cpu()
    for batch_index in range(int(batch["batch_size"].item())):
        keep = coords[:, 0] == batch_index
        metrics.update(probabilities[keep], labels[keep], coords[keep, 1:], instance_ids[keep])


@torch.no_grad()
def validate(model, loader, device, config, *, distributed=False):
    model.eval()
    metrics = EVUAVMetrics(
        resolution=config["data"]["resolution"],
        slice_ms=config["evaluation"]["slice_ms"],
        threshold=config["evaluation"]["threshold"],
        coverage_threshold=config["evaluation"]["coverage_threshold"],
    )
    for batch in loader:
        gpu_batch = move_batch(batch, device)
        sparse_input = make_sparse_input(gpu_batch, device, model.module.input_spatial_shape if isinstance(model, DDP) else model.input_spatial_shape)
        output = model(sparse_input)
        update_metrics(metrics, event_probabilities(output, gpu_batch), batch)
    # Only rank 0 validates during training. Standalone multi-GPU evaluation
    # sums the raw counts across ranks before computing the metrics.
    if distributed:
        counts = torch.as_tensor(metrics.counts, device=device)
        dist.all_reduce(counts, op=dist.ReduceOp.SUM)
        metrics.counts[:] = counts.cpu().numpy()
    return metrics.compute()


def save_checkpoint(path, model, optimizer, scheduler, scaler, epoch, metrics, config, best_iou):
    state = model.module.state_dict() if isinstance(model, DDP) else model.state_dict()
    torch.save(
        {
            "epoch": epoch,
            "model": state,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "metrics": metrics,
            "best_iou": best_iou,
            "config": config,
        },
        path,
    )


def main():
    args = parse_args()
    config = load_config(args.config)
    if args.data_root:
        config["data"]["root"] = args.data_root
    if args.epochs > 0:
        config["train"]["epochs"] = args.epochs
    distributed, rank, local_rank, world_size = init_distributed()
    if torch.cuda.is_available():
        device = torch.device("cuda", local_rank if distributed else 0)
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
    setup_seed(int(config.get("seed", 37)) + rank)
    is_main = rank == 0

    train_cfg = config["train"]
    if args.max_events:
        config["data"]["max_events"] = args.max_events
    workers = int(args.workers if args.workers >= 0 else train_cfg.get("workers", 4))
    output_dir = os.path.abspath(args.output_dir or train_cfg.get("output_dir", "outputs"))
    if is_main:
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, "config_used.yaml"), "w", encoding="utf-8") as handle:
            import yaml
            yaml.safe_dump(config, handle, allow_unicode=True, sort_keys=False)

    data_cfg = config["data"]
    train_set = EVUAVDataset(data_cfg, "train")
    val_set = EVUAVDataset(data_cfg, "val")
    train_sampler = DistributedSampler(train_set, shuffle=True) if distributed else None
    train_loader = DataLoader(
        train_set,
        batch_size=int(train_cfg["batch_size"]),
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
        collate_fn=collate_ev_uav,
        drop_last=False,
    )
    # Rank 0 reads the full validation set while the other ranks wait at the barrier.
    val_loader = None
    if is_main:
        val_loader = DataLoader(
            val_set,
            batch_size=1,
            shuffle=False,
            num_workers=workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=workers > 0,
            collate_fn=collate_ev_uav,
        )

    model = THANet(config).to(device)
    if distributed:
        model = DDP(model, device_ids=[local_rank], broadcast_buffers=False, find_unused_parameters=False)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )
    total_epochs = int(args.epochs or train_cfg["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_epochs)
    amp_enabled = bool(train_cfg.get("amp", True)) and device.type == "cuda" and not args.no_amp
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled, init_scale=512)
    start_epoch = 0
    best_iou = -1.0
    resume_path = args.resume
    if resume_path and not os.path.isfile(resume_path):
        raise FileNotFoundError(resume_path)
    if resume_path and os.path.isfile(resume_path):
        checkpoint = torch.load(resume_path, map_location=device)
        model_to_load = model.module if isinstance(model, DDP) else model
        model_to_load.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint.get("scaler", {}))
        start_epoch = int(checkpoint.get("epoch", -1)) + 1
        best_iou = float(checkpoint["best_iou"])
        if is_main:
            print("Resuming from", resume_path, "at epoch index", start_epoch, flush=True)

    if is_main:
        print("Training sequences={}, validation sequences={}, world_size={}, AMP={}".format(len(train_set), len(val_set), world_size, amp_enabled), flush=True)
    for epoch in range(start_epoch, total_epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        model.train()
        start_time = time.time()
        running = dict.fromkeys(("loss", "seg", "motion", "persistence"), 0.0)
        for step, batch in enumerate(train_loader):
            gpu_batch = move_batch(batch, device)
            sparse_input = make_sparse_input(gpu_batch, device, model.module.input_spatial_shape if isinstance(model, DDP) else model.input_spatial_shape)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=amp_enabled):
                output = model(sparse_input)
                loss, parts = thanet_loss(output, gpu_batch, config)
            if not torch.isfinite(loss):
                if is_main:
                    print("Non-finite loss components", parts, "Finite outputs", {
                        key: bool(torch.isfinite(value).all().item())
                        for key, value in output.items() if torch.is_tensor(value)
                    }, flush=True)
                raise FloatingPointError("Encountered a non-finite loss of {}".format(float(loss.detach().cpu())))
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_cfg.get("grad_clip", 10.0)))
            scaler.step(optimizer)
            scaler.update()
            for key in running:
                running[key] += parts[key]
            if is_main and step == 0:
                print(f"epoch {epoch + 1:03d} first batch loss={loss.item():.5f}", flush=True)
            if args.max_steps > 0 and (step + 1) >= args.max_steps:
                break
        scheduler.step()
        if is_main:
            denom = step + 1
            averages = {key: float(value) / denom for key, value in running.items()}
            # Bypass the DDP wrapper so this forward pass does not wait for the other ranks.
            metrics = validate(model.module if isinstance(model, DDP) else model, val_loader, device, config)
            elapsed = time.time() - start_time
            log_record = {"epoch": epoch + 1, "lr": optimizer.param_groups[0]["lr"], "time_sec": elapsed}
            log_record.update(averages)
            log_record.update(metrics)
            with open(os.path.join(output_dir, "train.jsonl"), "a", encoding="utf-8") as handle:
                handle.write(json.dumps(log_record, ensure_ascii=False) + "\n")
            print("epoch {:03d}: {} ({}s)".format(epoch + 1, json.dumps(log_record, ensure_ascii=False), int(elapsed)), flush=True)
            if metrics["IoU"] > best_iou:
                best_iou = metrics["IoU"]
                save_checkpoint(os.path.join(output_dir, "best.pth"), model, optimizer, scheduler, scaler, epoch, metrics, config, best_iou)
            save_checkpoint(os.path.join(output_dir, "latest.pth"), model, optimizer, scheduler, scaler, epoch, metrics, config, best_iou)
        if dist.is_initialized():
            dist.barrier()

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
