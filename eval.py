"""Evaluate complete EV-UAV sequences on one or more GPUs."""

import argparse
import json
from pathlib import Path

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader

from data import EVUAVDataset, collate_ev_uav
from models import THANet
from train import init_distributed, validate
from utils.config import load_config


def main():
    parser = argparse.ArgumentParser(description="Evaluate THA-Net on EV-UAV.")
    parser.add_argument("--config", default="configs/THA-Net.yaml",
                        help="Path to the YAML configuration file.")
    parser.add_argument("--data-root", default="",
                        help="Override data.root with the path to the EV-UAV dataset.")
    parser.add_argument("--checkpoint", default="checkpoints/best.pth",
                        help="Model weights to evaluate (default: checkpoints/best.pth).")
    parser.add_argument("--split", default="test", choices=["val", "test"],
                        help="Dataset split to evaluate (default: test).")
    parser.add_argument("--output", help="Optionally write the metrics to this JSON file.")
    args = parser.parse_args()
    distributed, rank, local_rank, world_size = init_distributed()
    try:
        evaluate(args, torch.device("cuda", local_rank), rank, world_size)
    finally:
        if distributed:
            dist.destroy_process_group()


def evaluate(args, device, rank, world_size):
    cfg = load_config(args.config)
    if args.data_root:
        cfg["data"]["root"] = args.data_root
    state = torch.load(args.checkpoint, map_location="cpu")
    model = THANet(cfg).to(device)
    model.load_state_dict(state.get("model", state), strict=True)
    dataset = EVUAVDataset(cfg["data"], args.split)
    # Assign every sequence to exactly one rank, without padding the final shard.
    indices = range(rank, len(dataset), world_size)
    loader = DataLoader(dataset, batch_size=1, sampler=indices, num_workers=2,
                        pin_memory=True, collate_fn=collate_ev_uav)
    result = validate(model, loader, device, cfg, distributed=world_size > 1)
    if rank != 0:
        return
    if result["samples"] != len(dataset):
        raise RuntimeError("The number of evaluated sequences does not match the dataset size.")
    result["split"] = args.split
    report = json.dumps(result, ensure_ascii=False, indent=2)
    print(report)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(exist_ok=True, parents=True)
        output.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
