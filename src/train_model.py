"""Train torchvision's ViT-B/32 on CIFAR-10, optionally with Slurm DDP."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from torchvision import datasets, models, transforms

if __package__:
    from .pt_distr_env import DistributedEnviron
else:
    from pt_distr_env import DistributedEnviron


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs" / "models")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--global-batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4, help="DataLoader workers per process")
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.global_batch_size < 1:
        parser.error("--global-batch-size must be positive")
    if args.workers < 0:
        parser.error("--workers cannot be negative")
    if args.learning_rate <= 0:
        parser.error("--learning-rate must be positive")
    return args


def initialize_distributed() -> tuple[int, int, int, torch.device]:
    torchrun_vars = ("WORLD_SIZE", "RANK", "LOCAL_RANK")
    if all(name in os.environ for name in torchrun_vars):
        world_size = int(os.environ["WORLD_SIZE"])
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
    elif int(os.environ.get("SLURM_NTASKS", "1")) > 1:
        required_slurm_vars = (
            "SLURM_JOB_NODELIST",
            "SLURM_PROCID",
            "SLURM_LOCALID",
        )
        missing_vars = [name for name in required_slurm_vars if name not in os.environ]
        if missing_vars:
            raise RuntimeError(
                "Slurm multi-process training must be launched with srun; missing "
                + ", ".join(missing_vars)
            )
        distributed_env = DistributedEnviron()
        world_size = distributed_env.world_size
        rank = distributed_env.rank
        local_rank = distributed_env.local_rank
    else:
        world_size = int(os.environ.get("SLURM_NTASKS", "1"))
        rank = int(os.environ.get("SLURM_PROCID", "0"))
        local_rank = int(os.environ.get("SLURM_LOCALID", "0"))

    distributed = world_size > 1

    if torch.cuda.is_available():
        visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        assigned_one_gpu = visible_devices and len(visible_devices.split(",")) == 1
        device_index = 0 if assigned_one_gpu else local_rank
        if device_index >= torch.cuda.device_count():
            raise RuntimeError(
                f"Local rank {local_rank} selected GPU {device_index}, but only "
                f"{torch.cuda.device_count()} GPU(s) are visible."
            )
        torch.cuda.set_device(device_index)
        device = torch.device("cuda", device_index)
        backend = "nccl"
    else:
        device = torch.device("cpu")
        backend = "gloo"

    if distributed:
        dist.init_process_group(backend=backend, init_method="env://")

    return rank, world_size, local_rank, device


def main() -> None:
    args = parse_args()
    rank, world_size, local_rank, device = initialize_distributed()
    distributed = world_size > 1
    local_batch_size, remainder = divmod(args.global_batch_size, world_size)
    if local_batch_size == 0:
        raise ValueError("--global-batch-size must be at least the number of processes/GPUs.")
    if remainder:
        raise ValueError(
            f"--global-batch-size ({args.global_batch_size}) must be divisible "
            f"by the process/GPU count ({world_size})."
        )

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    image_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
        ]
    )
    train_dataset = datasets.CIFAR10(
        root=str(args.data_dir),
        train=True,
        transform=image_transform,
        download=False,
    )
    train_sampler = (
        DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=args.seed,
        )
        if distributed
        else None
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=local_batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )

    model = models.vit_b_32(weights=None, num_classes=10).to(device)
    if distributed:
        model = DistributedDataParallel(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
        )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    torch.manual_seed(args.seed + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed + rank)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    if distributed:
        dist.barrier()
    started_at = datetime.now(timezone.utc).isoformat()
    start_time = time.perf_counter()
    processed_samples = 0

    if rank == 0:
        print(
            f"Training started: epochs={args.epochs}, batches_per_epoch={len(train_loader)}, "
            f"global_batch_size={args.global_batch_size}, processes={world_size}, device={device}",
            flush=True,
        )

    for epoch in range(args.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        model.train()
        epoch_start_time = time.perf_counter()
        progress_interval = max(1, len(train_loader) // 10)
        for step, (images, labels) in enumerate(train_loader, start=1):
            images = images.to(device, non_blocking=device.type == "cuda")
            labels = labels.to(device, non_blocking=device.type == "cuda")
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(images), labels)
            loss.backward()
            optimizer.step()
            processed_samples += labels.size(0)
            if rank == 0 and (step % progress_interval == 0 or step == len(train_loader)):
                print(
                    f"Epoch {epoch + 1}/{args.epochs} | "
                    f"batch {step}/{len(train_loader)} | "
                    f"loss={loss.item():.4f} | "
                    f"epoch_elapsed={time.perf_counter() - epoch_start_time:.1f}s | "
                    f"training_elapsed={time.perf_counter() - start_time:.1f}s",
                    flush=True,
                )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start_time

    rank_resources = {
        "rank": rank,
        "hostname": socket.gethostname(),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "visible_gpu_count": torch.cuda.device_count(),
        "gpu_peak_memory_bytes": (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        ),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cpus_in_affinity": (
            len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
        ),
    }
    if distributed:
        dist.barrier()
        elapsed_tensor = torch.tensor(elapsed, dtype=torch.float64, device=device)
        dist.all_reduce(elapsed_tensor, op=dist.ReduceOp.MAX)
        elapsed = elapsed_tensor.item()
        total_samples_tensor = torch.tensor(processed_samples, dtype=torch.int64, device=device)
        dist.all_reduce(total_samples_tensor, op=dist.ReduceOp.SUM)
        total_samples = int(total_samples_tensor.item())
        resources_by_rank: list[dict[str, object] | None] = [None] * world_size
        dist.all_gather_object(resources_by_rank, rank_resources)
    else:
        total_samples = processed_samples
        resources_by_rank = [rank_resources]

    if rank == 0:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        job_id = os.environ.get("SLURM_JOB_ID", datetime.now().strftime("%Y%m%d-%H%M%S"))
        run_stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_name = f"vit_b_32_cifar10_{job_id}_{world_size}gpu_{run_stamp}"
        checkpoint_path = args.output_dir / f"{run_name}.pt"
        metrics_path = args.output_dir / f"{run_name}.json"
        unwrapped_model = model.module if isinstance(model, DistributedDataParallel) else model
        torch.save(
            {
                "architecture": "vit_b_32",
                "num_classes": 10,
                "image_size": 224,
                "epochs": args.epochs,
                "model_state_dict": unwrapped_model.state_dict(),
            },
            checkpoint_path,
        )
        metrics = {
            "started_at_utc": started_at,
            "training_seconds": elapsed,
            "processed_samples": total_samples,
            "throughput_samples_per_second": total_samples / elapsed,
            "epochs": args.epochs,
            "global_batch_size": args.global_batch_size,
            "local_batch_size_per_process": local_batch_size,
            "dataloader_workers_per_process": args.workers,
            "learning_rate": args.learning_rate,
            "seed": args.seed,
            "data_dir": str(args.data_dir.resolve()),
            "checkpoint": str(checkpoint_path.resolve()),
            "torch_version": torch.__version__,
            "torch_cuda_version": torch.version.cuda,
            "distributed_backend": dist.get_backend() if distributed else None,
            "world_size": world_size,
            "slurm": {
                "job_id": os.environ.get("SLURM_JOB_ID"),
                "partition": os.environ.get("SLURM_JOB_PARTITION"),
                "nodes": os.environ.get("SLURM_JOB_NUM_NODES"),
                "node_list": os.environ.get("SLURM_JOB_NODELIST"),
                "tasks": os.environ.get("SLURM_NTASKS"),
                "cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
                "memory_per_node": os.environ.get("SLURM_MEM_PER_NODE"),
                "gpus_per_node": os.environ.get("SLURM_GPUS_ON_NODE"),
            },
            "process_resources": resources_by_rank,
        }
        metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        print(f"Training time: {elapsed:.2f} seconds")
        print(f"Throughput: {total_samples / elapsed:.2f} samples/second")
        print(f"Model saved to: {checkpoint_path}")
        print(f"Run details saved to: {metrics_path}")

    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()