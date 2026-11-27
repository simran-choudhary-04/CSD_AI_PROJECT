"""
src/train.py: Training script for Ultrasound Scar Segmentation with smp.Unet.

Features:
- smp.Unet (ResNet34 or custom encoder) with AdamW and CosineAnnealingLR.
- AMP (Automatic Mixed Precision) with GradScaler and gradient norm clipping.
- Combined loss: BCEWithLogitsLoss + per-sample Soft Dice Loss averaged over batch.
- Validation metrics at threshold 0.5 computed per-image then averaged:
  Dice, IoU, Precision, Recall, and count of empty predictions.
- Full reproducibility with seed setting, deterministic CuDNN, and seeded workers.
- Strict test-split isolation assertion (never loads test stems).
- Early stopping with patience (default 15).
- Checkpointing: best.pt (highest val mean Dice) and last.pt.
- Resume-safe: last.pt stores epoch, model, optimizer, scheduler, scaler,
  best_val_dice, best_epoch, patience_counter, and complete RNG states.
- Traceability: config.json records git commit hash, src/ cleanliness, sha256 of
  train.py and dataset.py, versions, and resume event timestamps.
- Console output mirrored to runs/{run_name}/train.log.
- RUN_COMPLETE.json written on completion with final/best epoch, best Dice, and best.pt sha256.
"""

import os
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import time
import json
import csv
import random
import hashlib
import subprocess
import argparse
from datetime import datetime
import numpy as np
import cv2
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision
import albumentations
import segmentation_models_pytorch as smp

from src.dataset import CSDDataset


# =============================================================================
# TEE LOGGER FOR CONSOLE & train.log
# =============================================================================

class TeeLogger:
    """Tee logger mirroring stream writes to a file in append mode."""
    def __init__(self, filepath: str, stream):
        self.file = open(filepath, "a", encoding="utf-8")
        self.stream = stream

    def write(self, data):
        self.stream.write(data)
        self.stream.flush()
        self.file.write(data)
        self.file.flush()

    def flush(self):
        self.stream.flush()
        self.file.flush()

    def close(self):
        if not self.file.closed:
            self.file.close()


# =============================================================================
# TRACEABILITY & REPRODUCIBILITY UTILITIES
# =============================================================================

def compute_file_sha256(filepath: str) -> str:
    """Compute sha256 of a file."""
    if not os.path.exists(filepath):
        return "not_found"
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def get_git_commit() -> str:
    """Get current git commit HEAD hash."""
    try:
        res = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return res.stdout.strip()
    except Exception:
        return "unknown"


def has_src_uncommitted_changes() -> bool:
    """Check if src/ directory has uncommitted or untracked changes."""
    try:
        res = subprocess.run(["git", "status", "--porcelain", "src"], capture_output=True, text=True, check=True)
        return len(res.stdout.strip()) > 0
    except Exception:
        return True


def seed_everything(seed: int = 42):
    """Seed Python, NumPy, PyTorch, and CUDA for deterministic execution."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def seed_worker(worker_id):
    """DataLoader worker initialization function for reproducible shuffling."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# =============================================================================
# LOSS FUNCTION: BCE + PER-SAMPLE SOFT DICE
# =============================================================================

class CombinedBCEDiceLoss(nn.Module):
    """
    Combined BCEWithLogitsLoss + per-sample Soft Dice Loss averaged over batch.
    """
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor):
        bce_loss = self.bce(logits, targets)

        # Soft Dice computed per sample and then averaged over the batch
        probs = torch.sigmoid(logits)
        B = logits.shape[0]
        p_flat = probs.view(B, -1)
        t_flat = targets.view(B, -1)

        intersection = (p_flat * t_flat).sum(dim=1)
        cardinality = p_flat.sum(dim=1) + t_flat.sum(dim=1)
        dice_per_sample = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        dice_loss = (1.0 - dice_per_sample).mean()

        total_loss = bce_loss + dice_loss
        return total_loss, bce_loss.item(), dice_loss.item()


# =============================================================================
# METRICS COMPUTATION (PER-IMAGE AT THRESHOLD 0.5)
# =============================================================================

def compute_sample_metrics(pred_bin: np.ndarray, gt_bin: np.ndarray, eps: float = 1e-7):
    """
    Compute Dice, IoU, Precision, Recall, pred_area, gt_area for a single binary mask pair.
    """
    pred_area = int(pred_bin.sum())
    gt_area = int(gt_bin.sum())
    tp = int((pred_bin & gt_bin).sum())
    fp = pred_area - tp
    fn = gt_area - tp

    if pred_area == 0 and gt_area == 0:
        dice = 1.0
        iou = 1.0
        precision = 1.0
        recall = 1.0
    elif tp == 0:
        dice = 0.0
        iou = 0.0
        precision = 0.0
        recall = 0.0
    else:
        dice = (2.0 * tp) / (pred_area + gt_area + eps)
        iou = tp / (pred_area + gt_area - tp + eps)
        precision = tp / (pred_area + eps)
        recall = tp / (gt_area + eps)

    is_empty = (pred_area == 0)
    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "pred_area": pred_area,
        "gt_area": gt_area,
        "is_empty": is_empty
    }


# =============================================================================
# EVALUATION ROUTINE
# =============================================================================

def evaluate(model, loader, criterion, device):
    """
    Evaluate model over DataLoader, returning average loss and per-image metrics.
    """
    model.eval()
    total_loss = 0.0
    dices, ious, precisions, recalls = [], [], [], []
    empty_preds_count = 0
    total_samples = 0

    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)
            B = images.shape[0]

            with torch.amp.autocast("cuda"):
                logits = model(images)
                loss, _, _ = criterion(logits, masks)

            total_loss += loss.item() * B
            probs = torch.sigmoid(logits)
            preds_bin = (probs >= 0.5).to(torch.uint8).cpu().numpy()
            gts_bin = (masks >= 0.5).to(torch.uint8).cpu().numpy()

            for i in range(B):
                m = compute_sample_metrics(preds_bin[i, 0], gts_bin[i, 0])
                dices.append(m["dice"])
                ious.append(m["iou"])
                precisions.append(m["precision"])
                recalls.append(m["recall"])
                if m["is_empty"]:
                    empty_preds_count += 1
                total_samples += 1

    avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
    mean_dice = float(np.mean(dices)) if dices else 0.0
    mean_iou = float(np.mean(ious)) if ious else 0.0
    mean_precision = float(np.mean(precisions)) if precisions else 0.0
    mean_recall = float(np.mean(recalls)) if recalls else 0.0

    return {
        "loss": avg_loss,
        "dice": mean_dice,
        "iou": mean_iou,
        "precision": mean_precision,
        "recall": mean_recall,
        "empty_preds": empty_preds_count,
        "total_samples": total_samples
    }


# =============================================================================
# MAIN TRAINING PIPELINE
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="CSD Ultrasound Scar Segmentation Training")
    parser.add_argument("--fold", type=int, default=1, choices=[1, 2, 3, 4, 5], help="Fold index (1-5)")
    parser.add_argument("--size", type=int, default=256, help="Letterbox image size")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    parser.add_argument("--epochs", type=int, default=60, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=3e-4, help="Learning rate")
    parser.add_argument("--wd", type=float, default=1e-4, help="Weight decay for AdamW")
    parser.add_argument("--encoder", type=str, default="resnet34", help="Backbone encoder name")
    parser.add_argument("--encoder_weights", type=str, default="imagenet", choices=["imagenet", "none"], help="Encoder pretrained weights")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("--hflip", type=float, default=0.0, help="Probability of horizontal flip")
    parser.add_argument("--run_name", type=str, default=None, help="Name of the run (output under runs/)")
    parser.add_argument("--subset", type=int, default=None, help="Use only the first N train stems (no augmentation)")
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience (epochs)")
    parser.add_argument("--resume", action="store_true", help="Resume training from runs/{run_name}/last.pt if present")
    parser.add_argument("--num_workers", type=int, default=None, help="DataLoader num_workers (default: 0 if subset else 2)")
    parser.add_argument("--final", action="store_true", help="Refuse to start if src/ has uncommitted changes or if --resume is given")
    parser.add_argument("--stop_after_epoch", type=int, default=None, help="Stop after this epoch (for testing resumption)")
    parser.add_argument("--grad_accum", type=int, default=1, help="Number of gradient accumulation steps (>= 1)")
    parser.add_argument("--arch", type=str, default="unet", choices=["unet", "unetplusplus", "deeplabv3plus"], help="Model architecture")
    args = parser.parse_args()
    if args.grad_accum < 1:
        parser.error("--grad_accum must be >= 1")
    return args


def main():
    args = parse_args()

    # Generate run_name if omitted
    if not args.run_name:
        sub_str = f"_sub{args.subset}" if args.subset else ""
        args.run_name = f"f{args.fold}_{args.encoder}_{args.size}{sub_str}_s{args.seed}"

    # Setup directories
    run_dir = os.path.join("runs", args.run_name)
    os.makedirs(run_dir, exist_ok=True)

    # Initialize Tee Logger to duplicate stdout & stderr into runs/{run_name}/train.log
    log_file_path = os.path.join(run_dir, "train.log")
    tee_out = TeeLogger(log_file_path, sys.stdout)
    tee_err = TeeLogger(log_file_path, sys.stderr)
    sys.stdout = tee_out
    sys.stderr = tee_err

    # Check git status for src/
    src_dirty = has_src_uncommitted_changes()

    # --final validation
    if args.final:
        if args.resume:
            print("ERROR: --final cannot be used with --resume.", file=sys.stderr)
            sys.exit(1)
        if src_dirty:
            print("ERROR: --final requires a clean git status in src/ (uncommitted changes detected).", file=sys.stderr)
            sys.exit(1)

    # Set initial seeds
    seed_everything(args.seed)

    # Device configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Config file path
    config_path = os.path.join(run_dir, "config.json")
    config_dict = None

    if args.resume and os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as f:
            config_dict = json.load(f)
    else:
        config_dict = {
            "args": vars(args),
            "arch": args.arch,
            "grad_accum": args.grad_accum,
            "effective_batch_size": args.batch * args.grad_accum,
            "seed": args.seed,
            "final": bool(args.final),
            "git_commit": get_git_commit(),
            "src_uncommitted_changes": src_dirty,
            "train_py_sha256": compute_file_sha256("src/train.py"),
            "dataset_py_sha256": compute_file_sha256("src/dataset.py"),
            "library_versions": {
                "python": sys.version,
                "torch": torch.__version__,
                "torchvision": torchvision.__version__,
                "albumentations": albumentations.__version__,
                "segmentation_models_pytorch": smp.__version__,
                "numpy": np.__version__,
                "opencv": cv2.__version__
            },
            "gpu": {
                "cuda_available": torch.cuda.is_available(),
                "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
                "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0
            },
            "start_time": datetime.now().isoformat(),
            "resume_events": []
        }
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config_dict, f, indent=2)

    # =========================================================================
    # DATASET PREPARATION & SAFETY ASSERTIONS
    # =========================================================================
    split_file = os.path.join("data", "splits", "split_v1.json")
    if not os.path.exists(split_file):
        raise FileNotFoundError(f"Missing split file: {split_file}")

    with open(split_file, "r", encoding="utf-8") as f:
        split_data = json.load(f)
    test_stems = set(split_data["test"])

    # Load Train Dataset
    if args.subset is not None:
        train_ds = CSDDataset(
            split_json=split_file,
            role="train",
            fold=args.fold,
            size=args.size,
            augment=False,
            hflip_p=0.0
        )
        train_ds.stems = train_ds.stems[:args.subset]
    else:
        train_ds = CSDDataset(
            split_json=split_file,
            role="train",
            fold=args.fold,
            size=args.size,
            augment=True,
            hflip_p=args.hflip
        )

    # Load Val Dataset
    val_ds = CSDDataset(
        split_json=split_file,
        role="val",
        fold=args.fold,
        size=args.size,
        augment=False,
        hflip_p=0.0
    )

    # Strict isolation assertions: script must NEVER load test split
    assert train_ds.role != "test", "Safety check failed: train_ds role is 'test'!"
    assert val_ds.role != "test", "Safety check failed: val_ds role is 'test'!"
    assert not test_stems.intersection(set(train_ds.stems)), "Test set stems leaked into train_ds!"
    assert not test_stems.intersection(set(val_ds.stems)), "Test set stems leaked into val_ds!"

    # DataLoaders
    if args.num_workers is not None:
        num_workers = args.num_workers
    else:
        num_workers = 0 if args.subset is not None else 2

    train_generator = torch.Generator()
    train_generator.manual_seed(args.seed)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch,
        shuffle=True,
        num_workers=num_workers,
        worker_init_fn=seed_worker,
        generator=train_generator,
        pin_memory=(device.type == "cuda")
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch,
        shuffle=False,
        num_workers=num_workers,
        worker_init_fn=seed_worker,
        pin_memory=(device.type == "cuda")
    )

    # =========================================================================
    # MODEL, OPTIMIZER, SCHEDULER, LOSS, AMP
    # =========================================================================
    weights = None if args.encoder_weights.lower() == "none" else args.encoder_weights
    if args.arch == "unet":
        model_cls = smp.Unet
    elif args.arch == "unetplusplus":
        model_cls = smp.UnetPlusPlus
    elif args.arch == "deeplabv3plus":
        model_cls = smp.DeepLabV3Plus
    else:
        raise ValueError(f"Unsupported architecture: {args.arch}")

    model = model_cls(
        encoder_name=args.encoder,
        encoder_weights=weights,
        in_channels=3,
        classes=1
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda")
    criterion = CombinedBCEDiceLoss(smooth=1.0)

    # Metrics log CSV and checkpoint setup
    metrics_csv_path = os.path.join(run_dir, "metrics.csv")
    best_pt_path = os.path.join(run_dir, "best.pt")
    last_pt_path = os.path.join(run_dir, "last.pt")

    start_epoch = 1
    best_val_dice = -1.0
    best_epoch = -1
    patience_counter = 0

    if args.resume and os.path.exists(last_pt_path):
        last_ckpt = torch.load(last_pt_path, map_location=device, weights_only=False)
        start_epoch = int(last_ckpt["epoch"]) + 1
        model.load_state_dict(last_ckpt["model_state_dict"])
        if "optimizer_state_dict" in last_ckpt:
            optimizer.load_state_dict(last_ckpt["optimizer_state_dict"])

        # Directly restore scheduler state (do not rebuild from last_epoch)
        if "scheduler_state_dict" in last_ckpt:
            scheduler.load_state_dict(last_ckpt["scheduler_state_dict"])

        # Restore GradScaler state
        if "scaler_state_dict" in last_ckpt and last_ckpt["scaler_state_dict"] is not None:
            scaler.load_state_dict(last_ckpt["scaler_state_dict"])

        best_val_dice = float(last_ckpt.get("best_val_dice", -1.0))
        best_epoch = int(last_ckpt.get("best_epoch", -1))
        patience_counter = int(last_ckpt.get("patience_counter", 0))

        # Restore complete RNG states
        if "rng_states" in last_ckpt and last_ckpt["rng_states"] is not None:
            rng = last_ckpt["rng_states"]
            if "python" in rng and rng["python"] is not None:
                random.setstate(rng["python"])
            if "numpy" in rng and rng["numpy"] is not None:
                np.random.set_state(rng["numpy"])
            if "torch_cpu" in rng and rng["torch_cpu"] is not None:
                cpu_state = rng["torch_cpu"]
                if isinstance(cpu_state, torch.Tensor):
                    cpu_state = cpu_state.cpu()
                torch.set_rng_state(cpu_state)
            if "torch_cuda" in rng and rng["torch_cuda"] is not None and torch.cuda.is_available():
                cuda_states = [s.cpu() if isinstance(s, torch.Tensor) else s for s in rng["torch_cuda"]]
                torch.cuda.set_rng_state_all(cuda_states)
            if "generator" in rng and rng["generator"] is not None:
                gen_state = rng["generator"]
                if isinstance(gen_state, torch.Tensor):
                    gen_state = gen_state.cpu()
                train_generator.set_state(gen_state)

        # Record resume event into config.json
        resume_event = {
            "timestamp": datetime.now().isoformat(),
            "epoch": start_epoch
        }
        if "resume_events" not in config_dict:
            config_dict["resume_events"] = []
        config_dict["resume_events"].append(resume_event)
        with open(config_path, "w", encoding="utf-8") as f:
            json.dump(config_dict, f, indent=2)

        csv_file = open(metrics_csv_path, "a", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_file)
        print(f"Resuming training run: {args.run_name} from epoch {start_epoch}/{args.epochs}")
        print(f"Current best val_dice: {best_val_dice:.4f} at epoch {best_epoch} (patience: {patience_counter}/{args.patience})")
    else:
        csv_file = open(metrics_csv_path, "w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow([
            "epoch", "train_loss", "train_dice", "val_loss",
            "val_dice", "val_iou", "val_precision", "val_recall",
            "val_empty_preds", "epoch_time_sec", "lr"
        ])
        csv_file.flush()
        print(f"Starting training run: {args.run_name}")

    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print(f"Train samples: {len(train_ds)}, Val samples: {len(val_ds)}, Batch size: {args.batch}, Epochs: {args.epochs}")
    print("-" * 105)

    final_train_dice = 0.0
    completed_normally = False

    # =========================================================================
    # TRAINING LOOP
    # =========================================================================
    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        model.train()
        train_loss_total = 0.0
        train_dices = []
        total_train_samples = 0

        total_batches = len(train_loader)
        optimizer.zero_grad(set_to_none=True)
        for batch_idx, batch in enumerate(train_loader):
            images = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)
            B = images.shape[0]

            with torch.amp.autocast("cuda"):
                logits = model(images)
                loss, _, _ = criterion(logits, masks)

            if args.grad_accum == 1:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            else:
                window_idx = batch_idx // args.grad_accum
                window_start = window_idx * args.grad_accum
                window_end = min(total_batches, window_start + args.grad_accum)
                current_window_size = window_end - window_start
                is_step_boundary = (batch_idx + 1 == window_end)

                scaled_loss = loss / current_window_size
                scaler.scale(scaled_loss).backward()

                if is_step_boundary:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)

            train_loss_total += loss.item() * B
            total_train_samples += B

            # Track train Dice
            probs = torch.sigmoid(logits)
            preds_bin = (probs >= 0.5).to(torch.uint8).cpu().numpy()
            gts_bin = (masks >= 0.5).to(torch.uint8).cpu().numpy()
            for i in range(B):
                m = compute_sample_metrics(preds_bin[i, 0], gts_bin[i, 0])
                train_dices.append(m["dice"])

        current_lr = scheduler.get_last_lr()[0]
        scheduler.step()

        epoch_train_loss = train_loss_total / total_train_samples if total_train_samples > 0 else 0.0
        epoch_train_dice = float(np.mean(train_dices)) if train_dices else 0.0
        final_train_dice = epoch_train_dice

        # Evaluate on Validation Set
        val_res = evaluate(model, val_loader, criterion, device)
        epoch_time = time.time() - t0

        # Checkpointing best & patience tracking
        is_best = False
        if val_res["dice"] > best_val_dice:
            best_val_dice = val_res["dice"]
            best_epoch = epoch
            patience_counter = 0
            is_best = True
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
                "val_dice": best_val_dice,
                "best_val_dice": best_val_dice,
                "best_epoch": best_epoch,
                "config": vars(args)
            }, best_pt_path)
        else:
            patience_counter += 1

        # Always save last.pt with full state and RNG states
        rng_states = {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "generator": train_generator.get_state() if train_generator is not None else None,
        }
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
            "val_dice": val_res["dice"],
            "best_val_dice": best_val_dice,
            "best_epoch": best_epoch,
            "patience_counter": patience_counter,
            "rng_states": rng_states,
            "config": vars(args)
        }, last_pt_path)

        # Log to metrics.csv
        csv_writer.writerow([
            epoch,
            f"{epoch_train_loss:.4f}",
            f"{epoch_train_dice:.4f}",
            f"{val_res['loss']:.4f}",
            f"{val_res['dice']:.4f}",
            f"{val_res['iou']:.4f}",
            f"{val_res['precision']:.4f}",
            f"{val_res['recall']:.4f}",
            val_res["empty_preds"],
            f"{epoch_time:.2f}",
            f"{current_lr:.6e}"
        ])
        csv_file.flush()

        best_marker = " (*best)" if is_best else ""
        print(f"Epoch {epoch:02d}/{args.epochs:02d} [{epoch_time:.2f}s] - "
              f"train_loss: {epoch_train_loss:.4f} - train_dice: {epoch_train_dice:.4f} - "
              f"val_loss: {val_res['loss']:.4f} - val_dice: {val_res['dice']:.4f} - "
              f"val_iou: {val_res['iou']:.4f} - val_prec: {val_res['precision']:.4f} - "
              f"val_rec: {val_res['recall']:.4f} - val_empty: {val_res['empty_preds']} - "
              f"lr: {current_lr:.2e}{best_marker}", flush=True)

        # Optional test stop flag
        if args.stop_after_epoch is not None and epoch >= args.stop_after_epoch:
            print(f"Stopping training after epoch {epoch} as requested by --stop_after_epoch.")
            break

        # Early stopping check
        if patience_counter >= args.patience:
            print(f"Early stopping triggered at epoch {epoch}: no improvement in val Dice for {args.patience} epochs.")
            completed_normally = True
            break

        if epoch == args.epochs:
            completed_normally = True

    csv_file.close()

    if torch.cuda.is_available():
        peak_alloc = torch.cuda.max_memory_allocated() / (1024 ** 2)
        peak_res = torch.cuda.max_memory_reserved() / (1024 ** 2)
        print(f"Peak CUDA Memory Allocated: {peak_alloc:.2f} MB ({peak_alloc / 1024:.2f} GB)")
        print(f"Peak CUDA Memory Reserved : {peak_res:.2f} MB ({peak_res / 1024:.2f} GB)")

    # =========================================================================
    # POST-TRAINING COMPLETION & RUN_COMPLETE.json
    # =========================================================================
    if completed_normally and os.path.exists(best_pt_path):
        best_pt_sha = compute_file_sha256(best_pt_path)
        run_complete_info = {
            "final_epoch": epoch,
            "best_epoch": best_epoch,
            "best_val_dice": float(best_val_dice),
            "best_pt_sha256": best_pt_sha,
            "completed_at": datetime.now().isoformat()
        }
        with open(os.path.join(run_dir, "RUN_COMPLETE.json"), "w", encoding="utf-8") as f:
            json.dump(run_complete_info, f, indent=2)

        print("-" * 105)
        print(f"Loading best checkpoint from: {best_pt_path} (epoch {best_epoch}, val_dice: {best_val_dice:.4f})")
        checkpoint = torch.load(best_pt_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        # Load splits metadata for size_tercile lookup
        splits_csv_path = os.path.join("data", "splits", "splits.csv")
        tercile_lookup = {}
        if os.path.exists(splits_csv_path):
            with open(splits_csv_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    tercile_lookup[str(row["stem"])] = row.get("size_tercile", "unknown")

        # Evaluate all validation samples individually
        val_records = []
        with torch.no_grad():
            for i in range(len(val_ds)):
                sample = val_ds[i]
                stem = str(sample["stem"])
                img_tensor = sample["image"].unsqueeze(0).to(device)
                mask_tensor = sample["mask"].unsqueeze(0).to(device)

                with torch.amp.autocast("cuda"):
                    logit = model(img_tensor)
                    prob = torch.sigmoid(logit)

                pred_bin = (prob[0, 0] >= 0.5).to(torch.uint8).cpu().numpy()
                gt_bin = (mask_tensor[0, 0] >= 0.5).to(torch.uint8).cpu().numpy()

                m = compute_sample_metrics(pred_bin, gt_bin)
                rec = {
                    "stem": stem,
                    "dice": m["dice"],
                    "iou": m["iou"],
                    "precision": m["precision"],
                    "recall": m["recall"],
                    "pred_area": m["pred_area"],
                    "gt_area": m["gt_area"],
                    "touches_border": sample["touches_border"],
                    "size_tercile": tercile_lookup.get(stem, "unknown"),
                    "raw_h": sample["raw_h"],
                    "raw_w": sample["raw_w"],
                    "pred_bin": pred_bin,
                    "gt_bin": gt_bin
                }
                val_records.append(rec)

        # Save val_preds_best.csv
        preds_csv_path = os.path.join(run_dir, "val_preds_best.csv")
        with open(preds_csv_path, "w", newline="", encoding="utf-8") as f:
            fieldnames = [
                "stem", "dice", "iou", "precision", "recall",
                "pred_area", "gt_area", "touches_border",
                "size_tercile", "raw_h", "raw_w"
            ]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for r in val_records:
                row_dict = {k: r[k] for k in fieldnames}
                row_dict["dice"] = f"{r['dice']:.6f}"
                row_dict["iou"] = f"{r['iou']:.6f}"
                row_dict["precision"] = f"{r['precision']:.6f}"
                row_dict["recall"] = f"{r['recall']:.6f}"
                writer.writerow(row_dict)

        print(f"Saved best validation predictions to: {preds_csv_path}")

        # Generate val_overlay_best.png (12 images: 4 best, 4 worst, 4 random)
        sorted_by_dice = sorted(val_records, key=lambda x: x["dice"], reverse=True)
        N = len(sorted_by_dice)

        if N >= 12:
            best_4 = [(r, "Best") for r in sorted_by_dice[:4]]
            worst_4 = [(r, "Worst") for r in sorted_by_dice[-4:]]
            remaining_records = sorted_by_dice[4:-4]
            rng = random.Random(args.seed)
            random_4 = [(r, "Random") for r in rng.sample(remaining_records, 4)]
            selected_12 = best_4 + worst_4 + random_4
        else:
            selected_12 = [(r, f"Idx_{i}") for i, r in enumerate(sorted_by_dice[:12])]

        fig, axes = plt.subplots(3, 4, figsize=(16, 12))
        axes_flat = axes.flatten()

        for idx, (rec, category) in enumerate(selected_12):
            ax = axes_flat[idx]
            stem = rec["stem"]
            img_path = os.path.join("data", "processed_v2", f"size_{args.size}", "images", f"{stem}.png")
            img_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
            if img_bgr is None:
                img_rgb = np.zeros((args.size, args.size, 3), dtype=np.uint8)
            else:
                img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

            overlay = img_rgb.copy()
            contours_gt, _ = cv2.findContours(rec["gt_bin"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay, contours_gt, -1, (0, 255, 0), 2)

            contours_pred, _ = cv2.findContours(rec["pred_bin"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay, contours_pred, -1, (255, 0, 0), 2)

            ax.imshow(overlay)
            ax.set_title(
                f"[{category}] Stem: {stem}\n"
                f"Dice: {rec['dice']:.3f} | IoU: {rec['iou']:.3f}\n"
                f"GT: {rec['gt_area']}px | Pred: {rec['pred_area']}px",
                fontsize=9
            )
            ax.axis("off")

        plt.suptitle(
            f"Validation Predictions Overlay - Run: {args.run_name} (best.pt, Epoch {best_epoch})\n"
            f"Green = Ground Truth Contour | Red = Prediction Contour",
            fontsize=13, y=0.99
        )
        plt.tight_layout()
        overlay_path = os.path.join(run_dir, "val_overlay_best.png")
        plt.savefig(overlay_path, dpi=150, bbox_inches="tight")
        plt.close()

        print(f"Saved validation overlay preview to: {overlay_path}")

        all_dices = [r["dice"] for r in val_records]
        all_ious = [r["iou"] for r in val_records]
        all_precs = [r["precision"] for r in val_records]
        all_recs = [r["recall"] for r in val_records]
        empty_count = sum(1 for r in val_records if r["pred_area"] == 0)

        print("=" * 75)
        print(f"TRAINING SUMMARY: {args.run_name}")
        print("=" * 75)
        print(f"Best Epoch        : {best_epoch}")
        print(f"Best Val Mean Dice: {np.mean(all_dices):.4f}")
        print(f"Best Val Mean IoU : {np.mean(all_ious):.4f}")
        print(f"Best Val Precision: {np.mean(all_precs):.4f}")
        print(f"Best Val Recall   : {np.mean(all_recs):.4f}")
        print(f"Val Empty Preds   : {empty_count} / {len(val_records)}")
        print(f"Final Train Dice  : {final_train_dice:.4f}")
        print("=" * 75)


if __name__ == "__main__":
    main()
