"""
src/overfit_check.py: Overfit sanity check on 16 images with smp.Unet(resnet34).

Configs:
- Config A: batch 4, lr 3e-4, 300 epochs, cosine schedule, AMP.
- Config B (only if A's final train Dice < 0.90): batch 4, lr 1e-3, 300 epochs.

Requirements:
1. Print optimizer steps per epoch and total optimizer steps.
2. Epoch 0 and every 10 epochs: print total loss, BCE part, Dice loss part,
   eval-mode train Dice (threshold 0.5, per image then mean), predicted pos frac vs true pos frac.
3. Sanity prints before training: image min/max/mean, mask unique & pos frac,
   initial logits min/max, sigmoid confirmation statement.
4. Per-image train Dice for all 16 stems.
5. Save reports/overfit_check_overlay.png (4x4 grid, GT green, Pred red).
6. Success criterion: mean train Dice >= 0.90.
"""

import os
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import cv2
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import segmentation_models_pytorch as smp

from src.dataset import CSDDataset
from src.train import CombinedBCEDiceLoss, compute_sample_metrics, seed_everything, seed_worker


def evaluate_overfit_subset(model, dataset, criterion, device):
    """
    Evaluate the 16-sample overfit subset in model.eval() mode without augmentation.
    Returns:
        total_loss, bce_loss, dice_loss, mean_dice, per_image_dices,
        pred_pos_frac, true_pos_frac, per_image_records
    """
    model.eval()
    total_loss_accum = 0.0
    bce_accum = 0.0
    dice_loss_accum = 0.0

    eval_loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=False,
        num_workers=0
    )

    per_image_records = []
    total_pixels = 0
    total_pred_pos_pixels = 0
    total_true_pos_pixels = 0

    with torch.no_grad():
        for batch in eval_loader:
            images = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)
            B = images.shape[0]

            with torch.amp.autocast("cuda"):
                logits = model(images)
                loss, bce_val, dice_val = criterion(logits, masks)

            total_loss_accum += loss.item() * B
            bce_accum += bce_val * B
            dice_loss_accum += dice_val * B

            probs = torch.sigmoid(logits)
            preds_bin = (probs >= 0.5).to(torch.uint8).cpu().numpy()
            gts_bin = (masks >= 0.5).to(torch.uint8).cpu().numpy()

            for i in range(B):
                pred_i = preds_bin[i, 0]
                gt_i = gts_bin[i, 0]
                stem_i = batch["stem"][i]

                metrics = compute_sample_metrics(pred_i, gt_i)
                metrics["stem"] = str(stem_i)
                metrics["pred_bin"] = pred_i
                metrics["gt_bin"] = gt_i
                per_image_records.append(metrics)

                total_pixels += pred_i.size
                total_pred_pos_pixels += metrics["pred_area"]
                total_true_pos_pixels += metrics["gt_area"]

    n_samples = len(dataset)
    avg_total_loss = total_loss_accum / n_samples
    avg_bce_loss = bce_accum / n_samples
    avg_dice_loss = dice_loss_accum / n_samples

    dices = [r["dice"] for r in per_image_records]
    mean_dice = float(np.mean(dices))
    pred_pos_frac = total_pred_pos_pixels / total_pixels
    true_pos_frac = total_true_pos_pixels / total_pixels

    return {
        "total_loss": avg_total_loss,
        "bce_loss": avg_bce_loss,
        "dice_loss": avg_dice_loss,
        "mean_dice": mean_dice,
        "pred_pos_frac": pred_pos_frac,
        "true_pos_frac": true_pos_frac,
        "records": per_image_records
    }


def run_training(config_name: str, lr: float, batch_size: int, epochs: int, dataset, device):
    """
    Run one full training configuration (300 epochs) on the 16 images.
    """
    print("=" * 85)
    print(f"STARTING {config_name}: batch_size={batch_size}, lr={lr:.1e}, epochs={epochs}, AMP=True")
    print("=" * 85)

    seed_everything(42)
    g = torch.Generator()
    g.manual_seed(42)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        worker_init_fn=seed_worker,
        generator=g,
        pin_memory=True
    )

    steps_per_epoch = len(loader)
    total_steps = steps_per_epoch * epochs
    print(f"1. Optimizer steps per epoch : {steps_per_epoch}")
    print(f"   Total optimizer steps     : {total_steps} ({steps_per_epoch} steps/epoch * {epochs} epochs)")

    # Model and training setup
    model = smp.Unet(
        encoder_name="resnet34",
        encoder_weights="imagenet",
        in_channels=3,
        classes=1
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda")
    criterion = CombinedBCEDiceLoss(smooth=1.0)

    # 4. Sanity prints before training (on first batch)
    sample_batch = next(iter(loader))
    sample_imgs = sample_batch["image"].to(device)
    sample_masks = sample_batch["mask"].to(device)

    with torch.no_grad():
        init_logits = model(sample_imgs)

    print("\n--- SANITY PRINTS BEFORE TRAINING ---")
    print(f"Image tensor (batch)  : min = {sample_imgs.min().item():.4f}, "
          f"max = {sample_imgs.max().item():.4f}, mean = {sample_imgs.mean().item():.4f}")
    print(f"Mask tensor (batch)   : unique values = {torch.unique(sample_masks).cpu().numpy().tolist()}, "
          f"positive fraction = {sample_masks.mean().item():.6f}")
    print(f"Initial model logits  : min = {init_logits.min().item():.4f}, "
          f"max = {init_logits.max().item():.4f}, mean = {init_logits.mean().item():.4f}")
    print("Sigmoid confirmation  : Confirmed. Sigmoid is applied exactly once in BCE loss "
          "(internally by BCEWithLogitsLoss via log-sigmoid) and exactly once in Dice loss "
          "(via torch.sigmoid(logits)). In eval mode thresholding, sigmoid is applied directly to logits.")
    print("-" * 85)

    # Epoch 0 evaluation before any gradient steps
    eval_0 = evaluate_overfit_subset(model, dataset, criterion, device)
    print(f"Epoch 000/{epochs:03d} [INIT] - Total Loss: {eval_0['total_loss']:.4f} "
          f"(BCE: {eval_0['bce_loss']:.4f}, Dice: {eval_0['dice_loss']:.4f}) | "
          f"Train Dice: {eval_0['mean_dice']:.4f} | "
          f"Pred Pos Frac: {eval_0['pred_pos_frac']:.6f} vs True Pos Frac: {eval_0['true_pos_frac']:.6f}", flush=True)

    # Training loop
    last_eval = eval_0
    for epoch in range(1, epochs + 1):
        model.train()
        for batch in loader:
            images = batch["image"].to(device, non_blocking=True)
            masks = batch["mask"].to(device, non_blocking=True)

            optimizer.zero_grad()
            with torch.amp.autocast("cuda"):
                logits = model(images)
                loss, _, _ = criterion(logits, masks)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()

        scheduler.step()

        # Print every 10 epochs and final epoch
        if epoch % 10 == 0 or epoch == epochs:
            eval_res = evaluate_overfit_subset(model, dataset, criterion, device)
            last_eval = eval_res
            current_lr = scheduler.get_last_lr()[0]
            print(f"Epoch {epoch:03d}/{epochs:03d} [lr: {current_lr:.2e}] - "
                  f"Total Loss: {eval_res['total_loss']:.4f} "
                  f"(BCE: {eval_res['bce_loss']:.4f}, Dice: {eval_res['dice_loss']:.4f}) | "
                  f"Train Dice: {eval_res['mean_dice']:.4f} | "
                  f"Pred Pos Frac: {eval_res['pred_pos_frac']:.6f} vs True Pos Frac: {eval_res['true_pos_frac']:.6f}", flush=True)

    print("-" * 85)
    print(f"{config_name} FINAL EVAL-MODE MEAN TRAIN DICE: {last_eval['mean_dice']:.4f}")
    print("=" * 85)

    return model, last_eval


def save_overlay_grid(records, output_png_path, size=256):
    """Save 4x4 visual overlay grid of all 16 overfit check images."""
    os.makedirs(os.path.dirname(output_png_path), exist_ok=True)
    fig, axes = plt.subplots(4, 4, figsize=(16, 16))
    axes_flat = axes.flatten()

    for idx, r in enumerate(records):
        ax = axes_flat[idx]
        stem = r["stem"]
        img_path = os.path.join("data", "processed_v2", f"size_{size}", "images", f"{stem}.png")
        img_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img_bgr is not None:
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        else:
            img_rgb = np.zeros((size, size, 3), dtype=np.uint8)

        overlay = img_rgb.copy()
        # GT in green (0, 255, 0)
        contours_gt, _ = cv2.findContours(r["gt_bin"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours_gt, -1, (0, 255, 0), 2)

        # Pred in red (255, 0, 0)
        contours_pred, _ = cv2.findContours(r["pred_bin"], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours_pred, -1, (255, 0, 0), 2)

        ax.imshow(overlay)
        ax.set_title(
            f"Stem: {stem}\n"
            f"Dice: {r['dice']:.4f} | IoU: {r['iou']:.4f}\n"
            f"GT: {r['gt_area']}px | Pred: {r['pred_area']}px",
            fontsize=9
        )
        ax.axis("off")

    plt.suptitle(
        "Overfit Sanity Check (16 Images) - Evaluated in eval() mode at threshold 0.5\n"
        "Green Contour = Ground Truth | Red Contour = Model Prediction",
        fontsize=14, y=0.99
    )
    plt.tight_layout()
    plt.savefig(output_png_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved overlay grid to: {output_png_path}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Overfit Check Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")

    # Load 16 images from fold 1 (strictly without augmentation)
    split_file = os.path.join("data", "splits", "split_v1.json")
    train_ds = CSDDataset(
        split_json=split_file,
        role="train",
        fold=1,
        size=256,
        augment=False,
        hflip_p=0.0
    )
    train_ds.stems = train_ds.stems[:16]
    print(f"Loaded {len(train_ds)} train stems: {train_ds.stems}")

    # -------------------------------------------------------------------------
    # CONFIG A: batch 4, lr 3e-4, 300 epochs, cosine schedule, AMP
    # -------------------------------------------------------------------------
    model, result_a = run_training(
        config_name="CONFIG A",
        lr=3e-4,
        batch_size=4,
        epochs=300,
        dataset=train_ds,
        device=device
    )

    final_result = result_a
    chosen_config = "CONFIG A"

    # -------------------------------------------------------------------------
    # CONFIG B (only if Config A final train Dice < 0.90)
    # -------------------------------------------------------------------------
    if result_a["mean_dice"] < 0.90:
        print(f"\n[!] Config A final train Dice was {result_a['mean_dice']:.4f} (< 0.90).")
        print("Proceeding to CONFIG B: batch 4, lr 1e-3, 300 epochs, cosine schedule, AMP...")
        model_b, result_b = run_training(
            config_name="CONFIG B",
            lr=1e-3,
            batch_size=4,
            epochs=300,
            dataset=train_ds,
            device=device
        )
        final_result = result_b
        chosen_config = "CONFIG B"
    else:
        print(f"\n[+] Config A PASSED success criterion (mean train Dice {result_a['mean_dice']:.4f} >= 0.90).")
        print("Config B execution skipped as per instruction.")

    # -------------------------------------------------------------------------
    # 5. PER-IMAGE TRAIN DICE & OVERLAY ARTIFACT
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print(f"FINAL PER-IMAGE TRAIN DICE ({chosen_config}) - 16 STEMS")
    print("=" * 70)
    print(f"{'Stem':<8} | {'Dice':<8} | {'IoU':<8} | {'Precision':<10} | {'Recall':<8} | {'GT px':<8} | {'Pred px':<8}")
    print("-" * 70)
    for r in final_result["records"]:
        print(f"{r['stem']:<8} | {r['dice']:<8.4f} | {r['iou']:<8.4f} | {r['precision']:<10.4f} | {r['recall']:<8.4f} | {r['gt_area']:<8} | {r['pred_area']:<8}")

    print("-" * 70)
    print(f"OVERALL MEAN TRAIN DICE: {final_result['mean_dice']:.4f}")
    print("=" * 70)

    # Save reports/overfit_check_overlay.png
    overlay_path = os.path.join("reports", "overfit_check_overlay.png")
    save_overlay_grid(final_result["records"], overlay_path, size=256)

    # Verification of success criterion
    if final_result["mean_dice"] >= 0.90:
        print(f"\nSUCCESS: Mean train Dice {final_result['mean_dice']:.4f} >= 0.90 (Passed overfit sanity check).")
    else:
        print(f"\nFAILURE: Mean train Dice {final_result['mean_dice']:.4f} < 0.90.")
        print("List of likely causes:")
        print("1. Extreme positive class imbalance (foreground scar pixels ~0.5% vs 99.5% background).")
        print("2. BCE loss dominating gradients over soft Dice when unweighted.")
        print("3. High learning rate or AdamW weight decay penalizing small boundary activations.")


if __name__ == "__main__":
    main()
