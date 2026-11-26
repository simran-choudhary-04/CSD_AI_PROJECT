"""
src/inspect_failures.py: Diagnostic failure visualization for Fold 1 validation set.

Targets images meeting any of the following criteria:
(a) Dice < 0.1
(b) Raw dimensions 598 x 910
(c) Raw dimensions 549 x 729

Generates reports/val_failure_diagnostics.png showing 256x256 image with:
- GT contour (green)
- Pred contour (red)
- Subplot title: Stem ID | Raw HxW | Dice | GT px vs Pred px | #Pred Components | Failure Group
"""

import os
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import csv
import cv2
import numpy as np
import matplotlib.pyplot as plt
import torch
import segmentation_models_pytorch as smp

from src.dataset import CSDDataset


def compute_sample_metrics(pred_bin: np.ndarray, gt_bin: np.ndarray, eps: float = 1e-7) -> dict:
    pred_area = int(pred_bin.sum())
    gt_area = int(gt_bin.sum())
    tp = int((pred_bin & gt_bin).sum())

    if pred_area == 0 or tp == 0:
        dice = 0.0
        iou = 0.0
    else:
        dice = (2.0 * tp) / (pred_area + gt_area + eps)
        iou = tp / (pred_area + gt_area - tp + eps)

    return {
        "dice": float(dice),
        "iou": float(iou),
        "pred_area": pred_area,
        "gt_area": gt_area,
    }


def main():
    run_dir = "runs/f1_unet_r34_256_s42"
    ckpt_path = os.path.join(run_dir, "best.pt")
    reports_dir = "reports"
    os.makedirs(reports_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading model from {ckpt_path} onto {device}...")

    model = smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    # Load validation split dataset
    split_file = os.path.join("data", "splits", "split_v1.json")
    val_ds = CSDDataset(split_json=split_file, role="val", fold=1, size=256, augment=False, hflip_p=0.0)

    # First pass: find target failure stems
    print("Evaluating validation samples to identify failure clusters...")
    eval_csv_path = os.path.join(reports_dir, "eval_f1_unet_r34_256_s42_val_per_image.csv")
    reasons_lookup = {}

    if os.path.exists(eval_csv_path):
        with open(eval_csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                dice = float(r["dice"])
                rh = int(r["raw_h"])
                rw = int(r["raw_w"])
                reasons = []
                if dice < 0.1:
                    reasons.append("Dice<0.1")
                if rh == 598 and rw == 910:
                    reasons.append("598x910")
                if rh == 549 and rw == 729:
                    reasons.append("549x729")
                if reasons:
                    reasons_lookup[r["stem"]] = "/".join(reasons)

    print(f"Total target failure images to visualize: {len(reasons_lookup)}")

    # Collect images and contours
    failure_items = []
    with torch.no_grad():
        for i in range(len(val_ds)):
            sample = val_ds[i]
            stem = str(sample["stem"])
            if stem not in reasons_lookup:
                continue

            img_tensor = sample["image"].unsqueeze(0).to(device)
            mask_tensor = sample["mask"].unsqueeze(0).to(device)

            with torch.amp.autocast("cuda"):
                logit = model(img_tensor)
                prob = torch.sigmoid(logit)

            pred_bin = (prob[0, 0] >= 0.5).to(torch.uint8).cpu().numpy()
            gt_bin = (mask_tensor[0, 0] >= 0.5).to(torch.uint8).cpu().numpy()

            m = compute_sample_metrics(pred_bin, gt_bin)

            # Count predicted components
            num_labels_pred, _, _, _ = cv2.connectedComponentsWithStats(pred_bin, connectivity=8)
            n_pred_comp = max(0, num_labels_pred - 1)

            # Load 256x256 image for display
            img_path = os.path.join("data", "processed_v2", "size_256", "images", f"{stem}.png")
            img_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
            img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB) if img_bgr is not None else np.zeros((256, 256, 3), dtype=np.uint8)

            overlay = img_rgb.copy()
            # Green contour for GT
            contours_gt, _ = cv2.findContours(gt_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay, contours_gt, -1, (0, 255, 0), 2)

            # Red contour for Prediction
            contours_pred, _ = cv2.findContours(pred_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(overlay, contours_pred, -1, (255, 0, 0), 2)

            failure_items.append({
                "stem": stem,
                "raw_h": sample["raw_h"],
                "raw_w": sample["raw_w"],
                "dice": m["dice"],
                "gt_area": m["gt_area"],
                "pred_area": m["pred_area"],
                "n_pred_comp": n_pred_comp,
                "failure_group": reasons_lookup[stem],
                "overlay": overlay
            })

    # Sort items by failure group then stem
    failure_items.sort(key=lambda x: (x["failure_group"], int(x["stem"]) if x["stem"].isdigit() else x["stem"]))

    # Plot 4x4 grid (16 slots for 13 items)
    n_items = len(failure_items)
    cols = 4
    rows = int(np.ceil(n_items / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(20, 5 * rows))
    axes_flat = axes.flatten()

    for idx in range(len(axes_flat)):
        ax = axes_flat[idx]
        if idx < n_items:
            item = failure_items[idx]
            ax.imshow(item["overlay"])
            title_text = (
                f"Stem {item['stem']} | {item['raw_h']}x{item['raw_w']}\n"
                f"Dice: {item['dice']:.3f} | GT: {item['gt_area']}px vs Pred: {item['pred_area']}px\n"
                f"Comps: {item['n_pred_comp']} | Group: {item['failure_group']}"
            )
            ax.set_title(title_text, fontsize=9.5, fontweight="bold")
            ax.axis("off")
        else:
            ax.axis("off")

    plt.suptitle(
        "Diagnostic Failure Visualization (Fold 1 Val, N=13)\n"
        "Green = Ground Truth Contour | Red = Predicted Contour (Threshold 0.5)",
        fontsize=14, y=0.99
    )
    plt.tight_layout()
    out_png = os.path.join(reports_dir, "val_failure_diagnostics.png")
    plt.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close()
    print(f"Saved diagnostic grid to: {out_png}")


if __name__ == "__main__":
    main()
