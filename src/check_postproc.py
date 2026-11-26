"""
src/check_postproc.py: Zero-retraining post-processing evaluation on Fold 1 validation set.

Evaluates:
1. Raw baseline (prob >= 0.50)
2. Threshold sweep: prob in {0.35, 0.40, 0.45, 0.50, 0.55, 0.60}
3. Largest connected component only (prob >= 0.50)
4. Remove components < 15 px (prob >= 0.50)

Outputs: reports/val_postproc_check.txt
"""

import os
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import cv2
import numpy as np
import scipy.ndimage as ndi
import torch
import segmentation_models_pytorch as smp

from src.dataset import CSDDataset


def compute_sample_metrics(pred_bin: np.ndarray, gt_bin: np.ndarray, eps: float = 1e-7) -> dict:
    pred_area = int(pred_bin.sum())
    gt_area = int(gt_bin.sum())
    tp = int((pred_bin & gt_bin).sum())

    if pred_area == 0:
        dice = 0.0
        iou = 0.0
        is_empty = True
    elif tp == 0:
        dice = 0.0
        iou = 0.0
        is_empty = False
    else:
        dice = (2.0 * tp) / (pred_area + gt_area + eps)
        iou = tp / (pred_area + gt_area - tp + eps)
        is_empty = False

    return {
        "dice": float(dice),
        "iou": float(iou),
        "pred_area": pred_area,
        "gt_area": gt_area,
        "is_empty": is_empty
    }


def compute_hd95(gt_bin: np.ndarray, pred_bin: np.ndarray) -> float:
    gt_bool = gt_bin.astype(bool)
    pred_bool = pred_bin.astype(bool)
    if gt_bool.sum() == 0 or pred_bool.sum() == 0:
        return np.nan

    struct = ndi.generate_binary_structure(2, 1)
    boundary_gt = gt_bool ^ ndi.binary_erosion(gt_bool, structure=struct)
    boundary_pred = pred_bool ^ ndi.binary_erosion(pred_bool, structure=struct)

    if boundary_gt.sum() == 0 or boundary_pred.sum() == 0:
        return np.nan

    dt_gt = ndi.distance_transform_edt(~boundary_gt)
    dt_pred = ndi.distance_transform_edt(~boundary_pred)

    dists_pred_to_gt = dt_gt[boundary_pred]
    dists_gt_to_pred = dt_pred[boundary_gt]

    all_dists = np.concatenate([dists_pred_to_gt, dists_gt_to_pred])
    return float(np.percentile(all_dists, 95))


def count_fp_components(gt_bin: np.ndarray, pred_bin: np.ndarray, iou_thresh: float = 0.1) -> int:
    num_labels_gt, labels_gt, _, _ = cv2.connectedComponentsWithStats(gt_bin.astype(np.uint8), connectivity=8)
    num_labels_pred, labels_pred, _, _ = cv2.connectedComponentsWithStats(pred_bin.astype(np.uint8), connectivity=8)

    n_gt = num_labels_gt - 1
    n_pred = num_labels_pred - 1

    if n_pred == 0:
        return 0
    if n_gt == 0:
        return n_pred

    gt_masks = [(labels_gt == lbl) for lbl in range(1, num_labels_gt)]
    pred_masks = [(labels_pred == lbl) for lbl in range(1, num_labels_pred)]

    fp_count = 0
    for p_m in pred_masks:
        max_iou = 0.0
        for g_m in gt_masks:
            inter = int((p_m & g_m).sum())
            union = int((p_m | g_m).sum())
            iou = inter / union if union > 0 else 0.0
            if iou > max_iou:
                max_iou = iou
        if max_iou < iou_thresh:
            fp_count += 1

    return fp_count


def apply_largest_cc(pred_bin: np.ndarray) -> np.ndarray:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(pred_bin.astype(np.uint8), connectivity=8)
    if num_labels <= 1:
        return np.zeros_like(pred_bin)
    largest_lbl = 1
    max_area = stats[1, cv2.CC_STAT_AREA]
    for lbl in range(2, num_labels):
        area = stats[lbl, cv2.CC_STAT_AREA]
        if area > max_area:
            max_area = area
            largest_lbl = lbl
    return (labels == largest_lbl).astype(np.uint8)


def apply_remove_small(pred_bin: np.ndarray, min_area: int = 15) -> np.ndarray:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(pred_bin.astype(np.uint8), connectivity=8)
    if num_labels <= 1:
        return np.zeros_like(pred_bin)
    out = np.zeros_like(pred_bin)
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= min_area:
            out[labels == lbl] = 1
    return out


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

    # Precompute probability maps and ground truths
    print(f"Extracting raw probability maps for all {len(val_ds)} validation images...")
    cached_data = []
    with torch.no_grad():
        for i in range(len(val_ds)):
            sample = val_ds[i]
            img_tensor = sample["image"].unsqueeze(0).to(device)
            mask_tensor = sample["mask"].unsqueeze(0).to(device)

            with torch.amp.autocast("cuda"):
                logit = model(img_tensor)
                prob = torch.sigmoid(logit)

            prob_map = prob[0, 0].cpu().numpy()
            gt_bin = (mask_tensor[0, 0] >= 0.5).to(torch.uint8).cpu().numpy()

            cached_data.append({
                "stem": sample["stem"],
                "prob": prob_map,
                "gt_bin": gt_bin
            })

    # Define test configurations
    configs = [
        ("Baseline (prob >= 0.50)", lambda p: (p >= 0.50).astype(np.uint8)),
        ("Threshold (prob >= 0.35)", lambda p: (p >= 0.35).astype(np.uint8)),
        ("Threshold (prob >= 0.40)", lambda p: (p >= 0.40).astype(np.uint8)),
        ("Threshold (prob >= 0.45)", lambda p: (p >= 0.45).astype(np.uint8)),
        ("Threshold (prob >= 0.50)", lambda p: (p >= 0.50).astype(np.uint8)),
        ("Threshold (prob >= 0.55)", lambda p: (p >= 0.55).astype(np.uint8)),
        ("Threshold (prob >= 0.60)", lambda p: (p >= 0.60).astype(np.uint8)),
        ("Largest CC only (prob >= 0.50)", lambda p: apply_largest_cc((p >= 0.50).astype(np.uint8))),
        ("Remove CC < 15 px (prob >= 0.50)", lambda p: apply_remove_small((p >= 0.50).astype(np.uint8), min_area=15)),
    ]

    results_table = []
    print("\nRunning post-processing sweeps...")
    for name, fn in configs:
        dices, ious, hd95s = [], [], []
        empty_count = 0
        total_fp = 0

        for item in cached_data:
            pred_bin = fn(item["prob"])
            gt_bin = item["gt_bin"]

            m = compute_sample_metrics(pred_bin, gt_bin)
            hd = compute_hd95(gt_bin, pred_bin)
            fp = count_fp_components(gt_bin, pred_bin, iou_thresh=0.1)

            dices.append(m["dice"])
            ious.append(m["iou"])
            if not np.isnan(hd):
                hd95s.append(hd)
            if m["is_empty"]:
                empty_count += 1
            total_fp += fp

        mean_dice = np.mean(dices)
        median_dice = np.median(dices)
        mean_iou = np.mean(ious)
        mean_hd = np.mean(hd95s) if hd95s else np.nan
        median_hd = np.median(hd95s) if hd95s else np.nan

        results_table.append({
            "name": name,
            "mean_dice": mean_dice,
            "median_dice": median_dice,
            "mean_iou": mean_iou,
            "mean_hd": mean_hd,
            "median_hd": median_hd,
            "empty": empty_count,
            "total_fp": total_fp,
            "total_samples": len(cached_data)
        })

    # Format report
    out_lines = []
    out_lines.append("=" * 105)
    out_lines.append("     ZERO-RETRAINING POST-PROCESSING EVALUATION (FOLD 1 VALIDATION, N=84)")
    out_lines.append("=" * 105)
    header_str = (
        f"{'Setting':<35} | {'Mean Dice':<9} | {'Med Dice':<8} | {'Mean IoU':<8} | "
        f"{'HD95 Mean':<9} | {'HD95 Med':<8} | {'Empty':<6} | {'FP Comps'}"
    )
    out_lines.append(header_str)
    out_lines.append("-" * 105)

    for r in results_table:
        line_str = (
            f"{r['name']:<35} | {r['mean_dice']:<9.4f} | {r['median_dice']:<8.4f} | {r['mean_iou']:<8.4f} | "
            f"{r['mean_hd']:<9.4f} | {r['median_hd']:<8.4f} | {r['empty']:<6} | {r['total_fp']}"
        )
        out_lines.append(line_str)
    out_lines.append("=" * 105)

    report_content = "\n".join(out_lines)
    txt_path = os.path.join(reports_dir, "val_postproc_check.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(report_content + "\n")

    print(f"\nSaved post-processing check table to: {txt_path}\n")
    print(report_content)


if __name__ == "__main__":
    main()
