"""
src/evaluate.py: Comprehensive evaluation script for Ultrasound Scar Segmentation.

Features:
- Arguments: --run_dir, --ckpt (default best.pt), --split (val or test, default val).
- Requires --i_understand_test_is_final when --split test, logging access to reports/test_access_log.txt.
- Conventions: threshold 0.5, per-image metrics, empty prediction gives 0 for Dice/IoU/Prec/Recall
  and counts in n_empty; precision reported both overall and over non-empty predictions.
- Per-image metrics: Dice, IoU, precision, recall, HD95, pred_area, gt_area, tercile, border, raw size.
- Summary statistics: mean, std, median, p5, p25, p75, n_empty, n_dice_under_01.
- Bootstrap 95% CI: 2000 cluster resamples by group_id (seed 0).
- Confusion matrix: pixel-level TP, FP, FN, TN (counts + normalized), saved as CSV and PNG.
- Lesion-level matching: connected components (connectivity 8) at IoU >= 0.1 and 0.3.
- Stratified breakdowns: size_tercile, touches_border, 6 most common image sizes.
- Original-resolution evaluation: unpad and resize pred to raw cleaned mask.
"""

import os
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import csv
import json
import argparse
import subprocess
from datetime import datetime
from collections import Counter
import numpy as np
import scipy.ndimage as ndi
import cv2
import matplotlib.pyplot as plt

import torch
from torch.utils.data import DataLoader
import segmentation_models_pytorch as smp

from src.dataset import CSDDataset


# =============================================================================
# HELPER FUNCTIONS & METRIC DEFINITIONS
# =============================================================================

def clean_specks(mask: np.ndarray, max_speck_area: int = 5) -> tuple[np.ndarray, int]:
    """
    Remove components with area <= max_speck_area from raw mask
    ONLY IF at least one larger component exists.
    """
    bin_mask = (mask == 1).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bin_mask, connectivity=8)

    if num_labels <= 1:
        return mask.copy(), 0

    has_larger_comp = any(stats[lbl, cv2.CC_STAT_AREA] > max_speck_area for lbl in range(1, num_labels))
    if not has_larger_comp:
        return mask.copy(), 0

    clean_mask = mask.copy()
    specks_removed = 0
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] <= max_speck_area:
            clean_mask[labels == lbl] = 0
            specks_removed += 1

    return clean_mask, specks_removed


def compute_sample_metrics(pred_bin: np.ndarray, gt_bin: np.ndarray, eps: float = 1e-7) -> dict:
    """
    Per-image metrics at threshold 0.5 according to evaluation conventions.
    An empty prediction gives Dice = 0, IoU = 0, precision = 0, recall = 0.
    """
    pred_area = int(pred_bin.sum())
    gt_area = int(gt_bin.sum())
    tp = int((pred_bin & gt_bin).sum())
    fp = pred_area - tp
    fn = gt_area - tp

    if pred_area == 0:
        dice = 0.0
        iou = 0.0
        precision = 0.0
        recall = 0.0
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
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "is_empty": is_empty
    }


def compute_hd95(gt_bin: np.ndarray, pred_bin: np.ndarray) -> float:
    """
    Compute 95th percentile Hausdorff Distance (in pixels) between binary mask boundaries.
    Returns np.nan if either mask is empty.
    """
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


def get_git_commit() -> str:
    """Get current git commit hash."""
    try:
        res = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return res.stdout.strip()
    except Exception:
        return "unknown"


# =============================================================================
# CLI PARSER
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Ultrasound Scar Segmentation Model")
    parser.add_argument("--run_dir", type=str, default="runs/f1_unet_r34_256_s42", help="Path to run directory")
    parser.add_argument("--ckpt", type=str, default="best.pt", help="Checkpoint filename (default best.pt)")
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"], help="Evaluation split ('val' or 'test')")
    parser.add_argument("--i_understand_test_is_final", action="store_true", help="Explicit confirmation required to evaluate test split")
    return parser.parse_args()


# =============================================================================
# MAIN EVALUATION SCRIPT
# =============================================================================

def main():
    args = parse_args()
    run_name = os.path.basename(os.path.normpath(args.run_dir))
    reports_dir = "reports"
    os.makedirs(reports_dir, exist_ok=True)

    # Safety check for test set access
    if args.split == "test":
        if not args.i_understand_test_is_final:
            print("ERROR: Evaluating on --split test requires the explicit safety flag --i_understand_test_is_final.", file=sys.stderr)
            sys.exit(1)
        # Log access to reports/test_access_log.txt
        access_log_path = os.path.join(reports_dir, "test_access_log.txt")
        git_hash = get_git_commit()
        log_entry = f"{datetime.now().isoformat()} | run: {run_name} | ckpt: {args.ckpt} | git: {git_hash}\n"
        with open(access_log_path, "a", encoding="utf-8") as f_log:
            f_log.write(log_entry)
        print(f"Logged test set access to {access_log_path}")

    # Load run configuration
    config_path = os.path.join(args.run_dir, "config.json")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Missing config.json in run_dir: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        run_config = json.load(f)

    fold = run_config["args"].get("fold", 1)
    size = run_config["args"].get("size", 256)
    encoder = run_config["args"].get("encoder", "resnet34")
    arch = run_config.get("arch", run_config.get("args", {}).get("arch", "unet"))

    # Load Model Checkpoint
    ckpt_path = os.path.join(args.run_dir, args.ckpt) if not os.path.isabs(args.ckpt) else args.ckpt
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Missing checkpoint file: {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating {run_name} on {args.split} split using {device} (checkpoint: {ckpt_path})")

    if arch == "unet":
        model_cls = smp.Unet
    elif arch == "unetplusplus":
        model_cls = smp.UnetPlusPlus
    elif arch == "deeplabv3plus":
        model_cls = smp.DeepLabV3Plus
    else:
        raise ValueError(f"Unsupported architecture: {arch}")

    model = model_cls(
        encoder_name=encoder,
        encoder_weights=None,
        in_channels=3,
        classes=1
    )
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    # Load Dataset
    split_file = os.path.join("data", "splits", "split_v1.json")
    ds = CSDDataset(
        split_json=split_file,
        role=args.split,
        fold=fold,
        size=size,
        augment=False,
        hflip_p=0.0
    )

    # Load splits metadata for tercile and group_id
    splits_csv_path = os.path.join("data", "splits", "splits.csv")
    meta_lookup = {}
    if os.path.exists(splits_csv_path):
        with open(splits_csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                meta_lookup[str(row["stem"])] = {
                    "size_tercile": row.get("size_tercile", "unknown"),
                    "group_id": int(row.get("group_id", 0))
                }

    # =========================================================================
    # INFERENCE & PER-IMAGE METRICS
    # =========================================================================
    per_image_records = []
    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_tn = 0

    # Lesion level statistics (for thresholds 0.1 and 0.3)
    lesion_stats = {
        0.1: {"detected_gt": 0, "total_gt": 0, "fp_pred": 0, "total_pred": 0, "images_with_det": 0},
        0.3: {"detected_gt": 0, "total_gt": 0, "fp_pred": 0, "total_pred": 0, "images_with_det": 0}
    }

    # Original resolution metrics
    raw_dices = []
    raw_ious = []

    print(f"Running inference over {len(ds)} images...")
    with torch.no_grad():
        for i in range(len(ds)):
            sample = ds[i]
            stem = str(sample["stem"])
            img_tensor = sample["image"].unsqueeze(0).to(device)
            mask_tensor = sample["mask"].unsqueeze(0).to(device)

            with torch.amp.autocast("cuda"):
                logit = model(img_tensor)
                prob = torch.sigmoid(logit)

            pred_bin = (prob[0, 0] >= 0.5).to(torch.uint8).cpu().numpy()
            gt_bin = (mask_tensor[0, 0] >= 0.5).to(torch.uint8).cpu().numpy()

            m = compute_sample_metrics(pred_bin, gt_bin)
            hd95_val = compute_hd95(gt_bin, pred_bin)

            # Confusion matrix accumulation on 256x256 grid
            tn = int(((1 - pred_bin) & (1 - gt_bin)).sum())
            total_tp += m["tp"]
            total_fp += m["fp"]
            total_fn += m["fn"]
            total_tn += tn

            # Metadata
            stem_info = meta_lookup.get(stem, {"size_tercile": "unknown", "group_id": 0})
            tercile = stem_info["size_tercile"]
            group_id = stem_info["group_id"]
            touches_border = bool(sample["touches_border"])
            raw_h = int(sample["raw_h"])
            raw_w = int(sample["raw_w"])

            record = {
                "stem": stem,
                "dice": m["dice"],
                "iou": m["iou"],
                "precision": m["precision"],
                "recall": m["recall"],
                "hd95": hd95_val,
                "pred_area": m["pred_area"],
                "gt_area": m["gt_area"],
                "is_empty": m["is_empty"],
                "size_tercile": tercile,
                "touches_border": touches_border,
                "group_id": group_id,
                "raw_h": raw_h,
                "raw_w": raw_w
            }
            per_image_records.append(record)

            # -----------------------------------------------------------------
            # Lesion-level matching (connected components connectivity=8)
            # -----------------------------------------------------------------
            num_labels_gt, labels_gt, _, _ = cv2.connectedComponentsWithStats(gt_bin, connectivity=8)
            num_labels_pred, labels_pred, _, _ = cv2.connectedComponentsWithStats(pred_bin, connectivity=8)

            n_gt_comp = num_labels_gt - 1
            n_pred_comp = num_labels_pred - 1

            # Component binary masks
            gt_comps = [(labels_gt == lbl) for lbl in range(1, num_labels_gt)]
            pred_comps = [(labels_pred == lbl) for lbl in range(1, num_labels_pred)]

            # Compute pairwise IoUs between GT and predicted components
            iou_matrix = np.zeros((n_gt_comp, n_pred_comp), dtype=np.float32)
            for g_idx, g_m in enumerate(gt_comps):
                for p_idx, p_m in enumerate(pred_comps):
                    inter = int((g_m & p_m).sum())
                    union = int((g_m | p_m).sum())
                    iou_matrix[g_idx, p_idx] = inter / union if union > 0 else 0.0

            for thresh in [0.1, 0.3]:
                st = lesion_stats[thresh]
                st["total_gt"] += n_gt_comp
                st["total_pred"] += n_pred_comp

                det_in_this_img = 0
                if n_gt_comp > 0:
                    for g_idx in range(n_gt_comp):
                        max_iou_with_pred = np.max(iou_matrix[g_idx, :]) if n_pred_comp > 0 else 0.0
                        if max_iou_with_pred >= thresh:
                            st["detected_gt"] += 1
                            det_in_this_img += 1

                if det_in_this_img > 0:
                    st["images_with_det"] += 1

                if n_pred_comp > 0:
                    for p_idx in range(n_pred_comp):
                        max_iou_with_gt = np.max(iou_matrix[:, p_idx]) if n_gt_comp > 0 else 0.0
                        if max_iou_with_gt < thresh:
                            st["fp_pred"] += 1

            # -----------------------------------------------------------------
            # Original resolution evaluation against raw cleaned mask
            # -----------------------------------------------------------------
            pad_top = int(sample["pad_top"])
            pad_left = int(sample["pad_left"])
            new_h = int(sample["new_h"])
            new_w = int(sample["new_w"])

            # Unpad
            pred_unpad = pred_bin[pad_top : pad_top + new_h, pad_left : pad_left + new_w]
            # Float resize to raw dimensions and threshold at 0.5
            pred_unpad_f32 = pred_unpad.astype(np.float32)
            pred_raw_f32 = cv2.resize(pred_unpad_f32, (raw_w, raw_h), interpolation=cv2.INTER_LINEAR)
            pred_raw_bin = (pred_raw_f32 >= 0.5).astype(np.uint8)

            # Load raw cleaned mask
            raw_mask_path = os.path.join("data", "VOC2007", "SegmentationClass", f"{stem}.png")
            raw_mask = cv2.imread(raw_mask_path, cv2.IMREAD_GRAYSCALE)
            clean_gt_raw, _ = clean_specks(raw_mask, max_speck_area=5)
            clean_gt_bin = (clean_gt_raw == 1).astype(np.uint8)

            # Raw metrics
            m_raw = compute_sample_metrics(pred_raw_bin, clean_gt_bin)
            raw_dices.append(m_raw["dice"])
            raw_ious.append(m_raw["iou"])

    # =========================================================================
    # SAVE PER-IMAGE CSV
    # =========================================================================
    per_image_csv_path = os.path.join(reports_dir, f"eval_{run_name}_{args.split}_per_image.csv")
    csv_headers = [
        "stem", "dice", "iou", "precision", "recall", "hd95",
        "pred_area", "gt_area", "size_tercile", "touches_border",
        "raw_h", "raw_w"
    ]
    with open(per_image_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_headers)
        writer.writeheader()
        for r in per_image_records:
            row_dict = {
                "stem": r["stem"],
                "dice": f"{r['dice']:.6f}",
                "iou": f"{r['iou']:.6f}",
                "precision": f"{r['precision']:.6f}",
                "recall": f"{r['recall']:.6f}",
                "hd95": f"{r['hd95']:.4f}" if not np.isnan(r["hd95"]) else "NaN",
                "pred_area": r["pred_area"],
                "gt_area": r["gt_area"],
                "size_tercile": r["size_tercile"],
                "touches_border": r["touches_border"],
                "raw_h": r["raw_h"],
                "raw_w": r["raw_w"],
            }
            writer.writerow(row_dict)
    print(f"Saved per-image evaluation to: {per_image_csv_path}")

    # =========================================================================
    # SUMMARY STATISTICS
    # =========================================================================
    def calc_stats(arr):
        valid = [x for x in arr if not np.isnan(x)]
        if not valid:
            return {"mean": np.nan, "std": np.nan, "median": np.nan, "p5": np.nan, "p25": np.nan, "p75": np.nan, "count": 0}
        v = np.array(valid)
        return {
            "mean": float(np.mean(v)),
            "std": float(np.std(v)),
            "median": float(np.median(v)),
            "p5": float(np.percentile(v, 5)),
            "p25": float(np.percentile(v, 25)),
            "p75": float(np.percentile(v, 75)),
            "count": len(v)
        }

    dices = [r["dice"] for r in per_image_records]
    ious = [r["iou"] for r in per_image_records]
    precisions = [r["precision"] for r in per_image_records]
    recalls = [r["recall"] for r in per_image_records]
    hd95s = [r["hd95"] for r in per_image_records]
    non_empty_precisions = [r["precision"] for r in per_image_records if not r["is_empty"]]

    stats_dice = calc_stats(dices)
    stats_iou = calc_stats(ious)
    stats_precision = calc_stats(precisions)
    stats_recall = calc_stats(recalls)
    stats_hd95 = calc_stats(hd95s)
    stats_precision_non_empty = calc_stats(non_empty_precisions)

    n_empty = sum(1 for r in per_image_records if r["is_empty"])
    n_dice_under_01 = sum(1 for r in per_image_records if r["dice"] < 0.1)

    # =========================================================================
    # BOOTSTRAP 95% CI (2000 RESAMPLES BY GROUP_ID, SEED 0)
    # =========================================================================
    rng = np.random.default_rng(0)
    unique_groups = sorted(list(set(r["group_id"] for r in per_image_records)))
    K_groups = len(unique_groups)

    # Pre-index samples by group_id
    samples_by_group = {g: [] for g in unique_groups}
    for r in per_image_records:
        samples_by_group[r["group_id"]].append(r)

    boot_dices = []
    boot_ious = []
    for _ in range(2000):
        sampled_g = rng.choice(unique_groups, size=K_groups, replace=True)
        resampled_dices = []
        resampled_ious = []
        for g in sampled_g:
            for rec in samples_by_group[g]:
                resampled_dices.append(rec["dice"])
                resampled_ious.append(rec["iou"])
        boot_dices.append(np.mean(resampled_dices))
        boot_ious.append(np.mean(resampled_ious))

    ci_dice_low = float(np.percentile(boot_dices, 2.5))
    ci_dice_high = float(np.percentile(boot_dices, 97.5))
    ci_iou_low = float(np.percentile(boot_ious, 2.5))
    ci_iou_high = float(np.percentile(boot_ious, 97.5))

    # =========================================================================
    # PIXEL-LEVEL CONFUSION MATRIX (CSV & PNG)
    # =========================================================================
    total_pixels = total_tp + total_fp + total_fn + total_tn
    cm_csv_path = os.path.join(reports_dir, f"eval_{run_name}_{args.split}_cm.csv")
    with open(cm_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Class", "Pred_Positive", "Pred_Negative", "Total_GT"])
        writer.writerow(["GT_Positive", total_tp, total_fn, total_tp + total_fn])
        writer.writerow(["GT_Negative", total_fp, total_tn, total_fp + total_tn])
        writer.writerow([])
        writer.writerow(["Normalized (Over Total Pixels)", "Pred_Positive", "Pred_Negative"])
        writer.writerow(["GT_Positive", f"{total_tp / total_pixels:.6f}", f"{total_fn / total_pixels:.6f}"])
        writer.writerow(["GT_Negative", f"{total_fp / total_pixels:.6f}", f"{total_tn / total_pixels:.6f}"])

    # Save Confusion Matrix Heatmap PNG
    cm_png_path = os.path.join(reports_dir, f"eval_{run_name}_{args.split}_cm.png")
    fig, ax = plt.subplots(figsize=(6, 5))
    cm_matrix = np.array([[total_tp, total_fn], [total_fp, total_tn]], dtype=np.int64)
    cax = ax.matshow(cm_matrix, cmap=plt.cm.Blues, alpha=0.8)

    for i in range(2):
        for j in range(2):
            val = cm_matrix[i, j]
            pct = (val / total_pixels) * 100
            ax.text(j, i, f"{val:,}\n({pct:.2f}%)", ha="center", va="center", color="black" if pct < 50 else "white", fontsize=11, fontweight="bold")

    fig.colorbar(cax)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Scar (Pred)", "Background (Pred)"])
    ax.set_yticklabels(["Scar (GT)", "Background (GT)"])
    ax.set_title(f"Confusion Matrix: {run_name} ({args.split})\nTotal Pixels: {total_pixels:,}", pad=20, fontsize=12)
    plt.tight_layout()
    plt.savefig(cm_png_path, dpi=150)
    plt.close()
    print(f"Saved confusion matrix CSV to: {cm_csv_path}")
    print(f"Saved confusion matrix PNG to: {cm_png_path}")

    # =========================================================================
    # STRATIFIED DICE TABLES
    # =========================================================================
    # 1. By size_tercile
    tercile_groups = {}
    for r in per_image_records:
        t = r["size_tercile"]
        tercile_groups.setdefault(t, []).append(r)

    # 2. By touches_border
    border_groups = {}
    for r in per_image_records:
        b = r["touches_border"]
        border_groups.setdefault(b, []).append(r)

    # 3. By 6 most common (raw_h, raw_w)
    size_counts = Counter((r["raw_h"], r["raw_w"]) for r in per_image_records)
    top_6_sizes = [s for s, _ in size_counts.most_common(6)]
    size_groups = {}
    for r in per_image_records:
        dims = (r["raw_h"], r["raw_w"])
        if dims in top_6_sizes:
            size_groups.setdefault(dims, []).append(r)

    # =========================================================================
    # COMPOSE FINAL SUMMARY TEXT (eval_{run}_{split}.txt)
    # =========================================================================
    txt_path = os.path.join(reports_dir, f"eval_{run_name}_{args.split}.txt")
    lines = []
    lines.append("=" * 80)
    lines.append(f"     MODEL EVALUATION REPORT: {run_name.upper()} ({args.split.upper()} SPLIT)")
    lines.append(f"     Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("=" * 80)
    lines.append("\nCONVENTIONS & EVALUATION PROTOCOL:")
    lines.append("- Prediction threshold: 0.5")
    lines.append("- Metrics computed per-image then averaged across images.")
    lines.append("- Empty prediction convention: an empty prediction gives Dice = 0, IoU = 0,")
    lines.append("  precision = 0, recall = 0 and is counted in n_empty.")
    lines.append("- Precision is reported both over all images and averaged only over non-empty predictions.")
    lines.append("-" * 80)

    lines.append("\n1. SUMMARY METRICS TABLE:")
    lines.append(f"{'Metric':<25} | {'Mean':<8} | {'Std':<8} | {'Median':<8} | {'P5':<8} | {'P25':<8} | {'P75':<8} | {'Count'}")
    lines.append("-" * 90)
    for name, st in [
        ("Dice", stats_dice),
        ("IoU", stats_iou),
        ("Precision (all images)", stats_precision),
        ("Precision (non-empty)", stats_precision_non_empty),
        ("Recall", stats_recall),
        ("HD95 (pixels, valid)", stats_hd95),
    ]:
        lines.append(
            f"{name:<25} | {st['mean']:<8.4f} | {st['std']:<8.4f} | {st['median']:<8.4f} | "
            f"{st['p5']:<8.4f} | {st['p25']:<8.4f} | {st['p75']:<8.4f} | {st['count']}"
        )
    lines.append("-" * 90)
    lines.append(f"Number of empty predictions : {n_empty} / {len(per_image_records)} ({n_empty / len(per_image_records) * 100:.2f}%)")
    lines.append(f"Images with Dice < 0.1       : {n_dice_under_01} / {len(per_image_records)} ({n_dice_under_01 / len(per_image_records) * 100:.2f}%)")

    lines.append("\n2. BOOTSTRAP 95% CONFIDENCE INTERVALS (2,000 Group Resamples, Seed 0):")
    lines.append(f"- Mean Dice 95% CI : [{ci_dice_low:.4f}, {ci_dice_high:.4f}]")
    lines.append(f"- Mean IoU  95% CI : [{ci_iou_low:.4f}, {ci_iou_high:.4f}]")

    lines.append("\n3. PIXEL-LEVEL CONFUSION MATRIX (Summed over split):")
    lines.append(f"- True Positives  (TP) : {total_tp:>10,} ({total_tp / total_pixels * 100:.3f}%)")
    lines.append(f"- False Positives (FP) : {total_fp:>10,} ({total_fp / total_pixels * 100:.3f}%)")
    lines.append(f"- False Negatives (FN) : {total_fn:>10,} ({total_fn / total_pixels * 100:.3f}%)")
    lines.append(f"- True Negatives  (TN) : {total_tn:>10,} ({total_tn / total_pixels * 100:.3f}%)")
    lines.append(f"- Total Pixels         : {total_pixels:>10,}")
    pixel_prec = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    pixel_rec = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    pixel_dice = (2.0 * total_tp) / (2 * total_tp + total_fp + total_fn) if (2 * total_tp + total_fp + total_fn) > 0 else 0.0
    lines.append(f"- Global Pixel Dice    : {pixel_dice:.4f}")
    lines.append(f"- Global Pixel Prec    : {pixel_prec:.4f}")
    lines.append(f"- Global Pixel Recall  : {pixel_rec:.4f}")

    lines.append("\n4. LESION-LEVEL MATCHING (Connected Components, Connectivity=8):")
    for thresh in [0.1, 0.3]:
        st = lesion_stats[thresh]
        det = st["detected_gt"]
        tot_gt = st["total_gt"]
        miss = tot_gt - det
        fp_c = st["fp_pred"]
        tot_p = st["total_pred"]
        det_frac = (det / tot_gt * 100) if tot_gt > 0 else 0.0
        img_frac = (st["images_with_det"] / len(per_image_records) * 100)
        lines.append(f"--- IoU Threshold >= {thresh:.1f} ---")
        lines.append(f"  - Total GT Lesions       : {tot_gt}")
        lines.append(f"  - Detected GT Lesions    : {det} ({det_frac:.2f}%)")
        lines.append(f"  - Missed GT Lesions      : {miss} ({100 - det_frac:.2f}%)")
        lines.append(f"  - False-Positive Preds   : {fp_c} / {tot_p} pred components")
        lines.append(f"  - Images with >= 1 Det   : {st['images_with_det']} / {len(per_image_records)} ({img_frac:.2f}%)")

    lines.append("\n5. STRATIFIED PERFORMANCE BREAKDOWNS:")
    lines.append("\na) By Scar Size Tercile:")
    lines.append(f"{'Tercile':<12} | {'Count':<6} | {'Mean Dice':<10} | {'Median Dice':<12} | {'Mean IoU':<10} | {'Median IoU':<10}")
    lines.append("-" * 75)
    for t in ["small", "medium", "large"]:
        recs = tercile_groups.get(t, [])
        if recs:
            d_list = [r["dice"] for r in recs]
            i_list = [r["iou"] for r in recs]
            lines.append(f"{t:<12} | {len(recs):<6} | {np.mean(d_list):<10.4f} | {np.median(d_list):<12.4f} | {np.mean(i_list):<10.4f} | {np.median(i_list):<10.4f}")

    lines.append("\nb) By Border Touching Status:")
    lines.append(f"{'Touches Border':<15} | {'Count':<6} | {'Mean Dice':<10} | {'Median Dice':<12} | {'Mean IoU':<10} | {'Median IoU':<10}")
    lines.append("-" * 75)
    for b in [False, True]:
        recs = border_groups.get(b, [])
        if recs:
            d_list = [r["dice"] for r in recs]
            i_list = [r["iou"] for r in recs]
            lines.append(f"{str(b):<15} | {len(recs):<6} | {np.mean(d_list):<10.4f} | {np.median(d_list):<12.4f} | {np.mean(i_list):<10.4f} | {np.median(i_list):<10.4f}")

    lines.append("\nc) By 6 Most Common Raw Image Dimensions (H x W):")
    lines.append(f"{'Dimensions (H x W)':<20} | {'Count':<6} | {'Mean Dice':<10} | {'Median Dice':<12} | {'Mean IoU':<10} | {'Median IoU':<10}")
    lines.append("-" * 80)
    for dims in top_6_sizes:
        recs = size_groups.get(dims, [])
        if recs:
            d_list = [r["dice"] for r in recs]
            i_list = [r["iou"] for r in recs]
            dims_str = f"{dims[0]} x {dims[1]}"
            lines.append(f"{dims_str:<20} | {len(recs):<6} | {np.mean(d_list):<10.4f} | {np.median(d_list):<12.4f} | {np.mean(i_list):<10.4f} | {np.median(i_list):<10.4f}")

    lines.append("\n6. ORIGINAL-RESOLUTION EVALUATION (Mapped back to raw cleaned mask):")
    mean_raw_dice = float(np.mean(raw_dices))
    median_raw_dice = float(np.median(raw_dices))
    mean_raw_iou = float(np.mean(raw_ious))
    median_raw_iou = float(np.median(raw_ious))
    lines.append(f"- Original Resolution Mean Dice   : {mean_raw_dice:.4f}")
    lines.append(f"- Original Resolution Median Dice : {median_raw_dice:.4f}")
    lines.append(f"- Original Resolution Mean IoU    : {mean_raw_iou:.4f}")
    lines.append(f"- Original Resolution Median IoU  : {median_raw_iou:.4f}")
    lines.append("=" * 80)

    # =========================================================================
    # TASK ASSERTION: VALIDATION SET MUST MATCH metrics.csv AT BEST EPOCH
    # =========================================================================
    if args.split == "val" and ("val_dice" in ckpt or "f1_" in run_name):
        expected_dice = round(float(ckpt.get("val_dice", 0.7488)), 4)
        actual_dice = stats_dice["mean"]
        diff = abs(actual_dice - expected_dice)
        assertion_msg = (
            f"\nAssertion Check: actual val mean Dice = {actual_dice:.6f}, expected = {expected_dice:.4f}, diff = {diff:.6f}\n"
            f"PASS: Mean Dice matches metrics.csv at best epoch ({expected_dice:.4f}) within 0.0005."
        )
        assert diff <= 0.0005, f"Validation Dice mismatch: got {actual_dice:.4f}, expected {expected_dice:.4f} within 0.0005 (diff: {diff:.6f})"
        lines.append(assertion_msg)

    report_text = "\n".join(lines)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(report_text + "\n")
    print(f"Saved evaluation report to: {txt_path}\n")
    print(report_text)


if __name__ == "__main__":
    main()
