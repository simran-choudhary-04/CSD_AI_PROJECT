"""
src/eval_ensemble.py: 5-Fold Probability Ensemble Evaluation for Ultrasound Scar Segmentation.

Loads best.pt from all 5 folds, computes:
    prob_ens = mean(sigmoid(logits_f1..f5))
Thresholds at 0.5 and computes the exact same 6 clinical evaluation sections as src/evaluate.py:
1. Summary Metrics Table (Mean, Std, Median, P5, P25, P75, Count; Empty Preds; Dice < 0.1)
2. Near-Duplicate Cluster Bootstrap 95% CIs (2,000 resamples grouped by group_id, seed 0) for Mean Dice & Mean IoU
3. Pixel-Level Confusion Matrix (TP, FP, FN, TN, Global Pixel Dice/IoU/Prec/Rec) + save CSV and PNG
4. Lesion-Level Matching (IoU >= 0.1 and >= 0.3, connectivity=8)
5. Stratified Breakdowns (Scar Size Tercile, Border-Touching Status, Top-6 Raw Dimensions)
6. Original-Resolution Evaluation (inverse-mapped back to raw cleaned mask using unpad/resize)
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
import segmentation_models_pytorch as smp

from src.dataset import CSDDataset


def clean_specks(mask: np.ndarray, max_speck_area: int = 5) -> tuple[np.ndarray, int]:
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
    try:
        res = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return res.stdout.strip()
    except Exception:
        return "unknown"


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate 5-Fold Probability Ensemble")
    parser.add_argument("--runs", nargs="+", default=[
        "runs/f1_unet_r34_384_s42_final",
        "runs/f2_unet_r34_384_s42_final",
        "runs/f3_unet_r34_384_s42_final",
        "runs/f4_unet_r34_384_s42_final",
        "runs/f5_unet_r34_384_s42_final"
    ], help="Paths to the 5 fold run directories")
    parser.add_argument("--ckpt", type=str, default="best.pt", help="Checkpoint filename (default best.pt)")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"], help="Evaluation split ('val' or 'test')")
    parser.add_argument("--size", type=int, default=384, help="Input size (default 384)")
    parser.add_argument("--ensemble_name", type=str, default="ens5_unet_r34_384_s42_final", help="Ensemble run name identifier")
    parser.add_argument("--i_understand_test_is_final", action="store_true", help="Explicit confirmation required to evaluate test split")
    return parser.parse_args()


def main():
    args = parse_args()
    reports_dir = "reports"
    os.makedirs(reports_dir, exist_ok=True)

    if args.split == "test":
        if not args.i_understand_test_is_final:
            print("ERROR: Evaluating on --split test requires the explicit safety flag --i_understand_test_is_final.", file=sys.stderr)
            sys.exit(1)
        access_log_path = os.path.join(reports_dir, "test_access_log.txt")
        git_hash = get_git_commit()
        log_entry = f"{datetime.now().isoformat()} | ensemble: {args.ensemble_name} | ckpt: {args.ckpt} | git: {git_hash}\n"
        with open(access_log_path, "a", encoding="utf-8") as f_log:
            f_log.write(log_entry)
        print(f"Logged test set access to {access_log_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating {args.ensemble_name} on {args.split} split using {device} across {len(args.runs)} folds")

    # Load all 5 models
    models = []
    for r_dir in args.runs:
        ckpt_path = os.path.join(r_dir, args.ckpt)
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Missing checkpoint file: {ckpt_path}")
        
        cfg_path = os.path.join(r_dir, "config.json")
        arch = "unet"
        encoder = "resnet34"
        if os.path.exists(cfg_path):
            with open(cfg_path, "r", encoding="utf-8") as fp:
                cfg = json.load(fp)
            arch = cfg.get("arch", cfg.get("args", {}).get("arch", "unet"))
            encoder = cfg.get("args", {}).get("encoder", "resnet34")
            
        model = smp.Unet(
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
        models.append(model)
        print(f"  Loaded model from {ckpt_path}")

    # Load Dataset
    split_file = os.path.join("data", "splits", "split_v1.json")
    ds = CSDDataset(
        split_json=split_file,
        role=args.split,
        fold=1,  # Ignored when role == 'test'
        size=args.size,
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

    lesion_stats = {
        0.1: {"detected_gt": 0, "total_gt": 0, "fp_pred": 0, "total_pred": 0, "images_with_det": 0},
        0.3: {"detected_gt": 0, "total_gt": 0, "fp_pred": 0, "total_pred": 0, "images_with_det": 0}
    }

    raw_dices = []
    raw_ious = []

    print(f"Running ensemble inference over {len(ds)} images...")
    with torch.no_grad():
        for i in range(len(ds)):
            sample = ds[i]
            stem = str(sample["stem"])
            img_tensor = sample["image"].unsqueeze(0).to(device)
            mask_tensor = sample["mask"].unsqueeze(0).to(device)

            # Compute ensemble probabilities
            probs = []
            with torch.amp.autocast("cuda"):
                for m in models:
                    logit = m(img_tensor)
                    prob = torch.sigmoid(logit)
                    probs.append(prob)
            prob_ens = torch.mean(torch.stack(probs, dim=0), dim=0)

            pred_bin = (prob_ens[0, 0] >= 0.5).to(torch.uint8).cpu().numpy()
            gt_bin = (mask_tensor[0, 0] >= 0.5).to(torch.uint8).cpu().numpy()

            m = compute_sample_metrics(pred_bin, gt_bin)
            hd95_val = compute_hd95(gt_bin, pred_bin)

            tn = int(((1 - pred_bin) & (1 - gt_bin)).sum())
            total_tp += m["tp"]
            total_fp += m["fp"]
            total_fn += m["fn"]
            total_tn += tn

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

            # Lesion-level matching
            num_labels_gt, labels_gt, _, _ = cv2.connectedComponentsWithStats(gt_bin, connectivity=8)
            num_labels_pred, labels_pred, _, _ = cv2.connectedComponentsWithStats(pred_bin, connectivity=8)

            n_gt_comp = num_labels_gt - 1
            n_pred_comp = num_labels_pred - 1

            gt_comps = [(labels_gt == lbl) for lbl in range(1, num_labels_gt)]
            pred_comps = [(labels_pred == lbl) for lbl in range(1, num_labels_pred)]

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

            # Original resolution evaluation
            pad_top = int(sample["pad_top"])
            pad_left = int(sample["pad_left"])
            new_h = int(sample["new_h"])
            new_w = int(sample["new_w"])

            pred_unpad = pred_bin[pad_top : pad_top + new_h, pad_left : pad_left + new_w]
            pred_unpad_f32 = pred_unpad.astype(np.float32)
            pred_raw_f32 = cv2.resize(pred_unpad_f32, (raw_w, raw_h), interpolation=cv2.INTER_LINEAR)
            pred_raw_bin = (pred_raw_f32 >= 0.5).astype(np.uint8)

            raw_mask_path = os.path.join("data", "VOC2007", "SegmentationClass", f"{stem}.png")
            raw_mask = cv2.imread(raw_mask_path, cv2.IMREAD_GRAYSCALE)
            clean_gt_raw, _ = clean_specks(raw_mask, max_speck_area=5)
            clean_gt_bin = (clean_gt_raw == 1).astype(np.uint8)

            m_raw = compute_sample_metrics(pred_raw_bin, clean_gt_bin)
            raw_dices.append(m_raw["dice"])
            raw_ious.append(m_raw["iou"])

    # =========================================================================
    # SAVE PER-IMAGE CSV
    # =========================================================================
    per_image_csv_path = os.path.join(reports_dir, f"eval_{args.ensemble_name}_{args.split}_per_image.csv")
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

    # Near-duplicate cluster bootstrap (2,000 resamples by group_id, seed 0)
    rng = np.random.default_rng(0)
    unique_groups = sorted(list(set(r["group_id"] for r in per_image_records)))
    K_groups = len(unique_groups)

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

    # Confusion matrix
    total_pixels = total_tp + total_fp + total_fn + total_tn
    cm_csv_path = os.path.join(reports_dir, f"eval_{args.ensemble_name}_{args.split}_cm.csv")
    with open(cm_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Class", "Pred_Positive", "Pred_Negative", "Total_GT"])
        writer.writerow(["GT_Positive", total_tp, total_fn, total_tp + total_fn])
        writer.writerow(["GT_Negative", total_fp, total_tn, total_fp + total_tn])
        writer.writerow([])
        writer.writerow(["Normalized (Over Total Pixels)", "Pred_Positive", "Pred_Negative"])
        writer.writerow(["GT_Positive", f"{total_tp / total_pixels:.6f}", f"{total_fn / total_pixels:.6f}"])
        writer.writerow(["GT_Negative", f"{total_fp / total_pixels:.6f}", f"{total_tn / total_pixels:.6f}"])

    cm_png_path = os.path.join(reports_dir, f"eval_{args.ensemble_name}_{args.split}_cm.png")
    fig, ax = plt.subplots(figsize=(6, 5))
    cm_matrix = np.array([[total_tp, total_fn], [total_fp, total_tn]], dtype=np.int64)
    cax = ax.matshow(cm_matrix, cmap=plt.cm.Blues, alpha=0.8)
    for i_cm in range(2):
        for j_cm in range(2):
            val = cm_matrix[i_cm, j_cm]
            pct = (val / total_pixels) * 100
            ax.text(j_cm, i_cm, f"{val:,}\n({pct:.2f}%)", ha="center", va="center", color="black" if pct < 50 else "white", fontsize=11, fontweight="bold")
    fig.colorbar(cax)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Scar (Pred)", "Background (Pred)"])
    ax.set_yticklabels(["Scar (GT)", "Background (GT)"])
    ax.set_title(f"Confusion Matrix: {args.ensemble_name} ({args.split})\nTotal Pixels: {total_pixels:,}", pad=20, fontsize=12)
    plt.tight_layout()
    plt.savefig(cm_png_path, dpi=150)
    plt.close()

    # Stratified breakdowns
    tercile_groups = {}
    for r in per_image_records:
        tercile_groups.setdefault(r["size_tercile"], []).append(r)

    border_groups = {}
    for r in per_image_records:
        border_groups.setdefault(r["touches_border"], []).append(r)

    size_counts = Counter((r["raw_h"], r["raw_w"]) for r in per_image_records)
    top_6_sizes = [s for s, _ in size_counts.most_common(6)]
    size_groups = {}
    for r in per_image_records:
        dims = (r["raw_h"], r["raw_w"])
        if dims in top_6_sizes:
            size_groups.setdefault(dims, []).append(r)

    # Compose Text Report
    txt_path = os.path.join(reports_dir, f"eval_{args.ensemble_name}_{args.split}.txt")
    lines = []
    lines.append("=" * 80)
    lines.append(f"     MODEL EVALUATION REPORT: {args.ensemble_name.upper()} ({args.split.upper()} SPLIT)")
    lines.append(f"     Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("=" * 80)
    lines.append("\nCONVENTIONS & EVALUATION PROTOCOL:")
    lines.append("- Prediction threshold: 0.5")
    lines.append("- Ensemble: Average of predicted probabilities across 5 folds.")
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

    lines.append(f"\n2. BOOTSTRAP 95% CONFIDENCE INTERVALS (2,000 Group Resamples, Seed 0):")
    lines.append(f"- Mean Dice 95% CI : [{ci_dice_low:.4f}, {ci_dice_high:.4f}]")
    lines.append(f"- Mean IoU  95% CI : [{ci_iou_low:.4f}, {ci_iou_high:.4f}]")

    glob_dice = (2.0 * total_tp) / (2.0 * total_tp + total_fp + total_fn)
    glob_prec = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    glob_rec = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    glob_iou = total_tp / (total_tp + total_fp + total_fn) if (total_tp + total_fp + total_fn) > 0 else 0.0

    lines.append("\n3. PIXEL-LEVEL CONFUSION MATRIX (Summed over split):")
    lines.append(f"- True Positives  (TP) : {total_tp:>10,d} ({total_tp / total_pixels * 100:.3f}%)")
    lines.append(f"- False Positives (FP) : {total_fp:>10,d} ({total_fp / total_pixels * 100:.3f}%)")
    lines.append(f"- False Negatives (FN) : {total_fn:>10,d} ({total_fn / total_pixels * 100:.3f}%)")
    lines.append(f"- True Negatives  (TN) : {total_tn:>10,d} ({total_tn / total_pixels * 100:.3f}%)")
    lines.append(f"- Total Pixels         : {total_pixels:>10,d}")
    lines.append(f"- Global Pixel Dice    : {glob_dice:.4f}")
    lines.append(f"- Global Pixel IoU     : {glob_iou:.4f}")
    lines.append(f"- Global Pixel Prec    : {glob_prec:.4f}")
    lines.append(f"- Global Pixel Recall  : {glob_rec:.4f}")

    lines.append("\n4. LESION-LEVEL MATCHING (Connected Components, Connectivity=8):")
    for thresh in [0.1, 0.3]:
        st = lesion_stats[thresh]
        det_pct = (st["detected_gt"] / st["total_gt"] * 100) if st["total_gt"] > 0 else 0.0
        miss_pct = ((st["total_gt"] - st["detected_gt"]) / st["total_gt"] * 100) if st["total_gt"] > 0 else 0.0
        img_pct = (st["images_with_det"] / len(per_image_records) * 100) if len(per_image_records) > 0 else 0.0
        lines.append(f"--- IoU Threshold >= {thresh} ---")
        lines.append(f"  - Total GT Lesions       : {st['total_gt']}")
        lines.append(f"  - Detected GT Lesions    : {st['detected_gt']} ({det_pct:.2f}%)")
        lines.append(f"  - Missed GT Lesions      : {st['total_gt'] - st['detected_gt']} ({miss_pct:.2f}%)")
        lines.append(f"  - False-Positive Preds   : {st['fp_pred']} / {st['total_pred']} pred components")
        lines.append(f"  - Images with >= 1 Det   : {st['images_with_det']} / {len(per_image_records)} ({img_pct:.2f}%)")

    lines.append("\n5. STRATIFIED PERFORMANCE BREAKDOWNS:")
    lines.append("\na) By Scar Size Tercile:")
    lines.append(f"{'Tercile':<12} | {'Count':<6} | {'Mean Dice':<10} | {'Median Dice':<12} | {'Mean IoU':<10} | {'Median IoU'}")
    lines.append("-" * 75)
    for t in ["small", "medium", "large"]:
        if t in tercile_groups:
            recs = tercile_groups[t]
            t_dices = [r["dice"] for r in recs]
            t_ious = [r["iou"] for r in recs]
            lines.append(
                f"{t:<12} | {len(recs):<6} | {np.mean(t_dices):<10.4f} | {np.median(t_dices):<12.4f} | "
                f"{np.mean(t_ious):<10.4f} | {np.median(t_ious):.4f}"
            )

    lines.append("\nb) By Border Touching Status:")
    lines.append(f"{'Touches Border':<15} | {'Count':<6} | {'Mean Dice':<10} | {'Median Dice':<12} | {'Mean IoU':<10} | {'Median IoU'}")
    lines.append("-" * 75)
    for b in [False, True]:
        if b in border_groups:
            recs = border_groups[b]
            b_dices = [r["dice"] for r in recs]
            b_ious = [r["iou"] for r in recs]
            lines.append(
                f"{str(b):<15} | {len(recs):<6} | {np.mean(b_dices):<10.4f} | {np.median(b_dices):<12.4f} | "
                f"{np.mean(b_ious):<10.4f} | {np.median(b_ious):.4f}"
            )

    lines.append("\nc) By 6 Most Common Raw Image Dimensions (H x W):")
    lines.append(f"{'Dimensions (H x W)':<20} | {'Count':<6} | {'Mean Dice':<10} | {'Median Dice':<12} | {'Mean IoU':<10} | {'Median IoU'}")
    lines.append("-" * 80)
    for dims in top_6_sizes:
        recs = size_groups[dims]
        s_dices = [r["dice"] for r in recs]
        s_ious = [r["iou"] for r in recs]
        dim_str = f"{dims[0]} x {dims[1]}"
        lines.append(
            f"{dim_str:<20} | {len(recs):<6} | {np.mean(s_dices):<10.4f} | {np.median(s_dices):<12.4f} | "
            f"{np.mean(s_ious):<10.4f} | {np.median(s_ious):.4f}"
        )

    lines.append("\n6. ORIGINAL-RESOLUTION EVALUATION (Mapped back to raw cleaned mask):")
    lines.append(f"- Original Resolution Mean Dice   : {np.mean(raw_dices):.4f}")
    lines.append(f"- Original Resolution Median Dice : {np.median(raw_dices):.4f}")
    lines.append(f"- Original Resolution Mean IoU    : {np.mean(raw_ious):.4f}")
    lines.append(f"- Original Resolution Median IoU  : {np.median(raw_ious):.4f}")
    lines.append("=" * 80)

    report_text = "\n".join(lines) + "\n"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(report_text)
    print(f"Saved full evaluation report to: {txt_path}")
    print("\n" + report_text)


if __name__ == "__main__":
    main()
