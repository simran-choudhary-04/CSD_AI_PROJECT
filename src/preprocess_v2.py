"""
Preprocess Pipeline v2 for Ultrasound Scar Segmentation Dataset.

Pipeline per image-mask pair:
1. Load image (3 channels, BGR) and mask; assert same (h, w).
2. NO cropping by default (TOP_CROP_FRAC = 0.0, BOTTOM_CROP_FRAC = 0.0).
3. Speck cleanup: remove components with area <= 5 px from raw mask ONLY IF
   at least one larger component exists.
4. Letterbox:
   scale = S / max(h, w)
   new_h = round(h * scale), new_w = round(w * scale)
   Image: cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
   Mask: float32 -> resize (same interp) -> threshold >= 0.5 -> uint8 {0, 1}
   Center-pad with zeros to S x S for both image and mask.
5. Save lossless PNGs to data/processed_v2/size_{S}/images and masks.
6. Round-trip test: unpad and resize processed mask back to (raw_w, raw_h)
   using float + INTER_LINEAR + threshold 0.5; compute Dice and IoU against
   cleaned raw mask.
7. Save data/processed_v2/size_{S}/meta.csv.
8. Print and save reports/preprocess_v2_summary_{S}.txt.
9. Generate reports/overlay_v2_{S}.png with 12 processed image+mask contour overlays.
"""

import os
import sys
import csv
import argparse
import cv2
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

# ── Crop configuration (defaults to 0.0 for ablation studies) ────────────────
TOP_CROP_FRAC = 0.0
BOTTOM_CROP_FRAC = 0.0

RAW_BASE_DIR = os.path.join("data", "VOC2007")
RAW_IMG_DIR  = os.path.join(RAW_BASE_DIR, "JPEGImages")
RAW_MASK_DIR = os.path.join(RAW_BASE_DIR, "SegmentationClass")

REPORTS_DIR  = "reports"


def clean_specks(mask: np.ndarray, max_speck_area: int = 5) -> tuple[np.ndarray, int]:
    """
    Remove components with area <= max_speck_area from raw mask
    ONLY IF at least one larger component exists.
    Never remove the only component.
    Returns (cleaned_mask, specks_removed_count).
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


def letterbox_pair(image: np.ndarray, mask: np.ndarray, target_size: int):
    """
    Resize and center-pad image and mask to (target_size x target_size).
    Returns (padded_image, padded_mask, scale, new_h, new_w, pad_top, pad_left).
    """
    h, w = image.shape[:2]
    scale = target_size / float(max(h, w))
    new_h = int(round(h * scale))
    new_w = int(round(w * scale))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR

    # Resize image
    resized_image = cv2.resize(image, (new_w, new_h), interpolation=interp)

    # Resize mask via float32 + threshold >= 0.5 (Do NOT use INTER_NEAREST)
    mask_f32 = mask.astype(np.float32)
    resized_mask_f32 = cv2.resize(mask_f32, (new_w, new_h), interpolation=interp)
    resized_mask = (resized_mask_f32 >= 0.5).astype(np.uint8)

    # Center-pad with zeros
    total_pad_h = target_size - new_h
    total_pad_w = target_size - new_w
    pad_top = total_pad_h // 2
    pad_bottom = total_pad_h - pad_top
    pad_left = total_pad_w // 2
    pad_right = total_pad_w - pad_left

    padded_image = np.zeros((target_size, target_size, 3), dtype=np.uint8)
    padded_image[pad_top : pad_top + new_h, pad_left : pad_left + new_w, :] = resized_image

    padded_mask = np.zeros((target_size, target_size), dtype=np.uint8)
    padded_mask[pad_top : pad_top + new_h, pad_left : pad_left + new_w] = resized_mask

    return padded_image, padded_mask, scale, new_h, new_w, pad_top, pad_left


def compute_roundtrip_metrics(padded_mask: np.ndarray,
                              raw_h: int,
                              raw_w: int,
                              new_h: int,
                              new_w: int,
                              pad_top: int,
                              pad_left: int,
                              gt_clean_mask: np.ndarray) -> tuple[float, float]:
    """
    Maps processed mask back to raw size:
    Removes padding, resizes with float32 + INTER_LINEAR + threshold >= 0.5.
    Computes Dice and IoU against gt_clean_mask.
    """
    unpadded_mask = padded_mask[pad_top : pad_top + new_h, pad_left : pad_left + new_w]
    unpadded_f32 = unpadded_mask.astype(np.float32)
    roundtrip_f32 = cv2.resize(unpadded_f32, (raw_w, raw_h), interpolation=cv2.INTER_LINEAR)
    roundtrip_mask = (roundtrip_f32 >= 0.5).astype(np.uint8)

    gt = (gt_clean_mask == 1).astype(np.uint8)
    pred = (roundtrip_mask == 1).astype(np.uint8)

    intersection = int(np.sum(gt & pred))
    union = int(np.sum(gt | pred))
    area_gt = int(np.sum(gt))
    area_pred = int(np.sum(pred))

    dice = (2.0 * intersection) / float(area_gt + area_pred) if (area_gt + area_pred) > 0 else 1.0
    iou = intersection / float(union) if union > 0 else 1.0

    return dice, iou


def process_dataset_v2(target_size: int):
    S = target_size
    out_base_dir = os.path.join("data", "processed_v2", f"size_{S}")
    out_img_dir  = os.path.join(out_base_dir, "images")
    out_mask_dir = os.path.join(out_base_dir, "masks")
    meta_csv_path = os.path.join(out_base_dir, "meta.csv")

    summary_txt_path = os.path.join(REPORTS_DIR, f"preprocess_v2_summary_{S}.txt")
    overlay_png_path = os.path.join(REPORTS_DIR, f"overlay_v2_{S}.png")

    os.makedirs(out_img_dir, exist_ok=True)
    os.makedirs(out_mask_dir, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    mask_files = sorted([f for f in os.listdir(RAW_MASK_DIR) if f.lower().endswith(".png")])
    if not mask_files:
        raise ValueError("No raw masks found.")

    print(f"\nProcessing {len(mask_files)} pairs for S = {S}...")

    meta_records = []
    processed_cache = {}  # Store processed images/masks for overlay generation

    for f in tqdm(mask_files, desc=f"Preprocessing (size {S})", unit="pair", file=sys.stdout):
        stem = os.path.splitext(f)[0]
        raw_img_path = os.path.join(RAW_IMG_DIR, f"{stem}.jpg")
        raw_mask_path = os.path.join(RAW_MASK_DIR, f"{stem}.png")

        img_bgr = cv2.imread(raw_img_path, cv2.IMREAD_COLOR)
        raw_mask = cv2.imread(raw_mask_path, cv2.IMREAD_GRAYSCALE)

        if img_bgr is None:
            raise FileNotFoundError(f"Failed to load image: {raw_img_path}")
        if raw_mask is None:
            raise FileNotFoundError(f"Failed to load mask: {raw_mask_path}")

        # Assert same (h, w)
        assert img_bgr.shape[:2] == raw_mask.shape[:2], (
            f"Shape mismatch for {stem}: img {img_bgr.shape[:2]} vs mask {raw_mask.shape[:2]}"
        )
        raw_h, raw_w = img_bgr.shape[:2]

        # 2. Optional crop if ablation constants are non-zero
        if TOP_CROP_FRAC > 0.0 or BOTTOM_CROP_FRAC > 0.0:
            y_start = int(raw_h * TOP_CROP_FRAC)
            y_end = int(raw_h * (1.0 - BOTTOM_CROP_FRAC))
            img_bgr = img_bgr[y_start:y_end, :]
            raw_mask = raw_mask[y_start:y_end, :]
            raw_h, raw_w = img_bgr.shape[:2]

        # Border touch detection on raw mask
        sides = []
        if np.any(raw_mask[0, :] == 1):
            sides.append("top")
        if np.any(raw_mask[-1, :] == 1):
            sides.append("bottom")
        if np.any(raw_mask[:, 0] == 1):
            sides.append("left")
        if np.any(raw_mask[:, -1] == 1):
            sides.append("right")
        touches_border = len(sides) > 0
        border_sides = "|".join(sides) if sides else "none"

        scar_area_raw = int(np.sum(raw_mask == 1))

        # 3. Speck cleanup
        clean_mask, specks_removed = clean_specks(raw_mask, max_speck_area=5)
        scar_area_clean = int(np.sum(clean_mask == 1))

        # Connected components on cleaned raw mask
        bin_clean = (clean_mask == 1).astype(np.uint8)
        num_labels_raw, _, _, _ = cv2.connectedComponentsWithStats(bin_clean, connectivity=8)
        n_comp_raw = max(0, num_labels_raw - 1)

        # 4. Letterbox
        padded_img, padded_mask, scale, new_h, new_w, pad_top, pad_left = letterbox_pair(
            img_bgr, clean_mask, target_size=S
        )

        scar_area_proc = int(np.sum(padded_mask == 1))

        # Expected area scaling
        expected_area = float(scar_area_clean) * (scale ** 2)
        area_ratio = scar_area_proc / expected_area if expected_area > 0 else 0.0

        # Connected components on processed mask
        bin_proc = (padded_mask == 1).astype(np.uint8)
        num_labels_proc, _, _, _ = cv2.connectedComponentsWithStats(bin_proc, connectivity=8)
        n_comp_proc = max(0, num_labels_proc - 1)

        # 5. Save lossless PNGs
        out_img_file = os.path.join(out_img_dir, f"{stem}.png")
        out_mask_file = os.path.join(out_mask_dir, f"{stem}.png")
        cv2.imwrite(out_img_file, padded_img)
        cv2.imwrite(out_mask_file, padded_mask)

        # 6. Round-trip test
        dice, iou = compute_roundtrip_metrics(
            padded_mask, raw_h, raw_w, new_h, new_w, pad_top, pad_left, clean_mask
        )

        record = {
            "stem": stem,
            "raw_h": raw_h,
            "raw_w": raw_w,
            "scale": f"{scale:.6f}",
            "new_h": new_h,
            "new_w": new_w,
            "pad_top": pad_top,
            "pad_left": pad_left,
            "size": S,
            "touches_border": touches_border,
            "border_sides": border_sides,
            "scar_area_raw": scar_area_raw,
            "scar_area_proc": scar_area_proc,
            "area_ratio": f"{area_ratio:.6f}",
            "n_comp_raw": n_comp_raw,
            "n_comp_proc": n_comp_proc,
            "specks_removed": specks_removed,
            "roundtrip_dice": f"{dice:.6f}",
            "roundtrip_iou": f"{iou:.6f}",
        }
        meta_records.append(record)

        # Keep candidate overlay stems in memory
        processed_cache[stem] = {
            "img_rgb": cv2.cvtColor(padded_img, cv2.COLOR_BGR2RGB),
            "mask": padded_mask,
            "dice": dice,
            "scar_area_raw": scar_area_raw,
            "scar_area_proc": scar_area_proc,
        }

    # Write meta.csv
    csv_fields = [
        "stem", "raw_h", "raw_w", "scale", "new_h", "new_w", "pad_top", "pad_left",
        "size", "touches_border", "border_sides", "scar_area_raw", "scar_area_proc",
        "area_ratio", "n_comp_raw", "n_comp_proc", "specks_removed",
        "roundtrip_dice", "roundtrip_iou"
    ]
    with open(meta_csv_path, "w", newline="", encoding="utf-8") as f_meta:
        writer = csv.DictWriter(f_meta, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(meta_records)
    print(f"Saved meta.csv to: {meta_csv_path}")

    # ── Summary Metrics ───────────────────────────────────────────────────────
    total_pairs = len(meta_records)
    empty_proc = [r["stem"] for r in meta_records if int(r["scar_area_proc"]) == 0]

    comp_changed = [
        (r["stem"], int(r["n_comp_raw"]), int(r["n_comp_proc"]))
        for r in meta_records if int(r["n_comp_raw"]) != int(r["n_comp_proc"])
    ]

    border_touching_records = [
        (r["stem"], r["border_sides"]) for r in meta_records if r["touches_border"] is True or r["touches_border"] == "True"
    ]

    dice_values = np.array([float(r["roundtrip_dice"]) for r in meta_records])
    area_ratios = np.array([float(r["area_ratio"]) for r in meta_records])

    dice_mean = float(np.mean(dice_values))
    dice_min = float(np.min(dice_values))
    dice_p5 = float(np.percentile(dice_values, 5))

    ratio_min = float(np.min(area_ratios))
    ratio_median = float(np.median(area_ratios))
    ratio_max = float(np.max(area_ratios))

    # 10 worst roundtrip dice stems
    sorted_by_dice = sorted(meta_records, key=lambda x: float(x["roundtrip_dice"]))
    worst_10_dice = sorted_by_dice[:10]

    # Generate Summary Text
    summary_lines = []
    summary_lines.append("=" * 75)
    summary_lines.append(f"     PREPROCESS V2 SUMMARY REPORT (LETTERBOX SIZE {S}x{S})")
    summary_lines.append("=" * 75)
    summary_lines.append(f"1. Total pairs processed: {total_pairs}")
    summary_lines.append(f"2. Empty processed masks count: {len(empty_proc)}")
    if empty_proc:
        summary_lines.append(f"   * WARNING: Empty processed stems: {empty_proc}")
    else:
        summary_lines.append("   * PASS: Zero empty processed masks.")

    summary_lines.append(f"3. Component count changes (n_comp_raw != n_comp_proc): {len(comp_changed)}")
    if comp_changed:
        summary_lines.append("   Listing of changed samples (stem: raw -> proc):")
        for stem, n_raw, n_proc in comp_changed:
            diff = n_proc - n_raw
            sign = "+" if diff > 0 else ""
            summary_lines.append(f"     - {stem:<8} : raw={n_raw} -> proc={n_proc} ({sign}{diff})")
    else:
        summary_lines.append("   * Zero images changed component count.")

    summary_lines.append(f"4. Images touching border on raw mask: {len(border_touching_records)}")
    if border_touching_records:
        for stem, sides_str in border_touching_records:
            summary_lines.append(f"     - {stem:<8} : {sides_str}")

    summary_lines.append("5. Round-trip Dice Statistics (raw vs round-trip from processed):")
    summary_lines.append(f"   - Mean Dice:           {dice_mean:.6f} ({dice_mean*100:.2f}%)")
    summary_lines.append(f"   - Min Dice:            {dice_min:.6f} ({dice_min*100:.2f}%)")
    summary_lines.append(f"   - 5th Percentile Dice: {dice_p5:.6f} ({dice_p5*100:.2f}%)")

    summary_lines.append("6. Top 10 Worst Round-trip Dice Stems:")
    summary_lines.append("   Stem       Dice       IoU        Raw Area   Proc Area  Area Ratio")
    summary_lines.append("   " + "-" * 62)
    for r in worst_10_dice:
        summary_lines.append(
            f"   {r['stem']:<10} {float(r['roundtrip_dice']):.4f}     {float(r['roundtrip_iou']):.4f}     {int(r['scar_area_raw']):<10} {int(r['scar_area_proc']):<10} {float(r['area_ratio']):.4f}"
        )

    summary_lines.append("7. Area Ratio Statistics [proc_area / (clean_raw_area * scale^2)]:")
    summary_lines.append(f"   - Min Area Ratio:      {ratio_min:.6f}")
    summary_lines.append(f"   - Median Area Ratio:   {ratio_median:.6f}")
    summary_lines.append(f"   - Max Area Ratio:      {ratio_max:.6f}")
    summary_lines.append("=" * 75)

    summary_text = "\n".join(summary_lines)
    with open(summary_txt_path, "w", encoding="utf-8") as f_sum:
        f_sum.write(summary_text + "\n")
    print(f"Saved summary report to: {summary_txt_path}\n")
    print(summary_text)

    # ── Visual Check (reports/overlay_v2_{S}.png) ─────────────────────────────
    # Choose 12 stems:
    # 8 stems: 680, 620, 129, 203, 246, 431, 494, 615
    # + 4 images with smallest scar_area_raw
    prior_8 = ["680", "620", "129", "203", "246", "431", "494", "615"]
    sorted_by_raw_area = sorted(meta_records, key=lambda x: int(x["scar_area_raw"]))

    extra_4 = []
    for r in sorted_by_raw_area:
        st = r["stem"]
        if st not in prior_8:
            extra_4.append(st)
            if len(extra_4) == 4:
                break

    overlay_stems = prior_8 + extra_4
    print(f"\nGenerating visual check overlay grid for {len(overlay_stems)} stems...")

    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    axes_flat = axes.flatten()

    for idx, stem in enumerate(overlay_stems):
        ax = axes_flat[idx]
        item = processed_cache[stem]
        img_rgb = item["img_rgb"].copy()
        proc_mask = item["mask"]
        dice = item["dice"]
        raw_a = item["scar_area_raw"]
        proc_a = item["scar_area_proc"]

        # Draw red contours
        bin_m = (proc_mask == 1).astype(np.uint8)
        contours, _ = cv2.findContours(bin_m, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img_rgb, contours, -1, color=(255, 0, 0), thickness=2)

        ax.imshow(img_rgb)
        ax.set_title(f"Stem {stem}\nraw={raw_a} px, proc={proc_a} px\nDice={dice:.3f}", fontsize=10, fontweight='bold')
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(overlay_png_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved overlay figure to: {overlay_png_path}")


def main():
    parser = argparse.ArgumentParser(description="Preprocess v2 with letterboxing and speck cleanup.")
    parser.add_argument("--size", type=int, default=256, help="Target letterbox square resolution S (e.g. 256, 384)")
    args = parser.parse_args()

    process_dataset_v2(args.size)


if __name__ == "__main__":
    main()
