"""
Audit script for ultrasound segmentation dataset masks.

Analyzes raw VOC2007 masks vs processed masks:
- Validates crop/resize pipeline against process_dataset.py
- Measures scar area, bounding box coordinates, and pixel loss from cropping
- Evaluates safety margin from scar tissue to crop boundaries
- Performs connected components analysis (raw vs processed)
- Generates reports/audit_per_image.csv
- Generates reports/audit_summary.txt
- Generates reports/heatmap.png
"""

import os
import sys
import csv
import cv2
import numpy as np
from tqdm import tqdm

# ── Configuration & Paths ───────────────────────────────────────────────────
RAW_BASE_DIR = os.path.join("data", "VOC2007")
RAW_IMG_DIR  = os.path.join(RAW_BASE_DIR, "JPEGImages")
RAW_MASK_DIR = os.path.join(RAW_BASE_DIR, "SegmentationClass")

OUT_BASE_DIR = os.path.join("data", "processed")
OUT_IMG_DIR  = os.path.join(OUT_BASE_DIR, "images")
OUT_MASK_DIR = os.path.join(OUT_BASE_DIR, "masks")

REPORT_DIR   = "reports"
CSV_PATH     = os.path.join(REPORT_DIR, "audit_per_image.csv")
SUMMARY_PATH = os.path.join(REPORT_DIR, "audit_summary.txt")
HEATMAP_PATH = os.path.join(REPORT_DIR, "heatmap.png")

# Reusing exact parameters from process_dataset.py
TARGET_SIZE = (256, 256)   # (width, height)
TOP_CROP_RATIO = 0.05      # Remove top 5%
BOTTOM_CROP_RATIO = 0.10   # Remove bottom 10%


def crop_and_resize_mask(mask: np.ndarray) -> np.ndarray:
    """
    Exact crop and resize logic from process_dataset.py:
    1. y_start = int(h * TOP_CROP_RATIO)
    2. y_end = int(h * (1.0 - BOTTOM_CROP_RATIO))
    3. cropped_mask = mask[y_start:y_end, :]
    4. resized_mask = cv2.resize(cropped_mask, TARGET_SIZE, interpolation=cv2.INTER_NEAREST)
    """
    h, _ = mask.shape[:2]
    y_start = int(h * TOP_CROP_RATIO)
    y_end = int(h * (1.0 - BOTTOM_CROP_RATIO))
    cropped_mask = mask[y_start:y_end, :]
    resized_mask = cv2.resize(cropped_mask, TARGET_SIZE, interpolation=cv2.INTER_NEAREST)
    return resized_mask


def run_audit():
    os.makedirs(REPORT_DIR, exist_ok=True)

    if not os.path.exists(RAW_MASK_DIR):
        raise FileNotFoundError(f"Raw mask directory not found: {RAW_MASK_DIR}")

    mask_files = sorted([f for f in os.listdir(RAW_MASK_DIR) if f.lower().endswith(".png")])
    if not mask_files:
        raise ValueError("No mask files found in raw directory.")

    print(f"Discovered {len(mask_files)} raw mask files to audit.")

    per_image_records = []
    heatmap_accum = np.zeros(TARGET_SIZE, dtype=np.float64)

    # Tracking metrics for summary
    distinct_sizes = {}
    masks_with_abnormal_values = []
    empty_masks = []
    missing_processed_files = []
    self_test_matches = 0

    crop_loss_records = []
    safety_margins = []
    multi_component_raw = []
    component_count_changes = []
    scar_area_fractions = []
    smallest_component_areas = []

    for f in tqdm(mask_files, desc="Auditing masks", unit="mask", file=sys.stdout):
        stem = os.path.splitext(f)[0]
        raw_mask_path = os.path.join(RAW_MASK_DIR, f)
        raw_mask = cv2.imread(raw_mask_path, cv2.IMREAD_GRAYSCALE)

        if raw_mask is None:
            print(f"ERROR: Could not load raw mask {raw_mask_path}")
            continue

        raw_h, raw_w = raw_mask.shape[:2]
        size_key = (raw_h, raw_w)
        distinct_sizes[size_key] = distinct_sizes.get(size_key, 0) + 1

        # Check unique values
        unique_vals = set(np.unique(raw_mask).tolist())
        if not unique_vals.issubset({0, 1}):
            masks_with_abnormal_values.append((stem, unique_vals))

        # Scar pixels
        scar_mask = (raw_mask == 1)
        scar_area_px = int(np.sum(scar_mask))
        scar_area_fraction_of_image = scar_area_px / float(raw_h * raw_w)
        scar_area_fractions.append(scar_area_fraction_of_image)

        if scar_area_px == 0:
            empty_masks.append(stem)

        # Crop boundaries as per process_dataset.py
        y_start = int(raw_h * TOP_CROP_RATIO)
        y_end = int(raw_h * (1.0 - BOTTOM_CROP_RATIO))

        # Pixels lost in crop
        top_strip = raw_mask[:y_start, :]
        bottom_strip = raw_mask[y_end:, :]
        scar_px_lost_in_top_crop = int(np.sum(top_strip == 1))
        scar_px_lost_in_bottom_crop = int(np.sum(bottom_strip == 1))
        total_scar_lost = scar_px_lost_in_top_crop + scar_px_lost_in_bottom_crop

        if total_scar_lost > 0:
            pct_lost = (total_scar_lost / scar_area_px * 100.0) if scar_area_px > 0 else 0.0
            crop_loss_records.append({
                "stem": stem,
                "scar_area_px": scar_area_px,
                "lost_top": scar_px_lost_in_top_crop,
                "lost_bottom": scar_px_lost_in_bottom_crop,
                "total_lost": total_scar_lost,
                "pct_lost": pct_lost,
            })

        # Bounding box & Safety margin
        if scar_area_px > 0:
            ys, xs = np.where(scar_mask)
            ymin, ymax = int(np.min(ys)), int(np.max(ys))
            xmin, xmax = int(np.min(xs)), int(np.max(xs))

            bbox_top_frac = ymin / float(raw_h)
            bbox_bottom_frac = ymax / float(raw_h)
            bbox_left_frac = xmin / float(raw_w)
            bbox_right_frac = xmax / float(raw_w)

            # Distance in rows from scar bbox to nearest crop line, negative if clipped
            dist_top = ymin - y_start
            dist_bottom = (y_end - 1) - ymax
            safety_margin_px = int(min(dist_top, dist_bottom))
        else:
            bbox_top_frac = 0.0
            bbox_bottom_frac = 0.0
            bbox_left_frac = 0.0
            bbox_right_frac = 0.0
            safety_margin_px = 0

        safety_margins.append(safety_margin_px)

        # Connected components on raw mask (connectivity=8)
        bin_raw = (raw_mask == 1).astype(np.uint8)
        num_labels_raw, labels_raw, stats_raw, _ = cv2.connectedComponentsWithStats(bin_raw, connectivity=8)
        if num_labels_raw > 1:
            num_components_raw = num_labels_raw - 1
            raw_comp_areas = [int(stats_raw[i, cv2.CC_STAT_AREA]) for i in range(1, num_labels_raw)]
            smallest_component_area_raw = min(raw_comp_areas)
        else:
            num_components_raw = 0
            raw_comp_areas = []
            smallest_component_area_raw = 0

        smallest_component_areas.append(smallest_component_area_raw)

        if num_components_raw >= 2:
            multi_component_raw.append({
                "stem": stem,
                "num_components": num_components_raw,
                "areas": sorted(raw_comp_areas, reverse=True)
            })

        # Self-test and processed mask check
        proc_mask_path = os.path.join(OUT_MASK_DIR, f"{stem}.png")
        if not os.path.exists(proc_mask_path):
            missing_processed_files.append(stem)
            saved_proc_mask = None
        else:
            saved_proc_mask = cv2.imread(proc_mask_path, cv2.IMREAD_GRAYSCALE)

        regen_proc_mask = crop_and_resize_mask(raw_mask)
        if saved_proc_mask is not None and np.array_equal(regen_proc_mask, saved_proc_mask):
            self_test_matches += 1
        elif saved_proc_mask is not None:
            print(f"WARNING: Self-test mismatch for {stem}")

        # Connected components on processed mask
        target_proc_mask = saved_proc_mask if saved_proc_mask is not None else regen_proc_mask
        bin_proc = (target_proc_mask == 1).astype(np.uint8)
        num_labels_proc, labels_proc, stats_proc, _ = cv2.connectedComponentsWithStats(bin_proc, connectivity=8)
        num_components_processed = max(0, num_labels_proc - 1)

        if num_components_raw != num_components_processed:
            component_count_changes.append({
                "stem": stem,
                "raw_count": num_components_raw,
                "proc_count": num_components_processed,
                "diff": num_components_processed - num_components_raw
            })

        # Accumulate heatmap: resize raw mask to 256x256 with INTER_NEAREST
        resized_raw = cv2.resize(raw_mask, TARGET_SIZE, interpolation=cv2.INTER_NEAREST)
        heatmap_accum += (resized_raw == 1).astype(np.float64)

        # Record for CSV
        per_image_records.append({
            "stem": stem,
            "raw_h": raw_h,
            "raw_w": raw_w,
            "scar_area_px": scar_area_px,
            "scar_area_fraction_of_image": f"{scar_area_fraction_of_image:.6f}",
            "bbox_top_frac": f"{bbox_top_frac:.6f}",
            "bbox_bottom_frac": f"{bbox_bottom_frac:.6f}",
            "bbox_left_frac": f"{bbox_left_frac:.6f}",
            "bbox_right_frac": f"{bbox_right_frac:.6f}",
            "scar_px_lost_in_top_crop": scar_px_lost_in_top_crop,
            "scar_px_lost_in_bottom_crop": scar_px_lost_in_bottom_crop,
            "safety_margin_px": safety_margin_px,
            "num_components_raw": num_components_raw,
            "num_components_processed": num_components_processed,
            "smallest_component_area_raw": smallest_component_area_raw,
        })

    # ── Write CSV ─────────────────────────────────────────────────────────────
    csv_fields = [
        "stem", "raw_h", "raw_w", "scar_area_px", "scar_area_fraction_of_image",
        "bbox_top_frac", "bbox_bottom_frac", "bbox_left_frac", "bbox_right_frac",
        "scar_px_lost_in_top_crop", "scar_px_lost_in_bottom_crop", "safety_margin_px",
        "num_components_raw", "num_components_processed", "smallest_component_area_raw"
    ]
    with open(CSV_PATH, "w", newline="", encoding="utf-8") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(per_image_records)
    print(f"\nSaved per-image audit to: {CSV_PATH}")

    # ── Self-Test Assertion ───────────────────────────────────────────────────
    total_masks = len(mask_files)
    print(f"Self-test: regenerated {self_test_matches}/{total_masks} processed masks identically matching saved files.")
    assert self_test_matches == total_masks, f"Self-test failed: only {self_test_matches}/{total_masks} matched!"

    # ── Generate Heatmap ──────────────────────────────────────────────────────
    max_heat = np.max(heatmap_accum)
    if max_heat > 0:
        heatmap_norm = (heatmap_accum / max_heat * 255.0).astype(np.uint8)
    else:
        heatmap_norm = np.zeros(TARGET_SIZE, dtype=np.uint8)

    heatmap_bgr = cv2.applyColorMap(heatmap_norm, cv2.COLORMAP_JET)

    # Draw two horizontal lines at crop positions (5% from top, 90% from top)
    y_line_top = int(TARGET_SIZE[1] * TOP_CROP_RATIO)                 # 5% -> row 12
    y_line_bottom = int(TARGET_SIZE[1] * (1.0 - BOTTOM_CROP_RATIO))   # 90% -> row 230

    # Draw visible lines (White BGR: 255, 255, 255, thickness=1)
    cv2.line(heatmap_bgr, (0, y_line_top), (TARGET_SIZE[0] - 1, y_line_top), (255, 255, 255), 1)
    cv2.line(heatmap_bgr, (0, y_line_bottom), (TARGET_SIZE[0] - 1, y_line_bottom), (255, 255, 255), 1)

    cv2.imwrite(HEATMAP_PATH, heatmap_bgr)
    print(f"Saved heatmap to: {HEATMAP_PATH}")

    # ── Generate Summary Report ───────────────────────────────────────────────
    summary_lines = []
    summary_lines.append("=" * 70)
    summary_lines.append("           AUDIT SUMMARY: ULTRASOUND SCAR MASKS")
    summary_lines.append("=" * 70)
    summary_lines.append(f"Total masks audited: {total_masks}")
    summary_lines.append(f"Self-test verification: {self_test_matches}/{total_masks} match identical processed masks.\n")

    # 1. Count of distinct sizes with top 10
    sorted_sizes = sorted(distinct_sizes.items(), key=lambda x: x[1], reverse=True)
    summary_lines.append(f"1. DISTINCT SIZES (raw_h, raw_w): {len(distinct_sizes)} distinct resolutions found.")
    summary_lines.append("   Top 10 resolutions by frequency:")
    for (h, w), count in sorted_sizes[:10]:
        pct = (count / total_masks) * 100.0
        summary_lines.append(f"     - {h}x{w:4d} : {count:3d} images ({pct:5.2f}%)")
    summary_lines.append("")

    # 2. Values other than {0,1}, empty masks, missing processed files
    summary_lines.append("2. ANOMALIES & INTEGRITY:")
    summary_lines.append(f"   - Masks with values other than {{0, 1}}: {len(masks_with_abnormal_values)}")
    if masks_with_abnormal_values:
        for stem, vals in masks_with_abnormal_values:
            summary_lines.append(f"       * {stem}: values = {sorted(list(vals))}")
    else:
        summary_lines.append("       * All masks contain strictly {0, 1} pixel values.")

    summary_lines.append(f"   - Empty masks (scar_area_px == 0): {len(empty_masks)}")
    if empty_masks:
        for stem in empty_masks:
            summary_lines.append(f"       * {stem}")
    else:
        summary_lines.append("       * No empty masks found.")

    summary_lines.append(f"   - Missing processed files: {len(missing_processed_files)}")
    if missing_processed_files:
        for stem in missing_processed_files:
            summary_lines.append(f"       * {stem}")
    else:
        summary_lines.append("       * All 256x256 processed mask files exist.")
    summary_lines.append("")

    # 3. Scar pixels lost in crop
    summary_lines.append("3. SCAR PIXEL LOSS FROM CROP:")
    summary_lines.append(f"   - Masks losing scar pixels to crop: {len(crop_loss_records)} / {total_masks}")
    if crop_loss_records:
        # Sort worst 10 by pct_lost descending, then total_lost descending
        sorted_loss = sorted(crop_loss_records, key=lambda x: (x["pct_lost"], x["total_lost"]), reverse=True)
        summary_lines.append("   - 10 worst affected masks:")
        summary_lines.append("       Stem           Raw Area  Lost Top  Lost Bottom  Total Lost   % Lost")
        summary_lines.append("       " + "-" * 62)
        for r in sorted_loss[:10]:
            summary_lines.append(
                f"       {r['stem']:<14} {r['scar_area_px']:8d} {r['lost_top']:9d} {r['lost_bottom']:12d} {r['total_lost']:11d} {r['pct_lost']:7.2f}%"
            )
    else:
        summary_lines.append("   - Zero masks lost scar pixels to the crop.")
    summary_lines.append("")

    # 4. Safety margin distribution
    margin_arr = np.array(safety_margins)
    margin_min = np.min(margin_arr)
    margin_p5 = np.percentile(margin_arr, 5)
    margin_median = np.median(margin_arr)
    summary_lines.append("4. SAFETY MARGIN (safety_margin_px):")
    summary_lines.append(f"   - Minimum:           {margin_min:d} px")
    summary_lines.append(f"   - 5th Percentile:    {margin_p5:.1f} px")
    summary_lines.append(f"   - Median:            {margin_median:.1f} px")
    summary_lines.append("")

    # 5. Connected components in raw masks
    summary_lines.append("5. MULTI-COMPONENT RAW MASKS (2+ components, connectivity=8):")
    summary_lines.append(f"   - Images with 2+ components: {len(multi_component_raw)} / {total_masks}")
    summary_lines.append("   - First 10 multi-component images with component areas:")
    for item in multi_component_raw[:10]:
        areas_str = ", ".join(str(a) for a in item["areas"])
        summary_lines.append(f"       * {item['stem']} ({item['num_components']} components): [{areas_str}]")
    summary_lines.append("")

    # 6. Component count changes raw -> processed
    summary_lines.append("6. COMPONENT COUNT CHANGES (raw vs processed):")
    summary_lines.append(f"   - Images where component count changed: {len(component_count_changes)} / {total_masks}")
    if component_count_changes:
        summary_lines.append("   - Listing of changed images:")
        summary_lines.append("       Stem           Raw Comps  Proc Comps  Change")
        summary_lines.append("       " + "-" * 45)
        for ch in component_count_changes:
            sign = "+" if ch["diff"] > 0 else ""
            summary_lines.append(f"       {ch['stem']:<14} {ch['raw_count']:9d} {ch['proc_count']:11d}  {sign}{ch['diff']}")
    else:
        summary_lines.append("   - No changes in component count observed.")
    summary_lines.append("")

    # 7. Distribution of scar_area_fraction_of_image and smallest_component_area_raw
    frac_arr = np.array(scar_area_fractions)
    smallest_arr = np.array(smallest_component_areas)

    summary_lines.append("7. STATISTICAL DISTRIBUTIONS (min, p5, median, max):")
    summary_lines.append("   - scar_area_fraction_of_image:")
    summary_lines.append(f"       * Min:    {np.min(frac_arr):.6f} ({np.min(frac_arr)*100:.4f}%)")
    summary_lines.append(f"       * p5:     {np.percentile(frac_arr, 5):.6f} ({np.percentile(frac_arr, 5)*100:.4f}%)")
    summary_lines.append(f"       * Median: {np.median(frac_arr):.6f} ({np.median(frac_arr)*100:.4f}%)")
    summary_lines.append(f"       * Max:    {np.max(frac_arr):.6f} ({np.max(frac_arr)*100:.4f}%)")
    summary_lines.append("   - smallest_component_area_raw (in pixels):")
    summary_lines.append(f"       * Min:    {np.min(smallest_arr):.1f}")
    summary_lines.append(f"       * p5:     {np.percentile(smallest_arr, 5):.1f}")
    summary_lines.append(f"       * Median: {np.median(smallest_arr):.1f}")
    summary_lines.append(f"       * Max:    {np.max(smallest_arr):.1f}")
    summary_lines.append("=" * 70)

    summary_text = "\n".join(summary_lines)
    with open(SUMMARY_PATH, "w", encoding="utf-8") as f_sum:
        f_sum.write(summary_text)
    print(f"Saved audit summary to: {SUMMARY_PATH}\n")

    # Also print directly to terminal
    print(summary_text)


if __name__ == "__main__":
    run_audit()
