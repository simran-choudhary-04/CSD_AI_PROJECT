"""
Generate overlay grid visualizations for ultrasound scar segmentation.

Groups generated:
(a) overlay_a_clipped.png & overlay_a_clipped_b.png: all 22 images that lose scar pixels to the crop, sorted by % lost descending.
(b) overlay_b_split.png: 5 split images + 6 images with a 1-pixel second component (isolated pixel circled in cyan).
(c) overlay_c_smallest.png: 12 images with the smallest scar_area_fraction_of_image.
(d) overlay_d_random.png & overlay_d_random_b.png: 24 random images (seed=42) across 2 figures.
(e) overlay_e_sizes.png: one image from each of the top 12 most common raw sizes.
"""

import os
import sys
import csv
import random
import cv2
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

RAW_BASE_DIR = os.path.join("data", "VOC2007")
RAW_IMG_DIR  = os.path.join(RAW_BASE_DIR, "JPEGImages")
RAW_MASK_DIR = os.path.join(RAW_BASE_DIR, "SegmentationClass")

REPORTS_DIR  = "reports"
CSV_PATH     = os.path.join(REPORTS_DIR, "audit_per_image.csv")

TOP_CROP_RATIO    = 0.05
BOTTOM_CROP_RATIO = 0.10


def render_grid_figure(stems: list[str],
                        out_path: str,
                        cyan_circles_dict: dict[str, list[tuple[int, int]]] = None) -> None:
    """
    Renders 12 images in a 3 rows x 4 cols grid.
    - Mask contour drawn in red (via cv2.findContours).
    - Top-5% and bottom-90% crop lines as dashed yellow lines.
    - Title = stem + raw size (h x w).
    - If cyan_circles_dict is provided, circles isolated coordinates in cyan.
    """
    fig, axes = plt.subplots(3, 4, figsize=(18, 13))
    axes_flat = axes.flatten()

    for idx, stem in enumerate(stems):
        ax = axes_flat[idx]
        img_path = os.path.join(RAW_IMG_DIR, f"{stem}.jpg")
        mask_path = os.path.join(RAW_MASK_DIR, f"{stem}.png")

        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            raise FileNotFoundError(f"Failed to load image: {img_path}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Failed to load mask: {mask_path}")

        h, w = img_rgb.shape[:2]

        # Draw mask contour in red (cv2.findContours)
        bin_mask = (mask == 1).astype(np.uint8)
        contours, _ = cv2.findContours(bin_mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        img_disp = img_rgb.copy()
        cv2.drawContours(img_disp, contours, -1, color=(255, 0, 0), thickness=2)

        # Draw cyan circles for isolated pixels if specified
        if cyan_circles_dict and stem in cyan_circles_dict:
            for (cx, cy) in cyan_circles_dict[stem]:
                # Draw on image array
                cv2.circle(img_disp, (cx, cy), radius=14, color=(0, 255, 255), thickness=2)
                # Also add as matplotlib artist for sharpness
                circle = plt.Circle((cx, cy), radius=14, color='cyan', fill=False, linewidth=2.0)
                ax.add_patch(circle)

        ax.imshow(img_disp)

        # Top-5% and bottom-90% crop lines as dashed horizontal lines in yellow
        y_top = int(h * TOP_CROP_RATIO)
        y_bottom = int(h * (1.0 - BOTTOM_CROP_RATIO))
        ax.axhline(y=y_top, color='yellow', linestyle='--', linewidth=1.5)
        ax.axhline(y=y_bottom, color='yellow', linestyle='--', linewidth=1.5)

        # Title = stem + raw size (h x w)
        ax.set_title(f"{stem} ({h}x{w})", fontsize=11, fontweight='bold', pad=4)
        ax.axis('off')

    # Turn off unused subplot axes if fewer than 12 images
    for idx in range(len(stems), len(axes_flat)):
        axes_flat[idx].axis('off')

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def main():
    os.makedirs(REPORTS_DIR, exist_ok=True)

    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"Audit CSV missing: {CSV_PATH}. Run src/audit_masks.py first.")

    with open(CSV_PATH, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        records = list(reader)

    print(f"Loaded {len(records)} records from {CSV_PATH}")
    saved_files = []

    # ── Group (a): All 22 images that lose scar pixels to crop, sorted by % lost descending ──
    clipped_records = []
    for r in records:
        lost_top = int(r["scar_px_lost_in_top_crop"])
        lost_bottom = int(r["scar_px_lost_in_bottom_crop"])
        total_lost = lost_top + lost_bottom
        if total_lost > 0:
            scar_area = int(r["scar_area_px"])
            pct_lost = (total_lost / scar_area * 100.0) if scar_area > 0 else 0.0
            clipped_records.append({
                "stem": r["stem"],
                "total_lost": total_lost,
                "pct_lost": pct_lost
            })

    clipped_records.sort(key=lambda x: (x["pct_lost"], x["total_lost"]), reverse=True)
    clipped_stems = [x["stem"] for x in clipped_records]
    print(f"Group (a): Found {len(clipped_stems)} clipped images.")

    # Split into figures of 12
    stems_a1 = clipped_stems[:12]
    out_a1 = os.path.join(REPORTS_DIR, "overlay_a_clipped.png")
    render_grid_figure(stems_a1, out_a1)
    saved_files.append(out_a1)
    # Also save alias _1
    out_a1_alias = os.path.join(REPORTS_DIR, "overlay_a_clipped_1.png")
    render_grid_figure(stems_a1, out_a1_alias)
    saved_files.append(out_a1_alias)

    stems_a2 = clipped_stems[12:]
    out_a2 = os.path.join(REPORTS_DIR, "overlay_a_clipped_b.png")
    render_grid_figure(stems_a2, out_a2)
    saved_files.append(out_a2)
    out_a2_alias = os.path.join(REPORTS_DIR, "overlay_a_clipped_2.png")
    render_grid_figure(stems_a2, out_a2_alias)
    saved_files.append(out_a2_alias)

    # ── Group (b): 5 split images + 6 images with 1-pixel component ─────────────
    split_stems = ["203", "246", "431", "494", "615"]
    one_pixel_stems = ["1083", "504", "620", "663", "770", "788"]
    group_b_stems = split_stems + one_pixel_stems
    print(f"Group (b): {len(group_b_stems)} images ({len(split_stems)} split + {len(one_pixel_stems)} 1-pixel).")

    # Locate coordinates of the 1-pixel components
    cyan_circles = {}
    for stem in one_pixel_stems:
        m_path = os.path.join(RAW_MASK_DIR, f"{stem}.png")
        mask_arr = cv2.imread(m_path, cv2.IMREAD_GRAYSCALE)
        bin_m = (mask_arr == 1).astype(np.uint8)
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bin_m, connectivity=8)
        coords = []
        for lbl in range(1, num_labels):
            if stats[lbl, cv2.CC_STAT_AREA] == 1:
                cx = stats[lbl, cv2.CC_STAT_LEFT]
                cy = stats[lbl, cv2.CC_STAT_TOP]
                coords.append((cx, cy))
        cyan_circles[stem] = coords

    out_b = os.path.join(REPORTS_DIR, "overlay_b_split.png")
    render_grid_figure(group_b_stems, out_b, cyan_circles_dict=cyan_circles)
    saved_files.append(out_b)

    # ── Group (c): 12 images with smallest scar_area_fraction_of_image ─────────
    sorted_by_scar_frac = sorted(records, key=lambda x: float(x["scar_area_fraction_of_image"]))
    smallest_stems = [x["stem"] for x in sorted_by_scar_frac[:12]]
    print(f"Group (c): 12 images with smallest scar fraction.")

    out_c = os.path.join(REPORTS_DIR, "overlay_c_smallest.png")
    render_grid_figure(smallest_stems, out_c)
    saved_files.append(out_c)

    # ── Group (d): 24 random images (seed=42) over 2 figures ──────────────────
    all_stems = sorted([r["stem"] for r in records])
    rng = random.Random(42)
    random_24 = rng.sample(all_stems, 24)
    print(f"Group (d): 24 random images sampled with seed=42.")

    stems_d1 = random_24[:12]
    out_d1 = os.path.join(REPORTS_DIR, "overlay_d_random.png")
    render_grid_figure(stems_d1, out_d1)
    saved_files.append(out_d1)
    out_d1_alias = os.path.join(REPORTS_DIR, "overlay_d_random_1.png")
    render_grid_figure(stems_d1, out_d1_alias)
    saved_files.append(out_d1_alias)

    stems_d2 = random_24[12:]
    out_d2 = os.path.join(REPORTS_DIR, "overlay_d_random_b.png")
    render_grid_figure(stems_d2, out_d2)
    saved_files.append(out_d2)
    out_d2_alias = os.path.join(REPORTS_DIR, "overlay_d_random_2.png")
    render_grid_figure(stems_d2, out_d2_alias)
    saved_files.append(out_d2_alias)

    # ── Group (e): One image from each of the top 12 most common raw sizes ────
    size_counts = {}
    size_to_stems = {}
    for r in records:
        size = (int(r["raw_h"]), int(r["raw_w"]))
        size_counts[size] = size_counts.get(size, 0) + 1
        if size not in size_to_stems:
            size_to_stems[size] = []
        size_to_stems[size].append(r["stem"])

    top_12_sizes = sorted(size_counts.keys(), key=lambda s: size_counts[s], reverse=True)[:12]
    sizes_stems = [size_to_stems[s][0] for s in top_12_sizes]
    print(f"Group (e): Selected one image from each of the top 12 most common sizes.")

    out_e = os.path.join(REPORTS_DIR, "overlay_e_sizes.png")
    render_grid_figure(sizes_stems, out_e)
    saved_files.append(out_e)

    # ── Print List of Saved Files ─────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("ALL FILES SAVED:")
    print("=" * 60)
    for p in saved_files:
        size_bytes = os.path.getsize(p)
        print(f"  - {p} ({size_bytes:,} bytes)")
    print("=" * 60)


if __name__ == "__main__":
    main()
