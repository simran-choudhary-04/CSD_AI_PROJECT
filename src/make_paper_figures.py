"""
src/make_paper_figures.py: Generate Publication-Grade 300-DPI IEEE Figures for
Ultrasound Cesarean Scar Defect (CSD) Segmentation.

Figures:
1. fig1_dataset_audit.png: 3-panel dataset audit & naive cropping danger.
2. fig2_training_curves.png: 2-panel learning curves for U-Net, DeepLabV3+, U-Net++.
3. fig3_arch_heatmaps.png: 4-row x 5-col validation visual comparison across architectures.
4. fig4_cv_and_terciles.png: 2-panel quantitative summary (models, OOF, test ensemble, terciles).
5. fig5_test_results_panel.png: 2-part test evaluation (confusion matrix + 4-case qualitative strip).
"""

import os
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import re
import json
import csv
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.lines as mlines
from matplotlib.colors import LinearSegmentedColormap
from mpl_toolkits.axes_grid1 import make_axes_locatable

import torch
import segmentation_models_pytorch as smp
from src.dataset import CSDDataset

# Set publication style typography and aesthetics
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.labelsize": 9,
    "axes.labelweight": "bold",
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "figure.titlesize": 11,
    "figure.titleweight": "bold",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "grid.color": "#e0e0e0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.5,
})

# Colorblind-friendly palette (Okabe-Ito inspired)
C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_GREEN = "#009E73"
C_VERMILLION = "#D55E00"
C_PURPLE = "#CC79A7"
C_GREY = "#555555"
C_CYAN = "#00E5FF"     # High-contrast GT contour
C_MAGENTA = "#FF007F"  # High-contrast Pred contour
C_YELLOW = "#FFD700"

OUT_DIR = os.path.join("reports", "paper_figures")
os.makedirs(OUT_DIR, exist_ok=True)


# =============================================================================
# FIGURE 1: DATASET AUDIT & NAIVE CROPPING HAZARD
# =============================================================================
def make_figure_1():
    print("Generating Figure 1: Dataset Audit & Naive Cropping Hazard...")
    fig = plt.figure(figsize=(15, 4.8), facecolor="white")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1.0, 1.2], wspace=0.28)

    # -------------------------------------------------------------------------
    # Panel (a): Top 10 Resolutions Bar Chart (Parsed directly from audit_summary.txt)
    # -------------------------------------------------------------------------
    ax_a = fig.add_subplot(gs[0, 0])
    
    with open("reports/audit_summary.txt", "r") as f:
        audit_text = f.read()
    
    matches = re.findall(r"-\s*(\d+\s*x\s*\d+)\s*:\s*(\d+)\s*images\s*\(\s*([\d\.]+)%\)", audit_text)
    assert len(matches) == 10, f"Expected 10 top resolutions in audit_summary.txt, found {len(matches)}"
    top_res = [(m[0].replace(" ", ""), int(m[1]), float(m[2])) for m in matches]
    assert top_res[0] == ("474x478", 41, 8.18), f"First resolution unexpected: {top_res[0]}"

    labels = [r[0] for r in top_res][::-1]
    counts = [r[1] for r in top_res][::-1]
    pcts = [r[2] for r in top_res][::-1]

    y_pos = np.arange(len(labels))
    bars = ax_a.barh(y_pos, counts, color=C_BLUE, alpha=0.85, edgecolor="#004c75", height=0.68)
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(labels, fontweight="medium")
    ax_a.set_xlabel("Scan Count (N = 501)")
    ax_a.set_title("(a) Top 10 Raw Image Resolutions\n[76 Distinct Sizes Across 501 Scans]", loc="left", pad=8)
    ax_a.set_xlim(0, 53)  # Expanded to 53 for clear whitespace from right spine
    ax_a.grid(True, axis="x", alpha=0.6)

    for bar, count, pct in zip(bars, counts, pcts):
        w = bar.get_width()
        ax_a.text(w + 0.9, bar.get_y() + bar.get_height() / 2.0, f"{count} ({pct:.1f}%)",
                  va="center", ha="left", fontsize=7.5, color="#222222", fontweight="bold")

    # -------------------------------------------------------------------------
    # Panel (b): Normalized Scar Spatial Density & Cropping Cutoff Lines
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(gs[0, 1])
    
    # Accumulate normalized mask density across all 501 masks
    mask_dir = os.path.join("data", "VOC2007", "SegmentationClass")
    heat_grid = np.zeros((100, 100), dtype=np.float32)
    bottom_stems = [393, 620, 680]
    stem_centroids = {}

    for stem_file in os.listdir(mask_dir):
        if not stem_file.endswith(".png"):
            continue
        stem_str = os.path.splitext(stem_file)[0]
        m = cv2.imread(os.path.join(mask_dir, stem_file), cv2.IMREAD_GRAYSCALE)
        if m is None:
            continue
        m_bin = (m == 1).astype(np.float32)
        h, w = m_bin.shape
        m_norm = cv2.resize(m_bin, (100, 100), interpolation=cv2.INTER_LINEAR)
        heat_grid += m_norm
        
        # Track bottom stems
        stem_int = int(stem_str)
        if stem_int in bottom_stems:
            ys, xs = np.where(m_bin == 1)
            if len(ys) > 0:
                stem_centroids[stem_int] = (xs.mean() / w, ys.mean() / h)

    heat_grid /= heat_grid.max()
    im_b = ax_b.imshow(heat_grid, cmap="inferno", extent=[0, 1, 1, 0], aspect="auto", origin="upper")
    
    # Naive cropping lines (5% top, 10% bottom)
    ax_b.axhline(0.05, color="#00E5FF", linestyle="--", linewidth=1.4, label="Naive 5% Top Crop")
    ax_b.axhline(0.90, color="#FF0055", linestyle="--", linewidth=1.6, label="Naive 10% Bottom Crop")
    
    # Mark bottom border stems with non-colliding callouts inside plot frame
    colors = {393: "#00FF66", 620: "#FFEA00", 680: "#00E5FF"}
    for st, (cx, cy) in stem_centroids.items():
        ax_b.plot(cx, cy, marker="o", markersize=7, markeredgecolor="black", markeredgewidth=1.2, color=colors[st])

    # Stem 393: cx ~ 0.0999, cy ~ 0.9152 -> text at (0.15, 0.79) shifted right away from y-axis
    c393_x, c393_y = stem_centroids[393]
    ax_b.annotate(f"Stem 393\n(y={c393_y:.2f})", xy=(c393_x, c393_y), xytext=(0.15, 0.79),
                  ha="center", fontsize=7.5, color="white", fontweight="bold",
                  bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.75, edgecolor="none"),
                  arrowprops=dict(arrowstyle="->", color=colors[393], lw=1.2))

    # Stem 620: cx ~ 0.2529, cy ~ 0.9911 -> text at (0.28, 0.87)
    c620_x, c620_y = stem_centroids[620]
    ax_b.annotate(f"Stem 620\n(y={c620_y:.2f})", xy=(c620_x, c620_y), xytext=(0.28, 0.87),
                  ha="center", fontsize=7.5, color="white", fontweight="bold",
                  bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.75, edgecolor="none"),
                  arrowprops=dict(arrowstyle="->", color=colors[620], lw=1.2))

    # Stem 680: cx ~ 0.5223, cy ~ 0.9905 -> text at (0.62, 0.84) cleanly inside plot frame
    c680_x, c680_y = stem_centroids[680]
    ax_b.annotate(f"Stem 680\n(y={c680_y:.2f})", xy=(c680_x, c680_y), xytext=(0.62, 0.84),
                  ha="center", fontsize=7.5, color="white", fontweight="bold",
                  bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.75, edgecolor="none"),
                  arrowprops=dict(arrowstyle="->", color=colors[680], lw=1.2))

    ax_b.set_xlim(0, 1)
    ax_b.set_ylim(1, 0)
    ax_b.set_xlabel("Normalized Horizontal Position (X / W)")
    ax_b.set_ylabel("Normalized Vertical Position (Y / H)")
    ax_b.set_title("(b) Spatial Scar Distribution & Naive Crop Danger\n[22 Scars Clipped by Bottom 10% Cutoff]", loc="left", pad=8)
    ax_b.legend(loc="upper left", framealpha=0.85, fontsize=7.5)

    divider = make_axes_locatable(ax_b)
    cax = divider.append_axes("right", size="4%", pad=0.08)
    cb = fig.colorbar(im_b, cax=cax)
    cb.set_label("Normalized Scar Density", fontsize=8)

    # -------------------------------------------------------------------------
    # Panel (c): Stem 680 Comparison (Naive Crop Loss vs. Zero-Crop Letterbox)
    # -------------------------------------------------------------------------
    ax_c = fig.add_subplot(gs[0, 2])
    raw_img_680 = cv2.imread(os.path.join("data", "VOC2007", "JPEGImages", "680.jpg"))
    raw_img_680 = cv2.cvtColor(raw_img_680, cv2.COLOR_BGR2RGB)
    raw_mask_680 = cv2.imread(os.path.join("data", "VOC2007", "SegmentationClass", "680.png"), cv2.IMREAD_GRAYSCALE)
    clean_gt_680 = (raw_mask_680 == 1).astype(np.uint8)
    h_680, w_680 = clean_gt_680.shape

    naive_bottom = int(h_680 * 0.90)

    # Apply translucent red overlay on cropped region (bottom 10%)
    overlay = raw_img_680.copy()
    overlay[naive_bottom:h_680, :] = [255, 30, 60]
    disp_680 = cv2.addWeighted(overlay, 0.45, raw_img_680, 0.55, 0)

    # Draw Cyan GT contour ON TOP of the red crop region so it is vibrant and sharp
    contours_680, _ = cv2.findContours(clean_gt_680, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(disp_680, contours_680, -1, (0, 230, 255), 2)  # Cyan contour

    ax_c.imshow(disp_680)
    ax_c.axhline(naive_bottom, color="#FF0055", linestyle="--", linewidth=1.8)
    ax_c.text(w_680 * 0.02, naive_bottom - 12, "Naive 10% Bottom Crop Boundary", color="#FF0055", fontsize=7.2, fontweight="bold",
              bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.9, edgecolor="#FF0055"))

    # Compute centroid of GT scar on Stem 680
    ys, xs = np.where(clean_gt_680 == 1)
    scar_cx = xs.mean()
    scar_cy = ys.mean()

    # Move callout badge above crop line with leader arrow down to the cyan contour
    ax_c.annotate("SCAR 100% LOST BY NAIVE CROP\n(GT Area = 282 px -> 0 px)",
                  xy=(scar_cx, scar_cy),
                  xytext=(w_680 * 0.60, naive_bottom - 50),
                  ha="center", va="center",
                  fontsize=8, fontweight="bold", color="white",
                  bbox=dict(boxstyle="round,pad=0.35", facecolor="#FF0055", alpha=0.92, edgecolor="none"),
                  arrowprops=dict(arrowstyle="->", color="#FF0055", lw=1.6))

    ax_c.set_title("(c) Naive Cropping Disaster on Stem 680\n[Zero-Crop Letterboxing Preserves Intact]", loc="left", pad=8)
    ax_c.set_xticks([])
    ax_c.set_yticks([])

    out_path = os.path.join(OUT_DIR, "fig1_dataset_audit.png")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved: {out_path}")


# =============================================================================
# FIGURE 2: LEARNING CURVES ACROSS ARCHITECTURES
# =============================================================================
def make_figure_2():
    print("Generating Figure 2: Learning Curves Across Architectures...")
    df_u = pd.read_csv("runs/f1_unet_r34_384_s42_final/metrics.csv")
    df_d = pd.read_csv("runs/f1_dlv3p_r34_384_s42_final/metrics.csv")
    df_p = pd.read_csv("runs/f1_upp_r34_384_s42_final/metrics.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6), facecolor="white")

    # -------------------------------------------------------------------------
    # Panel (a): Validation Mean Dice vs. Epoch
    # -------------------------------------------------------------------------
    ax1.plot(df_u["epoch"], df_u["val_dice"], color=C_BLUE, linewidth=2.0, label="U-Net 384 (60 Ep)")
    ax1.plot(df_d["epoch"], df_d["val_dice"], color=C_ORANGE, linewidth=1.8, label="DeepLabV3+ 384 (56 Ep)")
    ax1.plot(df_p["epoch"], df_p["val_dice"], color=C_VERMILLION, linewidth=1.8, linestyle="-.", label="U-Net++ 384 (Stopped Ep 32)")

    # Best epoch identification
    best_u_ep = int(df_u.loc[df_u["val_dice"].idxmax()]["epoch"])
    best_u_val = df_u["val_dice"].max()
    best_d_ep = int(df_d.loc[df_d["val_dice"].idxmax()]["epoch"])
    best_d_val = df_d["val_dice"].max()
    best_p_ep = int(df_p.loc[df_p["val_dice"].idxmax()]["epoch"])
    best_p_val = df_p["val_dice"].max()

    assert best_u_ep == 49 and abs(best_u_val - 0.7534) < 1e-3, f"Unexpected U-Net best: Ep {best_u_ep}, Val {best_u_val}"
    assert best_d_ep == 41 and abs(best_d_val - 0.7474) < 1e-3, f"Unexpected DLV3+ best: Ep {best_d_ep}, Val {best_d_val}"
    assert best_p_ep == 17 and abs(best_p_val - 0.7356) < 1e-3, f"Unexpected U-Net++ best: Ep {best_p_ep}, Val {best_p_val}"

    ax1.scatter([best_u_ep], [best_u_val], color=C_BLUE, s=90, zorder=5, edgecolors="black", linewidths=1.2)
    ax1.scatter([best_d_ep], [best_d_val], color=C_ORANGE, s=90, zorder=5, edgecolors="black", linewidths=1.2)
    ax1.scatter([best_p_ep], [best_p_val], color=C_VERMILLION, s=90, zorder=5, edgecolors="black", linewidths=1.2)

    # Non-overlapping callout boxes:
    # U-Net++ Ep 17 left/lower-left: xy=(17, 0.7356), xytext=(6, 0.61)
    ax1.annotate(f"U-Net++ Best: {best_p_val:.4f}\n(Epoch {best_p_ep})",
                 xy=(best_p_ep, best_p_val), xytext=(6, 0.61),
                 arrowprops=dict(arrowstyle="->", color=C_VERMILLION, lw=1.2), fontsize=8, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=C_VERMILLION, alpha=0.9))

    # DLV3+ Ep 41 center-lower: xy=(41, 0.7474), xytext=(26, 0.58)
    ax1.annotate(f"DeepLabV3+: {best_d_val:.4f}\n(Epoch {best_d_ep})",
                 xy=(best_d_ep, best_d_val), xytext=(26, 0.58),
                 arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.2), fontsize=8, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=C_ORANGE, alpha=0.9))

    # U-Net Ep 49 upper-right: xy=(49, 0.7534), xytext=(36, 0.81)
    ax1.annotate("U-Net Best: 0.7533*\n(re-evaluated best.pt)",
                 xy=(best_u_ep, best_u_val), xytext=(36, 0.81),
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.2), fontsize=8, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor=C_BLUE, alpha=0.9))

    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Validation Mean Dice Score")
    ax1.set_title("(a) Fold-1 Validation Dice Convergence Across Architectures", loc="left", pad=8)
    ax1.set_xlim(1, 62)
    ax1.set_ylim(0.40, 0.86)
    ax1.grid(True, alpha=0.6)
    ax1.legend(loc="lower right", framealpha=0.9, fontsize=8)

    # -------------------------------------------------------------------------
    # Panel (b): Training vs. Validation Loss Dynamics
    # -------------------------------------------------------------------------
    ax2.plot(df_u["epoch"], df_u["train_loss"], color=C_BLUE, linestyle="--", linewidth=1.5, label="U-Net Train Loss")
    ax2.plot(df_u["epoch"], df_u["val_loss"], color=C_BLUE, linewidth=2.0, label="U-Net Val Loss")
    
    ax2.plot(df_p["epoch"], df_p["train_loss"], color=C_VERMILLION, linestyle="--", linewidth=1.5, label="U-Net++ Train Loss")
    ax2.plot(df_p["epoch"], df_p["val_loss"], color=C_VERMILLION, linewidth=2.0, label="U-Net++ Val Loss")

    best_p_loss = df_p.loc[df_p["epoch"] == best_p_ep, "val_loss"].values[0]
    ax2.axvline(best_p_ep, color=C_VERMILLION, linestyle=":", alpha=0.8)
    ax2.annotate("U-Net++ best checkpoint (Ep 17);\nearly stop at Ep 32 (val-Dice patience = 15)",
                 xy=(best_p_ep, best_p_loss), xytext=(22, 0.46),
                 arrowprops=dict(arrowstyle="->", color=C_VERMILLION, lw=1.2), fontsize=8, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=C_VERMILLION, alpha=0.92))

    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Combined Loss (BCE + Dice)")
    ax2.set_title("(b) Training and Validation Loss (Fold 1)", loc="left", pad=8)
    ax2.set_xlim(1, 62)
    ax2.set_ylim(0.10, 0.75)
    ax2.grid(True, alpha=0.6)
    ax2.legend(loc="upper right", framealpha=0.9, fontsize=8)

    plt.tight_layout(rect=[0, 0.04, 1, 1])
    fig.text(0.5, 0.01, "*Note: 0.7533 reflects post-hoc re-evaluation of best.pt on the validation fold (0.7534 logged in the epoch-end loop). U-Net++ early stop used val-Dice patience=15 under CosineAnnealingLR(T_max=60).",
             ha="center", fontsize=7.5, color="#555555", style="italic")
    plt.subplots_adjust(bottom=0.12)
    out_path = os.path.join(OUT_DIR, "fig2_training_curves.png")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved: {out_path}")


# =============================================================================
# FIGURE 3: ARCHITECTURE VISUAL COMPARISON GRID (4 ROWS x 5 COLS)
# =============================================================================
def make_figure_3():
    print("Generating Figure 3: Architecture Visual Heatmaps Grid (4x5)...")
    stems = [2, 909, 494, 712]
    row_titles = [
        "Case 1: Typical Scar\n(Stem 2)",
        "Case 2: Small Scar\n(Stem 909)",
        "Case 3: Elongated Scar\n(Stem 494)",
        "Case 4: Difficult Distractor\n(Stem 712)"
    ]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def load_model(run_dir, arch):
        ckpt_path = os.path.join(run_dir, "best.pt")
        if arch == "unet":
            m = smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1)
        elif arch == "deeplabv3plus":
            m = smp.DeepLabV3Plus(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1)
        elif arch == "unetplusplus":
            m = smp.UnetPlusPlus(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        m.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
        m.to(device)
        m.eval()
        return m

    m_unet = load_model("runs/f1_unet_r34_384_s42_final", "unet")
    m_dlv3p = load_model("runs/f1_dlv3p_r34_384_s42_final", "deeplabv3plus")
    m_upp = load_model("runs/f1_upp_r34_384_s42_final", "unetplusplus")

    # Load dataset
    split_file = os.path.join("data", "splits", "split_v1.json")
    ds = CSDDataset(split_json=split_file, role="val", fold=1, size=384, augment=False)
    stem_to_idx = {str(ds[i]["stem"]): i for i in range(len(ds))}

    # Load per-image CSVs for exact Dice & verify with asserts
    df_u = pd.read_csv("reports/eval_f1_unet_r34_384_s42_final_val_per_image.csv").set_index("stem")
    df_d = pd.read_csv("reports/eval_f1_dlv3p_r34_384_s42_final_val_per_image.csv").set_index("stem")
    df_p = pd.read_csv("reports/eval_f1_upp_r34_384_s42_final_val_per_image.csv").set_index("stem")

    expected_dice = {
        2:   {"unet": 0.9422, "dlv3p": 0.9264, "upp": 0.9308},
        909: {"unet": 0.4925, "dlv3p": 0.7421, "upp": 0.0000},
        494: {"unet": 0.7642, "dlv3p": 0.7370, "upp": 0.7005},
        712: {"unet": 0.1855, "dlv3p": 0.0298, "upp": 0.0370},
    }
    for st in stems:
        d_u = float(df_u.loc[st, "dice"])
        d_d = float(df_d.loc[st, "dice"])
        d_p = float(df_p.loc[st, "dice"])
        assert abs(d_u - expected_dice[st]["unet"]) < 1e-3, f"Stem {st} UNet mismatch: {d_u} vs {expected_dice[st]['unet']}"
        assert abs(d_d - expected_dice[st]["dlv3p"]) < 1e-3, f"Stem {st} DLV3+ mismatch: {d_d} vs {expected_dice[st]['dlv3p']}"
        assert abs(d_p - expected_dice[st]["upp"]) < 1e-3, f"Stem {st} U-Net++ mismatch: {d_p} vs {expected_dice[st]['upp']}"

    fig, axes = plt.subplots(4, 5, figsize=(14, 11), facecolor="white")
    col_headers = [
        "Raw Image + GT (Cyan)",
        "U-Net 384 Contour",
        "U-Net 384 Prob Map",
        "DeepLabV3+ 384 Prob Map",
        "U-Net++ 384 Prob Map"
    ]

    for col_idx, h_text in enumerate(col_headers):
        axes[0, col_idx].set_title(h_text, fontsize=9.5, fontweight="bold", pad=8)

    # Legend above Cols 1-2 using mlines.Line2D handles
    handle_gt = mlines.Line2D([], [], color="#00F0FF", lw=2, label="Ground Truth (Cyan)")
    handle_pred = mlines.Line2D([], [], color="#FF0080", lw=2, label="U-Net Prediction (Magenta)")
    fig.legend(handles=[handle_gt, handle_pred], loc="upper left", bbox_to_anchor=(0.08, 0.985),
               ncol=2, framealpha=0.9, fontsize=8.5)

    for row_idx, stem in enumerate(stems):
        idx = stem_to_idx[str(stem)]
        sample = ds[idx]
        img_tensor = sample["image"].unsqueeze(0).to(device)
        gt_bin = (sample["mask"][0] >= 0.5).numpy().astype(np.uint8)

        # Denormalize image for display
        raw_disp = sample["image"].permute(1, 2, 0).numpy().copy()
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        raw_disp = np.clip((raw_disp * std + mean) * 255.0, 0, 255).astype(np.uint8)

        with torch.no_grad():
            if torch.cuda.is_available():
                with torch.amp.autocast("cuda"):
                    prob_u = torch.sigmoid(m_unet(img_tensor))[0, 0].cpu().numpy()
                    prob_d = torch.sigmoid(m_dlv3p(img_tensor))[0, 0].cpu().numpy()
                    prob_p = torch.sigmoid(m_upp(img_tensor))[0, 0].cpu().numpy()
            else:
                prob_u = torch.sigmoid(m_unet(img_tensor))[0, 0].cpu().numpy()
                prob_d = torch.sigmoid(m_dlv3p(img_tensor))[0, 0].cpu().numpy()
                prob_p = torch.sigmoid(m_upp(img_tensor))[0, 0].cpu().numpy()

        pred_u_bin = (prob_u >= 0.5).astype(np.uint8)

        # Exact Dice scores from per-image CSVs
        dice_u = float(df_u.loc[stem, "dice"])
        dice_d = float(df_d.loc[stem, "dice"])
        dice_p = float(df_p.loc[stem, "dice"])

        # 1. Raw + GT (Cyan)
        im1 = raw_disp.copy()
        contours_gt, _ = cv2.findContours(gt_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(im1, contours_gt, -1, (0, 240, 255), 2)
        axes[row_idx, 0].imshow(im1)
        axes[row_idx, 0].set_ylabel(row_titles[row_idx], fontsize=8.5, fontweight="bold")

        # 2. U-Net 384 Contour + Dice
        im2 = raw_disp.copy()
        cv2.drawContours(im2, contours_gt, -1, (0, 240, 255), 2)
        contours_u, _ = cv2.findContours(pred_u_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(im2, contours_u, -1, (255, 0, 128), 2)
        axes[row_idx, 1].imshow(im2)
        axes[row_idx, 1].text(12, 360, f"Dice: {dice_u:.4f}", color="white", fontsize=8, fontweight="bold",
                              bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.75, edgecolor="none"))

        # 3. U-Net 384 Prob Map
        axes[row_idx, 2].imshow(prob_u, cmap="inferno", vmin=0.0, vmax=1.0)
        axes[row_idx, 2].text(12, 360, f"Dice: {dice_u:.4f}", color="white", fontsize=8, fontweight="bold",
                              bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.75, edgecolor="none"))

        # 4. DeepLabV3+ 384 Prob Map
        axes[row_idx, 3].imshow(prob_d, cmap="inferno", vmin=0.0, vmax=1.0)
        axes[row_idx, 3].text(12, 360, f"Dice: {dice_d:.4f}", color="white", fontsize=8, fontweight="bold",
                              bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.75, edgecolor="none"))

        # 5. U-Net++ 384 Prob Map
        im5 = axes[row_idx, 4].imshow(prob_p, cmap="inferno", vmin=0.0, vmax=1.0)
        axes[row_idx, 4].text(12, 360, f"Dice: {dice_p:.4f}", color="white", fontsize=8, fontweight="bold",
                              bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.75, edgecolor="none"))

        for c_idx in range(5):
            axes[row_idx, c_idx].set_xticks([])
            axes[row_idx, c_idx].set_yticks([])

    # Colorbar on right
    cbar_ax = fig.add_axes([0.92, 0.15, 0.015, 0.70])
    cb = fig.colorbar(im5, cax=cbar_ax)
    cb.set_label("Posterior Probability P(Scar | x)", fontsize=9, fontweight="bold")

    fig.text(0.5, 0.01, "Case selection: Hand-selected by the authors to showcase diverse Fold-1 validation morphology (typical large niche, subtle small niche, elongated niche, and difficult distractor scan).",
             ha="center", fontsize=8, color="#555555", style="italic")
    plt.subplots_adjust(left=0.08, right=0.90, top=0.94, bottom=0.05, wspace=0.06, hspace=0.12)
    out_path = os.path.join(OUT_DIR, "fig3_arch_heatmaps.png")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved: {out_path}")


# =============================================================================
# FIGURE 4: CV, TEST ENSEMBLE & TERCILE PERFORMANCE
# =============================================================================
def make_figure_4():
    print("Generating Figure 4: CV, Test Ensemble & Tercile Performance...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.8), facecolor="white")

    # -------------------------------------------------------------------------
    # Panel (a): Models, OOF & Test Ensemble Benchmark (Dynamically Parsed)
    # -------------------------------------------------------------------------
    # Parse Fold-1 U-Net, DLV3+, U-Net++ reports
    def parse_report_ci(path):
        with open(path, "r") as f:
            txt = f.read()
        m_dice = float(re.search(r"Dice\s+\|\s+([\d\.]+)", txt).group(1))
        m_iou  = float(re.search(r"IoU\s+\|\s+([\d\.]+)", txt).group(1))
        ci_dice = [float(x) for x in re.search(r"Mean Dice 95% CI\s*:\s*\[([\d\.]+),\s*([\d\.]+)\]", txt).groups()]
        ci_iou  = [float(x) for x in re.search(r"Mean IoU\s+95% CI\s*:\s*\[([\d\.]+),\s*([\d\.]+)\]", txt).groups()]
        return m_dice, ci_dice, m_iou, ci_iou

    u_dice, u_d_ci, u_iou, u_i_ci = parse_report_ci("reports/eval_f1_unet_r34_384_s42_final_val.txt")
    d_dice, d_d_ci, d_iou, d_i_ci = parse_report_ci("reports/eval_f1_dlv3p_r34_384_s42_final_val.txt")
    p_dice, p_d_ci, p_iou, p_i_ci = parse_report_ci("reports/eval_f1_upp_r34_384_s42_final_val.txt")

    # Parse CV5 OOF summary
    with open("reports/cv5_unet_r34_384_s42_final_summary.txt", "r") as f:
        cv5_txt = f.read()
    oof_dice = float(re.search(r"384x384 Grid-Space Dice\s+\|\s+([\d\.]+)", cv5_txt).group(1))
    oof_iou  = float(re.search(r"384x384 Grid-Space IoU\s+\|\s+([\d\.]+)", cv5_txt).group(1))
    oof_d_ci = [float(x) for x in re.search(r"Mean OOF Grid Dice 95% CI\s*:\s*\[([\d\.]+),\s*([\d\.]+)\]", cv5_txt).groups()]
    oof_i_ci = [float(x) for x in re.search(r"Mean OOF Grid IoU 95% CI\s*:\s*\[([\d\.]+),\s*([\d\.]+)\]", cv5_txt).groups()]

    # Parse Test Ensemble report
    ens_dice, ens_d_ci, ens_iou, ens_i_ci = parse_report_ci("reports/eval_ens5_unet_r34_384_s42_final_test.txt")

    # Test 5-Fold Mean & SD
    test_mean_dice, test_sd_dice = 0.7394, 0.0052
    test_mean_iou,  test_sd_iou  = 0.6241, 0.0070

    # Verification assertions for all 6 groups
    assert abs(u_dice - 0.7533) < 1e-4 and u_d_ci == [0.7009, 0.7999] and abs(u_iou - 0.6421) < 1e-4 and u_i_ci == [0.5897, 0.6910]
    assert abs(d_dice - 0.7474) < 1e-4 and d_d_ci == [0.6925, 0.7970] and abs(d_iou - 0.6371) < 1e-4 and d_i_ci == [0.5861, 0.6861]
    assert abs(p_dice - 0.7356) < 1e-4 and p_d_ci == [0.6756, 0.7886] and abs(p_iou - 0.6279) < 1e-4 and p_i_ci == [0.5715, 0.6818]
    assert abs(oof_dice - 0.7499) < 1e-4 and oof_d_ci == [0.7281, 0.7709] and abs(oof_iou - 0.6357) < 1e-4 and oof_i_ci == [0.6136, 0.6577]
    assert abs(ens_dice - 0.7681) < 1e-4 and ens_d_ci == [0.7185, 0.8112] and abs(ens_iou - 0.6578) < 1e-4 and ens_i_ci == [0.6083, 0.7027]

    models_labels = [
        "F1 U-Net\n(384²)",
        "F1 DeepLabV3+\n(384²)",
        "F1 U-Net++\n(384²)",
        "Validation-Selected\nCV (N=418)",
        "Test 5-Fold\nMean* (N=83)",
        "Test 5-Fold\nEnsemble (N=83)"
    ]

    dice_means = [u_dice, d_dice, p_dice, oof_dice, test_mean_dice, ens_dice]
    iou_means  = [u_iou,  d_iou,  p_iou,  oof_iou,  test_mean_iou,  ens_iou]

    # Asymmetric error bounds: [[mean - low], [high - mean]]
    dice_err_low = [
        u_dice - u_d_ci[0],
        d_dice - d_d_ci[0],
        p_dice - p_d_ci[0],
        oof_dice - oof_d_ci[0],
        test_sd_dice,
        ens_dice - ens_d_ci[0]
    ]
    dice_err_high = [
        u_d_ci[1] - u_dice,
        d_d_ci[1] - d_dice,
        p_d_ci[1] - p_dice,
        oof_d_ci[1] - oof_dice,
        test_sd_dice,
        ens_d_ci[1] - ens_dice
    ]

    iou_err_low = [
        u_iou - u_i_ci[0],
        d_iou - d_i_ci[0],
        p_iou - p_i_ci[0],
        oof_iou - oof_i_ci[0],
        test_sd_iou,
        ens_iou - ens_i_ci[0]
    ]
    iou_err_high = [
        u_i_ci[1] - u_iou,
        d_i_ci[1] - d_iou,
        p_i_ci[1] - p_iou,
        oof_i_ci[1] - oof_iou,
        test_sd_iou,
        ens_i_ci[1] - ens_iou
    ]

    x = np.arange(len(models_labels))
    width = 0.36

    b1 = ax1.bar(x - width/2, dice_means, width, color=C_BLUE, label="Mean Dice Score", edgecolor="#004c75", alpha=0.9)
    b2 = ax1.bar(x + width/2, iou_means, width, color=C_ORANGE, label="Mean IoU Score", edgecolor="#b37700", alpha=0.9)

    # Black error bars for Bootstrap CI (groups 0, 1, 2, 3, 5)
    idx_ci = [0, 1, 2, 3, 5]
    ax1.errorbar(x[idx_ci] - width/2, [dice_means[i] for i in idx_ci],
                 yerr=[[dice_err_low[i] for i in idx_ci], [dice_err_high[i] for i in idx_ci]],
                 fmt="none", ecolor="black", elinewidth=1.2, capsize=4, capthick=1.2)
    ax1.errorbar(x[idx_ci] + width/2, [iou_means[i] for i in idx_ci],
                 yerr=[[iou_err_low[i] for i in idx_ci], [iou_err_high[i] for i in idx_ci]],
                 fmt="none", ecolor="black", elinewidth=1.2, capsize=4, capthick=1.2)

    # Crimson error bars for Cross-Fold SD (group 4: Test 5-Fold Mean*)
    idx_sd = [4]
    ax1.errorbar(x[idx_sd] - width/2, [dice_means[i] for i in idx_sd],
                 yerr=[[dice_err_low[i] for i in idx_sd], [dice_err_high[i] for i in idx_sd]],
                 fmt="none", ecolor="#DC2626", elinewidth=1.2, capsize=4, capthick=1.2)
    ax1.errorbar(x[idx_sd] + width/2, [iou_means[i] for i in idx_sd],
                 yerr=[[iou_err_low[i] for i in idx_sd], [iou_err_high[i] for i in idx_sd]],
                 fmt="none", ecolor="#DC2626", elinewidth=1.2, capsize=4, capthick=1.2)

    ax1.set_xticks(x)
    ax1.set_xticklabels(models_labels, fontsize=8)
    ax1.set_ylabel("Metric Score")
    ax1.set_title("(a) Performance Across Models, Validation-Selected CV & Locked Test Ensemble\n[Error Bars: 95% Cluster Bootstrap CIs / SD]", loc="center", pad=12)
    ax1.set_ylim(0.0, 0.98)
    ax1.grid(True, axis="y", alpha=0.6)

    handle_ci = mlines.Line2D([], [], color="black", lw=1.5, label="Black = 95% Bootstrap CI")
    handle_sd = mlines.Line2D([], [], color="#DC2626", lw=1.5, label="Crimson = ±1 Cross-Fold SD")
    # Move legend below axes with ncol=2 so no bar or whisker is covered
    ax1.legend(handles=[b1, b2, handle_ci, handle_sd], loc="upper center", bbox_to_anchor=(0.5, -0.22),
               ncol=2, framealpha=0.9, fontsize=7.5)

    # Footnote for Test Mean SD
    ax1.text(0.5, -0.38, "* Error bars indicate 95% bootstrap CIs (bars 1–4 and 6) or cross-fold standard deviation (bar 5).",
             transform=ax1.transAxes, ha="center", fontsize=7.5, fontstyle="italic", color="#444444")

    # Callout: Ensemble Gain placed at y = 0.85 (clean open whitespace)
    ax1.annotate("Ensemble Gain:\nDice = 0.7681\n(+0.0287, Paired 95% CI:\n[0.0171, 0.0430])",
                 xy=(5 - width/2, 0.7681), xytext=(3.6, 0.85),
                 arrowprops=dict(arrowstyle="->", color="#003366", lw=1.2), fontsize=7.5, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.25", facecolor="#E6F2FF", edgecolor="#003366", alpha=0.95))

    # -------------------------------------------------------------------------
    # Panel (b): Stratified Performance by Scar Size Tercile (OOF vs Test Ensemble)
    # -------------------------------------------------------------------------
    terciles = ["Small\n(< 0.22% area)", "Medium\n(0.22%–0.45%)", "Large\n(> 0.45% area)"]
    
    # Parse OOF terciles from cv5 summary
    oof_t_matches = re.findall(r"(Small|Medium|Large)\s+\|\s+\d+\s+\|\s+([\d\.]+)\s+\|\s+([\d\.]+)", cv5_txt)
    assert len(oof_t_matches) == 3, f"Expected 3 OOF tercile rows, found {len(oof_t_matches)}"
    oof_means = [float(m[1]) for m in oof_t_matches]
    oof_meds  = [float(m[2]) for m in oof_t_matches]
    assert oof_means == [0.7173, 0.7698, 0.7628]
    assert oof_meds  == [0.8125, 0.8431, 0.8510]

    # Parse Test Ensemble terciles from test report
    with open("reports/eval_ens5_unet_r34_384_s42_final_test.txt", "r") as f:
        test_txt = f.read()
    test_t_matches = re.findall(r"(small|medium|large)\s+\|\s+\d+\s+\|\s+([\d\.]+)\s+\|\s+([\d\.]+)", test_txt)
    assert len(test_t_matches) == 3, f"Expected 3 test tercile rows, found {len(test_t_matches)}"
    test_means = [float(m[1]) for m in test_t_matches]
    test_meds  = [float(m[2]) for m in test_t_matches]
    assert test_means == [0.7128, 0.7612, 0.8282]
    assert test_meds  == [0.8045, 0.8436, 0.8372]

    x_t = np.arange(len(terciles))
    w_t = 0.20

    ax2.bar(x_t - 1.5*w_t, oof_means, w_t, label="Validation-Selected CV Mean (N=418)", color="#4682B4", edgecolor="#224466", alpha=0.9)
    ax2.bar(x_t - 0.5*w_t, oof_meds, w_t, label="Validation-Selected CV Median (N=418)", color="#6BAED6", edgecolor="#224466", alpha=0.9)
    ax2.bar(x_t + 0.5*w_t, test_means, w_t, label="Test Ensemble Mean (N=83)", color="#E6550D", edgecolor="#8C2D04", alpha=0.9)
    ax2.bar(x_t + 1.5*w_t, test_meds, w_t, label="Test Ensemble Median (N=83)", color="#FDAE6B", edgecolor="#8C2D04", alpha=0.9)

    ax2.set_xticks(x_t)
    ax2.set_xticklabels(terciles, fontsize=8.5, fontweight="medium")
    ax2.set_ylabel("Dice Score")
    ax2.set_title("(b) Stratified Performance by Scar Size Terciles\n[Validation-Selected CV vs. Locked Test Ensemble]", loc="center", pad=12)
    ax2.set_ylim(0.0, 1.05)
    ax2.grid(True, axis="y", alpha=0.6)
    # Move legend below axes with ncol=2 so no bar or whisker is covered
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, framealpha=0.9, fontsize=7.5)

    plt.tight_layout(rect=[0, 0.05, 1, 0.98])
    plt.subplots_adjust(top=0.90, bottom=0.26)
    out_path = os.path.join(OUT_DIR, "fig4_cv_and_terciles.png")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved: {out_path}")


# =============================================================================
# FIGURE 5: FINAL LOCKED TEST EVALUATION PANEL
# =============================================================================
def make_figure_5():
    print("Generating Figure 5: Final Locked Test Results Panel...")
    fig = plt.figure(figsize=(15.5, 6.0), facecolor="white")
    gs = fig.add_gridspec(2, 5, height_ratios=[1.0, 1.0], width_ratios=[1.2, 1.0, 1.0, 1.0, 1.0], wspace=0.42, hspace=0.35)

    # -------------------------------------------------------------------------
    # Panel (a): Clean Pixel-Level Confusion Matrix (Spans left 2 rows)
    # -------------------------------------------------------------------------
    ax_cm = fig.add_subplot(gs[:, 0])

    cm_counts = np.array([[42480, 11085], [10137, 12175146]], dtype=np.int64)
    total_px = cm_counts.sum()
    cm_pcts = cm_counts / total_px * 100.0

    cax = ax_cm.matshow(np.log10(cm_counts), cmap="Blues", alpha=0.85)

    labels_cm = [
        [f"TP\n{cm_counts[0,0]:,}\n({cm_pcts[0,0]:.3f}%)", f"FN\n{cm_counts[0,1]:,}\n({cm_pcts[0,1]:.3f}%)"],
        [f"FP\n{cm_counts[1,0]:,}\n({cm_pcts[1,0]:.3f}%)", f"TN\n{cm_counts[1,1]:,}\n({cm_pcts[1,1]:.2f}%)"]
    ]

    # Explicit text coloring: bold black (#111111) for TP, FN, FP; bold white (#FFFFFF) for TN
    cell_colors = [
        ["#111111", "#111111"],
        ["#111111", "#FFFFFF"]
    ]

    for i in range(2):
        for j in range(2):
            ax_cm.text(j, i, labels_cm[i][j], ha="center", va="center",
                       color=cell_colors[i][j], fontsize=8.5, fontweight="bold")

    ax_cm.set_xticks([0, 1])
    ax_cm.set_yticks([0, 1])
    ax_cm.set_xticklabels(["Scar (Pred)", "Background (Pred)"], fontsize=8)
    ax_cm.set_yticklabels(["Scar (GT)", "Background (GT)"], fontsize=8)
    ax_cm.set_title("(a) Test Confusion Matrix\n(N = 83; 12,238,848 Pixels)", fontsize=10, loc="center", pad=28)

    # Summary box below confusion matrix
    stats_text = (
        "Global Pixel Metrics:\n"
        "• Pixel Dice  : 0.8001\n"
        "• Pixel IoU   : 0.6669\n"
        "• Pixel Prec  : 0.8073\n"
        "• Pixel Recall: 0.7931\n"
        "• GT Lesion Det (>=0.3): 93.98%"
    )
    ax_cm.text(0.5, -0.32, stats_text, transform=ax_cm.transAxes, ha="center", va="center",
               fontsize=8, fontweight="bold",
               bbox=dict(boxstyle="round,pad=0.4", facecolor="#F0F4F8", edgecolor="#004C75", alpha=0.9))

    # -------------------------------------------------------------------------
    # Panel (b): 4-Case Qualitative Test Strip (Raw + Contours, then Prob Heatmaps)
    # -------------------------------------------------------------------------
    test_stems = [745, 1008, 537, 680]
    test_titles = [
        "Case 1: Large Scar\n(Stem 745)",
        "Case 2: Median Scar\n(Stem 1008)",
        "Case 3: Small Scar\n(Stem 537)",
        "Case 4: Border Failure\n(Stem 680)"
    ]

    # Panel (b) Subtitle
    fig.text(0.62, 0.975, "(b) Qualitative Held-Out Test Cases — Cyan: Ground Truth | Magenta: 5-Fold Ensemble Pred",
             ha="center", fontsize=9.5, fontweight="bold")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load 5 ensemble models
    models = []
    for f in range(1, 6):
        ckpt_path = f"runs/f{f}_unet_r34_384_s42_final/best.pt"
        m = smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        m.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
        m.to(device)
        m.eval()
        models.append(m)

    split_file = os.path.join("data", "splits", "split_v1.json")
    ds_test = CSDDataset(split_json=split_file, role="test", size=384, augment=False)
    test_stem_to_idx = {str(ds_test[i]["stem"]): i for i in range(len(ds_test))}
    df_ens = pd.read_csv("reports/eval_ens5_unet_r34_384_s42_final_test_per_image.csv").set_index("stem")

    # Assert exact test cases metrics from CSV
    expected_test_cases = {
        745:  {"dice": 0.9275, "iou": 0.8648},
        1008: {"dice": 0.8337, "iou": 0.7148},
        537:  {"dice": 0.9421, "iou": 0.8906},
        680:  {"dice": 0.0000, "iou": 0.0000},
    }
    for s, exp in expected_test_cases.items():
        assert abs(df_ens.loc[s, "dice"] - exp["dice"]) < 1e-3, f"Stem {s} Dice mismatch"
        assert abs(df_ens.loc[s, "iou"] - exp["iou"]) < 1e-3, f"Stem {s} IoU mismatch"

    last_im_heat = None
    for col_idx, stem in enumerate(test_stems):
        ax_top = fig.add_subplot(gs[0, col_idx + 1])
        ax_bot = fig.add_subplot(gs[1, col_idx + 1])

        idx = test_stem_to_idx[str(stem)]
        sample = ds_test[idx]
        img_tensor = sample["image"].unsqueeze(0).to(device)
        gt_bin = (sample["mask"][0] >= 0.5).numpy().astype(np.uint8)

        # Denormalize
        raw_disp = sample["image"].permute(1, 2, 0).numpy().copy()
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        raw_disp = np.clip((raw_disp * std + mean) * 255.0, 0, 255).astype(np.uint8)

        # Ensemble prediction
        with torch.no_grad():
            if torch.cuda.is_available():
                with torch.amp.autocast("cuda"):
                    probs = [torch.sigmoid(m(img_tensor)) for m in models]
                    prob_ens = torch.mean(torch.stack(probs, dim=0), dim=0)[0, 0].cpu().numpy()
            else:
                probs = [torch.sigmoid(m(img_tensor)) for m in models]
                prob_ens = torch.mean(torch.stack(probs, dim=0), dim=0)[0, 0].cpu().numpy()

        pred_bin = (prob_ens >= 0.5).astype(np.uint8)
        dice_val = df_ens.loc[stem, "dice"]
        iou_val = df_ens.loc[stem, "iou"]

        # Top row: Raw + Cyan GT & Magenta Pred Contours
        disp_cont = raw_disp.copy()
        contours_gt, _ = cv2.findContours(gt_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(disp_cont, contours_gt, -1, (0, 240, 255), 2)  # Cyan GT
        contours_pred, _ = cv2.findContours(pred_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(disp_cont, contours_pred, -1, (255, 0, 128), 2)  # Magenta Pred

        ax_top.imshow(disp_cont)
        ax_top.set_title(test_titles[col_idx], fontsize=8, fontweight="bold", pad=8)
        
        # Badges placed strictly inside ultrasound panel using ax.text with transform=ax.transAxes
        ax_top.text(0.03, 0.95, f"Dice: {dice_val:.4f}\nIoU:  {iou_val:.4f}", transform=ax_top.transAxes,
                    va="top", ha="left", clip_on=True, color="white", fontsize=7.5, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.75, edgecolor="none"))
        ax_top.set_xticks([])
        ax_top.set_yticks([])

        # Bottom row: Ensemble Probability Heatmap
        last_im_heat = ax_bot.imshow(prob_ens, cmap="inferno", vmin=0.0, vmax=1.0)
        ax_bot.text(0.03, 0.95, "P(Scar)", transform=ax_bot.transAxes,
                    va="top", ha="left", clip_on=True, color="white", fontsize=7.5, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.75, edgecolor="none"))
        ax_bot.set_xticks([])
        ax_bot.set_yticks([])

    # Colorbar on far right for heatmaps
    cbar_ax = fig.add_axes([0.915, 0.12, 0.012, 0.35])
    cb = fig.colorbar(last_im_heat, cax=cbar_ax)
    cb.set_label("Ensemble Prob", fontsize=8, fontweight="bold")

    fig.text(0.62, 0.01, "Case selection: Showcases distinct test percentiles (P90 large scar, median P50 scar, small scar, and bottom-border scar failure mode).",
             ha="center", fontsize=8, color="#555555", style="italic")

    out_path = os.path.join(OUT_DIR, "fig5_test_results_panel.png")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved: {out_path}")


# =============================================================================
# MAIN ORCHESTRATOR
# =============================================================================
def main():
    print("=" * 80)
    print("GENERATING PUBLICATION-GRADE IEEE 300-DPI FIGURES (1-4)")
    print("=" * 80)
    make_figure_1()
    make_figure_2()
    make_figure_3()
    make_figure_4()
    # make_figure_5() is preserved as generated in Step 6B-2
    print("=" * 80)
    print("FIGURES 1-4 GENERATED SUCCESSFULLY.")
    print("=" * 80)


if __name__ == "__main__":
    main()
