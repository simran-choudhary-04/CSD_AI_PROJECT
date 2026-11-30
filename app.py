"""
app.py: CSD-SegNet Clinical Explorer
Automated Cesarean Scar Defect (Uterine Niche) Delineation in Transvaginal Ultrasound.
"""

import sys
from pathlib import Path
from typing import Optional, Tuple, Dict, Any

# Add project root to path before internal imports
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import io
import json
import hashlib
import cv2
import numpy as np
from PIL import Image
import streamlit as st

from src.inference_engine import (
    ModelRunner,
    compute_morphometrics,
    render_overlay,
    render_heatmap,
    render_roi_zoom,
)

# -----------------------------------------------------------------------------
# PAGE CONFIGURATION (Must be very first Streamlit call)
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="CSD-SegNet Clinical Explorer",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------------------------------------------------------
# CUSTOM MEDICAL WORKSTATION CSS
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
    /* Global Typography & Background */
    .main {
        background-color: #0B1220;
        color: #F1F5F9;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }
    
    /* Hero Header Banner */
    .hero-banner {
        background: linear-gradient(135deg, #0F203C 0%, #003852 50%, #005F73 100%);
        border: 1px solid #00B4D8;
        border-radius: 12px;
        padding: 24px 28px;
        margin-bottom: 24px;
        box-shadow: 0 4px 20px rgba(0, 180, 216, 0.15);
    }
    .hero-title {
        font-size: 26px;
        font-weight: 800;
        color: #FFFFFF;
        letter-spacing: -0.5px;
        margin: 0 0 6px 0;
    }
    .hero-subtitle {
        font-size: 14.5px;
        color: #B0D7E7;
        margin: 0 0 16px 0;
        font-weight: 400;
    }
    
    /* Metric Badge Pills */
    .pill-container {
        display: flex;
        flex-wrap: wrap;
        gap: 10px;
    }
    .metric-pill {
        background-color: rgba(0, 180, 216, 0.15);
        border: 1px solid #00B4D8;
        border-radius: 20px;
        padding: 4px 12px;
        font-size: 12px;
        font-weight: 700;
        color: #E0F2FE;
        display: inline-flex;
        align-items: center;
        gap: 6px;
    }
    
    /* Medical Status Banners */
    .status-emerald {
        background: rgba(16, 185, 129, 0.15);
        border: 1px solid #10B981;
        border-radius: 8px;
        padding: 12px 18px;
        margin-bottom: 16px;
        color: #A7F3D0;
        font-weight: 600;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }
    .status-amber {
        background: rgba(245, 158, 11, 0.15);
        border: 1px solid #F59E0B;
        border-radius: 8px;
        padding: 12px 18px;
        margin-bottom: 16px;
        color: #FDE68A;
        font-weight: 600;
        display: flex;
        align-items: center;
        justify-content: space-between;
    }

    /* Morphometrics KPI Cards */
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(130px, 1fr));
        gap: 12px;
        margin: 16px 0;
    }
    .kpi-card {
        background-color: #131D31;
        border: 1px solid #1E2E4A;
        border-radius: 8px;
        padding: 12px 14px;
        text-align: center;
    }
    .kpi-label {
        font-size: 11px;
        color: #94A3B8;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 4px;
    }
    .kpi-value {
        font-size: 18px;
        font-weight: 800;
        color: #00B4D8;
    }

    /* Disclaimer Box */
    .disclaimer-box {
        background-color: rgba(239, 68, 68, 0.08);
        border-left: 4px solid #EF4444;
        border-radius: 0 8px 8px 0;
        padding: 14px 18px;
        margin-top: 24px;
        font-size: 12.5px;
        color: #CBD5E1;
        line-height: 1.5;
    }
    .disclaimer-title {
        color: #F87171;
        font-weight: 700;
        margin-bottom: 4px;
    }

    /* Info Cards in Tab 2 & 3 */
    .info-card {
        background-color: #131D31;
        border: 1px solid #1E2E4A;
        border-radius: 10px;
        padding: 18px 20px;
        margin-bottom: 16px;
    }
    .info-card-header {
        font-size: 15px;
        font-weight: 700;
        color: #38BDF8;
        margin-bottom: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# CACHED SINGLE MODEL RUNNER INSTANCE
# -----------------------------------------------------------------------------
@st.cache_resource
def get_model_runner() -> ModelRunner:
    """Instantiate and cache single ModelRunner instance across user sessions."""
    return ModelRunner()


model_runner = get_model_runner()

# -----------------------------------------------------------------------------
# HERO BANNER & VERIFIED METRIC PILLS
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-title">CSD-SegNet Clinical Explorer</div>
        <div class="hero-subtitle">
            Automated Cesarean Scar Defect (Uterine Niche) Delineation in Transvaginal Ultrasound (TVUS)
        </div>
        <div class="pill-container">
            <span class="metric-pill">🔬 U-Net ResNet34 • 5-Fold Probability Ensemble</span>
            <span class="metric-pill">🎯 Locked Held-Out Test Mean Dice: 0.7681 [0.7185, 0.8112]</span>
            <span class="metric-pill">🛡️ Lesion Detection Sensitivity (IoU ≥ 0.3): 93.98% (lesion-level, positive-only data)</span>
            <span class="metric-pill">📐 Zero-Crop 384×384 Aspect-Preserving Letterbox</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# SIDEBAR CONTROLS
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 📥 Input Source")
    input_mode = st.radio(
        "Select Ultrasound Source",
        options=["Illustrative Demo Cases", "Upload Ultrasound Scan"],
        index=0,
    )

    selected_img: Optional[Image.Image] = None
    input_identifier = ""
    uploaded_file = None
    demo_path = None

    if input_mode == "Illustrative Demo Cases":
        demo_choice = st.selectbox(
            "Select Validation Demo Scan",
            options=[
                "Case A: Typical Niche (Val Stem 2)",
                "Case B: Elongated Niche (Val Stem 494)",
                "Case C: Subtle Small Niche (Val Stem 909)",
            ],
            index=0,
        )
        st.caption(
            "ℹ️ *Demo scans are illustrative Fold-1 validation examples (seen in training by Folds 2–5); "
            "strictly unseen held-out test benchmarks are documented in Tab 3.*"
        )
        demo_map = {
            "Case A: Typical Niche (Val Stem 2)": BASE_DIR / "demo_samples" / "sample_typical.jpg",
            "Case B: Elongated Niche (Val Stem 494)": BASE_DIR / "demo_samples" / "sample_curved.jpg",
            "Case C: Subtle Small Niche (Val Stem 909)": BASE_DIR / "demo_samples" / "sample_small.jpg",
        }
        demo_path = demo_map[demo_choice]
        if demo_path.exists():
            selected_img = Image.open(demo_path)
            input_identifier = demo_choice
        else:
            st.error(f"Missing demo sample file at {demo_path}")

    else:
        uploaded_file = st.file_uploader(
            "Upload Transvaginal Ultrasound Image",
            type=["jpg", "jpeg", "png"],
            help="Supports standard ultrasound formats with automated EXIF rotation & channel normalization.",
        )
        if uploaded_file is not None:
            try:
                selected_img = Image.open(uploaded_file)
                if (selected_img.width * selected_img.height) > 20_000_000:
                    st.error("Invalid or oversized image (max ~20 MP).")
                    st.stop()
                selected_img.load()
            except (Image.DecompressionBombError, Image.DecompressionBombWarning, OSError, ValueError):
                st.error("Invalid or oversized image (max ~20 MP).")
                st.stop()
            input_identifier = uploaded_file.name

    st.markdown("---")
    st.markdown("### ⚙️ Inference Configuration")
    infer_mode = st.radio(
        "Ensemble Mode",
        options=[
            "5-Fold Probability Ensemble (Test Dice 0.7681)",
            "Single Fold Checkpoint",
        ],
        index=0,
        help="Ensemble averages posterior probabilities across all 5 independently cross-validated models.",
    )
    if "Single Fold" in infer_mode:
        fold_choice = st.selectbox("Active Model Fold", [1, 2, 3, 4, 5], index=0)
        mode_key = "single"
    else:
        fold_choice = 1
        mode_key = "ensemble"

    st.markdown("---")
    st.markdown("### 🎛️ Diagnostic Visual Controls")
    threshold = st.slider(
        "Posterior Probability Cutoff",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help="Operating point: 0.50 corresponds to the validated checkpoint. Reported test benchmarks apply strictly at τ = 0.50.",
    )
    st.caption("ℹ️ *Reported test benchmarks apply strictly at τ = 0.50.*")

    opacity = st.slider(
        "Overlay Lesion Opacity",
        min_value=0.10,
        max_value=0.80,
        value=0.40,
        step=0.05,
    )

    color_choice = st.selectbox(
        "Contour Outline Color",
        options=["Magenta (#FF2E93)", "Cyan (#00E5FF)", "Emerald (#10B981)", "Amber (#F59E0B)"],
        index=0,
    )
    color_hex = color_choice.split("(")[-1].rstrip(")")

    cmap_choice = st.selectbox(
        "Probability Colormap",
        options=["inferno", "turbo", "magma", "viridis"],
        index=0,
    )

    col_box, col_cont = st.columns(2)
    with col_box:
        show_bbox = st.checkbox("Show BBox", value=True)
    with col_cont:
        show_contour = st.checkbox("Show Outline", value=True)

# -----------------------------------------------------------------------------
# APP TABS: 1) LIVE SCAN ANALYZER | 2) CLINICAL GUIDE | 3) BENCHMARKS
# -----------------------------------------------------------------------------
tab_live, tab_guide, tab_bench = st.tabs([
    "🩺 Live Scan Analyzer",
    "📖 Clinical Guide & Pipeline",
    "📊 Validated Benchmarks",
])

# =============================================================================
# TAB 1: LIVE SCAN ANALYZER
# =============================================================================
with tab_live:
    if selected_img is None:
        st.info("👈 Please select a demo scan or upload an ultrasound image from the sidebar to begin analysis.")
    else:
        # Cache inference output for immediate redrawing on visual control changes
        if uploaded_file is not None:
            raw_bytes = uploaded_file.getvalue()
        elif demo_path is not None and demo_path.exists():
            raw_bytes = demo_path.read_bytes()
        else:
            raw_bytes = selected_img.tobytes()
        cache_key = (hashlib.md5(raw_bytes).hexdigest(), mode_key, fold_choice)

        if "last_inference" not in st.session_state or st.session_state["last_inference"].get("key") != cache_key:
            with st.spinner("Executing neural segmentation pipeline on CPU..."):
                rgb_orig, prob_384, prob_orig, latency_ms, meta = model_runner.predict_prob_with_meta(
                    selected_img, mode=mode_key, fold_idx=fold_choice
                )
                st.session_state["last_inference"] = {
                    "key": cache_key,
                    "rgb_orig": rgb_orig,
                    "prob_384": prob_384,
                    "prob_orig": prob_orig,
                    "latency_ms": latency_ms,
                    "meta": meta,
                    "downscaled_from": meta.get("downscaled_from"),
                    "identifier": input_identifier,
                }

        cached = st.session_state["last_inference"]
        rgb_orig = cached["rgb_orig"]
        prob_384 = cached["prob_384"]
        prob_orig = cached["prob_orig"]
        latency_ms = cached["latency_ms"]
        meta = cached.get("meta", {})
        downscaled = cached.get("downscaled_from")

        # Compute instant morphometrics at current threshold
        morpho = compute_morphometrics(prob_384, prob_orig, threshold=threshold, downscaled_from=downscaled)
        orig_h, orig_w = rgb_orig.shape[:2]
        mask_orig = (prob_orig >= threshold).astype(np.uint8)

        # Status Banner
        downscale_note = f" (Downscaled from {morpho['downscaled_from'][1]}×{morpho['downscaled_from'][0]} px)" if morpho.get("downscaled_from") else ""
        if morpho["detected"]:
            st.markdown(
                f"""
                <div class="status-emerald">
                    <div>
                        <div>🎯 <b>Candidate Region Delineated (Research Output):</b> {morpho['area_px_orig']:,} px ({morpho['area_pct_orig']:.2f}% of scan){downscale_note} | {morpho['size_tercile']} Tercile | {morpho['num_components']} Component(s)</div>
                        <div style="font-size: 12px; color: #A7F3D0; margin-top: 4px;">⚠️ Note: Trained exclusively on confirmed-positive scans; model includes no normal-scan or out-of-distribution (OOD) guard.</div>
                    </div>
                    <span style="font-size: 12px; font-weight: normal; color: #D1FAE5; white-space: nowrap; margin-left: 12px;">Latency: {latency_ms:.0f} ms ({mode_key.capitalize()} Mode)</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="status-amber">
                    <div>
                        <div>⚠️ <b>No Candidate Region Above Cutoff:</b> Maximum posterior probability is {morpho['peak_prob']:.3f} (Operating Threshold: {threshold:.2f}).{downscale_note}</div>
                        <div style="font-size: 12px; color: #FDE68A; margin-top: 4px;">⚠️ Note: Trained exclusively on confirmed-positive scans; model includes no normal-scan or out-of-distribution (OOD) guard.</div>
                    </div>
                    <span style="font-size: 12px; font-weight: normal; color: #FEF3C7; white-space: nowrap; margin-left: 12px;">Latency: {latency_ms:.0f} ms</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # 4-Panel Diagnostic Grid
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"**1. Original Ultrasound Scan** ({orig_w} × {orig_h} px)")
            st.image(rgb_orig, width="stretch")

            st.markdown("**3. Posterior Probability Heatmap** [0.0 – 1.0]")
            heatmap_rgb = render_heatmap(prob_orig, cmap_name=cmap_choice)
            st.image(heatmap_rgb, width="stretch")

        with col2:
            st.markdown("**2. Delineated Cesarean Scar Defect**")
            overlay_rgb = render_overlay(
                rgb_orig,
                mask_orig,
                contour_hex=color_hex,
                opacity=opacity,
                show_contour=show_contour,
                show_bbox=show_bbox,
            )
            st.image(overlay_rgb, width="stretch")

            st.markdown("**4. Auto-Zoomed Lesion ROI Inspector**")
            roi_zoom_rgb = render_roi_zoom(
                rgb_orig,
                mask_orig,
                bbox=morpho["bbox"],
                contour_hex=color_hex,
                opacity=opacity,
            )
            st.image(roi_zoom_rgb, width="stretch")

        # Clinical Morphometrics KPI Cards
        st.markdown("### 📋 Clinical Morphometrics & Geometry")
        st.caption("ℹ️ *Dataset Canvas Tercile (384² percentile; pixel area only, not calibrated mm or clinical RMT)*")
        st.markdown(
            f"""
            <div class="kpi-grid">
                <div class="kpi-card">
                    <div class="kpi-label">Defect Area</div>
                    <div class="kpi-value">{morpho['area_px_orig']:,} px</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Scan Area %</div>
                    <div class="kpi-value">{morpho['area_pct_orig']:.2f}%</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Dataset Canvas Tercile</div>
                    <div class="kpi-value">{morpho['size_tercile']}</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">BBox (W × H)</div>
                    <div class="kpi-value">{morpho['bbox_w']} × {morpho['bbox_h']}</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Aspect Ratio</div>
                    <div class="kpi-value">{morpho['aspect_ratio']:.2f}</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Mean Model Probability (Uncalibrated)</div>
                    <div class="kpi-value">{morpho['mean_conf']:.3f}</div>
                </div>
                <div class="kpi-card">
                    <div class="kpi-label">Peak Model Probability (Uncalibrated)</div>
                    <div class="kpi-value">{morpho['peak_prob']:.3f}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.progress(
            min(1.0, max(0.0, morpho["mean_conf"])),
            text=f"Mean Model Probability (Uncalibrated): {morpho['mean_conf'] * 100:.1f}%",
        )

        # Downloads Section
        st.markdown("### 💾 Export Clinical Artifacts")
        d_col1, d_col2, d_col3, d_col4 = st.columns(4)

        # Binary Mask PNG
        mask_png_bytes = cv2.imencode(".png", mask_orig * 255)[1].tobytes()
        with d_col1:
            st.download_button(
                "📥 Binary Mask (PNG)",
                data=mask_png_bytes,
                file_name="csd_binary_mask.png",
                mime="image/png",
                width="stretch",
            )

        # Overlay PNG
        overlay_bgr = cv2.cvtColor(overlay_rgb, cv2.COLOR_RGB2BGR)
        overlay_png_bytes = cv2.imencode(".png", overlay_bgr)[1].tobytes()
        with d_col2:
            st.download_button(
                "📥 Delineated Scan (PNG)",
                data=overlay_png_bytes,
                file_name="csd_delineated_scan.png",
                mime="image/png",
                width="stretch",
            )

        # Heatmap PNG
        heatmap_bgr = cv2.cvtColor(heatmap_rgb, cv2.COLOR_RGB2BGR)
        heatmap_png_bytes = cv2.imencode(".png", heatmap_bgr)[1].tobytes()
        with d_col3:
            st.download_button(
                "📥 Heatmap (PNG)",
                data=heatmap_png_bytes,
                file_name="csd_posterior_heatmap.png",
                mime="image/png",
                width="stretch",
            )

        # Morphometrics JSON
        morpho_json = json.dumps(
            {
                "input_scan": input_identifier,
                "scan_dimensions": {"height": orig_h, "width": orig_w},
                "inference_mode": mode_key,
                "latency_ms": round(latency_ms, 2),
                "morphometrics": morpho,
            },
            indent=2,
        )
        with d_col4:
            st.download_button(
                "📥 Metrics Report (JSON)",
                data=morpho_json,
                file_name="csd_morphometrics.json",
                mime="application/json",
                width="stretch",
            )

        # Clinical Research Scope Disclaimer
        st.markdown(
            """
            <div class="disclaimer-box">
                <div class="disclaimer-title">⚠️ Clinical Research Scope & Technical Limitations</div>
                This software is an investigational deep learning research tool trained exclusively on confirmed-positive CSD scans (VOCdevkit_CSD, N=501) for scar delineation—not absence-of-defect screening. It is <b>not</b> certified for standalone medical diagnosis or triage. All 3 flush bottom-border scans in the dataset (Stems 393, 620, 680) were missed (Dice 0.0000). Always cross-reference AI delineations with clinical history and multi-planar sonographic assessment.
            </div>
            """,
            unsafe_allow_html=True,
        )

# =============================================================================
# TAB 2: CLINICAL GUIDE & PIPELINE
# =============================================================================
with tab_guide:
    st.markdown("### 📚 Clinical Context & Image Processing Methodology")

    col_g1, col_g2 = st.columns(2)

    with col_g1:
        st.markdown(
            """
            <div class="info-card">
                <div class="info-card-header">1. What is a Cesarean Scar Defect (CSD / Uterine Niche)?</div>
                A Cesarean Scar Defect (also termed isthmocele or uterine niche) is a myometrial indentation or triangular defect located at the site of a prior cesarean delivery hysterotomy. On transvaginal ultrasound (TVUS), it typically presents as an anechoic or hypoechoic fluid-filled wedge with disruption of the anterior uterine wall. Accurate delineation is vital for assessing remaining myometrial thickness (RMT), evaluating risks of uterine rupture, abnormal bleeding, and preventing cesarean scar ectopic pregnancies.
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div class="info-card">
                <div class="info-card-header">2. The Crucial Role of Zero-Crop 384×384 Letterboxing</div>
                Clinical transvaginal ultrasound scans in VOCdevkit_CSD span <b>76 distinct raw resolutions across 501 scans</b>. In our dataset audit, naive top-5% / bottom-10% heuristic cropping clipped <b>22 / 501 (4.39%) scars</b>—destroying <b>100%</b> of the defect on Stems 680 and 620—while <b>3 / 501 (0.60%) lesions</b> (Stems 393, 620, 680) lie flush against the bottom scan boundary. Our pipeline adopts aspect-ratio-preserving zero-crop letterbox padding to 384×384 with inverse-mapped bilinear projection back to the native coordinate space, preserving the full raw field of view without border cropping.
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col_g2:
        st.markdown(
            """
            <div class="info-card">
                <div class="info-card-header">3. Near-Duplicate-Aware Perceptual dHash Isolation & 5-Fold Ensembling</div>
                Multi-frame ultrasound recordings frequently capture near-duplicate video frames of the identical anatomical niche from the same patient scan. Random image-level splitting introduces severe data leakage. Near-duplicate-aware perceptual dHash clustering (443 clusters; patient IDs unavailable in VOCdevkit_CSD; zero cross-split overlap at Hamming ≤ 10 and ≤ 16) was implemented for 5-fold cross-validation and hold-out test isolation. Averaging posterior probabilities across all 5 independent fold checkpoints delivers lower 384-grid boundary error (HD95 10.79 px vs. 15.84 px single-fold mean) and higher held-out test Dice (0.7681 vs. 0.7394).
            </div>
            """,
            unsafe_allow_html=True,
        )

    fig1_path = BASE_DIR / "reports" / "paper_figures" / "fig1_dataset_audit.png"
    if fig1_path.exists():
        st.markdown("#### Figure 1: Dataset Resolution Audit & Naive Cropping Hazard (IEEE Publication Figure)")
        st.image(str(fig1_path), width="stretch")

# =============================================================================
# TAB 3: VALIDATED BENCHMARKS
# =============================================================================
with tab_bench:
    st.markdown("### 📊 Locked Experimental Validation & Performance Benchmarks")

    # High-level summary KPI cards
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    with kpi1:
        st.metric(
            "5-Fold Ensemble Test Dice",
            "0.7681",
            delta="+0.0287 vs fold mean",
            delta_color="off",
            help="Ensemble gain vs mean of individual fold models (0.7394). Paired cluster bootstrap 95% CI: +0.0171 to +0.0430 across 73 test clusters (2,000 resamples, seed 0).",
        )
    with kpi2:
        st.metric("Global Pixel Dice (N=83)", "0.8001", "12,238,848 Pixels")
    with kpi3:
        st.metric("Lesion Detection (IoU ≥ 0.3)", "93.98%", "78 / 83 Lesions")
    with kpi4:
        st.metric("Validation-selected CV Median Dice", "0.8317", "N = 418 Images")

    st.markdown("---")
    col_t1, col_t2 = st.columns(2)

    with col_t1:
        st.markdown("#### Table 1: Fold-1 Controlled Architecture Comparison (384×384, ResNet34)")
        st.markdown(
            """
            | Architecture | Val Mean Dice [95% CI] | Val Mean IoU [95% CI] | Epochs | Best Ep |
            | :--- | :---: | :---: | :---: | :---: |
            | **U-Net 384 (Selected Fold-1 Model)** | **0.7533 [0.7009, 0.7999]** | **0.6421 [0.5897, 0.6910]** | 60 | 49 |
            | DeepLabV3+ 384 | 0.7474 [0.6925, 0.7970] | 0.6371 [0.5861, 0.6861] | 56 | 41 |
            | U-Net++ 384 | 0.7356 [0.6756, 0.7886] | 0.6279 [0.5715, 0.6818] | 32 (Stop) | 17 |
            """
        )

        st.markdown("#### Table 2: Validation-Selected 5-Fold CV (U-Net 384)")
        st.markdown(
            """
            | Validation Split | Mean Dice | Mean IoU | HD95 (384-grid px) | Precision | Recall |
            | :--- | :---: | :---: | :---: | :---: | :---: |
            | Fold 1 (N = 84) | 0.7533 | 0.6421 | 11.31 | 0.7794 | 0.7670 |
            | Fold 2 (N = 84) | 0.7590 | 0.6418 | 13.98 | 0.8267 | 0.7345 |
            | Fold 3 (N = 83) | 0.7167 | 0.6001 | 23.38 | 0.7332 | 0.7407 |
            | Fold 4 (N = 83) | 0.7693 | 0.6567 | 22.03 | 0.7780 | 0.7997 |
            | Fold 5 (N = 84) | 0.7510 | 0.6378 | 12.68 | 0.7490 | 0.7903 |
            | **Cross-Fold Mean ± SD** | **0.7499 ± 0.0198** | **0.6357 ± 0.0212** | **16.67 ± 5.61** | **0.7733** | **0.7664** |
            | **Validation-selected CV (N = 418)** | **0.7499 [0.7281, 0.7709]** | **0.6357 [0.6136, 0.6577]** | **16.64 (Med 4.72)** | **0.7733** | **0.7664** |
            """
        )

    with col_t2:
        st.markdown("#### Table 3: Locked Held-Out Test Set Performance (N = 83)")
        st.markdown(
            """
            | Model Configuration | Mean Dice (95% CI / ± SD) | Mean IoU (95% CI / ± SD) | Lesion Det (IoU ≥ 0.3) | Valid HD95 (384-grid px) |
            | :--- | :---: | :---: | :---: | :---: |
            | Test Fold 1 Checkpoint | 0.7371 | 0.6234 | 76 / 83 (91.57%) | 15.96 (Med 5.27) |
            | Test Fold 2 Checkpoint | 0.7323 | 0.6150 | 77 / 83 (92.77%) | 18.57 (Med 4.99) |
            | Test Fold 3 Checkpoint | 0.7431 | 0.6260 | 78 / 83 (93.98%) | 14.29 (Med 5.10) |
            | Test Fold 4 Checkpoint | 0.7386 | 0.6219 | 77 / 83 (92.77%) | 16.80 (Med 5.33) |
            | Test Fold 5 Checkpoint | 0.7457 | 0.6344 | 76 / 83 (91.57%) | 13.55 (Med 4.63) |
            | **Test 5-Fold Mean ± SD** | **0.7394 ± 0.0052** | **0.6241 ± 0.0070** | **91.57%–93.98%** | **15.84 ± 2.00** |
            | **5-Fold Ensemble (Deployed)** | **0.7681 [0.7185, 0.8112]** | **0.6578 [0.6083, 0.7027]** | **78 / 83 (93.98%)** | **10.79 (Med 4.24)** |
            | *Original-Resolution Eval* | *0.7656 (Med 0.8309)* | *0.6543 (Med 0.7107)* | *78 / 83 (93.98%)* | *-* |
            """
        )

    fig4_path = BASE_DIR / "reports" / "paper_figures" / "fig4_cv_and_terciles.png"
    if fig4_path.exists():
        st.markdown("#### Figure 4: Cross-Validation & Stratified Tercile Performance (IEEE Publication Figure)")
        st.image(str(fig4_path), width="stretch")

    fig5_path = BASE_DIR / "reports" / "paper_figures" / "fig5_test_results_panel.png"
    if fig5_path.exists():
        st.markdown("#### Figure 5: Final Held-Out Test Evaluation & Confusion Matrix (IEEE Publication Figure)")
        st.image(str(fig5_path), width="stretch")
