"""CSD Scar Finder: simple demo app.
Upload a transvaginal ultrasound; a U-Net (ResNet34) outlines the cesarean scar defect (niche)."""
import sys
import io
import hashlib
from pathlib import Path
from typing import Optional

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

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

MAX_PIXELS = 20_000_000
COLOR = "#FF2E93"      # outline colour (magenta)
OPACITY = 0.40

st.set_page_config(page_title="CSD Scar Finder", page_icon="🩺", layout="wide")


@st.cache_resource
def get_runner() -> ModelRunner:
    return ModelRunner()


def png_bytes(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def dice(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(bool), b.astype(bool)
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else float(2 * (a & b).sum() / s)


def open_upload(f) -> Optional[Image.Image]:
    """Open an uploaded file safely (reject huge images before decoding pixels)."""
    try:
        img = Image.open(f)
        if img.width * img.height > MAX_PIXELS:
            raise ValueError("Oversized image")
        img.load()
        return img
    except (Image.DecompressionBombError, Image.DecompressionBombWarning, OSError, ValueError):
        st.sidebar.error("Could not open this image (invalid file or larger than 20 megapixels).")
        return None


runner = get_runner()

# ------------------------------------------------------------------ sidebar
st.sidebar.header("1. Choose a scan")
source = st.sidebar.radio("Source", ["Example scans", "Upload my own"], label_visibility="collapsed")

img: Optional[Image.Image] = None
img_key = ""
if source == "Example scans":
    files = sorted(p for p in (BASE_DIR / "demo_samples").glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not files:
        st.sidebar.warning("No example images found in the demo_samples folder.")
    else:
        names = {p.stem.replace("_", " "): p for p in files}
        pick = st.sidebar.selectbox("Example", list(names))
        img = Image.open(names[pick]).copy()
        img_key = f"demo:{names[pick].name}"
else:
    up = st.sidebar.file_uploader("Ultrasound image (JPG or PNG)", type=["jpg", "jpeg", "png"])
    if up is not None:
        img = open_upload(up)
        img_key = "up:" + hashlib.md5(up.getvalue()).hexdigest()

st.sidebar.header("2. Choose the model")
mode_label = st.sidebar.radio(
    "Model",
    ["Ensemble of all 5 folds (best)", "One fold model"],
    help="The ensemble averages the probability maps of the 5 models trained on different parts of the data.",
)
mode = "ensemble" if mode_label.startswith("Ensemble") else "single"
fold = 1
if mode == "single":
    fold = st.sidebar.selectbox("Fold model", [1, 2, 3, 4, 5])

st.sidebar.header("3. Sensitivity")
threshold = st.sidebar.slider(
    "Probability threshold", 0.10, 0.90, 0.50, 0.05,
    help="A pixel is marked as scar when its probability is at least this value. The model was evaluated at 0.50.",
)

# ------------------------------------------------------------------ header
st.title("🩺 CSD Scar Finder")
st.caption(
    "Cesarean scar defect (uterine niche) outlining on transvaginal ultrasound. "
    "Educational research demo, not for medical diagnosis."
)

tab_find, tab_compare, tab_about = st.tabs(["Scar finder", "Compare the 5 folds", "How it works"])

# ------------------------------------------------------------------ tab 1
with tab_find:
    if img is None:
        st.info("Pick an example scan or upload an ultrasound image in the sidebar.")
    else:
        ckey = (img_key, mode, fold)
        if st.session_state.get("cache_key") != ckey:
            with st.spinner("Running the model on CPU (the ensemble takes about 10 seconds)..."):
                out = runner.predict_prob_with_meta(img, mode=mode, fold_idx=fold)
            st.session_state["cache_key"] = ckey
            st.session_state["cache_out"] = out
        rgb, prob_384, prob_orig, latency_ms, meta = st.session_state["cache_out"]

        m = compute_morphometrics(prob_384, prob_orig, threshold=threshold, downscaled_from=meta.get("downscaled_from"))
        mask = (prob_orig >= threshold).astype(np.uint8)
        h, w = rgb.shape[:2]

        if m["detected"]:
            st.success(f"Scar region outlined: {m['area_px_orig']:,} pixels ({m['area_pct_orig']:.2f}% of the image).")
        else:
            st.warning(f"No region above the threshold (highest probability {m['peak_prob']:.2f}).")
        if meta.get("downscaled_from"):
            st.caption(f"Large image was reduced to {w}×{h} px before analysis.")

        overlay = render_overlay(rgb, mask, contour_hex=COLOR, opacity=OPACITY, show_contour=True, show_bbox=True)
        heat = render_heatmap(prob_orig, cmap_name="inferno")
        zoom = render_roi_zoom(rgb, mask, bbox=m["bbox"], contour_hex=COLOR, opacity=OPACITY)

        c1, c2 = st.columns(2)
        with c1:
            with st.container(border=True):
                st.markdown(f"**1. Original scan** ({w}×{h} px)")
                st.image(rgb, width="stretch")
            with st.container(border=True):
                st.markdown("**3. Probability map** (brighter = more likely scar)")
                st.image(heat, width="stretch")
        with c2:
            with st.container(border=True):
                st.markdown("**2. Scar outline**")
                st.image(overlay, width="stretch")
            with st.container(border=True):
                st.markdown("**4. Zoom on the scar**")
                st.image(zoom, width="stretch")

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Scar area", f"{m['area_px_orig']:,} px")
        k2.metric("Box width × height", f"{m['bbox_w']} × {m['bbox_h']} px")
        k3.metric("Mean probability", f"{m['mean_conf']:.2f}")
        k4.metric("Run time", f"{latency_ms / 1000:.1f} s")
        st.caption("Sizes are in pixels (no real-world scale in the data). Probabilities are the model's raw scores, not calibrated.")

        d1, d2 = st.columns(2)
        d1.download_button("Download mask (PNG)", png_bytes((mask * 255).astype(np.uint8)),
                           "scar_mask.png", "image/png", key="dl_mask", width="stretch")
        d2.download_button("Download outline image (PNG)", png_bytes(overlay),
                           "scar_outline.png", "image/png", key="dl_overlay", width="stretch")

# ------------------------------------------------------------------ tab 2
with tab_compare:
    st.write(
        "Each fold model was trained on a different 80% of the training data, so each makes slightly different "
        "predictions. The ensemble averages them."
    )
    if img is None:
        st.info("Pick a scan in the sidebar first.")
    else:
        ck = ("cmp", img_key)
        if st.button("Run all 5 fold models on this scan", key="run_cmp"):
            res = []
            with st.spinner("Running 5 models (about 10 to 15 seconds)..."):
                for f in range(1, 6):
                    r = runner.predict_prob_with_meta(img, mode="single", fold_idx=f)
                    res.append(r)
            st.session_state["cmp"] = (ck, res)

        saved = st.session_state.get("cmp")
        if saved and saved[0] == ck:
            res = saved[1]
            rgb = res[0][0]
            probs = [r[2] for r in res]
            ens = np.mean(probs, axis=0)
            masks = [(p >= threshold).astype(np.uint8) for p in probs]
            ens_mask = (ens >= threshold).astype(np.uint8)

            cells = [(f"Fold {i + 1}", masks[i]) for i in range(5)] + [("Ensemble of all 5", ens_mask)]
            for row in (cells[:3], cells[3:]):
                cols = st.columns(3)
                for col, (name, mk) in zip(cols, row):
                    with col, st.container(border=True):
                        st.markdown(f"**{name}**")
                        st.image(render_overlay(rgb, mk, contour_hex=COLOR, opacity=OPACITY,
                                                show_contour=True, show_bbox=False), width="stretch")
                        extra = "" if name.startswith("Ensemble") else f", agreement with ensemble {dice(mk, ens_mask):.2f}"
                        st.caption(f"Area {int(mk.sum()):,} px{extra}")
            st.caption("Agreement is the Dice overlap between that fold's mask and the ensemble mask (1.00 = identical).")

# ------------------------------------------------------------------ tab 3
with tab_about:
    st.subheader("What the model does")
    st.markdown(
        """
1. **Input.** A transvaginal ultrasound image. It is resized to fit a 384×384 square without cropping; empty space is padded with black.
2. **Network.** A **U-Net** with a **ResNet34** encoder (pretrained on ImageNet) predicts, for every pixel, a number between 0 and 1: the probability that the pixel belongs to the scar.
3. **Threshold.** Pixels with probability at least 0.50 are marked as scar. This turns the probability map into the outline.
4. **Ensemble.** Five models were trained with 5-fold cross-validation. Averaging their probability maps gives the best result.

This is **supervised learning**: the training data are images with expert-drawn scar masks, and the model learns to reproduce them.
        """
    )
    st.subheader("How well does it work?")
    st.table({
        "Measured on 83 scans the model never saw": ["Mean Dice", "Mean IoU", "Scars found (IoU ≥ 0.3)"],
        "5-fold ensemble": ["0.768", "0.658", "78 of 83"],
    })
    st.caption(
        "Dice and IoU measure overlap between the model's outline and the expert's outline (1.0 is perfect). "
        "Trained on 501 scans in total, all of which contain a scar. The model cannot tell whether a scan is "
        "normal, and it can fail on scars that touch the bottom edge of the image."
    )
