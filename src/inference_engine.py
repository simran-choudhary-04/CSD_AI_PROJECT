"""
src/inference_engine.py: Modular, thread-safe, and memory-safe clinical inference
engine for Ultrasound Cesarean Scar Defect (CSD) Segmentation.

PURE Python/PyTorch module — ZERO Streamlit dependencies.
Headless-safe: enforces matplotlib.use("Agg") at import time.
"""

import os
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
import sys
import io
import time
import threading
from pathlib import Path
from typing import Tuple, Optional, Dict, Any

import cv2
import numpy as np
from PIL import Image, ImageOps

# Cap maximum decompression pixels to prevent decompression bomb attacks
Image.MAX_IMAGE_PIXELS = 20_000_000
import warnings
warnings.simplefilter("error", Image.DecompressionBombWarning)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

import torch
# Set CPU thread cap safely
try:
    torch.set_num_threads(min(4, os.cpu_count() or 2))
except RuntimeError:
    pass

import segmentation_models_pytorch as smp

# Anchor base directory to project root
BASE_DIR = Path(__file__).resolve().parent.parent


def preprocess_image(pil_img: Image.Image, size: int = 384) -> Tuple[torch.Tensor, np.ndarray, Dict[str, Any]]:
    """
    Apply EXIF orientation correction, convert to RGB, and execute the exact
    zero-crop letterbox transform matching training and evaluation.
    Downscales images exceeding 2048px along the maximum edge to prevent memory exhaustion.

    Returns:
        input_tensor: (1, 3, size, size) normalized float32 PyTorch tensor.
        rgb_orig_np: (H, W, 3) uint8 numpy array of the unpadded original image.
        meta_dict: Dictionary containing original dimensions, scale, and padding splits.
    """
    # 1. EXIF orientation and RGB conversion (handles rotated scans, RGBA, and grayscale)
    img_corrected = ImageOps.exif_transpose(pil_img).convert("RGB")
    raw_w, raw_h = img_corrected.size

    downscaled_from = None
    if max(raw_h, raw_w) > 2048:
        scale_down = 2048.0 / float(max(raw_h, raw_w))
        target_w = int(round(raw_w * scale_down))
        target_h = int(round(raw_h * scale_down))
        img_corrected = img_corrected.resize((target_w, target_h), Image.Resampling.LANCZOS)
        downscaled_from = (raw_h, raw_w)

    rgb_orig_np = np.array(img_corrected, dtype=np.uint8)
    orig_h, orig_w = rgb_orig_np.shape[:2]

    # 2. Exact scale computation: scale = target_size / max(h, w)
    scale = size / float(max(orig_h, orig_w))
    new_h = int(round(orig_h * scale))
    new_w = int(round(orig_w * scale))

    # Downscale uses INTER_AREA; upscale uses INTER_LINEAR
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized_rgb = cv2.resize(rgb_orig_np, (new_w, new_h), interpolation=interp)

    # 3. Exact center padding split
    total_pad_h = size - new_h
    total_pad_w = size - new_w
    pad_top = total_pad_h // 2
    pad_bottom = total_pad_h - pad_top
    pad_left = total_pad_w // 2
    pad_right = total_pad_w - pad_left

    # Zero-padded canvas (black constant border)
    padded_rgb = np.zeros((size, size, 3), dtype=np.uint8)
    padded_rgb[pad_top : pad_top + new_h, pad_left : pad_left + new_w, :] = resized_rgb

    # 4. ImageNet normalization: (x / 255.0 - mean) / std
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    img_f32 = padded_rgb.astype(np.float32) / 255.0
    norm_img = (img_f32 - mean) / std

    # (3, S, S) -> (1, 3, S, S)
    input_tensor = torch.from_numpy(norm_img.transpose(2, 0, 1)).float().unsqueeze(0)

    meta_dict = {
        "orig_h": orig_h,
        "orig_w": orig_w,
        "downscaled_from": downscaled_from,
        "scale": scale,
        "new_h": new_h,
        "new_w": new_w,
        "pad_top": pad_top,
        "pad_bottom": pad_bottom,
        "pad_left": pad_left,
        "pad_right": pad_right,
        "size": size,
    }
    return input_tensor, rgb_orig_np, meta_dict


def inverse_map_prob(prob_384: np.ndarray, meta: Dict[str, Any]) -> np.ndarray:
    """
    Unpad 384x384 letterboxed probability map and bilinearly resize back
    to exact raw scan coordinates (orig_w, orig_h).
    """
    pad_top = meta["pad_top"]
    pad_left = meta["pad_left"]
    new_h = meta["new_h"]
    new_w = meta["new_w"]
    orig_w = meta["orig_w"]
    orig_h = meta["orig_h"]

    unpad = prob_384[pad_top : pad_top + new_h, pad_left : pad_left + new_w]
    prob_orig = cv2.resize(unpad.astype(np.float32), (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    return np.clip(prob_orig, 0.0, 1.0).astype(np.float32)


class ModelRunner:
    """
    Thread-safe, single-instance model runner maintaining exactly ONE U-Net
    architecture in CPU RAM (~81 MB above baseline), sequential weights loading,
    and automatic memory reuse.
    """

    def __init__(self, weights_dir: Optional[Any] = None):
        self.weights_dir = Path(weights_dir) if weights_dir is not None else (BASE_DIR / "deploy_weights")
        if not self.weights_dir.exists():
            raise FileNotFoundError(f"Deploy weights directory not found: {self.weights_dir}")

        self._lock = threading.Lock()
        self._loaded_fold: Optional[int] = None

        # Single architecture instance in eval mode on CPU
        self.model = smp.Unet(
            encoder_name="resnet34",
            encoder_weights=None,
            in_channels=3,
            classes=1
        )
        self.model.eval()

    def _load_fold_weights(self, fold: int) -> None:
        """Load fold weights into the single model instance with safe fp16 -> fp32 cast."""
        if self._loaded_fold == fold:
            return

        weight_path = self.weights_dir / f"unet_r34_384_f{fold}_fp16.pt"
        if not weight_path.exists():
            raise FileNotFoundError(f"Fold {fold} deployment weights missing: {weight_path}")

        # weights_only=True safe deserialization
        sd = torch.load(weight_path, map_location="cpu", weights_only=True)
        # Convert fp16 weights to float32 on CPU while preserving int64 tracking buffers
        sd_fp32 = {k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()}
        self.model.load_state_dict(sd_fp32)
        self.model.eval()
        self._loaded_fold = fold

    def predict_prob(
        self,
        pil_img: Image.Image,
        mode: str = "ensemble",
        fold_idx: int = 1
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """
        Run inference in either 'single' (Fold 1..5) or 'ensemble' (Folds 1..5 averaged) mode.

        Returns:
            rgb_orig_np: (H, W, 3) original RGB image array.
            prob_384: (384, 384) letterboxed posterior probability map.
            prob_orig: (H, W) inverse-mapped probability map at raw scan resolution.
            latency_ms: Execution time in milliseconds.
        """
        input_tensor, rgb_orig_np, meta = preprocess_image(pil_img, size=384)
        self.last_meta = meta

        t0 = time.perf_counter()
        with self._lock, torch.no_grad():
            if mode == "single":
                self._load_fold_weights(fold_idx)
                logits = self.model(input_tensor)
                prob_384 = torch.sigmoid(logits)[0, 0].cpu().numpy()
            elif mode == "ensemble":
                probs = []
                for f in range(1, 6):
                    self._load_fold_weights(f)
                    logits = self.model(input_tensor)
                    prob_f = torch.sigmoid(logits)[0, 0].cpu().numpy()
                    probs.append(prob_f)
                prob_384 = np.mean(np.stack(probs, axis=0), axis=0)
            else:
                raise ValueError(f"Unknown inference mode: {mode}. Must be 'single' or 'ensemble'.")

        latency_ms = (time.perf_counter() - t0) * 1000.0
        prob_orig = inverse_map_prob(prob_384, meta)

        return rgb_orig_np, prob_384, prob_orig, latency_ms

    def predict_prob_with_meta(
        self,
        pil_img: Image.Image,
        mode: str = "ensemble",
        fold_idx: int = 1
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, Dict[str, Any]]:
        """
        Run inference in either 'single' or 'ensemble' mode and return spatial
        letterbox metadata dictionary alongside prediction outputs.

        Returns:
            rgb_orig_np: (H, W, 3) original RGB image array.
            prob_384: (384, 384) letterboxed posterior probability map.
            prob_orig: (H, W) inverse-mapped probability map at raw scan resolution.
            latency_ms: Execution time in milliseconds.
            meta_dict: Dictionary of letterbox geometry, scale, and downscaled_from dimensions.
        """
        input_tensor, rgb_orig_np, meta = preprocess_image(pil_img, size=384)
        self.last_meta = meta

        t0 = time.perf_counter()
        with self._lock, torch.no_grad():
            if mode == "single":
                self._load_fold_weights(fold_idx)
                logits = self.model(input_tensor)
                prob_384 = torch.sigmoid(logits)[0, 0].cpu().numpy()
            elif mode == "ensemble":
                probs = []
                for f in range(1, 6):
                    self._load_fold_weights(f)
                    logits = self.model(input_tensor)
                    prob_f = torch.sigmoid(logits)[0, 0].cpu().numpy()
                    probs.append(prob_f)
                prob_384 = np.mean(np.stack(probs, axis=0), axis=0)
            else:
                raise ValueError(f"Unknown inference mode: {mode}. Must be 'single' or 'ensemble'.")

        latency_ms = (time.perf_counter() - t0) * 1000.0
        prob_orig = inverse_map_prob(prob_384, meta)

        return rgb_orig_np, prob_384, prob_orig, latency_ms, meta


def compute_morphometrics(
    prob_384: np.ndarray,
    prob_orig: np.ndarray,
    threshold: float = 0.50,
    downscaled_from: Optional[Tuple[int, int]] = None
) -> Dict[str, Any]:
    """
    Compute clinical defect morphometrics, bounding box geometry, confidence metrics,
    and scale-invariant scar size tercile classification.
    """
    peak_prob = float(np.max(prob_orig))
    mask_orig = (prob_orig >= threshold).astype(np.uint8)
    area_px_orig = int(np.sum(mask_orig == 1))
    orig_h, orig_w = mask_orig.shape[:2]

    # Clean zero-detection fallback
    if area_px_orig == 0:
        return {
            "detected": False,
            "threshold": threshold,
            "area_px_orig": 0,
            "area_pct_orig": 0.0,
            "canvas_area_pct": 0.0,
            "size_tercile": "None",
            "bbox": None,
            "bbox_w": 0,
            "bbox_h": 0,
            "aspect_ratio": 0.0,
            "mean_conf": 0.0,
            "peak_prob": peak_prob,
            "num_components": 0,
            "touches_border": False,
            "downscaled_from": downscaled_from,
        }

    area_pct_orig = float(100.0 * area_px_orig / (orig_h * orig_w))

    # Bounding box coordinates around defect
    ys, xs = np.where(mask_orig == 1)
    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())
    bbox = (x_min, y_min, x_max, y_max)
    bbox_w = (x_max - x_min + 1)
    bbox_h = (y_max - y_min + 1)
    aspect_ratio = float(bbox_w / bbox_h) if bbox_h > 0 else 0.0

    # Mean posterior probability across segmented lesion mask
    mean_conf = float(prob_orig[mask_orig == 1].mean())

    # Connected components count (connectivity 8)
    num_labels, _, _, _ = cv2.connectedComponentsWithStats(mask_orig, connectivity=8)
    num_components = max(0, num_labels - 1)

    # Scale-invariant canvas area fraction on 384x384 letterbox
    mask_384 = (prob_384 >= threshold).astype(np.uint8)
    canvas_px = int(np.sum(mask_384 == 1))
    canvas_area_frac = float(canvas_px) / (384.0 * 384.0)
    canvas_area_pct = canvas_area_frac * 100.0

    # Check if lesion touches raw image boundary
    touches_border = bool(
        mask_orig[0, :].any()
        or mask_orig[-1, :].any()
        or mask_orig[:, 0].any()
        or mask_orig[:, -1].any()
    )

    # Strictly compute size tercile from canvas_area_frac (no fallback mixing raw coordinates)
    if canvas_area_frac == 0.0:
        size_tercile = "Sub-grid (<1 px at 384²)"
    elif canvas_area_frac < 0.002162:
        size_tercile = "Small"
    elif canvas_area_frac <= 0.004537:
        size_tercile = "Medium"
    else:
        size_tercile = "Large"

    return {
        "detected": True,
        "threshold": threshold,
        "area_px_orig": area_px_orig,
        "area_pct_orig": area_pct_orig,
        "canvas_area_pct": canvas_area_pct,
        "size_tercile": size_tercile,
        "bbox": bbox,
        "bbox_w": bbox_w,
        "bbox_h": bbox_h,
        "aspect_ratio": aspect_ratio,
        "mean_conf": mean_conf,
        "peak_prob": peak_prob,
        "num_components": num_components,
        "touches_border": touches_border,
        "downscaled_from": downscaled_from,
    }


def hex_to_rgb(hex_code: str) -> Tuple[int, int, int]:
    """Convert hex string (e.g. #FF2E93) to RGB integer tuple."""
    hex_code = hex_code.lstrip("#")
    return tuple(int(hex_code[i : i + 2], 16) for i in (0, 2, 4))


def render_overlay(
    rgb_orig: np.ndarray,
    mask_orig: np.ndarray,
    contour_hex: str = "#FF2E93",
    opacity: float = 0.40,
    show_contour: bool = True,
    show_bbox: bool = True
) -> np.ndarray:
    """
    Render defect segmentation overlay on top of original scan with
    user-selected opacity, contour outline, and bounding box.
    """
    color_rgb = hex_to_rgb(contour_hex)
    disp = rgb_orig.copy()

    if int(mask_orig.sum()) > 0:
        # Translucent filled mask overlay
        color_layer = np.full_like(disp, color_rgb, dtype=np.uint8)
        mask_bool = (mask_orig == 1)
        blended = cv2.addWeighted(color_layer, opacity, disp, 1.0 - opacity, 0)
        disp[mask_bool] = blended[mask_bool]

        # Crisp contour boundary
        if show_contour:
            contours, _ = cv2.findContours(mask_orig, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(disp, contours, -1, color_rgb, 2)

        # Bounding box
        if show_bbox:
            ys, xs = np.where(mask_orig == 1)
            x_min, x_max = int(xs.min()), int(xs.max())
            y_min, y_max = int(ys.min()), int(ys.max())
            cv2.rectangle(disp, (x_min, y_min), (x_max, y_max), (255, 255, 255), 1, cv2.LINE_AA)

    return disp


def render_heatmap(prob_orig: np.ndarray, cmap_name: str = "inferno") -> np.ndarray:
    """
    Render continuous posterior probability heatmap [0.0, 1.0] with colorbar.
    Strictly closes figure to prevent server memory leaks.
    """
    orig_h, orig_w = prob_orig.shape[:2]
    dpi = 120
    fig_w = min(8.0, float(orig_w) / float(dpi))
    fig_h = min(8.0, fig_w * float(orig_h) / float(orig_w))

    fig = plt.figure(figsize=(fig_w, fig_h), dpi=dpi, facecolor="#0B1220")
    ax = fig.add_axes([0, 0, 0.88, 1.0])
    cax = fig.add_axes([0.90, 0.15, 0.03, 0.70])

    im = ax.imshow(prob_orig, cmap=cmap_name, vmin=0.0, vmax=1.0)
    ax.axis("off")

    cb = fig.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=8, colors="#F1F5F9")
    cb.set_label("Posterior P(Scar | x)", fontsize=8.5, color="#F1F5F9", fontweight="bold")

    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    rgb = rgba[:, :, :3].copy()
    plt.close(fig)
    return rgb


def render_roi_zoom(
    rgb_orig: np.ndarray,
    mask_orig: np.ndarray,
    bbox: Optional[Tuple[int, int, int, int]],
    contour_hex: str = "#FF2E93",
    opacity: float = 0.40
) -> np.ndarray:
    """
    Render high-resolution auto-zoomed Region of Interest (ROI) centered
    on the detected defect with 35% contextual margin.
    Returns clean dark placeholder image if bbox is None.
    """
    orig_h, orig_w = rgb_orig.shape[:2]

    if bbox is None or int(mask_orig.sum()) == 0:
        # Dark placeholder image
        placeholder = np.full((320, 320, 3), 20, dtype=np.uint8)
        cv2.putText(
            placeholder,
            "No candidate region above threshold",
            (20, 160),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            (160, 175, 195),
            1,
            cv2.LINE_AA,
        )
        return placeholder

    x_min, y_min, x_max, y_max = bbox
    bw = x_max - x_min + 1
    bh = y_max - y_min + 1

    # 35% margin on each side
    pad_x = int(bw * 0.35)
    pad_y = int(bh * 0.35)

    c_xmin = max(0, x_min - pad_x)
    c_ymin = max(0, y_min - pad_y)
    c_xmax = min(orig_w, x_max + pad_x)
    c_ymax = min(orig_h, y_max + pad_y)

    # Ensure minimum 64x64 span
    if (c_xmax - c_xmin) < 64:
        diff = 64 - (c_xmax - c_xmin)
        c_xmin = max(0, c_xmin - diff // 2)
        c_xmax = min(orig_w, c_xmin + 64)
    if (c_ymax - c_ymin) < 64:
        diff = 64 - (c_ymax - c_ymin)
        c_ymin = max(0, c_ymin - diff // 2)
        c_ymax = min(orig_h, c_ymin + 64)

    crop_img = rgb_orig[c_ymin:c_ymax, c_xmin:c_xmax].copy()
    crop_mask = mask_orig[c_ymin:c_ymax, c_xmin:c_xmax].copy()

    # Draw overlay on zoomed ROI
    color_rgb = hex_to_rgb(contour_hex)
    color_layer = np.full_like(crop_img, color_rgb, dtype=np.uint8)
    mask_bool = (crop_mask == 1)
    blended = cv2.addWeighted(color_layer, opacity, crop_img, 1.0 - opacity, 0)
    crop_img[mask_bool] = blended[mask_bool]

    contours, _ = cv2.findContours(crop_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(crop_img, contours, -1, color_rgb, 2)

    return crop_img
