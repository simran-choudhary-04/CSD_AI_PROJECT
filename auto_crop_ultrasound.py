"""
Auto-crop ultrasound images to the main echo 'fan' region,
removing machine text, logos, and edge artifacts.

Algorithm
---------
1.  Grayscale → Gaussian blur → binary threshold (value 30).
2.  Morphological OPEN with medium kernel to erode away thin bright
    artifacts (text, small logos, measurement markers).
3.  Morphological CLOSE with a large kernel to merge the fan into one blob.
4.  Find the largest external contour → bounding rectangle.
5.  Apply the same crop to both the image and its segmentation mask.
6.  Visualise all four panels side-by-side  (no files are overwritten).
"""

import os
import random

import cv2
import matplotlib.pyplot as plt
import numpy as np


# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.join("data", "VOC2007")
IMG_DIR  = os.path.join(BASE_DIR, "JPEGImages")
MASK_DIR = os.path.join(BASE_DIR, "SegmentationClass")


# ── Helpers ──────────────────────────────────────────────────────────────────

def get_common_filenames(img_dir: str, mask_dir: str) -> list[str]:
    """Return basenames (without extension) present in both folders."""
    img_stems  = {os.path.splitext(f)[0] for f in os.listdir(img_dir)  if f.endswith(".jpg")}
    mask_stems = {os.path.splitext(f)[0] for f in os.listdir(mask_dir) if f.endswith(".png")}
    common = sorted(img_stems & mask_stems)
    if not common:
        raise FileNotFoundError("No matching image–mask pairs found.")
    return common


def load_pair(stem: str):
    """Load an RGB image and its grayscale mask."""
    image = cv2.cvtColor(
        cv2.imread(os.path.join(IMG_DIR, f"{stem}.jpg"), cv2.IMREAD_COLOR),
        cv2.COLOR_BGR2RGB,
    )
    mask = cv2.imread(os.path.join(MASK_DIR, f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
    return image, mask


def find_fan_bbox(image: np.ndarray,
                  blur_ksize: int = 7,
                  thresh_val: int = 30,
                  open_ksize: int = 15,
                  close_ksize: int = 35,
                  pad: int = 5) -> tuple[int, int, int, int]:
    """
    Detect the bounding box of the ultrasound fan (largest bright blob),
    while suppressing thin text / logo artifacts via morphological opening.

    Parameters
    ----------
    blur_ksize   : Gaussian kernel size (noise removal).
    thresh_val   : Binary threshold — pixels brighter than this are "fan candidates".
    open_ksize   : Morphological opening kernel — erodes away thin bright artifacts
                   (text, markers, logos) that are smaller than this kernel.
    close_ksize  : Morphological closing kernel — merges nearby bright regions
                   so the whole fan becomes a single contour.
    pad          : Extra margin (pixels) around the detected bounding box.

    Returns
    -------
    (x, y, w, h) — the crop rectangle.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    H, W = gray.shape[:2]

    # 1. Blur to reduce speckle noise
    blurred = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)

    # 2. Binary threshold — fan pixels are brighter than `thresh_val`
    _, binary = cv2.threshold(blurred, thresh_val, 255, cv2.THRESH_BINARY)

    # 3. Morphological OPEN — removes small bright artifacts (text, dots)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_ksize, open_ksize))
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k_open, iterations=2)

    # 4. Morphological CLOSE — merges the fan into one connected blob
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_ksize, close_ksize))
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, k_close, iterations=3)

    # 5. Find contours — pick the largest one
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        # Fallback: return the full image
        return 0, 0, W, H

    largest = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest)

    # 6. Add padding, clamped to image bounds
    x = max(x - pad, 0)
    y = max(y - pad, 0)
    w = min(w + 2 * pad, W - x)
    h = min(h + 2 * pad, H - y)

    return x, y, w, h


def crop_to_bbox(arr: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
    """Crop a 2-D or 3-D array to (x, y, w, h)."""
    x, y, w, h = bbox
    return arr[y : y + h, x : x + w]


def normalize_mask(mask: np.ndarray) -> np.ndarray:
    """Scale mask to 0-255 for clear visualisation."""
    mn, mx = mask.min(), mask.max()
    if mx == mn:
        return mask.astype(np.uint8)
    return ((mask - mn) / (mx - mn) * 255).astype(np.uint8)


def visualize(image, mask, cropped_img, cropped_mask, bbox, title: str):
    """Plot original and cropped versions side-by-side (4 panels)."""
    fig, axes = plt.subplots(1, 4, figsize=(22, 5))

    # Draw the detected bounding box on a copy of the original
    image_with_box = image.copy()
    x, y, w, h = bbox
    cv2.rectangle(image_with_box, (x, y), (x + w, y + h), (0, 255, 0), 3)

    panels = [
        (image_with_box,                "Original (green = crop box)",  None),
        (normalize_mask(mask),          "Original Mask",                "gray"),
        (cropped_img,                   "Cropped Image",                None),
        (normalize_mask(cropped_mask),  "Cropped Mask",                 "gray"),
    ]

    for ax, (data, subtitle, cmap) in zip(axes, panels):
        ax.imshow(data, cmap=cmap)
        ax.set_title(subtitle, fontsize=12)
        ax.axis("off")

    fig.suptitle(
        f"Auto-Crop Result — {title}   |   "
        f"Original {image.shape[1]}×{image.shape[0]}  →  "
        f"Cropped {cropped_img.shape[1]}×{cropped_img.shape[0]}",
        fontsize=14, fontweight="bold",
    )
    plt.tight_layout()
    plt.show()


# ── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # 1. Pick a random image–mask pair
    filenames = get_common_filenames(IMG_DIR, MASK_DIR)
    chosen = random.choice(filenames)
    print(f"Dataset pairs : {len(filenames)}")
    print(f"Selected      : {chosen}")

    # 2. Load
    image, mask = load_pair(chosen)
    print(f"Image shape   : {image.shape}")
    print(f"Mask  shape   : {mask.shape}")

    # 3. Detect the fan bounding box
    bbox = find_fan_bbox(image)
    x, y, w, h = bbox
    print(f"Fan bbox      : x={x}, y={y}, w={w}, h={h}")

    # 4. Crop (no files are overwritten)
    cropped_img  = crop_to_bbox(image, bbox)
    cropped_mask = crop_to_bbox(mask,  bbox)
    print(f"Cropped image : {cropped_img.shape}")
    print(f"Cropped mask  : {cropped_mask.shape}")

    # 5. Visualise
    visualize(image, mask, cropped_img, cropped_mask, bbox, title=chosen)
