"""
Medical Ultrasound Preprocessing for Deep Learning (e.g., U-Net).

Pipeline:
1. Randomly selects a paired image (.jpg) and binary mask (.png).
2. Performs deterministic margin hard-cropping:
   - Strips top 5% (header text, depth markers, machine logos).
   - Strips bottom 10% (gain/frequency/probe metadata, calibration artifacts).
3. Resizes both to 256x256 resolution:
   - Image: cv2.INTER_AREA (preserves speckle texture & avoids moiré patterns).
   - Mask:  cv2.INTER_NEAREST (preserves exact discrete integer classes 0 / 1).
4. Plots Original vs. Cleaned (256x256) for both Image and Mask in Matplotlib.
"""

import os
import random

import cv2
import matplotlib.pyplot as plt
import numpy as np


# ── Configuration & Paths ───────────────────────────────────────────────────
BASE_DIR = os.path.join("data", "VOC2007")
IMG_DIR  = os.path.join(BASE_DIR, "JPEGImages")
MASK_DIR = os.path.join(BASE_DIR, "SegmentationClass")

TARGET_SIZE = (256, 256)  # (width, height)
TOP_CROP_RATIO = 0.05     # Cut off top 5%
BOTTOM_CROP_RATIO = 0.10  # Cut off bottom 10%


def get_dataset_stems(img_dir: str, mask_dir: str) -> list[str]:
    """Retrieve all base filenames that exist as both image and mask."""
    img_stems = {os.path.splitext(f)[0] for f in os.listdir(img_dir) if f.endswith(".jpg")}
    mask_stems = {os.path.splitext(f)[0] for f in os.listdir(mask_dir) if f.endswith(".png")}
    common = sorted(img_stems & mask_stems)
    if not common:
        raise FileNotFoundError(f"No matching pairs found in {img_dir} and {mask_dir}.")
    return common


def load_pair(stem: str) -> tuple[np.ndarray, np.ndarray]:
    """Load original image (RGB) and mask (single-channel grayscale)."""
    img_path = os.path.join(IMG_DIR, f"{stem}.jpg")
    mask_path = os.path.join(MASK_DIR, f"{stem}.png")

    # Load image and convert BGR -> RGB for correct color reproduction
    image = cv2.imread(img_path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Failed to read image: {img_path}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Load mask as single-channel uint8
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise FileNotFoundError(f"Failed to read mask: {mask_path}")

    return image, mask


def hard_margin_crop(image: np.ndarray, mask: np.ndarray,
                     top_pct: float = TOP_CROP_RATIO,
                     bottom_pct: float = BOTTOM_CROP_RATIO) -> tuple[np.ndarray, np.ndarray]:
    """
    Crops out top and bottom vertical margins to discard peripheral machine artifacts,
    retaining [int(H * top_pct) : int(H * (1.0 - bottom_pct))].
    """
    h, _ = image.shape[:2]
    y_start = int(h * top_pct)
    y_end = int(h * (1.0 - bottom_pct))

    cropped_img = image[y_start:y_end, :]
    cropped_mask = mask[y_start:y_end, :]
    return cropped_img, cropped_mask


def resize_pair(image: np.ndarray, mask: np.ndarray,
                target_size: tuple[int, int] = TARGET_SIZE) -> tuple[np.ndarray, np.ndarray]:
    """
    Resize to fixed DL dimensions:
    - INTER_AREA for ultrasound images (anti-aliased decimation).
    - INTER_NEAREST for masks (strictly preserves binary integer class labels).
    """
    resized_img = cv2.resize(image, target_size, interpolation=cv2.INTER_AREA)
    resized_mask = cv2.resize(mask, target_size, interpolation=cv2.INTER_NEAREST)
    return resized_img, resized_mask


def normalize_mask_for_display(mask: np.ndarray) -> np.ndarray:
    """Normalize binary mask (0/1 or 0/255) to full dynamic range 0-255 for visualization."""
    mn, mx = mask.min(), mask.max()
    if mn == mx:
        return mask.astype(np.uint8)
    return ((mask - mn) / (mx - mn) * 255).astype(np.uint8)


def visualize_preprocessing(orig_img: np.ndarray,
                            orig_mask: np.ndarray,
                            cleaned_img: np.ndarray,
                            cleaned_mask: np.ndarray,
                            stem: str) -> None:
    """Plot Original vs Cleaned 256x256 side-by-side."""
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    panels = [
        (orig_img, f"Original Image\n{orig_img.shape[1]}x{orig_img.shape[0]}", None),
        (normalize_mask_for_display(orig_mask), f"Original Mask\n{orig_mask.shape[1]}x{orig_mask.shape[0]}", "gray"),
        (cleaned_img, f"Cleaned Image\n{cleaned_img.shape[1]}x{cleaned_img.shape[0]} (INTER_AREA)", None),
        (normalize_mask_for_display(cleaned_mask), f"Cleaned Mask\n{cleaned_mask.shape[1]}x{cleaned_mask.shape[0]} (INTER_NEAREST)", "gray"),
    ]

    for ax, (data, title, cmap) in zip(axes, panels):
        ax.imshow(data, cmap=cmap)
        ax.set_title(title, fontsize=12, fontweight="medium")
        ax.axis("off")

    fig.suptitle(f"Deep Learning Preprocessing Pipeline — Sample [{stem}]", fontsize=15, fontweight="bold")
    plt.tight_layout()
    plt.show()


# ── Execution ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # 1. Discover pairs & pick a random sample
    stems = get_dataset_stems(IMG_DIR, MASK_DIR)
    chosen_stem = random.choice(stems)
    print(f"Total dataset pairs : {len(stems)}")
    print(f"Selected sample     : {chosen_stem}")

    # 2. Load original pair
    orig_image, orig_mask = load_pair(chosen_stem)
    print(f"Original Image shape: {orig_image.shape} | Mask shape: {orig_mask.shape}")
    print(f"Original Mask unique values: {np.unique(orig_mask)}")

    # 3. Hard-crop top 5% and bottom 10%
    cropped_image, cropped_mask = hard_margin_crop(orig_image, orig_mask)
    print(f"After margin crop   : {cropped_image.shape[:2]}")

    # 4. Resize to target 256x256
    cleaned_image, cleaned_mask = resize_pair(cropped_image, cropped_mask, TARGET_SIZE)
    print(f"Cleaned Image shape : {cleaned_image.shape} | Cleaned Mask shape: {cleaned_mask.shape}")
    print(f"Cleaned Mask unique values: {np.unique(cleaned_mask)} (strictly preserved)")

    # 5. Display comparison
    visualize_preprocessing(orig_image, orig_mask, cleaned_image, cleaned_mask, chosen_stem)

