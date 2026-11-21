"""
Visualize a random image–mask pair from a PASCAL VOC 2007 segmentation dataset.

Dataset layout
--------------
data/VOC2007/
    JPEGImages/          ← original images  (.jpg)
    SegmentationClass/   ← binary masks     (.png, pixel values 0 / 1)

The script:
  1. Randomly picks one filename that has both an image and a mask.
  2. Loads them with OpenCV.
  3. Normalizes the mask to 0–255 so the scar region is clearly visible.
  4. Displays the pair side-by-side with Matplotlib.
"""

import os
import random

import cv2
import matplotlib.pyplot as plt
import numpy as np


# ── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.join("data", "VOC2007")
IMG_DIR    = os.path.join(BASE_DIR, "JPEGImages")
MASK_DIR   = os.path.join(BASE_DIR, "SegmentationClass")


def get_common_filenames(img_dir: str, mask_dir: str) -> list[str]:
    """Return basenames (without extension) that exist in both folders."""
    img_stems  = {os.path.splitext(f)[0] for f in os.listdir(img_dir)  if f.endswith(".jpg")}
    mask_stems = {os.path.splitext(f)[0] for f in os.listdir(mask_dir) if f.endswith(".png")}
    common = sorted(img_stems & mask_stems)
    if not common:
        raise FileNotFoundError("No matching image–mask pairs found.")
    return common


def load_image_and_mask(stem: str) -> tuple[np.ndarray, np.ndarray]:
    """Load an RGB image and its grayscale mask by filename stem."""
    img_path  = os.path.join(IMG_DIR,  f"{stem}.jpg")
    mask_path = os.path.join(MASK_DIR, f"{stem}.png")

    # OpenCV loads as BGR → convert to RGB for Matplotlib
    image = cv2.cvtColor(cv2.imread(img_path, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

    # Load mask as single-channel grayscale
    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

    return image, mask


def normalize_mask(mask: np.ndarray) -> np.ndarray:
    """
    Scale the mask to the full 0-255 range so low-value labels
    (e.g. 1) become clearly visible.

    Works for both binary masks (0/1) and masks already in 0-255.
    """
    mask_min, mask_max = mask.min(), mask.max()
    if mask_max == mask_min:
        # Completely empty or completely filled mask → return as-is
        return mask.astype(np.uint8)
    # Stretch to [0, 255]
    normalized = ((mask - mask_min) / (mask_max - mask_min) * 255).astype(np.uint8)
    return normalized


def visualize(image: np.ndarray, mask: np.ndarray, title: str) -> None:
    """Plot image and mask side-by-side."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # ── Left: Original Image ────────────────────────────────────────────
    axes[0].imshow(image)
    axes[0].set_title("Original Image", fontsize=14)
    axes[0].axis("off")

    # ── Right: Segmentation Mask ─────────────────────────────────────────
    axes[1].imshow(mask, cmap="gray")
    axes[1].set_title("Segmentation Mask", fontsize=14)
    axes[1].axis("off")

    fig.suptitle(f"Sample: {title}", fontsize=16, fontweight="bold")
    plt.tight_layout()
    plt.show()


# ── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    # 1. Get all valid image–mask pairs
    filenames = get_common_filenames(IMG_DIR, MASK_DIR)
    print(f"Found {len(filenames)} image–mask pairs.")

    # 2. Randomly pick one
    chosen = random.choice(filenames)
    print(f"Randomly selected: {chosen}")

    # 3. Load
    image, mask = load_image_and_mask(chosen)
    print(f"Image shape : {image.shape}  |  Mask shape : {mask.shape}")
    print(f"Mask unique values (raw): {np.unique(mask)}")

    # 4. Normalize mask for visibility
    mask_vis = normalize_mask(mask)
    print(f"Mask unique values (normalized): {np.unique(mask_vis)}")

    # 5. Visualize
    visualize(image, mask_vis, title=chosen)

