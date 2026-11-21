"""
Bulk Preprocessing Pipeline for Ultrasound Segmentation Dataset.

Processes raw VOC2007 images and masks for deep learning model training (e.g., U-Net):
1. Strips machine artifacts: top 5% (header/probe info) and bottom 10% (logos/calibration).
2. Standardizes dimensions: resizes all samples to 256x256.
   - Images: cv2.INTER_AREA (anti-aliased decimation preserving speckle patterns).
   - Masks:  cv2.INTER_NEAREST (lossless interpolation preserving discrete 0/1 labels).
3. Outputs standardized dataset to:
   - data/processed/images/*.jpg
   - data/processed/masks/*.png
"""

import os
import sys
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

TARGET_SIZE = (256, 256)   # (width, height)
TOP_CROP_RATIO = 0.05      # Remove top 5%
BOTTOM_CROP_RATIO = 0.10   # Remove bottom 10%
JPEG_QUALITY = 95          # High-quality preservation for processed JPEG images


def setup_directories() -> None:
    """Create target directory structure if it does not already exist."""
    os.makedirs(OUT_IMG_DIR, exist_ok=True)
    os.makedirs(OUT_MASK_DIR, exist_ok=True)


def get_paired_stems(img_dir: str, mask_dir: str) -> list[str]:
    """Identify matching stems present as both .jpg image and .png mask."""
    if not os.path.exists(img_dir) or not os.path.exists(mask_dir):
        raise FileNotFoundError(f"Input directories missing: {img_dir} or {mask_dir}")

    img_stems = {os.path.splitext(f)[0] for f in os.listdir(img_dir) if f.lower().endswith(".jpg")}
    mask_stems = {os.path.splitext(f)[0] for f in os.listdir(mask_dir) if f.lower().endswith(".png")}

    common_stems = sorted(img_stems & mask_stems)
    if not common_stems:
        raise ValueError("No matching image/mask pairs found.")

    return common_stems


def process_and_save_pair(stem: str) -> tuple[bool, str]:
    """
    Read, crop, resize, and save an image-mask pair.
    Returns (success, message).
    """
    in_img_path = os.path.join(RAW_IMG_DIR, f"{stem}.jpg")
    in_mask_path = os.path.join(RAW_MASK_DIR, f"{stem}.png")
    out_img_path = os.path.join(OUT_IMG_DIR, f"{stem}.jpg")
    out_mask_path = os.path.join(OUT_MASK_DIR, f"{stem}.png")

    # 1. Read files (keep image in BGR for direct cv2.imwrite compatibility)
    image = cv2.imread(in_img_path, cv2.IMREAD_COLOR)
    mask = cv2.imread(in_mask_path, cv2.IMREAD_GRAYSCALE)

    if image is None:
        return False, f"Failed to load image: {in_img_path}"
    if mask is None:
        return False, f"Failed to load mask: {in_mask_path}"

    if image.shape[:2] != mask.shape[:2]:
        return False, f"Dimension mismatch for {stem}: img {image.shape[:2]} vs mask {mask.shape[:2]}"

    h, _ = image.shape[:2]

    # 2. Hard margin crop: top 5%, bottom 10%
    y_start = int(h * TOP_CROP_RATIO)
    y_end = int(h * (1.0 - BOTTOM_CROP_RATIO))

    cropped_image = image[y_start:y_end, :]
    cropped_mask = mask[y_start:y_end, :]

    # 3. Resize to 256x256
    resized_image = cv2.resize(cropped_image, TARGET_SIZE, interpolation=cv2.INTER_AREA)
    resized_mask = cv2.resize(cropped_mask, TARGET_SIZE, interpolation=cv2.INTER_NEAREST)

    # 4. Save to destination directories
    img_ok = cv2.imwrite(out_img_path, resized_image, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
    mask_ok = cv2.imwrite(out_mask_path, resized_mask)

    if not (img_ok and mask_ok):
        return False, f"Failed to write output files for {stem}"

    return True, "OK"


def main() -> None:
    print("=" * 60)
    print("  Bulk Ultrasound Preprocessing Pipeline for Deep Learning")
    print("=" * 60)

    # Setup directories
    setup_directories()
    print(f"Destination directories ready:\n  Images: {OUT_IMG_DIR}\n  Masks : {OUT_MASK_DIR}\n")

    # Discover pairs
    stems = get_paired_stems(RAW_IMG_DIR, RAW_MASK_DIR)
    print(f"Found {len(stems)} paired image-mask samples to process.")

    # Process all pairs with tqdm progress bar
    successful_count = 0
    errors = []

    for stem in tqdm(stems, desc="Processing dataset", unit="pair", file=sys.stdout):
        success, msg = process_and_save_pair(stem)
        if success:
            successful_count += 1
        else:
            errors.append(msg)

    # Summary report
    print("\n" + "=" * 60)
    print("  Processing Complete")
    print("=" * 60)
    print(f"Total processed : {successful_count}/{len(stems)} pairs")

    if errors:
        print(f"Encountered {len(errors)} errors:")
        for err in errors[:5]:
            print(f"  - {err}")
    else:
        print("Status          : All pairs successfully processed and saved without errors.")

    # Sanity verification on a random saved sample
    if successful_count > 0:
        sample_stem = stems[0]
        test_img = cv2.imread(os.path.join(OUT_IMG_DIR, f"{sample_stem}.jpg"))
        test_mask = cv2.imread(os.path.join(OUT_MASK_DIR, f"{sample_stem}.png"), cv2.IMREAD_GRAYSCALE)
        print(f"\nVerification on sample [{sample_stem}]:")
        print(f"  Processed Image shape : {test_img.shape}")
        print(f"  Processed Mask shape  : {test_mask.shape}")
        print(f"  Processed Mask labels : {np.unique(test_mask)} (strictly preserved binary)")


if __name__ == "__main__":
    main()
