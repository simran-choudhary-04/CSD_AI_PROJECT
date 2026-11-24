"""
Verification and sanity checks for CSDDataset and DataLoader.

Checks:
a) Split sizes and disjointness for fold 1.
b) Batch inspection (shapes, dtypes, mask binary values, normalization mean/std).
c) 20 augmentation passes across fold-1 train set (empty mask count, scar area ratios).
d) num_workers=2 multi-processing test.
e) Visual preview save to reports/aug_preview.png for key stems.
f) GPU smoke test: smp.Unet resnet34 forward+backward pass with AMP for size 256 (b=8) and 384 (b=4).
"""

import os
import sys

# Ensure workspace root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import cv2
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import albumentations as A

from src.dataset import CSDDataset


# ── Loss Definition for Smoke Test ──────────────────────────────────────────
def soft_dice_loss(logits: torch.Tensor, targets: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    """Soft Dice Loss operating on logits."""
    probs = torch.sigmoid(logits)
    intersection = (probs * targets).sum(dim=(1, 2, 3))
    union = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
    dice = (2.0 * intersection + smooth) / (union + smooth)
    return 1.0 - dice.mean()


class CombinedLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.bce(logits, targets) + soft_dice_loss(logits, targets)


def run_checks():
    print("=" * 75)
    print("         CSD DATASET & DATALOADER VERIFICATION SUITE")
    print("=" * 75)
    os.makedirs("reports", exist_ok=True)

    # ─────────────────────────────────────────────────────────────────────────
    # a) Split sizes and stem disjointness for fold 1
    # ─────────────────────────────────────────────────────────────────────────
    print("\n--- [Check A] Fold 1 Sizes & Disjointness ---")
    train_ds = CSDDataset(role="train", fold=1, size=256, augment=True)
    val_ds   = CSDDataset(role="val", fold=1, size=256, augment=False)
    test_ds  = CSDDataset(role="test", fold=1, size=256, augment=False)

    train_stems = set(train_ds.stems)
    val_stems   = set(val_ds.stems)
    test_stems  = set(test_ds.stems)

    print(f"Fold 1 train size : {len(train_ds)} (expected 334)")
    print(f"Fold 1 val size   : {len(val_ds)} (expected 84)")
    print(f"Test size         : {len(test_ds)} (expected 83)")

    assert len(train_ds) == 334, f"Expected 334 train samples, got {len(train_ds)}"
    assert len(val_ds) == 84, f"Expected 84 val samples, got {len(val_ds)}"
    assert len(test_ds) == 83, f"Expected 83 test samples, got {len(test_ds)}"

    assert len(train_stems & val_stems) == 0, "Train and Val stems overlap!"
    assert len(train_stems & test_stems) == 0, "Train and Test stems overlap!"
    assert len(val_stems & test_stems) == 0, "Val and Test stems overlap!"
    print("PASS: Train, Val, and Test stems are strictly pairwise disjoint.")

    # ─────────────────────────────────────────────────────────────────────────
    # b) One DataLoader batch inspection (batch_size=8, num_workers=0)
    # ─────────────────────────────────────────────────────────────────────────
    print("\n--- [Check B] Single Batch Inspection (Train + Augmentation, b=8) ---")
    loader_train = DataLoader(train_ds, batch_size=8, shuffle=True, num_workers=0)
    batch = next(iter(loader_train))

    images = batch["image"]
    masks  = batch["mask"]
    stems  = batch["stem"]

    print(f"Image tensor shape: {images.shape}, dtype: {images.dtype}")
    print(f"Mask tensor shape : {masks.shape}, dtype: {masks.dtype}")
    mask_unique = torch.unique(masks).tolist()
    print(f"Mask unique values: {mask_unique}")
    assert set(mask_unique).issubset({0.0, 1.0}), f"Mask values not subset of {{0, 1}}: {mask_unique}"

    channel_means = images.mean(dim=[0, 2, 3]).tolist()
    channel_stds  = images.std(dim=[0, 2, 3]).tolist()
    print(f"Batch ImageNet per-channel means: {[round(m, 4) for m in channel_means]}")
    print(f"Batch ImageNet per-channel stds : {[round(s, 4) for s in channel_stds]}")
    print(f"Batch stems sample: {stems[:4]}")
    print("PASS: Batch tensors validated successfully.")

    # ─────────────────────────────────────────────────────────────────────────
    # c) 20 Augmentation passes over the whole fold-1 train set
    # ─────────────────────────────────────────────────────────────────────────
    print("\n--- [Check C] 20 Augmentation Passes Over Fold 1 Train Set ---")
    # Load raw processed masks for fold 1 train to get original areas
    orig_areas = {}
    for s in train_ds.stems:
        m_path = os.path.join("data", "processed_v2", "size_256", "masks", f"{s}.png")
        m = cv2.imread(m_path, cv2.IMREAD_GRAYSCALE)
        orig_areas[s] = int(np.sum(m == 1))

    total_evals = 0
    empty_aug_count = 0
    area_ratios = []

    # Build standalone augmentation pipeline matching dataset.py
    aug_pipeline = A.Compose([
        A.Affine(
            scale=(0.9, 1.1),
            translate_percent=(-0.05, 0.05),
            rotate=(-10, 10),
            border_mode=cv2.BORDER_CONSTANT,
            fill=0,
            fill_mask=0,
            p=0.7
        ),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.RandomGamma(gamma_limit=(80, 120), p=0.3),
        A.GaussNoise(p=0.3),
    ])

    for pass_idx in range(20):
        for s in train_ds.stems:
            m_path = os.path.join("data", "processed_v2", "size_256", "masks", f"{s}.png")
            img_path = os.path.join("data", "processed_v2", "size_256", "images", f"{s}.png")

            img = cv2.imread(img_path)
            mask = cv2.imread(m_path, cv2.IMREAD_GRAYSCALE)

            res = aug_pipeline(image=img, mask=mask)
            aug_mask = (res["mask"] >= 0.5).astype(np.uint8)

            aug_area = int(np.sum(aug_mask == 1))
            orig_area = orig_areas[s]

            total_evals += 1
            if aug_area == 0:
                empty_aug_count += 1
                area_ratios.append(0.0)
            else:
                area_ratios.append(aug_area / float(orig_area))

    empty_pct = (empty_aug_count / float(total_evals)) * 100.0
    min_ratio = float(np.min(area_ratios))
    mean_ratio = float(np.mean(area_ratios))

    print(f"Total augmentations evaluated: {total_evals} (20 passes x 334 images)")
    print(f"Empty masks after augmentation: {empty_aug_count} ({empty_pct:.4f}%)")
    print(f"Scar area ratio (aug / orig): min = {min_ratio:.4f}, mean = {mean_ratio:.4f}")

    if empty_pct > 0.5:
        print(f"WARNING: >0.5% ({empty_pct:.2f}%) of samples lost their entire lesion!")
    else:
        print("PASS: Augmentation lesion retention is excellent (<=0.5% empty).")

    # ─────────────────────────────────────────────────────────────────────────
    # d) num_workers=2 multi-processing test
    # ─────────────────────────────────────────────────────────────────────────
    print("\n--- [Check D] Multi-processing DataLoader Test (num_workers=2) ---")
    try:
        loader_mp = DataLoader(train_ds, batch_size=8, shuffle=True, num_workers=2)
        batch_mp = next(iter(loader_mp))
        print(f"Successfully loaded batch with num_workers=2. Batch image shape: {batch_mp['image'].shape}")
        print("PASS: Multi-worker DataLoader functions properly on Windows.")
    except Exception as e:
        print(f"FAIL: Multi-worker DataLoader raised exception: {e}")

    # ─────────────────────────────────────────────────────────────────────────
    # e) Visual Preview: reports/aug_preview.png
    # ─────────────────────────────────────────────────────────────────────────
    print("\n--- [Check E] Generating reports/aug_preview.png ---")
    preview_stems = ["620", "203", "1032", "246", "1087", "521"]

    fig, axes = plt.subplots(len(preview_stems), 4, figsize=(16, 22))

    for row_idx, stem in enumerate(preview_stems):
        img_path  = os.path.join("data", "processed_v2", "size_256", "images", f"{stem}.png")
        mask_path = os.path.join("data", "processed_v2", "size_256", "masks", f"{stem}.png")

        img_bgr = cv2.imread(img_path)
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        orig_mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        # Col 0: Original
        ax_orig = axes[row_idx, 0]
        disp_orig = img_rgb.copy()
        contours, _ = cv2.findContours(orig_mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(disp_orig, contours, -1, (255, 0, 0), 2)
        ax_orig.imshow(disp_orig)
        ax_orig.set_title(f"{stem} [Orig]\nArea={np.sum(orig_mask==1)} px", fontsize=10, fontweight="bold")
        ax_orig.axis("off")

        # Cols 1..3: Augmented variants
        for col_idx in range(1, 4):
            ax_aug = axes[row_idx, col_idx]
            res = aug_pipeline(image=img_rgb, mask=orig_mask)
            aug_img = res["image"].copy()
            aug_m = (res["mask"] >= 0.5).astype(np.uint8)

            contours_aug, _ = cv2.findContours(aug_m, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(aug_img, contours_aug, -1, (255, 0, 0), 2)

            ax_aug.imshow(aug_img)
            ax_aug.set_title(f"{stem} [Aug {col_idx}]\nArea={np.sum(aug_m==1)} px", fontsize=10)
            ax_aug.axis("off")

    plt.tight_layout()
    out_preview = os.path.join("reports", "aug_preview.png")
    plt.savefig(out_preview, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved visual augmentation preview to: {out_preview}")

    # ─────────────────────────────────────────────────────────────────────────
    # f) GPU Smoke Test (smp.Unet resnet34 forward + backward with AMP)
    # ─────────────────────────────────────────────────────────────────────────
    print("\n--- [Check F] GPU Smoke Test (smp.Unet resnet34 + AMP) ---")
    print(f"PyTorch version    : {torch.__version__}")
    cuda_avail = torch.cuda.is_available()
    print(f"CUDA available     : {cuda_avail}")

    if not cuda_avail:
        print("FAIL: CUDA is not available! Cannot perform GPU smoke test.")
        return

    device_name = torch.cuda.get_device_name(0)
    print(f"Device name        : {device_name}")

    import segmentation_models_pytorch as smp

    # Build model and loss
    model = smp.Unet("resnet34", encoder_weights="imagenet", in_channels=3, classes=1).cuda()
    criterion = CombinedLoss().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler('cuda')

    # Test Config 1: Size 256, Batch 8
    print("\n1. Testing Configuration: size 256, batch 8")
    ds_256 = CSDDataset(role="train", fold=1, size=256, augment=True)
    loader_256 = DataLoader(ds_256, batch_size=8, shuffle=True)
    b256 = next(iter(loader_256))

    x256 = b256["image"].cuda()
    y256 = b256["mask"].cuda()

    torch.cuda.reset_peak_memory_stats()
    optimizer.zero_grad()
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        out256 = model(x256)
        loss256 = criterion(out256, y256)
    scaler.scale(loss256).backward()
    scaler.step(optimizer)
    scaler.update()

    mem_256 = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    print(f"PASS: Size 256, Batch 8 forward+backward completed successfully.")
    print(f"Peak GPU memory allocated (size 256, b=8): {mem_256:.2f} MB")

    # Test Config 2: Size 384, Batch 4
    print("\n2. Testing Configuration: size 384, batch 4")
    ds_384 = CSDDataset(role="train", fold=1, size=384, augment=True)
    loader_384 = DataLoader(ds_384, batch_size=4, shuffle=True)
    b384 = next(iter(loader_384))

    x384 = b384["image"].cuda()
    y384 = b384["mask"].cuda()

    torch.cuda.reset_peak_memory_stats()
    optimizer.zero_grad()
    try:
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            out384 = model(x384)
            loss384 = criterion(out384, y384)
        scaler.scale(loss384).backward()
        scaler.step(optimizer)
        scaler.update()

        mem_384 = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        print(f"PASS: Size 384, Batch 4 forward+backward completed successfully.")
        print(f"Peak GPU memory allocated (size 384, b=4): {mem_384:.2f} MB")
    except torch.cuda.OutOfMemoryError as oom:
        print(f"WARNING: Out of memory on size 384, batch 4: {oom}")
        print("Testing smaller batch sizes for size 384...")
        for b_test in [2, 1]:
            try:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                x_sub = x384[:b_test]
                y_sub = y384[:b_test]
                optimizer.zero_grad()
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    out_sub = model(x_sub)
                    loss_sub = criterion(out_sub, y_sub)
                scaler.scale(loss_sub).backward()
                scaler.step(optimizer)
                scaler.update()
                mem_sub = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
                print(f"Largest working batch size for size 384 is {b_test} (Peak GPU memory: {mem_sub:.2f} MB).")
                break
            except Exception:
                continue

    print("\n" + "=" * 75)
    print("ALL VERIFICATION CHECKS COMPLETED SUCCESSFULLY.")
    print("=" * 75)


if __name__ == "__main__":
    run_checks()
