"""
CSDDataset: PyTorch Dataset for Ultrasound Scar Segmentation with Albumentations.

Features:
- Configurable roles ("train", "val", "test") and 5-fold CV using data/splits/split_v1.json.
- Supports variable letterbox sizes (256, 384, etc.) from data/processed_v2/.
- Training augmentations: Affine (scale 0.9-1.1, shift 5%, rotate 10 deg, border 0),
  RandomBrightnessContrast, RandomGamma, GaussNoise, and optional HorizontalFlip.
- Zero random cropping; validation/test use ImageNet normalization only.
- Returns comprehensive batch dict including image, mask, and original spatial metadata.
"""

import os
import json
import csv
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
import albumentations as A


class CSDDataset(Dataset):
    """
    Ultrasound Scar Segmentation Dataset.

    Parameters
    ----------
    split_json : str
        Path to split JSON (data/splits/split_v1.json).
    role : str
        One of 'train', 'val', or 'test'.
    fold : int
        Cross-validation fold (1 to 5). Ignored if role == 'test'.
    size : int
        Letterbox image resolution (e.g. 256 or 384).
    augment : bool
        Whether to apply spatial and photometric data augmentations (train only).
    hflip_p : float
        Probability of horizontal flip (default 0.0).
    """

    def __init__(self,
                 split_json: str = "data/splits/split_v1.json",
                 role: str = "train",
                 fold: int = 1,
                 size: int = 256,
                 augment: bool = False,
                 hflip_p: float = 0.0):
        super().__init__()

        if role not in {"train", "val", "test"}:
            raise ValueError(f"Invalid role '{role}'. Must be 'train', 'val', or 'test'.")

        self.role = role
        self.fold = fold
        self.size = size
        self.augment = augment and (role == "train")
        self.hflip_p = hflip_p

        # Directory paths
        self.img_dir  = os.path.join("data", "processed_v2", f"size_{size}", "images")
        self.mask_dir = os.path.join("data", "processed_v2", f"size_{size}", "masks")
        self.meta_csv = os.path.join("data", "processed_v2", f"size_{size}", "meta.csv")

        if not os.path.exists(split_json):
            raise FileNotFoundError(f"Split file missing: {split_json}")
        if not os.path.exists(self.meta_csv):
            raise FileNotFoundError(f"Meta file missing: {self.meta_csv}")

        # Load split definitions
        with open(split_json, "r", encoding="utf-8") as f:
            split_data = json.load(f)

        if role == "test":
            self.stems = split_data["test"]
        else:
            if fold < 1 or fold > len(split_data["folds"]):
                raise ValueError(f"Fold {fold} out of range (1..{len(split_data['folds'])}).")
            fold_info = split_data["folds"][fold - 1]
            self.stems = fold_info[role]

        # Load metadata lookup
        self.meta = {}
        with open(self.meta_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                s = row["stem"]
                self.meta[s] = {
                    "raw_h": int(row["raw_h"]),
                    "raw_w": int(row["raw_w"]),
                    "scale": float(row["scale"]),
                    "new_h": int(row["new_h"]),
                    "new_w": int(row["new_w"]),
                    "pad_top": int(row["pad_top"]),
                    "pad_left": int(row["pad_left"]),
                    "touches_border": (row["touches_border"] in [True, "True", "true", 1, "1"]),
                }

        # Build transform pipeline
        self.transform = self._build_transforms()

    def _build_transforms(self) -> A.Compose:
        """Construct Albumentations pipeline."""
        transforms_list = []

        if self.augment:
            # 1. Affine / ShiftScaleRotate with shift <= 5%, scale 0.9-1.1, rotation <= 10 deg, border CONSTANT 0 (p=0.7)
            transforms_list.append(
                A.Affine(
                    scale=(0.9, 1.1),
                    translate_percent=(-0.05, 0.05),
                    rotate=(-10, 10),
                    border_mode=cv2.BORDER_CONSTANT,
                    fill=0,
                    fill_mask=0,
                    p=0.7
                )
            )

            # 2. RandomBrightnessContrast (limit 0.2, p=0.5)
            transforms_list.append(
                A.RandomBrightnessContrast(
                    brightness_limit=0.2,
                    contrast_limit=0.2,
                    p=0.5
                )
            )

            # 3. RandomGamma (80-120, p=0.3)
            transforms_list.append(
                A.RandomGamma(
                    gamma_limit=(80, 120),
                    p=0.3
                )
            )

            # 4. Gaussian noise (p=0.3)
            transforms_list.append(
                A.GaussNoise(p=0.3)
            )

            # 5. Horizontal flip only if hflip_p > 0
            if self.hflip_p > 0.0:
                transforms_list.append(
                    A.HorizontalFlip(p=self.hflip_p)
                )

        # Normalization with ImageNet mean/std
        transforms_list.append(
            A.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225)
            )
        )

        return A.Compose(transforms_list)

    def __len__(self) -> int:
        return len(self.stems)

    def __getitem__(self, idx: int) -> dict:
        stem = self.stems[idx]
        img_path = os.path.join(self.img_dir, f"{stem}.png")
        mask_path = os.path.join(self.mask_dir, f"{stem}.png")

        # Load image (BGR -> RGB)
        img_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise FileNotFoundError(f"Failed to load image: {img_path}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        # Load mask (single-channel uint8, values {0, 1})
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Failed to load mask: {mask_path}")

        # Apply Albumentations
        transformed = self.transform(image=img_rgb, mask=mask)
        trans_img = transformed["image"]
        trans_mask = transformed["mask"]

        # Ensure mask remains strictly binary {0, 1}
        if trans_mask.dtype != np.uint8:
            trans_mask = (trans_mask >= 0.5).astype(np.uint8)

        # Convert to PyTorch float32 tensors: (3, S, S) and (1, S, S)
        image_tensor = torch.from_numpy(trans_img.transpose(2, 0, 1)).float()
        mask_tensor = torch.from_numpy(trans_mask[np.newaxis, :, :]).float()

        # Metadata
        m = self.meta[stem]

        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "stem": stem,
            "raw_h": m["raw_h"],
            "raw_w": m["raw_w"],
            "scale": m["scale"],
            "pad_top": m["pad_top"],
            "pad_left": m["pad_left"],
            "touches_border": m["touches_border"],
            "new_h": m["new_h"],
            "new_w": m["new_w"],
        }
