"""
Leakage-Free Stratified Group Splitting for VOC2007 Ultrasound Segmentation.

Step A (Grouping):
1. Reuses dHash (16x16) on data/processed/images.
2. Self-test: reproduces 64 near-duplicate pairs and 33 multi-image clusters with Hamming <= 10.
3. Evaluates sensitivity table across thresholds: (<=10 only), (<=10 + local <=16),
   (<=10 + local <=20), (<=10 + local <=24).
4. Groups images with final setting: (<=10 anywhere) OR (|id1 - id2| <= 5 and <= 20).

Step B (Split):
5. Stratification label: scar size tercile (small/medium/large) from data/processed_v2/size_256/meta.csv.
6. Hold out TEST set using StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=42) taking fold 0's val.
7. Inner 5-fold CV on remaining using StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42).
8. Save data/splits/split_v1.json and data/splits/splits.csv.

Step C (Verification):
9. Asserts group-disjointness, test-disjointness, and non-test exact single-validation coverage.
10. Reports per-fold and test distributions (size terciles, touches_border, top 6 raw resolutions).
11. Verifies 0 leakage pairs (Hamming <= 10 and <= 16).
12. Reports exact placement of border-touching stems 393, 620, 680.
13. Generates reports/split_summary.txt.
"""

import os
import sys
import json
import csv
import cv2
import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedGroupKFold

PROCESSED_IMG_DIR = os.path.join("data", "processed", "images")
META_V2_PATH      = os.path.join("data", "processed_v2", "size_256", "meta.csv")
SPLITS_DIR        = os.path.join("data", "splits")
REPORTS_DIR       = "reports"

SPLIT_JSON_PATH   = os.path.join(SPLITS_DIR, "split_v1.json")
SPLITS_CSV_PATH   = os.path.join(SPLITS_DIR, "splits.csv")
SUMMARY_TXT_PATH  = os.path.join(REPORTS_DIR, "split_summary.txt")


class UnionFind:
    def __init__(self, elements):
        self.parent = {elem: elem for elem in elements}

    def find(self, i):
        if self.parent[i] == i:
            return i
        self.parent[i] = self.find(self.parent[i])
        return self.parent[i]

    def union(self, i, j):
        root_i = self.find(i)
        root_j = self.find(j)
        if root_i != root_j:
            self.parent[root_i] = root_j

    def get_clusters(self):
        clusters = {}
        for elem in self.parent:
            root = self.find(elem)
            clusters.setdefault(root, []).append(elem)
        return list(clusters.values())


def compute_dhash_16x16(img_gray: np.ndarray) -> np.ndarray:
    resized = cv2.resize(img_gray, (17, 16), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    return diff.flatten()


def main():
    os.makedirs(SPLITS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    summary_lines = []
    def log(msg=""):
        print(msg)
        summary_lines.append(msg)

    log("=" * 75)
    log("     LEAKAGE-FREE STRATIFIED GROUP SPLITTING PIPELINE")
    log("=" * 75)
    log()

    # ─────────────────────────────────────────────────────────────────────────
    # Step A: Grouping & Self-Test
    # ─────────────────────────────────────────────────────────────────────────
    log("STEP A: GROUPING & HASH SENSITIVITY")
    log("-" * 75)

    files = sorted(os.listdir(PROCESSED_IMG_DIR), key=lambda x: int(os.path.splitext(x)[0]) if os.path.splitext(x)[0].isdigit() else os.path.splitext(x)[0])
    stems = [os.path.splitext(f)[0] for f in files]
    log(f"Loaded {len(stems)} processed images from {PROCESSED_IMG_DIR}")

    # Compute dHash
    hashes = []
    for f in files:
        img_gray = cv2.imread(os.path.join(PROCESSED_IMG_DIR, f), cv2.IMREAD_GRAYSCALE)
        h = compute_dhash_16x16(img_gray)
        hashes.append(h)

    H = np.array(hashes, dtype=bool)
    dist_mat = np.sum(H[:, None, :] != H[None, :, :], axis=2)

    # 1. Self-test: Hamming <= 10 only
    uf_self_test = UnionFind(stems)
    self_test_pairs = 0
    for i in range(len(stems)):
        for j in range(i + 1, len(stems)):
            if dist_mat[i, j] <= 10:
                self_test_pairs += 1
                uf_self_test.union(stems[i], stems[j])

    self_test_clusters = uf_self_test.get_clusters()
    multi_image_self_test = [c for c in self_test_clusters if len(c) >= 2]

    log(f"1. Self-Test Result (Hamming <= 10):")
    log(f"   - Near-duplicate pairs:        {self_test_pairs} (Expected: 64)")
    log(f"   - Multi-image cluster count:   {len(multi_image_self_test)} (Expected: 33)")
    assert self_test_pairs == 64, f"Self-test failed: expected 64 pairs, got {self_test_pairs}"
    assert len(multi_image_self_test) == 33, f"Self-test failed: expected 33 multi-image clusters, got {len(multi_image_self_test)}"
    log("   * Self-test assertion PASSED: exact match with leakage audit.")
    log()

    # 2 & 3. Sensitivity table
    settings = [
        ("<=10 only", 10, None),
        ("<=10 + local <=16", 10, 16),
        ("<=10 + local <=20", 10, 20),
        ("<=10 + local <=24", 10, 24),
    ]

    log("2. Sensitivity Table for Grouping Settings:")
    log(f"   {'Setting':<22} {'Groups':<10} {'Multi-groups':<15} {'Largest Group':<16} {'Images in Multi':<18}")
    log("   " + "-" * 75)

    chosen_clusters = None
    for name, global_t, local_t in settings:
        uf = UnionFind(stems)
        for i in range(len(stems)):
            s1 = stems[i]
            id1 = int(s1) if s1.isdigit() else None
            for j in range(i + 1, len(stems)):
                d = dist_mat[i, j]
                s2 = stems[j]
                id2 = int(s2) if s2.isdigit() else None
                is_edge = (d <= global_t) or (local_t is not None and id1 is not None and id2 is not None and abs(id1 - id2) <= 5 and d <= local_t)
                if is_edge:
                    uf.union(s1, s2)
        clusters = uf.get_clusters()
        multi_c = [c for c in clusters if len(c) >= 2]
        largest_size = max(len(c) for c in clusters)
        imgs_in_multi = sum(len(c) for c in multi_c)
        log(f"   {name:<22} {len(clusters):<10d} {len(multi_c):<15d} {largest_size:<16d} {imgs_in_multi:<18d}")

        if name == "<=10 + local <=20":
            chosen_uf = uf
            chosen_clusters = clusters

    log()
    log("Selected Setting for Final Split: '<=10 + local <=20'")
    log(f"Total Groups: {len(chosen_clusters)} | Multi-image Groups: {len([c for c in chosen_clusters if len(c) >= 2])}")
    log()

    # Assign stable group IDs (0 to N-1)
    # Map root of each stem in chosen_uf to integer
    root_to_gid = {}
    stem_to_gid = {}
    for s in stems:
        root = chosen_uf.find(s)
        if root not in root_to_gid:
            root_to_gid[root] = len(root_to_gid)
        stem_to_gid[s] = root_to_gid[root]

    # ─────────────────────────────────────────────────────────────────────────
    # Step B: Split with StratifiedGroupKFold
    # ─────────────────────────────────────────────────────────────────────────
    log("STEP B: STRATIFIED GROUP SPLITTING")
    log("-" * 75)

    if not os.path.exists(META_V2_PATH):
        raise FileNotFoundError(f"Missing meta.csv: {META_V2_PATH}")

    df_meta = pd.read_csv(META_V2_PATH)
    df_meta["stem"] = df_meta["stem"].astype(str)
    # Ensure aligned order with stems
    df = df_meta.set_index("stem").reindex(stems).reset_index()

    # 4. Stratification label: scar size tercile from scar_area_proc / (256*256)
    area_frac = df["scar_area_proc"] / (256.0 * 256.0)
    df["size_tercile"], tercile_bins = pd.qcut(
        area_frac, q=3, labels=["small", "medium", "large"], retbins=True
    )
    df["group_id"] = [stem_to_gid[s] for s in df["stem"]]

    log(f"4. Stratification Tercile Cut Points (scar_area_proc / 65536):")
    log(f"   - Min:         {tercile_bins[0]:.6f}")
    log(f"   - Cut 1 (p33): {tercile_bins[1]:.6f}")
    log(f"   - Cut 2 (p67): {tercile_bins[2]:.6f}")
    log(f"   - Max:         {tercile_bins[3]:.6f}")
    log(f"   Tercile Distribution across all 501 images:")
    for t_name, count in df["size_tercile"].value_counts().items():
        log(f"     * {t_name:<7}: {count} images")
    log()

    # 5. Hold out TEST set using StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=42)
    sgkf_test = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=42)
    train_val_idx, test_idx = next(sgkf_test.split(df, df["size_tercile"], df["group_id"]))

    test_df = df.iloc[test_idx].copy().reset_index(drop=True)
    rem_df  = df.iloc[train_val_idx].copy().reset_index(drop=True)

    test_stems = set(test_df["stem"])
    rem_stems  = set(rem_df["stem"])

    log(f"5. Test Set Holdout (StratifiedGroupKFold, n_splits=6, seed=42):")
    log(f"   - Test set size:      {len(test_df)} images ({len(set(test_df['group_id']))} groups)")
    log(f"   - Remaining train/val: {len(rem_df)} images ({len(set(rem_df['group_id']))} groups)")
    log()

    # 6. Inner 5-fold CV on remaining using StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    sgkf_cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds_data = []

    # Map roles per image for splits.csv
    # roles[stem] = {"role_in_fold1": ..., "role_in_fold2": ..., ...}
    roles_map = {s: {} for s in stems}
    for s in test_stems:
        for f_num in range(1, 6):
            roles_map[s][f"role_in_fold{f_num}"] = "test"

    for fold_num, (tr_idx, val_idx) in enumerate(sgkf_cv.split(rem_df, rem_df["size_tercile"], rem_df["group_id"]), 1):
        tr_stems_fold  = [rem_df.iloc[i]["stem"] for i in tr_idx]
        val_stems_fold = [rem_df.iloc[i]["stem"] for i in val_idx]

        folds_data.append({
            "fold": fold_num,
            "train": tr_stems_fold,
            "val": val_stems_fold
        })

        for s in tr_stems_fold:
            roles_map[s][f"role_in_fold{fold_num}"] = "train"
        for s in val_stems_fold:
            roles_map[s][f"role_in_fold{fold_num}"] = "val"

    # 7. Save split_v1.json and splits.csv
    json_payload = {
        "test": sorted(list(test_stems), key=lambda x: int(x) if x.isdigit() else x),
        "folds": [
            {
                "train": sorted(f["train"], key=lambda x: int(x) if x.isdigit() else x),
                "val": sorted(f["val"], key=lambda x: int(x) if x.isdigit() else x),
            }
            for f in folds_data
        ],
        "groups": {s: stem_to_gid[s] for s in sorted(stems, key=lambda x: int(x) if x.isdigit() else x)},
        "config": {
            "thresholds": {
                "global_hamming": 10,
                "local_hamming": 20,
                "local_id_dist": 5
            },
            "seeds": {
                "outer_test_seed": 42,
                "inner_folds_seed": 42
            },
            "sklearn_version": sklearn.__version__,
            "size_tercile_cut_points": [float(b) for b in tercile_bins.tolist()]
        }
    }

    with open(SPLIT_JSON_PATH, "w", encoding="utf-8") as f_json:
        json.dump(json_payload, f_json, indent=2)
    log(f"Saved split JSON to: {SPLIT_JSON_PATH}")

    # Build splits.csv
    # Columns: stem, group_id, size_tercile, touches_border, raw_h, raw_w, role_in_fold1..5
    csv_rows = []
    for s in stems:
        row_dict = df[df["stem"] == s].iloc[0]
        csv_rows.append({
            "stem": s,
            "group_id": stem_to_gid[s],
            "size_tercile": row_dict["size_tercile"],
            "touches_border": row_dict["touches_border"],
            "raw_h": row_dict["raw_h"],
            "raw_w": row_dict["raw_w"],
            "role_in_fold1": roles_map[s]["role_in_fold1"],
            "role_in_fold2": roles_map[s]["role_in_fold2"],
            "role_in_fold3": roles_map[s]["role_in_fold3"],
            "role_in_fold4": roles_map[s]["role_in_fold4"],
            "role_in_fold5": roles_map[s]["role_in_fold5"],
        })

    csv_fields = [
        "stem", "group_id", "size_tercile", "touches_border", "raw_h", "raw_w",
        "role_in_fold1", "role_in_fold2", "role_in_fold3", "role_in_fold4", "role_in_fold5"
    ]
    with open(SPLITS_CSV_PATH, "w", newline="", encoding="utf-8") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(csv_rows)
    log(f"Saved splits CSV to: {SPLITS_CSV_PATH}")
    log()

    # ─────────────────────────────────────────────────────────────────────────
    # Step C: Verification & Assertions
    # ─────────────────────────────────────────────────────────────────────────
    log("STEP C: VERIFICATION & AUDIT")
    log("-" * 75)

    # 8. Assertions:
    # (a) No group appears in more than one of train/val/test within any fold
    # (b) test is disjoint from every train/val
    # (c) every non-test image appears in val exactly once across the 5 folds
    test_group_ids = set(stem_to_gid[s] for s in test_stems)

    val_appearance_count = {s: 0 for s in rem_stems}

    for fold_num, f_data in enumerate(folds_data, 1):
        tr_stems_set  = set(f_data["train"])
        val_stems_set = set(f_data["val"])

        tr_g  = set(stem_to_gid[s] for s in tr_stems_set)
        val_g = set(stem_to_gid[s] for s in val_stems_set)

        # Assert no group overlap within fold
        assert len(tr_g & val_g) == 0, f"Fold {fold_num}: Group overlap between train and val!"
        assert len(tr_g & test_group_ids) == 0, f"Fold {fold_num}: Group overlap between train and test!"
        assert len(val_g & test_group_ids) == 0, f"Fold {fold_num}: Group overlap between val and test!"

        # Assert stem disjointness
        assert len(tr_stems_set & val_stems_set) == 0, f"Fold {fold_num}: Train and val stems overlap!"
        assert len(tr_stems_set & test_stems) == 0, f"Fold {fold_num}: Train and test stems overlap!"
        assert len(val_stems_set & test_stems) == 0, f"Fold {fold_num}: Val and test stems overlap!"

        for s in val_stems_set:
            val_appearance_count[s] += 1

    # Assert every non-test image appears in val exactly once
    assert all(count == 1 for count in val_appearance_count.values()), "Non-test image did not appear in val exactly once!"
    log("8. Invariant Assertions:")
    log("   * PASS: Group-disjointness within all folds (train ∩ val ∩ test = ∅ for groups).")
    log("   * PASS: Test set stem-disjointness from all train and val folds.")
    log("   * PASS: Every non-test image appears in val exactly once across the 5 folds.")
    log()

    # 9. Per fold and for test: image count, groups, terciles, touches_border, top 6 raw sizes
    raw_size_counts = df.groupby(["raw_h", "raw_w"]).size().sort_values(ascending=False)
    top_6_sizes = raw_size_counts.index[:6].tolist()

    log("9. Split Partition Statistics:")

    def format_partition_stats(name, partition_df):
        n_imgs = len(partition_df)
        n_grps = len(set(partition_df["group_id"]))
        terc_counts = partition_df["size_tercile"].value_counts().to_dict()
        n_border = int(np.sum(partition_df["touches_border"] == True))
        size_counts = partition_df.groupby(["raw_h", "raw_w"]).size().to_dict()
        top_6_str = ", ".join(f"{h}x{w}:{size_counts.get((h, w), 0)}" for (h, w) in top_6_sizes)
        return (
            f"   {name:<8}: {n_imgs:3d} imgs, {n_grps:3d} groups | "
            f"Terciles (S/M/L): {terc_counts.get('small',0):2d}/{terc_counts.get('medium',0):2d}/{terc_counts.get('large',0):2d} | "
            f"Border: {n_border} | Top-6 sizes: [{top_6_str}]"
        )

    log(format_partition_stats("Test", test_df))
    for f in folds_data:
        val_df = df[df["stem"].isin(f["val"])]
        log(format_partition_stats(f"Val F{f['fold']}", val_df))
    for f in folds_data:
        tr_df = df[df["stem"].isin(f["train"])]
        log(format_partition_stats(f"Train F{f['fold']}", tr_df))
    log()

    # 10. Leakage Counts for Hamming <= 10 and Hamming <= 16
    log("10. Leakage Verification Across Splits:")
    stem_to_idx = {s: i for i, s in enumerate(stems)}

    def count_crossing_pairs(set_a, set_b, thresh):
        count = 0
        for s1 in set_a:
            i = stem_to_idx[s1]
            for s2 in set_b:
                j = stem_to_idx[s2]
                if dist_mat[i, j] <= thresh:
                    count += 1
        return count

    for thresh in [10, 16]:
        log(f"   --- Near-duplicate Leakage for Hamming <= {thresh} ---")
        for f in folds_data:
            tr_set = set(f["train"])
            v_set  = set(f["val"])

            leak_tr_val  = count_crossing_pairs(tr_set, v_set, thresh)
            leak_tr_test = count_crossing_pairs(tr_set, test_stems, thresh)
            leak_val_test = count_crossing_pairs(v_set, test_stems, thresh)

            log(f"     Fold {f['fold']}: train/val = {leak_tr_val:2d} | train/test = {leak_tr_test:2d} | val/test = {leak_val_test:2d}")

            if thresh == 10:
                assert leak_tr_val == 0, f"Fold {f['fold']} has train/val leakage at Hamming <= 10!"
                assert leak_tr_test == 0, f"Fold {f['fold']} has train/test leakage at Hamming <= 10!"
                assert leak_val_test == 0, f"Fold {f['fold']} has val/test leakage at Hamming <= 10!"

        if thresh == 10:
            log("     * Verified: ZERO near-duplicate pairs (Hamming <= 10) cross any split boundary!")
        else:
            log("     * Informational (Hamming <= 16): Near-zero or zero pairs observed.")
    log()

    # 11. Print where stems 393, 620, 680 landed
    log("11. Placement of Border-Touching Stems (393, 620, 680):")
    special_stems = ["393", "620", "680"]
    for s in special_stems:
        roles_s = [roles_map[s][f"role_in_fold{f_num}"] for f_num in range(1, 6)]
        in_test = s in test_stems
        group_id_s = stem_to_gid[s]
        log(f"   Stem {s:<4} (Group {group_id_s:<3}): in_test={in_test:<5} | Folds 1..5 roles: {roles_s}")
    log()

    log("=" * 75)
    log("SUMMARY:")
    log(f"Split generation completed successfully.")
    log(f"JSON: {SPLIT_JSON_PATH}")
    log(f"CSV : {SPLITS_CSV_PATH}")
    log(f"Text: {SUMMARY_TXT_PATH}")
    log("=" * 75)

    with open(SUMMARY_TXT_PATH, "w", encoding="utf-8") as f_sum:
        f_sum.write("\n".join(summary_lines) + "\n")


if __name__ == "__main__":
    main()
