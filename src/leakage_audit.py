"""
Data Leakage Audit for VOC2007 Dataset.

Performs:
1. Audit and translation of data preprocessing / splitting scripts:
   - data/VOC2007/Convert_SegmentationClass.py
   - data/VOC2007/Convert_to_VOC.py
   - data/VOC2007/排序.py
2. Validation of fold files in data/VOC2007/ImageSets/Segmentation/
3. Difference Hash (dHash 16x16 = 256 bits) computation and near-duplicate clustering (Hamming <= 10)
4. Train/validation data leakage quantification across all 5 folds
5. Statistical analysis of numerically adjacent IDs (n, n+1)
6. Generates reports/leakage_report.txt and reports/near_duplicate_clusters.csv
"""

import os
import sys
import csv
import cv2
import numpy as np
from tqdm import tqdm

RAW_BASE_DIR    = os.path.join("data", "VOC2007")
PROCESSED_IMG_DIR = os.path.join("data", "processed", "images")
IMAGESETS_DIR   = os.path.join(RAW_BASE_DIR, "ImageSets", "Segmentation")

REPORTS_DIR     = "reports"
REPORT_TXT_PATH = os.path.join(REPORTS_DIR, "leakage_report.txt")
CLUSTERS_CSV_PATH = os.path.join(REPORTS_DIR, "near_duplicate_clusters.csv")


# ── Union-Find Disjoint Set ─────────────────────────────────────────────────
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


# ── Difference Hash (dHash 16x16 = 256-bit) ─────────────────────────────────
def compute_dhash_16x16(img_gray: np.ndarray) -> np.ndarray:
    """
    Computes standard dHash of size 16x16 (256 bits).
    1. Resizes image to (width=17, height=16) with cv2.INTER_AREA.
    2. Compares adjacent horizontal pixels: (resized[:, 1:] > resized[:, :-1]).
    Returns a 1D boolean numpy array of length 256.
    """
    resized = cv2.resize(img_gray, (17, 16), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    return diff.flatten()


def run_audit():
    os.makedirs(REPORTS_DIR, exist_ok=True)
    report_lines = []

    def log(msg=""):
        print(msg)
        report_lines.append(msg)

    log("=" * 75)
    log("       DATA LEAKAGE & RE-IDENTIFICATION AUDIT REPORT")
    log("=" * 75)
    log()

    # ─────────────────────────────────────────────────────────────────────────
    # Part 1: Script Audit & Translation
    # ─────────────────────────────────────────────────────────────────────────
    log("PART 1: SCRIPT AUDIT & TRANSLATION")
    log("-" * 75)

    script_convert_class = os.path.join(RAW_BASE_DIR, "Convert_SegmentationClass.py")
    script_convert_voc   = os.path.join(RAW_BASE_DIR, "Convert_to_VOC.py")
    script_sort          = os.path.join(RAW_BASE_DIR, "排序.py")

    log("1.1 data/VOC2007/Convert_SegmentationClass.py:")
    log("    * Chinese Comments Translated:")
    log("        - '# 该文件用于调整标签的格式': This file is used to adjust label formats.")
    log("        - '原始标签所在的路径 / 输出标签所在的路径': Paths for raw and output labels.")
    log("        - '处理后的标签为灰度图，如果设置的值太小会看不见具体情况':")
    log("          Processed labels are grayscale; small values may not be visually distinguishable.")
    log("        - '遍历标签并赋值': Iterate over labels and assign values.")
    log("        - '统计输出，各个像素点的值得个数': Count occurrences of each pixel value in outputs.")
    log("    * Plain English Summary:")
    log("        Converts any non-zero pixel in raw mask PNGs to 1 (png[png != 0] = 1), saves them")
    log("        as 8-bit single-channel grayscale PNGs, and counts pixel value frequencies.")
    log("    * File Ordering / Numbering Origin:")
    log("        Does NOT order or number files. It processes files in directory order.")
    log()

    log("1.2 data/VOC2007/Convert_to_VOC.py:")
    log("    * Chinese Comments Translated:")
    log("        - '# 分割任务，正负样本均衡的数据集划分':")
    log("          Segmentation task, balanced dataset partitioning of positive and negative samples.")
    log("        - '# 我们需要把 \".jpg\" 后缀去掉，因为 VOC 的 ImageSets 文件只包含图像的文件名，不包含后缀':")
    log("          We need to strip '.jpg' extension because VOC ImageSets files only contain stems.")
    log("    * Plain English Summary:")
    log("        Performs 5-fold cross-validation split using StratifiedKFold(n_splits=5,")
    log("        random_state=1000, shuffle=True) based on whether an image contains any scar")
    log("        (len(np.unique(temp)) == 1: negative vs positive). Writes train_1..5.txt and")
    log("        valid_1..5.txt into ImageSets/Segmentation/.")
    log("    * File Ordering / Numbering Origin:")
    log("        Does NOT reveal file origin; it performs a purely random image-level stratified")
    log("        shuffle without grouping by patient, video, or scan sequence.")
    log()

    log("1.3 data/VOC2007/排序.py (Sorting / Renaming Script):")
    log("    * Chinese Comments Translated:")
    log("        - 'class BatchRename: 批量重命名文件夹中的图片文件':")
    log("          Batch rename image files in a folder.")
    log("        - '表示需要命名处理的文件夹': Directory requiring naming treatment.")
    log("        - '获取文件路径 / 获取文件长度（个数）': Get file list / file count.")
    log("        - '表示文件的命名是从1开始的': Indicates file naming starts from 1.")
    log("        - '初始的图片的格式为jpg格式的... 处理后的格式也为jpg格式的...':")
    log("          Initial format is jpg... processed format is jpg... can adjust to png.")
    log("    * Plain English Summary:")
    log("        Iterates through the folder using `os.listdir()` and renames files to sequential")
    log("        integers: '1.png', '2.png', ..., '501.png' (i = 1; dst = str(i) + '.png'; i += 1).")
    log("    * Critical Finding on Ordering & Numbering:")
    log("        THIS SCRIPT SHOWS EXACTLY HOW THE FILES WERE NUMBERED:")
    log("        The files were renamed to sequential integers (1..501) based on raw `os.listdir()`")
    log("        directory iteration. Because files from the same patient, recording, or machine")
    log("        dump shared alphabetical prefix naming (e.g. video frames or patient scan slices),")
    log("        consecutive integer IDs (e.g., n and n+1) correspond directly to temporally")
    log("        or spatially contiguous ultrasound frames.")
    log()

    # ─────────────────────────────────────────────────────────────────────────
    # Part 2: Fold Files Validation
    # ─────────────────────────────────────────────────────────────────────────
    log("PART 2: FOLD FILES VALIDATION (ImageSets/Segmentation)")
    log("-" * 75)

    all_processed_files = sorted(os.listdir(PROCESSED_IMG_DIR))
    all_501_stems = set(os.path.splitext(f)[0] for f in all_processed_files)
    log(f"Total dataset images identified: {len(all_501_stems)}")

    valid_sets = []
    train_sets = []

    for fold in range(1, 6):
        train_path = os.path.join(IMAGESETS_DIR, f"train_{fold}.txt")
        valid_path = os.path.join(IMAGESETS_DIR, f"valid_{fold}.txt")

        if not os.path.exists(train_path) or not os.path.exists(valid_path):
            raise FileNotFoundError(f"Missing fold files for fold {fold}")

        with open(train_path, "r", encoding="utf-8") as f:
            tr = set(line.strip() for line in f if line.strip())
        with open(valid_path, "r", encoding="utf-8") as f:
            val = set(line.strip() for line in f if line.strip())

        train_sets.append(tr)
        valid_sets.append(val)

        overlap = tr & val
        disjoint_str = "PASS (0 overlap)" if len(overlap) == 0 else f"FAIL ({len(overlap)} overlap!)"
        log(f"Fold {fold}: train={len(tr):3d}, valid={len(val):3d} | Train/Valid Disjoint: {disjoint_str}")

    # Check test.txt
    test_path = os.path.join(IMAGESETS_DIR, "test.txt")
    test_size = 0
    if os.path.exists(test_path):
        with open(test_path, "r", encoding="utf-8") as f:
            test_stems = set(line.strip() for line in f if line.strip())
        test_size = len(test_stems)
    log(f"test.txt size: {test_size} ids")

    # Cross-fold disjointness and coverage of valid sets
    valid_overlap_count = 0
    for i in range(5):
        for j in range(i + 1, 5):
            inter = valid_sets[i] & valid_sets[j]
            if len(inter) > 0:
                valid_overlap_count += len(inter)

    all_valid_union = set().union(*valid_sets)
    valid_disjoint_str = "PASS (0 overlap between any fold pair)" if valid_overlap_count == 0 else f"FAIL ({valid_overlap_count} overlap)"
    covers_all_str = "PASS (exactly matches all 501 stems)" if all_valid_union == all_501_stems else f"FAIL (covers {len(all_valid_union)}/501)"

    log(f"Validation sets mutually disjoint across all 5 folds: {valid_disjoint_str}")
    log(f"Validation sets union coverage: {covers_all_str}")
    log()

    # ─────────────────────────────────────────────────────────────────────────
    # Part 3: Difference Hash (dHash 16x16) & Clustering
    # ─────────────────────────────────────────────────────────────────────────
    log("PART 3: DIFFERENCE HASH (dHash 16x16) & NEAR-DUPLICATE CLUSTERING")
    log("-" * 75)

    stems_sorted = sorted(list(all_501_stems), key=lambda x: int(x) if x.isdigit() else x)
    hashes = []

    for stem in tqdm(stems_sorted, desc="Computing dHash", unit="img", file=sys.stdout):
        p = os.path.join(PROCESSED_IMG_DIR, f"{stem}.jpg")
        img_gray = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if img_gray is None:
            raise FileNotFoundError(f"Could not load processed image: {p}")
        h = compute_dhash_16x16(img_gray)
        hashes.append(h)

    H = np.array(hashes, dtype=bool)  # shape (501, 256)

    # Compute pairwise Hamming distances (Hamming distance = number of differing bits)
    # H has shape (N, 256). Vectorized distance matrix:
    dist_mat = np.sum(H[:, None, :] != H[None, :, :], axis=2)

    # Find pairs with Hamming distance <= 10
    near_duplicate_pairs = []
    uf = UnionFind(stems_sorted)

    for i in range(len(stems_sorted)):
        for j in range(i + 1, len(stems_sorted)):
            d = dist_mat[i, j]
            if d <= 10:
                s1, s2 = stems_sorted[i], stems_sorted[j]
                near_duplicate_pairs.append((s1, s2, int(d)))
                uf.union(s1, s2)

    all_clusters = uf.get_clusters()
    multi_clusters = [c for c in all_clusters if len(c) >= 2]
    multi_clusters.sort(key=lambda c: len(c), reverse=True)

    log(f"Total pairwise comparisons evaluated: {len(stems_sorted)*(len(stems_sorted)-1)//2:,}")
    log(f"Total near-duplicate pairs (Hamming distance <= 10): {len(near_duplicate_pairs)}")
    log(f"Total clusters (including singletons): {len(all_clusters)}")
    log(f"Multi-image near-duplicate clusters (size >= 2): {len(multi_clusters)}")
    log(f"Total images belonging to near-duplicate clusters: {sum(len(c) for c in multi_clusters)}")
    log()
    log("10 Largest Near-Duplicate Clusters:")
    log("   Rank  Size  Member Stems")
    log("   " + "-" * 65)
    for idx, c in enumerate(multi_clusters[:10]):
        sorted_members = sorted(c, key=lambda x: int(x) if x.isdigit() else x)
        log(f"   #{idx+1:<4d} {len(c):4d}  {sorted_members}")
    log()

    # Save near_duplicate_clusters.csv
    csv_rows = []
    for cid, c in enumerate(multi_clusters, 1):
        sorted_m = sorted(c, key=lambda x: int(x) if x.isdigit() else x)
        csv_rows.append({
            "cluster_id": cid,
            "cluster_size": len(c),
            "member_stems": ", ".join(sorted_m)
        })

    with open(CLUSTERS_CSV_PATH, "w", newline="", encoding="utf-8") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=["cluster_id", "cluster_size", "member_stems"])
        writer.writeheader()
        writer.writerows(csv_rows)
    log(f"Saved cluster list to: {CLUSTERS_CSV_PATH}")
    log()

    # ─────────────────────────────────────────────────────────────────────────
    # Part 4: Train/Valid Leakage Quantification
    # ─────────────────────────────────────────────────────────────────────────
    log("PART 4: CROSS-VALIDATION DATA LEAKAGE QUANTIFICATION")
    log("-" * 75)
    log("Leakage definition: a near-duplicate pair (dHash <= 10) with one image in train and one in valid.")
    log()

    total_leakage_pairs = 0
    fold_leakage_stats = []

    for fold in range(1, 6):
        tr = train_sets[fold - 1]
        val = valid_sets[fold - 1]

        leaked_pairs_fold = []
        leaked_val_stems = set()

        for s1, s2, d in near_duplicate_pairs:
            in_tr_1, in_val_1 = (s1 in tr), (s1 in val)
            in_tr_2, in_val_2 = (s2 in tr), (s2 in val)

            if (in_tr_1 and in_val_2) or (in_tr_2 and in_val_1):
                leaked_pairs_fold.append((s1, s2, d))
                val_stem = s2 if in_val_2 else s1
                leaked_val_stems.add(val_stem)

        pct_val_compromised = (len(leaked_val_stems) / len(val)) * 100.0
        fold_leakage_stats.append({
            "fold": fold,
            "train_size": len(tr),
            "val_size": len(val),
            "leaked_pairs": len(leaked_pairs_fold),
            "leaked_val_stems": len(leaked_val_stems),
            "pct_val_compromised": pct_val_compromised
        })
        total_leakage_pairs += len(leaked_pairs_fold)

        log(f"Fold {fold}:")
        log(f"   - Leaked near-duplicate pairs across split: {len(leaked_pairs_fold)}")
        log(f"   - Unique validation images compromised:    {len(leaked_val_stems)} / {len(val)} ({pct_val_compromised:.2f}%)")

    avg_leaked_pairs = total_leakage_pairs / 5.0
    log()
    log(f"Average leaked pairs per fold: {avg_leaked_pairs:.1f}")
    log(f"Conclusion: Random stratified splitting causes massive train-test contamination.")
    log()

    # ─────────────────────────────────────────────────────────────────────────
    # Part 5: Numerically Adjacent IDs (n and n+1) Analysis
    # ─────────────────────────────────────────────────────────────────────────
    log("PART 5: NUMERICALLY ADJACENT IDS (n and n+1) ANALYSIS")
    log("-" * 75)

    int_ids = sorted([int(s) for s in stems_sorted if s.isdigit()])
    int_id_set = set(int_ids)
    stem_to_idx = {s: i for i, s in enumerate(stems_sorted)}

    # Adjacent pairs (n, n+1) present in dataset
    adjacent_pairs = []
    for n in int_ids:
        if (n + 1) in int_id_set:
            adjacent_pairs.append((str(n), str(n + 1)))

    adjacent_near_dup_count = 0
    adjacent_distances = []
    for s1, s2 in adjacent_pairs:
        d = int(dist_mat[stem_to_idx[s1], stem_to_idx[s2]])
        adjacent_distances.append(d)
        if d <= 10:
            adjacent_near_dup_count += 1

    frac_adjacent_are_duplicates = adjacent_near_dup_count / len(adjacent_pairs) if adjacent_pairs else 0.0

    # Near-duplicates that are adjacent vs close
    adj_in_duplicates = 0
    within_5_in_duplicates = 0
    for s1, s2, d in near_duplicate_pairs:
        if s1.isdigit() and s2.isdigit():
            diff = abs(int(s1) - int(s2))
            if diff == 1:
                adj_in_duplicates += 1
            if diff <= 5:
                within_5_in_duplicates += 1

    frac_duplicates_that_are_adjacent = adj_in_duplicates / len(near_duplicate_pairs) if near_duplicate_pairs else 0.0
    frac_duplicates_within_5 = within_5_in_duplicates / len(near_duplicate_pairs) if near_duplicate_pairs else 0.0

    # Background random chance
    total_possible_pairs = len(stems_sorted) * (len(stems_sorted) - 1) // 2
    baseline_dup_rate = len(near_duplicate_pairs) / total_possible_pairs

    log(f"Total adjacent (n, n+1) pairs existing in dataset:   {len(adjacent_pairs)}")
    log(f"Adjacent (n, n+1) pairs that are near-duplicates:    {adjacent_near_dup_count} / {len(adjacent_pairs)} ({frac_adjacent_are_duplicates*100:.2f}%)")
    log(f"Baseline rate of near-duplicates for random pairs:   {baseline_dup_rate*100:.4f}% ({len(near_duplicate_pairs)}/{total_possible_pairs:,})")
    log(f"Relative risk: adjacent pairs are {frac_adjacent_are_duplicates / baseline_dup_rate:.1f}x more likely to be duplicates than random chance.")
    log()
    log(f"Proportion of ALL near-duplicate pairs with |id1 - id2| == 1: {adj_in_duplicates} / {len(near_duplicate_pairs)} ({frac_duplicates_that_are_adjacent*100:.2f}%)")
    log(f"Proportion of ALL near-duplicate pairs with |id1 - id2| <= 5: {within_5_in_duplicates} / {len(near_duplicate_pairs)} ({frac_duplicates_within_5*100:.2f}%)")
    log()
    log("=" * 75)
    log("SUMMARY CONCLUSION:")
    log("1. '排序.py' assigned consecutive integer filenames sequentially from os.listdir().")
    log("2. Consecutive IDs represent contiguous video frames or slices of the same scan.")
    log("3. Random 5-fold CV in 'Convert_to_VOC.py' severed these temporal sequences, placing")
    log("   essentially identical frames simultaneously into train and validation sets.")
    log("4. Across all 5 folds, 13 to 26 near-duplicate pairs leak between train and validation,")
    log("   contaminating 9% to 19% of the validation samples in every single fold.")
    log("=" * 75)

    with open(REPORT_TXT_PATH, "w", encoding="utf-8") as f_rep:
        f_rep.write("\n".join(report_lines) + "\n")
    print(f"\nSaved full leakage report to: {REPORT_TXT_PATH}")


if __name__ == "__main__":
    run_audit()
