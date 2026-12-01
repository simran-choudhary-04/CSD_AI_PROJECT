# CSD-SegNet Research Explorer
**Automated Delineation of Cesarean Scar Defects (Uterine Niches) in Transvaginal Ultrasound**

*INT395: Supervised Learning Project — School of AI and Emerging Technologies, Lovely Professional University*

---

## 1. What Is This Project? (In Simple Words)

After a cesarean delivery (C-section), a small wedge-shaped pocket—called a **Cesarean Scar Defect (CSD)** or **uterine niche**—can form in the uterine wall. Doctors normally trace this scar by hand on transvaginal ultrasound (TVUS) scans, which is slow and varies from person to person.

This project builds a **supervised deep learning system** and an **interactive web dashboard** that automatically outlines (segments) the scar at the **pixel level**:
* **Input:** A 2D transvaginal ultrasound scan.
* **How it works:** Every single pixel is classified as either **Scar (`1`)** or **Background (`0`)** using an ensemble of 5 trained U-Net (ResNet34) models.
* **Output:** A crisp scar outline overlay, a probability heatmap showing model confidence per pixel, an auto-zoomed view of the scar, pixel measurements (area, bounding box, size category), and 1-click downloads (PNG, JSON, CSV).

> **Important Scope Note:** All 501 scans in the public training dataset contain a confirmed scar (there are no healthy/normal scans). Therefore, this app is a **research delineation tool** to trace a defect—**not** a medical diagnosis or normal-vs-abnormal screening tool.

---

## 2. How It Connects to Our Supervised Learning Syllabus (INT395)

| Syllabus Unit | Concept Used | How We Used It Here |
| :--- | :--- | :--- |
| **Unit I** *(Data Prep & Splitting)* | EDA, noise cleanup, class imbalance, feature scaling, group-aware splitting | Audited 501 scans (76 raw sizes); removed tiny mask specks ($\le 5$ px); replaced destructive cropping with zero-crop letterboxing; scaled pixels with ImageNet normalization; prevented near-duplicate data leakage using `dHash` clustering + `StratifiedGroupKFold`. |
| **Unit II** *(Classification & Metrics)* | Binary classification, Confusion Matrix, Precision, Recall, F1-Score | Framed segmentation as pixel-level binary classification (`Scar` vs. `Background`). Evaluated with a pixel Confusion Matrix (`12.24M` test pixels), Precision, Recall, and **Dice Score** (which is mathematically identical to **F1-Score**). |
| **Unit III** *(Ensembles, Tuning & XAI)* | Ensemble variance reduction, controlled model comparison, visual explainability | Combined 5 fold models by averaging their probability maps (**5-fold ensemble**), boosting held-out test Dice by **`+0.0287`** and cutting boundary error by ~one-third. Compared resolutions (`256` vs. `384`) and architectures (`U-Net`, `DeepLabV3+`, `U-Net++`). Provided visual explainability via pixel probability heatmaps. |
| **Unit VI** *(Pipelines, CV & Deployment)* | End-to-end pipelines, 5-fold CV, learning curves, serialization, web deployment | Built a modular Python pipeline, 5-fold cross-validation + locked test set, training/validation curve tracking, lightweight `float16` model serialization (`46.7 MB`/fold), and a live **Streamlit** web application. |

---

## 3. How the Pipeline Works — Step by Step

1. **Dataset Audit (`501` TVUS Scans):**
   * The public `VOCdevkit_CSD` dataset has **501 labeled scans** across **76 different image sizes**, where the scar is tiny (median **0.376%** of the image; over **99.5%** of pixels are background).
   * Our audit discovered that a common shortcut—blindly cropping the top 5% and bottom 10% of ultrasound images—would cut into **22 out of 501 scars (4.39%)** and completely erase 100% of the scar in two scans (`Stems 680` and `620`).

2. **Zero-Crop Letterboxing (`384×384`):**
   * Instead of cropping or stretching (which distorts the scar), we resize every scan evenly to fit inside a **`384×384` square** and pad the remaining edge with black bars (just like a widescreen movie on a square TV).
   * Shrinking a mask to `384×384` and mapping it back to native size keeps **97.97% overlap** (round-trip Dice `0.9797`).

3. **Near-Duplicate-Aware Data Splitting:**
   * Ultrasound videos often contain nearly identical frames. A normal random split would leak near-copies across train and test.
   * We fingerprinted every scan with a `16×16` **perceptual difference hash (`dHash`)** and grouped visually similar frames into **443 clusters** (`41` multi-image clusters covering `99` frames).
   * Using `StratifiedGroupKFold` (balanced across **Small / Medium / Large** scar sizes), we created:
     * **418 images (`370` groups)** for **5-Fold Cross-Validation** (`83–84` validation images per fold).
     * **83 images (`73` groups)** completely **locked away as the Held-Out Test Set** (never seen during training; zero near-duplicate overlap at Hamming $\le 10$ or $\le 16$).

4. **Model Training & Class-Imbalance Handling:**
   * **Model:** **U-Net** with an ImageNet-pretrained **ResNet34** encoder (`segmentation_models_pytorch`).
   * **Loss Function:** **Binary Cross-Entropy + Soft Dice Loss**. Because scars occupy < 0.5% of pixels, standard accuracy is misleading; Dice loss directly rewards overlapping the tiny scar.
   * **Training Setup:** `AdamW` optimizer (`lr = 3e-4`), Cosine Annealing LR over 60 epochs, Early Stopping (`patience = 15`), Mixed Precision (`AMP`), and safe augmentations (slight shift/zoom/rotation, brightness/contrast, gamma, Gaussian noise; no random crop, horizontal flip disabled).

5. **5-Fold Probability Ensemble:**
   * At prediction time, all 5 fold models predict a probability map (`0.0` to `1.0`) for each pixel.
   * We average the 5 maps together and mark pixels $\ge 0.50$ as scar, then unpad and map the outline cleanly back to the scan's original resolution.

6. **Memory-Safe Web App (`app.py`):**
   * All 5 checkpoints were exported as `float16` weights (`46.7 MB` each).
   * To stay inside a 1 GB cloud server limit, `ModelRunner` keeps **only one U-Net in CPU memory** and swaps the 5 fold weights sequentially under a thread lock.

---

## 4. Verified Results Summary

| Experiment / Evaluation Split | Mean Dice (F1) | Mean IoU | Boundary Error (HD95) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Fold-1 Comparison (`N = 84`)** — U-Net 384 | `0.7533` | `0.6421` | `11.31 px` | Chosen over U-Net 256 (`0.7513`), DeepLabV3+ (`0.7474`), U-Net++ (`0.7356`) |
| **Validation-Selected 5-Fold CV (`N = 418`)** | `0.7499 ± 0.0198` | `0.6357 ± 0.0212` | `16.67 ± 5.61 px` | Median Dice: `0.8317` (95% CI `0.7281–0.7709`) |
| **Held-Out Test (`N = 83`) — Single-Fold Mean** | `0.7394 ± 0.0052` | `0.6241 ± 0.0070` | `15.84 ± 2.00 px` | Average of the 5 individual fold checkpoints |
| **Held-Out Test (`N = 83`) — 5-Fold Ensemble** | **`0.7681`** | **`0.6578`** | **`10.79 px`** | **95% CI `[0.7185, 0.8112]`**, Median Dice `0.8337`, Paired gain **`+0.0287`** (`[+0.0171, +0.0430]`) |

* **Global Pixel Dice (Test, `12,238,848` pixels):** `0.8001` (Precision `0.8073`, Recall `0.7931`)
* **Lesion-Level Detection (Test):** `78 / 83` (**93.98%**) detected at both `IoU ≥ 0.1` and `IoU ≥ 0.3`
* **Original-Resolution Test Dice:** `0.7656` (`0.6543` IoU)

---

## 5. Project Folder & File Map

```text
CSD_AI_PROJECT/
├── app.py                   # Streamlit PACS-style web dashboard (3 tabs + artifact exports)
├── requirements.txt         # CPU-only pinned Python libraries for local & cloud deployment
├── packages.txt             # System packages needed on Linux cloud containers
├── .streamlit/config.toml   # Dark radiology theme & upload size settings
├── deploy_weights/          # 5 lightweight float16 fold weights (46.7 MB each)
├── demo_samples/            # 3 illustrative validation scans for 1-click testing in the app
├── reports/                 # Verified evaluation logs, confusion matrices, and IEEE figures
└── src/                     # Modular ML pipeline scripts:
    ├── audit_masks.py       # EDA on raw scans/masks & naive-cropping hazard check
    ├── leakage_audit.py     # Perceptual dHash near-duplicate scan check
    ├── preprocess_v2.py     # Speck cleanup, zero-crop letterboxing & round-trip Dice test
    ├── make_splits.py       # dHash clustering + StratifiedGroupKFold (418 CV / 83 locked test)
    ├── dataset.py           # PyTorch Dataset + Albumentations training augmentations
    ├── train.py             # Reproducible training loop (BCE+Dice, AdamW, AMP, early stopping)
    ├── evaluate.py          # Single-model evaluation, HD95, lesion detection & bootstrap CIs
    ├── eval_ensemble.py     # 5-fold probability ensemble evaluation on locked test set
    ├── export_weights.py    # Strips optimizer states & saves lightweight float16 weights
    ├── inference_engine.py  # Pure Python/PyTorch CPU serving engine used by app.py
    └── make_paper_figures.py# Generates 300-DPI IEEE paper charts
```

*(Note: Heavy raw datasets in `data/` and full training checkpoints in `runs/` are excluded via `.gitignore` to keep the repository lightweight. The 4 older root scripts from initial exploration were replaced by the modular `src/` pipeline.)*

---

## 6. How to Run the Web App Locally

Make sure **Python 3.13** is installed, then run these commands in the project folder:

```bash
# 1. Clone the repository
git clone [https://github.com/simran-choudhary-04/CSD_AI_PROJECT.git](https://github.com/simran-choudhary-04/CSD_AI_PROJECT.git)
cd CSD_AI_PROJECT

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 3. Install CPU-only dependencies
pip install -r requirements.txt

# 4. Launch the dashboard
streamlit run app.py
```

### Quick Testing Guide Inside the App
* **Fastest check:** Use the sidebar's **Illustrative Demo Cases** (*Case A: Typical Niche*, *Case B: Elongated Niche*, *Case C: Subtle Small Niche*).
* **Testing on 100% unseen scans:** Switch to **Upload Ultrasound Scan** and upload any scan from the 83 held-out test stems in `data/VOC2007/JPEGImages/`—for example:
  * `745.jpg` (large scar, Dice `0.9275`)
  * `1008.jpg` (median case, Dice `0.8337`)
  * `537.jpg` (small scar, Dice `0.9421`)
  * `680.jpg` (known border-touching failure case, Dice `0.0000`)

---

## 7. Honest Limitations

* **Positive-Only Dataset:** Every scan in `VOCdevkit_CSD` contains a defect; false-positive behavior on normal/intact post-cesarean scans is unknown, and there is no out-of-distribution guard.
* **No Patient IDs:** `dHash` removes visually similar frames from the same sweep, but cannot rule out two very different views of the same patient crossing splits.
* **Bottom-Border Scars:** Only 3 scans in the entire dataset have a scar touching the bottom edge (`Stems 393, 620, 680`), and all 3 were missed when held out (`Dice 0.0000`).
* **Pixel Measurements Only:** The dataset lacks physical pixel spacing (mm/px) and outer uterine wall masks, so outputs are reported in pixels rather than millimeters or clinical Residual Myometrial Thickness (RMT).

---

## 8. Authors

* **Simran Choudhary** — School of AI and Emerging Technologies, Lovely Professional University (`simranchoudhary893@gmail.com`)
* **Kaajal Srii R** — School of AI and Emerging Technologies, Lovely Professional University (`shankaajal@gmail.com`)