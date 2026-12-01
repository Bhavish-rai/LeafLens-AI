# 🌱 LeafLens AI – Plant Leaf Disease Detection Using Deep Learning & Explainable AI

LeafLens AI is a deep learning and Explainable AI (XAI) web application for plant leaf disease classification. It combines two lightweight convolutional neural network classifiers (**EfficientNetB0** and **MobileNetV2**), a dedicated two-stage leaf-image validation gate, Grad-CAM visual explanations, error inspection tooling, and an optional Gemini-powered educational disease assistant inside an interactive Streamlit interface.

---

## 📑 Table of Contents

1. [Project Overview](#-project-overview)
2. [Problem Statement](#-problem-statement)
3. [Objectives](#-objectives)
4. [Key Features](#-key-features)
5. [Technologies and Libraries](#-technologies-and-libraries)
6. [Model Architecture & Selection Rationale](#-model-architecture--selection-rationale)
7. [Dataset Details](#-dataset-details)
8. [Project Directory Structure](#-project-directory-structure)
9. [Installation and Environment Setup](#️-installation-and-environment-setup)
10. [Trained Model Files](#-trained-model-files)
11. [Running the Streamlit Application](#-running-the-streamlit-application)
12. [How the Prediction System Works](#-how-the-prediction-system-works)
13. [Leaf Image Validation](#️-leaf-image-validation)
14. [Grad-CAM Explainability](#-grad-cam-explainability)
15. [Misclassification & Error Inspection](#-misclassification--error-inspection)
16. [Model Training and Evaluation](#-model-training-and-evaluation)
17. [Evaluation Metrics and Results](#-evaluation-metrics-and-results)
18. [Visualizations & Reports](#️-visualizations--reports)
19. [Limitations](#️-limitations)
20. [Future Enhancements](#-future-enhancements)
21. [Conclusion](#-conclusion)
22. [Author](#-author)

---

## 🌱 Project Overview

Early and accurate detection of plant diseases is essential to minimizing crop loss and avoiding unnecessary chemical treatments.

LeafLens AI investigates how lightweight transfer-learning architectures—MobileNetV2 and EfficientNetB0—perform on 38 PlantVillage plant health categories (26 diseased classes and 12 healthy classes across 14 crop species), balancing predictive accuracy against parameter count, disk footprint, and CPU inference latency.

Beyond raw classification, LeafLens AI addresses two practical reliability gaps in plant-disease prototypes:

**1. Input Gating:** Preventing non-leaf uploads (people, faces, animals, vehicles, everyday objects, landscapes, or corrupted/blank files) from receiving fabricated plant-disease predictions.

**2. Model Interpretability:** Providing Grad-CAM spatial heatmaps and systematic high-confidence misclassification audits so users and researchers can inspect which leaf regions drive model outputs.

---

## ❗ Problem Statement

Standard image classifiers trained solely on leaf datasets exhibit two major issues when deployed in an interactive application:

**1. Closed-Set Overconfidence:** Because a softmax classifier must assign probabilities across its 38 known plant classes, uploading random non-leaf photos (e.g., faces, animals, cars, landscapes, or solid/noisy images) still produces high-confidence plant disease predictions.

**2. Black-Box Predictions & Deployment Trade-offs:** Single-score predictions do not reveal whether a model is attending to actual disease lesions or background artifacts, nor do they show the accuracy-vs-latency trade-offs between compact CNN backbones on CPU hardware.

---

## 🎯 Objectives

- Train and benchmark MobileNetV2 and EfficientNetB0 on the official PlantVillage train/test split using consistent 224 × 224 resolution, class weighting, and evaluation metrics.
- Enforce leaf-image validation prior to both classification pipelines and Grad-CAM generation so non-leaf or invalid inputs are rejected cleanly.
- Provide Grad-CAM visual explanations highlighting the convolutional feature-map regions influencing each prediction.
- Conduct quantitative error analysis and visual misclassification inspection on the held-out official test set (10,709 images).
- Deliver an accessible Streamlit interface featuring top-3 class scores, Grad-CAM overlays, and optional educational guidance via the Gemini API.

---

## ✨ Key Features

- **Dual Lightweight Classifiers:** Switch seamlessly in the sidebar between EfficientNetB0 (96.54% test accuracy) and MobileNetV2 (95.16% test accuracy, 26.21 ms/image CPU latency).
- **Two-Stage Leaf Image Validation:** Rejects empty, corrupted, low-resolution, extreme-aspect-ratio, blank/solid images, and non-leaf photographs (people, animals, vehicles, objects, landscapes) while accepting healthy, diseased, and hand-held leaf images.
- **Top-3 Prediction Breakdown:** Displays the leading predicted class, per-class model scores, progress bars, and horizontal comparison charts.
- **Grad-CAM Explainability:** Computes gradient-weighted class activation maps from the final Conv2D layer of the selected CNN backbone, displaying side-by-side original, heatmap, and overlay views with PNG download support.
- **AI Disease Assistant (Optional):** Integrates `google-genai` (`gemini-3.5-flash-lite`) to generate structured educational guides (overview, causes, symptoms, management, prevention, expert escalation) and answer follow-up questions when `GEMINI_API_KEY` is configured.
- **Reproducible Evaluation & Error Auditing:** Includes dedicated scripts for split integrity verification, test evaluation, standardized CPU latency benchmarking, per-class error analysis, and high-confidence misclassification Grad-CAM contact sheets.

---

## 🧰 Technologies and Libraries

| Category | Technology / Library | Purpose in Project |
|---|---|---|
| Language | Python 3.11 | Core runtime environment |
| Deep Learning | TensorFlow / Keras 2.15.1 | Transfer learning, inference, leaf validator, Grad-CAM (GradientTape) |
| Web UI | Streamlit >=1.36,<2.0 | Interactive web dashboard (`app.py`) |
| Image Processing | Pillow (>=10.0,<13.0) | Image decoding, EXIF orientation handling, RGB conversion, bilinear resizing |
| Numerical & Data | NumPy (<2.0), Pandas (>=2.0,<3.0) | Tensor preparation, prediction logging, CSV analysis |
| Metrics & Splits | scikit-learn (>=1.4,<2.0) | Stratified train/validation split, balanced class weights, classification reports, confusion matrices |
| Visualization | Matplotlib (>=3.8,<4.0) | Confusion matrices, model comparison charts, Grad-CAM overlays, error inspection sheets |
| Dataset Tooling | datasets (>=3.0,<5.0) | Listed project dataset dependency |
| AI Assistant & Config | google-genai, python-dotenv | Gemini API educational disease assistant and `.env` environment loading |

---

## 🧠 Model Architecture & Selection Rationale

Both disease classifiers use transfer learning with ImageNet-pretrained backbones (`include_top=False`) frozen during head training, paired with a compact classification head and balanced class weights (`compute_class_weight("balanced")`) to counter class imbalance across PlantVillage categories.

### Classifier Head & Pipeline Design

```text
Input RGB Image (224 × 224 × 3)
  │
  ├──► Data Augmentation (training only):
  │       RandomFlip("horizontal")
  │       RandomRotation(0.08)
  │
  ├──► Frozen ImageNet Backbone
  │       MobileNetV2 or EfficientNetB0
  │       (training=False)
  │
  ├──► GlobalAveragePooling2D()
  │
  ├──► Dropout(0.3)
  │
  └──► Dense(38, activation="softmax")
```

### Why These Two Models Were Selected

#### 1. MobileNetV2 (`src/train_mobilenet.py`)

- Uses depthwise separable convolutions and inverted residual blocks with linear bottlenecks.
- Requires `tf.keras.applications.mobilenet_v2.preprocess_input` (scaling pixel values to [-1, 1]).
- Selected for speed and footprint.
- Model size: **9.69 MB**
- Total parameters: **2.31M**
- Trainable parameters: **48,678**
- CPU latency: **26.21 ms/image**

MobileNetV2 is ideal for resource-constrained or mobile/edge deployments.

#### 2. EfficientNetB0 (`src/train_efficientnet.py`)

- Uses compound scaling across depth, width, and resolution with mobile inverted bottleneck (MBConv) blocks and squeeze-and-excitation attention.
- Retains 0–255 float32 inputs because Keras's EfficientNetB0 includes built-in input rescaling layers.
- Selected for higher classification accuracy.
- Test accuracy: **96.54%**
- Macro F1-score: **95.98%**
- Model size: **16.73 MB**
- Total parameters: **4.10M**
- Trainable parameters: **48,678**

EfficientNetB0 provides higher classification performance while maintaining a relatively lightweight architecture.

### Training Hyperparameters

The following hyperparameters are shared across both classifiers:

| Parameter | Value |
|---|---|
| Input Size | 224 × 224 × 3 |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Loss Function | sparse_categorical_crossentropy |
| Batch Size | 32 |
| Maximum Epochs | 10 |
| Random Seed | 42 |
| Model Checkpoint | Best validation loss |
| Early Stopping | Patience = 3, restore best weights |
| ReduceLROnPlateau | Factor = 0.2, patience = 2, min_lr = 1e-6 |
| Logging | CSVLogger |

---

## 🌿 Dataset Details

LeafLens AI is trained and evaluated on the **PlantVillage color leaf dataset** using the official non-overlapping train/test split definitions in `data/PlantVillage/splits/`.

### Dataset Distribution

| Split | Image Count | Usage |
|---|---:|---|
| Official Training Split (`color_train.txt`) | 43,596 | Stratified 85% / 15% split (seed = 42) |
| ↳ Training Subset | 37,056 | Model optimization with balanced class weights |
| ↳ Validation Subset | 6,540 | Checkpoint selection, early stopping, LR scheduling |
| Official Test Split (`color_test.txt`) | 10,709 | Held-out evaluation, benchmarking, and error analysis |
| **Total Split Images** | **54,305** | Zero path overlap verified by `src/check_dataset.py` |

### Dataset Characteristics

- **Total Classes:** 38
- **Crop Species:** 14
- **Diseased Classes:** 26
- **Healthy Classes:** 12
- **Class Labels:** `reports/class_names.json`

Crop species include Apple, Blueberry, Cherry (including sour), Corn (maize), Grape, Orange, Peach, Bell Pepper, Potato, Raspberry, Soybean, Squash, Strawberry, and Tomato.

---

## 📁 Project Directory Structure

```text
leaflens_ai/
│
├── app.py                                      # Main Streamlit web application
├── app_backup.py                               # Previous backup version of Streamlit app
├── requirements.txt                            # Core Python package requirements
├── .gitignore                                  # Excludes datasets, .keras models, .env, generated reports
│
├── data/
│   └── PlantVillage/
│       ├── raw/color/                          # 38 class folders of color leaf images (gitignored)
│       └── splits/
│           ├── color_train.txt                 # 43,596 training split image paths
│           └── color_test.txt                  # 10,709 official test split image paths
│
├── models/                                     # Trained .keras weights (gitignored; generated/placed locally)
│   ├── leaflens_efficientnetb0_best.keras      # EfficientNetB0 disease classifier (16.73 MB)
│   ├── leaflens_mobilenetv2_best.keras         # MobileNetV2 disease classifier (9.69 MB)
│   └── leaflens_validator.keras                # Binary plant-leaf validator (10.07 MB)
│
├── reports/
│   ├── class_names.json                        # Ordered list of 38 PlantVillage class labels
│   ├── misclassification_comparison.png        # Tracked error-count comparison chart
│   ├── error_inspection/
│   │   └── misclassification_gradcam_report.png # High-confidence error Grad-CAM contact sheet
│   │
│   ├── mobilenetv2_metrics.json                # Validation metrics (generated)
│   ├── mobilenetv2_test_metrics.json            # Official test metrics (generated)
│   ├── mobilenetv2_classification_report.json  # Per-class test report (generated)
│   ├── mobilenetv2_confusion_matrix.{csv,png}  # Test confusion matrix (generated)
│   ├── mobilenetv2_test_predictions.csv         # Row-level test predictions (generated)
│   ├── mobilenetv2_training.csv                # Per-epoch training log (generated)
│   │
│   ├── efficientnetb0_metrics.json             # Validation metrics (generated)
│   ├── efficientnetb0_test_metrics.json        # Official test metrics (generated)
│   ├── efficientnetb0_classification_report.json # Per-class test report (generated)
│   ├── efficientnetb0_confusion_matrix.{csv,png} # Test confusion matrix (generated)
│   ├── efficientnetb0_test_predictions.csv      # Row-level test predictions (generated)
│   ├── efficientnetb0_training.csv             # Per-epoch training log (generated)
│   │
│   ├── model_comparison.{csv,png}              # Side-by-side benchmark results (generated)
│   ├── error_analysis_by_class.csv             # Per-class precision/recall/F1 across both models
│   ├── error_analysis_model_comparison.csv     # Model-level accuracy & error rate summary
│   ├── misclassified_predictions.csv           # Combined test misclassifications
│   └── validator_metrics.json                  # Leaf validator metrics
│
└── src/
    ├── check_dataset.py                        # Verifies split integrity, missing files, and overlap
    ├── train_mobilenet.py                      # Trains MobileNetV2 classifier
    ├── train_efficientnet.py                   # Trains EfficientNetB0 classifier
    ├── train_validator.py                       # Trains binary leaf-image validator
    ├── leaf_validator.py                       # Two-stage leaf validation module used by app & Grad-CAM
    ├── evaluate.py                             # Evaluates MobileNetV2 on official test split
    ├── evaluate_efficientnet.py                # Evaluates EfficientNetB0 on official test split
    ├── compare_models.py                       # Benchmarks accuracy, size, params, and CPU latency
    ├── gradcam.py                              # CLI & subprocess Grad-CAM generator for both models
    ├── analyze_errors.py                       # Aggregates test errors and per-class F1 weaknesses
    ├── inspect_errors.py                       # Generates Grad-CAM contact sheet for top wrong predictions
    ├── test_validation.py                      # Unit test suite for leaf/non-leaf/corrupted validation
    └── test_gemini.py                          # Standalone connectivity check for Gemini API
```

---

## ⚙️ Installation and Environment Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Bhavish-rai/LeafLens-AI.git
cd LeafLens-AI
```

### 2. Create and Activate a Python 3.11 Virtual Environment

**Windows (PowerShell):**

```powershell
py -3.11 -m venv .venv311
.venv311\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3.11 -m venv .venv311
source .venv311/bin/activate
```

### 3. Install Dependencies

Install the core packages from `requirements.txt`:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

Install the additional packages used by `app.py` and `src/test_gemini.py` for `.env` loading and the AI Disease Assistant:

```bash
pip install python-dotenv google-genai
```

### Core Dependencies (`requirements.txt`)

```text
tensorflow==2.15.1
streamlit>=1.36,<2.0
numpy<2.0
pandas>=2.0,<3.0
matplotlib>=3.8,<4.0
scikit-learn>=1.4,<2.0
Pillow>=10.0,<13.0
datasets>=3.0,<5.0
```

### 4. (Optional) Configure Gemini API for the AI Disease Assistant

Create a `.env` file in the project root or set `GEMINI_API_KEY` in `.streamlit/secrets.toml`.

**`.env`**

```env
GEMINI_API_KEY=your_api_key_here
```

Verify API connectivity using:

```bash
python src/test_gemini.py
```

> **Note:** Core leaf validation, disease classification, and Grad-CAM visualizations work completely offline without a Gemini API key.

---

## 📦 Trained Model Files

Trained `.keras` files are excluded from Git tracking via `.gitignore` (`models/*.keras`).

Before running `app.py`, ensure the following three model files exist inside the `models/` directory:

| Model File | Size | Purpose |
|---|---:|---|
| `leaflens_efficientnetb0_best.keras` | 16.73 MB | EfficientNetB0 disease classifier |
| `leaflens_mobilenetv2_best.keras` | 9.69 MB | MobileNetV2 disease classifier |
| `leaflens_validator.keras` | 10.07 MB | Binary plant-leaf validator |

If you do not already have these checkpoints locally:

1. Place the PlantVillage dataset under `data/PlantVillage/` with `raw/color/` and `splits/color_train.txt`, `splits/color_test.txt`.
2. Run the training scripts listed in [Model Training and Evaluation](#-model-training-and-evaluation) to regenerate all three `.keras` models directly into `models/`.

---

## 🚀 Running the Streamlit Application

From the project root directory with your virtual environment activated, execute:

```bash
streamlit run app.py
```

Alternatively, explicitly use the Python 3.11 environment on Windows:

```powershell
.venv311\Scripts\streamlit run app.py
```

Open the local URL printed by Streamlit in your browser.

Typically:

```text
http://localhost:8501
```

---

## 🔍 How the Prediction System Works

### 1. Upload & Size Guard

Users upload a `.jpg`, `.jpeg`, or `.png` image (up to 15 MB) in Section 01 / Upload a leaf image.

### 2. Leaf Validation Gate

`validate_leaf_image()` in `src/leaf_validator.py` runs immediately upon upload and again prior to classification when clicking **🌿 Analyze leaf**.

Invalid or non-leaf images halt immediately via `st.stop()` and clear any prior session predictions.

### 3. Model Selection & Preprocessing

**EfficientNetB0:**
- Resized via `ImageOps.fit(..., (224, 224), BILINEAR)`.
- Uses `[0, 255]` float32 input values.
- Input rescaling is handled internally by EfficientNetB0.

**MobileNetV2:**
- Resized via `ImageOps.fit(..., (224, 224), BILINEAR)`.
- Scaled to `[-1, 1]` using `tf.keras.applications.mobilenet_v2.preprocess_input`.

### 4. Top-3 Scoring & Output Verification

`predict()` verifies:
- Output vector length (38).
- Numerical finiteness.
- Applies softmax if outputs are logits rather than probabilities.

The application displays:

- Top predicted class banner and score (02 / Prediction Results).
- Summary metric cards (Selected Model, Top Model Score, Class Count).
- Top-3 ranked progress bars and horizontal bar chart.

### 5. AI Disease Assistant (Optional)

In Section 03 / AI Disease Assistant, clicking **🌱 Explain this disease with AI** prompts `gemini-3.5-flash-lite` to produce an educational Markdown guide and enables follow-up Q&A grounded in the predicted label.

### 6. Grad-CAM Explanation

In Section 04 / Explainable AI, clicking **Generate Grad-CAM explanation** invokes `src/gradcam.py` in a subprocess and renders the original leaf beside the Grad-CAM visualization with a download button.

---

## 🛡️ Leaf Image Validation

To prevent non-leaf photos from receiving false disease predictions, LeafLens AI implements a dedicated two-stage validator in `src/leaf_validator.py`, backed by `models/leaflens_validator.keras` and trained using `src/train_validator.py`.

### Stage 1 — Integrity & Quality Checks

Implemented in `validate_image_integrity()`.

Rejects:

- 0-byte files.
- Files exceeding 15 MB.
- Corrupted byte streams.
- Unsupported image formats.
- Images smaller than 32 × 32 pixels.
- Extreme aspect ratios (> 15:1).
- Blank, solid-color, or uninformative images whose pixel standard deviation across RGB channels is < 6.0.

### Stage 2 — Deep Content Classification

Implemented in `validate_leaf_content()`.

Uses a MobileNetV2-based binary classifier consisting of:

- 1280-dimensional frozen feature extractor.
- Dense(64, relu).
- Dropout(0.2).
- Dense(1, sigmoid).

**Validator Training Dataset:**

| Category | Samples |
|---|---:|
| Positive leaf samples | 440 |
| ↳ PlantVillage images across all 38 healthy/diseased classes | 380 |
| ↳ Hand-held leaf augmentations | 60 |
| Negative non-leaf samples | 89 |
| **Total** | **529** |

Negative samples include human portraits, animals, vehicles, indoor/everyday objects, landscapes, and synthetic solid/noise/text images.

**Validation Performance:**

- Validation accuracy: **100.00%**
- Validation loss: **0.0004**
- Validation samples: **106**
- Metrics file: `reports/validator_metrics.json`

Images scoring below `0.50` are rejected immediately with the warning:

> Invalid Image! Please upload a clear image of a plant leaf to detect diseases.

Disease classes, confidence scores, top-3 charts, AI Disease Assistant, and Grad-CAM results are completely suppressed for rejected images.

### Running the Validation Test Suite

Verify validation across healthy leaves, diseased leaves, hand-held leaves, faces, animals, vehicles, objects, landscapes, blank images, and corrupted/empty payloads.

```bash
python -m unittest src/test_validation.py
```

**Test Result:**

```text
Ran 8 tests in 25.276s — OK
```

All 8 test suites in `src/test_validation.py` pass.

---

## 🔥 Grad-CAM Explainability

`src/gradcam.py` provides Gradient-weighted Class Activation Mapping (Grad-CAM) for both disease classifiers.

### Grad-CAM Workflow

1. **Leaf Gate:** Validates the input image with `validate_leaf_image()` before running Grad-CAM.
2. **Backbone Introspection:** Locates the nested CNN backbone inside the saved Keras model (`mobilenetv2_1.00_224` or `efficientnetb0`) and automatically extracts the final Conv2D layer.
3. **Gradient Attribution:** Uses `tf.GradientTape()` to compute gradients of the top predicted class score with respect to the last convolutional feature maps.
4. **Heatmap Generation:** Averages gradients spatially across channels, applies ReLU (`tf.maximum(heatmap, 0)`), and normalizes the result to `[0, 1]`.
5. **Visualization:** Generates a three-panel figure containing the original leaf image, Grad-CAM heatmap, and heatmap overlay.

### Final Convolutional Layers

| Model | Final Convolutional Layer |
|---|---|
| MobileNetV2 | `Conv_1` |
| EfficientNetB0 | `top_conv` |

### Run Grad-CAM from the Command Line

**Default test image with MobileNetV2:**

```bash
python src/gradcam.py --model mobilenetv2
```

**Custom leaf image with EfficientNetB0:**

```bash
python src/gradcam.py --model efficientnetb0 --image path/to/leaf.jpg
```

Generated visualizations are saved as:

```text
reports/gradcam_<model>_<stem>.png
```

---

## 🔎 Misclassification & Error Inspection

LeafLens AI includes dedicated scripts to audit failures on the 10,709 official test images.

### 1. Quantitative Error Analysis

`src/analyze_errors.py` combines:

- `reports/mobilenetv2_test_predictions.csv`
- `reports/efficientnetb0_test_predictions.csv`

It exports:

| Output File | Description |
|---|---|
| `reports/misclassified_predictions.csv` | Combined test misclassifications (889 error rows) |
| `reports/error_analysis_by_class.csv` | Per-class precision, recall, F1-score, and support |
| `reports/error_analysis_model_comparison.csv` | Model-level accuracy and error rate summary |
| `reports/misclassification_comparison.png` | Visual comparison of total test errors |

### 2. Visual Error Inspection

`src/inspect_errors.py`:

- Selects the top 3 highest-confidence misclassifications per model.
- Runs `src/gradcam.py` on each selected image.
- Compiles the original images and Grad-CAM visualizations into a contact sheet.

Generated report:

```text
reports/error_inspection/misclassification_gradcam_report.png
```

### Key Error Analysis Findings

**Same-Image Overlap (10,709 Test Images):**

| Result | Image Count |
|---|---:|
| Both models correct | 9,987 (93.26%) |
| Both models incorrect | 167 (1.56%) |
| EfficientNetB0 correct & MobileNetV2 wrong | 351 |
| MobileNetV2 correct & EfficientNetB0 wrong | 204 |

**Weakest Classes by F1-Score**

*EfficientNetB0:*

| Class | F1-Score |
|---|---:|
| Tomato___Target_Spot | 0.8344 |
| Tomato___Early_blight | 0.8465 |
| Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot | 0.8713 |
| Potato___healthy | 0.8986 |
| Tomato___Late_blight | 0.9119 |

*MobileNetV2:*

| Class | F1-Score |
|---|---:|
| Tomato___Early_blight | 0.7162 |
| Potato___healthy | 0.7826 |
| Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot | 0.8167 |
| Tomato___Target_Spot | 0.8341 |
| Tomato___Septoria_leaf_spot | 0.8596 |

---

## 🏋️ Model Training and Evaluation

Execute the full pipeline from the project root in the following order.

### Step 1: Verify PlantVillage Split Integrity

```bash
python src/check_dataset.py
```

Verifies:
- 43,596 training images.
- 10,709 test images.
- Zero overlap between training and test paths.

### Step 2: Train MobileNetV2

```bash
python src/train_mobilenet.py
```

Also generates `reports/class_names.json`.

### Step 3: Train EfficientNetB0

```bash
python src/train_efficientnet.py
```

Verifies that class ordering matches `reports/class_names.json`.

### Step 4: Train the Binary Leaf-Image Validator

```bash
python src/train_validator.py
```

### Step 5: Evaluate Both Classifiers

```bash
python src/evaluate.py
python src/evaluate_efficientnet.py
```

Both models are evaluated on the official 10,709-image test split.

### Step 6: Benchmark Model Performance

```bash
python src/compare_models.py
```

Benchmarks:
- Accuracy.
- Model parameters.
- Model file size.
- CPU inference latency.

### Step 7: Run Misclassification Analysis

```bash
python src/analyze_errors.py
python src/inspect_errors.py
```

Generates quantitative error reports and visual Grad-CAM inspection sheets.

---

## 📊 Evaluation Metrics and Results

All metrics below are measured directly from the repository's evaluation outputs:

- `reports/model_comparison.csv`
- `reports/efficientnetb0_metrics.json`
- `reports/mobilenetv2_metrics.json`
- `reports/efficientnetb0_test_metrics.json`
- `reports/mobilenetv2_test_metrics.json`
- `reports/error_analysis_model_comparison.csv`

### Official Test Set & Resource Comparison

**Test Dataset:** 10,709 images across 38 classes.

| Metric | EfficientNetB0 | MobileNetV2 |
|---|---:|---:|
| Validation Accuracy (6,540 images) | 97.17% | 96.12% |
| Validation Loss | 0.0911 | 0.1239 |
| Official Test Accuracy (10,709 images) | **96.54%** | **95.16%** |
| Correct Test Predictions | 10,338 | 10,191 |
| Misclassified Test Images | 371 | 518 |
| Test Error Rate | 3.46% | 4.84% |
| Macro Precision | 0.9581 | 0.9355 |
| Macro Recall | 0.9627 | 0.9482 |
| Macro F1-Score | **95.98%** | **94.06%** |
| Weighted F1-Score | 96.56% | 95.16% |
| Model File Size | 16.73 MB | 9.69 MB |
| Total Parameters | 4,098,249 (4.10M) | 2,306,662 (2.31M) |
| Trainable Parameters | 48,678 | 48,678 |
| CPU Latency (per image) | 58.68 ms | **26.21 ms** |
| CPU Latency (batch of 8) | 469.42 ms | 209.67 ms |

### Summary Takeaway

**EfficientNetB0 – Higher Accuracy**

- Achieves 96.54% official test accuracy.
- Provides a 95.98% macro F1-score.
- Achieves 1.38 percentage points higher test accuracy than MobileNetV2.
- Produces 147 fewer test errors.

**MobileNetV2 – Faster Inference & Smaller Footprint**

- Achieves 95.16% official test accuracy.
- Is approximately 2.24× faster on CPU.
- Requires only 26.21 ms per image.
- Is approximately 42% smaller on disk (9.69 MB vs. 16.73 MB).

**Overall:** EfficientNetB0 is preferable when classification accuracy is the priority, whereas MobileNetV2 is suitable when faster CPU inference and a smaller model footprint are more important.

---

## 🖼️ Visualizations & Reports

The repository tracks the following generated visual analysis reports under `reports/`.

| Visualization | Description | Path |
|---|---|---|
| Misclassification Comparison | Bar chart comparing total test errors between EfficientNetB0 (371) and MobileNetV2 (518) | `reports/misclassification_comparison.png` |
| High-Confidence Error Inspection | Contact sheet pairing original leaf images and Grad-CAM heatmaps for top high-confidence errors | `reports/error_inspection/misclassification_gradcam_report.png` |

Running the evaluation scripts locally also generates:

| Visualization | Description |
|---|---|
| `reports/model_comparison.png` | Side-by-side accuracy and macro F1 bar chart |
| `reports/efficientnetb0_confusion_matrix.png` | 38 × 38 EfficientNetB0 test confusion matrix |
| `reports/mobilenetv2_confusion_matrix.png` | 38 × 38 MobileNetV2 test confusion matrix |
| `reports/gradcam_<model>_<image>.png` | Individual Grad-CAM overlays generated via CLI or Streamlit UI |

---

## ⚠️ Limitations

**1. Controlled Dataset Domain**

Both disease models were trained on PlantVillage, which consists primarily of single leaves photographed against uniform backgrounds in controlled lighting. Accuracy may degrade on cluttered real-world field photos, multiple overlapping leaves, or unseen crop species/diseases outside the 38 classes.

**2. Frozen Feature Extractors**

Both classifiers train only the GlobalAveragePooling2D and Dense classification head (48,678 trainable parameters) with frozen ImageNet backbones and no backbone fine-tuning stage.

**3. Leaf Validator Scope**

`leaflens_validator.keras` was trained on PlantVillage leaves (plus synthetic hand-held augmentations) against a curated set of non-leaf web/synthetic images (89 negative samples). Unusual botanical objects (e.g., green fruits, moss, or complex foliage scenes) near the 0.50 threshold may occasionally behave differently than isolated single-leaf photos.

**4. Uncalibrated Confidence Scores**

Softmax outputs are uncalibrated model scores and should not be interpreted as calibrated real-world disease probabilities.

**5. Research Prototype Disclaimer**

Outputs—including the optional Gemini AI Disease Assistant—are strictly educational and must not replace field inspection or advice from qualified agricultural experts before applying pesticides or fungicides.

---

## 🔭 Future Enhancements

- **Fine-Tuning Backbone Layers:** Unfreeze upper layers of EfficientNetB0 and MobileNetV2 with low learning rates to improve discrimination on visually similar tomato/corn classes (Early_blight, Target_Spot, Septoria_leaf_spot).
- **Field-Domain Adaptation:** Expand training and validation sets with real-world, multi-background agricultural field datasets (e.g., PlantDoc) and richer photometric/background augmentations.
- **Probability Calibration:** Apply temperature scaling on the validation set so confidence scores better reflect true predictive uncertainty.
- **Mobile & Edge Export:** Convert the validated models and leaf validator to TensorFlow Lite (`.tflite`) or ONNX for offline mobile deployment.
- **Automated Leaf Localization / Segmentation:** Add leaf bounding-box detection or background segmentation before classification to further improve robustness on cluttered field images.

---

## 📝 Conclusion

LeafLens AI demonstrates an end-to-end, reproducible workflow for plant leaf disease classification using lightweight CNNs.

EfficientNetB0 achieves **96.54% test accuracy**, while MobileNetV2 achieves **95.16% test accuracy** with 26.21 ms/image CPU inference.

By pairing these models with a two-stage leaf-image validator, Grad-CAM explainability, quantitative error auditing, and an optional AI educational assistant, the project bridges accuracy, speed, input safety, and model interpretability in a unified Streamlit application.

---

## 👨‍💻 Author

**Bhavish Rai**

GitHub: [Bhavish-rai](https://github.com/Bhavish-rai)

Project Repository: [LeafLens AI](https://github.com/Bhavish-rai/LeafLens-AI)

---

*LeafLens AI – Combining Deep Learning, Explainable AI, and Accessible Plant Disease Detection.*