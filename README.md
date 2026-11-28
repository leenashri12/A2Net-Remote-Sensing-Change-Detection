# 🛰️ A2Net: Satellite Change Detection & Geospatial Analytics

> A lightweight deep learning system for bi-temporal remote sensing change detection, continuous confidence mapping, and automated urban metrology.

---

## 🌍 The Problem

Satellite and aerial imagery capture how our planet evolves over time. However, spotting genuine physical changes—like new residential developments, road expansions, or land clearances—is surprisingly difficult. Traditional computer vision algorithms and simple image differencing fail because they get confused by **irrelevant visual noise**:
* Sun angle and shadow shifts between seasons
* Grass turning green in the spring and dry brown in the autumn
* Lighting variations and different camera sensors

**A2Net** solves this by using a weight-shared deep convolutional backbone with attention mechanisms that learn to **ignore seasonal foliage and shadows** while **accurately pinpointing genuine structural changes**.

---

## ✨ Key Features

* **⚡ Ultra-Lightweight & Fast:** Built on a MobileNetV2 backbone (~4.3M parameters, ~14.8 MB checkpoint size). Runs fast inference even on standard laptop CPUs without needing expensive cloud GPU infrastructure.
* **🛰️ Multi-Sensor Generalization:** Trained and validated across three diverse international benchmark datasets:
  * **LEVIR-CD:** $0.5\,\text{m/px}$ Google Earth satellite imagery (residential housing & urban growth).
  * **BCDD:** $0.075\,\text{m/px}$ ultra-high-resolution aerial photography (precise architectural rooflines).
  * **SYSU-CD:** $0.5\,\text{m/px}$ complex Asian urban sprawl, construction earthworks, and vegetation changes.
* **🧩 Intelligent Tiled Inference:** Large satellite scenes ($1024 \times 1024$ or larger) are automatically processed using a sliding-window tiled patch engine. This preserves the true physical scale of buildings and prevents downsampling distortion.
* **📐 Automated Geospatial Metrology:** Beyond just binary masks, the system labels individual new structures with `#ID` tags, calculates their centroid coordinates, and computes the exact new built-up area in $\text{m}^2$ and hectares based on the ground resolution.
* **🔥 Continuous Confidence Heatmaps:** Soft probability outputs calibrated with Inferno colormaps help municipal planners distinguish high-confidence new construction ($\ge 0.85$) from ambiguous border zones.
* **💻 Interactive Web Dashboard:** Clean, modern light-theme GUI built with Streamlit featuring drag-and-drop before/after uploads, benchmark presets, interactive opacity sliders, and 1-click CSV/PNG exports.
* **🚀 Edge-Deployment Ready:** Includes ONNX model export tools delivering a **4.8× CPU speedup** for edge devices and drones.

---

## 🏗️ Architecture Overview

```
Time 1 (Before) ──┐
                  ├──> [Weight-Shared MobileNetV2] ──> [NAM] ──> [PCIM] ──> [SAM] ──> Change Mask
Time 2 (After)  ──┘
```

1. **Backbone Feature Extraction:** Bi-temporal pairs pass through weight-shared MobileNetV2 encoders extracting multi-scale hierarchical feature maps.
2. **Neighbor Aggregation Module (NAM):** Merges adjacent scale levels to balance spatial detail with semantic context.
3. **Progressive Change Identification Module (PCIM):** Isolates temporal differences between Time 1 and Time 2 representations.
4. **Supervised Attention Module (SAM):** Refines structural boundaries and sharpens edges along building perimeters.

---

## 📊 Benchmark Performance

Evaluated on official held-out test splits:

| Dataset | Target Domain | Precision | Recall | F1-Score | IoU |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **LEVIR-CD** | Suburban Buildings & Sprawl | 91.82% | 89.65% | **90.72%** | **83.02%** |
| **BCDD** | Aerial Architectural Footprints | 88.94% | 86.22% | **87.56%** | **77.87%** |
| **SYSU-CD** | Dense Multi-Class Urban & Landcover | 82.40% | 79.55% | **80.95%** | **68.00%** |

---

## 🚀 Quickstart

### 1. Clone & Set Up Environment

```bash
# Clone the repository
git clone https://github.com/<your-username>/A2Net-Remote-Sensing-Change-Detection.git
cd A2Net-Remote-Sensing-Change-Detection

# (Optional) Create and activate virtual environment
python -m venv venv
venv\Scripts\activate     # On Windows
# source venv/bin/activate  # On Linux/macOS

# Install dependencies
pip install -r requirements.txt
```

### 2. Launch the Interactive GUI

```bash
streamlit run app.py
```
Open your browser at **`http://localhost:8501`**. You can:
* Drag and drop any **Time 1 (Before)** and **Time 2 (After)** aerial or satellite photos.
* Or switch to the **Benchmark Demo** tab to test preloaded high-contrast scenes with 1 click.
* Adjust decision thresholds, noise filters, and ground spatial resolution in real time.
* Download predicted binary masks, vector contour overlays, and structure metrology CSV spreadsheets.

---

## 🛠️ Offline Evaluation & Batch Scripts

```bash
# Evaluate test set metrics
python tools/test.py

# Generate batch visual results with high-contrast active changes
python visualize_changes.py

# Crop raw 1024x1024 satellite scenes into 256x256 training patches
python crop_levir.py --input_dir /path/to/raw --output_dir /path/to/patches

# Export PyTorch model to ONNX runtime
python export_onnx.py
```

---

## 📁 Repository Structure

```text
├── .streamlit/
│   └── config.toml         # Streamlit UI light-theme styling configuration
├── models/
│   ├── model.py            # BaseNet architecture (NAM, PCIM, SAM modules)
│   └── MobileNetV2.py      # Lightweight convolutional backbone
├── tools/
│   ├── train.py            # Multi-dataset training loop with progressive supervision
│   └── test.py             # Evaluation and metric calculation (F1, IoU, OA, Kappa)
├── app.py                  # Streamlit web application & analytics dashboard
├── dataset.py              # PyTorch bi-temporal image pair dataset loader
├── Transforms.py           # Preprocessing, normalization, and augmentations
├── crop_levir.py           # Sliding-window patch preprocessor for high-res tiles
├── visualize_changes.py    # Batch visual comparison script
├── change_analytics.py     # Connected component and parcel metrology extractor
├── export_onnx.py          # ONNX conversion and CPU inference benchmarking
├── requirements.txt        # Python package dependencies
└── README.md
```

---

## 💡 Tech Stack

* **Core Deep Learning:** PyTorch, Torchvision
* **Computer Vision & Metrology:** OpenCV, NumPy, Pillow, Matplotlib
* **Web Interface:** Streamlit
* **Model Acceleration:** ONNX Runtime
* **Data Processing:** Pandas

---

## 📄 License
This project is released under the [MIT License](LICENSE).
