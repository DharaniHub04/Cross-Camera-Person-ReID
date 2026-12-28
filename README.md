# Cross-Camera Person Re-Identification (YOLOv8 + ResNet-50)

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-ee4c2c?logo=pytorch&logoColor=white)
![Detector](https://img.shields.io/badge/Detector-YOLOv8n-00FFFF)
![Backbone](https://img.shields.io/badge/ReID%20Backbone-ResNet--50-6f42c1)
![License](https://img.shields.io/badge/License-MIT-green)

An end-to-end **Person Re-Identification (Re-ID) and Multi-Frame Tracking** pipeline that combines **YOLOv8n** person detection with a **ResNet-50** appearance embedding model trained on **Market-1501**, matching and re-identifying individuals across frames via L2-normalized cosine similarity.

---

## System Architecture

```mermaid
flowchart LR
    A["Input Video (.mp4)"] --> B["YOLOv8n Person Detector<br/>(class 0: person)"]
    B --> C["Person Crop<br/>(256×128 RGB, ImageNet Norm)"]
    C --> D["ResNet-50 Re-ID Backbone<br/>+ BatchNorm1d(2048)"]
    D --> E["L2-Normalized<br/>2048-d Feature Embedding"]
    E --> F{"Cosine Similarity<br/>vs. Gallery (> 0.7)"}
    F -- "Match Found" --> G["Assign Existing ID"]
    F -- "No Match" --> H["Register New ID<br/>& Update Gallery"]
    G --> I["Annotated Video +<br/>Per-ID Crops + person_log.csv"]
    H --> I
```

---

## Key Engineering Highlights

- **Two-Stage Detection + Re-ID Pipeline (`video_reid_final.py`)**: Decouples person localization (`yolov8n.pt`) from identity embedding (`ResNet-50`) for modular accuracy and speed.
- **Cosine Similarity Gallery Matching**: L2-normalizes `2048`-dimensional embeddings (`F.normalize`) and compares incoming detections against a dynamic identity gallery (`SIMILARITY_THRESHOLD = 0.7`).
- **Structured Audit Outputs**: Automatically exports:
  - Annotated tracking video (`output_reid/output_video.mp4`)
  - Per-identity cropped image folders (`output_reid/person_<id>/frame_<n>.jpg`)
  - Frame-level bounding box & ID log (`output_reid/person_log.csv`)
- **Market-1501 Training & Metric Learning Modules**:
  - `convert_market1501.py` converts raw Market-1501 splits into `ImageFolder` directories while filtering `-1` junk samples.
  - `train.py` trains the ResNet-50 classifier (`256×128`, `Adam lr=3e-4`, `40` epochs, `CrossEntropyLoss`).
  - `models/reid_model.py`, `losses/triplet_loss.py`, and `datasets/` provide modular **BNNeck + 512-d projection**, **Triplet Margin Loss (`margin=0.3`)**, and **PK-style `RandomIdentitySampler`** components.

---

## Repository Structure

```text
├── video_reid_final.py        # End-to-end YOLOv8 + ResNet-50 video Re-ID & logging
├── train.py                   # ResNet-50 Market-1501 training script
├── convert_market1501.py      # Market-1501 dataset split organizer
├── models/
│   └── reid_model.py          # ResNet-50 + GAP + BNNeck + 512-d projection model
├── losses/
│   └── triplet_loss.py        # TripletMarginLoss (margin=0.3)
├── datasets/
│   ├── reid_dataset.py        # Custom Market-1501 PyTorch Dataset
│   ├── sampler.py             # RandomIdentitySampler for metric learning
│   └── transforms.py          # 256×128 resize, flip & ImageNet normalization
├── requirements.txt           # Python dependencies
├── LICENSE                    # MIT License
└── .gitignore                 # Excludes datasets, videos, outputs & .pth/.pt weights
```

---

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare Market-1501 & Train
1. Place Market-1501 under `datasets/market1501/` and run:
   ```bash
   python convert_market1501.py
   ```
2. Train the Re-ID model (`reid_model.pth`):
   ```bash
   python train.py
   ```

### 3. Run Video Re-Identification
Place your input video at `input.mp4` and trained weights at `reid_model.pth` (note: `yolov8n.pt` downloads automatically via Ultralytics), then run:
```bash
python video_reid_final.py
```
Outputs are saved to `output_reid/` (`output_video.mp4`, `person_log.csv`, and `person_<id>/` crops).
