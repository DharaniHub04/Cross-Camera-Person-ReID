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

- **Two-Stage Detection + Re-ID Pipeline (`video_reid_final.py`)**: Decouples person localization (`yolov8n.pt`) from identity embedding (`ResNet-50`) across one or more camera streams (`--videos cam1:v1.mp4 cam2:v2.mp4`).
- **Shared Cross-Camera Gallery (EMA)**: L2-normalizes `2048`-dimensional embeddings (`F.normalize`), filters detections by confidence (`--conf 0.5`), and updates matched gallery vectors via exponential moving average (`0.9 / 0.1`) so individuals keep consistent IDs across cameras despite pose/lighting changes.
- **Structured Audit Outputs**: Automatically exports:
  - Per-camera annotated tracking videos (`output_reid/<cam_id>_output.mp4`)
  - Per-identity cropped image folders (`output_reid/person_<id>/<cam_id>_frame_<n>.jpg`)
  - Frame-level bounding box & camera ID log (`output_reid/person_log.csv`)
- **Market-1501 Training & Evaluation**:
  - `convert_market1501.py` converts raw Market-1501 splits into `ImageFolder` directories while filtering `-1` junk samples.
  - `train.py` trains the ResNet-50 classifier (`256×128`, `Adam lr=3e-4`, `40` epochs, `CrossEntropyLoss`).
  - `evaluate.py` computes standard Market-1501 **Rank-1**, **Rank-5**, and **mAP** metrics (excluding same-camera, same-ID gallery matches).

---

## Repository Structure

```text
├── video_reid_final.py        # Multi-camera YOLOv8 + ResNet-50 video Re-ID & logging
├── train.py                   # ResNet-50 Market-1501 training script
├── evaluate.py                # Market-1501 Rank-1 / Rank-5 / mAP evaluation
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

### 3. Evaluate on Market-1501
```bash
python evaluate.py
```

### 4. Run Cross-Camera Video Re-Identification
Place your trained weights at `reid_model.pth` (`yolov8n.pt` downloads automatically via Ultralytics), and pass one or more camera streams:
```bash
# Single camera (defaults to cam1:input.mp4)
python video_reid_final.py

# Multi-camera cross-matching
python video_reid_final.py --videos cam1:cam1.mp4 cam2:cam2.mp4 --threshold 0.7 --conf 0.5
```
Outputs are saved to `output_reid/` (`<cam_id>_output.mp4`, `person_log.csv` with `camera_id`, and `person_<id>/` crops), and cross-camera matched IDs are printed at the end.
