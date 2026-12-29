# Cross-Camera Person Re-Identification (YOLOv8 + ResNet-50)

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-ee4c2c?logo=pytorch&logoColor=white)
![Detector](https://img.shields.io/badge/Detector-YOLOv8n-00FFFF)
![Backbone](https://img.shields.io/badge/ReID%20Backbone-ResNet--50-6f42c1)
![License](https://img.shields.io/badge/License-MIT-green)

An end-to-end **Cross-Camera Person Re-Identification (Re-ID)** system that combines **YOLOv8n** person detection with a **ResNet-50** appearance embedding model trained on **Market-1501**, maintaining consistent person IDs across non-overlapping camera streams via L2-normalized cosine similarity and exponential moving average (EMA) gallery updates.

---

## Problem & Motivation

Standard multi-object trackers rely on spatial motion cues (e.g., IoU overlap or Kalman filtering), which break down when a person exits one camera's field of view and re-enters another **non-overlapping camera** under different lighting, background, or viewpoint.

This system solves cross-camera handoff using **appearance-based metric representations**:
1. **Detection (`YOLOv8n`)**: Localizes `person` bounding boxes (`class 0`) above a configurable confidence threshold (`--conf 0.5`) to prevent background noise from entering the gallery.
2. **Representation (`ResNet-50`)**: Maps each `256 × 128` (2:1 full-body aspect ratio) person crop onto a **2048-dimensional L2-normalized unit hypersphere**.
3. **Cross-Camera Matching & EMA Adaptation**: Compares embeddings against a shared multi-camera gallery (`--threshold 0.7`) and updates matched identities via EMA so representations adapt smoothly across pose and illumination shifts.

---

## System Architecture

```mermaid
flowchart LR
    A["Camera Streams<br/>(cam1.mp4, cam2.mp4, ...)"] --> B["YOLOv8n Person Detector<br/>(class 0, conf ≥ 0.5)"]
    B --> C["Person Crop<br/>(256×128 RGB, ImageNet Norm)"]
    C --> D["ResNet-50 Backbone<br/>+ BatchNorm1d(2048)"]
    D --> E["L2-Normalized<br/>2048-d Embedding (f_t)"]
    E --> F{"Cosine Similarity<br/>vs. Shared Gallery (> 0.7)"}
    F -- "Match Found" --> G["Assign Existing ID<br/>EMA Update: norm(0.9·g + 0.1·f_t)"]
    F -- "No Match" --> H["Register New ID<br/>& Add to Shared Gallery"]
    G --> I["Per-Camera Annotated Video<br/>Per-ID Crops & person_log.csv"]
    H --> I
```

---

## Technical Deep-Dive

### 1. Embedding & Gallery Update (`video_reid_final.py`)
- **Normalization**: Both query crops and gallery embeddings are L2-normalized (`F.normalize(feat, p=2, dim=1)`), reducing cosine similarity to a single matrix dot product (`torch.mm(feat, gallery.T)`).
- **EMA Gallery Adaptation**: Rather than locking an identity to a single (potentially occluded or blurry) first frame, matched gallery vectors are updated with:
  $$g_t = \frac{\alpha \cdot g_{t-1} + (1 - \alpha) \cdot f_t}{\| \alpha \cdot g_{t-1} + (1 - \alpha) \cdot f_t \|_2}, \quad \alpha = 0.9$$
- **Cross-Camera Summary**: Tracks which `camera_id` streams each `person_id` appears in and reports all IDs matched across multiple cameras at completion.

### 2. Market-1501 Evaluation Protocol (`evaluate.py`)
- Evaluates `reid_model.pth` on `query_reid` vs. `gallery` splits using **Rank-1**, **Rank-5**, and **mean Average Precision (mAP)**.
- Parses camera IDs (`_c(\d+)s`) from Market-1501 filenames and **excludes same-person, same-camera gallery matches**, ensuring metrics reflect true **cross-camera** retrieval performance.

### 3. Modular Metric-Learning Components (`models/`, `losses/`, `datasets/`)
In addition to the standard cross-entropy training script (`train.py`), the repository includes modular building blocks for metric-learning extensions:
- `models/reid_model.py` — `ResNet-50` + `AdaptiveAvgPool2d(1)` + `BNNeck` + `512-d` normalized embedding projection.
- `losses/triplet_loss.py` — `TripletMarginLoss` (`margin=0.3`) for hard-separation in embedding space.
- `datasets/sampler.py` — `RandomIdentitySampler` for PK-style mini-batches (`P` identities × `K` instances).

---

## Configuration & Output Schema

| Component | Setting |
| :--- | :--- |
| **Input Resolution** | `256 × 128` RGB (2:1 full-body ratio) |
| **Training Optimizer** | `Adam` (`lr=3e-4`, `40` epochs, `batch_size=64`) |
| **Training Loss** | `CrossEntropyLoss` (ID classification) |
| **Detector Filter** | `YOLOv8n` (`class=0`, `--conf 0.5`) |
| **Matching Threshold** | Cosine similarity `--threshold 0.7` |
| **EMA Momentum** | `0.9` (`ema_alpha`) |

### Sample `output_reid/person_log.csv`
Every detection is logged with its camera stream, frame index, assigned global ID, and bounding box coordinates for downstream analytics (e.g., dwell time or trajectory reconstruction):

```csv
camera_id,frame,person_id,x1,y1,x2,y2
cam1,14,0,412,188,496,421
cam1,15,0,415,189,498,422
cam2,87,0,190,204,274,435
```

---

## Repository Structure

```text
├── video_reid_final.py        # Multi-camera YOLOv8 + ResNet-50 Re-ID & EMA gallery
├── train.py                   # ResNet-50 Market-1501 training script
├── evaluate.py                # Market-1501 Rank-1 / Rank-5 / mAP evaluation
├── convert_market1501.py      # Market-1501 dataset split organizer (filters -1 junk)
├── models/
│   └── reid_model.py          # ResNet-50 + GAP + BNNeck + 512-d projection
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
```bash
# Organize Market-1501 under datasets/market1501/
python convert_market1501.py

# Train ResNet-50 Re-ID model -> saves reid_model.pth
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
Outputs are saved to `output_reid/` (`<cam_id>_output.mp4`, `person_log.csv`, and `person_<id>/` crops), and cross-camera matched IDs are printed at the end.

---

## Future Roadmap
- Wire `TripletLoss` + `RandomIdentitySampler` into `train.py` for joint ID + metric-learning optimization
- Benchmark lightweight Re-ID backbones (e.g., **OSNet**) and export to **ONNX / TensorRT** for edge deployment
- Add an interactive **Streamlit** dashboard for uploading camera feeds and inspecting cross-camera trajectories
