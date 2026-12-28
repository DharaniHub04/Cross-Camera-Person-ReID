import os
import cv2
import csv
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from ultralytics import YOLO

# =========================
# CONFIG
# =========================

VIDEO_PATH = "input.mp4"
MODEL_PATH = "reid_model.pth"
OUTPUT_DIR = "output_reid"

SIMILARITY_THRESHOLD = 0.7
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# =========================
# ReID MODEL
# =========================

class ReIDFeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = models.resnet50(weights=None)
        self.backbone.fc = nn.Identity()
        self.bn = nn.BatchNorm1d(2048)

    def forward(self, x):
        feat = self.backbone(x)
        feat = self.bn(feat)
        feat = F.normalize(feat, p=2, dim=1)
        return feat

# =========================
# LOAD MODELS
# =========================

print("[INFO] Loading YOLO...")
detector = YOLO("yolov8n.pt")

print("[INFO] Loading ReID model...")
reid_model = ReIDFeatureExtractor().to(DEVICE)
state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
reid_model.load_state_dict(state_dict, strict=False)
reid_model.eval()

# =========================
# IMAGE TRANSFORM
# =========================

transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((256,128)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],
                         [0.229,0.224,0.225])
])

# =========================
# VIDEO SETUP
# =========================

cap = cv2.VideoCapture(VIDEO_PATH)

fps = int(cap.get(cv2.CAP_PROP_FPS))
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

video_out_path = os.path.join(OUTPUT_DIR,"output_video.mp4")
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(video_out_path,fourcc,fps,(w,h))

# =========================
# CSV LOG
# =========================

csv_path = os.path.join(OUTPUT_DIR,"person_log.csv")
csv_file = open(csv_path,"w",newline="")
csv_writer = csv.writer(csv_file)

csv_writer.writerow([
    "frame",
    "person_id",
    "x1","y1","x2","y2"
])

# =========================
# TRACKING MEMORY
# =========================

identity_features = []
identity_ids = []
next_id = 0

frame_number = 0

print("[INFO] Processing video...")

# =========================
# MAIN LOOP
# =========================

while True:

    ret, frame = cap.read()
    if not ret:
        break

    frame_number += 1

    results = detector(frame)[0]

    for box in results.boxes:

        cls = int(box.cls[0])

        if cls != 0:
            continue

        x1,y1,x2,y2 = map(int,box.xyxy[0])

        person_crop = frame[y1:y2,x1:x2]

        if person_crop.size == 0:
            continue

        img = transform(person_crop).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            feat = reid_model(img)

        assigned_id = None

        # =========================
        # MATCH EXISTING PERSON
        # =========================

        if len(identity_features) > 0:

            gallery = torch.cat(identity_features,dim=0)
            similarity = torch.mm(feat,gallery.T)

            max_sim,idx = similarity.max(dim=1)

            if max_sim.item() > SIMILARITY_THRESHOLD:
                assigned_id = identity_ids[idx.item()]

        # =========================
        # NEW PERSON
        # =========================

        if assigned_id is None:

            assigned_id = next_id

            identity_features.append(feat)
            identity_ids.append(next_id)

            os.makedirs(
                os.path.join(OUTPUT_DIR,f"person_{assigned_id}"),
                exist_ok=True
            )

            next_id += 1

        # =========================
        # SAVE PERSON IMAGE
        # =========================

        person_folder = os.path.join(
            OUTPUT_DIR,
            f"person_{assigned_id}"
        )

        img_path = os.path.join(
            person_folder,
            f"frame_{frame_number}.jpg"
        )

        cv2.imwrite(img_path,person_crop)

        # =========================
        # CSV ENTRY
        # =========================

        csv_writer.writerow([
            frame_number,
            assigned_id,
            x1,y1,x2,y2
        ])

        # =========================
        # DRAW BOX
        # =========================

        cv2.rectangle(
            frame,
            (x1,y1),
            (x2,y2),
            (0,255,0),
            2
        )

        cv2.putText(
            frame,
            f"ID {assigned_id}",
            (x1,y1-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0,255,0),
            2
        )

    out.write(frame)

# =========================
# CLEANUP
# =========================

cap.release()
out.release()
csv_file.close()

print("[INFO] Video processing complete")
print("[INFO] Output saved to:",OUTPUT_DIR)