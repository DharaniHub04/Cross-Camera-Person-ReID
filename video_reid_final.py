import argparse
import csv
import os
from collections import defaultdict

import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from ultralytics import YOLO


class ReIDFeatureExtractor(nn.Module):
    """ResNet-50 backbone with BatchNorm1d neck for L2-normalized Re-ID embeddings."""

    def __init__(self):
        super().__init__()
        self.backbone = models.resnet50(weights=None)
        self.backbone.fc = nn.Identity()
        self.bn = nn.BatchNorm1d(2048)

    def forward(self, x):
        feat = self.backbone(x)
        feat = self.bn(feat)
        return F.normalize(feat, p=2, dim=1)


def parse_video_specs(video_args):
    """Parse 'cam_id:path' or bare 'path' arguments into (camera_id, path) tuples."""
    specs = []
    for idx, item in enumerate(video_args, start=1):
        if ":" in item and not (len(item) > 1 and item[1] == ":" and item.count(":") == 1):
            cam_id, path = item.split(":", 1)
        else:
            cam_id, path = f"cam{idx}", item
        specs.append((cam_id, path))
    return specs


def build_transform():
    return transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((256, 128)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def process_camera_stream(
    cam_id,
    video_path,
    detector,
    reid_model,
    transform,
    device,
    output_dir,
    csv_writer,
    identity_features,
    identity_ids,
    person_cameras,
    next_id,
    similarity_threshold,
    conf_threshold,
    ema_alpha=0.9,
):
    """Run person detection + cross-camera Re-ID on a single camera video stream."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[WARN] Could not open video for {cam_id}: {video_path}")
        return next_id

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    video_out_path = os.path.join(output_dir, f"{cam_id}_output.mp4")
    out = cv2.VideoWriter(video_out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    frame_number = 0
    print(f"[INFO] Processing {cam_id}: {video_path}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_number += 1
        results = detector(frame, verbose=False)[0]

        for box in results.boxes:
            if int(box.cls[0]) != 0 or float(box.conf[0]) < conf_threshold:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            person_crop = frame[max(0, y1):max(0, y2), max(0, x1):max(0, x2)]
            if person_crop.size == 0:
                continue

            img = transform(person_crop).unsqueeze(0).to(device)
            with torch.no_grad():
                feat = reid_model(img)

            assigned_id = None
            if identity_features:
                gallery = torch.cat(identity_features, dim=0)
                similarity = torch.mm(feat, gallery.T)
                max_sim, idx = similarity.max(dim=1)
                if max_sim.item() > similarity_threshold:
                    match_idx = idx.item()
                    assigned_id = identity_ids[match_idx]
                    # EMA update so the gallery embedding adapts across poses/lighting
                    updated = ema_alpha * identity_features[match_idx] + (1.0 - ema_alpha) * feat
                    identity_features[match_idx] = F.normalize(updated, p=2, dim=1)

            if assigned_id is None:
                assigned_id = next_id
                identity_features.append(feat)
                identity_ids.append(next_id)
                os.makedirs(os.path.join(output_dir, f"person_{assigned_id}"), exist_ok=True)
                next_id += 1

            person_cameras[assigned_id].add(cam_id)

            img_path = os.path.join(
                output_dir,
                f"person_{assigned_id}",
                f"{cam_id}_frame_{frame_number}.jpg",
            )
            cv2.imwrite(img_path, person_crop)
            csv_writer.writerow([cam_id, frame_number, assigned_id, x1, y1, x2, y2])

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"{cam_id} | ID {assigned_id}",
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )

        out.write(frame)

    cap.release()
    out.release()
    print(f"[INFO] Finished {cam_id} -> {video_out_path}")
    return next_id


def main():
    parser = argparse.ArgumentParser(description="Cross-Camera Person Re-Identification")
    parser.add_argument(
        "--videos",
        nargs="+",
        default=["cam1:input.mp4"],
        help="Camera video specs as cam_id:path (e.g. cam1:v1.mp4 cam2:v2.mp4)",
    )
    parser.add_argument("--model", default="reid_model.pth", help="Path to trained Re-ID weights")
    parser.add_argument("--yolo", default="yolov8n.pt", help="Path to YOLOv8 weights")
    parser.add_argument("--output", default="output_reid", help="Output directory")
    parser.add_argument("--threshold", type=float, default=0.7, help="Cosine similarity threshold")
    parser.add_argument("--conf", type=float, default=0.5, help="YOLO person detection confidence threshold")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.output, exist_ok=True)

    print("[INFO] Loading YOLO...")
    detector = YOLO(args.yolo)

    print("[INFO] Loading ReID model...")
    reid_model = ReIDFeatureExtractor().to(device)
    state_dict = torch.load(args.model, map_location=device)
    reid_model.load_state_dict(state_dict, strict=False)
    reid_model.eval()

    transform = build_transform()
    video_specs = parse_video_specs(args.videos)

    csv_path = os.path.join(args.output, "person_log.csv")
    identity_features = []
    identity_ids = []
    person_cameras = defaultdict(set)
    next_id = 0

    with open(csv_path, "w", newline="") as csv_file:
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(["camera_id", "frame", "person_id", "x1", "y1", "x2", "y2"])

        for cam_id, video_path in video_specs:
            next_id = process_camera_stream(
                cam_id=cam_id,
                video_path=video_path,
                detector=detector,
                reid_model=reid_model,
                transform=transform,
                device=device,
                output_dir=args.output,
                csv_writer=csv_writer,
                identity_features=identity_features,
                identity_ids=identity_ids,
                person_cameras=person_cameras,
                next_id=next_id,
                similarity_threshold=args.threshold,
                conf_threshold=args.conf,
            )

    cross_cam = {pid: sorted(cams) for pid, cams in person_cameras.items() if len(cams) > 1}
    print(f"[INFO] Total unique IDs: {next_id}")
    print(f"[INFO] Cross-camera matched IDs: {cross_cam}")
    print(f"[INFO] Output saved to: {args.output}")


if __name__ == "__main__":
    main()
