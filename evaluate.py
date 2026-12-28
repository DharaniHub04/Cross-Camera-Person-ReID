import argparse
import os
import re

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm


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


class MarketEvalDataset(Dataset):
    """Loads Market-1501 query or gallery images organized by person ID folders."""

    CAM_RE = re.compile(r"_c(\d+)s")

    def __init__(self, root_dir, transform):
        self.samples = []
        for pid_folder in sorted(os.listdir(root_dir)):
            folder_path = os.path.join(root_dir, pid_folder)
            if not os.path.isdir(folder_path):
                continue
            pid = int(pid_folder)
            for fname in os.listdir(folder_path):
                if not fname.lower().endswith(".jpg"):
                    continue
                match = self.CAM_RE.search(fname)
                cam_id = int(match.group(1)) if match else -1
                self.samples.append((os.path.join(folder_path, fname), pid, cam_id))
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, pid, cam_id = self.samples[idx]
        img = Image.open(path).convert("RGB")
        return self.transform(img), pid, cam_id


def extract_features(model, loader, device):
    feats, pids, cams = [], [], []
    with torch.no_grad():
        for imgs, batch_pids, batch_cams in tqdm(loader, desc="Extracting features"):
            emb = model(imgs.to(device)).cpu()
            feats.append(emb)
            pids.extend(batch_pids.tolist())
            cams.extend(batch_cams.tolist())
    return torch.cat(feats, dim=0), np.array(pids), np.array(cams)


def compute_cmc_map(q_feats, q_pids, q_cams, g_feats, g_pids, g_cams):
    """Compute Rank-1, Rank-5, and mAP following standard Market-1501 protocol."""
    sim_matrix = torch.mm(q_feats, g_feats.T).numpy()
    num_q = len(q_pids)
    all_ap = []
    cmc = np.zeros(len(g_pids))
    valid_queries = 0

    for i in range(num_q):
        order = np.argsort(-sim_matrix[i])
        g_pid_ordered = g_pids[order]
        g_cam_ordered = g_cams[order]

        # Exclude gallery images from the exact same person AND same camera
        remove = (g_pid_ordered == q_pids[i]) & (g_cam_ordered == q_cams[i])
        keep = ~remove
        matches = (g_pid_ordered[keep] == q_pids[i]).astype(np.int32)

        if not np.any(matches):
            continue

        valid_queries += 1
        first_hit = np.argmax(matches)
        cmc[first_hit:] += 1

        cum_matches = np.cumsum(matches)
        precisions = cum_matches / (np.arange(len(matches)) + 1)
        all_ap.append((precisions * matches).sum() / matches.sum())

    cmc = cmc / max(1, valid_queries)
    mAP = float(np.mean(all_ap)) if all_ap else 0.0
    return cmc[0] * 100, cmc[4] * 100, mAP * 100


def main():
    parser = argparse.ArgumentParser(description="Evaluate Re-ID model on Market-1501")
    parser.add_argument("--query", default="datasets/market1501/query_reid")
    parser.add_argument("--gallery", default="datasets/market1501/gallery")
    parser.add_argument("--model", default="reid_model.pth")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    transform = transforms.Compose([
        transforms.Resize((256, 128)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    q_loader = DataLoader(MarketEvalDataset(args.query, transform), batch_size=args.batch_size, num_workers=4)
    g_loader = DataLoader(MarketEvalDataset(args.gallery, transform), batch_size=args.batch_size, num_workers=4)

    model = ReIDFeatureExtractor().to(device)
    model.load_state_dict(torch.load(args.model, map_location=device), strict=False)
    model.eval()

    q_feats, q_pids, q_cams = extract_features(model, q_loader, device)
    g_feats, g_pids, g_cams = extract_features(model, g_loader, device)

    r1, r5, mAP = compute_cmc_map(q_feats, q_pids, q_cams, g_feats, g_pids, g_cams)
    print(f"Market-1501 Evaluation -> Rank-1: {r1:.2f}% | Rank-5: {r5:.2f}% | mAP: {mAP:.2f}%")


if __name__ == "__main__":
    main()
