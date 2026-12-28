import os
from PIL import Image
from torch.utils.data import Dataset

class ReIDDataset(Dataset):
    def __init__(self, root, transform=None):
        self.root = root
        self.transform = transform
        self.samples = []

        for img_name in os.listdir(root):
            if not img_name.endswith('.jpg'):
                continue

            pid = int(img_name.split('_')[0])  # identity
            img_path = os.path.join(root, img_name)
            self.samples.append((img_path, pid))

        self.pids = sorted(set(pid for _, pid in self.samples))
        self.pid2label = {pid: i for i, pid in enumerate(self.pids)}

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, pid = self.samples[idx]
        img = Image.open(img_path).convert('RGB')

        if self.transform:
            img = self.transform(img)

        label = self.pid2label[pid]
        return img, label
