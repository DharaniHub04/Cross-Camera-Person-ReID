import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models, transforms
from tqdm import tqdm
import os



class ReIDModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        self.backbone.fc = nn.Identity()

        self.bn = nn.BatchNorm1d(2048)
        self.classifier = nn.Linear(2048, num_classes)

    def forward(self, x):
        feat = self.backbone(x)
        feat = self.bn(feat)
        logits = self.classifier(feat)
        return feat, logits



def main():

    DATA_DIR = "datasets/market1501/train"
    BATCH_SIZE = 64
    EPOCHS = 40
    LR = 3e-4

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    transform = transforms.Compose([
        transforms.Resize((256, 128)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],
                             [0.229,0.224,0.225])
    ])

    from torchvision.datasets import ImageFolder
    dataset = ImageFolder(DATA_DIR, transform=transform)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=4,   # Now safe
        pin_memory=True
    )

    num_classes = len(dataset.classes)
    print("Train IDs:", num_classes)

    model = ReIDModel(num_classes).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0

        for imgs, labels in tqdm(loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):

            imgs = imgs.to(device)
            labels = labels.to(device)

            _, logits = model(imgs)
            loss = criterion(logits, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        epoch_loss = running_loss / len(loader)
        print(f"Epoch {epoch+1}: Avg Loss {epoch_loss:.4f}")


    torch.save(model.state_dict(), "reid_model.pth")
    print("Model saved.")



if __name__ == "__main__":
    main()
