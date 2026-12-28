import torch
import torch.nn as nn
import torchvision.models as models

class ReIDModel(nn.Module):
    def __init__(self, num_classes, feat_dim=512):
        super().__init__()

        base = models.resnet50(pretrained=True)
        self.backbone = nn.Sequential(*list(base.children())[:-2])

        self.gap = nn.AdaptiveAvgPool2d(1)
        self.bn = nn.BatchNorm1d(2048)
        self.bn.bias.requires_grad_(False)

        self.fc = nn.Linear(2048, feat_dim)
        self.classifier = nn.Linear(feat_dim, num_classes)

    def forward(self, x):
        x = self.backbone(x)
        x = self.gap(x).flatten(1)
        x = self.bn(x)

        feat = self.fc(x)
        feat = nn.functional.normalize(feat)

        logits = self.classifier(feat)
        return logits, feat
