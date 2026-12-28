import torch
import torch.nn as nn

class TripletLoss(nn.Module):
    def __init__(self, margin=0.3):
        super().__init__()
        self.loss = nn.TripletMarginLoss(margin=margin)

    def forward(self, features, labels):
        anchors, positives, negatives = [], [], []

        for i in range(len(labels)):
            pos = torch.where(labels == labels[i])[0]
            neg = torch.where(labels != labels[i])[0]

            if len(pos) > 1 and len(neg) > 0:
                anchors.append(features[i])
                positives.append(features[pos[1]])
                negatives.append(features[neg[0]])

        return self.loss(
            torch.stack(anchors),
            torch.stack(positives),
            torch.stack(negatives)
        )
