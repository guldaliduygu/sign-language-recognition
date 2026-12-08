import torch.nn as nn


class SignMLP(nn.Module):
    """126 landmark özelliği -> harf logitleri (softmax CrossEntropyLoss içinde)."""

    def __init__(self, in_dim, n_classes, hidden=(128, 64), p_drop=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden[0]),
            nn.ReLU(),
            nn.Dropout(p_drop),
            nn.Linear(hidden[0], hidden[1]),
            nn.ReLU(),
            nn.Dropout(p_drop),
            nn.Linear(hidden[1], n_classes),
        )

    def forward(self, x):
        return self.net(x)