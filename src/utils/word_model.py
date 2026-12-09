import torch
import torch.nn as nn


class SignGRU(nn.Module):
    """
    Kelime işaretleri için dizi modeli.
    (B, T, F) -> kare başına doğrusal katman -> 2 katmanlı çift yönlü GRU
    -> zaman üzerinde ortalama + maksimum -> sınıf skorları
    """

    def __init__(self, in_dim, n_classes, hidden=128, layers=2, p_drop=0.3):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(),
            nn.Dropout(p_drop))
        self.gru = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True,
                          bidirectional=True, dropout=p_drop if layers > 1 else 0)
        self.head = nn.Sequential(nn.Dropout(p_drop), nn.Linear(4 * hidden, n_classes))

    def forward(self, x):
        h, _ = self.gru(self.proj(x))
        return self.head(torch.cat([h.mean(dim=1), h.amax(dim=1)], dim=1))
