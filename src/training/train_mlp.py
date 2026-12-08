"""
Landmark (126 özellik) -> PyTorch MLP ile TİD harf sınıflandırma.

Çalıştırma:
    python main.py train                       # kronolojik %70/15/15 bölme
    python main.py train --test-person ali     # ali'nin verisi tamamen test
    python main.py train --rf                  # aynı bölmede RandomForest da

Çıktılar: models/sign_mlp.pt, models/curves.png, models/confusion_matrix.png
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, ConfusionMatrixDisplay

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.utils.data import load_all, make_split, class_list
from src.utils.model import SignMLP

SEED = 42
BATCH_SIZE = 32
LR = 1e-3
WEIGHT_DECAY = 1e-4
NOISE_STD = 0.02   # eğitimde girdiye eklenen Gauss gürültüsü (veri artırma)

DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"


class LandmarkDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.X[i], self.y[i]


def run_epoch(model, loader, criterion, optimizer=None):
    """optimizer verilirse eğitim, verilmezse değerlendirme."""
    training = optimizer is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0

    with torch.set_grad_enabled(training):
        for xb, yb in loader:
            if training and NOISE_STD > 0:
                xb = xb + NOISE_STD * torch.randn_like(xb)
            logits = model(xb)
            loss = criterion(logits, yb)

            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * len(yb)
            correct += (logits.argmax(dim=1) == yb).sum().item()
            n += len(yb)

    return total_loss / n, correct / n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-person", default=None)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--rf", action="store_true",
                        help="aynı bölmede RandomForest taban çizgisini de çalıştır")
    args = parser.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    MODEL_DIR.mkdir(exist_ok=True)

    df = load_all(DATA_DIR)
    classes = class_list(df["label"])
    to_idx = {c: i for i, c in enumerate(classes)}

    X = df.drop(columns=["label", "person"]).to_numpy(dtype=np.float32)
    y = df["label"].map(to_idx).to_numpy(dtype=np.int64)

    tr, va, te = make_split(df, test_person=args.test_person)
    print("Kişiler:", df["person"].value_counts().to_dict())
    print(f"Örnek: {len(y)} | Sınıf: {len(classes)} | "
          f"train {len(tr)} / val {len(va)} / test {len(te)}")
    if args.test_person is None and df["person"].nunique() == 1:
        print("UYARI: tek kişinin verisi var. Bu sonuç gerçek genellemeyi "
              "göstermez; --test-person için farklı kişiden veri toplayın.")

    train_loader = DataLoader(LandmarkDataset(X[tr], y[tr]),
                              batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(LandmarkDataset(X[va], y[va]), batch_size=256)
    test_loader = DataLoader(LandmarkDataset(X[te], y[te]), batch_size=256)

    model = SignMLP(in_dim=X.shape[1], n_classes=len(classes))
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR,
                                 weight_decay=WEIGHT_DECAY)

    hist = {"tr_loss": [], "va_loss": [], "tr_acc": [], "va_acc": []}
    best_val, best_state = -1.0, None

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer)
        va_loss, va_acc = run_epoch(model, val_loader, criterion)
        for k, v in zip(hist, (tr_loss, va_loss, tr_acc, va_acc)):
            hist[k].append(v)

        if va_acc > best_val:
            best_val = va_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 10 == 0:
            print(f"Epoch {epoch:3d} | train loss {tr_loss:.4f} acc {tr_acc:.3f}"
                  f" | val loss {va_loss:.4f} acc {va_acc:.3f}")

    # Test seti yalnızca burada, en iyi ağırlıklarla bir kez kullanılır
    model.load_state_dict(best_state)
    _, test_acc = run_epoch(model, test_loader, criterion)
    print(f"\nEn iyi val acc: {best_val:.3f} | MLP TEST acc: {test_acc:.3f}")

    model.eval()
    with torch.no_grad():
        preds = model(torch.from_numpy(X[te])).argmax(dim=1).numpy()

    present = np.unique(np.concatenate([y[te], preds]))
    names = [classes[i] for i in present]
    print(classification_report(y[te], preds, labels=present,
                                target_names=names, zero_division=0))

    if args.rf:
        from sklearn.ensemble import RandomForestClassifier
        rf = RandomForestClassifier(n_estimators=200, random_state=SEED)
        rf.fit(X[tr], y[tr])
        rf_acc = (rf.predict(X[te]) == y[te]).mean()
        print(f"RandomForest TEST acc (aynı bölme): {rf_acc:.3f}")

    # ---- grafikler
    ep = range(1, args.epochs + 1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ep, hist["tr_loss"], label="train")
    ax[0].plot(ep, hist["va_loss"], label="val")
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(ep, hist["tr_acc"], label="train")
    ax[1].plot(ep, hist["va_acc"], label="val")
    ax[1].set_title("Accuracy"); ax[1].set_xlabel("epoch"); ax[1].legend()
    fig.tight_layout()
    fig.savefig(MODEL_DIR / "curves.png", dpi=150)

    fig2, ax2 = plt.subplots(figsize=(10, 10))
    ConfusionMatrixDisplay.from_predictions(
        y[te], preds, labels=present, display_labels=names,
        ax=ax2, colorbar=False)
    ax2.set_title("Confusion matrix (test)")
    fig2.tight_layout()
    fig2.savefig(MODEL_DIR / "confusion_matrix.png", dpi=150)

    torch.save({"state_dict": best_state,
                "classes": classes,
                "in_dim": int(X.shape[1])},
               MODEL_DIR / "sign_mlp.pt")
    print("Kaydedildi:", MODEL_DIR / "sign_mlp.pt")


if __name__ == "__main__":
    main()