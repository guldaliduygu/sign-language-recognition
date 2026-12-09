"""
Kelime işaretleri: iskelet dizisi -> PyTorch GRU sınıflandırma.

Çalıştırma:
    python main.py train-words
    python main.py train-words --epochs 120
    python main.py train-words --test-person ali   # kendi verimizde ali tamamen test

Veri: data/words/autsl/<split>/... ve data/words/own/<kişi>/...
Bölme (kişiler asla karışmaz):
    AUTSL: train/val/test klasörleri olduğu gibi. val yoksa train'deki
           kişilerin ~%15'i doğrulamaya ayrılır.
    Kendi verimiz: --test-person verilirse o kişi test, diğerleri ~%70/15/15.

Çıktılar: models/word_gru.pt, models/word_curves.png, models/word_confusion_matrix.png
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.utils.holistic import FEATURE_DIM, SEQ_LEN, augment, prepare, trim_active
from src.utils.word_data import find_samples, load_word_list
from src.utils.word_model import SignGRU

SEED = 42
BATCH_SIZE = 64
LR = 1e-3
WEIGHT_DECAY = 1e-3
NOISE_STD = 0.01
MODEL_ARGS = {"hidden": 128, "layers": 2, "p_drop": 0.3}
MODEL_DIR = BASE_DIR / "models"


class SeqDataset(Dataset):
    def __init__(self, seqs, y, train=False, seed=SEED):
        self.seqs, self.y, self.train = seqs, y, train
        self.rng = np.random.default_rng(seed)
        if not train:                       # değerlendirme verisi sabit: önceden hazırla
            self.cache = [prepare(s) for s in seqs]

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        if self.train:
            x = prepare(augment(self.seqs[i], self.rng))
            x = x + self.rng.normal(0, NOISE_STD, x.shape).astype(np.float32)
        else:
            x = self.cache[i]
        return torch.from_numpy(x), self.y[i]


def split_samples(samples, test_person, rng):
    """Her örneğe 'train' / 'val' / 'test' atar (kişi bazında)."""
    split = {}
    autsl = [s for s in samples if s.source == "autsl"]
    own = [s for s in samples if s.source == "own"]

    has_val = any(s.group == "val" for s in autsl)
    train_signers = sorted({s.person for s in autsl if s.group == "train"})
    val_signers = set()
    if not has_val and train_signers:
        n = max(1, round(len(train_signers) * 0.15)) if len(train_signers) > 1 else 0
        val_signers = set(rng.choice(train_signers, size=n, replace=False)) if n else set()
    for s in autsl:
        if s.group in ("val", "test"):
            split[s.path] = s.group
        else:
            split[s.path] = "val" if s.person in val_signers else "train"

    for s in own:
        if test_person and s.person == test_person:
            split[s.path] = "test"
        else:
            r = rng.random()
            split[s.path] = "train" if r < 0.70 else ("val" if r < 0.85 else "test")
    return split


def run_epoch(model, loader, criterion, optimizer=None):
    model.train(optimizer is not None)
    total, correct, loss_sum = 0, 0, 0.0
    with torch.set_grad_enabled(optimizer is not None):
        for xb, yb in loader:
            out = model(xb)
            loss = criterion(out, yb)
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            loss_sum += loss.item() * len(yb)
            correct += (out.argmax(1) == yb).sum().item()
            total += len(yb)
    return loss_sum / max(total, 1), correct / max(total, 1)


def predict_all(model, loader):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for xb, yb in loader:
            ps.append(model(xb).argmax(1).numpy())
            ys.append(yb.numpy())
    return np.concatenate(ys), np.concatenate(ps)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--test-person", default=None)
    args = parser.parse_args()

    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    MODEL_DIR.mkdir(exist_ok=True)

    words = load_word_list()
    samples = find_samples([w.key for w in words])
    counts = Counter(s.key for s in samples)
    words = [w for w in words if counts[w.key] > 0]
    if len(words) < 2:
        raise SystemExit("En az 2 kelime için veri gerekli. Önce 'python main.py autsl' "
                         "veya 'python main.py collect-words' çalıştırın.")
    keys = [w.key for w in words]
    to_idx = {k: i for i, k in enumerate(keys)}

    split = split_samples(samples, args.test_person, rng)
    parts = {"train": ([], []), "val": ([], []), "test": ([], [])}
    skipped = 0
    for s in samples:
        seq = s.load()
        if len(seq) < 4 or (trim_active(seq) is None and s.source == "own"):
            skipped += 1
            continue
        parts[split[s.path]][0].append(seq)
        parts[split[s.path]][1].append(to_idx[s.key])

    print(f"Kelime: {len(keys)} | Örnek: {len(samples)} (atlanan {skipped})")
    for name, (xs, _) in parts.items():
        print(f"  {name:5s}: {len(xs)}")
    print("Kelime başına:", {w.label: counts[w.key] for w in words})
    if not parts["train"][0]:
        raise SystemExit("Eğitim verisi yok.")
    if not parts["val"][0]:
        print("UYARI: doğrulama verisi yok; eğitim verisi doğrulama için kullanılacak.")
        parts["val"] = parts["train"]
    if not parts["test"][0]:
        print("UYARI: test verisi yok; doğrulama verisi test için kullanılacak.")
        parts["test"] = parts["val"]

    def loader(name, train=False):
        xs, ys = parts[name]
        ds = SeqDataset(xs, np.array(ys, dtype=np.int64), train=train)
        return DataLoader(ds, batch_size=BATCH_SIZE if train else 256, shuffle=train)

    train_loader = loader("train", train=True)
    val_loader, test_loader = loader("val"), loader("test")

    model = SignGRU(in_dim=FEATURE_DIM, n_classes=len(keys), **MODEL_ARGS)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    hist = {"tr_loss": [], "tr_acc": [], "va_loss": [], "va_acc": []}
    best_val, best_state = -1.0, None
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = run_epoch(model, train_loader, criterion, optimizer)
        va_loss, va_acc = run_epoch(model, val_loader, criterion)
        scheduler.step()
        for k, v in zip(hist, (tr_loss, tr_acc, va_loss, va_acc)):
            hist[k].append(v)
        if va_acc > best_val:
            best_val = va_acc
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if epoch == 1 or epoch % 5 == 0:
            print(f"Epoch {epoch:3d} | train loss {tr_loss:.3f} acc {tr_acc:.3f}"
                  f" | val loss {va_loss:.3f} acc {va_acc:.3f}")

    model.load_state_dict(best_state)
    y_true, y_pred = predict_all(model, test_loader)
    test_acc = float((y_true == y_pred).mean())
    print(f"\nEn iyi val acc: {best_val:.3f} | TEST acc: {test_acc:.3f}")

    from sklearn.metrics import ConfusionMatrixDisplay, classification_report
    labels = [w.label for w in words]
    present = np.unique(np.concatenate([y_true, y_pred]))
    print(classification_report(y_true, y_pred, labels=present,
                                target_names=[labels[i] for i in present],
                                zero_division=0))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = range(1, args.epochs + 1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ep, hist["tr_loss"], label="train")
    ax[0].plot(ep, hist["va_loss"], label="val")
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(ep, hist["tr_acc"], label="train")
    ax[1].plot(ep, hist["va_acc"], label="val")
    ax[1].set_title("Accuracy"); ax[1].set_xlabel("epoch"); ax[1].legend()
    fig.tight_layout()
    fig.savefig(MODEL_DIR / "word_curves.png", dpi=150)

    fig2, ax2 = plt.subplots(figsize=(10, 10))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, labels=present, display_labels=[labels[i] for i in present],
        ax=ax2, colorbar=False, xticks_rotation=60)
    ax2.set_title("Kelime confusion matrix (test)")
    fig2.tight_layout()
    fig2.savefig(MODEL_DIR / "word_confusion_matrix.png", dpi=150)

    torch.save({"state_dict": best_state, "classes": keys, "labels": labels,
                "in_dim": FEATURE_DIM, "seq_len": SEQ_LEN, "model_args": MODEL_ARGS,
                "test_acc": test_acc},
               MODEL_DIR / "word_gru.pt")
    print("Kaydedildi:", MODEL_DIR / "word_gru.pt")


if __name__ == "__main__":
    main()
