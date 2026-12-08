"""
data/processed/ altındaki landmarks*.csv dosyalarını birleştirir.
Her dosya bir "kişi" sayılır:
    landmarks.csv       -> kişi "default"
    landmarks_ali.csv   -> kişi "ali"
(landmarks_backup.csv gibi 'backup' içeren dosyalar atlanır.)
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.landmarks import ALPHABET, N_FEATURES


def load_all(data_dir):
    frames = []
    for f in sorted(Path(data_dir).glob("landmarks*.csv")):
        if "backup" in f.stem:
            print(f"[atlandı] {f.name} (backup)")
            continue
        df = pd.read_csv(f)
        if df.shape[1] != N_FEATURES + 1 or df.columns[0] != "label":
            print(f"[atlandı] {f.name}: beklenen format değil "
                  f"({df.shape[1]} sütun)")
            continue
        person = f.stem.replace("landmarks_", "").replace("landmarks", "default")
        frames.append(df.copy().assign(person=person))

    if not frames:
        raise FileNotFoundError(f"{data_dir} içinde geçerli landmarks*.csv yok")
    return pd.concat(frames, ignore_index=True)


def class_list(labels):
    present = set(labels)
    ordered = [c for c in ALPHABET if c in present]
    extra = sorted(present - set(ALPHABET))
    return ordered + extra


def make_split(df, test_person=None, train_frac=0.70, val_frac=0.15):
    """
    Satırlar kayıt sırasıyla eklendiği için bölme KRONOLOJİKTİR
    (rastgele değil): ardışık, birbirine çok benzeyen kareler hem eğitime
    hem teste düşmesin.

    test_person=None  : her (kişi, harf) grubunda ilk %70 train,
                        sonraki %15 val, son %15 test.
    test_person="ali" : "ali"nin TÜM verisi test; diğerleri %85 train /
                        %15 val. Gerçek genelleme sonucu budur.
    """
    if test_person is not None and test_person not in set(df["person"]):
        raise ValueError(f"'{test_person}' bulunamadı. Mevcut kişiler: "
                         f"{sorted(set(df['person']))}")

    tr, va, te = [], [], []
    for (person, _label), g in df.groupby(["person", "label"], sort=False):
        idx = g.index.to_numpy()
        n = len(idx)
        if test_person is not None:
            if person == test_person:
                te += list(idx)
                continue
            n_tr = int(n * 0.85)
            tr += list(idx[:n_tr])
            va += list(idx[n_tr:])
        else:
            n_tr = int(n * train_frac)
            n_va = int(n * val_frac)
            tr += list(idx[:n_tr])
            va += list(idx[n_tr:n_tr + n_va])
            te += list(idx[n_tr + n_va:])
    return np.array(tr), np.array(va), np.array(te)