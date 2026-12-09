"""
Hazır MediaPipe işlenmiş AUTSL CSV dosyalarını projenin formatına çevirir.

Çalıştırma:
    python main.py import-csv D:/indirilenler/mediapipe_output_0-5.csv D:/.../mediapipe_output_0_50.csv

Beklenen CSV sütunları:
    Video_ID, Frame, Pose_{11..16}_{X,Y,Z}, LeftHand_{0..20}_{X,Y,Z},
    RightHand_{0..20}_{X,Y,Z}, Class
    - Video_ID: train_video12 / eval_video3 / test_video7 (+ isteğe bağlı ek)
    - Class:    AUTSL sınıf numarası (data/words/autsl_sign_list.csv)
    - eksik el: boş hücre (NaN)

Aynı sınıf birden fazla dosyada varsa, kareleri seyreltilmemiş (tam kare hızlı)
olan dosya kullanılır; aynı videoların iki kez sayılmasını önler.
Varsayılan olarak dosyadaki TÜM sınıflar çevrilir; böylece word_list.csv
değiştirildiğinde yeniden çevirmek gerekmez.

Çıktı: data/words/autsl/<train|val|test>/<key>/<dosya>_<Video_ID>.npy  (T, 48, 3)
"""
import argparse
import csv
import re
import shutil
import sys
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.utils.holistic import LH, N_POINTS, N_POSE, POSE_IDX, RH, fix_handedness
from src.utils.word_data import AUTSL_DIR, WORDS_DIR

SPLITS = {"train": "train", "eval": "val", "val": "val", "test": "test"}


def autsl_names():
    with open(WORDS_DIR / "autsl_sign_list.csv", encoding="utf-8") as f:
        return {int(r["ClassId"]): r["TR"] for r in csv.DictReader(f)}


def coord_columns():
    cols = [f"Pose_{i}_{a}" for i in POSE_IDX for a in "XYZ"]
    for side in ("LeftHand", "RightHand"):
        cols += [f"{side}_{i}_{a}" for i in range(21) for a in "XYZ"]
    return cols


def scan(path):
    """Dosyadaki sınıflar ve kare adımı (1 = seyreltilmemiş)."""
    import pandas as pd
    df = pd.read_csv(path, usecols=["Video_ID", "Frame", "Class"])
    step = df.groupby("Video_ID")["Frame"].diff().median()
    return set(df["Class"].unique().tolist()), float(step if step == step else 1)


def convert(path, classes, names, tag):
    import pandas as pd
    cols = coord_columns()
    header = pd.read_csv(path, nrows=0).columns
    missing = [c for c in ["Video_ID", "Frame", "Class", *cols] if c not in header]
    if missing:
        raise SystemExit(f"{path.name}: beklenen sütunlar yok: {missing[:5]} ...")

    df = pd.read_csv(path, usecols=["Video_ID", "Frame", "Class", *cols],
                     dtype={c: np.float32 for c in cols})
    df = df[df["Class"].isin(classes)]
    n_ok, n_bad = 0, 0
    for vid, g in df.groupby("Video_ID", sort=False):
        m = re.match(r"(train|eval|val|test)_", str(vid))
        if not m:
            n_bad += 1
            continue
        g = g.sort_values("Frame")
        coords = g[cols].to_numpy(np.float32).reshape(len(g), -1, 3)
        # CSV düzeni: [6 vücut][LeftHand 21][RightHand 21] = projenin ham düzeniyle aynı
        seq = np.full((len(g), N_POINTS, 3), np.nan, dtype=np.float32)
        seq[:, :N_POSE] = coords[:, :N_POSE]
        seq[:, LH] = coords[:, N_POSE:N_POSE + 21]
        seq[:, RH] = coords[:, N_POSE + 21:]
        seq = fix_handedness(seq)          # el etiketleri kişinin kendi sol/sağına

        key = names[int(g["Class"].iloc[0])]
        out = AUTSL_DIR / SPLITS[m.group(1)] / key / f"{tag}_{vid}.npy"
        out.parent.mkdir(parents=True, exist_ok=True)
        np.save(out, seq.astype(np.float16))
        n_ok += 1
    return n_ok, n_bad


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", nargs="+", help="MediaPipe CSV dosyaları")
    parser.add_argument("--only-word-list", action="store_true",
                        help="sadece word_list.csv'deki sınıfları çevir")
    args = parser.parse_args()

    names = autsl_names()
    files = [Path(p) for p in args.csv]
    info = {}
    for f in files:
        cls, step = scan(f)
        info[f] = (cls, step)
        print(f"{f.name}: {len(cls)} sınıf ({min(cls)}-{max(cls)}), kare adımı {step:g}")

    wanted = None
    if args.only_word_list:
        from src.utils.word_data import load_word_list
        wanted = {w.class_id for w in load_word_list() if w.class_id is not None}

    # her sınıf için en yoğun (en küçük kare adımlı) dosyayı seç
    owner = {}
    for f in sorted(files, key=lambda f: info[f][1]):
        for c in info[f][0]:
            if (wanted is None or c in wanted) and c not in owner:
                owner[c] = f

    # bu sınıfların eski çıktıları silinir (başka dosyadan gelmiş olabilir)
    for c in owner:
        for split_dir in AUTSL_DIR.glob("*"):
            shutil.rmtree(split_dir / names[c], ignore_errors=True)

    for f in files:
        classes = sorted(c for c, o in owner.items() if o == f)
        if not classes:
            print(f"{f.name}: atlandı (sınıfları daha yoğun bir dosyadan alındı)")
            continue
        tag = re.sub(r"\W", "", f.stem.replace("mediapipe_output", "mp")) or "csv"
        print(f"{f.name}: {len(classes)} sınıf çevriliyor...")
        ok, bad = convert(f, set(classes), names, tag)
        print(f"  {ok} video kaydedildi" + (f", {bad} tanınmayan Video_ID" if bad else ""))

    print("\nÇıktı:", AUTSL_DIR)
    for split_dir in sorted(AUTSL_DIR.glob("*")):
        n = len(list(split_dir.glob("*/*.npy")))
        print(f"  {split_dir.name}: {n} video, {len(list(split_dir.glob('*')))} kelime")


if __name__ == "__main__":
    main()
