"""
Kelime listesi ve kelime örneklerinin (ham .npy dizileri) yüklenmesi.

data/words/word_list.csv     class_id,key,label
    class_id : AUTSL sınıf numarası; AUTSL'de olmayan kelimeler için boş bırakın
    key      : dosya/klasör adı (ascii, ör. ozur_dilemek)
    label    : ekranda görünen ad (ör. Özür dilerim)

data/words/autsl/<split>/<key>/<video>.npy        AUTSL'den çıkarılan diziler
data/words/own/<kişi>/<key>/<zaman>.npy           kendi kaydettiğimiz diziler
"""
import csv
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parents[2]
WORDS_DIR = BASE_DIR / "data" / "words"
WORD_LIST = WORDS_DIR / "word_list.csv"
AUTSL_DIR = WORDS_DIR / "autsl"
OWN_DIR = WORDS_DIR / "own"


@dataclass
class Word:
    key: str
    label: str
    class_id: int = None      # AUTSL sınıfı (yoksa None)


def load_word_list(path=WORD_LIST):
    words = []
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = row["key"].strip()
            if not key:
                continue
            cid = row.get("class_id", "").strip()
            words.append(Word(key=key, label=row.get("label", key).strip() or key,
                              class_id=int(cid) if cid else None))
    return words


@dataclass
class Sample:
    path: Path
    key: str
    source: str       # "autsl" | "own"
    group: str        # AUTSL: train/val/test bölümü, own: kişi adı
    person: str       # AUTSL: signerN, own: kişi adı

    def load(self):
        return np.load(self.path).astype(np.float32)


def find_samples(keys):
    keys = set(keys)
    samples = []
    for split_dir in sorted(AUTSL_DIR.glob("*")) if AUTSL_DIR.exists() else []:
        for f in sorted(split_dir.glob("*/*.npy")):
            if f.parent.name in keys:
                m = re.match(r"(signer\d+)", f.stem)
                samples.append(Sample(f, f.parent.name, "autsl", split_dir.name,
                                      m.group(1) if m else f.stem))
    for person_dir in sorted(OWN_DIR.glob("*")) if OWN_DIR.exists() else []:
        for f in sorted(person_dir.glob("*/*.npy")):
            if f.parent.name in keys:
                samples.append(Sample(f, f.parent.name, "own",
                                      person_dir.name, person_dir.name))
    return samples
