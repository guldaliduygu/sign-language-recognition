"""
AUTSL videolarından, word_list.csv'deki kelimeler için iskelet dizisi çıkarır.

Çalıştırma:
    python main.py autsl --videos D:/AUTSL/train --labels D:/AUTSL/train_labels.csv
    python main.py autsl --videos D:/AUTSL/val   --labels D:/AUTSL/val_labels.csv  --split val
    python main.py autsl --videos D:/AUTSL/test  --labels D:/AUTSL/test_labels.csv --split test

Seçenekler:
    --workers 4        paralel işlem sayısı (varsayılan: çekirdek sayısı - 1)
    --limit 20         kelime başına en fazla bu kadar video (hızlı deneme için)
    --list-files f.txt sadece gereken video adlarını dosyaya yazar (zip'ten
                       seçerek çıkarmak için: 7z x train.zip -o<klasör> @f.txt)

Çıktı: data/words/autsl/<split>/<key>/<video>.npy   (T, 48, 3) float16, eksik = NaN
Yarıda kalırsa tekrar çalıştırın: hazır olan dosyalar atlanır.
"""
import argparse
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.utils.word_data import AUTSL_DIR, load_word_list

_holistic = None


def read_labels(path):
    """AUTSL etiket dosyası: 'signer0_sample1,12' satırları (başlık olabilir)."""
    labels = {}
    with open(path, encoding="utf-8-sig") as f:
        for row in csv.reader(f):
            if len(row) < 2:
                continue
            try:
                labels[row[0].strip()] = int(row[1])
            except ValueError:
                continue          # başlık satırı
    return labels


def index_videos(folder):
    """{'signer0_sample1': yol} - renkli videolar (derinlik videoları atlanır)."""
    found = {}
    for p in Path(folder).rglob("*.mp4"):
        stem = p.stem
        if stem.endswith("_depth"):
            continue
        found[stem.removesuffix("_color")] = p
    return found


def _init_worker():
    global _holistic
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    from src.utils.holistic import create_holistic
    _holistic = create_holistic()


def process_video(video_path, out_path):
    import cv2
    from src.utils.holistic import extract_raw

    global _holistic
    if _holistic is None:
        _init_worker()

    cap = cv2.VideoCapture(str(video_path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = _holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        frames.append(extract_raw(res))
    cap.release()

    # Bir sonraki videoda izleme önceki videodan devam etmesin
    _holistic.close()
    _holistic = None

    if not frames:
        return out_path, 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp.npy")
    np.save(tmp, np.stack(frames).astype(np.float16))
    tmp.replace(out_path)
    return out_path, len(frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", required=True, help="AUTSL etiket CSV dosyası")
    parser.add_argument("--videos", help="videoların bulunduğu klasör")
    parser.add_argument("--split", default="train", help="train / val / test")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--list-files", default=None)
    args = parser.parse_args()

    words = [w for w in load_word_list() if w.class_id is not None]
    by_class = {w.class_id: w for w in words}
    labels = read_labels(args.labels)

    wanted = {}                               # video -> Word
    per_class = {}
    for name, cid in sorted(labels.items()):
        if cid in by_class:
            if args.limit and per_class.get(cid, 0) >= args.limit:
                continue
            per_class[cid] = per_class.get(cid, 0) + 1
            wanted[name] = by_class[cid]

    print(f"{len(words)} kelime, {len(wanted)} video seçildi "
          f"(etiket dosyasında toplam {len(labels)}).")
    missing_words = [w.label for w in words if w.class_id not in per_class]
    if missing_words:
        print("Bu etiket dosyasında hiç örneği olmayan kelimeler:", ", ".join(missing_words))

    if args.list_files:
        with open(args.list_files, "w", encoding="utf-8") as f:
            for name in wanted:
                f.write(f"*{name}_color.mp4\n")
        print("Dosya listesi yazıldı:", args.list_files)
        return

    if not args.videos:
        parser.error("--videos gerekli (ya da --list-files kullanın)")

    videos = index_videos(args.videos)
    out_dir = AUTSL_DIR / args.split
    jobs, not_found = [], 0
    for name, word in wanted.items():
        out = out_dir / word.key / f"{name}.npy"
        if out.exists():
            continue
        if name not in videos:
            not_found += 1
            continue
        jobs.append((videos[name], out))

    done_before = len(wanted) - len(jobs) - not_found
    print(f"Hazır: {done_before} | İşlenecek: {len(jobs)} | Videosu bulunamayan: {not_found}")
    if not jobs:
        return

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as ex:
        futures = [ex.submit(process_video, v, o) for v, o in jobs]
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                out, n = fut.result()
                if n == 0:
                    print(f"  [boş] {out.name}")
            except Exception as e:          # bozuk video vb. -> devam et
                print(f"  [hata] {e}")
            if i % 20 == 0 or i == len(jobs):
                el = time.time() - t0
                eta = el / i * (len(jobs) - i)
                print(f"  {i}/{len(jobs)}  geçen {el / 60:.1f} dk  kalan ~{eta / 60:.1f} dk")

    print("Bitti. Çıktı klasörü:", out_dir)


if __name__ == "__main__":
    main()
