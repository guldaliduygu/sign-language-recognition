"""
Webcam ile kelime işareti kaydeder (AUTSL'de olmayan kelimeler veya
modeli kendi kameranıza alıştırmak için).

Çalıştırma:  python main.py collect-words
Yeni kelime eklemek için data/words/word_list.csv'ye satır ekleyin
(AUTSL'de yoksa class_id boş kalır), ör:   ,su,Su

Kayıt otomatiktir: kayıt modu açıkken ellerinizi kaldırıp işareti yapın,
sonra ellerinizi indirin -> bir örnek kaydedilir.

Tuşlar:
    SPACE : kayıt modunu aç / kapat
    N / B : sonraki / önceki kelime
    U     : son kaydı geri al
    Q     : çıkış
"""
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.recognition.word_engine import Segmenter
from src.utils.holistic import create_holistic, extract_raw, frame_active
from src.utils.landmarks import draw_texts
from src.utils.word_data import OWN_DIR, load_word_list

TARGET_PER_WORD = 30


def main():
    person = re.sub(r"\W", "", input("Kişi adı (ör: ali): ").strip().lower())
    if not person:
        print("Bir isim girmelisin.")
        return

    words = load_word_list()
    out_root = OWN_DIR / person
    counts = {w.key: len(list((out_root / w.key).glob("*.npy"))) for w in words}

    import mediapipe as mp
    drawing = mp.solutions.drawing_utils
    hol = mp.solutions.holistic
    holistic = create_holistic()
    segmenter = Segmenter()
    cap = cv2.VideoCapture(0)

    idx, armed, last_saved, flash_until = 0, False, None, 0.0
    print(__doc__)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        raw = extract_raw(res)
        for lm, conn in ((res.pose_landmarks, hol.POSE_CONNECTIONS),
                         (res.left_hand_landmarks, hol.HAND_CONNECTIONS),
                         (res.right_hand_landmarks, hol.HAND_CONNECTIONS)):
            if lm:
                drawing.draw_landmarks(frame, lm, conn)

        word = words[idx]
        if armed:
            seq = segmenter.push(raw)
            if seq is not None:
                out = out_root / word.key / f"{time.strftime('%Y%m%d_%H%M%S')}_{len(seq)}.npy"
                out.parent.mkdir(parents=True, exist_ok=True)
                np.save(out, seq.astype(np.float16))
                counts[word.key] += 1
                last_saved, flash_until = out, time.time() + 0.6

        view = cv2.flip(frame, 1)
        if time.time() < flash_until:
            cv2.rectangle(view, (0, 0), (view.shape[1] - 1, view.shape[0] - 1), (80, 220, 80), 12)
        if segmenter.recording:
            state, color = f"KAYIT ({len(segmenter.frames)} kare)", (255, 80, 80)
        elif armed:
            state = "hazır - elleri kaldır" if not frame_active(raw) else "başlıyor..."
            color = (120, 220, 120)
        else:
            state, color = "kayıt kapalı (SPACE)", (200, 200, 200)
        view = draw_texts(view, [
            (f"{word.label}  ({idx + 1}/{len(words)})", (15, 10), 34, (255, 255, 255)),
            (f"{counts[word.key]}/{TARGET_PER_WORD} örnek", (15, 52), 22, (220, 220, 220)),
            (state, (15, 82), 22, color),
            ("SPACE kayıt | N/B kelime | U geri al | Q çıkış",
             (15, view.shape[0] - 30), 18, (200, 200, 200)),
        ])
        cv2.imshow("Kelime veri toplama", view)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord(" "):
            armed = not armed
            segmenter.reset()
        elif key in (ord("n"), ord("b")):
            idx = (idx + (1 if key == ord("n") else -1)) % len(words)
            segmenter.reset()
        elif key == ord("u") and last_saved and last_saved.exists():
            last_saved.unlink()
            counts[last_saved.parent.name] -= 1
            last_saved = None

    cap.release()
    holistic.close()
    cv2.destroyAllWindows()
    print("Kaydedilen:", {k: v for k, v in counts.items() if v})


if __name__ == "__main__":
    main()
