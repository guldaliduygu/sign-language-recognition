"""
Canlı kelime tanıma (basit OpenCV penceresi, model denemek için).

Çalıştırma:  python main.py live-words
Ellerinizi kaldırıp işareti yapın, sonra indirin: kelime tanınıp cümleye eklenir.

Tuşlar:  BACKSPACE son kelimeyi sil | C temizle | Q çıkış
"""
import sys
from pathlib import Path

import cv2

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.recognition.word_engine import WORD_MODEL_PATH, WordRecognizer
from src.utils.landmarks import draw_texts


def main():
    if not WORD_MODEL_PATH.exists():
        raise SystemExit(f"Model yok: {WORD_MODEL_PATH}\nÖnce: python main.py train-words")
    rec = WordRecognizer()
    cap = cv2.VideoCapture(0)
    print(__doc__)

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        r = rec.process(frame, draw=True)
        view = cv2.flip(frame, 1)

        if r.recording:
            state, color = f"● işaret kaydediliyor ({r.rec_frames})", (255, 80, 80)
        elif not r.has_body:
            state, color = "vücut görünmüyor - biraz uzaklaşın", (255, 190, 60)
        else:
            state, color = "hazır - elleri kaldırıp işareti yapın", (120, 220, 120)
        items = [(state, (15, 10), 22, color)]
        for i, (label, p) in enumerate(r.top3):
            items.append((f"{label}  %{p * 100:.0f}", (15, 45 + i * 28),
                          24 if i == 0 else 20, (255, 255, 255) if i == 0 else (190, 190, 190)))
        items.append((rec.text or "...", (15, view.shape[0] - 50), 30, (255, 255, 255)))
        cv2.imshow("Kelime tanıma", draw_texts(view, items))

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == 8:
            rec.backspace()
        elif key == ord("c"):
            rec.clear()

    cap.release()
    rec.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
