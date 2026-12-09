"""
Canlı harf tanıma (webcam) - PyTorch MLP.

Çalıştırma:  python main.py live

Titremeyi azaltmak için iki mekanizma:
  1) Güven eşiği: softmax olasılığı CONF_THRESHOLD altındaysa tahmin oya girmez.
  2) Oylama: son WINDOW karenin en az MIN_VOTES tanesi aynı harfse gösterilir.

Kelime oluşturma: aynı harf HOLD_SEC saniye sabit tutulursa metne eklenir.
Aynı harfi art arda yazmak için (LL gibi) eli kameradan çekip tekrar gösterin.

Tuşlar:  SPACE boşluk | BACKSPACE son harfi sil | C temizle | D tanı bilgisi | Q çıkış
"""
import sys
import time
from collections import Counter, deque
from pathlib import Path

import cv2
import mediapipe as mp
import torch

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.utils.landmarks import extract_features, draw_texts
from src.utils.model import SignMLP

MODEL_PATH = BASE_DIR / "models" / "sign_mlp.pt"
CAMERA_INDEX = 0

CONF_THRESHOLD = 0.70
WINDOW = 10
MIN_VOTES = 6
HOLD_SEC = 1.0
DETECT_CONF = 0.5     # el algılama eşiği (0.7 idi; ikinci el için düşürüldü)
DEBUG = True          # D tuşu ile aç/kapat


def load_model():
    ckpt = torch.load(MODEL_PATH, map_location="cpu")
    model = SignMLP(in_dim=ckpt["in_dim"], n_classes=len(ckpt["classes"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt["classes"]


def main():
    if not MODEL_PATH.exists():
        print(f"Model yok: {MODEL_PATH}\nÖnce çalıştırın: python main.py train")
        return

    model, classes = load_model()

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    hands = mp_hands.Hands(max_num_hands=2,
                           min_detection_confidence=DETECT_CONF,
                           min_tracking_confidence=DETECT_CONF)
    cap = cv2.VideoCapture(CAMERA_INDEX)

    history = deque(maxlen=WINDOW)       # her eleman: sınıf indeksi veya -1
    text = ""
    stable_letter, stable_since, last_added = None, 0.0, None

    print("Canlı tanıma başladı. Çıkış: Q")

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)       # veri toplamayla AYNI olmalı
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        features = extract_features(results)
        letter, conf = None, 0.0
        hand_info, top3 = "el yok", ""

        if features is None:
            history.clear()
            last_added = None
        else:
            for hl in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)

            with torch.no_grad():
                probs = torch.softmax(
                    model(torch.from_numpy(features).unsqueeze(0)), dim=1)[0]
            conf, idx = probs.max(dim=0)
            conf, idx = conf.item(), idx.item()

            labels = [h.classification[0].label for h in results.multi_handedness]
            hand_info = f"el sayısı: {len(labels)} ({', '.join(labels)})"
            tp, ti = torch.topk(probs, k=min(3, len(classes)))
            top3 = "   ".join(f"{classes[i]} {p:.0%}"
                              for p, i in zip(tp.tolist(), ti.tolist()))
            history.append(idx if conf >= CONF_THRESHOLD else -1)

            top, votes = Counter(history).most_common(1)[0]
            if top != -1 and votes >= MIN_VOTES:
                letter = classes[top]

        # Harfi metne ekleme (sabit tutma)
        now = time.time()
        if letter is not None and letter == stable_letter:
            if now - stable_since >= HOLD_SEC and last_added != letter:
                text += letter
                last_added = letter
        else:
            stable_letter, stable_since = letter, now

        if features is None:
            shown, color = "El bekleniyor...", (200, 200, 200)
        elif letter is None:
            shown, color = "?", (255, 165, 0)
        else:
            shown, color = letter, (0, 255, 0)

        h = frame.shape[0]
        items = [
            (shown, (15, 5), 70, color),
            (f"güven: {conf:.0%}", (15, 85), 24, (255, 255, 255)),
            (f"Metin: {text}", (15, h - 50), 34, (255, 255, 0)),
        ]
        if DEBUG:
            items += [(hand_info, (15, 118), 22, (0, 255, 255)),
                      (f"en olası: {top3}", (15, 146), 22, (0, 255, 255))]
        frame = draw_texts(frame, items)

        cv2.imshow("Turk Isaret Dili - Harf Tanima", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == 32:
            text += " "
        elif key in (8, 127):
            text = text[:-1]
        elif key == ord("c"):
            text = ""
        elif key == ord("d"):
            globals()["DEBUG"] = not DEBUG

    cap.release()
    hands.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()