"""
Webcam ile landmark verisi toplar.

Çalıştırma:  python main.py collect
Her kişi kendi adıyla çalışır -> data/processed/landmarks_<isim>.csv
(Bu sayede 'kişiye göre test' yapılabilir.)

Tuşlar:
    SPACE : kaydı aç / kapat
    N     : sonraki harf        B : önceki harf
    Q     : çıkış
"""
import re
import sys
import time
import csv
from pathlib import Path

import cv2
import mediapipe as mp
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.utils.landmarks import ALPHABET, csv_columns, extract_features, draw_texts

SAVE_INTERVAL = 0.25     # kayıt açıkken saniyede ~4 örnek
TARGET_PER_LETTER = 100


def main():
    person = input("Kişi adı (dosya adı olur, örn: ali): ").strip().lower()
    person = re.sub(r"\W", "", person)
    if not person:
        print("Bir isim girmelisin.")
        return

    data_dir = BASE_DIR / "data" / "processed"
    data_dir.mkdir(parents=True, exist_ok=True)
    csv_path = data_dir / f"landmarks_{person}.csv"

    # Daha önce kaydedilmiş örnek sayıları
    counts = {c: 0 for c in ALPHABET}
    file_exists = csv_path.exists()
    if file_exists:
        old = pd.read_csv(csv_path, usecols=["label"])["label"].value_counts()
        for k, v in old.items():
            counts[k] = int(v)

    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    hands = mp_hands.Hands(max_num_hands=2,
                           min_detection_confidence=0.5,
                           min_tracking_confidence=0.5)
    cap = cv2.VideoCapture(0)

    letter_idx = 0
    recording = False
    last_save = 0.0
    session_saved = 0

    print(f"Dosya: {csv_path}")
    print("SPACE: kayıt aç/kapat | N: sonraki harf | B: önceki harf | Q: çıkış")

    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(csv_columns())

        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)   # canlı tanımayla AYNI olmalı
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            features = extract_features(results)
            if results.multi_hand_landmarks:
                for hl in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(frame, hl,
                                              mp_hands.HAND_CONNECTIONS)

            label = ALPHABET[letter_idx]

            now = time.time()
            if recording and features is not None \
                    and now - last_save >= SAVE_INTERVAL:
                writer.writerow([label] + features.tolist())
                f.flush()
                counts[label] += 1
                session_saved += 1
                last_save = now

            status = "KAYIT" if recording else "DURAKLADI"
            hand_txt = "el var" if features is not None else "EL YOK"
            color = (255, 60, 60) if recording else (255, 200, 0)
            frame = draw_texts(frame, [
                (f"Harf: {label}   ({letter_idx + 1}/{len(ALPHABET)})",
                 (10, 8), 34, (0, 255, 0)),
                (f"{counts[label]}/{TARGET_PER_LETTER}   {status}   {hand_txt}",
                 (10, 52), 26, color),
                ("SPACE kayıt | N sonraki | B önceki | Q çıkış",
                 (10, frame.shape[0] - 34), 20, (255, 255, 255)),
            ])

            cv2.imshow("TID Veri Toplama", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            elif key == 32:                         # SPACE
                recording = not recording
            elif key == ord("n"):
                letter_idx = (letter_idx + 1) % len(ALPHABET)
                recording = False
            elif key == ord("b"):
                letter_idx = (letter_idx - 1) % len(ALPHABET)
                recording = False

    cap.release()
    hands.close()
    cv2.destroyAllWindows()
    print(f"Bu oturumda {session_saved} örnek kaydedildi -> {csv_path}")
    eksik = [c for c in ALPHABET if counts[c] < TARGET_PER_LETTER]
    if eksik:
        print("Hedefin altında kalan harfler:", " ".join(eksik))


if __name__ == "__main__":
    main()