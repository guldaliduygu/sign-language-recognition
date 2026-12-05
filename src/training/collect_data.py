
import cv2
import mediapipe as mp
import numpy as np
import csv
import time
from pathlib import Path

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Proje klasörünün yolunu bul
project_dir = Path(__file__).resolve().parents[2]
data_dir = project_dir / "data" / "processed"
data_dir.mkdir(parents=True, exist_ok=True)

csv_path = data_dir / "landmarks.csv"

# Kaydedilecek harfi kullanıcıdan al
label = input("Hangi harfi kaydediyoruz? (Örn: A): ").strip().upper()

if not label:
    print("Bir harf girmelisin.")
    raise SystemExit

# CSV sütunlarını oluştur
columns = ["label"]

for hand_num in range(2):
    for i in range(21):
        columns.extend([
            f"hand{hand_num}_x{i}",
            f"hand{hand_num}_y{i}",
            f"hand{hand_num}_z{i}"
        ])

file_exists = csv_path.exists()

with open(csv_path, "a", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)

    if not file_exists:
        writer.writerow(columns)

    hands = mp_hands.Hands(
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7
    )

    cap = cv2.VideoCapture(0)
    count = 0
    last_save_time = time.time()

    print("SPACE: El verisini kaydet | Q: Çıkış")

    while cap.isOpened():
        success, frame = cap.read()

        if not success:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        
        points = None

        if results.multi_hand_landmarks:
            hand_data = {}

            for i, hand_landmarks in enumerate(results.multi_hand_landmarks):

                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS
                )

                hand_label = results.multi_handedness[i].classification[0].label

                hand_points = np.array([
                    [p.x, p.y, p.z] for p in hand_landmarks.landmark
                ])

                hand_points = hand_points - hand_points[0]

                scale = np.max(np.abs(hand_points[:, :2]))

                if scale > 0:
                    hand_points = hand_points / scale

                hand_data[hand_label] = hand_points

            zero_hand = np.zeros((21, 3))

            left_hand = hand_data.get("Left", zero_hand)
            right_hand = hand_data.get("Right", zero_hand)

            if hand_data:
              points = np.concatenate([
                left_hand,
                right_hand
              ])

            cv2.putText(
                frame,
                f"Har f: {label} | Kayit: {count}",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )


        cv2.imshow("TID Veri Toplama", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

        if points is not None and time.time() - last_save_time >= 1.5:
         writer.writerow([label] + points.flatten().tolist())
         file.flush()
         count += 1
         last_save_time = time.time()
        print(f"{count}. veri kaydedildi.")

    cap.release()
    hands.close()
    cv2.destroyAllWindows()

print(f"Toplam {count} veri kaydedildi.")
print(f"Dosya: {csv_path}")
