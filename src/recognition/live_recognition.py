
import cv2
import mediapipe as mp
import numpy as np
import joblib
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 32)

# Proje yolları
BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = BASE_DIR / "models" / "sign_language_model.pkl"

# Eğitilmiş modeli yükle
model = joblib.load(MODEL_PATH)

# MediaPipe ayarları
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)

print("Canlı harf tanıma başladı. Çıkmak için Q tuşuna bas.")

while cap.isOpened():
    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    prediction_text = "El bekleniyor..."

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
                [p.x, p.y, p.z]
                for p in hand_landmarks.landmark
            ])

            # Veri toplamadaki normalizasyon
            hand_points = hand_points - hand_points[0]

            scale = np.max(np.abs(hand_points[:, :2]))

            if scale > 0:
                hand_points = hand_points / scale

            hand_data[hand_label] = hand_points

        zero_hand = np.zeros((21, 3))

        left_hand = hand_data.get("Left", zero_hand)
        right_hand = hand_data.get("Right", zero_hand)

        points = np.concatenate([
            left_hand,
            right_hand
        ])

        # Model tahmini
        prediction = model.predict([points.flatten()])[0]
        print("Modelin tahmini:", prediction)
        prediction_text = f"Tahmin: {prediction}"

    # Tahmini ekrana yazdır
    img_pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(img_pil)

    draw.text((10, 10), prediction_text, font=font, fill=(0, 255, 0))

    frame = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

    cv2.imshow("Turk Isaret Dili - Harf Tanima", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
hands.close()
cv2.destroyAllWindows()
