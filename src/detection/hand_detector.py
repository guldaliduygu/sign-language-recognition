
import cv2
import mediapipe as mp

# MediaPipe el algılama modülünü tanımlıyoruz
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

# El algılama modelini hazırlıyoruz
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Kamerayı açıyoruz
camera = cv2.VideoCapture(0)

while camera.isOpened():

    success, frame = camera.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    # BGR görüntüyü RGB'ye çeviriyoruz
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # El algılama işlemi
    results = hands.process(rgb_frame)

    # El bulunursa noktaları çiziyoruz
    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

    cv2.imshow("Isaret Dili - El Algilama", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
hands.close()
cv2.destroyAllWindows()
