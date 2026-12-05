
import cv2

# Kamerayı başlat
camera = cv2.VideoCapture(0)

if not camera.isOpened():
    print("Kamera acilamadi!")
    exit()

print("Kamera basariyla acildi!")
print("Cikmak icin Q tusuna basin.")

while True:
    success, frame = camera.read()

    if not success:
        print("Goruntu alinamadi!")
        break

    # Goruntuyu aynala
    frame = cv2.flip(frame, 1)

    # Kamerayi ekranda goster
    cv2.imshow("Isaret Dili Tanima Sistemi", frame)

    # Q tusuna basildiginda cik
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()
