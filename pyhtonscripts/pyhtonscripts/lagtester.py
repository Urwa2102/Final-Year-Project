import cv2

cap = cv2.VideoCapture(
    "rtsp://localhost:8554/live",
    cv2.CAP_FFMPEG
)

while True:
    ret, frame = cap.read()

    if not ret:
        continue

    cv2.imshow("RTSP", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()