import cv2
import os
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

# Use TCP transport to avoid packet loss
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"

# Load your fire/smoke/person model
model = YOLO("D:/uni notes/fyp stream/best10.pt")

# Initialize DeepSORT tracker
tracker = DeepSort(max_age=30)

cap = cv2.VideoCapture("rtsp://localhost:8554/live", cv2.CAP_FFMPEG)

FRAME_SKIP = 5
frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("Stream read failed")
        continue

    frame_count += 1
    if frame_count % FRAME_SKIP != 0:
        continue

    results = model(frame, imgsz=224, verbose=False)

    # Prepare detections for DeepSORT (only "person" class)
    detections = []
    for box in results[0].boxes:
        cls = int(box.cls[0])
        label = model.names[cls]
        if label == "person":
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])
            detections.append(([x1, y1, x2 - x1, y2 - y1], conf, "person"))

    # Update tracker with current detections
    tracks = tracker.update_tracks(detections, frame=frame)

    # Draw tracked persons with IDs
    for track in tracks:
        if not track.is_confirmed():
            continue
        track_id = track.track_id
        ltrb = track.to_ltrb()
        x1, y1, x2, y2 = map(int, ltrb)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"ID: {track_id}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # Also draw the other detections (fire/smoke) from YOLO directly
    annotated = results[0].plot(img=frame)

    cv2.imshow("Fire/Smoke/Person Detection + Tracking", annotated)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()