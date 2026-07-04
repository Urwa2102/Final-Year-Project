import cv2
import time

# RTSP stream from MediaMTX
STREAM_URL = "rtsp://localhost:8554/live"

cap = cv2.VideoCapture(STREAM_URL)

# reduce buffering (VERY IMPORTANT)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

prev_time = time.time()

frame_id = 0

while True:
    t1 = time.time()

    ret, frame = cap.read()
    if not ret:
        print("Frame not received")
        continue

    t2 = time.time()

    # ----------------------------
    # Simulated AI processing
    # (replace with YOLO inference later)
    # ----------------------------
    # start AI
    ai_start = time.time()

    # dummy processing (replace later)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    ai_end = time.time()

    # ----------------------------
    # DISPLAY
    # ----------------------------
    cv2.imshow("Stream Test", gray)

    t3 = time.time()

    # ----------------------------
    # LATENCY CALCULATIONS
    # ----------------------------
    capture_delay = (t2 - t1) * 1000
    ai_delay = (ai_end - ai_start) * 1000
    total_delay = (t3 - t1) * 1000

    print(f"Frame {frame_id}")
    print(f"Capture Delay: {capture_delay:.2f} ms")
    print(f"AI Delay: {ai_delay:.2f} ms")
    print(f"Total Pipeline Delay: {total_delay:.2f} ms")
    print("-" * 40)

    frame_id += 1

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()