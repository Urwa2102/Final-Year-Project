import cv2

from ffmpeg_streamer import FFmpegRtspStreamer
from model_config import resolve_hazard_model, resolve_person_model, resolve_weapon_model
from stream_pipeline import LowLatencyPipeline

RTSP_URL = "rtsp://localhost:8554/live"

person_model = resolve_person_model()
hazard_model = resolve_hazard_model()
weapon_model = resolve_weapon_model()

pipeline = LowLatencyPipeline(
    RTSP_URL,
    person_model,
    hazard_model,
    weapon_model,
    output_size=(640, 480),
    queue_size=3,
    rtsp_transport="tcp",
    capture_fps=15,
    use_ffmpeg_capture=True,
)

ENABLE_FFMPEG_OUTPUT = False
FFMPEG_OUTPUT_URL = "rtsp://127.0.0.1:8554/detected"

print("Models loaded")
print("Stream connected")
pipeline.start()

streamer = None
if ENABLE_FFMPEG_OUTPUT:
    streamer = FFmpegRtspStreamer(FFMPEG_OUTPUT_URL, width=640, height=480, fps=25)
    print(f"FFmpeg output: {FFMPEG_OUTPUT_URL}")

try:
    while True:
        frame = pipeline.get_frame(live_with_boxes=True)
        if frame is None:
            continue

        if streamer is not None:
            if not streamer.write(frame):
                print("FFmpeg pipe broken")
                break

        cv2.imshow("REALTIME AI MONITOR", frame)
        if cv2.waitKey(1) == 27:
            break
finally:
    pipeline.stop()
    if streamer is not None:
        streamer.close()
    cv2.destroyAllWindows()
