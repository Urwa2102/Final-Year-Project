import argparse
import asyncio
import logging
from pathlib import Path

import numpy as np

from aiohttp import web
from aiortc import RTCPeerConnection, RTCSessionDescription, VideoStreamTrack
from av import VideoFrame

from model_config import resolve_hazard_model, resolve_person_model, resolve_weapon_model
from stream_pipeline import LowLatencyPipeline

ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"

pcs: set[RTCPeerConnection] = set()
pipeline: LowLatencyPipeline | None = None


class ProcessedVideoTrack(VideoStreamTrack):
    kind = "video"

    def __init__(self, source: LowLatencyPipeline, fps: int = 15):
        super().__init__()
        self._source = source
        self._fps = fps

    async def recv(self) -> VideoFrame:
        pts, time_base = await self.next_timestamp()

        frame = self._source.get_frame(live_with_boxes=True)
        if frame is None:
            await asyncio.sleep(0.01)
            frame = self._source.get_frame(live_with_boxes=True)
        if frame is None:
            frame = np.zeros((480, 640, 3), dtype=np.uint8)

        frame = np.ascontiguousarray(frame)
        video_frame = VideoFrame.from_ndarray(frame, format="bgr24")
        video_frame.pts = pts
        video_frame.time_base = time_base
        return video_frame


async def index(request: web.Request) -> web.Response:
    return web.FileResponse(WEB_DIR / "index.html")


async def offer(request: web.Request) -> web.Response:
    params = await request.json()
    offer = RTCSessionDescription(sdp=params["sdp"], type=params["type"])

    pc = RTCPeerConnection()
    pcs.add(pc)

    @pc.on("connectionstatechange")
    async def on_connectionstatechange() -> None:
        if pc.connectionState in {"failed", "closed"}:
            await pc.close()
            pcs.discard(pc)

    if pipeline is None:
        return web.Response(status=503, text="Pipeline not ready")

    pc.addTrack(ProcessedVideoTrack(pipeline, fps=15))
    await pc.setRemoteDescription(offer)
    answer = await pc.createAnswer()
    await pc.setLocalDescription(answer)

    return web.json_response(
        {"sdp": pc.localDescription.sdp, "type": pc.localDescription.type}
    )


async def stats(request: web.Request) -> web.Response:
    if pipeline is None:
        return web.json_response({"ready": False})
    s = pipeline.stats()
    return web.json_response(
        {
            "ready": True,
            "infer_ms": round(s.infer_ms, 1),
            "display_fps": round(s.display_fps, 1),
            "capture_fps": round(s.capture_fps, 1),
            "queue_size": s.queue_size,
            "detect_alive": s.detect_alive,
            "detect_errors": s.detect_errors,
            "detections": [
                {
                    "label": d.label,
                    "confidence": round(d.confidence, 2),
                    "box": d.box,
                }
                for d in s.detections
            ],
        }
    )


async def on_shutdown(app: web.Application) -> None:
    coros = [pc.close() for pc in list(pcs)]
    await asyncio.gather(*coros, return_exceptions=True)
    pcs.clear()
    if pipeline is not None:
        pipeline.stop()


def create_app() -> web.Application:
    app = web.Application()
    app.router.add_get("/", index)
    app.router.add_post("/offer", offer)
    app.router.add_get("/stats", stats)
    app.router.add_static("/static/", WEB_DIR, show_index=False)
    app.on_shutdown.append(on_shutdown)
    return app


def main() -> None:
    global pipeline

    parser = argparse.ArgumentParser(description="Fire/Smoke/Person WebRTC stream server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--rtsp", default="rtsp://localhost:8554/live")
    parser.add_argument("--person-model", default=None)
    parser.add_argument("--hazard-model", default=None)
    parser.add_argument("--weapon-model", default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    person_model = resolve_person_model(args.person_model)
    hazard_model = resolve_hazard_model(args.hazard_model)
    weapon_model = resolve_weapon_model(args.weapon_model)

    pipeline = LowLatencyPipeline(
        args.rtsp,
        person_model,
        hazard_model,
        weapon_model,
        output_size=(640, 480),
        queue_size=3,
        rtsp_transport="tcp",
        capture_fps=15,
        use_ffmpeg_capture=True,
    )
    pipeline.start()

    print(f"Person model: {person_model}")
    print(f"Hazard model: {hazard_model}")
    print(f"Weapon model: {weapon_model}")
    print(f"WebRTC server: http://localhost:{args.port}")
    print("Open the page and click Connect")

    app = create_app()
    web.run_app(app, host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
