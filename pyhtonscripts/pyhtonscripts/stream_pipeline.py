import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from queue import Queue

import cv2
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
from pymongo import MongoClient

from model_config import (
    HAZARD_CONF,
    PERSON_CLASS_ID,
    PERSON_CONF,
    PERSON_FRAME_INTERVAL,
    PERSON_IMG_SIZE,
    PERSON_PREDICT_CONF,
    WEAPON_CONF,
    WEAPON_FRAME_INTERVAL,
    resolve_hazard_img_size,
    resolve_weapon_img_size,
)
from rtsp_capture import FFmpegRtspCapture


logger = logging.getLogger(__name__)

BOX_COLORS = {
    "person": (0, 255, 255),
    "fire": (0, 0, 255),
    "smoke": (128, 128, 128),
    "weapon": (0, 165, 255),
}


def _box_color(label: str) -> tuple[int, int, int]:
    return BOX_COLORS.get(label.lower(), (0, 255, 0))


@dataclass
class Detection:
    box: tuple[int, int, int, int]
    label: str
    confidence: float


@dataclass
class PipelineStats:
    infer_ms: float = 0.0
    display_fps: float = 0.0
    capture_fps: float = 0.0
    queue_size: int = 0
    detect_alive: bool = False
    detect_errors: int = 0
    detections: list[Detection] = field(default_factory=list)


class LowLatencyPipeline:
    """
    Triple-model pipeline with round-robin detection:
    - One model per frame (person -> fire/smoke -> weapon -> repeat)
    - Keeps CPU usage low so each inference stays within model limits
    - Last person + hazard + weapon boxes are merged on the live frame
    - infer_ms shows last step latency (hazard-heavy schedule targets ~200-250ms)
    - Each model has its own DeepSORT tracker so IDs never mix across categories
    - Confirmed tracks are persisted to MongoDB (fyp_surveillance.detections)
    """

    def __init__(
        self,
        rtsp_url: str,
        person_model_path: str,
        hazard_model_path: str,
        weapon_model_path: str,
        *,
        output_size: tuple[int, int] = (640, 480),
        queue_size: int = 3,
        rtsp_transport: str = "tcp",
        capture_fps: int = 15,
        use_ffmpeg_capture: bool = True,
        mongo_uri: str = "mongodb://127.0.0.1:27017/",
    ):
        self.output_w, self.output_h = output_size
        self._use_ffmpeg = use_ffmpeg_capture
        self._rtsp_transport = rtsp_transport
        self._capture_fps = capture_fps

        self._person_model = YOLO(person_model_path, task="detect")
        self._hazard_model = YOLO(hazard_model_path, task="detect")
        self._weapon_model = YOLO(weapon_model_path, task="detect")
        self._hazard_img_size = resolve_hazard_img_size(hazard_model_path)
        self._weapon_img_size = resolve_weapon_img_size(weapon_model_path)
        print(f"Person model: {person_model_path} (imgsz={PERSON_IMG_SIZE})")
        print(f"Hazard model: {hazard_model_path} (imgsz={self._hazard_img_size})")
        print(f"Weapon model: {weapon_model_path} (imgsz={self._weapon_img_size})")
        print(
            "Detection mode: hazard-heavy "
            f"(person every {PERSON_FRAME_INTERVAL}, weapon every {WEAPON_FRAME_INTERVAL})"
        )

        # --- Tracking: one DeepSORT tracker per model so track IDs never mix
        #     across categories (a "person" track and a "fire" track are
        #     tracked completely independently). ---
        self._person_tracker = DeepSort(max_age=30)
        self._hazard_tracker = DeepSort(max_age=30)
        self._weapon_tracker = DeepSort(max_age=30)

        # --- Persistence: confirmed tracks get upserted into Mongo so we
        #     keep one evolving document per tracked object instead of a
        #     new row every frame. Connection failures here must NEVER take
        #     down the detection loop, so we wrap usage in try/except and
        #     use a short serverSelectionTimeoutMS so a dead Mongo doesn't
        #     hang the thread. ---
        self._mongo_ok = True
        try:
            self._mongo_client = MongoClient(mongo_uri, serverSelectionTimeoutMS=3000)
            self._mongo_client.admin.command("ping")
            self._db = self._mongo_client["fyp_surveillance"]
            self._detections_collection = self._db["detections"]
            print("MongoDB: connected (fyp_surveillance.detections)")
        except Exception:
            self._mongo_ok = False
            self._detections_collection = None
            logger.exception("MongoDB connection failed - tracking will run without persistence")
            print("MongoDB: NOT connected - tracks will still run, but won't be saved")

        self._warmup()

        self._cap = None
        self._ffmpeg_cap: FFmpegRtspCapture | None = None
        if use_ffmpeg_capture:
            self._ffmpeg_cap = FFmpegRtspCapture(
                rtsp_url,
                width=output_size[0],
                height=output_size[1],
                fps=capture_fps,
                transport=rtsp_transport,
            )
        else:
            import os

            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
                f"rtsp_transport;{rtsp_transport}|fflags;nobuffer|flags;low_delay"
            )
            self._cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not self._cap.isOpened():
                raise RuntimeError(f"Could not open stream: {rtsp_url}")

        self._frame_queue: Queue[np.ndarray] = Queue(maxsize=queue_size)
        self._overlay_lock = threading.Lock()
        self._latest_frame: np.ndarray | None = None
        self._person_detections: list[Detection] = []
        self._hazard_detections: list[Detection] = []
        self._weapon_detections: list[Detection] = []
        self._detections: list[Detection] = []
        self._stats = PipelineStats(detect_alive=True)
        self._stop = threading.Event()
        self._frame_count = 0
        self._detect_errors = 0

        self._display_frames = 0
        self._capture_frames = 0
        self._last_display_time = time.time()
        self._last_capture_time = time.time()

        self._capture_thread = threading.Thread(
            target=self._capture_loop, name="capture", daemon=True
        )
        self._detect_thread = threading.Thread(
            target=self._detection_loop, name="detect", daemon=True
        )

    def _warmup(self) -> None:
        dummy = np.zeros((self.output_h, self.output_w, 3), dtype=np.uint8)
        self._person_model.predict(
            dummy,
            imgsz=PERSON_IMG_SIZE,
            conf=PERSON_PREDICT_CONF,
            classes=[PERSON_CLASS_ID],
            verbose=False,
        )
        self._hazard_model.predict(
            dummy,
            imgsz=self._hazard_img_size,
            conf=HAZARD_CONF,
            verbose=False,
        )
        self._weapon_model.predict(
            dummy,
            imgsz=self._weapon_img_size,
            conf=WEAPON_CONF,
            verbose=False,
        )

    def start(self) -> None:
        self._capture_thread.start()
        self._detect_thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._capture_thread.join(timeout=2)
        self._detect_thread.join(timeout=2)
        if self._ffmpeg_cap is not None:
            self._ffmpeg_cap.release()
        if self._cap is not None:
            self._cap.release()
        if self._mongo_ok:
            try:
                self._mongo_client.close()
            except Exception:
                pass

    def _merge_detections(self) -> None:
        self._detections = (
            self._person_detections + self._hazard_detections + self._weapon_detections
        )
        self._stats.queue_size = self._frame_queue.qsize()

    def _pick_model(self) -> str:
        if self._frame_count % WEAPON_FRAME_INTERVAL == 0:
            return "weapon"
        if self._frame_count % PERSON_FRAME_INTERVAL == 0:
            return "person"
        return "hazard"

    # --- DeepSORT + Mongo helpers -----------------------------------------

    @staticmethod
    def _to_deepsort_format(detections: list[Detection]) -> list:
        """Convert our (x1,y1,x2,y2) Detection objects into DeepSORT's
        expected ([x,y,w,h], confidence, class_name) input format."""
        formatted = []
        for det in detections:
            x1, y1, x2, y2 = det.box
            w = x2 - x1
            h = y2 - y1
            formatted.append(([x1, y1, w, h], det.confidence, det.label))
        return formatted

    def _save_tracks_to_mongo(self, tracked, category: str) -> None:
        """Upsert one document per confirmed track_id+category so we keep
        an evolving record per tracked object instead of spamming a new
        row every frame. Never raises - a Mongo hiccup must not crash the
        detection thread."""
        if not self._mongo_ok or self._detections_collection is None:
            return
        now = datetime.now(timezone.utc)
        for t in tracked:
            if not t.is_confirmed():
                continue
            try:
                x1, y1, x2, y2 = map(int, t.to_ltrb())
                self._detections_collection.update_one(
                    {"track_id": t.track_id, "category": category},
                    {
                        "$set": {"last_seen": now, "bbox": [x1, y1, x2, y2]},
                        "$setOnInsert": {"first_seen": now},
                        "$inc": {"frame_count": 1},
                    },
                    upsert=True,
                )
            except Exception:
                logger.exception("Mongo save failed for track_id=%s category=%s", t.track_id, category)

    def _read_frame(self) -> tuple[bool, np.ndarray | None]:
        if self._ffmpeg_cap is not None:
            return self._ffmpeg_cap.read()

        if self._cap is None:
            return False, None

        ret, frame = self._cap.read()
        if not ret or frame is None:
            return False, None
        return True, cv2.resize(frame, (self.output_w, self.output_h))

    def _capture_loop(self) -> None:
        while not self._stop.is_set():
            ret, frame = self._read_frame()
            if not ret or frame is None:
                time.sleep(0.01)
                continue

            with self._overlay_lock:
                self._latest_frame = frame

            try:
                self._frame_queue.put_nowait(frame.copy())
            except Exception:
                pass

            self._capture_frames += 1
            now = time.time()
            elapsed = now - self._last_capture_time
            if elapsed >= 1.0:
                with self._overlay_lock:
                    self._stats.capture_fps = self._capture_frames / elapsed
                self._capture_frames = 0
                self._last_capture_time = now

    def _copy_latest_frame(self) -> np.ndarray | None:
        with self._overlay_lock:
            if self._latest_frame is None:
                return None
            return self._latest_frame.copy()

    def _parse_person(self, results) -> list[Detection]:
        detections: list[Detection] = []
        if not results:
            return detections

        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            if cls_id != PERSON_CLASS_ID:
                continue
            score = float(box.conf[0])
            if score < PERSON_CONF:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            detections.append(
                Detection(box=(x1, y1, x2, y2), label="person", confidence=score)
            )
        return detections

    def _parse_hazard(self, results) -> list[Detection]:
        detections: list[Detection] = []
        if not results:
            return detections

        names = results[0].names
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            score = float(box.conf[0])
            label = names.get(cls_id, str(cls_id))
            if score < HAZARD_CONF:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            detections.append(
                Detection(box=(x1, y1, x2, y2), label=label, confidence=score)
            )
        return detections

    def _parse_weapon(self, results) -> list[Detection]:
        detections: list[Detection] = []
        if not results:
            return detections

        names = results[0].names
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            score = float(box.conf[0])
            label = names.get(cls_id, "weapon")
            if score < WEAPON_CONF:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            detections.append(
                Detection(box=(x1, y1, x2, y2), label=label, confidence=score)
            )
        return detections

    def _detection_loop(self) -> None:
        logger.info("Detection thread started")
        while not self._stop.is_set():
            frame = self._copy_latest_frame()
            if frame is None:
                time.sleep(0.05)
                continue

            self._frame_count += 1
            start = time.time()

            try:
                model = self._pick_model()
                if model == "person":
                    results = self._person_model.predict(
                        frame,
                        imgsz=PERSON_IMG_SIZE,
                        conf=PERSON_PREDICT_CONF,
                        classes=[PERSON_CLASS_ID],
                        verbose=False,
                    )
                    with self._overlay_lock:
                        self._person_detections = self._parse_person(results)

                    raw = self._to_deepsort_format(self._person_detections)
                    tracked = self._person_tracker.update_tracks(raw, frame=frame)
                    self._save_tracks_to_mongo(tracked, category="person")

                elif model == "hazard":
                    results = self._hazard_model.predict(
                        frame,
                        imgsz=self._hazard_img_size,
                        conf=HAZARD_CONF,
                        verbose=False,
                    )
                    with self._overlay_lock:
                        self._hazard_detections = self._parse_hazard(results)

                    raw = self._to_deepsort_format(self._hazard_detections)
                    tracked = self._hazard_tracker.update_tracks(raw, frame=frame)
                    self._save_tracks_to_mongo(tracked, category="hazard")

                else:
                    results = self._weapon_model.predict(
                        frame,
                        imgsz=self._weapon_img_size,
                        conf=WEAPON_CONF,
                        verbose=False,
                    )
                    with self._overlay_lock:
                        self._weapon_detections = self._parse_weapon(results)

                    raw = self._to_deepsort_format(self._weapon_detections)
                    tracked = self._weapon_tracker.update_tracks(raw, frame=frame)
                    self._save_tracks_to_mongo(tracked, category="weapon")

                step_ms = (time.time() - start) * 1000
                with self._overlay_lock:
                    self._stats.infer_ms = step_ms
                    self._stats.detect_alive = True
                    self._merge_detections()
                if self._frame_count <= 5:
                    logger.info(
                        "Detection ok: frame=%s model=%s step_ms=%.0f dets=%s",
                        self._frame_count,
                        model,
                        step_ms,
                        len(self._detections),
                    )
            except Exception:
                self._detect_errors += 1
                with self._overlay_lock:
                    self._stats.detect_errors = self._detect_errors
                logger.exception("Detection failed")
                time.sleep(0.1)

    def get_frame(self, *, live_with_boxes: bool = True) -> np.ndarray | None:
        with self._overlay_lock:
            if self._latest_frame is None:
                return None

            output = self._latest_frame.copy()
            detections = list(self._detections)
            stats = PipelineStats(
                infer_ms=self._stats.infer_ms,
                display_fps=self._stats.display_fps,
                capture_fps=self._stats.capture_fps,
                queue_size=self._stats.queue_size,
                detect_alive=self._stats.detect_alive,
                detect_errors=self._stats.detect_errors,
                detections=detections,
            )

        if live_with_boxes:
            self._draw_boxes(output, detections)

        self._draw_hud(output, stats)
        self._update_display_fps()
        return output

    def stats(self) -> PipelineStats:
        with self._overlay_lock:
            return PipelineStats(
                infer_ms=self._stats.infer_ms,
                display_fps=self._stats.display_fps,
                capture_fps=self._stats.capture_fps,
                queue_size=self._stats.queue_size,
                detect_alive=self._stats.detect_alive,
                detect_errors=self._stats.detect_errors,
                detections=list(self._detections),
            )

    def _update_display_fps(self) -> None:
        self._display_frames += 1
        now = time.time()
        elapsed = now - self._last_display_time
        if elapsed >= 1.0:
            with self._overlay_lock:
                self._stats.display_fps = self._display_frames / elapsed
            self._display_frames = 0
            self._last_display_time = now

    @staticmethod
    def _draw_boxes(frame: np.ndarray, detections: list[Detection]) -> None:
        for det in detections:
            x1, y1, x2, y2 = det.box
            color = _box_color(det.label)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
            cv2.putText(
                frame,
                f"{det.label.upper()} {det.confidence:.2f}",
                (x1, max(y1 - 6, 18)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
            )

    @staticmethod
    def _draw_hud(frame: np.ndarray, stats: PipelineStats) -> None:
        lines = [
            f"AI: {stats.infer_ms:.0f} ms",
            f"Display: {stats.display_fps:.1f} fps",
            f"Capture: {stats.capture_fps:.1f} fps",
            f"Queue: {stats.queue_size}",
        ]
        for idx, line in enumerate(lines):
            cv2.putText(
                frame,
                line,
                (12, 28 + idx * 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2,
            )