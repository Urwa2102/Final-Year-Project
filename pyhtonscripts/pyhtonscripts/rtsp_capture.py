import subprocess
from pathlib import Path

import numpy as np


def find_ffmpeg() -> str:
    candidates = [
        Path(
            r"D:\uni notes\ffmpeg-8.1.1-essentials_build"
            r"\ffmpeg-8.1.1-essentials_build\bin\ffmpeg.exe"
        ),
        Path(
            r"D:\Downloads\ffmpeg-2026-06-08-git-6028720d70-essentials_build"
            r"\ffmpeg-2026-06-08-git-6028720d70-essentials_build\bin\ffmpeg.exe"
        ),
        Path(r"C:\ffmpeg\bin\ffmpeg.exe"),
        Path("ffmpeg"),
    ]
    for candidate in candidates:
        if candidate.exists() or str(candidate) == "ffmpeg":
            return str(candidate)
    return "ffmpeg"


class FFmpegRtspCapture:
    """
    Decode RTSP via FFmpeg pipe (same engine VLC uses).
    Avoids OpenCV's fragile H.264 decoder that causes green macroblock corruption.
    """

    def __init__(
        self,
        rtsp_url: str,
        *,
        width: int = 640,
        height: int = 480,
        fps: int = 15,
        transport: str = "tcp",
        ffmpeg_path: str | None = None,
    ):
        self.width = width
        self.height = height
        self._frame_bytes = width * height * 3
        ffmpeg = ffmpeg_path or find_ffmpeg()

        command = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-rtsp_transport",
            transport,
            "-fflags",
            "nobuffer",
            "-flags",
            "low_delay",
            "-err_detect",
            "ignore_err",
            "-i",
            rtsp_url,
            "-an",
            "-vf",
            f"fps={fps},scale={width}:{height}",
            "-pix_fmt",
            "bgr24",
            "-f",
            "rawvideo",
            "pipe:1",
        ]

        self._process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=self._frame_bytes * 2,
        )

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self._process.stdout is None:
            return False, None

        raw = self._process.stdout.read(self._frame_bytes)
        if raw is None or len(raw) != self._frame_bytes:
            return False, None

        frame = np.frombuffer(raw, dtype=np.uint8).reshape(
            (self.height, self.width, 3)
        )
        return True, frame

    def release(self) -> None:
        if self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self._process.kill()
