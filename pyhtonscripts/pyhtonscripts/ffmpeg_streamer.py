import subprocess
import sys
from pathlib import Path


class FFmpegRtspStreamer:
    """Pipe annotated frames to an RTSP endpoint via FFmpeg."""

    def __init__(
        self,
        output_url: str,
        *,
        width: int = 640,
        height: int = 480,
        fps: int = 25,
        ffmpeg_path: str | None = None,
    ):
        self.width = width
        self.height = height
        self.output_url = output_url
        self.ffmpeg_path = ffmpeg_path or self._find_ffmpeg()

        command = [
            self.ffmpeg_path,
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "ultrafast",
            "-tune",
            "zerolatency",
            "-profile:v",
            "baseline",
            "-g",
            str(fps),
            "-f",
            "rtsp",
            "-rtsp_transport",
            "tcp",
            output_url,
        ]

        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stderr=sys.stderr,
        )

    @staticmethod
    def _find_ffmpeg() -> str:
        candidates = [
            Path(
                r"D:\Downloads\ffmpeg-2026-06-08-git-6028720d70-essentials_build"
                r"\ffmpeg-2026-06-08-git-6028720d70-essentials_build\bin\ffmpeg.exe"
            ),
            Path(r"C:\ffmpeg\bin\ffmpeg.exe"),
            Path(r"C:\Program Files\ffmpeg\bin\ffmpeg.exe"),
            Path("ffmpeg"),
        ]
        for candidate in candidates:
            if candidate.exists() or str(candidate) == "ffmpeg":
                return str(candidate)
        return "ffmpeg"

    def write(self, frame) -> bool:
        try:
            self.process.stdin.write(frame.tobytes())
            self.process.stdin.flush()
            return True
        except (BrokenPipeError, OSError, AttributeError):
            return False

    def close(self) -> None:
        if self.process.stdin:
            self.process.stdin.close()
        self.process.terminate()
        self.process.wait()
