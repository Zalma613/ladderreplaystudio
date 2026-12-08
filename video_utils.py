"""Video probing, H.264 browser transcoding (.mts/.mov/.avi -> .mp4), and FFmpeg pipe writer."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import Callable, Optional

import cv2
import imageio_ffmpeg
import numpy as np


ProgressCB = Optional[Callable[[float, str], None]]


def get_ffmpeg_exe() -> str:
    """Resolve FFmpeg binary from PATH or bundled imageio-ffmpeg."""
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def _fourcc_to_str(code_int: int) -> str:
    chars = [chr((code_int >> (8 * i)) & 0xFF) for i in range(4)]
    return "".join(c if 32 <= ord(c) < 127 else "?" for c in chars)


def _probe_with_ffmpeg(path: Path) -> dict[str, object]:
    """Parse video dimensions, FPS, and duration from `ffmpeg -i` stderr output."""
    ffmpeg = get_ffmpeg_exe()
    proc = subprocess.run(
        [ffmpeg, "-i", str(path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=False,
    )
    stderr = proc.stderr or ""
    width, height = 1280, 720
    fps = 30.0
    duration_s = 0.0
    codec = "unknown"

    dur_match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", stderr)
    if dur_match:
        h, m, s = float(dur_match.group(1)), float(dur_match.group(2)), float(dur_match.group(3))
        duration_s = h * 3600.0 + m * 60.0 + s

    stream_match = re.search(r"Stream #.*Video:\s*([a-zA-Z0-9_]+).*?(\d{2,5})x(\d{2,5})", stderr)
    if stream_match:
        codec = stream_match.group(1).lower()
        width = int(stream_match.group(2))
        height = int(stream_match.group(3))

    fps_match = re.search(r"(\d+(?:\.\d+)?)\s*(?:fps|tbr)", stderr)
    if fps_match:
        fps_val = float(fps_match.group(1))
        if 1.0 <= fps_val <= 240.0:
            fps = fps_val

    total_frames = max(1, int(round(duration_s * fps))) if duration_s > 0 else 0
    return {
        "fps": round(fps, 4),
        "total_frames": total_frames,
        "width": width,
        "height": height,
        "codec": codec,
        "duration_s": round(duration_s, 3),
    }


def probe_video(path: Path) -> dict[str, object]:
    """Probe video metadata using OpenCV with FFmpeg fallback."""
    cap = cv2.VideoCapture(str(path))
    if cap.isOpened():
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
        codec = _fourcc_to_str(fourcc_int).lower().strip()
        cap.release()
        if width > 0 and height > 0 and fps > 0:
            if total_frames <= 0:
                ff = _probe_with_ffmpeg(path)
                total_frames = int(ff["total_frames"] or 0)
            duration_s = total_frames / fps if total_frames > 0 else 0.0
            return {
                "fps": round(fps, 4),
                "total_frames": total_frames,
                "width": width,
                "height": height,
                "codec": codec,
                "duration_s": round(duration_s, 3),
            }
    return _probe_with_ffmpeg(path)


def _is_browser_h264_mp4(path: Path, info: dict[str, object]) -> bool:
    if path.suffix.lower() != ".mp4":
        return False
    codec = str(info.get("codec") or "").lower()
    return any(tag in codec for tag in ("h264", "avc1", "x264"))


def ensure_browser_mp4(
    input_path: Path,
    output_path: Path,
    progress_cb: ProgressCB = None,
) -> dict[str, object]:
    """Transcode (.mts/.avi/.mov/non-H.264) to browser-friendly H.264 .mp4, or copy if already compatible."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    info = probe_video(input_path)

    if _is_browser_h264_mp4(input_path, info):
        if input_path.resolve() != output_path.resolve():
            shutil.copy2(input_path, output_path)
        if progress_cb:
            progress_cb(100.0, "H.264 MP4 közvetlenül használható.")
        return probe_video(output_path)

    ffmpeg = get_ffmpeg_exe()
    duration_s = float(info.get("duration_s") or 0.0)
    if duration_s <= 0:
        ff_info = _probe_with_ffmpeg(input_path)
        duration_s = float(ff_info.get("duration_s") or 0.0)

    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(input_path),
        "-vf",
        # deinterlace camcorder .MTS (50i) fields only where the stream flags them as interlaced
        "yadif=mode=send_frame:parity=auto:deint=interlaced,scale=trunc(iw/2)*2:trunc(ih/2)*2",
        # constant frame rate: phone videos are variable-rate, while the analysis, the timeline and
        # the exported timings all use frame_index / fps
        "-fps_mode",
        "cfr",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "22",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",
        str(output_path),
    ]

    if progress_cb:
        progress_cb(3.0, f"Videó konvertálása H.264 MP4 formátumra ({input_path.suffix.upper()})...")

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )

    time_re = re.compile(r"time=(\d+):(\d+):(\d+(?:\.\d+)?)")
    stderr_lines: list[str] = []
    assert proc.stderr is not None
    for line in proc.stderr:
        stderr_lines.append(line)
        m = time_re.search(line)
        if m and progress_cb and duration_s > 0.1:
            t_cur = float(m.group(1)) * 3600.0 + float(m.group(2)) * 60.0 + float(m.group(3))
            pct = min(98.0, max(5.0, (t_cur / duration_s) * 98.0))
            progress_cb(pct, f"H.264 transzkódolás folyamatban ({pct:.0f}%)...")

    if proc.stdout:
        proc.stdout.close()
    proc.stderr.close()
    ret = proc.wait()
    if ret != 0 or not output_path.exists() or output_path.stat().st_size == 0:
        tail = "".join(stderr_lines[-10:])
        raise RuntimeError(f"FFmpeg transzkódolási hiba (kód {ret}): {tail}")

    if progress_cb:
        progress_cb(100.0, "H.264 preview elkészült.")
    return probe_video(output_path)


def extract_frame_bgr(video_path: Path, frame_idx: int) -> np.ndarray:
    """Read a single frame (0-indexed) as BGR uint8 array."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Nem sikerült megnyitni a videót: {video_path.name}")
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        target = max(0, min(frame_idx, total - 1)) if total > 0 else max(0, frame_idx)
        if target > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, target)
        ok, frame = cap.read()
        if not ok or frame is None:
            # Sequential fallback if random seek failed
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            last_good = None
            for i in range(target + 1):
                ok_seq, fr_seq = cap.read()
                if not ok_seq or fr_seq is None:
                    break
                last_good = fr_seq
                if i == target:
                    return fr_seq
            if last_good is not None:
                return last_good
            raise ValueError(f"A(z) {frame_idx}. képkocka nem olvasható ki.")
        return frame
    finally:
        cap.release()


def encode_jpeg(frame_bgr: np.ndarray, quality: int = 88) -> bytes:
    """Encode BGR frame to JPEG bytes."""
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("JPEG kódolási hiba.")
    return buf.tobytes()


class FFmpegVideoWriter:
    """Context manager writing raw BGR24 frames into a clean H.264 MP4 via FFmpeg."""

    def __init__(self, output_path: Path, width: int, height: int, fps: float, crf: int = 20) -> None:
        self.output_path = Path(output_path)
        self.width = int(width) - (int(width) % 2)
        self.height = int(height) - (int(height) % 2)
        self.fps = float(fps) if fps > 0 else 30.0
        self.crf = int(crf)
        self._proc: Optional[subprocess.Popen[bytes]] = None

    def __enter__(self) -> "FFmpegVideoWriter":
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        ffmpeg = get_ffmpeg_exe()
        cmd = [
            ffmpeg,
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{self.width}x{self.height}",
            "-r",
            f"{self.fps:.4f}",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            str(self.crf),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(self.output_path),
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        return self

    def write(self, frame_bgr: np.ndarray) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("FFmpegVideoWriter nincs megnyitva.")
        h, w = frame_bgr.shape[:2]
        if w != self.width or h != self.height:
            frame_bgr = cv2.resize(frame_bgr, (self.width, self.height), interpolation=cv2.INTER_AREA)
        if not frame_bgr.flags["C_CONTIGUOUS"]:
            frame_bgr = np.ascontiguousarray(frame_bgr)
        self._proc.stdin.write(frame_bgr.tobytes())

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._proc is None:
            return
        if self._proc.stdin:
            try:
                self._proc.stdin.close()
            except OSError:
                pass
        stderr_data = b""
        if self._proc.stderr:
            stderr_data = self._proc.stderr.read()
            self._proc.stderr.close()
        ret = self._proc.wait()
        if exc_type is None and ret != 0:
            msg = stderr_data.decode("utf-8", errors="replace")[-600:]
            raise RuntimeError(f"FFmpeg MP4 export hiba (kód {ret}): {msg}")
