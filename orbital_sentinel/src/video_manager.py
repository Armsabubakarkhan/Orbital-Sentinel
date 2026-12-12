"""
Video handling.

* Local recording is the source of truth: every session is written to
  disk at full processing resolution, whatever the network does.
* Optional IP streaming pushes JPEG frames over UDP to a mission-control
  address (see stream_protocol.py / stream_receiver.py).
* Low-bandwidth profile: for a constrained link the stream is downscaled,
  frame-rate limited and more strongly JPEG-compressed, while the local
  recording keeps full quality. Bytes sent are counted so the saving is
  measured, not assumed.
"""
import socket
import time
from pathlib import Path
from typing import Optional

import cv2

from .stream_protocol import pack_frame

PROFILES = {
    #            max_width  fps   jpeg_quality
    "full": (None, 20.0, 70),
    "low":  (320, 5.0, 35),
}


class VideoManager:
    def __init__(self, output_dir: str, stream_ip: Optional[str] = None,
                 stream_port: int = 5005, profile: str = "full"):
        if profile not in PROFILES:
            raise ValueError(f"unknown stream profile '{profile}' (use full or low)")
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.stream_ip = stream_ip
        self.stream_port = stream_port
        self.profile = profile
        self.max_width, self.stream_fps, self.jpeg_quality = PROFILES[profile]
        self._writer: Optional[cv2.VideoWriter] = None
        self._sock: Optional[socket.socket] = None
        self._frame_id = 0
        self._last_sent = 0.0
        self.bytes_sent = 0
        self.frames_sent = 0
        self.frames_written = 0
        self._t_start = 0.0
        self.recording_path = ""
        if self.stream_ip:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def start(self, frame_width: int, frame_height: int, fps: float = 20.0) -> str:
        self.recording_path = str(self.output_dir / f"session_{time.strftime('%Y%m%d_%H%M%S')}.mp4")
        self._writer = cv2.VideoWriter(self.recording_path, cv2.VideoWriter_fourcc(*"mp4v"),
                                       fps, (frame_width, frame_height))
        self._t_start = time.time()
        if self.stream_ip and self._sock is None:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        return self.recording_path

    def write(self, frame_bgr):
        if self._writer is not None:
            self._writer.write(frame_bgr)
            self.frames_written += 1
        if self._sock is not None:
            self._maybe_stream(frame_bgr)

    def encode_for_stream(self, frame_bgr) -> bytes:
        f = frame_bgr
        if self.max_width and f.shape[1] > self.max_width:
            scale = self.max_width / f.shape[1]
            f = cv2.resize(f, (self.max_width, int(f.shape[0] * scale)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        return buf.tobytes() if ok else b""

    def _maybe_stream(self, frame_bgr):
        now = time.time()
        if now - self._last_sent < 1.0 / self.stream_fps:
            return
        self._last_sent = now
        data = self.encode_for_stream(frame_bgr)
        if not data:
            return
        self._frame_id = (self._frame_id + 1) % 65536
        for pkt in pack_frame(self._frame_id, data):
            try:
                self._sock.sendto(pkt, (self.stream_ip, self.stream_port))
                self.bytes_sent += len(pkt)
            except OSError:
                pass   # a dropped stream packet must never block logging or recording
        self.frames_sent += 1

    @property
    def stream_kbps(self) -> float:
        dt = max(1e-6, time.time() - self._t_start) if self._t_start else 0
        return (self.bytes_sent * 8 / 1000.0 / dt) if dt else 0.0

    def stop(self):
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        if self._sock is not None:
            self._sock.close()
            self._sock = None
