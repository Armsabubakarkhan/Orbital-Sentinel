"""
Wire format shared by the on-board sender (video_manager) and the
mission-control receiver (stream_receiver.py): each JPEG frame is split
into UDP chunks, each prefixed by a 6-byte header
    frame_id (uint16) | total_chunks (uint16) | chunk_index (uint16)
Plain UDP + JPEG means no extra service is needed on either machine.
"""
import struct
from typing import Dict, List, Optional

MAX_UDP_PAYLOAD = 60000
HEADER = struct.Struct("!HHH")


def pack_frame(frame_id: int, jpeg_bytes: bytes) -> List[bytes]:
    chunks = [jpeg_bytes[i:i + MAX_UDP_PAYLOAD]
              for i in range(0, len(jpeg_bytes), MAX_UDP_PAYLOAD)] or [b""]
    total = len(chunks)
    return [HEADER.pack(frame_id & 0xFFFF, total, i) + c for i, c in enumerate(chunks)]


class Reassembler:
    """Collects chunks and yields complete JPEG byte strings. Stale
    partial frames are dropped so memory stays bounded under packet loss."""

    def __init__(self, max_pending: int = 30):
        self.buffers: Dict[int, Dict[int, bytes]] = {}
        self.max_pending = max_pending

    def feed(self, packet: bytes) -> Optional[bytes]:
        if len(packet) < HEADER.size:
            return None
        frame_id, total, idx = HEADER.unpack(packet[:HEADER.size])
        if total == 0 or idx >= total:
            return None
        buf = self.buffers.setdefault(frame_id, {})
        buf[idx] = packet[HEADER.size:]
        out = None
        if len(buf) == total:
            out = b"".join(buf[i] for i in range(total))
            del self.buffers[frame_id]
        while len(self.buffers) > self.max_pending:
            del self.buffers[min(self.buffers)]
        return out
