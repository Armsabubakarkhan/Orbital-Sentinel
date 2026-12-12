#!/usr/bin/env python3
"""
Mission-control viewer for the on-board video stream.

    python stream_receiver.py --port 5005

Matches the wire format in src/stream_protocol.py. Shows the live feed
and, in the title bar, the measured frame rate and data rate.
"""
import argparse
import socket
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from src.stream_protocol import Reassembler


def main():
    ap = argparse.ArgumentParser(description="Orbital Sentinel mission-control stream viewer")
    ap.add_argument("--port", type=int, default=5005)
    ap.add_argument("--bind", default="0.0.0.0")
    args = ap.parse_args()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((args.bind, args.port))
    sock.settimeout(1.0)
    print(f"Listening for the on-board stream on {args.bind}:{args.port}  (press q in the window to quit)")

    asm = Reassembler()
    t0, frames, nbytes = time.time(), 0, 0
    title = "Mission Control - live feed"
    while True:
        try:
            pkt, _ = sock.recvfrom(65536)
        except socket.timeout:
            continue
        except KeyboardInterrupt:
            break
        nbytes += len(pkt)
        data = asm.feed(pkt)
        if data is None:
            continue
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            continue
        frames += 1
        dt = time.time() - t0
        if dt >= 1.0:
            cv2.setWindowTitle(title, f"{title}  |  {frames / dt:.1f} fps  |  {nbytes * 8 / 1000 / dt:.0f} kbit/s") \
                if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) >= 0 else None
            t0, frames, nbytes = time.time(), 0, 0
        cv2.imshow(title, frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
