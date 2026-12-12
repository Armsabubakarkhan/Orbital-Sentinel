#!/usr/bin/env python3
"""
Orbital Sentinel: on-board AI activity and protocol validator
SIH 2026, Problem Statement 26174, team NexGen Creators

    python main.py                         live camera + desktop GUI
    python main.py --selfcheck             test this computer before a demo
    python main.py --video clip.mp4        replay a recorded video through the GUI
    python main.py --headless --video clip.mp4 --no-voice   no window, prints a summary
    python main.py --stream-ip 192.168.1.50 --stream-profile low
    python main.py --ground                          base station window (second laptop)
    python main.py --telemetry 192.168.1.50:5600     send events to that base station
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.session import DEFAULT_MODEL, DEFAULT_PROTOCOL, Options, Session
from src.telemetry import DEFAULT_PORT


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Orbital Sentinel")
    ap.add_argument("--protocol", default=str(DEFAULT_PROTOCOL))
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--video", help="replay a recorded video instead of the camera")
    ap.add_argument("--headless", action="store_true", help="no GUI window")
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--backend", choices=["mediapipe", "mock"], default="mediapipe")
    ap.add_argument("--detector", choices=["onnx", "none"], default="onnx")
    ap.add_argument("--model", default=str(DEFAULT_MODEL), help="YOLOv8 ONNX file (filename ending _416 sets 416 input)")
    ap.add_argument("--classes", help="text file with one class name per line (custom-trained model)")
    ap.add_argument("--conf", type=float, default=None)
    ap.add_argument("--detect-every", type=int, default=2)
    ap.add_argument("--stream-ip")
    ap.add_argument("--stream-port", type=int, default=5005)
    ap.add_argument("--stream-profile", choices=["full", "low"], default="full")
    ap.add_argument("--output-dir", default=str(Path(__file__).resolve().parent / "output"))
    ap.add_argument("--no-calibration", action="store_true")
    ap.add_argument("--no-voice", action="store_true")
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--telemetry", help="send events to a base station, host:port (default in the GUI: 127.0.0.1:5600)")
    ap.add_argument("--link-delay-ms", type=float, default=0.0, help="simulated link delay")
    ap.add_argument("--link-kbps", type=float, default=0.0, help="simulated bandwidth cap, 0 = none")
    ap.add_argument("--no-heat", action="store_true", help="start with the motion heat overlay off")
    ap.add_argument("--ground", action="store_true", help="run the base station window (receiver)")
    ap.add_argument("--listen-port", type=int, default=DEFAULT_PORT)
    return ap.parse_args(argv)


def to_options(a) -> Options:
    return Options(protocol=a.protocol, camera=a.camera, video=a.video, backend=a.backend,
                   detector=a.detector, model=a.model, classes=a.classes, conf=a.conf,
                   detect_every=a.detect_every, stream_ip=a.stream_ip, stream_port=a.stream_port,
                   stream_profile=a.stream_profile, output_dir=a.output_dir,
                   calibration=not a.no_calibration, voice=not a.no_voice,
                   heat=not a.no_heat, telemetry=a.telemetry, link_delay_ms=a.link_delay_ms,
                   link_kbps=a.link_kbps)


def main(argv=None) -> int:
    a = parse_args(argv)
    opt = to_options(a)
    if a.ground:
        from src.ground import run_ground
        return run_ground(a.listen_port, a.output_dir)
    if a.selfcheck:
        from src.selfcheck import run_selfcheck
        return run_selfcheck(opt)
    if a.headless:
        s = Session(opt)
        try:
            summary = s.run(max_seconds=a.max_seconds)
            rep = s.write_report()
        finally:
            s.close()
        c = summary["counters"]
        print(f"frames {summary['frames']}  steps {summary['steps_done']}/{summary['total_steps']}  "
              f"auto {c['auto_complete']}  manual {c['manual_complete']}  errors {c['errors']}")
        print("log:", summary["log"]); print("report:", rep); print("video:", summary["video"])
        return 0
    from src.gui import run_gui
    if opt.telemetry is None:
        opt.telemetry = f"127.0.0.1:{DEFAULT_PORT}"
    return run_gui(opt)


if __name__ == "__main__":
    sys.exit(main())
