# Orbital Sentinel v3

On-board AI monitor for the BAS experiment protocol BAS-EXP-07 (Microbial Growth Assay).
Smart India Hackathon 2026, Problem Statement 26174, team NexGen Creators.

It watches a camera, tracks the hands, detects the tools, checks each step of the protocol in
order, speaks an offline voice alert when a step is wrong, and writes a tamper-evident JSONL log,
an MP4 recording and an HTML session report. Everything runs offline on one CPU. Nothing is
sent to any cloud service, and no API keys exist in this project.

## Run it

1. Install Python 3.9 to 3.12 (3.13 is not supported by the MediaPipe version used).
2. Windows: double-click `run_demo.bat`. Linux or macOS: `./run_demo.sh`.
   The first run installs the packages (internet needed once). Later runs are fully offline.
3. Read the self-check table. Every line is a real test. Fix any FAIL before presenting.
4. Print `tools/rack_mat_A4.png` at 100 percent on A4 landscape and lay it flat in front of the camera.
5. Press **Start**. Follow `DEMO_GUIDE.md`.

## New in v3

* **Motion heat map.** Pixels that moved glow amber to red over the video and fade as a short trail, so a moving person shows as a bright shape. Toggle with the Motion heat button. This is movement, not temperature.
* **Motion intensity graph.** Share of the image in motion over the last minute, with verified steps (numbers) and alerts (!) marked on it. Scale: 25 percent of the image moving equals 1.0.
* **3D rack view.** The rack mat drawn in 3D. Step zones rise when active, sink and turn green when verified, and flash red on an error. The hand is a pin with a trail. Drag with the mouse to rotate. It renders the 2D rack position from the markers; it is not a 3D pose estimate.
* **Station to base telemetry with store and forward.** Every step result, alert and a once-per-second status are sent as small JSON messages over TCP to a base station window on another laptop. Everything is written to a local outbox first. If the link is down, messages queue and are delivered in order when it returns. The base de-duplicates and reports gaps.
* **Simulated link controls.** Link on/off, delay (ms) and bandwidth cap (kbit/s) so offline and catch-up can be shown live. These are operator settings, not a model of a real space link.
* **Base station window.** Shows the steps turning green, alerts, the hand in the 3D view, the intensity graph, and link statistics, from the JSON messages only. It never receives video.

### Two laptop demo

1. Laptop B (base station): `run_ground.bat` (or `python main.py --ground`). Note its IP address (`ipconfig`). Allow Python through the firewall for port 5600 if asked.
2. Laptop A (station): `python main.py --telemetry <IP of laptop B>:5600`.
3. Untick Link up on laptop A, do two steps, then tick it again: laptop B catches up with the queued messages.

One laptop only: press Open base station view in the station window. It listens on 127.0.0.1:5600.

## Pipeline

frame, ArUco rack calibration (homography), MediaPipe hands and pose, YOLOv8 object detection
(ONNX through OpenCV, no PyTorch), hand-in-object containment, protocol state machine
(time based dwell), then voice alert, JSONL log, annotated video, optional UDP stream.

A step is verified when a hand holds the expected tool inside the step zone for one second.
A later step done early raises "out of sequence". The wrong tool in the right zone raises "wrong tool".
Weak evidence never advances a step.

## Commands

| Command | Purpose |
|---|---|
| `python main.py` | live camera and GUI |
| `python main.py --selfcheck` | test this computer before a demo |
| `python main.py --video clip.mp4` | replay a recorded video through the GUI |
| `python main.py --headless --video clip.mp4 --no-voice` | no window, prints a summary, writes log and report |
| `python main.py --ground` | base station window (receiver) |
| `python main.py --telemetry 192.168.1.50:5600 --link-delay-ms 500 --link-kbps 8` | send events to a base station with a simulated link |
| `python main.py --stream-ip 192.168.1.50 --stream-profile low` | low-bandwidth UDP stream (320 px, 5 fps) |
| `python stream_receiver.py` | viewer for the stream, on the receiving computer |
| `python tools/make_rack_mat.py` | regenerate the printable rack mat |
| `python -m pytest tests -q` | run the automated tests |

Other options: `--camera N`, `--detect-every N`, `--model`, `--classes`, `--conf`, `--no-calibration`, `--no-voice`, `--output-dir`.

## Outputs (in `output/`)

* `run_*.jsonl`: one JSON object per event with timestamp, step_id, expected_step, detected_action, status, confidence, and whether it was automatic or manual.
* `outbox_*.jsonl`: every telemetry message queued on board. On the base laptop, `ground_*.jsonl` holds what arrived.
* `session_*.mp4`: full quality annotated recording (even when the stream is in low mode).
* `run_*.html`: session report (Export report button).

## Honest scope

* The detector is the pretrained COCO YOLOv8n model. Everyday props stand in for BAS tools through the class mapping in `config/protocol_bas_exp07.json`. A BAS-specific model trained on annotated images is the next phase and plugs in with `--model` and `--classes`.
* Thermal imaging and microbial growth detection are not part of this software. A normal camera cannot measure heat, and heat is not an established way to see microbial spread. Detecting microbes would need a dedicated biological sensor (future work).
* No accuracy, precision or recall figure is claimed, because no annotated BAS dataset exists yet.
* The manual Confirm and Flag buttons exist for operator override and are always logged as `manual`.
* Rack-relative positioning is a 2D homography from four markers. Full 3D pose relative to the rack is future work.
* Alert latency in the report is dispatch latency (decision to speech engine start). Audio device latency is not measured.

## Layout

`src/` application code, `config/` protocol JSON, `models/` ONNX weights (416 and 640 input), `tests/` pytest suite, `tools/` rack mat generator.
