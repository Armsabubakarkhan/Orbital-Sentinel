# Orbital-Sentinel
Offline AI for Astronaut Activity Recognition
# Orbital Sentinel

An offline, onboard AI assistant that watches an experiment being carried out and checks every step against a predefined protocol.

Built by team **NexGen Creators** for Smart India Hackathon 2026, Problem Statement 26174: *AI Human Activity Recognition for On-board BAS Experiments*. Demonstrated on **BAS-EXP-07, Microbial Growth Assay**.

![Station window](docs/screenshots/station-window.png)

*Station window replaying a synthetic test clip with a scripted hand. It is not a recording of an astronaut or a real BAS rig.*

---

## The problem

- Support from Earth is limited by communication delay and restricted bandwidth.
- Experiments follow strict, sequential procedures, and one missed or out-of-order action can compromise the result.
- Paper checklists rely on the astronaut to verify each step and give no automatic alert.

## What Orbital Sentinel does

A fixed camera watches the rack. Everything runs on one computer with no network needed for core processing.

1. Detects hands and pose (MediaPipe) and candidate tools (YOLOv8n, ONNX).
2. Places hands and tools on the rack using four ArUco markers.
3. Checks the expected step with a protocol state machine: the right tool, in the right zone, held long enough, in the right order.
4. If a step is missed, wrong or out of sequence it raises an alert and does not advance. Weak evidence never advances a step.
5. Gives hands-free voice guidance and writes a timestamped JSONL log, an MP4 recording and an HTML report.
6. Sends only small status messages to a base station, never video.

```
Activity = Pose + Object identity + Hand-object interaction + Rack zone + Time
```

No single detection can complete a step. Several conditions must hold together.

![Process flow](docs/process-flow.png)

![Architecture](docs/architecture.png)

## Features

| Area | What is included |
|---|---|
| Perception | MediaPipe hands and pose, YOLOv8n tool detector running on CPU through OpenCV |
| Spatial | Rack-relative 2D zones from ArUco markers, printable rack mat |
| Protocol logic | State machine with dwell time, error cooldown, out-of-sequence and wrong-tool alerts |
| Operator support | Offline voice guidance (pyttsx3), next-step banner, manual confirm and flag buttons (always logged as manual) |
| Evidence | Timestamped JSONL log, annotated MP4, HTML session report |
| Monitoring | Motion heat overlay and motion intensity graph, 3D rack view |
| Base station | Separate window fed by small JSON messages over TCP, with store-and-forward, acknowledgements and de-duplication |
| Sessions | Several experiments in one session, with handover, skip, redo and a session report |

The motion heat overlay and graph show movement, not temperature. The 3D rack view is a render of the 2D rack position, not a 3D pose estimate.

![Base station window](docs/screenshots/base-station-window.png)

*Base station window after a replayed BAS-EXP-07 run on a synthetic clip.*

## Quick start

Requirements: Python 3.9 to 3.12 (3.13 is not supported by the MediaPipe version used) and a webcam, or a recorded video.

```bash
git clone https://github.com/<your-username>/orbital-sentinel.git
cd orbital-sentinel
```

Windows: double-click `run_demo.bat`.
Linux or macOS: `./run_demo.sh`

The first run installs the packages (internet needed once). Later runs are fully offline. The launcher runs a self-check first. Every line is a real test, so fix any FAIL before a demo.

Manual install:

```bash
python -m venv .venv
. .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py --selfcheck
python main.py
```

Print `tools/rack_mat_A4.png` at 100 percent on A4 landscape and lay it flat in front of the camera. See `DEMO_GUIDE.md` for a demo script.

## Usage

| Command | Purpose |
|---|---|
| `python main.py` | Live camera and GUI |
| `python main.py --selfcheck` | Test this computer before a demo |
| `python main.py --video clip.mp4` | Replay a recorded video through the GUI |
| `python main.py --headless --video clip.mp4 --no-voice` | No window, prints a summary, writes log and report |
| `python main.py --ground` | Base station window (receiver) |
| `python main.py --telemetry <ip>:5600` | Send status messages to a base station |
| `python main.py --telemetry <ip>:5600 --link-delay-ms 500 --link-kbps 8` | Same, with a simulated delayed, narrow link |
| `python main.py --plan config/session_plan.json` | Run several experiments in one session |
| `python tools/make_rack_mat.py --protocol <file> --out mat.png` | Print-ready rack mat for a protocol |
| `python -m pytest tests -q` | Run the automated tests |

### Two-laptop demo

1. Laptop B (base station): `python main.py --ground`. Note its IP address and allow Python through the firewall for port 5600.
2. Laptop A (station): `python main.py --telemetry <IP of laptop B>:5600`.
3. Untick **Link up** on laptop A, do two steps, then tick it again. Laptop B catches up with the queued messages in order.

On one laptop, press **Open base station view** in the station window. It listens on `127.0.0.1:5600`. Link delay and bandwidth are operator settings, not a model of a real space link.

### Several experiments in one session

`config/session_plan.json` lists the experiments to run in order. When one finishes, the app announces the next, shows a tool pre-check and waits for the operator to begin it (or starts it automatically with `--auto-start`). Skip, redo and out-of-order starts need a reason and are logged. Only BAS-EXP-07 is a real protocol. Add your own by following `PROTOCOL_AUTHORING.md`.

## Outputs

Written to `output/`:

- `run_*.jsonl`: one JSON object per event (timestamp, step, expected step, detected action, status, confidence, automatic or manual)
- `session_*.json` and `session_*.html`: session manifest and report for multi-experiment runs
- `session_*.mp4`: annotated recording
- `outbox_*.jsonl`: every status message queued on board

## Project structure

```
orbital-sentinel/
  main.py                 entry point and command line
  src/                    application code (pipeline, matcher, session, sequencer, GUI, telemetry)
  config/                 protocol files and session plan
  models/                 ONNX detector weights
  tests/                  pytest suite
  tools/                  rack mat generator
  DEMO_GUIDE.md           how to run the demo
  PROTOCOL_AUTHORING.md   how to add experiments
```

## Tech stack

Python, MediaPipe, YOLOv8n (ONNX through OpenCV, no PyTorch needed), OpenCV with ArUco, PyQt5, pyttsx3, JSON Lines, TCP sockets. Target deployment is a Jetson-class edge device.

## Testing

```bash
python -m pytest tests -q
```

The suite covers protocol validation, the state machine, detector and containment logic, calibration, logging, the report, telemetry, the session sequencer, and GUI and base station behaviour. These are software-logic tests. They are not a measure of AI recognition accuracy.

## Honest scope and limitations

- The detector is the pretrained COCO YOLOv8n model. Everyday props stand in for BAS tools through the mapping in `config/protocol_bas_exp07.json`. A BAS-specific model is the next phase.
- No accuracy, precision or recall figure is claimed, because no annotated BAS dataset exists yet.
- Only BAS-EXP-07 is modelled.
- Rack positioning is a 2D homography from four markers. Full 3D pose is future work.
- Thermal imaging and microbial detection are not part of this software. A normal camera cannot measure heat.
- Speeds were measured on a development CPU. A Jetson-class benchmark is pending.
- Alert latency means the time from decision to the speech engine starting. Audio device latency is not measured.

## Roadmap

1. Build a mock BAS-EXP-07 rig, record correct and wrong sequences, and annotate them.
2. Fine-tune YOLOv8 on the real tools and measure precision, recall, F1 and false alarms.
3. Benchmark on a Jetson-class device and measure end-to-end alert latency.
4. Add the real experiment protocols, then 3D orientation-agnostic reasoning.

## Security and privacy

- The app runs offline. It contains no API keys, accounts or cloud calls.
- Logs and recordings are stored only in the local `output/` folder.
- The only network traffic is the optional status messages and optional stream, sent to an address the operator sets.
- Incoming base station messages are size-limited and validated, and malformed lines are counted and ignored.

## Terms of use

Orbital Sentinel is a research and hackathon prototype provided as is. It is not flight-certified or safety-certified software and must not be used as the only check on a real experiment.

## Team

**NexGen Creators**, team leader Abubakar Khan. Track: Space Technology (Software). 

## License

No license has been chosen yet. Add a `LICENSE` file (for example MIT) before making the repository public if you want others to reuse the code.
