"""
Self-contained HTML session report: what the protocol did, what was
flagged, whether each step was confirmed automatically or by manual
override, and the performance figures measured during the run. Meant to
be handed to a reviewer or attached as evidence.

Only measured values are shown. Anything not measured in the run is
omitted rather than estimated.
"""
import html
import statistics
import time
from typing import Dict, List, Optional

from .config import ProtocolConfig

CSS = """
body{font-family:Segoe UI,Arial,Helvetica,sans-serif;background:#f4f6fa;color:#16243a;margin:0;padding:32px}
.wrap{max-width:980px;margin:0 auto}
h1{font-size:24px;margin:0 0 4px}h2{font-size:16px;margin:28px 0 10px;color:#2a4a7a}
.sub{color:#5a6b8c;margin-bottom:20px}
.cards{display:flex;gap:12px;flex-wrap:wrap}
.card{background:#fff;border:1px solid #d5dcea;border-radius:4px;padding:12px 16px;min-width:150px}
.card b{display:block;font-size:22px}.card span{color:#5a6b8c;font-size:12px}
table{border-collapse:collapse;width:100%;background:#fff;border:1px solid #d5dcea}
th,td{padding:8px 10px;border-bottom:1px solid #e6ebf4;text-align:left;font-size:13px;vertical-align:top}
th{background:#16243a;color:#fff;font-weight:600}
.ok{color:#1e7a45;font-weight:600}.err{color:#c23b3b;font-weight:600}.info{color:#5a6b8c}
.note{background:#fff7e0;border:1px solid #e8c766;border-radius:4px;padding:10px 14px;font-size:13px;margin-top:14px}
code{background:#eef2f9;padding:1px 4px;border-radius:3px}
"""


def intensity_svg(points: List, markers: List, width: int = 900, height: int = 220) -> str:
    """Inline SVG of motion intensity over time. points: (t, 0..1). markers: (t, 'ok'|'err', label)."""
    if not points:
        return ""
    pad_l, pad_r, pad_t, pad_b = 44, 16, 14, 28
    t_max = max(max(p[0] for p in points), 1.0)
    w, h = width - pad_l - pad_r, height - pad_t - pad_b
    X = lambda t: pad_l + w * t / t_max
    Y = lambda v: pad_t + h * (1 - max(0.0, min(1.0, v)))
    line = " ".join(f"{X(t):.1f},{Y(v):.1f}" for t, v in points)
    area = f"{X(points[0][0]):.1f},{Y(0):.1f} " + line + f" {X(points[-1][0]):.1f},{Y(0):.1f}"
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="100%" role="img" '
             f'aria-label="Motion intensity over time">',
             f'<rect x="{pad_l}" y="{pad_t}" width="{w}" height="{h}" fill="#fff" stroke="#d5dcea"/>']
    for g in (0.25, 0.5, 0.75):
        parts.append(f'<line x1="{pad_l}" x2="{pad_l + w}" y1="{Y(g):.1f}" y2="{Y(g):.1f}" stroke="#e6ebf4"/>')
    parts.append(f'<polygon points="{area}" fill="#e0a23a" fill-opacity="0.25"/>')
    parts.append(f'<polyline points="{line}" fill="none" stroke="#c07a10" stroke-width="2"/>')
    for t, kind, label in markers:
        c = "#1e7a45" if kind == "ok" else "#c23b3b"
        parts.append(f'<line x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{pad_t}" y2="{pad_t + h}" stroke="{c}" stroke-width="1.5" stroke-dasharray="4 3"/>')
        parts.append(f'<text x="{X(t) + 3:.1f}" y="{pad_t + 11}" font-size="11" fill="{c}">{_esc(label)}</text>')
    for g, lab in ((0, "0"), (0.5, "0.5"), (1, "1")):
        parts.append(f'<text x="{pad_l - 6}" y="{Y(g) + 4:.1f}" font-size="11" text-anchor="end" fill="#5a6b8c">{lab}</text>')
    parts.append(f'<text x="{pad_l + w}" y="{height - 6}" font-size="11" text-anchor="end" fill="#5a6b8c">seconds into session ({t_max:.0f} s)</text>')
    parts.append("</svg>")
    return "".join(parts)


def _esc(x) -> str:
    return html.escape(str(x))


def _intensity_block(cfg, entries, intensity) -> str:
    if not intensity:
        return ""
    names = {s.id: s.label for s in cfg.steps}
    t0 = None
    markers = []
    # event times relative to the first tick are not stored in the log, so use order of events along the run
    ev = [e for e in entries if e.get("step_id") is not None and e.get("status") in ("OK", "ERROR")]
    if ev and intensity:
        span = intensity[-1][0]
        for i, e in enumerate(ev):
            t = e.get("t")
            if t is None:
                t = span * (i + 1) / (len(ev) + 1)
            markers.append((t, "ok" if e["status"] == "OK" else "err",
                            f"step {e['step_id'] + 1}" if e["status"] == "OK" else "alert"))
    svg = intensity_svg(intensity, markers)
    return ("<h2>Motion intensity</h2>" + svg +
            "<div class='note'>Movement intensity is the share of the image that moved, scaled so that 25 percent of the "
            "image moving equals 1.0. It measures movement, not temperature. Marker positions are spread evenly along "
            "the run when exact event times were not recorded.</div>")


def _telemetry_block(t) -> str:
    if not t or not t.get("enabled"):
        return ""
    rows = [("Link state at end of run", t.get("state", "")),
            ("Messages sent", t.get("sent_msgs", 0)), ("Messages acknowledged by base", t.get("acked", 0)),
            ("Messages still queued", t.get("pending", 0)),
            ("Telemetry bytes sent", t.get("bytes_sent", 0))]
    if t.get("ref_video_bytes"):
        rows.append(("Bytes of a low-profile video of the same session (measured encode, 320 px, 5 fps)", t["ref_video_bytes"]))
    body = "".join(f"<tr><td>{_esc(a)}</td><td>{_esc(b)}</td></tr>" for a, b in rows)
    return ("<h2>Station to base link</h2><table><tr><th>Item</th><th>Value</th></tr>" + body + "</table>"
            "<div class='note'>Link delay and bandwidth are settings chosen by the operator in the demo; they are not "
            "measurements of a real space link.</div>")


def build_report(cfg: ProtocolConfig, entries: List[Dict], stats: Dict,
                 detector_name: str, source_desc: str,
                 alert_latencies_ms: Optional[List[float]] = None,
                 recording_path: str = "", intensity: Optional[List] = None,
                 telemetry: Optional[Dict] = None) -> str:
    steps_ok: Dict[int, Dict] = {}
    errors = []
    for e in entries:
        if e.get("status") == "OK" and e.get("step_id") is not None:
            steps_ok[e["step_id"]] = e
        elif e.get("status") == "ERROR":
            errors.append(e)
    auto = sum(1 for e in steps_ok.values() if e.get("mode") == "auto")
    manual = sum(1 for e in steps_ok.values() if e.get("mode") == "manual")
    total = len(cfg.steps)

    cards = [
        (f"{len(steps_ok)} / {total}", "steps confirmed"),
        (str(auto), "confirmed automatically"),
        (str(manual), "confirmed by manual override"),
        (str(len(errors)), "errors flagged"),
    ]
    if stats.get("fps"):
        cards.append((f"{stats['fps']:.1f}", "average FPS"))
    if alert_latencies_ms:
        cards.append((f"{statistics.median(alert_latencies_ms):.0f} ms", "median alert dispatch latency"))

    rows = []
    for s in cfg.steps:
        e = steps_ok.get(s.id)
        if e:
            how = "automatic" if e.get("mode") == "auto" else "manual override"
            rows.append(f"<tr><td>{s.id + 1}</td><td>{_esc(s.label)}</td><td class='ok'>verified</td>"
                        f"<td>{how}</td><td>{_esc(e['timestamp'])}</td></tr>")
        else:
            rows.append(f"<tr><td>{s.id + 1}</td><td>{_esc(s.label)}</td><td class='info'>not reached</td>"
                        f"<td></td><td></td></tr>")

    err_rows = "".join(
        f"<tr><td>{_esc(e['timestamp'])}</td><td>{_esc(e.get('expected_step'))}</td>"
        f"<td class='err'>{_esc(e.get('detected_action'))}</td><td>{_esc(e.get('detail', ''))}</td>"
        f"<td>{_esc(e.get('mode', ''))}</td></tr>" for e in errors) or \
        "<tr><td colspan='5' class='info'>No errors flagged in this session.</td></tr>"

    perf = []
    for key, label in (("fps", "Frames per second (average)"), ("pose_ms", "Hand and pose tracking per frame (ms)"),
                       ("detect_ms", "Object detection per inference (ms)")):
        if stats.get(key):
            perf.append(f"<tr><td>{label}</td><td>{stats[key]:.1f}</td></tr>")
    if alert_latencies_ms:
        perf.append(f"<tr><td>Alert dispatch latency, median / max (ms)</td>"
                    f"<td>{statistics.median(alert_latencies_ms):.0f} / {max(alert_latencies_ms):.0f}</td></tr>")
    if stats.get("stream_kbps"):
        perf.append(f"<tr><td>Stream data rate (kbit/s)</td><td>{stats['stream_kbps']:.0f}</td></tr>")

    tools = "".join(f"<tr><td>{_esc(t.display)}</td><td>{_esc(', '.join(t.detector_classes))}</td></tr>"
                    for t in cfg.tools.values())

    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>Orbital Sentinel session report</title><style>{CSS}</style></head><body><div class="wrap">
<h1>Orbital Sentinel session report</h1>
<div class="sub">{_esc(cfg.experiment_id)}: {_esc(cfg.name)} &nbsp;|&nbsp; generated {time.strftime('%Y-%m-%d %H:%M:%S')}
&nbsp;|&nbsp; source: {_esc(source_desc)} &nbsp;|&nbsp; detector: {_esc(detector_name)}</div>
<div class="cards">{''.join(f"<div class='card'><b>{a}</b><span>{b}</span></div>" for a, b in cards)}</div>
<h2>Protocol timeline</h2>
<table><tr><th>#</th><th>Step</th><th>Result</th><th>Confirmed by</th><th>Time (UTC)</th></tr>{''.join(rows)}</table>
<h2>Flagged events</h2>
<table><tr><th>Time (UTC)</th><th>Expected step</th><th>Detected</th><th>Detail</th><th>Mode</th></tr>{err_rows}</table>
<h2>Measured performance</h2>
<table><tr><th>Metric</th><th>Value</th></tr>{''.join(perf) or "<tr><td colspan='2' class='info'>No performance data recorded.</td></tr>"}</table>
<div class="note">Alert dispatch latency is the time from the protocol decision to the speech engine starting the
utterance; audio device latency is not included. Recognition accuracy, precision and recall are not part of this report:
they require an annotated BAS-specific dataset.</div>
<h2>Tool stand-ins used in this run</h2>
<table><tr><th>Protocol tool</th><th>Detector classes (pretrained COCO)</th></tr>{tools}</table>
<div class="note">The detector is a pretrained general-purpose model; everyday props stand in for BAS tools until a
BAS-specific model is fine-tuned.</div>
{_intensity_block(cfg, entries, intensity)}
{_telemetry_block(telemetry)}
{f"<h2>Recording</h2><p><code>{_esc(recording_path)}</code></p>" if recording_path else ""}
</div></body></html>"""
