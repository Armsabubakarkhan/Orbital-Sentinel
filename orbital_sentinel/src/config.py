"""
Protocol configuration: loads and strictly validates an experiment
protocol JSON file. Validation errors name the offending field, so a
typo in a hand-edited protocol is caught at start-up instead of showing
up as odd behaviour in front of a jury.

Zones are [x, y, w, h] in "rack space" (0..1) when the four ArUco
corner markers are visible, or in plain normalised frame space
otherwise.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


class ConfigError(ValueError):
    pass


@dataclass
class ToolSpec:
    name: str                       # protocol-level tool name, e.g. "vial"
    display: str                    # human-readable, e.g. "sample vial"
    detector_classes: List[str]     # detector class names that stand in for it


@dataclass
class StepSpec:
    id: int
    label: str
    zone: Tuple[float, float, float, float]
    tool: Optional[str]
    prompt: str                     # spoken / shown as "Next: <prompt>"

    def contains(self, point) -> bool:
        x, y = point
        zx, zy, zw, zh = self.zone
        return zx <= x <= zx + zw and zy <= y <= zy + zh


@dataclass
class ProtocolConfig:
    experiment_id: str
    name: str
    steps: List[StepSpec]
    tools: Dict[str, ToolSpec]
    dwell_seconds: float = 1.0
    grace_seconds: float = 0.5
    error_cooldown_seconds: float = 4.0
    containment_min_points: int = 2
    detect_confidence: float = 0.25
    notes: str = ""

    def tool_for_detector_class(self, class_name: str) -> Optional[str]:
        for tool in self.tools.values():
            if class_name in tool.detector_classes:
                return tool.name
        return None

    def all_detector_classes(self) -> List[str]:
        out: List[str] = []
        for tool in self.tools.values():
            for c in tool.detector_classes:
                if c not in out:
                    out.append(c)
        return out


def _need(d: dict, key: str, where: str):
    if key not in d:
        raise ConfigError(f"{where}: missing required field '{key}'")
    return d[key]


def parse_protocol(raw: dict) -> ProtocolConfig:
    tools: Dict[str, ToolSpec] = {}
    for tname, t in raw.get("tools", {}).items():
        classes = _need(t, "detector_classes", f"tools.{tname}")
        if not isinstance(classes, list) or not classes:
            raise ConfigError(f"tools.{tname}.detector_classes must be a non-empty list")
        tools[tname] = ToolSpec(tname, t.get("display", tname), [str(c) for c in classes])

    steps_raw = _need(raw, "steps", "protocol")
    if not isinstance(steps_raw, list) or not steps_raw:
        raise ConfigError("protocol.steps must be a non-empty list")

    steps: List[StepSpec] = []
    for i, s in enumerate(steps_raw):
        where = f"steps[{i}]"
        sid = _need(s, "id", where)
        if sid != i:
            raise ConfigError(f"{where}: id must be {i} (ids must be sequential from 0), got {sid}")
        label = _need(s, "label", where)
        zone = _need(s, "zone", where)
        if (not isinstance(zone, (list, tuple)) or len(zone) != 4
                or not all(isinstance(v, (int, float)) for v in zone)):
            raise ConfigError(f"{where}.zone must be [x, y, w, h]")
        x, y, w, h = zone
        if w <= 0 or h <= 0 or x < 0 or y < 0 or x + w > 1.0001 or y + h > 1.0001:
            raise ConfigError(f"{where}.zone must lie inside the 0..1 square with positive size")
        tool = s.get("tool")
        if tool is not None and tool not in tools:
            raise ConfigError(f"{where}.tool '{tool}' is not defined under 'tools'")
        steps.append(StepSpec(sid, label, (float(x), float(y), float(w), float(h)),
                              tool, s.get("prompt", label)))

    cfg = ProtocolConfig(
        experiment_id=raw.get("experiment_id", "EXP"),
        name=raw.get("name", "Experiment"),
        steps=steps,
        tools=tools,
        dwell_seconds=float(raw.get("dwell_seconds", 1.0)),
        grace_seconds=float(raw.get("grace_seconds", 0.5)),
        error_cooldown_seconds=float(raw.get("error_cooldown_seconds", 4.0)),
        containment_min_points=int(raw.get("containment_min_points", 2)),
        detect_confidence=float(raw.get("detect_confidence", 0.25)),
        notes=raw.get("notes", ""),
    )
    if cfg.dwell_seconds <= 0:
        raise ConfigError("dwell_seconds must be > 0")
    if cfg.grace_seconds < 0:
        raise ConfigError("grace_seconds must be >= 0")
    if cfg.containment_min_points < 1:
        raise ConfigError("containment_min_points must be >= 1")
    return cfg


def load_protocol(path) -> ProtocolConfig:
    p = Path(path)
    if not p.exists():
        raise ConfigError(f"protocol file not found: {p}")
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ConfigError(f"{p.name} is not valid JSON: {e}")
    return parse_protocol(raw)
