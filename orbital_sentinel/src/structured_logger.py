"""
Structured, timestamped log writer (JSON Lines): one JSON object per
line, so the file can be tailed while the experiment runs and stays
small and valid even if the application is closed abruptly.

Core fields on every record: timestamp, step_id, expected_step,
detected_action, status, confidence. Additional context (mode,
evidence, alert latency) is added as extra keys.
"""
import json
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional


class StructuredLogger:
    def __init__(self, path: str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.touch()
        self._lock = threading.Lock()

    def append(self, step_id: Optional[int], expected: Optional[str],
               detected: Optional[str], status: str, confidence: float = 1.0,
               extra: Optional[dict] = None) -> dict:
        entry = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "step_id": step_id,
            "expected_step": expected,
            "detected_action": detected,
            "status": status,
            "confidence": round(float(confidence), 3),
        }
        if extra:
            entry.update(extra)
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        return entry

    def read_all(self) -> List[Dict]:
        if not self.path.exists():
            return []
        out = []
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        out.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue   # a half-written last line must not break reading
        return out

    def clear(self):
        with self._lock:
            self.path.write_text("", encoding="utf-8")
