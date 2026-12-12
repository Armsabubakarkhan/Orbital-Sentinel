import sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.structured_logger import StructuredLogger


def test_append_and_read_all():
    with tempfile.TemporaryDirectory() as d:
        path = str(Path(d) / "log.jsonl")
        logger = StructuredLogger(path)
        logger.append(0, "attach sensor probe", "attach sensor probe", "OK", 0.95)
        logger.append(1, "calibrate baseline", "remove sensor", "ERROR", 0.80)
        entries = logger.read_all()
        assert len(entries) == 2
        assert entries[0]["status"] == "OK"
        assert entries[1]["status"] == "ERROR"
        assert "timestamp" in entries[0]


def test_clear():
    with tempfile.TemporaryDirectory() as d:
        path = str(Path(d) / "log.jsonl")
        logger = StructuredLogger(path)
        logger.append(0, "a", "a", "OK")
        logger.clear()
        assert logger.read_all() == []
