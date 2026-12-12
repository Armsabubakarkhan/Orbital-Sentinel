import json
import pytest
from pathlib import Path
from src.config import load_protocol, parse_protocol, ConfigError

ROOT = Path(__file__).parent.parent


def good():
    return json.loads((ROOT / "config" / "protocol_bas_exp07.json").read_text())


def test_bundled_protocol_loads_and_has_five_steps():
    cfg = load_protocol(ROOT / "config" / "protocol_bas_exp07.json")
    assert cfg.experiment_id == "BAS-EXP-07"
    assert [s.label for s in cfg.steps] == [
        "Retrieve sample vial", "Open sample container", "Insert pipette & draw sample",
        "Transfer sample to growth medium", "Seal container & attach sensor probe"]


def test_tool_class_mapping():
    cfg = load_protocol(ROOT / "config" / "protocol_bas_exp07.json")
    assert cfg.tool_for_detector_class("bottle") == "vial"
    assert cfg.tool_for_detector_class("scissors") == "pipette"
    assert cfg.tool_for_detector_class("giraffe") is None


@pytest.mark.parametrize("mutate,msg", [
    (lambda d: d["steps"][1].update(id=5), "sequential"),
    (lambda d: d["steps"][0].update(zone=[0.9, 0.9, 0.5, 0.5]), "inside the 0..1"),
    (lambda d: d["steps"][0].update(zone=[0.1, 0.1]), "[x, y, w, h]"),
    (lambda d: d["steps"][0].update(tool="ghost"), "not defined"),
    (lambda d: d.update(dwell_seconds=0), "dwell_seconds"),
    (lambda d: d.update(steps=[]), "non-empty"),
    (lambda d: d["tools"]["vial"].update(detector_classes=[]), "non-empty"),
])
def test_invalid_protocols_are_rejected_with_a_clear_message(mutate, msg):
    d = good(); mutate(d)
    with pytest.raises(ConfigError) as e:
        parse_protocol(d)
    assert msg in str(e.value)


def test_missing_and_malformed_files(tmp_path):
    with pytest.raises(ConfigError):
        load_protocol(tmp_path / "nope.json")
    bad = tmp_path / "bad.json"; bad.write_text("{not json")
    with pytest.raises(ConfigError):
        load_protocol(bad)
