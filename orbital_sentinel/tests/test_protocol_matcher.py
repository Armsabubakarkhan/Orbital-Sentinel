"""Decision-logic tests with injected time, so they are deterministic and
independent of machine speed."""
from pathlib import Path
import pytest
from src.config import load_protocol
from src.protocol_matcher import ProtocolMatcher, HandObs, StepStatus

ROOT = Path(__file__).parent.parent
cfg = load_protocol(ROOT / "config" / "protocol_bas_exp07.json")
STORAGE = (0.15, 0.75)       # inside step 1 zone
BENCH = (0.50, 0.50)         # steps 2 and 3 zone
MEDIUM = (0.80, 0.50)        # step 4 zone
PORT = (0.75, 0.15)          # step 5 zone
NOWHERE = (0.02, 0.02)


def run(m, hand, start, seconds, step=0.1):
    """Feed the same hand observation every `step` seconds."""
    t = start; evt = None; events = []
    while t <= start + seconds + 1e-9:
        e = m.update([hand] if hand else [], t)
        if e: events.append(e)
        t += step
    return events, t


def H(point, *tools):
    return HandObs(point, frozenset(tools))


def test_step_completes_only_after_dwell_time():
    m = ProtocolMatcher(cfg)
    events, t = run(m, H(STORAGE, "vial"), 0.0, 0.8)
    assert events == [] and m.current_index == 0          # 0.8 s < 1.0 s dwell
    events, t = run(m, H(STORAGE, "vial"), t, 0.4)
    assert [e.kind for e in events] == ["COMPLETE"]
    assert m.current_index == 1 and m.status[0] == StepStatus.DONE
    assert events[0].mode == "auto"


def test_single_noisy_frame_cannot_advance():
    m = ProtocolMatcher(cfg)
    assert m.update([H(STORAGE, "vial")], 0.0) is None
    for t in (0.1, 0.2, 0.3, 0.4):
        assert m.update([], t) is None      # evidence lost
    assert m.update([], 1.5) is None
    assert m.current_index == 0
    assert m.dwell_progress(1.5) == 0.0


def test_flicker_shorter_than_grace_does_not_reset_timer():
    m = ProtocolMatcher(cfg)
    run(m, H(STORAGE, "vial"), 0.0, 0.5)
    m.update([], 0.55)                      # 0.1 s gap < 0.5 s grace
    events, _ = run(m, H(STORAGE, "vial"), 0.6, 0.5)
    assert [e.kind for e in events] == ["COMPLETE"]


def test_zone_alone_is_not_enough_when_tool_is_required():
    m = ProtocolMatcher(cfg)
    events, _ = run(m, H(STORAGE), 0.0, 3.0)         # empty hand in the right zone
    assert events == [] and m.current_index == 0


def test_right_tool_in_wrong_zone_does_not_advance():
    m = ProtocolMatcher(cfg)
    events, _ = run(m, H(MEDIUM, "vial"), 0.0, 3.0)
    assert [e for e in events if e.kind == "COMPLETE"] == []
    assert m.current_index == 0


def test_without_tool_verification_zone_only_matching_is_used():
    m = ProtocolMatcher(cfg, require_tools=False)
    events, _ = run(m, H(STORAGE), 0.0, 1.2)
    assert [e.kind for e in events] == ["COMPLETE"]
    assert events[0].evidence["tools_verified"] is False


def test_skipping_a_step_raises_out_of_sequence_error_once():
    m = ProtocolMatcher(cfg)
    events, t = run(m, H(MEDIUM, "pipette"), 0.0, 5.0)   # step 4 attempted at step 1
    errs = [e for e in events if e.kind == "ERROR"]
    assert len(errs) == 1                                  # latched, no alert spam
    assert errs[0].error_type == "out_of_sequence"
    assert errs[0].evidence["attempted_step"] == 4 and errs[0].evidence["expected_step"] == 1
    assert m.current_index == 0                            # protocol did not advance
    assert "skipped" in errs[0].detail


def test_error_can_fire_again_after_condition_clears_and_cooldown():
    m = ProtocolMatcher(cfg)
    ev1, t = run(m, H(MEDIUM, "pipette"), 0.0, 1.5)
    run(m, None, t, 1.0)                                   # hand leaves
    ev2, _ = run(m, H(MEDIUM, "pipette"), t + 5.0, 1.5)    # after cooldown
    assert len(ev1) == 1 and len(ev2) == 1


def test_wrong_tool_in_current_zone_is_flagged():
    m = ProtocolMatcher(cfg)
    events, _ = run(m, H(STORAGE, "probe"), 0.0, 1.5)
    errs = [e for e in events if e.kind == "ERROR"]
    assert len(errs) == 1 and errs[0].error_type == "wrong_tool"
    assert errs[0].evidence["held_tool"] == "probe"


def test_current_step_has_priority_when_two_hands_present():
    m = ProtocolMatcher(cfg)
    t = 0.0; events = []
    while t < 1.3:
        e = m.update([H(STORAGE, "vial"), H(MEDIUM, "pipette")], t); t += 0.1
        if e: events.append(e)
    assert [e.kind for e in events] == ["COMPLETE"]


def test_full_correct_sequence_completes_all_five_steps():
    m = ProtocolMatcher(cfg)
    seq = [H(STORAGE, "vial"), H(BENCH, "container"), H(BENCH, "pipette"),
           H(MEDIUM, "pipette"), H(PORT, "probe")]
    t = 0.0; kinds = []
    for hand in seq:
        events, t = run(m, hand, t, 1.3)
        kinds += [e.kind for e in events]
        t += 1.0
    assert kinds == ["COMPLETE"] * 5
    assert m.finished and m.next_prompt() == "All steps verified"
    assert all(s == StepStatus.DONE for s in m.status.values())
    assert m.update([H(STORAGE, "vial")], t) is None      # nothing after completion


def test_dwell_progress_reports_fraction():
    m = ProtocolMatcher(cfg)
    m.update([H(STORAGE, "vial")], 10.0)
    assert m.dwell_progress(10.5) == pytest.approx(0.5)


def test_manual_overrides_are_marked_manual():
    m = ProtocolMatcher(cfg)
    e = m.force_complete()
    assert e.kind == "COMPLETE" and e.mode == "manual" and m.current_index == 1
    e = m.force_error()
    assert e.kind == "ERROR" and e.mode == "manual"


def test_reset_restores_initial_state():
    m = ProtocolMatcher(cfg)
    m.force_complete(); m.force_complete()
    m.reset()
    assert m.current_index == 0 and m.status[0] == StepStatus.ACTIVE
    assert all(m.status[i] == StepStatus.PENDING for i in range(1, 5))


def test_incidental_movement_is_ignored():
    m = ProtocolMatcher(cfg)
    events, _ = run(m, H(NOWHERE, "vial"), 0.0, 5.0)
    assert events == [] and m.current_index == 0
