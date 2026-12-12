"""
Protocol state machine for an experiment such as BAS-EXP-07.

Evidence for a step is the combination of
    1. a hand inside the step's zone (rack space when calibrated),
    2. the step's expected tool detected inside that hand (containment),
    3. both held continuously for the dwell time.
A single noisy frame therefore cannot advance the protocol. Dwell is
measured in seconds, not frames, so behaviour does not depend on the
frame rate of the machine.

Decision logic per update:
    current step satisfied      -> keep timing -> COMPLETE and advance
    else a LATER step satisfied -> keep timing -> ERROR (out of sequence / skipped step)
    else the wrong tool is held in the current zone -> ERROR (wrong tool)
    else                        -> keep observing, no state change

If evidence is insufficient (no hand, no tool, flicker shorter than the
grace period) the step is NOT advanced and observation continues.
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Dict, FrozenSet, List, Optional, Tuple
import time

from .config import ProtocolConfig, StepSpec


class StepStatus(Enum):
    PENDING = "pending"
    ACTIVE = "active"
    DONE = "done"
    ERROR = "error"


@dataclass
class HandObs:
    point: Tuple[float, float]           # palm centre in rack / frame space (0..1)
    tools: FrozenSet[str] = frozenset()  # protocol tool names detected inside this hand
    source: str = "hand"


@dataclass
class MatchEvent:
    kind: str                            # "COMPLETE" | "ERROR"
    step_index: int
    detail: str
    mode: str = "auto"                   # "auto" | "manual"
    error_type: str = ""                 # "out_of_sequence" | "wrong_tool" | "manual"
    evidence: Dict = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


class ProtocolMatcher:
    ERROR_FLASH_SECONDS = 1.8

    def __init__(self, cfg: ProtocolConfig, require_tools: bool = True,
                 on_event: Optional[Callable[[MatchEvent], None]] = None):
        self.cfg = cfg
        self.steps: List[StepSpec] = cfg.steps
        self.require_tools = require_tools
        self.on_event = on_event
        self.reset()

    # ------------------------------------------------------------ state
    def reset(self):
        self.current_index = 0
        self.status: Dict[int, StepStatus] = {s.id: StepStatus.PENDING for s in self.steps}
        self.status[self.steps[0].id] = StepStatus.ACTIVE
        self._cur_since: Optional[float] = None
        self._cur_last: float = 0.0
        self._fut: Dict[int, List[float]] = {}        # idx -> [since, last_seen]
        self._fut_fired: Dict[int, bool] = {}
        self._wrong: Dict[str, List[float]] = {}      # tool -> [since, last_seen]
        self._wrong_fired: Dict[str, bool] = {}
        self._cooldown_until = 0.0
        self._flash_until: Dict[int, float] = {}

    @property
    def finished(self) -> bool:
        return self.current_index >= len(self.steps)

    @property
    def current_step(self) -> Optional[StepSpec]:
        return None if self.finished else self.steps[self.current_index]

    def next_prompt(self) -> str:
        s = self.current_step
        return "All steps verified" if s is None else s.prompt

    def dwell_progress(self, now: Optional[float] = None) -> float:
        if self._cur_since is None or self.finished:
            return 0.0
        now = time.monotonic() if now is None else now
        return max(0.0, min(1.0, (now - self._cur_since) / self.cfg.dwell_seconds))

    # --------------------------------------------------------- evidence
    def _satisfies(self, step: StepSpec, hand: HandObs) -> bool:
        if not step.contains(hand.point):
            return False
        if self.require_tools and step.tool is not None:
            return step.tool in hand.tools
        return True

    def _any(self, step: StepSpec, hands: List[HandObs]) -> Optional[HandObs]:
        for h in hands:
            if self._satisfies(step, h):
                return h
        return None

    # ----------------------------------------------------------- update
    def update(self, hands: List[HandObs], now: Optional[float] = None) -> Optional[MatchEvent]:
        now = time.monotonic() if now is None else now
        if self.finished:
            return None
        cfg = self.cfg
        cur = self.current_step

        # 1) current step
        hit = self._any(cur, hands)
        if hit is not None:
            if self._cur_since is None:
                self._cur_since = now
            self._cur_last = now
            self._fut.clear(); self._wrong.clear()
            if now - self._cur_since >= cfg.dwell_seconds:
                ev = {"tool": cur.tool, "dwell_s": round(now - self._cur_since, 2),
                      "tools_verified": self.require_tools}
                return self._complete_current("auto", ev)
            return None
        if self._cur_since is not None and now - self._cur_last > cfg.grace_seconds:
            self._cur_since = None       # evidence lost: insufficient, do not advance

        # 2) a later step performed early
        seen_now = set()
        for idx in range(self.current_index + 1, len(self.steps)):
            st = self.steps[idx]
            h = self._any(st, hands)
            if h is None:
                continue
            seen_now.add(idx)
            rec = self._fut.get(idx)
            if rec is None:
                rec = self._fut[idx] = [now, now]
            rec[1] = now
            if (now - rec[0] >= cfg.dwell_seconds and not self._fut_fired.get(idx)
                    and now >= self._cooldown_until):
                self._fut_fired[idx] = True
                self._cooldown_until = now + cfg.error_cooldown_seconds
                skipped = list(range(self.current_index, idx))
                return self._raise_error(
                    "out_of_sequence",
                    f"Step {idx + 1} '{st.label}' attempted before step {cur.id + 1} "
                    f"'{cur.label}' (skipped: {', '.join(str(s + 1) for s in skipped)})",
                    {"attempted_step": idx + 1, "expected_step": cur.id + 1,
                     "tool": st.tool, "dwell_s": round(now - rec[0], 2)})
        for idx in list(self._fut):
            if idx not in seen_now and now - self._fut[idx][1] > cfg.grace_seconds:
                del self._fut[idx]; self._fut_fired.pop(idx, None)

        # 3) wrong tool held in the current step's zone
        if self.require_tools and cur.tool is not None:
            wrong_now = set()
            for h in hands:
                if not cur.contains(h.point):
                    continue
                for t in h.tools:
                    if t != cur.tool:
                        wrong_now.add(t)
            for t in wrong_now:
                rec = self._wrong.get(t)
                if rec is None:
                    rec = self._wrong[t] = [now, now]
                rec[1] = now
                if (now - rec[0] >= cfg.dwell_seconds and not self._wrong_fired.get(t)
                        and now >= self._cooldown_until):
                    self._wrong_fired[t] = True
                    self._cooldown_until = now + cfg.error_cooldown_seconds
                    td = cfg.tools[t].display if t in cfg.tools else t
                    ed = cfg.tools[cur.tool].display if cur.tool in cfg.tools else cur.tool
                    return self._raise_error(
                        "wrong_tool",
                        f"Wrong tool for step {cur.id + 1}: {td} in hand, expected {ed}",
                        {"held_tool": t, "expected_tool": cur.tool,
                         "dwell_s": round(now - rec[0], 2)})
            for t in list(self._wrong):
                if t not in wrong_now and now - self._wrong[t][1] > cfg.grace_seconds:
                    del self._wrong[t]; self._wrong_fired.pop(t, None)
        return None

    # --------------------------------------------------------- manual
    def force_complete(self) -> Optional[MatchEvent]:
        if self.finished:
            return None
        return self._complete_current("manual", {"manual": True})

    def force_error(self, reason: str = "manually triggered out-of-sequence check") -> MatchEvent:
        idx = self.current_index if not self.finished else len(self.steps) - 1
        evt = MatchEvent("ERROR", idx, reason, mode="manual", error_type="manual")
        if not self.finished:
            self.status[self.steps[idx].id] = StepStatus.ERROR
            self._flash_until[self.steps[idx].id] = time.monotonic() + self.ERROR_FLASH_SECONDS
        if self.on_event:
            self.on_event(evt)
        return evt

    # -------------------------------------------------------- internals
    def _complete_current(self, mode: str, evidence: dict) -> MatchEvent:
        step = self.current_step
        idx = self.current_index
        self.status[step.id] = StepStatus.DONE
        self.current_index += 1
        self._cur_since = None
        self._fut.clear(); self._fut_fired.clear(); self._wrong.clear(); self._wrong_fired.clear()
        if not self.finished:
            self.status[self.current_step.id] = StepStatus.ACTIVE
        evt = MatchEvent("COMPLETE", idx,
                         f"Step {step.id + 1} '{step.label}' completed ({mode})",
                         mode=mode, evidence=evidence)
        if self.on_event:
            self.on_event(evt)
        return evt

    def _raise_error(self, error_type: str, detail: str, evidence: dict) -> MatchEvent:
        step = self.current_step
        self.status[step.id] = StepStatus.ERROR
        self._flash_until[step.id] = time.monotonic() + self.ERROR_FLASH_SECONDS
        evt = MatchEvent("ERROR", self.current_index, detail, mode="auto",
                         error_type=error_type, evidence=evidence)
        if self.on_event:
            self.on_event(evt)
        return evt

    def clear_expired_error_flags(self, now: Optional[float] = None):
        now = time.monotonic() if now is None else now
        for sid, until in list(self._flash_until.items()):
            if now >= until:
                if self.status.get(sid) == StepStatus.ERROR:
                    self.status[sid] = StepStatus.ACTIVE
                del self._flash_until[sid]
