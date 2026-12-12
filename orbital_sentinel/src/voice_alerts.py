"""
Fully offline voice alerts (pyttsx3 uses the operating system's own
speech engine; no network call of any kind).

Every alert records its dispatch latency: the time from the moment the
protocol decision was made (speak() called) until the speech engine
started the utterance. Audio output adds device latency on top, which is
not measurable in software, so reports label this figure as "dispatch
latency".

If no speech engine exists (bare Linux boxes), the alert is shown as text
in the activity log instead of being lost silently.
"""
import queue
import threading
import time
from typing import Callable, List, Optional


class VoiceAlertEngine:
    def __init__(self, on_fallback_text: Optional[Callable[[str], None]] = None,
                 on_spoken: Optional[Callable[[str, float, bool], None]] = None,
                 enabled: bool = True):
        self.on_fallback_text = on_fallback_text
        self.on_spoken = on_spoken            # (text, dispatch_latency_ms, audible)
        self.enabled = enabled
        self.latencies_ms: List[float] = []
        self._queue: "queue.Queue" = queue.Queue()
        self._available = False
        self._engine = None
        self._stop = False
        self._init_error = ""
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    @property
    def available(self) -> bool:
        return self._available

    @property
    def init_error(self) -> str:
        return self._init_error

    def speak(self, text: str):
        """Non-blocking so the detection loop never waits for speech."""
        if self.enabled:
            self._queue.put((text, time.perf_counter()))

    # The engine is created inside the worker thread: pyttsx3 (SAPI on
    # Windows) must be used from the thread that created it.
    def _init_engine(self):
        try:
            import pyttsx3
            self._engine = pyttsx3.init()
            self._engine.setProperty("rate", 170)
            self._available = True
        except Exception as e:  # pragma: no cover - platform dependent
            self._available = False
            self._init_error = str(e)

    def _worker(self):
        self._init_engine()
        while not self._stop:
            try:
                text, t_decision = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue
            latency_ms = (time.perf_counter() - t_decision) * 1000.0
            self.latencies_ms.append(latency_ms)
            audible = False
            if self._available:
                try:
                    if self.on_spoken:
                        self.on_spoken(text, latency_ms, True)
                    self._engine.say(text)
                    self._engine.runAndWait()
                    audible = True
                    continue
                except Exception as e:  # pragma: no cover
                    self._available = False
                    self._init_error = str(e)
            if self.on_spoken:
                self.on_spoken(text, latency_ms, False)
            if self.on_fallback_text:
                self.on_fallback_text(text)

    def wait_idle(self, timeout: float = 10.0):
        t0 = time.time()
        while not self._queue.empty() and time.time() - t0 < timeout:
            time.sleep(0.05)

    def close(self):
        self._stop = True
        self._thread.join(timeout=1.5)
