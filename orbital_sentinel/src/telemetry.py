"""
Station-to-base telemetry with store and forward.

The station side writes every message to a local outbox FIRST, so
nothing depends on the network. A sender thread delivers messages in order
over TCP and keeps each one until the base acknowledges it. If the link
drops (or the simulated link is switched off) messages wait and are sent
when it returns. The base de-duplicates by sequence number and reports gaps.

A message is one JSON line. A step event is a few hundred bytes, so this is
far smaller than a video stream.

LinkSim imposes a delay, a bandwidth cap and a link-down switch on the
SENDER, so the offline behaviour can be shown on two ordinary laptops. It is
a simulation with values chosen by the operator, not a model of a real
space link.
"""
import json
import select
import socket
import threading
import time
from collections import deque
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional, Set, Tuple

PROTOCOL_VERSION = 1
DEFAULT_PORT = 5600


class LinkSim:
    def __init__(self, delay_ms: float = 0.0, kbps: float = 0.0, up: bool = True):
        self.delay_ms = delay_ms
        self.kbps = kbps            # 0 = unlimited
        self.up = up


def encode(msg: Dict) -> bytes:
    return (json.dumps(msg, separators=(",", ":")) + "\n").encode("utf-8")


def parse_target(text: str, default_port: int = DEFAULT_PORT) -> Tuple[str, int]:
    text = text.strip()
    if ":" in text:
        host, port = text.rsplit(":", 1)
        return host or "127.0.0.1", int(port)
    return text or "127.0.0.1", default_port


# ------------------------------------------------------------------ sender
class TelemetrySender:
    def __init__(self, host: str, port: int, session_id: str, outbox_path: Optional[str] = None,
                 link: Optional[LinkSim] = None, clock: Callable[[], float] = time.time):
        self.host, self.port = host, port
        self.session_id = session_id
        self.link = link or LinkSim()
        self.clock = clock
        self.outbox_path = Path(outbox_path) if outbox_path else None
        if self.outbox_path:
            self.outbox_path.parent.mkdir(parents=True, exist_ok=True)
        self._seq = 0
        self._pending: Deque[Tuple[int, float, bytes]] = deque()   # seq, enqueue time, payload
        self._lock = threading.Lock()
        self._sock: Optional[socket.socket] = None
        self._buf = b""
        self._stop = threading.Event()
        self._sent_upto = 0                  # highest seq written to the current connection
        self.acked = 0
        self.bytes_sent = 0
        self.msgs_sent = 0
        self.state = "starting"
        self.last_error = ""
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    # public -------------------------------------------------------------
    def enqueue(self, mtype: str, **fields) -> int:
        with self._lock:
            self._seq += 1
            msg = {"v": PROTOCOL_VERSION, "session": self.session_id, "seq": self._seq,
                   "type": mtype, "ts": round(self.clock(), 3)}
            msg.update(fields)
            data = encode(msg)
            self._pending.append((self._seq, time.monotonic(), data))
            seq = self._seq
        if self.outbox_path:
            with self.outbox_path.open("ab") as f:
                f.write(data)
        return seq

    @property
    def pending(self) -> int:
        with self._lock:
            return len(self._pending)

    @property
    def last_seq(self) -> int:
        return self._seq

    def stats(self) -> Dict:
        return {"state": self.state, "pending": self.pending, "acked": self.acked,
                "sent_msgs": self.msgs_sent, "bytes_sent": self.bytes_sent, "last_error": self.last_error}

    def flush(self, timeout: float = 3.0) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self.pending == 0:
                return True
            time.sleep(0.02)
        return self.pending == 0

    def close(self, flush_timeout: float = 1.0):
        self.flush(flush_timeout)
        self._stop.set()
        self._thread.join(timeout=2)
        self._drop()

    # internals ----------------------------------------------------------
    def _drop(self):
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
        self._sock = None
        self._buf = b""
        self._sent_upto = 0

    def _connect(self) -> bool:
        try:
            s = socket.create_connection((self.host, self.port), timeout=0.6)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            s.setblocking(False)
            self._sock = s
            self._sent_upto = 0           # resend every unacknowledged message on a new connection
            self.last_error = ""
            return True
        except OSError as e:
            self.last_error = f"{type(e).__name__}"
            return False

    def _read_acks(self):
        if self._sock is None:
            return
        try:
            r, _, _ = select.select([self._sock], [], [], 0)
            if not r:
                return
            chunk = self._sock.recv(4096)
            if not chunk:
                raise OSError("closed")
            self._buf += chunk
        except (OSError, ValueError):
            self._drop()
            return
        while b"\n" in self._buf:
            line, self._buf = self._buf.split(b"\n", 1)
            if line.startswith(b"ACK "):
                try:
                    n = int(line[4:])
                except ValueError:
                    continue
                with self._lock:
                    self.acked = max(self.acked, n)
                    while self._pending and self._pending[0][0] <= self.acked:
                        self._pending.popleft()

    def _run(self):
        while not self._stop.is_set():
            if not self.link.up:
                if self._sock is not None:
                    self._drop()
                self.state = "link down (simulated)"
                time.sleep(0.05)
                continue
            if self._sock is None:
                if not self._connect():
                    self.state = "offline, queueing" if self.pending else "offline"
                    time.sleep(0.4)
                    continue
            self._read_acks()
            if self._sock is None:
                continue
            item = None
            with self._lock:
                for it in self._pending:
                    if it[0] > self._sent_upto:
                        item = it
                        break
            if item is None:
                self.state = "connected"
                time.sleep(0.01)
                continue
            seq, t_enq, data = item
            ready = t_enq + self.link.delay_ms / 1000.0
            if time.monotonic() < ready:
                time.sleep(min(0.01, ready - time.monotonic()))
                continue
            try:
                self._sock.setblocking(True)
                self._sock.sendall(data)
                self._sock.setblocking(False)
            except OSError:
                self._drop()
                self.last_error = "send failed"
                continue
            self._sent_upto = seq
            self.bytes_sent += len(data)
            self.msgs_sent += 1
            with self._lock:
                backlog = sum(1 for it in self._pending if it[0] > self._sent_upto)
            self.state = "catching up" if backlog > 3 else "connected"
            if self.link.kbps > 0:
                time.sleep(len(data) * 8.0 / (self.link.kbps * 1000.0))


# ---------------------------------------------------------------- receiver
class TelemetryReceiver:
    def __init__(self, port: int = DEFAULT_PORT, host: str = "0.0.0.0",
                 on_message: Optional[Callable[[Dict], None]] = None,
                 log_path: Optional[str] = None):
        self.on_message = on_message
        self.messages: List[Dict] = []
        self.seen: Dict[str, Set[int]] = {}
        self.duplicates = 0
        self.bad_lines = 0
        self.bytes_received = 0
        self.gaps: List[Tuple[str, int, int]] = []    # (session, first missing, last missing)
        self.last_rx = 0.0
        self.connections = 0
        self._next: Dict[str, int] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.log_path = Path(log_path) if log_path else None
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind((host, port))
        self._srv.listen(4)
        self._srv.settimeout(0.3)
        self.port = self._srv.getsockname()[1]
        self._threads: List[threading.Thread] = []
        self._conns: List[socket.socket] = []
        t = threading.Thread(target=self._accept, daemon=True)
        t.start()
        self._threads.append(t)

    def _accept(self):
        while not self._stop.is_set():
            try:
                conn, _ = self._srv.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            self.connections += 1
            self._conns.append(conn)
            t = threading.Thread(target=self._serve, args=(conn,), daemon=True)
            t.start()
            self._threads.append(t)

    def _serve(self, conn: socket.socket):
        conn.settimeout(0.5)
        buf = b""
        while not self._stop.is_set():
            try:
                chunk = conn.recv(8192)
            except socket.timeout:
                continue
            except OSError:
                break
            if not chunk:
                break
            self.bytes_received += len(chunk)
            buf += chunk
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                self._handle(line, conn)
        try:
            conn.close()
        except OSError:
            pass

    def _handle(self, line: bytes, conn: socket.socket):
        try:
            msg = json.loads(line.decode("utf-8"))
            seq = int(msg["seq"]); sess = str(msg["session"])
        except Exception:
            self.bad_lines += 1
            return
        new = False
        with self._lock:
            seen = self.seen.setdefault(sess, set())
            if seq in seen:
                self.duplicates += 1
            else:
                seen.add(seq)
                nxt = self._next.get(sess, 1)
                if seq > nxt:
                    self.gaps.append((sess, nxt, seq - 1))
                if seq >= nxt:
                    self._next[sess] = seq + 1
                self.messages.append(msg)
                new = True
            self.last_rx = time.monotonic()
        try:
            conn.sendall(f"ACK {seq}\n".encode())
        except OSError:
            pass
        if new:
            if self.log_path:
                with self.log_path.open("ab") as f:
                    f.write(line + b"\n")
            if self.on_message:
                try:
                    self.on_message(msg)
                except Exception:
                    pass

    def close(self):
        self._stop.set()
        for c in list(self._conns) + [self._srv]:
            try:
                c.close()
            except OSError:
                pass
