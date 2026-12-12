import time
import numpy as np
import pytest
from src.motion import MotionHeat, FULL_SCALE_FRACTION
from src.viz3d import Camera, project, rack_to_world, box_faces, ease
from src.telemetry import (TelemetrySender, TelemetryReceiver, LinkSim, parse_target, encode)


# ------------------------------------------------------------- motion
def _frame(x=None, size=(240, 320), val=200):
    f = np.full((size[0], size[1], 3), 60, np.uint8)
    if x is not None:
        f[80:160, x:x + 60] = val
    return f


def test_still_scene_has_zero_intensity():
    m = MotionHeat()
    for _ in range(6):
        r = m.update(_frame())
    assert r.intensity == 0.0 and r.heat.max() == 0.0


def test_moving_object_gives_intensity_and_localised_heat():
    m = MotionHeat()
    m.update(_frame(10))
    r = None
    for x in range(30, 180, 25):
        r = m.update(_frame(x))
    assert r.intensity > 0.1
    hy, hx = np.unravel_index(np.argmax(r.heat), r.heat.shape)
    assert 0.2 < hy / r.heat.shape[0] < 0.8                 # the band where the object moves
    assert r.heat[:6].max() == 0.0                          # top of the image stays cold


def test_intensity_is_clamped_and_scaled():
    m = MotionHeat()
    m.update(np.zeros((240, 320, 3), np.uint8))
    r = m.update(np.full((240, 320, 3), 255, np.uint8))      # whole image changes
    assert r.intensity == 1.0 and FULL_SCALE_FRACTION == 0.25


def test_heat_trail_fades_after_motion_stops():
    m = MotionHeat()
    m.update(_frame(10)); m.update(_frame(120))
    peak = m.update(_frame(120)).heat.max()
    for _ in range(25):
        r = m.update(_frame(120))
    assert r.heat.max() < peak * 0.1


def test_render_colours_only_moving_pixels_and_keeps_shape():
    frame = _frame()
    heat = np.zeros((60, 80), np.float32); heat[20:40, 30:50] = 1.0
    out = MotionHeat.render(frame, heat)
    assert out.shape == frame.shape and out.dtype == np.uint8
    assert np.array_equal(out[:30], frame[:30])              # untouched far from the heat
    assert not np.array_equal(out[120, 160], frame[120, 160])


# -------------------------------------------------------------- viz3d
def test_projection_centre_and_depth_order():
    cam = Camera()
    cx, cy, _ = project((0, 0, 0), cam, 800, 600)
    assert abs(cx - 400) < 1e-6 and abs(cy - 300) < 1e-6
    far = project((0, 0.5, 0), cam, 800, 600); near = project((0, -0.5, 0), cam, 800, 600)
    assert far[2] > near[2] and far[1] < near[1]             # far is deeper and higher on screen
    tall = project((0, 0, 0.3), cam, 800, 600)
    assert tall[1] < 300 and tall[2] < 3.2 + 1e-6            # raised points go up and toward the camera


def test_yaw_full_turn_returns_to_same_point():
    a = project((0.4, 0.2, 0.1), Camera(yaw=0.0), 800, 600)
    b = project((0.4, 0.2, 0.1), Camera(yaw=2 * np.pi), 800, 600)
    assert np.allclose(a, b, atol=1e-6)


def test_rack_space_corners_map_to_mat_corners():
    assert rack_to_world(0, 0) == (-0.705, 0.5, 0.0) and rack_to_world(1, 1)[0] == pytest.approx(0.705)


def test_box_has_five_visible_faces_and_ease_converges():
    assert len(box_faces(0, 0, 1, 1, 0, 1)) == 5
    v = 0.0
    for _ in range(60):
        v = ease(v, 1.0)
    assert v == pytest.approx(1.0, abs=1e-3)


# ---------------------------------------------------------- telemetry
def _wait(cond, t=5.0):
    end = time.time() + t
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


@pytest.fixture
def pair(tmp_path):
    rx = TelemetryReceiver(port=0, host="127.0.0.1", log_path=str(tmp_path / "ground.jsonl"))
    link = LinkSim()
    tx = TelemetrySender("127.0.0.1", rx.port, "s1", str(tmp_path / "outbox.jsonl"), link)
    yield tx, rx, link
    tx.close(0.2); rx.close()


def test_messages_arrive_in_order_and_are_acknowledged(pair):
    tx, rx, _ = pair
    for i in range(20):
        tx.enqueue("tick", n=i)
    assert _wait(lambda: len(rx.messages) == 20 and tx.pending == 0)
    assert [m["n"] for m in rx.messages] == list(range(20))
    assert [m["seq"] for m in rx.messages] == list(range(1, 21))
    assert rx.gaps == [] and rx.duplicates == 0


def test_outbox_file_holds_everything_even_with_no_receiver(tmp_path):
    tx = TelemetrySender("127.0.0.1", 9, "s2", str(tmp_path / "o.jsonl"))   # nothing listens on port 9
    tx.enqueue("event", step=1); tx.enqueue("event", step=2)
    time.sleep(0.5)
    assert tx.pending == 2 and "offline" in tx.state
    assert len((tmp_path / "o.jsonl").read_text().splitlines()) == 2
    tx.close(0.1)


def test_store_and_forward_delivers_everything_after_link_returns(pair):
    tx, rx, link = pair
    tx.enqueue("tick", n=0)
    assert _wait(lambda: len(rx.messages) == 1 and tx.pending == 0)
    link.up = False
    for i in range(1, 11):
        tx.enqueue("event", n=i)
    time.sleep(0.4)
    assert len(rx.messages) == 1 and tx.pending == 10 and "link down" in tx.state
    link.up = True
    assert _wait(lambda: len(rx.messages) == 11 and tx.pending == 0)
    assert [m["n"] for m in rx.messages] == list(range(11))
    assert rx.gaps == []


def test_receiver_restart_resends_unacked_without_loss_or_duplicates(tmp_path):
    rx = TelemetryReceiver(port=0, host="127.0.0.1"); port = rx.port
    tx = TelemetrySender("127.0.0.1", port, "s3", None, LinkSim())
    tx.enqueue("tick", n=1)
    assert _wait(lambda: tx.pending == 0)
    rx.close(); time.sleep(0.3)
    for n in (2, 3):
        tx.enqueue("tick", n=n)
    rx2 = TelemetryReceiver(port=port, host="127.0.0.1")
    assert _wait(lambda: tx.pending == 0, 8)
    assert sorted(m["n"] for m in rx2.messages) == [2, 3]
    tx.close(0.1); rx2.close()


def test_duplicates_are_ignored_but_acknowledged():
    import socket
    rx = TelemetryReceiver(port=0, host="127.0.0.1")
    s = socket.create_connection(("127.0.0.1", rx.port))
    m = encode({"v": 1, "session": "x", "seq": 1, "type": "tick"})
    s.sendall(m + m)
    s.settimeout(2); data = b""
    while data.count(b"ACK") < 2:
        data += s.recv(100)
    assert len(rx.messages) == 1 and rx.duplicates == 1
    s.close(); rx.close()


def test_gap_in_sequence_is_reported():
    import socket
    rx = TelemetryReceiver(port=0, host="127.0.0.1")
    s = socket.create_connection(("127.0.0.1", rx.port))
    for seq in (1, 2, 5):
        s.sendall(encode({"v": 1, "session": "g", "seq": seq, "type": "tick"}))
    assert _wait(lambda: len(rx.messages) == 3)
    assert rx.gaps == [("g", 3, 4)]
    s.close(); rx.close()


def test_garbage_lines_are_counted_not_fatal():
    import socket
    rx = TelemetryReceiver(port=0, host="127.0.0.1")
    s = socket.create_connection(("127.0.0.1", rx.port))
    s.sendall(b"not json\n{\"seq\": \"x\"}\n" + encode({"v": 1, "session": "g", "seq": 1, "type": "tick"}))
    assert _wait(lambda: len(rx.messages) == 1)
    assert rx.bad_lines == 2
    s.close(); rx.close()


def test_simulated_delay_is_applied(pair):
    tx, rx, link = pair
    link.delay_ms = 400
    t0 = time.time(); tx.enqueue("tick")
    assert _wait(lambda: len(rx.messages) == 1)
    assert time.time() - t0 >= 0.38


def test_bandwidth_cap_slows_delivery(pair):
    tx, rx, link = pair
    link.kbps = 16                                    # 2000 bytes per second
    t0 = time.time()
    for i in range(6):
        tx.enqueue("tick", pad="x" * 300)             # about 6 x 350 bytes
    assert _wait(lambda: len(rx.messages) == 6, 10)
    assert time.time() - t0 >= 0.8                    # unthrottled this takes milliseconds


def test_parse_target():
    assert parse_target("192.168.1.5:7000") == ("192.168.1.5", 7000)
    assert parse_target("10.0.0.2") == ("10.0.0.2", 5600)
