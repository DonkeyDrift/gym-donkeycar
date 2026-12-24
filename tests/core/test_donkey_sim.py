#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Tests for `DonkeyUnitySimContoller.wait_until_loaded` resilience.

Background defect: wait_until_loaded() only polled handler.loaded, so a
connection that died between TCP accept and the car_loaded message left the
client aborted but loaded forever False -- gym.make (and any caller such as
the dgym reconnect worker) blocked permanently inside the wait loop.
"""

import base64
import copy
import io
import json
import logging
import socket
import struct
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from gymnasium import spaces
from PIL import Image

from gym_donkeycar.core.client import SDClient
from gym_donkeycar.envs.donkey_sim import (
    DonkeyUnitySimContoller,
    DonkeyUnitySimHandler,
)


def _telemetry_frame(w: int = 32, h: int = 24, image_key: str = "image") -> bytes:
    """One minimal sim-protocol telemetry line with a tiny PNG image."""
    buf = io.BytesIO()
    Image.fromarray(np.zeros((h, w, 3), dtype=np.uint8)).save(buf, format="PNG")
    payload = {
        "msg_type": "telemetry",
        image_key: base64.b64encode(buf.getvalue()).decode("ascii"),
    }
    return (json.dumps(payload) + "\n").encode()


class _SimServer:
    """Minimal fake sim. Modes:
    - car_loaded: send car_loaded, hold the connection open, stay silent
    - telemetry: send car_loaded, then stream telemetry forever
    - silent_rst: send nothing, reset the socket after kill_after seconds
    """

    def __init__(self, mode: str, kill_after: float = 0.2, telemetry_period: float = 0.03):
        assert mode in ("car_loaded", "telemetry", "silent_rst")
        self.mode = mode
        self.kill_after = kill_after
        self.telemetry_period = telemetry_period
        self.sock = socket.socket()
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(1)
        self.port = self.sock.getsockname()[1]
        self._conn = None
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        try:
            conn, _ = self.sock.accept()
        except OSError:
            return
        self._conn = conn
        if self.mode in ("car_loaded", "telemetry"):
            try:
                conn.sendall(b'{"msg_type": "car_loaded"}\n')
            except OSError:
                return
            if self.mode == "telemetry":
                try:
                    conn.settimeout(self.telemetry_period)
                    while True:
                        try:
                            data = conn.recv(4096)
                            if not data:
                                return
                        except socket.timeout:
                            pass
                        conn.sendall(_telemetry_frame())
                except OSError:
                    return
            # car_loaded mode: hold the connection open until torn down
            try:
                conn.settimeout(30.0)
                while True:
                    data = conn.recv(4096)
                    if not data:
                        return
            except OSError:
                return
        else:
            time.sleep(self.kill_after)
            # SO_LINGER(1, 0) + close => RST, never sending car_loaded
            try:
                conn.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            except OSError:
                pass
            try:
                conn.close()
            except OSError:
                pass

    def close(self):
        if self._conn is not None:
            try:
                self._conn.close()
            except OSError:
                pass
        self.sock.close()


def _conf(port: int):
    return {
        "host": "127.0.0.1",
        "port": port,
        "level": "generated_track",
        "max_cte": 8.0,
        "cam_resolution": (24, 32, 3),
        "log_level": logging.CRITICAL,
    }


def _handler_with_mock_client(timeout=None):
    """Handler wired to a minimal mock client without aborted/do_process_msgs
    attributes (SimpleNamespace), like lightweight test doubles."""
    conf = {
        "level": "generated_track",
        "max_cte": 8.0,
        "cam_resolution": (24, 32, 3),
        "log_level": logging.CRITICAL,
    }
    if timeout is not None:
        conf["observe_timeout"] = timeout
    handler = DonkeyUnitySimHandler(conf)
    handler.client = SimpleNamespace(
        is_connected=lambda: True,
        send_now=lambda message: None,
        queue_message=lambda message: None,
    )
    return handler


def _bounded_observe(handler, join_timeout=0.5):
    """Run observe() in a daemon thread; never hangs the test process."""
    errors = []

    def observe():
        try:
            handler.observe()
        except Exception as e:  # noqa: BLE001 - propagate to main thread
            errors.append(e)

    worker = threading.Thread(target=observe, daemon=True)
    worker.start()
    worker.join(timeout=join_timeout)
    stopped = not worker.is_alive()
    if not stopped:
        # release a legacy unbounded wait so teardown stays clean
        handler.time_received += 1
        worker.join(timeout=join_timeout)
    return stopped, errors


def test_wait_until_loaded_raises_when_connection_dies_before_car_loaded():
    """Dead connection before car_loaded must raise ConnectionError, not wait
    forever (old implementation spun here permanently)."""
    srv = _SimServer("silent_rst")
    controller = None
    errors = []
    try:
        controller = DonkeyUnitySimContoller(conf=_conf(srv.port))

        def call_wait():
            try:
                controller.wait_until_loaded()
            except Exception as e:  # noqa: BLE001 - propagate to main thread
                errors.append(e)

        th = threading.Thread(target=call_wait, daemon=True)
        th.start()
        # daemon thread + bounded join: the old implementation stays stuck
        # here (RED) without hanging the test process itself
        th.join(timeout=5.0)
        assert not th.is_alive(), (
            "wait_until_loaded still blocks after the connection died " "before car_loaded (permanent wait, old behavior)"
        )
        assert len(errors) == 1, f"expected exactly one exception: {errors}"
        assert isinstance(errors[0], ConnectionError), errors
        assert controller.client.aborted is True
    finally:
        if controller is not None:
            controller.quit()
        srv.close()


def test_wait_until_loaded_returns_when_sim_reports_loaded():
    """Healthy path: car_loaded arrives, wait_until_loaded returns promptly."""
    srv = _SimServer("car_loaded")
    controller = None
    errors = []
    try:
        controller = DonkeyUnitySimContoller(conf=_conf(srv.port))

        def call_wait():
            try:
                controller.wait_until_loaded()
            except Exception as e:  # noqa: BLE001 - propagate to main thread
                errors.append(e)

        th = threading.Thread(target=call_wait, daemon=True)
        th.start()
        th.join(timeout=5.0)
        assert not th.is_alive(), "wait_until_loaded hung on a healthy sim"
        assert errors == [], f"healthy path should not raise: {errors}"
        assert controller.handler.loaded is True
    finally:
        if controller is not None:
            controller.quit()
        srv.close()


def test_observe_times_out_on_silent_stream():
    """observe() must raise ConnectionError within conf["observe_timeout"] when
    the connection is alive but sends no telemetry (silent sim)."""
    srv = _SimServer("car_loaded")
    controller = None
    errors = []
    try:
        conf = _conf(srv.port)
        conf["observe_timeout"] = 0.5
        controller = DonkeyUnitySimContoller(conf=conf)

        def call_observe():
            try:
                controller.handler.observe()
            except Exception as e:  # noqa: BLE001 - propagate to main thread
                errors.append(e)

        th = threading.Thread(target=call_observe, daemon=True)
        t0 = time.monotonic()
        th.start()
        # daemon thread + bounded join: the un-timeouted wait stays stuck here
        # (RED) without hanging the test process itself
        th.join(timeout=5.0)
        elapsed = time.monotonic() - t0
        assert not th.is_alive(), "observe() hung on a connected-but-silent sim " "(no observe_timeout support)"
        assert len(errors) == 1, f"expected exactly one exception: {errors}"
        assert isinstance(errors[0], TimeoutError), errors
        assert elapsed >= 0.5, f"raised before the timeout: {elapsed:.2f}s"
        assert elapsed < 3.0, f"observe_timeout not honored: {elapsed:.2f}s"
        # the timeout is a signal to the caller, not a hard abort: the client
        # itself must stay alive so the caller decides how to tear down
        assert controller.client.aborted is False
        assert controller.client.do_process_msgs is True
    finally:
        if controller is not None:
            controller.quit()
        srv.close()


def test_observe_returns_frames_with_timeout_configured():
    """observe_timeout must not break the healthy path: streaming frames keep
    observe() returning normally, well inside the configured bound."""
    srv = _SimServer("telemetry")
    controller = None
    errors = []
    try:
        conf = _conf(srv.port)
        conf["observe_timeout"] = 2.0
        controller = DonkeyUnitySimContoller(conf=conf)

        def call_observe():
            try:
                for _ in range(3):
                    controller.handler.observe()
            except Exception as e:  # noqa: BLE001 - propagate to main thread
                errors.append(e)

        th = threading.Thread(target=call_observe, daemon=True)
        th.start()
        th.join(timeout=5.0)
        assert not th.is_alive(), "observe() hung on a healthy streaming sim"
        assert errors == [], f"healthy path should not raise: {errors}"
    finally:
        if controller is not None:
            controller.quit()
        srv.close()


def test_connect_timeout_closes_socket():
    """A connect timeout must close the socket and re-raise TimeoutError."""
    with patch("gym_donkeycar.core.client.socket.socket") as factory:
        sock = factory.return_value
        sock.connect.side_effect = TimeoutError("connect timed out")
        with pytest.raises(TimeoutError):
            SDClient("127.0.0.1", 1)
        sock.close.assert_called_once()


def test_connect_refused_closes_socket():
    """Connect failures must not leak the socket either."""
    with patch("gym_donkeycar.core.client.socket.socket") as factory:
        sock = factory.return_value
        sock.connect.side_effect = ConnectionRefusedError()
        with pytest.raises(Exception, match="Could not connect to server"):
            SDClient("127.0.0.1", 1)
        sock.close.assert_called_once()


def test_observe_exits_after_disconnect():
    handler = _handler_with_mock_client(timeout=0.1)
    handler.on_disconnect()
    stopped, errors = _bounded_observe(handler)
    assert stopped, "observe remained stuck after disconnect"
    assert len(errors) == 1 and isinstance(errors[0], ConnectionError)


def test_observe_exits_after_explicit_close():
    handler = _handler_with_mock_client(timeout=0.1)
    handler.on_close()
    stopped, errors = _bounded_observe(handler)
    assert stopped, "observe remained stuck after close"
    assert len(errors) == 1 and isinstance(errors[0], ConnectionError)


def test_observe_tolerates_client_without_state_attributes():
    """A client lacking aborted/do_process_msgs must not cause AttributeError;
    observe falls back to the configured timeout instead."""
    handler = _handler_with_mock_client(timeout=0.05)
    stopped, errors = _bounded_observe(handler)
    assert stopped, "silent connection must not wait forever"
    assert len(errors) == 1 and isinstance(errors[0], TimeoutError), errors


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan")])
def test_observe_timeout_must_be_positive_and_finite(timeout):
    with pytest.raises(ValueError, match="observe_timeout"):
        _handler_with_mock_client(timeout)


def test_last_telemetry_ts_tracks_real_telemetry_and_reset_keeps_it():
    handler = _handler_with_mock_client()
    assert handler.last_telemetry_ts == 0
    handler.on_telemetry(json.loads(_telemetry_frame().decode()))
    received = handler.last_telemetry_ts
    assert received > 0
    with patch("gym_donkeycar.envs.donkey_sim.time.sleep"):
        handler.reset()
    assert handler.last_telemetry_ts == received


def test_wait_until_loaded_timeout_stops_client_first():
    """Silent scene load within observe_timeout: stop the client, then raise
    TimeoutError (and never hang gym.make forever)."""
    controller = DonkeyUnitySimContoller.__new__(DonkeyUnitySimContoller)
    controller.handler = _handler_with_mock_client(timeout=0.01)
    stopped = []
    controller.client = SimpleNamespace(is_connected=lambda: True, stop=lambda: stopped.append(True))
    with pytest.raises(TimeoutError):
        controller.wait_until_loaded()
    assert stopped == [True]


def test_wait_until_loaded_default_timeout_keeps_legacy_fallback():
    controller = DonkeyUnitySimContoller.__new__(DonkeyUnitySimContoller)
    controller.handler = _handler_with_mock_client()
    controller.conf = {}
    stopped = []
    controller.client = SimpleNamespace(is_connected=lambda: True, stop=lambda: stopped.append(True))

    with patch("gym_donkeycar.envs.donkey_sim.time.monotonic", side_effect=[0.0, 16.0]), patch(
        "gym_donkeycar.envs.donkey_sim.time.sleep"
    ):
        controller.wait_until_loaded()

    assert stopped == []


def _controller_with_handler(conf):
    handler = DonkeyUnitySimHandler(conf)
    controller = DonkeyUnitySimContoller.__new__(DonkeyUnitySimContoller)
    controller.handler = handler
    controller.conf = conf
    sent = []
    queued = []
    client = SimpleNamespace(
        is_connected=lambda: True,
        do_process_msgs=True,
        send_now=sent.append,
        queue_message=queued.append,
        stop=lambda: None,
    )
    handler.client = client
    controller.client = client
    return controller, handler, sent, queued


def test_wait_until_loaded_waits_for_initial_config_send_to_finish():
    conf = _conf(9091)
    conf["cam_config"] = {"img_w": 8, "img_h": 6}
    controller, handler, sent, queued = _controller_with_handler(conf)

    original_send_config = handler.send_config
    entered = threading.Event()
    release = threading.Event()

    def gated_send_config(cfg):
        entered.set()
        release.wait(timeout=5.0)
        return original_send_config(cfg)

    errors = []
    wait_errors = []

    def run_loader():
        try:
            handler.on_car_loaded({"msg_type": "car_loaded"})
        except Exception as exc:
            errors.append(exc)

    def run_waiter():
        try:
            controller.wait_until_loaded()
        except Exception as exc:
            wait_errors.append(exc)

    with patch.object(handler, "send_config", side_effect=gated_send_config):
        loader = threading.Thread(target=run_loader, daemon=True)
        waiter = threading.Thread(target=run_waiter, daemon=True)
        try:
            loader.start()
            assert entered.wait(timeout=2.0)
            waiter.start()
            time.sleep(0.2)
            assert waiter.is_alive(), "wait_until_loaded returned before send_config finished"
            release.set()
            waiter.join(timeout=5.0)
            loader.join(timeout=5.0)
        finally:
            release.set()
            if waiter.is_alive():
                waiter.join(timeout=2.0)
            if loader.is_alive():
                loader.join(timeout=2.0)

    assert errors == []
    assert wait_errors == []
    assert not waiter.is_alive() and not loader.is_alive()
    assert handler.loaded is True
    assert controller.get_sensor_size() == (6, 8, 3)
    assert any(m.get("msg_type") == "control" for m in queued)
    assert any(m.get("msg_type") == "cam_config" for m in sent)


def test_sync_wait_until_loaded_sends_step_mode_after_cam_config():
    conf = _conf(9091)
    conf["sync_mode"] = True
    conf["cam_config"] = {"img_w": 8, "img_h": 6}
    controller, handler, sent, _ = _controller_with_handler(conf)

    original_send_cam = handler.send_cam_config
    cam_entered = threading.Event()
    cam_release = threading.Event()

    def gated_send_cam(*args, **kwargs):
        cam_entered.set()
        cam_release.wait(timeout=5.0)
        return original_send_cam(*args, **kwargs)

    errors = []
    wait_errors = []

    def run_loader():
        try:
            handler.on_car_loaded({"msg_type": "car_loaded"})
        except Exception as exc:
            errors.append(exc)

    def run_waiter():
        try:
            controller.wait_until_loaded()
        except Exception as exc:
            wait_errors.append(exc)

    with patch.object(handler, "send_cam_config", side_effect=gated_send_cam):
        loader = threading.Thread(target=run_loader, daemon=True)
        waiter = threading.Thread(target=run_waiter, daemon=True)
        try:
            loader.start()
            assert cam_entered.wait(timeout=2.0)
            waiter.start()
            time.sleep(0.2)
            assert waiter.is_alive(), "sync wait_until_loaded sent step_mode before cam_config finished"
            cam_release.set()
            waiter.join(timeout=5.0)
            loader.join(timeout=5.0)
        finally:
            cam_release.set()
            if waiter.is_alive():
                waiter.join(timeout=2.0)
            if loader.is_alive():
                loader.join(timeout=2.0)

    assert errors == []
    assert wait_errors == []
    assert not waiter.is_alive() and not loader.is_alive()
    msg_types = [m["msg_type"] for m in sent]
    assert "cam_config" in msg_types
    assert "step_mode" in msg_types
    assert msg_types.index("cam_config") < msg_types.index("step_mode")


def test_on_need_car_config_sets_config_ready_after_send():
    handler = _handler_with_mock_client()
    assert not handler._config_ready.is_set()

    with patch("gym_donkeycar.envs.donkey_sim.time.sleep"):
        handler.on_need_car_config({})

    assert handler.loaded is True
    assert handler._config_ready.is_set()


def test_sync_reset_rejects_missing_client_without_clearing_state():
    handler = _handler_with_mock_client()
    handler.sync_mode = True
    handler.client = None
    handler.x = 3.0
    handler.frame_id = 5
    handler.steps_since_reset = 2

    with pytest.raises(ConnectionError, match="sync reset"):
        handler.reset()

    assert handler.x == 3.0
    assert handler.frame_id == 5
    assert handler.steps_since_reset == 2


def test_sync_reset_rejects_client_that_is_not_processing_messages():
    handler = _handler_with_mock_client()
    handler.sync_mode = True
    handler.client.do_process_msgs = False

    with pytest.raises(ConnectionError, match="sync reset"):
        handler.reset()


def test_sync_reset_accepts_acknowledgement_delivered_during_send():
    handler = _handler_with_mock_client()
    handler.sync_mode = True
    handler.frame_id = 5

    def acknowledge_during_send(message):
        assert message["msg_type"] == "reset_car"
        handler.on_telemetry({"frame_id": 6, "cte": 0.25})

    handler.client.queue_message = acknowledge_during_send
    with patch("gym_donkeycar.envs.donkey_sim.time.monotonic", side_effect=[0.0, 11.0]), patch(
        "gym_donkeycar.envs.donkey_sim.time.sleep"
    ):
        handler.reset(seed=1)

    assert handler.frame_id == 6
    assert handler.cte == 0.25
    assert handler.steps_since_reset == 1


def test_sync_reset_timeout_raises_instead_of_returning_stale_observation():
    """A connected but silent synchronous simulator must fail reset rather
    than letting observe() fabricate a successful zero-buffer observation."""
    handler = _handler_with_mock_client()
    handler.sync_mode = True
    handler.client = SimpleNamespace(
        is_connected=lambda: True,
        send_now=lambda message: None,
        queue_message=lambda message: None,
        do_process_msgs=True,
    )
    with patch("gym_donkeycar.envs.donkey_sim.time.monotonic", side_effect=[0.0, 0.0, 11.0]), patch(
        "gym_donkeycar.envs.donkey_sim.time.sleep"
    ):
        with pytest.raises(TimeoutError, match="sync reset"):
            handler.reset(seed=1)


def test_process_lidar_packet_clamps_out_of_range_angles():
    """Regression: angles hugging 360° or beyond the sweep count must not
    IndexError the socket reader thread.

    With deg_per_sweep_inc=2 one sweep has 180 slots; rx=359.9 rounds to
    x_index=180, one past the end. The reader thread treats any handler
    exception as a dead connection, so a single boundary lidar point killed
    the whole environment. Edge points are clamped to the boundary index.
    """
    handler = _handler_with_mock_client()
    handler.send_lidar_config(deg_per_sweep_inc=2.0, deg_ang_delta=-1.0, num_sweeps_levels=1)
    points = handler.process_lidar_packet(
        [
            {"rx": 359.9, "ry": 0.0, "d": 1.5},
            {"rx": 0.0, "ry": 0.9, "d": 2.5},
        ]
    )
    assert points.shape == (180,)
    assert points[179] == 1.5  # 359.9° clamps to the last slot of the sweep
    assert points[0] == 2.5  # ry=0.9 rounds to sweep 1, clamped back to sweep 0


def test_process_lidar_packet_survives_degenerate_lidar_config():
    """The packet decoder remains defensive if state is corrupted outside config."""
    handler = _handler_with_mock_client()
    handler.lidar_deg_per_sweep_inc = 0.0
    handler.lidar_deg_ang_delta = 0.0
    handler.lidar_num_sweep_levels = 0
    points = handler.process_lidar_packet([{"rx": 359.9, "ry": 3.0, "d": 0.7}])
    assert points.size >= 1
    assert 0.7 in points


def test_render_rgb_array_returns_camera_frame():
    """render() was a no-op stub, so the declared rgb_array mode returned None
    and gymnasium's env checker failed. It must return the latest camera
    frame, None for human mode, and None in state_obs mode (no camera
    stream)."""
    handler = _handler_with_mock_client()
    assert handler.render("rgb_array") is handler.image_array
    assert handler.render("human") is None
    handler.state_obs = True
    assert handler.render("rgb_array") is None


def test_image_buffers_match_the_declared_uint8_observation_space():
    """The observation space declares uint8 but the pre-telemetry buffers were
    float64 zeros, so the first observation dtype mismatched its space."""
    handler = _handler_with_mock_client()
    assert handler.image_array.dtype == np.uint8
    with patch("gym_donkeycar.envs.donkey_sim.time.sleep"):
        handler.reset()
    assert handler.image_array.dtype == np.uint8
    assert handler.image_array.shape == (24, 32, 3)


@pytest.mark.parametrize(
    "cam_config,expected_shape",
    [
        ({"img_w": 2}, (4, 2, 3)),
        ({"img_h": 3}, (3, 4, 3)),
        ({"img_w": 2, "img_h": 3}, (3, 2, 3)),
    ],
    ids=["width-only", "height-only", "both-axes"],
)
def test_camera_overrides_keep_observation_space_and_frames_in_sync(cam_config, expected_shape):
    """Each valid per-axis override must update the local declaration, buffer,
    simulator config, and decoded frame shape together."""
    conf = _conf(9091)
    conf["cam_resolution"] = (4, 4, 3)
    conf["cam_config"] = cam_config
    handler = DonkeyUnitySimHandler(conf)
    sent = []
    handler.client = SimpleNamespace(
        is_connected=lambda: True,
        send_now=sent.append,
        queue_message=lambda message: None,
    )

    with patch("gym_donkeycar.envs.donkey_sim.time.sleep"):
        handler.send_config(conf)

    assert handler.get_sensor_size() == expected_shape
    assert handler.image_array.shape == expected_shape
    assert handler.last_obs.shape == expected_shape
    camera_message = next(message for message in sent if message["msg_type"] == "cam_config")
    assert int(camera_message["img_w"]) == expected_shape[1]
    assert int(camera_message["img_h"]) == expected_shape[0]

    frame = json.loads(_telemetry_frame(w=expected_shape[1], h=expected_shape[0]).decode())
    handler.on_telemetry(frame)
    observation_space = spaces.Box(0, 255, shape=handler.get_sensor_size(), dtype=np.uint8)
    assert observation_space.contains(handler.image_array)


@pytest.mark.parametrize("image_key", ["imageb", "image_b"])
def test_camera_b_uses_independent_resolution_and_supported_telemetry_keys(image_key):
    conf = _conf(9091)
    conf["cam_resolution"] = (4, 6, 3)
    conf["cam_config_b"] = {"img_w": 3, "img_h": 5}
    handler = DonkeyUnitySimHandler(conf)
    sent = []
    handler.client = SimpleNamespace(
        is_connected=lambda: True,
        send_now=sent.append,
        queue_message=lambda message: None,
    )

    with patch("gym_donkeycar.envs.donkey_sim.time.sleep"):
        handler.send_config(conf)

    assert handler.camera_img_size == (4, 6, 3)
    assert handler.camera_img_size_b == (5, 3, 3)
    assert handler.image_array_b.shape == (5, 3, 3)
    camera_b_message = next(message for message in sent if message["msg_type"] == "cam_config_b")
    assert int(camera_b_message["img_w"]) == 3
    assert int(camera_b_message["img_h"]) == 5

    handler.on_telemetry(json.loads(_telemetry_frame(w=3, h=5, image_key=image_key).decode()))
    _, _, _, info = handler.observe()
    assert info["image_b"].shape == (5, 3, 3)
    assert info["image_b"] is handler.image_array_b


def test_camera_b_unspecified_axes_fall_back_to_camera_a():
    conf = _conf(9091)
    conf["cam_resolution"] = (4, 6, 3)
    conf["cam_config"] = {"img_w": 8, "img_h": 7}
    conf["cam_config_b"] = {"img_w": 3}
    handler = DonkeyUnitySimHandler(conf)
    sent = []
    handler.client = SimpleNamespace(send_now=sent.append)

    with patch("gym_donkeycar.envs.donkey_sim.time.sleep"):
        handler.send_config(conf)

    assert handler.camera_img_size_b == (7, 3, 3)
    camera_b_message = next(message for message in sent if message["msg_type"] == "cam_config_b")
    assert int(camera_b_message["img_w"]) == 3
    assert int(camera_b_message["img_h"]) == 7


def test_camera_b_frame_is_validated_against_its_own_resolution():
    conf = _conf(9091)
    conf["cam_resolution"] = (4, 6, 3)
    conf["cam_config_b"] = {"img_w": 3, "img_h": 5}
    handler = DonkeyUnitySimHandler(conf)
    handler.client = SimpleNamespace(send_now=lambda message: None)

    with patch("gym_donkeycar.envs.donkey_sim.time.sleep"):
        handler.send_config(conf)
    handler.on_telemetry(json.loads(_telemetry_frame(w=3, h=5, image_key="imageb").decode()))
    good_buffer = handler.image_array_b

    handler.on_telemetry({"imageb": json.loads(_telemetry_frame(w=6, h=4).decode())["image"], "cte": 9.0})

    assert handler.image_array_b is good_buffer
    assert handler.cte == 0.0


def test_unconfigured_camera_b_ignores_stray_default_imageb():
    """A stray default-resolution imageb must not reject the whole telemetry
    frame when cam_config_b was never sent. The previous guard checked
    ``camera_img_size_b is None``, which is never true, so the tolerance
    branch was dead code and every frame was dropped."""
    conf = _conf(9091)
    conf["cam_resolution"] = (4, 6, 3)
    handler = DonkeyUnitySimHandler(conf)
    sent = []
    handler.client = SimpleNamespace(
        is_connected=lambda: True,
        send_now=sent.append,
        queue_message=lambda message: None,
    )

    with patch("gym_donkeycar.envs.donkey_sim.time.sleep"):
        handler.send_config(conf)

    assert handler.camera_b_configured is False

    frame = json.loads(_telemetry_frame(w=6, h=4).decode())
    frame["cte"] = 9.0
    frame["imageb"] = json.loads(_telemetry_frame(w=160, h=120, image_key="imageb").decode())["imageb"]

    handler.on_telemetry(frame)

    assert handler.cte == 9.0
    assert handler.image_array_b is None
    _, _, _, info = handler.observe()
    assert "image_b" not in info


def test_cam_resolution_only_conf_sends_matching_cam_config():
    """A conf that only sets cam_resolution must still send cam_config with
    the declared img_w/img_h; otherwise the sim keeps its default 120×160 and
    every frame is rejected by the shape check (obs frozen, no error)."""
    conf = _conf(9091)  # cam_resolution (24, 32, 3), no cam_config
    handler = DonkeyUnitySimHandler(conf)
    sent = []
    handler.client = SimpleNamespace(
        is_connected=lambda: True,
        send_now=sent.append,
        queue_message=lambda message: None,
    )

    with patch("gym_donkeycar.envs.donkey_sim.time.sleep"):
        handler.send_config(conf)

    camera_message = next(message for message in sent if message["msg_type"] == "cam_config")
    assert int(camera_message["img_w"]) == 32
    assert int(camera_message["img_h"]) == 24


def test_default_cam_resolution_sends_no_cam_config():
    """The default cam_resolution matches the sim default: no cam_config
    message is sent, keeping the legacy zero-config behaviour."""
    conf = _conf(9091)
    conf["cam_resolution"] = (120, 160, 3)
    handler = DonkeyUnitySimHandler(conf)
    sent = []
    handler.client = SimpleNamespace(
        is_connected=lambda: True,
        send_now=sent.append,
        queue_message=lambda message: None,
    )

    with patch("gym_donkeycar.envs.donkey_sim.time.sleep"):
        handler.send_config(conf)

    assert not any(message["msg_type"] == "cam_config" for message in sent)


def test_nested_cam_config_sends_jpeg_quality():
    conf = _conf(9091)
    conf["cam_config"] = {"img_w": 32, "img_h": 24, "jpeg_quality": 80}
    handler = DonkeyUnitySimHandler(conf)
    sent = []
    handler.client = SimpleNamespace(send_now=sent.append)

    with patch("gym_donkeycar.envs.donkey_sim.time.sleep"):
        handler.send_config(conf)

    camera_messages = [message for message in sent if message["msg_type"] == "cam_config"]
    assert len(camera_messages) == 1
    assert int(camera_messages[0]["jpeg_quality"]) == 80


def test_nested_cam_config_b_sends_jpeg_quality():
    conf = _conf(9091)
    conf["cam_config_b"] = {"img_w": 16, "img_h": 12, "jpeg_quality": 70}
    handler = DonkeyUnitySimHandler(conf)
    sent = []
    handler.client = SimpleNamespace(send_now=sent.append)

    with patch("gym_donkeycar.envs.donkey_sim.time.sleep"):
        handler.send_config(conf)

    camera_b_messages = [message for message in sent if message["msg_type"] == "cam_config_b"]
    assert len(camera_b_messages) == 1
    assert int(camera_b_messages[0]["jpeg_quality"]) == 70


def test_nested_jpeg_quality_default_or_zero_omits_key():
    conf = _conf(9091)
    conf["cam_config"] = {"jpeg_quality": 0}
    conf["cam_config_b"] = {}
    handler = DonkeyUnitySimHandler(conf)
    sent = []
    handler.client = SimpleNamespace(send_now=sent.append)

    with patch("gym_donkeycar.envs.donkey_sim.time.sleep"):
        handler.send_config(conf)

    camera_messages = [message for message in sent if message["msg_type"].startswith("cam_config")]
    assert camera_messages
    assert all("jpeg_quality" not in message for message in camera_messages)


def _send_config_recording(conf):
    handler = DonkeyUnitySimHandler(conf)
    sent = []
    handler.client = SimpleNamespace(send_now=sent.append)
    with patch("gym_donkeycar.envs.donkey_sim.time.sleep"):
        handler.send_config(conf)
    return handler, sent


def test_send_config_merges_flat_camera_keys_without_duplicate_or_override(caplog):
    conf = _conf(9091)
    conf["cam_config"] = {"img_enc": "none", "img_w": 32, "img_h": 24, "fov": 90}
    conf["jpeg_quality"] = 80
    conf["fov"] = 60
    conf["fps"] = 30

    with caplog.at_level(logging.WARNING, logger="gym_donkeycar.envs.donkey_sim"):
        _, sent = _send_config_recording(conf)

    camera_messages = [message for message in sent if message["msg_type"] == "cam_config"]
    assert len(camera_messages) == 1
    message = camera_messages[0]
    assert message["img_enc"] == "none"
    assert int(message["fov"]) == 90
    assert message["jpeg_quality"] == "80"
    assert message["fps"] == "30"
    assert not any("deprecated" in record.getMessage() for record in caplog.records)


def test_send_config_merges_lidar_config_preserving_nested_geometry():
    conf = _conf(9091)
    conf["cam_resolution"] = (120, 160, 3)
    conf["lidar_config"] = {"deg_per_sweep_inc": 1.0, "num_sweeps_levels": 4}
    conf["noise"] = 0.1

    handler, sent = _send_config_recording(conf)

    lidar_messages = [message for message in sent if message["msg_type"] == "lidar_config"]
    assert len(lidar_messages) == 1
    message = lidar_messages[0]
    assert float(message["degPerSweepInc"]) == 1.0
    assert int(message["numSweepsLevels"]) == 4
    assert float(message["noise"]) == 0.1
    assert handler.lidar_deg_per_sweep_inc == 1.0
    assert handler.lidar_num_sweep_levels == 4


def test_send_config_does_not_mutate_caller_conf():
    conf = _conf(9091)
    snapshot = copy.deepcopy(conf)

    _send_config_recording(conf)

    assert conf == snapshot
    assert "cam_config" not in conf


def test_send_config_re_reads_updated_cam_resolution():
    conf = _conf(9091)
    handler = DonkeyUnitySimHandler(conf)
    sent = []
    handler.client = SimpleNamespace(send_now=sent.append)
    with patch("gym_donkeycar.envs.donkey_sim.time.sleep"):
        handler.send_config(conf)
        conf["cam_resolution"] = (48, 64, 3)
        sent.clear()
        handler.send_config(conf)

    assert handler.camera_img_size == (48, 64, 3)
    assert handler.image_array.shape == (48, 64, 3)
    camera_messages = [message for message in sent if message["msg_type"] == "cam_config"]
    assert len(camera_messages) == 1
    assert int(camera_messages[0]["img_w"]) == 64
    assert int(camera_messages[0]["img_h"]) == 48


def test_flat_cam_size_overrides_sync_local_observation_and_accept_frames():
    conf = _conf(9091)
    conf["cam_resolution"] = (120, 160, 3)
    conf["img_w"] = 8
    conf["img_h"] = 6

    handler, sent = _send_config_recording(conf)

    camera_messages = [message for message in sent if message["msg_type"] == "cam_config"]
    assert len(camera_messages) == 1
    assert int(camera_messages[0]["img_w"]) == 8
    assert int(camera_messages[0]["img_h"]) == 6
    assert handler.camera_img_size == (6, 8, 3)

    handler.on_telemetry(json.loads(_telemetry_frame(w=8, h=6).decode()))
    assert handler.steps_since_reset == 1


def test_send_config_car_config_merges_without_double_send():
    conf = _conf(9091)
    conf["body_style"] = "donkey"
    conf["body_rgb"] = (1, 2, 3)
    conf["car_name"] = "top"
    conf["font_size"] = 50
    conf["car_config"] = {"body_style": "f1", "body_rgb": (9, 9, 9), "car_name": "nested", "font_size": 80}

    _, sent = _send_config_recording(conf)

    car_messages = [message for message in sent if message["msg_type"] == "car_config"]
    assert len(car_messages) == 1
    message = car_messages[0]
    assert message["body_style"] == "f1"
    assert message["car_name"] == "nested"
    assert message["font_size"] == "80"


@pytest.mark.parametrize("key", ["cam_config", "cam_config_b", "car_config"])
@pytest.mark.parametrize("bad_value", [None, [], "invalid", 42])
def test_send_config_rejects_non_mapping_subconfigs_before_any_send(key, bad_value):
    conf = _conf(9091)
    conf["body_style"] = "donkey"
    conf[key] = bad_value
    handler = DonkeyUnitySimHandler(conf)
    sent = []
    handler.client = SimpleNamespace(send_now=sent.append)

    with patch("gym_donkeycar.envs.donkey_sim.time.sleep"), pytest.raises(ValueError, match="mapping"):
        handler.send_config(conf)

    assert sent == []


def test_send_config_rejects_flat_invalid_lidar_geometry_before_any_send():
    conf = _conf(9091)
    conf["body_style"] = "donkey"
    conf["deg_per_sweep_inc"] = 0.0
    handler = DonkeyUnitySimHandler(conf)
    sent = []
    handler.client = SimpleNamespace(send_now=sent.append)

    with patch("gym_donkeycar.envs.donkey_sim.time.sleep"), pytest.raises(ValueError, match="lidar|sweep"):
        handler.send_config(conf)

    assert sent == []


def _car_recording_handler():
    handler = DonkeyUnitySimHandler(_conf(9091))
    sent = []
    handler.client = SimpleNamespace(send_now=sent.append)
    return handler, sent


def test_car_config_zero_values_disable_quantized_control_and_deadman():
    handler, sent = _car_recording_handler()

    with patch("gym_donkeycar.envs.donkey_sim.time.sleep"):
        handler.set_car_config({"ctl_step_ms": 0})
        handler.set_car_config({"control_timeout_ms": 0})

    car_messages = [message for message in sent if message["msg_type"] == "car_config"]
    assert len(car_messages) == 2
    assert car_messages[0]["ctl_step_ms"] == "0"
    assert float(car_messages[1]["control_timeout_ms"]) == 0.0


def test_car_config_forwards_control_timeout_rl_mode_and_observe_player():
    handler, sent = _car_recording_handler()

    with patch("gym_donkeycar.envs.donkey_sim.time.sleep"):
        handler.set_car_config({"control_timeout_ms": 250, "rl_mode": 1, "observe_player": 1})

    car_messages = [message for message in sent if message["msg_type"] == "car_config"]
    assert len(car_messages) == 1
    message = car_messages[0]
    assert float(message["control_timeout_ms"]) == 250.0
    assert int(message["rl_mode"]) == 1
    assert int(message["observe_player"]) == 1
    for key in ("body_style", "body_r", "body_g", "body_b", "car_name", "font_size"):
        assert isinstance(message[key], str)


def test_send_car_config_omits_optional_switches_by_default():
    handler, sent = _car_recording_handler()

    with patch("gym_donkeycar.envs.donkey_sim.time.sleep"):
        handler.send_car_config()

    car_messages = [message for message in sent if message["msg_type"] == "car_config"]
    assert len(car_messages) == 1
    for key in ("ctl_step_ms", "control_timeout_ms", "rl_mode", "observe_player"):
        assert key not in car_messages[0]


def test_set_car_config_partial_body_keys_use_defaults():
    handler, sent = _car_recording_handler()

    with patch("gym_donkeycar.envs.donkey_sim.time.sleep"):
        handler.set_car_config({"body_style": "f1"})

    car_messages = [message for message in sent if message["msg_type"] == "car_config"]
    assert len(car_messages) == 1
    message = car_messages[0]
    assert message["body_style"] == "f1"
    assert (message["body_r"], message["body_g"], message["body_b"]) == ("255", "255", "255")
    assert message["car_name"] == "car"
    assert message["font_size"] == "100"


def test_set_car_config_ignores_non_car_keys():
    handler, sent = _car_recording_handler()

    handler.set_car_config({"noise": 0.5, "cam_config": {"fps": 30}})

    assert sent == []


def test_send_config_merges_control_timeout_with_partial_nested_car_config():
    conf = _conf(9091)
    conf["control_timeout_ms"] = 300
    conf["car_config"] = {"body_style": "f1"}

    _, sent = _send_config_recording(conf)

    car_messages = [message for message in sent if message["msg_type"] == "car_config"]
    assert len(car_messages) == 1
    assert car_messages[0]["body_style"] == "f1"
    assert float(car_messages[0]["control_timeout_ms"]) == 300.0


class _FakeClient:
    """Minimal SimClient double recording stop/connect calls.

    ``on_connect_cb`` mirrors the real SDClient.connect -> handler.on_connect
    path that restores ``handler.client`` after a successful reconnect."""

    def __init__(self):
        self.stopped = 0
        self.connected = 0
        self.connect_error = None
        self.on_connect_cb = None

    def stop(self):
        self.stopped += 1

    def connect(self):
        self.connected += 1
        if self.connect_error is not None:
            raise self.connect_error
        if self.on_connect_cb is not None:
            self.on_connect_cb(self)

    def queue_message(self, message):
        pass

    def send_now(self, message):
        pass


def _scene_reconnect_workers(baseline_ids=()):
    return [
        thread
        for thread in threading.enumerate()
        if thread.name == "donkey-sim-scene-reconnect" and thread.is_alive() and thread.ident not in baseline_ids
    ]


def _wait_until(predicate, timeout=3.0):
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        time.sleep(0.02)
    return predicate()


def test_abort_after_exit_scene_reconnects_until_car_loaded():
    """exit_scene destroys the sim-side connection on scene switches (twice:
    menu and back); the client must reconnect repeatedly inside the recovery
    window until a car_loaded ends it (bundled gym_test.py calls exit_scene
    before simulating)."""
    handler = DonkeyUnitySimHandler(
        {
            "level": "generated_track",
            "max_cte": 8.0,
            "cam_resolution": (4, 4, 3),
            "log_level": logging.CRITICAL,
        }
    )
    handler.scene_switch_reconnect_timeout = 2.0
    client = _FakeClient()
    client.on_connect_cb = lambda c: setattr(handler, "client", c)
    handler.client = client

    handler.send_exit_scene()
    assert handler._scene_switch_recovering is True

    # first scene switch disconnects us
    handler.on_abort({"msg_type": "aborted"})
    deadline = time.monotonic() + 3.0
    while client.connected < 1 and time.monotonic() < deadline:
        time.sleep(0.02)
    assert client.connected == 1
    assert handler._scene_switch_recovering is True  # window stays open

    # second scene switch disconnects us again; reconnect must fire again
    handler.on_abort({"msg_type": "aborted"})
    deadline = time.monotonic() + 3.0
    while client.connected < 2 and time.monotonic() < deadline:
        time.sleep(0.02)
    assert client.connected == 2

    # the final scene delivers car_loaded: recovery window ends
    handler.on_car_loaded({"msg_type": "car_loaded"})
    assert handler._scene_switch_recovering is False

    # a later plain abort does not reconnect
    handler.on_abort({"msg_type": "aborted"})
    time.sleep(0.3)
    assert client.connected == 2
    assert client.stopped == 3


def test_scene_reconnect_watchdog_waits_full_silence_after_fresh_connect():
    """The 15s silence check must start at connect time, not use the stale
    initial/previous _last_scene_switch_msg. Before the fix a fresh connection
    was torn down on the first watchdog tick (~1s), causing a reconnect storm."""
    handler = DonkeyUnitySimHandler(
        {
            "level": "generated_track",
            "max_cte": 8.0,
            "cam_resolution": (4, 4, 3),
            "log_level": logging.CRITICAL,
        }
    )
    handler.scene_switch_reconnect_timeout = 5.0
    baseline = {thread.ident for thread in threading.enumerate() if thread.name == "donkey-sim-scene-reconnect"}
    client = _FakeClient()
    client.on_connect_cb = lambda c: setattr(handler, "client", c)
    handler.client = client

    handler.send_exit_scene()
    handler.on_abort({"msg_type": "aborted"})
    assert _wait_until(lambda: client.connected == 1)
    assert client.stopped == 1  # the on_abort stop only

    # The watchdog's first tick happens after 1s. With the stale baseline it
    # forced a stop and reconnected here; a fresh connection must stay up.
    time.sleep(1.3)
    try:
        assert client.connected == 1
        assert client.stopped == 1
        assert len(_scene_reconnect_workers(baseline)) <= 1
    finally:
        handler._scene_switch_recovering = False
        assert _wait_until(lambda: not _scene_reconnect_workers(baseline))


def test_scene_reconnect_abort_reuses_existing_worker():
    """A second scene-switch disconnect must not spawn another reconnect
    worker while one is already running; the existing worker reconnects."""
    handler = DonkeyUnitySimHandler(
        {
            "level": "generated_track",
            "max_cte": 8.0,
            "cam_resolution": (4, 4, 3),
            "log_level": logging.CRITICAL,
        }
    )
    handler.scene_switch_reconnect_timeout = 10.0
    baseline = {thread.ident for thread in threading.enumerate() if thread.name == "donkey-sim-scene-reconnect"}
    client = _FakeClient()
    client.on_connect_cb = lambda c: setattr(handler, "client", c)
    handler.client = client

    handler.send_exit_scene()
    handler.on_abort({"msg_type": "aborted"})
    assert _wait_until(lambda: client.connected == 1)

    handler.on_abort({"msg_type": "aborted"})
    assert _wait_until(lambda: client.connected == 2)

    try:
        assert client.stopped == 2  # one per on_abort, no watchdog kill
        assert len(_scene_reconnect_workers(baseline)) <= 1
    finally:
        handler._scene_switch_recovering = False
        assert _wait_until(lambda: not _scene_reconnect_workers(baseline))


def test_abort_without_exit_scene_does_not_reconnect():
    handler = DonkeyUnitySimHandler(
        {
            "level": "generated_track",
            "max_cte": 8.0,
            "cam_resolution": (4, 4, 3),
            "log_level": logging.CRITICAL,
        }
    )
    client = _FakeClient()
    handler.client = client

    handler.on_abort({"msg_type": "aborted"})
    time.sleep(0.2)

    assert client.connected == 0
    assert client.stopped == 1


def test_scene_reconnect_retries_until_deadline():
    handler = DonkeyUnitySimHandler(
        {
            "level": "generated_track",
            "max_cte": 8.0,
            "cam_resolution": (4, 4, 3),
            "log_level": logging.CRITICAL,
        }
    )
    handler.scene_switch_reconnect_timeout = 0.3
    client = _FakeClient()
    client.connect_error = ConnectionError("scene still loading")
    handler.client = client

    handler.send_exit_scene()
    handler.on_abort({"msg_type": "aborted"})
    time.sleep(0.8)

    assert client.connected >= 1
    assert handler.client is None  # never reconnected; session stays terminated
    assert handler._scene_switch_recovering is True  # deadline passed, no more retries


def test_no_progress_sparse_stationary_observations_terminate():
    handler = _handler_with_mock_client()
    handler.no_progress_timeout = 10.0
    handler.no_progress_dist = 1.0

    with patch("gym_donkeycar.envs.donkey_sim.time.monotonic", side_effect=[0.0, 30.0]), patch(
        "gym_donkeycar.envs.donkey_sim.time.time", side_effect=AssertionError("wall clock must not be used")
    ):
        assert handler._check_no_progress() is False
        assert handler._check_no_progress() is True


def test_no_progress_small_timeout_waits_for_the_configured_window():
    """Regression: a fixed 0.25 s slack made the threshold negative for small
    timeouts, terminating on the second telemetry sample. The slack now
    scales with the observed inter-sample interval, so a 0.1 s window needs
    roughly 0.1 s of samples at 20 Hz telemetry."""
    handler = _handler_with_mock_client()
    handler.no_progress_timeout = 0.1
    handler.no_progress_dist = 1.0

    clocks = iter([0.0, 0.05, 0.10, 0.15])
    with patch("gym_donkeycar.envs.donkey_sim.time.monotonic", side_effect=lambda: next(clocks)), patch(
        "gym_donkeycar.envs.donkey_sim.time.time", side_effect=AssertionError("wall clock must not be used")
    ):
        assert handler._check_no_progress() is False  # seed the window anchor
        assert handler._check_no_progress() is False  # t=0.05: window not yet elapsed
        assert handler._check_no_progress() is True  # t=0.10: full window, no movement

    assert handler.over is True


def test_no_progress_backward_clock_input_resets_window():
    handler = _handler_with_mock_client()
    handler.no_progress_timeout = 10.0
    handler.no_progress_dist = 1.0

    with patch("gym_donkeycar.envs.donkey_sim.time.monotonic", side_effect=[0.0, -10.0, -1.0, 0.0]):
        assert handler._check_no_progress() is False
        assert handler._check_no_progress() is False
        assert handler._check_no_progress() is False
        assert handler._check_no_progress() is True


def test_no_progress_long_moving_gap_starts_a_fresh_window():
    handler = _handler_with_mock_client()
    handler.no_progress_timeout = 10.0
    handler.no_progress_dist = 1.0

    with patch("gym_donkeycar.envs.donkey_sim.time.monotonic", side_effect=[0.0, 20.0, 25.0, 30.0]):
        assert handler._check_no_progress() is False
        handler.x = 5.0
        assert handler._check_no_progress() is False
        assert handler._check_no_progress() is False
        assert handler._check_no_progress() is True


def test_spawn_offset_rng_persists_after_seeded_reset():
    handlers = [_handler_with_mock_client(), _handler_with_mock_client()]
    message_sets = []
    for handler in handlers:
        handler.spawn_cfg = {"lateral_offset": 1.5}
        messages = []
        handler.client.queue_message = messages.append
        for seed in (1, None, None):
            handler.send_reset_car(seed=seed)
        message_sets.append(messages)

    first_messages, second_messages = message_sets
    assert first_messages == second_messages
    offsets = [message["lateral_offset"] for message in first_messages]
    assert len(set(offsets)) > 1
    assert any(offset < 0 for offset in offsets)
    assert any(offset > 0 for offset in offsets)
    assert all(-1.5 <= offset <= 1.5 for offset in offsets)
    assert "seed" in first_messages[0]
    assert all("seed" not in message for message in first_messages[1:])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"deg_per_sweep_inc": 0.0},
        {"deg_per_sweep_inc": -1.0},
        {"deg_per_sweep_inc": float("nan")},
        {"deg_per_sweep_inc": float("inf")},
        {"deg_per_sweep_inc": True},
        {"deg_per_sweep_inc": "2"},
        {"max_range": 0.0},
        {"max_range": -1.0},
        {"max_range": float("nan")},
        {"max_range": float("inf")},
        {"max_range": False},
        {"max_range": "50"},
        {"num_sweeps_levels": 0},
        {"num_sweeps_levels": -1},
        {"num_sweeps_levels": 1.5},
        {"num_sweeps_levels": True},
        {"num_sweeps_levels": False},
        {"num_sweeps_levels": "1"},
    ],
)
def test_lidar_rejects_invalid_geometry_before_send(kwargs):
    handler = _handler_with_mock_client()
    sent = []
    handler.client.send_now = sent.append

    with patch("gym_donkeycar.envs.donkey_sim.time.sleep"), pytest.raises(ValueError, match="lidar|sweep|range"):
        handler.send_lidar_config(**kwargs)

    assert sent == []


def test_nested_legacy_lidar_key_is_rejected_before_send():
    conf = _conf(9091)
    conf["lidar_config"] = {"degPerSweepInc": 2.0}
    handler = DonkeyUnitySimHandler(conf)
    sent = []
    handler.client = SimpleNamespace(send_now=sent.append)

    with patch("gym_donkeycar.envs.donkey_sim.time.sleep"), pytest.raises(ValueError, match="renamed"):
        handler.send_config(conf)

    assert sent == []


@pytest.mark.parametrize("lidar_config", [None, [], "invalid", 42])
def test_nested_lidar_config_must_be_a_mapping(lidar_config):
    conf = _conf(9091)
    conf["lidar_config"] = lidar_config
    handler = DonkeyUnitySimHandler(conf)
    sent = []
    handler.client = SimpleNamespace(send_now=sent.append)

    with patch("gym_donkeycar.envs.donkey_sim.time.sleep"), pytest.raises(ValueError, match="mapping"):
        handler.send_config(conf)

    assert sent == []


def test_nested_lidar_invalid_geometry_is_rejected_before_any_send():
    conf = _conf(9091)
    conf["lidar_config"] = {"deg_per_sweep_inc": 0.0}
    handler = DonkeyUnitySimHandler(conf)
    sent = []
    handler.client = SimpleNamespace(send_now=sent.append)

    with patch("gym_donkeycar.envs.donkey_sim.time.sleep"), pytest.raises(ValueError, match="increment|sweep"):
        handler.send_config(conf)

    assert sent == []
