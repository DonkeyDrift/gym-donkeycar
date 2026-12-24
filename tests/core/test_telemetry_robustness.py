#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Regression tests for malformed / partial simulator telemetry.

The receiver thread calls ``on_telemetry`` directly. Any exception raised there
is caught by SDClient.proc_msg and reinterpreted as a connection loss, which
aborts the client and poisons the whole episode. Telemetry is external input:
missing optional sibling fields must be tolerated, and image buffers must
always match the declared uint8 (H, W, 3) observation space.
"""

import base64
import io
import logging
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

import gym_donkeycar.envs.donkey_sim as donkey_sim
from gym_donkeycar.envs.donkey_sim import DonkeyUnitySimHandler, _decode_jpeg_to_rgb


def _conf():
    return {
        "level": "generated_track",
        "max_cte": 8.0,
        "cam_resolution": (4, 4, 3),
        "log_level": logging.CRITICAL,
    }


def _png_bytes(mode: str) -> bytes:
    buf = io.BytesIO()
    if mode == "RGBA":
        arr = np.zeros((4, 4, 4), dtype=np.uint8)
    elif mode == "L":
        arr = np.zeros((4, 4), dtype=np.uint8)
    else:
        arr = np.zeros((4, 4, 3), dtype=np.uint8)
    Image.fromarray(arr, mode=mode).save(buf, format="PNG")
    return buf.getvalue()


def _handler():
    handler = DonkeyUnitySimHandler(_conf())
    handler.client = SimpleNamespace(
        is_connected=lambda: True,
        send_now=lambda message: None,
        queue_message=lambda message: None,
        do_process_msgs=True,
    )
    return handler


def _encoded_image(array: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(array).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


@pytest.mark.parametrize(
    "message,field,expected",
    [
        ({"pos_x": 1.5}, "x", 1.5),
        ({"vel_x": 2.5}, "vel_x", 2.5),
        ({"roll": 10.0}, "roll", 10.0),
        ({"gyro_x": 3.0}, "gyro_x", 3.0),
        ({"accel_x": 4.0}, "accel_x", 4.0),
    ],
)
def test_partial_telemetry_does_not_crash_receiver(message, field, expected):
    """A field present without its siblings must update only that field."""
    handler = DonkeyUnitySimHandler(_conf())
    handler.on_telemetry(message)
    assert getattr(handler, field) == expected


def test_partial_pos_keeps_previous_values():
    handler = DonkeyUnitySimHandler(_conf())
    handler.on_telemetry({"pos_x": 1.0, "pos_y": 2.0, "pos_z": 3.0})
    handler.on_telemetry({"pos_x": 9.0})
    assert (handler.x, handler.y, handler.z) == (9.0, 2.0, 3.0)


def test_forward_velocity_uses_current_frame_velocity_and_orientation():
    """The first telemetry frame must not inherit the previous frame's velocity."""
    handler = DonkeyUnitySimHandler(_conf())
    handler.on_telemetry({"vel_z": 10.0, "yaw": 0.0})
    assert handler.vel_z == 10.0
    assert handler.forward_vel == pytest.approx(10.0)


@pytest.mark.parametrize("mode", ["RGBA", "L"])
def test_pil_fallback_returns_three_channel_buffer(monkeypatch, mode):
    """Without cv2, non-RGB images must still yield (H, W, 3) uint8."""
    monkeypatch.setattr(donkey_sim, "cv2", None)
    image = _decode_jpeg_to_rgb(_png_bytes(mode))
    assert image.shape == (4, 4, 3)
    assert image.dtype == np.uint8


@pytest.mark.parametrize(
    "field,invalid",
    [
        ("cte", "bad"),
        ("cte", float("nan")),
        ("cte", float("inf")),
        ("pos_x", float("nan")),
        ("pos_y", float("-inf")),
        ("vel_x", "1.0"),
        ("speed", float("nan")),
        ("gyro_z", float("inf")),
        ("accel_x", None),
        ("roll", True),
        ("collision_impulse", float("nan")),
        ("stuck_time", float("inf")),
        ("lap", "1"),
        ("frame_id", float("nan")),
        ("activeNode", "2"),
        ("totalNodes", float("inf")),
    ],
)
def test_invalid_numeric_telemetry_is_rejected_atomically(field, invalid):
    handler = _handler()
    good_image = np.full((4, 4, 3), 7, dtype=np.uint8)
    handler.on_telemetry(
        {
            "image": _encoded_image(good_image),
            "pos_x": 1.0,
            "cte": 0.5,
            "vel_z": 2.0,
            "frame_id": 4,
        }
    )
    fields = (
        "x",
        "y",
        "z",
        "cte",
        "speed",
        "vel_x",
        "vel_y",
        "vel_z",
        "forward_vel",
        "gyro_x",
        "accel_x",
        "roll",
        "collision_impulse",
        "stuck_time",
        "lap",
        "frame_id",
        "active_node",
        "total_nodes",
    )
    before = {name: getattr(handler, name) for name in fields}
    before.update(
        image=handler.image_array,
        time_received=handler.time_received,
        last_telemetry_ts=handler.last_telemetry_ts,
        steps_since_reset=handler.steps_since_reset,
    )

    message = {"pos_x": 99.0, "cte": 0.25, field: invalid}
    handler.on_telemetry(message)

    for name, value in before.items():
        if name == "image":
            assert handler.image_array is value
        else:
            assert getattr(handler, name) == value, name


def test_non_finite_telemetry_never_reaches_observation_reward_or_info():
    handler = _handler()
    handler.state_obs = True
    handler.on_telemetry({"cte": 0.5, "vel_z": 2.0})
    observation, reward, _, _ = handler.observe()
    assert np.isfinite(observation).all()
    assert np.isfinite(reward)

    handler.on_telemetry({"pos_x": float("inf"), "cte": float("nan"), "vel_x": float("-inf"), "frame_id": 99})
    observation, reward, _, info = handler.observe()

    assert np.isfinite(observation).all()
    assert np.isfinite(reward)
    assert info["frame_id"] == 0
    for key in ("pos", "gyro", "accel", "vel", "car"):
        assert np.isfinite(info[key]).all()
    for key in ("cte", "speed", "forward_vel", "collision_impulse", "stuck_time"):
        assert np.isfinite(info[key])
    assert np.isfinite(np.asarray(info["lidar"])).all()


def test_finite_inputs_that_overflow_derived_velocity_are_rejected():
    handler = _handler()
    handler.on_telemetry(
        {
            "vel_x": 1.7e308,
            "vel_y": 1.7e308,
            "vel_z": 1.7e308,
            "pitch": 45.0,
            "pos_x": 9.0,
        }
    )
    assert handler.vel_x == 0.0
    assert handler.vel_y == 0.0
    assert handler.vel_z == 0.0
    assert handler.forward_vel == 0.0
    assert handler.x == 0.0


def test_corrupt_image_decode_returns_none_instead_of_escaping():
    assert _decode_jpeg_to_rgb(b"not an image") is None


@pytest.mark.parametrize(
    "encoded",
    [
        "not base64!",
        base64.b64encode(b"not an image").decode("ascii"),
        None,
    ],
)
def test_corrupt_image_retains_last_good_frame_and_recovers(encoded):
    handler = _handler()
    first = np.full((4, 4, 3), 11, dtype=np.uint8)
    second = np.full((4, 4, 3), 22, dtype=np.uint8)
    handler.on_telemetry({"image": _encoded_image(first), "pos_x": 1.0})
    good_buffer = handler.image_array
    received = handler.time_received
    steps = handler.steps_since_reset

    handler.on_telemetry({"image": encoded, "pos_x": 99.0, "frame_id": 8})

    assert handler.image_array is good_buffer
    assert handler.x == 1.0
    assert handler.frame_id == 0
    assert handler.time_received == received
    assert handler.steps_since_reset == steps

    handler.on_telemetry({"image": _encoded_image(second), "pos_x": 2.0, "frame_id": 9})
    np.testing.assert_array_equal(handler.image_array, second)
    assert handler.x == 2.0
    assert handler.frame_id == 9


@pytest.mark.parametrize(
    "replacement",
    [
        np.zeros((3, 4, 3), dtype=np.uint8),
        np.zeros((4, 4, 4), dtype=np.uint8),
        np.zeros((4, 4, 1), dtype=np.uint8),
        np.zeros((4, 4, 3), dtype=np.float32),
    ],
    ids=["wrong-height", "wrong-depth", "one-channel", "wrong-dtype"],
)
def test_incompatible_image_is_rejected_without_replacing_buffer(monkeypatch, replacement):
    handler = _handler()
    good = np.full((4, 4, 3), 31, dtype=np.uint8)
    handler.on_telemetry({"image": _encoded_image(good)})
    good_buffer = handler.image_array
    monkeypatch.setattr(donkey_sim, "_decode_jpeg_to_rgb", lambda _: replacement)

    handler.on_telemetry({"image": base64.b64encode(b"image").decode("ascii"), "cte": 9.0})

    assert handler.image_array is good_buffer
    np.testing.assert_array_equal(handler.image_array, good)
    assert handler.cte == 0.0


@pytest.mark.parametrize(
    "action",
    [
        np.array([0.1]),
        np.array([[0.1], [0.2]]),
        np.array([float("nan"), 0.2]),
        np.array([0.1, float("inf")]),
        np.array(["0.1", 0.2]),
        np.array([True, 0.2], dtype=object),
        np.array([2.0, 0.2]),
        np.array([0.1, -0.1]),
        np.array([0.1, 1.1]),
        0.1,
        None,
    ],
)
def test_take_action_rejects_invalid_actions_before_state_or_queue_changes(action):
    handler = _handler()
    handler.loaded = True
    handler.obs_inflight = True
    handler._inflight = [np.array([0.8, 0.9], dtype=np.float32), np.array([0.6, 0.7], dtype=np.float32)]
    before = [item.copy() for item in handler._inflight]
    queued = []
    handler.client.queue_message = queued.append

    with pytest.raises(ValueError, match="action"):
        handler.take_action(action)

    assert queued == []
    for actual, expected in zip(handler._inflight, before):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    "action",
    [
        np.array([-0.5, 0.25], dtype=np.float32),
        np.array([-0.5, 0.25, 1.0]),  # [steering, throttle, brake]：刹车位忽略
    ],
    ids=["two-elements", "three-elements"],
)
def test_take_action_accepts_two_or_three_elements_using_first_two(action):
    handler = _handler()
    handler.loaded = True
    handler.obs_inflight = True
    handler._inflight = [np.array([0.8, 0.9], dtype=np.float32), np.array([0.6, 0.7], dtype=np.float32)]
    queued = []
    handler.client.queue_message = queued.append

    handler.take_action(action)

    np.testing.assert_allclose(handler._inflight[0], [0.6, 0.7])
    np.testing.assert_allclose(handler._inflight[1], [-0.5, 0.25])
    assert len(queued) == 1
    assert queued[0]["msg_type"] == "control"
    assert float(queued[0]["steering"]) == pytest.approx(-0.5)
    assert float(queued[0]["throttle"]) == pytest.approx(0.25)


def test_pil_fallback_rgb_buffer_is_unchanged(monkeypatch):
    monkeypatch.setattr(donkey_sim, "cv2", None)
    image = _decode_jpeg_to_rgb(_png_bytes("RGB"))
    assert image.shape == (4, 4, 3)


@pytest.mark.parametrize(
    "image",
    [
        "not-base64!!",
        base64.b64encode(b"this is not an image").decode("ascii"),
        None,
    ],
)
def test_malformed_image_keeps_previous_frame(image):
    """One corrupt frame must not escape on_telemetry and kill the connection."""
    handler = DonkeyUnitySimHandler(_conf())
    previous = handler.image_array.copy()

    handler.on_telemetry({"image": image})

    np.testing.assert_array_equal(handler.image_array, previous)


def test_malformed_second_image_keeps_previous_frame():
    handler = DonkeyUnitySimHandler(_conf())
    handler.on_telemetry({"image_b": base64.b64encode(_png_bytes("RGB")).decode("ascii")})
    previous = handler.image_array_b.copy()

    handler.on_telemetry({"image_b": "not-base64!!"})

    np.testing.assert_array_equal(handler.image_array_b, previous)
