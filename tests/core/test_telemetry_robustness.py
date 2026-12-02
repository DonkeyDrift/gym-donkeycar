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
