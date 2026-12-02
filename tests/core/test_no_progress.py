#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Regression tests for the no-progress termination window.

The window is built and compared entirely inside the process, so it must use
a monotonic clock. With time.time(), an NTP step or manual clock change can
make ten seconds of samples look hours long (or empty the window), producing
a false termination or none at all.
"""

import logging

import gym_donkeycar.envs.donkey_sim as donkey_sim
from gym_donkeycar.envs.donkey_sim import DonkeyUnitySimHandler


def _handler():
    return DonkeyUnitySimHandler(
        {
            "level": "generated_track",
            "max_cte": 8.0,
            "cam_resolution": (4, 4, 3),
            "log_level": logging.CRITICAL,
            "no_progress_timeout": 10.0,
            "no_progress_dist": 1.0,
        }
    )


def test_window_stamps_use_the_monotonic_clock(monkeypatch):
    handler = _handler()
    monkeypatch.setattr(donkey_sim.time, "monotonic", lambda: 1000.0)
    handler._check_no_progress()  # seed the window anchor
    handler.x = 1.0
    monkeypatch.setattr(donkey_sim.time, "monotonic", lambda: 1001.0)

    handler._check_no_progress()

    # The window is stamped with the monotonic clock; the seed call anchors
    # it at the starting sample.
    assert handler._np_window == [(1000.0, 0.0), (1001.0, 1.0)]


def test_stationary_car_terminates_after_a_full_window(monkeypatch):
    handler = _handler()
    times = iter([0.0, 0.1, 10.0])
    monkeypatch.setattr(donkey_sim.time, "monotonic", lambda: next(times))
    handler._check_no_progress()  # seed at t=0
    handler._check_no_progress()  # first sample at t=0.1
    handler.x = 0.01

    terminated = handler._check_no_progress()

    assert terminated is True
    assert handler.over is True


def test_moving_car_is_not_terminated(monkeypatch):
    handler = _handler()
    times = iter([0.0, 0.1, 5.0, 10.0])
    monkeypatch.setattr(donkey_sim.time, "monotonic", lambda: next(times))
    handler._check_no_progress()  # seed at t=0
    handler.x = 2.0
    handler._check_no_progress()  # 2 m travelled by t=0.1
    handler.x = 4.0
    handler._check_no_progress()  # 2 m travelled by t=5.0
    handler.x = 6.0

    terminated = handler._check_no_progress()

    assert terminated is False
    assert handler.over is False


def test_stale_samples_are_pruned(monkeypatch):
    handler = _handler()
    times = iter([0.0, 3.0, 12.0])
    monkeypatch.setattr(donkey_sim.time, "monotonic", lambda: next(times))
    handler._check_no_progress()  # seed at t=0
    handler.x = 2.0
    handler._check_no_progress()  # 2 m travelled by t=3.0
    handler.x = 4.0

    terminated = handler._check_no_progress()  # t=12.0: moved far enough

    # The sample at t=0.0 falls outside the 10 s window and is pruned;
    # the surviving anchor keeps its cumulative distance.
    assert terminated is False
    assert handler._np_window == [(3.0, 2.0), (12.0, 4.0)]
