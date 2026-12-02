#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Regression tests for determine_episode_over().

Two related defects are covered:

* the spawn-grace condition was inverted: ``|cte| > 2 * max_cte`` during the
  first five steps was tolerated while a moderate overshoot was not, so a car
  that had clearly left the track could drive on;
* the grace window was expressed as an ``if/elif`` chain, so a cte above the
  limit suppressed the hit / missed-checkpoint / disqualification checks for
  those same steps.
"""

import logging

import pytest

from gym_donkeycar.envs.donkey_sim import DonkeyUnitySimHandler


def _handler(**overrides):
    conf = {
        "level": "generated_track",
        "max_cte": 8.0,
        "cam_resolution": (4, 4, 3),
        "log_level": logging.CRITICAL,
    }
    conf.update(overrides)
    return DonkeyUnitySimHandler(conf)


def test_cte_within_limit_is_not_off_track():
    handler = _handler()
    handler.cte = 7.9

    handler.determine_episode_over()

    assert handler.over is False


def test_moderate_overshoot_is_tolerated_during_spawn_grace():
    handler = _handler()
    handler.steps_since_reset = 0
    handler.cte = 12.0  # above max_cte, below 2 * max_cte

    handler.determine_episode_over()

    assert handler.over is False


def test_overshoot_beyond_double_max_terminates_during_spawn_grace():
    """The old inverted check let exactly this case through."""
    handler = _handler()
    handler.steps_since_reset = 0
    handler.cte = 17.0  # above 2 * max_cte

    handler.determine_episode_over()

    assert handler.over is True


def test_overshoot_terminates_once_the_grace_window_ends():
    handler = _handler()
    handler.steps_since_reset = 5
    handler.cte = 9.0

    handler.determine_episode_over()

    assert handler.over is True


@pytest.mark.parametrize(
    "field,value",
    [
        ("hit", "car"),
        ("missed_checkpoint", True),
        ("dq", True),
    ],
)
def test_grace_does_not_suppress_other_termination_reasons(field, value):
    handler = _handler()
    handler.steps_since_reset = 0
    handler.cte = 12.0  # inside the spawn grace
    setattr(handler, field, value)

    handler.determine_episode_over()

    assert handler.over is True


def test_collision_terminates_even_when_on_track():
    handler = _handler()
    handler.hit = "car"

    handler.determine_episode_over()

    assert handler.over is True


def test_race_mode_disables_episode_over(monkeypatch):
    monkeypatch.setenv("RACE", "True")
    handler = _handler()
    handler.steps_since_reset = 10
    handler.cte = 100.0
    handler.hit = "car"

    handler.determine_episode_over()

    assert handler.over is False


def test_flip_terminates_by_default():
    handler = _handler()
    handler.flipped = True

    handler.determine_episode_over()

    assert handler.over is True


def test_stuck_terminates_by_default():
    handler = _handler()
    handler.stuck_time = handler.stuck_time_thresh + 1.0

    handler.determine_episode_over()

    assert handler.over is True
