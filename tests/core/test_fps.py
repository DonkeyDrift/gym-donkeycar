#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Tests for `gym_donkeycar.core` package."""

import pytest

from gym_donkeycar.core.fps import FPSTimer

# @pytest.fixture
# def response():
#     """Sample pytest fixture.

#     See more at: http://doc.pytest.org/en/latest/fixture.html
#     """
#     # import requests
#     # return requests.get('https://github.com/audreyr/cookiecutter-pypackage')


def test_fps():
    """
    it should increment iter on_frame
    it should reset t and iter
    """

    timer = FPSTimer()

    assert timer.iter == 0

    timer.on_frame()

    assert timer.iter == 1

    timer.reset()

    assert timer.iter == 0


@pytest.mark.parametrize(
    "times,expected",
    [
        ([100.0, 102.0], "fps 0.50"),
        ([100.0, 100.0], "fps 0.00"),
        ([100.0, 90.0], "fps 0.00"),
    ],
)
def test_fps_uses_monotonic_elapsed_time(monkeypatch, capsys, times, expected):
    monkeypatch.setattr("gym_donkeycar.core.fps.time.monotonic", lambda: times.pop(0))
    timer = FPSTimer(N=1)

    timer.on_frame()

    assert capsys.readouterr().out.strip() == expected
    assert timer.iter == 0


@pytest.mark.parametrize("N", [0, -1])
def test_fps_rejects_nonpositive_interval(N):
    with pytest.raises(ValueError, match="N must be positive"):
        FPSTimer(N=N)
