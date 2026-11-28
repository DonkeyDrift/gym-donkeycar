#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Tests for DonkeyEnv.close() teardown robustness.

close() is also called from __del__, so it must be safe on partially
initialized objects (constructor raised, attributes missing) and one
failing cleanup step must not prevent the others -- a viewer.quit()
failure used to skip proc.quit() entirely and leak the simulator process.
"""

import pytest

from gym_donkeycar.envs.donkey_env import DonkeyEnv


def _make_env(mocker):
    sim_ctl = mocker.patch("gym_donkeycar.envs.donkey_env.DonkeyUnitySimContoller")
    mocker.patch("gym_donkeycar.envs.donkey_env.DonkeyUnityProcess")
    sim_ctl.return_value.get_sensor_size.return_value = (8, 8, 3)
    sim_ctl.return_value.get_obs_size.return_value = (4,)
    env = DonkeyEnv("generated_track", {"exe_path": "remote", "start_delay": 0.0})
    return env, sim_ctl.return_value


def test_close_survives_viewer_quit_failure(mocker):
    env, viewer = _make_env(mocker)
    proc = env.proc
    viewer.quit.side_effect = RuntimeError("socket already dead")
    env.close()  # must not raise
    proc.quit.assert_called_once()
    assert env.viewer is None
    assert env.proc is None


def test_close_survives_proc_quit_failure(mocker):
    env, viewer = _make_env(mocker)
    proc = env.proc
    proc.quit.side_effect = OSError("kill failed")
    env.close()  # must not raise
    viewer.quit.assert_called_once()
    assert env.viewer is None
    assert env.proc is None


def test_close_is_idempotent(mocker):
    env, viewer = _make_env(mocker)
    env.close()
    env.close()
    viewer.quit.assert_called_once()  # the second close sees viewer=None


def test_close_on_partially_initialized_env():
    """__del__ runs close() even when __init__ failed before setting any
    attributes; close must tolerate missing attributes (regression: it read
    self.update_thread and crashed with AttributeError during GC)."""
    env = DonkeyEnv.__new__(DonkeyEnv)
    env.__del__()  # must not raise


def test_close_applies_finished_staged_update(mocker):
    env, viewer = _make_env(mocker)
    updater = mocker.MagicMock()
    thread = mocker.MagicMock()
    thread.is_alive.return_value = False
    env.updater = updater
    env.update_thread = thread
    env.update_keep_versions = 2
    env.update_staged = True
    env.close()
    updater.apply_staged_update.assert_called_once()
    updater.clean.assert_called_once_with(keep_versions=2)
