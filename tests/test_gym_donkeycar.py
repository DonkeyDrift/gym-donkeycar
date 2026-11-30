#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Tests for `gym_donkeycar` package."""

from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest

from gym_donkeycar.envs.donkey_env import (
    AvcSparkfunEnv,
    CircuitLaunchEnv,
    DonkeyEnv,
    GeneratedRoadsEnv,
    GeneratedTrackEnv,
    MiniMonacoEnv,
    MountainTrackEnv,
    RoboRacingLeagueTrackEnv,
    ThunderhillTrackEnv,
    WarehouseEnv,
    WarrenTrackEnv,
    WaveshareEnv,
    supply_defaults,
)
from gym_donkeycar.envs.donkey_sim import DonkeyUnitySimHandler

env_list = [
    "donkey-warehouse-v0",
    "donkey-generated-roads-v0",
    "donkey-avc-sparkfun-v0",
    "donkey-generated-track-v0",
    "donkey-roboracingleague-track-v0",
    "donkey-waveshare-v0",
    "donkey-minimonaco-track-v0",
    "donkey-warren-track-v0",
    "donkey-thunderhill-track-v0",
    "donkey-circuit-launch-track-v0",
]


def test_load_gyms(mocker):
    sim_ctl = mocker.patch("gym_donkeycar.envs.donkey_env.DonkeyUnitySimContoller")
    unity_proc = mocker.patch("gym_donkeycar.envs.donkey_env.DonkeyUnityProcess")
    conf = {"exe_path": "remote", "host": "127.0.0.1", "port": 9091}

    for i, gym_name in enumerate(env_list):
        env = gym.make(gym_name, conf=conf)
        # Use env.unwrapped to access the underlying DonkeyEnv attributes
        assert env.unwrapped.ACTION_NAMES == ["steer", "throttle"]
        assert env.spec.id == gym_name
        assert sim_ctl.call_count == i + 1
        assert unity_proc.call_count == i + 1


_SUBCLASS_LEVELS = [
    (GeneratedRoadsEnv, "generated_road"),
    (WarehouseEnv, "warehouse"),
    (AvcSparkfunEnv, "sparkfun_avc"),
    (GeneratedTrackEnv, "generated_track"),
    (MountainTrackEnv, "mountain_track"),
    (RoboRacingLeagueTrackEnv, "roboracingleague_1"),
    (WaveshareEnv, "waveshare"),
    (MiniMonacoEnv, "mini_monaco"),
    (WarrenTrackEnv, "warren"),
    (ThunderhillTrackEnv, "thunderhill"),
    (CircuitLaunchEnv, "circuit_launch"),
]


def _mock_sim_classes(mocker):
    sim_ctl = mocker.patch("gym_donkeycar.envs.donkey_env.DonkeyUnitySimContoller")
    mocker.patch("gym_donkeycar.envs.donkey_env.DonkeyUnityProcess")
    sim_ctl.return_value.get_sensor_size.return_value = (8, 8, 3)
    sim_ctl.return_value.get_obs_size.return_value = (4,)
    return sim_ctl


def test_subclasses_accept_positional_conf(mocker):
    """Regression: `super().__init__(level=..., *args, **kwargs)` bound a
    positional conf to DonkeyEnv's first parameter (which is `level`) before
    the keyword collided with it, so WarehouseEnv(conf) -- the documented
    DonkeyEnv(level, conf) call shape -- raised 'got multiple values for
    argument level'. The subclasses now take conf/render_mode explicitly and
    inject the hardcoded level themselves."""
    sim_ctl = _mock_sim_classes(mocker)
    conf = {"exe_path": "remote", "start_delay": 0.0}
    for cls, level in _SUBCLASS_LEVELS:
        sim_ctl.reset_mock()
        cls(conf)
        assert sim_ctl.call_args.kwargs["conf"]["level"] == level


def test_subclass_forces_its_level_over_caller_kwargs(mocker):
    """The scene subclasses exist to hardcode their level: an explicitly
    passed level kwarg is overridden, not merged (previously any explicit
    level raised 'got multiple values for keyword argument level')."""
    sim_ctl = _mock_sim_classes(mocker)
    WarehouseEnv({"exe_path": "remote", "start_delay": 0.0}, level="generated_road")
    assert sim_ctl.call_args.kwargs["conf"]["level"] == "warehouse"


def test_supply_defaults_port_env_var(monkeypatch):
    """DONKEY_SIM_PORT overrides the default port; the fallback stays an int."""
    monkeypatch.setenv("DONKEY_SIM_PORT", "9092")
    conf = {}
    supply_defaults(conf)
    assert conf["port"] == 9092

    monkeypatch.delenv("DONKEY_SIM_PORT", raising=False)
    conf = {}
    supply_defaults(conf)
    assert conf["port"] == 9091
    assert isinstance(conf["port"], int)


def test_env_render_delegates_to_viewer_with_render_mode(mocker):
    """render() must reach the sim controller with the configured mode
    instead of returning None unconditionally (the old stub broke the
    declared rgb_array mode)."""
    sim_ctl = _mock_sim_classes(mocker)
    env = GeneratedRoadsEnv({"exe_path": "remote", "start_delay": 0.0}, render_mode="rgb_array")
    assert env.render() == sim_ctl.return_value.render.return_value
    sim_ctl.return_value.render.assert_called_once_with("rgb_array")


@pytest.mark.parametrize("frame_skip", [0, -1, 1.5, "2", None, True, False])
def test_frame_skip_rejects_invalid_values_before_starting_simulator(mocker, frame_skip):
    proc_cls = mocker.patch("gym_donkeycar.envs.donkey_env.DonkeyUnityProcess")
    sim_ctl = mocker.patch("gym_donkeycar.envs.donkey_env.DonkeyUnitySimContoller")
    sim_ctl.return_value.get_sensor_size.return_value = (8, 8, 3)

    with pytest.raises(ValueError, match="frame_skip"):
        DonkeyEnv("generated_track", {"exe_path": "/fake/donkey_sim", "frame_skip": frame_skip})

    proc_cls.assert_not_called()
    sim_ctl.assert_not_called()


def test_constructor_failure_quits_process_while_exception_is_retained(mocker):
    """Keeping the constructor traceback alive must not defer process cleanup
    to __del__; the failed environment is still reachable from that traceback."""
    proc_cls = mocker.patch("gym_donkeycar.envs.donkey_env.DonkeyUnityProcess")
    sim_ctl = mocker.patch("gym_donkeycar.envs.donkey_env.DonkeyUnitySimContoller")
    sim_ctl.side_effect = RuntimeError("viewer construction failed")

    with pytest.raises(RuntimeError, match="viewer construction failed") as excinfo:
        DonkeyEnv("generated_track", {"exe_path": "remote", "start_delay": 0.0})

    assert excinfo.value.__traceback__ is not None
    proc_cls.return_value.quit.assert_called_once()


def test_child_exit_during_startup_fails_before_viewer_connect(mocker):
    proc_cls = mocker.patch("gym_donkeycar.envs.donkey_env.DonkeyUnityProcess")
    proc = proc_cls.return_value
    proc.proc1 = mocker.Mock(returncode=1)
    proc.is_running = False
    sim_ctl = mocker.patch("gym_donkeycar.envs.donkey_env.DonkeyUnitySimContoller")

    with pytest.raises(RuntimeError, match="exited during startup"):
        DonkeyEnv("generated_track", {"exe_path": "/fake/donkey_sim", "start_delay": 0.0})

    sim_ctl.assert_not_called()
    proc.quit.assert_called_once()


def test_observation_space_uses_camera_shape_after_config_is_sent(mocker):
    """Camera overrides are sent while waiting for the car to load, so the
    Box must be declared after that handshake rather than from the seed shape."""
    sim_ctl = _mock_sim_classes(mocker)
    viewer = sim_ctl.return_value
    viewer.get_sensor_size.return_value = (4, 4, 3)

    def finish_loading():
        viewer.get_sensor_size.return_value = (3, 2, 3)

    viewer.wait_until_loaded.side_effect = finish_loading
    env = DonkeyEnv(
        "generated_track",
        {
            "exe_path": "remote",
            "start_delay": 0.0,
            "cam_resolution": (4, 4, 3),
            "cam_config": {"img_w": 2, "img_h": 3},
        },
    )

    assert env.observation_space.shape == (3, 2, 3)


def test_state_obs_rejects_rgb_array_before_starting_simulator(mocker):
    proc_cls = mocker.patch("gym_donkeycar.envs.donkey_env.DonkeyUnityProcess")
    sim_ctl = mocker.patch("gym_donkeycar.envs.donkey_env.DonkeyUnitySimContoller")

    with pytest.raises(ValueError, match="state_obs.*rgb_array"):
        DonkeyEnv(
            "generated_track",
            {"exe_path": "remote", "start_delay": 0.0, "state_obs": True},
            render_mode="rgb_array",
        )

    proc_cls.assert_not_called()
    sim_ctl.assert_not_called()


def test_step_stops_after_first_terminal_substep(mocker):
    sim_ctl = _mock_sim_classes(mocker)
    viewer = sim_ctl.return_value
    observation = np.zeros((8, 8, 3), dtype=np.uint8)
    info = {"terminal": True}
    viewer.observe.return_value = (observation, -1.0, True, info)
    env = DonkeyEnv("generated_track", {"exe_path": "remote", "start_delay": 0.0, "frame_skip": 3})
    action = np.array([0.25, 0.5], dtype=np.float32)

    result = env.step(action)

    assert result == (observation, -1.0, True, False, info)
    viewer.take_action.assert_called_once_with(action)
    viewer.observe.assert_called_once()
    env.close()


def test_reset_propagates_sync_timeout(mocker):
    sim_ctl = _mock_sim_classes(mocker)
    sim_ctl.return_value.reset.side_effect = TimeoutError("sync reset timed out")
    mocker.patch("gym_donkeycar.envs.donkey_env.time.sleep")
    env = DonkeyEnv("generated_track", {"exe_path": "remote", "start_delay": 0.0, "sync_mode": True})

    with pytest.raises(TimeoutError, match="sync reset"):
        env.reset()

    env.close()


def _env_with_reset_handler(mocker, sync_mode):
    _mock_sim_classes(mocker)
    env = DonkeyEnv(
        "generated_track",
        {"exe_path": "remote", "start_delay": 0.0, "sync_mode": sync_mode},
    )
    handler = DonkeyUnitySimHandler(
        {
            "level": "generated_track",
            "max_cte": 8.0,
            "cam_resolution": (8, 8, 3),
            "log_level": 50,
            "sync_mode": sync_mode,
        }
    )
    handler.loaded = True
    queued = []
    handler.client = SimpleNamespace(
        is_connected=lambda: True,
        send_now=queued.append,
        queue_message=queued.append,
        do_process_msgs=True,
    )
    observation = np.zeros((8, 8, 3), dtype=np.uint8)
    env.viewer = SimpleNamespace(
        handler=handler,
        reset=lambda seed=None: handler.send_reset_car(seed=seed),
        observe=lambda: (observation, 0.0, False, {}),
        quit=lambda: None,
    )
    return env, queued


def test_reset_queues_only_reset_car_in_sync_mode(mocker):
    env, queued = _env_with_reset_handler(mocker, sync_mode=True)
    sleep = mocker.patch("gym_donkeycar.envs.donkey_env.time.sleep")

    observation, info = env.reset(seed=5)

    assert [message["msg_type"] for message in queued] == ["reset_car"]
    assert queued[0]["seed"] == 5
    assert observation.shape == (8, 8, 3)
    assert info == {}
    sleep.assert_not_called()
    env.close()


def test_reset_preserves_async_handbrake_controls(mocker):
    env, queued = _env_with_reset_handler(mocker, sync_mode=False)
    sleep = mocker.patch("gym_donkeycar.envs.donkey_env.time.sleep")

    env.reset(seed=5)

    assert [message["msg_type"] for message in queued] == ["control", "reset_car", "control"]
    assert all(message["brake"] == "1.0" for message in (queued[0], queued[2]))
    assert sleep.call_args_list == [mocker.call(0.1), mocker.call(0.1)]
    env.close()
