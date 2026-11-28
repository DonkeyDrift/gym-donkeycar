#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Tests for `gym_donkeycar` package."""

import gymnasium as gym

from gym_donkeycar.envs.donkey_env import (
    AvcSparkfunEnv,
    CircuitLaunchEnv,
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
