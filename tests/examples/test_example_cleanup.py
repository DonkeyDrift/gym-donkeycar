"""Cleanup and CLI regression tests for standalone examples."""

import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples"


def load_example(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def install_stubs(monkeypatch, stubs):
    for name, module in stubs.items():
        monkeypatch.setitem(sys.modules, name, module)


@pytest.fixture
def cam_config(monkeypatch):
    gymnasium = types.ModuleType("gymnasium")
    gymnasium.make = lambda *args, **kwargs: None
    gym_donkeycar = types.ModuleType("gym_donkeycar")
    install_stubs(monkeypatch, {"gymnasium": gymnasium, "gym_donkeycar": gym_donkeycar})
    return load_example(EXAMPLES / "test_cam_config.py", "test_cam_config_example")


@pytest.fixture
def ppo_train(monkeypatch):
    gymnasium = types.ModuleType("gymnasium")
    gymnasium.make = lambda *args, **kwargs: None
    gym_donkeycar = types.ModuleType("gym_donkeycar")

    stable_baselines3 = types.ModuleType("stable_baselines3")
    stable_baselines3.__path__ = []
    stable_baselines3.PPO = type("PPO", (), {})
    common = types.ModuleType("stable_baselines3.common")
    common.__path__ = []
    callbacks = types.ModuleType("stable_baselines3.common.callbacks")

    class CheckpointCallback:
        def __init__(self, *args, **kwargs):
            pass

    callbacks.CheckpointCallback = CheckpointCallback
    stable_baselines3.common = common
    common.callbacks = callbacks

    install_stubs(
        monkeypatch,
        {
            "gymnasium": gymnasium,
            "gym_donkeycar": gym_donkeycar,
            "stable_baselines3": stable_baselines3,
            "stable_baselines3.common": common,
            "stable_baselines3.common.callbacks": callbacks,
        },
    )
    return load_example(EXAMPLES / "reinforcement_learning" / "ppo_train.py", "ppo_train_example")


class FakeCamEnv:
    def __init__(self, failure_stage):
        self.failure_stage = failure_stage
        self.closed = False
        self.observation = np.zeros((256, 256, 3), dtype=np.uint8)
        self.unwrapped = SimpleNamespace(viewer=SimpleNamespace(get_sensor_size=lambda: (256, 256, 3)))

    def reset(self):
        if self.failure_stage == "reset":
            raise RuntimeError("reset failed")
        return self.observation, {"hit": False}

    def step(self, action):
        if self.failure_stage == "step":
            raise RuntimeError("step failed")
        return self.observation, 0.0, False, False, {"hit": False}

    def close(self):
        self.closed = True


@pytest.mark.parametrize("failure_stage", ["reset", "step"])
def test_cam_config_closes_environment_after_failure(cam_config, monkeypatch, failure_stage):
    env = FakeCamEnv(failure_stage)
    make_calls = []

    def fake_make(env_name, **kwargs):
        make_calls.append((env_name, kwargs))
        return env

    monkeypatch.setattr(cam_config.gym, "make", fake_make)

    with pytest.raises(RuntimeError, match=f"{failure_stage} failed"):
        cam_config.run("donkey-warehouse-v0", "sim-path", 9091)

    assert make_calls[0][0] == "donkey-warehouse-v0"
    assert env.closed is True


class FakePPOEnv:
    def __init__(self, failure_stage=None):
        self.failure_stage = failure_stage
        self.closed = False
        self.render_calls = 0
        self.observation = np.zeros((4,), dtype=np.float32)

    def reset(self):
        return self.observation, {}

    def step(self, action):
        if self.failure_stage == "step":
            raise RuntimeError("step failed")
        return self.observation, 0.0, False, False, {}

    def render(self):
        self.render_calls += 1

    def close(self):
        self.closed = True


class FakePolicy:
    def predict(self, obs, deterministic=False):
        return np.zeros(2), None


def test_ppo_rejects_multi_before_environment_creation(ppo_train, monkeypatch, capsys):
    def unexpected_make(*args, **kwargs):
        raise AssertionError("--multi must be rejected before gym.make")

    monkeypatch.setattr(ppo_train.gym, "make", unexpected_make)

    with pytest.raises(SystemExit) as exc_info:
        ppo_train.parse_args(["--multi", "--sim", "sim-path"])

    assert exc_info.value.code == 2
    assert "--multi is not supported" in capsys.readouterr().err


def test_ppo_test_mode_passes_human_render_mode_and_closes(ppo_train, monkeypatch):
    env = FakePPOEnv()
    make_calls = []

    def fake_make(env_name, **kwargs):
        make_calls.append((env_name, kwargs))
        return env

    monkeypatch.setattr(ppo_train.gym, "make", fake_make)
    monkeypatch.setattr(ppo_train, "PPO", SimpleNamespace(load=lambda *args, **kwargs: FakePolicy()))

    ppo_train.run(ppo_train.parse_args(["--test"]))

    assert make_calls[0][1]["render_mode"] == "human"
    assert env.render_calls == 1000
    assert env.closed is True


def test_ppo_test_mode_closes_environment_when_step_fails(ppo_train, monkeypatch):
    env = FakePPOEnv(failure_stage="step")
    monkeypatch.setattr(ppo_train.gym, "make", lambda *args, **kwargs: env)
    monkeypatch.setattr(ppo_train, "PPO", SimpleNamespace(load=lambda *args, **kwargs: FakePolicy()))

    with pytest.raises(RuntimeError, match="step failed"):
        ppo_train.run(ppo_train.parse_args(["--test"]))

    assert env.closed is True


def test_ppo_training_closes_environment_when_learn_fails(ppo_train, monkeypatch):
    env = FakePPOEnv()
    make_calls = []

    class FailingModel:
        def learn(self, **kwargs):
            raise RuntimeError("learn failed")

    def fake_make(env_name, **kwargs):
        make_calls.append((env_name, kwargs))
        return env

    monkeypatch.setattr(ppo_train.gym, "make", fake_make)
    monkeypatch.setattr(ppo_train, "PPO", lambda *args, **kwargs: FailingModel())

    with pytest.raises(RuntimeError, match="learn failed"):
        ppo_train.run(ppo_train.parse_args([]))

    assert make_calls[0][1]["render_mode"] is None
    assert env.closed is True
