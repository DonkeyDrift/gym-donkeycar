"""Cleanup and CLI regression tests for standalone examples."""

import importlib.util
import socket
import sys
import types
from contextlib import nullcontext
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


@pytest.fixture
def gym_test(monkeypatch):
    gymnasium = types.ModuleType("gymnasium")
    gymnasium.make = lambda *args, **kwargs: None
    gym_donkeycar = types.ModuleType("gym_donkeycar")
    install_stubs(monkeypatch, {"gymnasium": gymnasium, "gym_donkeycar": gym_donkeycar})
    return load_example(EXAMPLES / "gym_test.py", "gym_test_example")


class FakeGymTestEnv:
    def __init__(self, failure_stage=None):
        self.failure_stage = failure_stage
        self.closed = False
        self.exit_calls = 0
        self.observation = np.zeros((4, 4, 3), dtype=np.uint8)
        self.action_space = SimpleNamespace(sample=lambda: np.zeros(2))
        self.unwrapped = SimpleNamespace(viewer=SimpleNamespace(exit_scene=self.exit_scene))

    def exit_scene(self):
        self.exit_calls += 1
        if self.failure_stage == "exit" or (self.failure_stage == "final_exit" and self.exit_calls == 2):
            raise RuntimeError("exit failed")

    def reset(self):
        if self.failure_stage == "reset":
            raise RuntimeError("reset failed")
        return self.observation, {}

    def step(self, action):
        if self.failure_stage == "step":
            raise RuntimeError("step failed")
        return self.observation, 0.0, False, False, {}

    def close(self):
        self.closed = True


@pytest.mark.parametrize("failure_stage", ["exit", "reset", "step", "final_exit"])
def test_gym_test_closes_environment_on_every_failure(gym_test, monkeypatch, failure_stage):
    env = FakeGymTestEnv(failure_stage)
    monkeypatch.setattr(gym_test.gym, "make", lambda *args, **kwargs: env)

    expected_error = "exit failed" if failure_stage in ("exit", "final_exit") else f"{failure_stage} failed"
    with pytest.raises(RuntimeError, match=expected_error):
        gym_test.test_track("donkey-warehouse-v0", {})

    assert env.closed is True


def test_gym_test_closes_environment_after_success(gym_test, monkeypatch):
    env = FakeGymTestEnv()
    monkeypatch.setattr(gym_test.gym, "make", lambda *args, **kwargs: env)
    monkeypatch.setattr(gym_test, "simulate", lambda *args: None)

    gym_test.test_track("donkey-warehouse-v0", {})

    assert env.exit_calls == 2
    assert env.closed is True


@pytest.mark.parametrize("interval", ["0", "-1"])
def test_gym_test_rejects_nonpositive_log_interval(gym_test, interval, capsys):
    with pytest.raises(SystemExit) as exc_info:
        gym_test.build_parser().parse_args(["--log-interval", interval])

    assert exc_info.value.code == 2
    stderr = capsys.readouterr().err
    assert "--log-interval" in stderr
    assert "positive" in stderr


def test_gym_test_accepts_positive_log_interval(gym_test):
    args = gym_test.build_parser().parse_args(["--log-interval", "1"])

    assert args.log_interval == 1


@pytest.fixture
def ddqn(monkeypatch):
    created_models = []

    class FakeSequential:
        def __init__(self):
            self.layers = []
            created_models.append(self)

        def add(self, layer):
            self.layers.append(layer)

        def compile(self, loss, optimizer):
            self.loss = loss
            self.optimizer = optimizer

        def get_weights(self):
            return []

        def set_weights(self, weights):
            self.weights = weights

    class FakeAdam:
        def __init__(self, learning_rate):
            self.learning_rate = learning_rate

    tensorflow = types.ModuleType("tensorflow")
    tensorflow.__path__ = []
    keras = types.ModuleType("tensorflow.keras")
    keras.__path__ = []
    layers = types.ModuleType("tensorflow.keras.layers")
    layers.Activation = layers.Conv2D = layers.Dense = layers.Flatten = lambda *args, **kwargs: SimpleNamespace(
        args=args, kwargs=kwargs
    )
    models = types.ModuleType("tensorflow.keras.models")
    models.Sequential = FakeSequential
    optimizers = types.ModuleType("tensorflow.keras.optimizers")
    optimizers.Adam = FakeAdam
    tensorflow.keras = keras
    keras.layers = layers
    keras.models = models
    keras.optimizers = optimizers

    gymnasium = types.ModuleType("gymnasium")
    gymnasium.make = lambda *args, **kwargs: None
    gym_donkeycar = types.ModuleType("gym_donkeycar")
    install_stubs(
        monkeypatch,
        {
            "tensorflow": tensorflow,
            "tensorflow.keras": keras,
            "tensorflow.keras.layers": layers,
            "tensorflow.keras.models": models,
            "tensorflow.keras.optimizers": optimizers,
            "gymnasium": gymnasium,
            "gym_donkeycar": gym_donkeycar,
        },
    )
    return load_example(EXAMPLES / "reinforcement_learning" / "ddqn.py", "ddqn_example"), created_models


def test_ddqn_tf2_startup_reaches_environment_and_model_creation(ddqn, monkeypatch):
    module, created_models = ddqn
    made_envs = []

    class FakeEnv:
        action_space = SimpleNamespace(sample=lambda: np.array([0.0, 0.0]))
        closed = False

        def __init__(self):
            self.unwrapped = self

        def close(self):
            self.closed = True

    env = FakeEnv()

    def fake_make(env_name, **kwargs):
        made_envs.append((env_name, kwargs))
        return env

    monkeypatch.setattr(module.gym, "make", fake_make)
    monkeypatch.setattr(module, "EPISODES", 0)
    monkeypatch.setattr(module.signal, "signal", lambda *args: None)
    monkeypatch.setattr(module.os.path, "exists", lambda path: False)
    args = SimpleNamespace(
        sim="manual",
        host="127.0.0.1",
        port=9091,
        env_name="donkey-warehouse-v0",
        test=True,
        throttle=0.3,
        model="unused.weights.h5",
    )

    module.run_ddqn(args)

    assert made_envs[0][0] == "donkey-warehouse-v0"
    assert len(created_models) == 2
    assert all(model.optimizer.learning_rate == 1e-4 for model in created_models)
    assert env.closed is True


def test_ddqn_default_checkpoint_uses_keras3_weights_suffix(ddqn):
    module, _ = ddqn

    args = module.build_parser().parse_args([])

    assert args.model == "rl_driver.weights.h5"


@pytest.mark.parametrize("checkpoint", ["rl_driver.h5", "driver.weights.hdf5", ""])
def test_ddqn_rejects_invalid_checkpoint_suffix(ddqn, checkpoint, capsys):
    module, _ = ddqn

    with pytest.raises(SystemExit) as exc_info:
        module.build_parser().parse_args(["--model", checkpoint])

    assert exc_info.value.code == 2
    assert ".weights.h5" in capsys.readouterr().err


def test_ddqn_normalizes_and_validates_checkpoints_with_fake_model(ddqn, monkeypatch, tmp_path):
    module, _ = ddqn
    monkeypatch.setenv("HOME", str(tmp_path))

    class FakeModel:
        def __init__(self):
            self.loaded = []
            self.saved = []

        def load_weights(self, path):
            self.loaded.append(path)

        def save_weights(self, path):
            self.saved.append(path)

    model = FakeModel()
    agent = object.__new__(module.DQNAgent)
    agent.model = model

    agent.save_model("~/custom.weights.h5")
    with pytest.raises(ValueError, match=r"\.weights\.h5"):
        agent.load_model("legacy.h5")

    assert model.saved == [str(tmp_path / "custom.weights.h5")]
    assert model.loaded == []


@pytest.fixture
def simple_gen(monkeypatch):
    tensorflow = types.ModuleType("tensorflow")
    tensorflow.__path__ = []
    tensorflow.get_logger = lambda: SimpleNamespace(setLevel=lambda level: None)
    keras = types.ModuleType("tensorflow.keras")
    keras.__path__ = []
    models = types.ModuleType("tensorflow.keras.models")
    models.model_from_json = lambda value: None
    tensorflow.keras = keras
    keras.models = models
    install_stubs(
        monkeypatch,
        {"tensorflow": tensorflow, "tensorflow.keras": keras, "tensorflow.keras.models": models},
    )
    return load_example(EXAMPLES / "genetic_alg" / "simple_gen.py", "simple_gen_example")


@pytest.fixture
def genetic_driver(monkeypatch, simple_gen):
    monkeypatch.setitem(sys.modules, "simple_gen", simple_gen)

    class FakeGraph:
        def as_default(self):
            return nullcontext()

    tensorflow = types.ModuleType("tensorflow")
    tensorflow.__path__ = []
    tensorflow.get_logger = lambda: SimpleNamespace(setLevel=lambda level: None)
    tensorflow.get_default_graph = FakeGraph
    tensorflow.ConfigProto = lambda: SimpleNamespace(gpu_options=SimpleNamespace(allow_growth=False))
    tensorflow.Session = lambda config: object()
    keras = types.ModuleType("tensorflow.keras")
    keras.__path__ = []
    models = types.ModuleType("tensorflow.keras.models")
    models.model_from_json = lambda value: None
    backend = types.ModuleType("tensorflow.keras.backend")
    backend.set_session = lambda sess: None
    tensorflow.keras = keras
    keras.models = models
    keras.backend = backend

    gymnasium = types.ModuleType("gymnasium")
    gymnasium.make = lambda *args, **kwargs: None
    gym_donkeycar = types.ModuleType("gym_donkeycar")
    install_stubs(
        monkeypatch,
        {
            "tensorflow": tensorflow,
            "tensorflow.keras": keras,
            "tensorflow.keras.models": models,
            "tensorflow.keras.backend": backend,
            "gymnasium": gymnasium,
            "gym_donkeycar": gym_donkeycar,
        },
    )
    return load_example(EXAMPLES / "genetic_alg" / "simple_gen_driver.py", "simple_gen_driver_example")


def test_genetic_evaluation_runs_agents_sequentially(simple_gen):
    events = []
    active = 0
    max_active = 0

    class FakeAgent:
        def __init__(self, index, score):
            self.index = index
            self.score = score

        def begin(self):
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            events.append(("begin", self.index))

        def wait(self):
            nonlocal active
            events.append(("wait", self.index))
            active -= 1

        def get_score(self):
            return self.score

    population = [FakeAgent(0, 3.0), FakeAgent(1, 1.0), FakeAgent(2, 2.0)]
    alg = simple_gen.GeneticAlg(population)

    alg.evaluate_agents()

    assert events == [
        ("begin", 0),
        ("wait", 0),
        ("begin", 1),
        ("wait", 1),
        ("begin", 2),
        ("wait", 2),
    ]
    assert max_active == 1
    assert [agent.index for agent in alg.population] == [1, 2, 0]


class FakeLayer:
    def __init__(self, weights):
        self.weights = [weight.copy() for weight in weights]

    def get_weights(self):
        return [weight.copy() for weight in self.weights]

    def set_weights(self, weights):
        self.weights = [weight.copy() for weight in weights]


def test_genetic_merges_transfer_second_parent_dense_bias(simple_gen, genetic_driver):
    kernel1 = np.array([[1.0, 2.0], [3.0, 4.0]])
    bias1 = np.array([10.0, 11.0])
    kernel2 = np.array([[5.0, 6.0], [7.0, 8.0]])
    bias2 = np.array([20.0, 21.0])

    for module, agent_type, with_sessions in (
        (simple_gen, simple_gen.KerasNNAgent, False),
        (genetic_driver, genetic_driver.KerasDriveAgent, True),
    ):
        dest = FakeLayer([kernel1, bias1])
        parent1 = FakeLayer([kernel1, bias1])
        parent2 = FakeLayer([kernel2, bias2])
        agent = object.__new__(agent_type)
        if with_sessions:
            agent.merge_layers((dest, "dest"), (parent1, "one"), (parent2, "two"))
        else:
            agent.merge_layers(dest, parent1, parent2)

        np.testing.assert_array_equal(dest.weights[0], kernel1)
        np.testing.assert_array_equal(dest.weights[1], bias2)


def test_simple_gen_offspring_mutate_once(simple_gen, monkeypatch):
    conf = {"mutation_rate": 1.0}
    population = [simple_gen.KerasNNAgent(object(), conf) for _ in range(4)]
    mutations = []
    monkeypatch.setattr(simple_gen.KerasNNAgent, "breed", lambda self, parent1, parent2: object())
    monkeypatch.setattr(simple_gen.KerasNNAgent, "mutate", lambda self: mutations.append(self))
    alg = simple_gen.GeneticAlg(population.copy())
    monkeypatch.setattr(alg, "select_parents", lambda: (population[0], population[1]))

    alg.breed_agents()

    assert len(mutations) == 2
    assert all(mutations.count(agent) == 1 for agent in mutations)


def test_driver_offspring_mutate_once(genetic_driver, monkeypatch):
    conf = {"mutation_rate": 1.0}
    population = [genetic_driver.KerasDriveAgent(object(), conf, object()) for _ in range(4)]
    mutations = []
    monkeypatch.setattr(genetic_driver.KerasDriveAgent, "breed", lambda self, parent1, parent2, sess: object())
    monkeypatch.setattr(genetic_driver.KerasDriveAgent, "mutate", lambda self: mutations.append(self))
    alg = genetic_driver.GeneticAlg(population.copy())
    monkeypatch.setattr(alg, "select_parents", lambda: (population[0], population[1]))

    alg.breed_agents()

    assert len(mutations) == 2
    assert all(mutations.count(agent) == 1 for agent in mutations)


def test_driver_thread_closes_environment_and_propagates_simulation_error(genetic_driver, monkeypatch):
    class FakeModel:
        def _make_predict_function(self):
            pass

    class FakeEnv:
        def __init__(self):
            self.closed = False
            self.unwrapped = SimpleNamespace(
                viewer=SimpleNamespace(set_reward_fn=lambda fn: None, set_episode_over_fn=lambda fn: None)
            )

        def close(self):
            self.closed = True

    env = FakeEnv()
    conf = {"mutation_rate": 1.0, "env_name": "donkey-warehouse-v0", "host": "127.0.0.1", "port": 9091}
    agent = genetic_driver.KerasDriveAgent(FakeModel(), conf, object())
    error = RuntimeError("simulate failed")

    def fail_simulation(sim_env):
        raise error

    monkeypatch.setattr(genetic_driver.gym, "make", lambda *args, **kwargs: env)
    monkeypatch.setattr(agent, "simulate", fail_simulation)
    agent.begin()

    with pytest.raises(RuntimeError, match="simulate failed") as exc_info:
        agent.wait()

    assert exc_info.value is error
    assert agent.error is error
    assert env.closed is True


def test_driver_rejects_test_flag_before_tensorflow_or_environment_work(genetic_driver, monkeypatch, capsys):
    monkeypatch.delattr(genetic_driver.tf, "ConfigProto")

    def unexpected_make(*args, **kwargs):
        raise AssertionError("--test must not create an environment")

    monkeypatch.setattr(genetic_driver.gym, "make", unexpected_make)

    with pytest.raises(SystemExit) as exc_info:
        genetic_driver.main(["--test"])

    assert exc_info.value.code == 2
    assert "--test is not supported" in capsys.readouterr().err


@pytest.fixture
def manual_client(monkeypatch):
    gym_donkeycar = types.ModuleType("gym_donkeycar")
    gym_donkeycar.__path__ = []
    core = types.ModuleType("gym_donkeycar.core")
    core.__path__ = []
    sim_client = types.ModuleType("gym_donkeycar.core.sim_client")
    sim_client.SDClient = type("SDClient", (), {})
    install_stubs(
        monkeypatch,
        {"gym_donkeycar": gym_donkeycar, "gym_donkeycar.core": core, "gym_donkeycar.core.sim_client": sim_client},
    )
    return load_example(ROOT / "gym_donkeycar" / "test" / "client.test.py", "manual_client_example")


def test_manual_server_stop_closes_socket_idempotently(manual_client):
    server = manual_client.TestServer.__new__(manual_client.TestServer)
    manual_client.asyncore.dispatcher.__init__(server)
    server.create_socket(socket.AF_INET, socket.SOCK_STREAM)
    server.processing_loop = True
    server.handler = None
    server.th = SimpleNamespace(join=lambda: None)
    sock = server.socket
    assert sock.fileno() != -1

    server.stop()
    assert sock.fileno() == -1
    server.stop()
    assert sock.fileno() == -1


def test_readme_documents_default_action_bounds_and_gymnasium_api():
    readme = (ROOT / "README.md").read_text()
    action_docs = " ".join(readme.split("## Action space", 1)[1].split("## Environments", 1)[0].split())

    assert "steering is in `[-1, 1]`" in action_docs
    assert "throttle is in `[0, 1]`" in action_docs
    assert "np.array([-5,1])" not in action_docs
    assert "`(obs, info)`" in action_docs
    assert "- terminated:" in action_docs
    assert "- truncated:" in action_docs
    assert "- done:" not in action_docs
