"""Focused regression tests for the supervised-learning examples."""

import importlib.util
import json
import shlex
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
SUPERVISED = ROOT / "examples" / "supervised_learning"


def load_example(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def install_stubs(monkeypatch, stubs):
    for name, module in stubs.items():
        monkeypatch.setitem(sys.modules, name, module)


@pytest.fixture
def evaluate(monkeypatch):
    conf = types.ModuleType("conf")
    conf.throttle_out_scale = 1.0

    tensorflow = types.ModuleType("tensorflow")
    tensorflow.__path__ = []
    keras = types.ModuleType("tensorflow.keras")
    keras.__path__ = []
    keras_models = types.ModuleType("tensorflow.keras.models")
    keras_models.load_model = lambda *args, **kwargs: None
    tensorflow.keras = keras
    keras.models = keras_models

    donkeycar = types.ModuleType("donkeycar")
    donkeycar.__path__ = []
    donkeycar_utils = types.ModuleType("donkeycar.utils")

    def unexpected_unbin(*args, **kwargs):
        raise AssertionError("continuous outputs must not use categorical unbinning")

    donkeycar_utils.linear_unbin = unexpected_unbin
    donkeycar.utils = donkeycar_utils

    gym_donkeycar = types.ModuleType("gym_donkeycar")
    gym_donkeycar.__path__ = []
    core = types.ModuleType("gym_donkeycar.core")
    core.__path__ = []
    fps = types.ModuleType("gym_donkeycar.core.fps")
    fps.FPSTimer = type("FPSTimer", (), {"reset": lambda self: None, "on_frame": lambda self: None})
    message = types.ModuleType("gym_donkeycar.core.message")
    message.IMesgHandler = type("IMesgHandler", (), {})
    sim_client = types.ModuleType("gym_donkeycar.core.sim_client")
    sim_client.SimClient = type("SimClient", (), {})

    install_stubs(
        monkeypatch,
        {
            "conf": conf,
            "tensorflow": tensorflow,
            "tensorflow.keras": keras,
            "tensorflow.keras.models": keras_models,
            "donkeycar": donkeycar,
            "donkeycar.utils": donkeycar_utils,
            "gym_donkeycar": gym_donkeycar,
            "gym_donkeycar.core": core,
            "gym_donkeycar.core.fps": fps,
            "gym_donkeycar.core.message": message,
            "gym_donkeycar.core.sim_client": sim_client,
        },
    )
    return load_example(SUPERVISED / "evaluate.py", "supervised_evaluate")


@pytest.fixture
def train(monkeypatch):
    conf = types.ModuleType("conf")
    conf.num_outputs = 2
    conf.training_patience = 6
    conf.training_batch_size = 128
    conf.training_default_epochs = 100
    conf.throttle_out_scale = 1.0

    models = types.ModuleType("models")
    models.get_nvidia_model = lambda num_outputs: None

    class Callback:
        def __init__(self, *args, **kwargs):
            pass

    tensorflow = types.ModuleType("tensorflow")
    tensorflow.keras = SimpleNamespace(callbacks=SimpleNamespace(EarlyStopping=Callback, ModelCheckpoint=Callback))

    install_stubs(
        monkeypatch,
        {
            "conf": conf,
            "models": models,
            "tensorflow": tensorflow,
            "matplotlib": None,
        },
    )
    return load_example(SUPERVISED / "train.py", "supervised_train")


def test_parse_outputs_accepts_continuous_two_output_tensor(evaluate):
    handler = evaluate.DonkeySimMsgHandler(None, 0.0)
    parsed = []
    handler.on_parsed_outputs = parsed.append

    handler.parse_outputs([np.array([[0.25, 0.4]], dtype=np.float64)])

    assert parsed == [[0.25, 0.4]]


def test_parse_outputs_accepts_single_continuous_steering_output(evaluate):
    handler = evaluate.DonkeySimMsgHandler(None, 0.0)
    parsed = []
    handler.on_parsed_outputs = parsed.append

    handler.parse_outputs([np.array([[0.375]], dtype=np.float64)])

    assert parsed == [[0.375]]


def test_parse_outputs_preserves_categorical_layout(evaluate, monkeypatch):
    calls = []

    def fake_unbin(output, **kwargs):
        calls.append((output, kwargs))
        return (-0.5, 0.25)[len(calls) - 1]

    monkeypatch.setattr(evaluate, "linear_unbin", fake_unbin)
    steering = np.zeros((1, 15))
    steering[0, 3] = 1.0
    throttle = np.zeros((1, 15))
    throttle[0, 7] = 1.0
    handler = evaluate.DonkeySimMsgHandler(None, 0.0)
    parsed = []
    handler.on_parsed_outputs = parsed.append

    handler.parse_outputs([steering, throttle])

    assert parsed == [[-0.5, 0.25]]
    assert calls[0][0] is steering
    assert calls[0][1] == {}
    assert calls[1][0] is throttle
    assert calls[1][1] == {"N": 15, "offset": 0.0, "R": 0.5}


def test_train_uses_keras3_fit_with_generator_arguments(train, monkeypatch):
    class FakeModel:
        def __init__(self):
            self.calls = []

        def fit(self, generator, **kwargs):
            self.calls.append((generator, kwargs))
            return SimpleNamespace(history={})

    model = FakeModel()
    train_generator = object()
    validation_generator = object()
    monkeypatch.setattr(train.models, "get_nvidia_model", lambda num_outputs: model)
    monkeypatch.setattr(
        train,
        "make_generators",
        lambda *args, **kwargs: (train_generator, validation_generator, 256, 128),
    )
    monkeypatch.setattr(train, "do_plot", False)

    train.go("model.h5", epochs=3, inputs="./log/*.jpg")

    assert len(model.calls) == 1
    generator, kwargs = model.calls[0]
    assert generator is train_generator
    assert kwargs["steps_per_epoch"] == 2
    assert kwargs["validation_data"] is validation_generator
    assert kwargs["validation_steps"] == 1
    assert kwargs["epochs"] == 3
    assert kwargs["verbose"] == 1
    assert len(kwargs["callbacks"]) == 2


def test_train_uses_one_step_for_subbatch_datasets(train, monkeypatch):
    class FakeModel:
        def __init__(self):
            self.calls = []

        def fit(self, generator, **kwargs):
            self.calls.append(kwargs)
            return SimpleNamespace(history={})

    model = FakeModel()
    monkeypatch.setattr(train.models, "get_nvidia_model", lambda num_outputs: model)
    monkeypatch.setattr(train, "make_generators", lambda *args, **kwargs: (object(), object(), 3, 2))
    monkeypatch.setattr(train, "do_plot", False)

    train.go("model.h5", epochs=1, inputs="./log/*.jpg")

    assert model.calls[0]["steps_per_epoch"] == 1
    assert model.calls[0]["validation_steps"] == 1


def test_train_rejects_empty_validation_split_before_fit(train, monkeypatch):
    class FakeModel:
        def fit(self, generator, **kwargs):
            raise AssertionError("fit must not run without validation samples")

    monkeypatch.setattr(train.models, "get_nvidia_model", lambda num_outputs: FakeModel())
    monkeypatch.setattr(train, "make_generators", lambda *args, **kwargs: (object(), object(), 3, 0))

    with pytest.raises(ValueError, match="no validation data"):
        train.go("model.h5", epochs=1, inputs="./log/*.jpg")


def test_generator_skips_bad_records_retries_them_and_keeps_batch_shapes(train, monkeypatch, tmp_path):
    def write_image(frame, shape=(4, 5, 3)):
        path = tmp_path / f"{frame}_camera.jpg"
        Image.fromarray(np.full(shape, frame, dtype=np.uint8)).save(path)
        return str(path)

    def write_record(frame, steering, throttle):
        (tmp_path / f"record_{frame}.json").write_text(json.dumps({"user/angle": steering, "user/throttle": throttle}))

    first = write_image(0)
    missing = write_image(1)
    write_record(0, 0.25, 0.2)
    malformed = write_image(3)
    (tmp_path / "record_3.json").write_text("{not json")
    second = write_image(2)
    write_record(2, -0.5, 0.4)
    incompatible = write_image(4, shape=(2, 2, 3))
    write_record(4, 0.9, 0.8)

    samples = [first, missing, malformed, second, incompatible]
    monkeypatch.setattr(train, "shuffle", lambda values: list(values))
    batches = train.generator(samples.copy(), batch_size=3)

    X_train, y_train = next(batches)
    assert X_train.shape == (2, 4, 5, 3)
    assert y_train.shape == (2, 2)
    assert set(y_train[:, 0]) == {0.25, -0.5}

    write_record(1, 0.75, 0.3)
    X_train, y_train = next(batches)
    assert X_train.shape == (3, 4, 5, 3)
    assert y_train.shape == (3, 2)
    assert 0.75 in y_train[:, 0]


def test_generator_keeps_reference_shape_across_single_item_batches(train, monkeypatch, tmp_path):
    samples = []
    for frame, shape, steering in (
        (0, (4, 5, 3), 0.25),
        (1, (2, 2, 3), 0.9),
        (2, (4, 5, 3), -0.5),
        (3, (3, 3, 3), 0.8),
        (4, (4, 5, 3), 0.75),
    ):
        image_path = tmp_path / f"{frame}_camera.jpg"
        Image.fromarray(np.full(shape, frame, dtype=np.uint8)).save(image_path)
        (tmp_path / f"record_{frame}.json").write_text(json.dumps({"user/angle": steering, "user/throttle": 0.2}))
        samples.append(str(image_path))

    monkeypatch.setattr(train, "shuffle", lambda values: list(values))
    batches = train.generator(samples, batch_size=1)

    for expected_steering in (0.25, -0.5, 0.75):
        images, controls = next(batches)
        assert images.shape == (1, 4, 5, 3)
        assert controls.shape == (1, 2)
        assert controls[0, 0] == expected_steering


def test_generator_raises_instead_of_spinning_when_all_records_are_bad(train, tmp_path):
    missing = str(tmp_path / "1_camera.jpg")
    malformed = str(tmp_path / "2_camera.jpg")
    Image.fromarray(np.zeros((4, 5, 3), dtype=np.uint8)).save(malformed)
    (tmp_path / "record_2.json").write_text("{}")

    batches = train.generator([missing, malformed], batch_size=2)

    with pytest.raises(ValueError, match="no valid samples"):
        next(batches)


def test_documented_inputs_glob_stays_one_argument(train):
    readme = (SUPERVISED / "README.md").read_text()
    command = next(line for line in readme.splitlines() if line.startswith("python train.py"))

    args = train.build_parser().parse_args(shlex.split(command)[2:])

    assert args.inputs == "./log/*.jpg"
    assert args.model == "./models/mymodel.h5"


def test_supervised_readme_documents_optional_prerequisites():
    readme = (SUPERVISED / "README.md").read_text()

    assert "python -m pip install tensorflow donkeycar" in readme
    assert "python -m pip install imageio" in readme
    assert "ModuleNotFoundError" in readme


def test_gif_creator_streams_every_fourth_frame_and_closes_once(evaluate, monkeypatch):
    class FakeWriter:
        def __init__(self):
            self.frames = []
            self.close_calls = 0

        def append_data(self, image):
            self.frames.append(image)

        def close(self):
            self.close_calls += 1

    writer = FakeWriter()
    imageio = types.ModuleType("imageio")
    imageio.get_writer = lambda filename, **kwargs: writer
    monkeypatch.setitem(sys.modules, "imageio", imageio)
    creator = evaluate.GifCreator("evaluation.gif")

    for value in range(10):
        creator.add_image(np.full((2, 2, 3), value, dtype=np.uint8))

    assert [int(frame[0, 0, 0]) for frame in writer.frames] == [3, 7]
    assert not hasattr(creator, "images")
    creator.close()
    creator.close()
    assert writer.close_calls == 1


def test_gif_creator_reports_missing_imageio_install_command(evaluate, monkeypatch):
    monkeypatch.setitem(sys.modules, "imageio", None)

    with pytest.raises(RuntimeError, match="python -m pip install imageio"):
        evaluate.GifCreator("evaluation.gif")


def test_evaluate_go_closes_client_and_gif_writer_on_error(evaluate, monkeypatch):
    writer = SimpleNamespace(close_calls=0)

    def close_writer():
        writer.close_calls += 1

    writer.close = close_writer
    imageio = types.ModuleType("imageio")
    imageio.get_writer = lambda *args, **kwargs: writer
    monkeypatch.setitem(sys.modules, "imageio", imageio)

    created_clients = []

    class FailingClient:
        def __init__(self, address, handler):
            self.closed = False
            created_clients.append(self)

        def is_connected(self):
            raise RuntimeError("connection loop failed")

        def close(self):
            self.closed = True

    model = SimpleNamespace(compile=lambda *args, **kwargs: None)
    monkeypatch.setattr(evaluate, "load_model", lambda *args, **kwargs: model)
    monkeypatch.setattr(evaluate, "SimClient", FailingClient)

    with pytest.raises(RuntimeError, match="connection loop failed"):
        evaluate.go("model.h5", ("127.0.0.1", 9091), 0.0, "evaluation.gif")

    assert created_clients[0].closed is True
    assert writer.close_calls == 1
