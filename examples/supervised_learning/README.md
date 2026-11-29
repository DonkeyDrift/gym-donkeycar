# Supervised Learning

## Train the donkey by example.

* Download the simulator
* Validate your setup
* Drive in the simulator
* Save data to a log
* Train a model
* Evaluate the model with the simulator

### Prerequisites

The base `gym-donkeycar` install does not include the optional TensorFlow or
Donkeycar packages used by these training and evaluation scripts. From this
directory, install them into the same Python environment you use for the
examples:

```shell
python -m pip install tensorflow donkeycar
```

GIF output is optional. Install `imageio` only if you plan to use `--gif`:

```shell
python -m pip install imageio
```

If `train.py` or `evaluate.py` reports `ModuleNotFoundError` for `tensorflow` or
`donkeycar`, install the prerequisites above before retrying. A missing
`imageio` error means the optional GIF command is required.

### Download the simulator

Download a [simulator binary](https://github.com/tawnkramer/gym-donkeycar/releases) for your platform.

Extract the zip file. Double click on the executable.

### Validate your setup

You may wish to try the sample model to validate your setup.

```shell
python evaluate.py --model="models/example_model.h5"
```

To also save an animated GIF of the evaluation:

```shell
python evaluate.py --model="models/example_model.h5" --gif="evaluation.gif"
```

Start the "Generated Track" environment. Click the "NN Control over Network" button.

### Drive in the simulator

Now you can try training your own model from your own data.

In the simulator, press "Exit" to go the Menu screen.

### Save data to a log

Click the "log dir" button and specify a log dir to save data. You may choose the `gym-donkeycar/examples/supervised_learning/log` folder for example.

Select your preferred environment.

Click on "Auto Drive w Rec" or "Joystick/Keyboard w Rec". Record about 10K samples. View the lower left corner to see the log count.

Click "Stop" when done.

### Train a model

Quote the input glob so the shell passes it to `train.py` as one argument. An
unquoted glob can expand to several `--inputs` options, leaving only the last
image in the training set.

```shell
python train.py --inputs="./log/*.jpg" --model="./models/mymodel.h5"
```

For a log outside this directory, use the same quoted form, for example
`--inputs="/path/to/log/*.jpg"`.

### Evaluate the model

```shell
python evaluate.py --model="./models/mymodel.h5"
```

Start the simulator. Select the environment. Click "NN Control over Network". The simulator will connect to your evaluator python process and send images to it. The evaluator will send control data back to the simulator.
