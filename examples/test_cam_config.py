"""Test the gym's code for configuring the DonkeyCar's camera settings."""

import argparse
import uuid

import gymnasium as gym
import numpy as np

import gym_donkeycar  # noqa: F401

ENV_LIST = [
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


def build_parser():
    parser = argparse.ArgumentParser(description="gym_test")
    parser.add_argument(
        "--sim",
        type=str,
        default="sim_path",
        help="path to unity simulator. maybe be left at default if you would like to start the sim on your own.",
    )
    parser.add_argument("--port", type=int, default=9091, help="port to use for websockets")
    parser.add_argument(
        "--env_name", type=str, default="donkey-warehouse-v0", help="name of donkey sim environment", choices=ENV_LIST
    )
    return parser


def run(env_name, sim, port):
    # SET UP ENVIRONMENT
    cam = (256, 256, 3)

    conf = {
        "exe_path": sim,
        "host": "127.0.0.1",
        "port": port,
        "body_style": "donkey",
        "body_rgb": (128, 128, 128),
        "car_name": "me",
        "font_size": 100,
        "racer_name": "test",
        "country": "USA",
        "bio": "I am test client",
        "guid": str(uuid.uuid4()),
        "cam_resolution": cam,
        "img_w": cam[0],
        "img_h": cam[1],
        "img_d": cam[2],
    }

    env = gym.make(env_name, conf=conf)
    try:
        print("Env cam size: {}".format(env.unwrapped.viewer.get_sensor_size()))

        speed = 0.5
        steer = 0.0

        # PLAY
        obv, info = env.reset()
        for t in range(100):
            action = np.array([steer, speed])  # drive straight with small speed
            try:
                obv, _reward, terminated, truncated, info = env.step(action)
            except Exception as ex:
                print("Exception: {}".format(ex))
                raise

            if obv.shape != cam:
                print("Invalid Image size: {}".format(obv.shape))
            elif t == 10:
                print("Actual camera size: {}".format(obv.shape))

            done = terminated or truncated
            # info["hit"] is a string: "none" normally, or the hit object's name.
            if done or info["hit"] != "none":
                obv, info = env.reset()
                print("Exiting d/h: {}/{}".format(done, info["hit"]))
                break
    finally:
        env.close()


def main(argv=None):
    args = build_parser().parse_args(argv)
    run(args.env_name, args.sim, args.port)


if __name__ == "__main__":
    main()
