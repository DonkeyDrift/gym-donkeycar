"""
file: ppo_train.py
author: Tawn Kramer
date: 13 October 2018
notes: ppo2 test from stable-baselines here:
https://github.com/hill-a/stable-baselines
"""

import argparse
import uuid

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback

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
    "donkey-mountain-track-v0",
]


def build_parser():
    parser = argparse.ArgumentParser(description="ppo_train")
    parser.add_argument(
        "--sim",
        type=str,
        default="sim_path",
        help="path to unity simulator. maybe be left at manual if you would like to start the sim on your own.",
    )
    parser.add_argument("--port", type=int, default=9091, help="port to use for tcp")
    parser.add_argument("--test", action="store_true", help="load the trained model and play")
    parser.add_argument("--multi", action="store_true", help="start multiple sims at once (not supported)")
    parser.add_argument(
        "--env_name", type=str, default="donkey-warehouse-v0", help="name of donkey sim environment", choices=ENV_LIST
    )
    parser.add_argument("--timesteps", type=int, default=10000, help="number of timesteps to train for (default: 10000)")
    parser.add_argument("--load", type=str, default=None, help="path to pretrained model to load and continue training")
    return parser


def parse_args(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.multi:
        parser.error("--multi is not supported; run one simulator environment per process")
    return args


def make_conf(args):
    return {
        "exe_path": args.sim,
        "host": "127.0.0.1",
        "port": args.port,
        "body_style": "donkey",
        "body_rgb": (128, 128, 128),
        "car_name": "me",
        "font_size": 100,
        "racer_name": "PPO",
        "country": "USA",
        "bio": "Learning to drive w PPO RL",
        "guid": str(uuid.uuid4()),
        "max_cte": 10,
    }


def run(args):
    env = gym.make(args.env_name, conf=make_conf(args), render_mode="human" if args.test else None)
    try:
        if args.test:
            # Make an environment test our trained policy
            model = PPO.load("ppo_donkey")

            obs, _info = env.reset()
            for _ in range(1000):
                action, _states = model.predict(obs, deterministic=True)
                obs, _reward, terminated, truncated, _info = env.step(action)
                env.render()
                if terminated or truncated:
                    obs, _info = env.reset()

            print("done testing")

        else:
            # create or load model
            if args.load:
                print(f"Loading pretrained model from {args.load}")
                model = PPO.load(args.load, env=env)
                print("Continuing training from pretrained model...")
            else:
                print("Creating new model from scratch...")
                model = PPO("CnnPolicy", env, verbose=1)

            # set up checkpoint callback to save model every 5000 steps
            checkpoint_callback = CheckpointCallback(
                save_freq=5000,
                save_path="./checkpoints/",
                name_prefix="ppo_donkey",
                save_replay_buffer=False,
                save_vecnormalize=False,
            )

            # set up model in learning mode with goal number of timesteps to complete
            print(f"Training for {args.timesteps} timesteps...")
            print("Model will be saved every 5000 steps to ./checkpoints/")
            model.learn(total_timesteps=args.timesteps, callback=checkpoint_callback)

            obs, _info = env.reset()

            for _ in range(1000):
                action, _states = model.predict(obs, deterministic=True)

                obs, _reward, terminated, truncated, _info = env.step(action)

                try:
                    env.render()
                except Exception as e:
                    print(e)
                    print("failure in render, continuing...")

                if terminated or truncated:
                    obs, _info = env.reset()

            # Save the agent
            model.save("ppo_donkey")
            print("done training, model saved as ppo_donkey.zip")
    finally:
        env.close()


def main(argv=None):
    run(parse_args(argv))


if __name__ == "__main__":
    main()
