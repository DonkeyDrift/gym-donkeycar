"""
file: donkey_env.py
author: Tawn Kramer
date: 2018-08-31
"""

import logging
import os
import threading
import time
from numbers import Integral
from typing import Any, Callable, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from gym_donkeycar.envs.donkey_proc import DonkeyUnityProcess
from gym_donkeycar.envs.donkey_sim import DonkeyUnitySimContoller

logger = logging.getLogger(__name__)


def supply_defaults(conf: Dict[str, Any]) -> None:
    """
    Update the config dictonnary
    with defaults when values are missing.

    :param conf: The user defined config dict,
        passed to the environment constructor.
    """
    defaults = [
        ("start_delay", 5.0),
        ("max_cte", 8.0),
        ("frame_skip", 1),
        ("cam_resolution", (120, 160, 3)),
        ("log_level", logging.INFO),
        ("steer_limit", 1.0),
        ("throttle_min", 0.0),
        ("throttle_max", 1.0),
        # RL 协议扩展(sdsandbox P0-P2)
        ("sync_mode", False),
        ("sync_time_step", 0.05),
        ("state_obs", False),
        ("spawn_cfg", None),
        ("done_on_flip", True),
        ("done_on_stuck", True),
        ("stuck_time_thresh", 2.5),
        ("sim_args", None),
        # managed simulator updates (directory managed by the donkey-sim-update CLI)
        ("sim_update_mode", "off"),
        ("sim_update_repo", "DonkeyDrift/gym-donkeycar"),
        ("sim_update_root", os.path.expanduser("~/.donkeycar/simulators")),
        ("sim_update_cache_hours", 24),
        ("sim_update_keep_versions", 2),
    ]

    if "exe_path" not in conf:
        conf["exe_path"] = os.environ.get("DONKEY_SIM_PATH", "remote")

    if "host" not in conf:
        conf["host"] = os.environ.get("DONKEY_SIM_HOST", "localhost")

    if "port" not in conf:
        conf["port"] = int(os.environ.get("DONKEY_SIM_PORT", "9091"))

    if "headless" not in conf:
        conf["headless"] = os.environ.get("DONKEY_SIM_HEADLESS", "0") == "1"

    for key, val in defaults:
        if key not in conf:
            conf[key] = val
            print(f"Setting default: {key} {val}")


class DonkeyEnv(gym.Env):
    """
    Gymnasium Environment for Donkey

    :param level: name of the level to load
    :param conf: configuration dictionary
    :param render_mode: mode for rendering ("human" or "rgb_array")
    """

    metadata = {"render_modes": ["human", "rgb_array"]}

    ACTION_NAMES: List[str] = ["steer", "throttle"]
    VAL_PER_PIXEL: int = 255

    def __init__(self, level: str, conf: Optional[Dict[str, Any]] = None, render_mode: Optional[str] = None):
        print("starting DonkeyGym env")
        self.viewer = None
        self.proc = None
        self.updater = None
        self.update_thread = None
        self.update_staged = False

        # Validate render_mode
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"Invalid render_mode '{render_mode}'. Supported modes: {self.metadata['render_modes']}")
        self.render_mode = render_mode

        if conf is None:
            conf = {}

        conf["level"] = level

        # ensure defaults are supplied if missing.
        supply_defaults(conf)

        frame_skip = conf["frame_skip"]
        if isinstance(frame_skip, bool) or not isinstance(frame_skip, Integral) or frame_skip <= 0:
            raise ValueError("frame_skip must be a positive integer")
        if conf["state_obs"] and render_mode == "rgb_array":
            raise ValueError("state_obs=True cannot be combined with render_mode='rgb_array'")

        # set logging level
        logging.basicConfig(level=conf["log_level"])

        logger.debug("DEBUG ON")
        logger.debug(conf)

        try:
            # start Unity simulation subprocess
            self.proc = None
            if "exe_path" in conf:
                exe_path = conf["exe_path"]
                if exe_path == "managed":
                    exe_path = self._prepare_managed_simulator(conf)
                    self._start_update_thread(conf)
                self.proc = DonkeyUnityProcess()
                # the unity sim server will bind to the host ip given
                self.proc.start(
                    exe_path,
                    host="0.0.0.0",
                    port=conf["port"],
                    headless=conf["headless"],
                    extra_args=conf.get("sim_args"),
                    keep_graphics=conf.get("headless_keep_gfx", False),
                )

                # wait for simulator to startup and begin listening
                time.sleep(conf["start_delay"])
                child = self.proc.proc1
                if child is not None and not self.proc.is_running:
                    raise RuntimeError(f"Donkey simulator exited during startup with code {child.returncode}")

            # start simulation com
            self.viewer = DonkeyUnitySimContoller(conf=conf)

            # Note: for some RL algorithms, it would be better to normalize the action space to [-1, 1]
            # and then rescale to proper limtis
            # steering and throttle
            self.action_space = spaces.Box(
                low=np.array([-float(conf["steer_limit"]), float(conf["throttle_min"])]),
                high=np.array([float(conf["steer_limit"]), float(conf["throttle_max"])]),
                dtype=np.float32,
            )

            # Camera configuration is exchanged during the load handshake;
            # wait before declaring the observation space so per-axis camera
            # overrides are reflected in both the handler and the Gym Box.
            self.viewer.wait_until_loaded()

            # camera sensor data / state vector (RL state_obs 模式)
            if conf["state_obs"]:
                self.observation_space = spaces.Box(
                    low=np.float32(-np.inf), high=np.float32(np.inf), shape=self.viewer.get_obs_size(), dtype=np.float32
                )
            else:
                self.observation_space = spaces.Box(0, self.VAL_PER_PIXEL, self.viewer.get_sensor_size(), dtype=np.uint8)

            # Initialize numpy random generator
            self.np_random = np.random.default_rng()

            # Frame Skipping
            self.frame_skip = frame_skip
        except Exception:
            # A retained exception traceback keeps this partially initialized
            # instance alive, so cleanup must happen now rather than in __del__.
            self.close()
            raise

    def _prepare_managed_simulator(self, conf: Dict[str, Any]) -> str:
        """
        Resolve the executable of a simulator managed by the updater
        (exe_path == "managed").

        Applies any staged update left over from a previous session first,
        then resolves the installed executable. Never downloads implicitly:
        if nothing is installed, raises RuntimeError pointing at the
        donkey-sim-update CLI.
        """
        mode = conf["sim_update_mode"]
        if mode not in ("off", "check", "auto"):
            raise ValueError(f"Invalid sim_update_mode '{mode}'; expected one of 'off', 'check', 'auto'")

        # Lazy import: core.simulator_updater may land in parallel with this
        # integration, and normal/remote exe paths must not require it.
        from gym_donkeycar.core.simulator_updater import SimulatorUpdater, resolve_managed_executable

        self.updater = SimulatorUpdater(
            repo=conf["sim_update_repo"],
            root=conf["sim_update_root"],
            cache_seconds=float(conf["sim_update_cache_hours"]) * 3600.0,
            prerelease=True,
        )
        self.update_cache_hours = conf["sim_update_cache_hours"]
        self.update_keep_versions = conf["sim_update_keep_versions"]

        # apply a staged update left over from the previous session first;
        # a broken staged payload must not prevent the simulator from starting
        if self.updater.staged_path.exists():
            self._apply_staged_and_clean()

        exe_path = resolve_managed_executable(root=conf["sim_update_root"])
        if exe_path is None:
            raise RuntimeError(
                f"No managed Donkey simulator installed under '{conf['sim_update_root']}'. "
                "Run `donkey-sim-update update` to download and install it."
            )
        return exe_path

    def _apply_staged_and_clean(self) -> None:
        """Apply a staged update and prune old versions; never raises."""
        try:
            self.updater.apply_staged_update()
        except Exception:
            logger.warning("failed to apply staged simulator update", exc_info=True)
            return
        try:
            self.updater.clean(keep_versions=self.update_keep_versions)
        except Exception:
            logger.warning("failed to clean up old simulator versions", exc_info=True)

    def _start_update_thread(self, conf: Dict[str, Any]) -> None:
        """Start the background check/stage worker for managed simulators."""
        mode = conf["sim_update_mode"]
        if mode == "check":
            self.update_thread = threading.Thread(
                target=self._check_update_worker, name="donkey-sim-update-check", daemon=True
            )
        elif mode == "auto":
            self.update_thread = threading.Thread(
                target=self._stage_update_worker, name="donkey-sim-update-stage", daemon=True
            )
        else:
            return
        self.update_thread.start()

    def _check_update_worker(self) -> None:
        try:
            result = self.updater.check_for_update(force=self.update_cache_hours <= 0)
        except Exception:
            logger.warning("failed to check for simulator updates", exc_info=True)
            return
        latest = getattr(result, "latest", None)
        if getattr(result, "update_available", False) and latest is not None:
            logger.warning(
                "A newer Donkey simulator release is available: %s. " "Run `donkey-sim-update update` to install it.",
                getattr(latest, "tag", latest),
            )

    def _stage_update_worker(self) -> None:
        try:
            result = self.updater.check_for_update(force=self.update_cache_hours <= 0)
            if not getattr(result, "update_available", False):
                return
            self.update_staged = bool(self.updater.stage_update(release=getattr(result, "latest", None)))
        except Exception:
            logger.warning("background simulator update staging failed", exc_info=True)
            self.update_staged = False

    def _finish_background_update(self) -> None:
        """Apply a background-staged update if the worker already finished."""
        # getattr 兜底:__init__ 半途失败的对象会被 __del__ 走到这,属性可能缺。
        thread = getattr(self, "update_thread", None)
        updater = getattr(self, "updater", None)
        if thread is None or updater is None:
            return
        if thread.is_alive():
            # give a just-finished staging a moment to complete, but never
            # block shutdown on a slow download
            thread.join(timeout=0.5)
        if not thread.is_alive() and getattr(self, "update_staged", False):
            self._apply_staged_and_clean()
            self.update_staged = False

    def __del__(self) -> None:
        self.close()

    def close(self) -> None:
        # 每步清理独立兜底:viewer.quit()(断开 socket)失败绝不能阻断
        # proc.quit()(杀模拟器进程),否则连接异常时模拟器进程泄漏。
        # close 必须幂等且对半初始化对象安全——__del__ 会调用它。
        viewer = getattr(self, "viewer", None)
        if viewer is not None:
            try:
                viewer.quit()
            except Exception:
                logger.warning("failed to disconnect the simulator client", exc_info=True)
        proc = getattr(self, "proc", None)
        if proc is not None:
            try:
                proc.quit()
            except Exception:
                logger.warning("failed to quit the simulator process", exc_info=True)
        try:
            self._finish_background_update()
        except Exception:
            logger.warning("failed to finish background simulator update", exc_info=True)
        self.viewer = None
        self.proc = None

    def set_reward_fn(self, reward_fn: Callable) -> None:
        self.viewer.set_reward_fn(reward_fn)

    def set_episode_over_fn(self, ep_over_fn: Callable) -> None:
        self.viewer.set_episode_over_fn(ep_over_fn)

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        for _ in range(self.frame_skip):
            self.viewer.take_action(action)
            observation, reward, done, info = self.viewer.observe()
            if done:
                break
        # Gymnasium step returns (observation, reward, terminated, truncated, info)
        # 'done' from the simulator represents termination (collision, out of bounds)
        # truncated is always False as this env doesn't implement time-based truncation
        return observation, reward, done, False, info

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Reset the environment to initial state.

        :param seed: Optional seed for random number generator
        :param options: Optional dict for additional reset options (not currently used)
        :return: Tuple of (observation, info)
        """
        # Handle seeding
        if seed is not None:
            self.np_random = np.random.default_rng(seed)

        # In synchronous mode every control advances physics, so handbrake
        # controls would add unwanted steps around the reset acknowledgement.
        sync_mode = self.viewer.handler.sync_mode
        if not sync_mode:
            self.viewer.handler.send_control(0, 0, 1.0)
            time.sleep(0.1)
        self.viewer.reset(seed=seed)
        if not sync_mode:
            self.viewer.handler.send_control(0, 0, 1.0)
            time.sleep(0.1)
        observation, reward, done, info = self.viewer.observe()
        # Gymnasium reset returns (observation, info)
        return observation, info

    def render(self) -> Optional[np.ndarray]:
        return self.viewer.render(self.render_mode)

    def is_game_over(self) -> bool:
        return self.viewer.is_game_over()


# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~ #

# 场景子类统一写法:显式收 conf/render_mode,关卡名覆写进 kwargs 再前传。
# 两个坑都别踩——
# 1) super().__init__(level="...", *args, **kwargs):DonkeyEnv 的第一个形参
#    就是 level,任何位置实参都先绑到它,再与关键字 level 冲突(位置传 conf
#    即 TypeError);
# 2) super().__init__(level="...", **kwargs):调用方显式传 level 时与关键字
#    硬编码撞车(重复关键字)。
# 先 kwargs["level"]=... 覆写(子类语义=关卡固定),再只传 conf/render_mode。


class GeneratedRoadsEnv(DonkeyEnv):
    def __init__(self, conf=None, render_mode=None, **kwargs):
        kwargs["level"] = "generated_road"
        super().__init__(conf=conf, render_mode=render_mode, **kwargs)


class WarehouseEnv(DonkeyEnv):
    def __init__(self, conf=None, render_mode=None, **kwargs):
        kwargs["level"] = "warehouse"
        super().__init__(conf=conf, render_mode=render_mode, **kwargs)


class AvcSparkfunEnv(DonkeyEnv):
    def __init__(self, conf=None, render_mode=None, **kwargs):
        kwargs["level"] = "sparkfun_avc"
        super().__init__(conf=conf, render_mode=render_mode, **kwargs)


class GeneratedTrackEnv(DonkeyEnv):
    def __init__(self, conf=None, render_mode=None, **kwargs):
        kwargs["level"] = "generated_track"
        super().__init__(conf=conf, render_mode=render_mode, **kwargs)


class MountainTrackEnv(DonkeyEnv):
    def __init__(self, conf=None, render_mode=None, **kwargs):
        kwargs["level"] = "mountain_track"
        super().__init__(conf=conf, render_mode=render_mode, **kwargs)


class RoboRacingLeagueTrackEnv(DonkeyEnv):
    def __init__(self, conf=None, render_mode=None, **kwargs):
        kwargs["level"] = "roboracingleague_1"
        super().__init__(conf=conf, render_mode=render_mode, **kwargs)


class WaveshareEnv(DonkeyEnv):
    def __init__(self, conf=None, render_mode=None, **kwargs):
        kwargs["level"] = "waveshare"
        super().__init__(conf=conf, render_mode=render_mode, **kwargs)


class MiniMonacoEnv(DonkeyEnv):
    def __init__(self, conf=None, render_mode=None, **kwargs):
        kwargs["level"] = "mini_monaco"
        super().__init__(conf=conf, render_mode=render_mode, **kwargs)


class WarrenTrackEnv(DonkeyEnv):
    def __init__(self, conf=None, render_mode=None, **kwargs):
        kwargs["level"] = "warren"
        super().__init__(conf=conf, render_mode=render_mode, **kwargs)


class ThunderhillTrackEnv(DonkeyEnv):
    def __init__(self, conf=None, render_mode=None, **kwargs):
        kwargs["level"] = "thunderhill"
        super().__init__(conf=conf, render_mode=render_mode, **kwargs)


class CircuitLaunchEnv(DonkeyEnv):
    def __init__(self, conf=None, render_mode=None, **kwargs):
        kwargs["level"] = "circuit_launch"
        super().__init__(conf=conf, render_mode=render_mode, **kwargs)
