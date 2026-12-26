"""
file: donkey_sim.py
author: Tawn Kramer
date: 2018-08-31
"""

import base64
import logging
import math
import os
import random
import threading
import time
import types
from collections.abc import Mapping
from io import BytesIO
from numbers import Integral, Real
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

try:
    import cv2
except ImportError:  # 无 opencv 的环境回退 PIL 解码
    cv2 = None

from gym_donkeycar.core.fps import FPSTimer
from gym_donkeycar.core.message import IMesgHandler
from gym_donkeycar.core.sim_client import SimClient


def _decode_jpeg_to_rgb(jpg_bytes: bytes) -> Optional[np.ndarray]:
    """JPEG bytes -> RGB ndarray, or None when the payload is not decodable.

    cv2 路径优先:解码期释放 GIL 且比 PIL 快——车端进程里采集线程要与 WebRTC
    编码、车辆主循环抢 GIL,PIL 慢路径会把遥测消费速率拖低,TCP 管道反压回
    模拟器发送线程,源帧率被钉在 ~52Hz(见 SDClient.connect 的大缓冲注释)。
    """
    try:
        if cv2 is not None:
            img = cv2.imdecode(np.frombuffer(jpg_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
            if img is not None:
                return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        with Image.open(BytesIO(jpg_bytes)) as image:
            # 模拟器可以按 img_enc 送 RGB/RGBA/灰度帧;observation_space 固定为
            # (H, W, 3) uint8,非 RGB 模式直接 np.asarray 会得到 4 通道或二维缓冲,
            # 喂进(env)后训练侧 shape 断言全炸。统一转 RGB。
            return np.asarray(image.convert("RGB"))
    except Exception:
        # Decode failures are bad telemetry, not dead sockets. The caller keeps
        # the last valid frame and can accept the next message on this connection.
        logger.warning("discarding corrupt simulator image", exc_info=True)
        return None


logger = logging.getLogger(__name__)


def validate_speed_conf(conf: Dict[str, Any]) -> None:
    speed_target = conf.get("speed_target")
    speed_targets = conf.get("speed_targets")
    if speed_target is not None and speed_targets is not None:
        raise ValueError("speed_target and speed_targets are mutually exclusive")
    if speed_target is not None and float(speed_target) <= 0.0:
        raise ValueError("speed_target must be > 0")
    if speed_targets is not None:
        if not isinstance(speed_targets, (list, tuple)) or len(speed_targets) == 0:
            raise ValueError("speed_targets must be a non-empty list")
        if any(float(v) <= 0.0 for v in speed_targets):
            raise ValueError("all speed_targets entries must be > 0")


# Math helpers added by CireNeikual (222464)
def euler_to_quat(e):
    cx = np.cos(e[0] * 0.5)
    sx = np.sin(e[0] * 0.5)
    cy = np.cos(e[1] * 0.5)
    sy = np.sin(e[1] * 0.5)
    cz = np.cos(e[2] * 0.5)
    sz = np.sin(e[2] * 0.5)

    x = sz * cx * cy - cz * sx * sy
    y = cz * sx * cy + sz * cx * sy
    z = cz * cx * sy - sz * sx * cy
    w = cz * cx * cy + sz * sx * sy

    return [x, y, z, w]


def cross(v0, v1):
    return [v0[1] * v1[2] - v0[2] * v1[1], v0[2] * v1[0] - v0[0] * v1[2], v0[0] * v1[1] - v0[1] * v1[0]]


def rotate_vec(q, v):
    uv = cross(q[0:3], v)
    uuv = cross(q[0:3], uv)

    scaleUv = 2.0 * q[3]

    uv[0] *= scaleUv
    uv[1] *= scaleUv
    uv[2] *= scaleUv

    uuv[0] *= 2.0
    uuv[1] *= 2.0
    uuv[2] *= 2.0

    return [v[0] + uv[0] + uuv[0], v[1] + uv[1] + uuv[1], v[2] + uv[2] + uuv[2]]


class DonkeyUnitySimContoller:
    def __init__(self, conf: Dict[str, Any]):
        validate_speed_conf(conf)
        logger.setLevel(conf["log_level"])

        self.conf = conf
        self.address = (conf["host"], conf["port"])

        self.handler = DonkeyUnitySimHandler(conf=conf)

        self.client = SimClient(self.address, self.handler)

    def set_car_config(
        self,
        body_style: str,
        body_rgb: Tuple[int, int, int],
        car_name: str,
        font_size: int,
    ) -> None:
        self.handler.send_car_config(body_style, body_rgb, car_name, font_size)

    def set_cam_config(self, **kwargs) -> None:
        self.handler.send_cam_config(**kwargs)

    def set_reward_fn(self, reward_fn: Callable) -> None:
        self.handler.set_reward_fn(reward_fn)

    def set_episode_over_fn(self, ep_over_fn: Callable) -> None:
        self.handler.set_episode_over_fn(ep_over_fn)

    def wait_until_loaded(self) -> None:
        strict_timeout = self.handler.raise_on_stale or "observe_timeout" in self.handler.conf
        timeout = self.handler.observe_timeout if strict_timeout else 15.0
        deadline = time.monotonic() + timeout
        try:
            while not (self.handler.loaded and self.handler._config_ready.is_set()):
                if not self.client.is_connected():
                    raise ConnectionError("simulator disconnected while loading")
                if time.monotonic() >= deadline:
                    if strict_timeout:
                        raise TimeoutError("simulator did not load before the timeout")
                    logger.warning("wait_until_loaded timed out; continuing with the connection open")
                    break
                time.sleep(0.01)
        except Exception:
            self.client.stop()
            raise
        logger.info("sim started!")

        # RL 同步步进:车加载完成后进同步模式(每条 control 推进一步并回一帧)
        if self.conf.get("sync_mode", False):
            msg = {
                "msg_type": "step_mode",
                "step_mode": "synchronous",
                "time_step": str(self.conf.get("sync_time_step", 0.05)),
            }
            self.handler.blocking_send(msg)
            logger.info("synchronous step mode enabled, time_step=%s", msg["time_step"])

    def reset(self, seed=None) -> None:
        self.handler.reset(seed=seed)

    def get_sensor_size(self) -> Tuple[int, int, int]:
        return self.handler.get_sensor_size()

    def get_obs_size(self):
        return self.handler.get_obs_size()

    def take_action(self, action: np.ndarray):
        self.handler.take_action(action)

    def observe(self) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        return self.handler.observe()

    def quit(self) -> None:
        # 同步模式 best-effort 退出:恢复模拟器全局物理后再断开,发不出去也无所谓
        if self.conf.get("sync_mode", False):
            try:
                self.handler.blocking_send({"msg_type": "step_mode", "step_mode": "asynchronous"})
            except Exception:
                logger.debug("failed to send async step_mode on quit", exc_info=True)
        self.client.stop()

    def exit_scene(self) -> None:
        self.handler.send_exit_scene()

    def render(self, mode: str):
        return self.handler.render(mode)

    def is_game_over(self) -> bool:
        return self.handler.is_game_over()

    def calc_reward(self, done: bool) -> float:
        return self.handler.calc_reward(done)


class DonkeyUnitySimHandler(IMesgHandler):
    OBS_VECTOR_SIZE = 8
    NUMERIC_TELEMETRY_FIELDS = (
        ("pos_x", "x"),
        ("pos_y", "y"),
        ("pos_z", "z"),
        ("speed", "speed"),
        ("gyro_x", "gyro_x"),
        ("gyro_y", "gyro_y"),
        ("gyro_z", "gyro_z"),
        ("accel_x", "accel_x"),
        ("accel_y", "accel_y"),
        ("accel_z", "accel_z"),
        ("vel_x", "vel_x"),
        ("vel_y", "vel_y"),
        ("vel_z", "vel_z"),
        ("roll", "roll"),
        ("pitch", "pitch"),
        ("yaw", "yaw"),
        ("cte", "cte"),
        ("collision_impulse", "collision_impulse"),
        ("stuck_time", "stuck_time"),
        ("lap", "lap"),
        ("frame_id", "frame_id"),
        ("activeNode", "active_node"),
        ("totalNodes", "total_nodes"),
    )

    def __init__(self, conf: Dict[str, Any]):
        self.conf = conf
        self.SceneToLoad = conf["level"]
        self.loaded = False
        # loaded 供手刹控制/外部检查在车到达时即置位;初始 send_config 在回调里
        # 异步继续执行,用独立事件让 wait_until_loaded 等到配置与尺寸就绪。
        self._config_ready = threading.Event()
        self.max_cte = conf["max_cte"]
        self.timer = FPSTimer()

        # RL 协议扩展配置(sdsandbox P0-P2,均有缺省,旧 conf 不受影响)
        self.sync_mode = conf.get("sync_mode", False)
        self.sync_time_step = conf.get("sync_time_step", 0.05)
        self.state_obs = conf.get("state_obs", False)
        self.spawn_cfg = conf.get("spawn_cfg", None)
        self._spawn_rng = random.Random()
        self.done_on_flip = conf.get("done_on_flip", True)
        # 训练专用:连接中断或等不到新遥测时抛异常(毒化可见),而非静默返回陈旧观测
        self.raise_on_stale = conf.get("raise_on_stale", False)
        # exit_scene 触发的断连允许一次性自动重连(场景切换会销毁 sim 端连接);
        # 重连窗口默认 15s,短于场景加载+端口重绑时间会放弃并保持断连状态。
        # exit_scene 恢复窗口:场景切换(menu↔track)会两次销毁连接,仅一次重连
        # 不够——恢复窗口内每次断连都重试,car_loaded 到达即结束窗口。
        self._scene_switch_recovering = False
        self._scene_switch_deadline = 0.0
        self._last_scene_switch_msg = 0.0
        self._reconnect_worker_lock = threading.Lock()
        self._reconnect_worker_active = False
        # 恢复窗口 180s:Windows runner 上 menu 场景加载 ~90s(2026-12-10 run 12
        # 实测),load_scene 到 menu→track 第二次断连之间无消息可重置窗口,
        # 30s 会在空档内过期。窗口仅作用于 exit_scene 恢复期,普通断连语义不变。
        self.scene_switch_reconnect_timeout = 180.0
        self.done_on_stuck = conf.get("done_on_stuck", True)
        self.stuck_time_thresh = conf.get("stuck_time_thresh", 2.5)
        # 单因子奖励修复(P3):非截断终止统一扣固定值。默认 0=关闭=旧行为,
        # 保护状态量轨道全部历史基线可复现(champion2 谱系在旧奖励下训出)。
        # TimeLimit 截断发生在 gym 包装层,到不了 calc_reward,故 done=True
        # 即环境终止(cte 越界/hit/翻车/卡死),无需在奖励内再分终止类型。
        self.crash_penalty = float(conf.get("crash_penalty", 0.0))
        # 奖励 v2(P3 杀停车漏洞):滑动窗内累计位移 < no_progress_dist 米即终止,
        # 与 crash_penalty 同罚(默认 0=关,保护历史基线;窗位用遥测 pos 位移累加,
        # 同步/异步通用,无需 dt)。
        self.no_progress_timeout = float(conf.get("no_progress_timeout", 0.0))
        self.no_progress_dist = float(conf.get("no_progress_dist", 1.0))
        self._np_window = []  # [(monotonic_time, 累计位移)]
        self._np_last_pos = None
        # INFLIGHT: 在飞指令入观测(8→12 维)。默认关,保护历史基线。
        # obs = [...8维状态, a_{k-1}.steer, a_{k-1}.thr, a_{k-2}.steer, a_{k-2}.thr]
        self.obs_inflight = bool(conf.get("obs_inflight", False))
        self._inflight = [np.zeros(2, dtype=np.float32), np.zeros(2, dtype=np.float32)]  # [prev, last]
        self.enable_brake = bool(conf.get("enable_brake", False))
        self._fixed_speed_target = conf.get("speed_target")
        self.speed_targets = ([float(v) for v in conf["speed_targets"]]
                              if conf.get("speed_targets") is not None else None)
        self.has_speed_target = self._fixed_speed_target is not None or self.speed_targets is not None
        self.speed_target = (float(self._fixed_speed_target) if self._fixed_speed_target is not None
                             else (self.speed_targets[0] if self.speed_targets else None))
        self._target_rng = np.random.default_rng()

        # sensor size - height, width, depth
        self.camera_img_size = conf["cam_resolution"]
        self.camera_img_size_b = self.camera_img_size
        # B 相机是否已经过 cam_config_b 配置:未配置时模拟器仍可能发送默认
        # 分辨率的 stray imageb,须忽略而非拒收整帧(camera_img_size_b 恒为
        # tuple,不能用 None 判断配置与否——2026-12-10 实测死分支)。
        self.camera_b_configured = False
        self.image_array = np.zeros(self.camera_img_size, dtype=np.uint8)
        self.image_array_b = None
        self.last_obs = self.image_array
        self.time_received = time.time()
        self.last_received = self.time_received
        self.last_telemetry_ts = 0.0
        self.observe_timeout = float(conf.get("observe_timeout", 5.0))
        if not math.isfinite(self.observe_timeout) or self.observe_timeout <= 0:
            raise ValueError("observe_timeout must be finite and greater than zero")
        self.hit = "none"
        self.cte = 0.0
        self.x = 0.0
        self.y = 0.0
        self.z = 0.0
        self.speed = 0.0
        self.forward_vel = 0.0
        self.missed_checkpoint = False
        self.dq = False
        self.over = False
        self.client = None
        self.fns = {
            "telemetry": self.on_telemetry,
            "scene_selection_ready": self.on_scene_selection_ready,
            "scene_names": self.on_recv_scene_names,
            "car_loaded": self.on_car_loaded,
            "cross_start": self.on_cross_start,
            "race_start": self.on_race_start,
            "race_stop": self.on_race_stop,
            "DQ": self.on_DQ,
            "ping": self.on_ping,
            "aborted": self.on_abort,
            "missed_checkpoint": self.on_missed_checkpoint,
            "need_car_config": self.on_need_car_config,
            "collision_with_starting_line": self.on_collision_with_starting_line,
        }
        self.gyro_x = 0.0
        self.gyro_y = 0.0
        self.gyro_z = 0.0
        self.accel_x = 0.0
        self.accel_y = 0.0
        self.accel_z = 0.0
        self.vel_x = 0.0
        self.vel_y = 0.0
        self.vel_z = 0.0
        self.lidar = []

        # car in Unity lefthand coordinate system: roll is Z, pitch is X and yaw is Y
        self.roll = 0.0
        self.pitch = 0.0
        self.yaw = 0.0

        # variables required for lidar points decoding into array format
        self.lidar_deg_per_sweep_inc = 1
        self.lidar_num_sweep_levels = 1
        self.lidar_deg_ang_delta = 1

        self.last_lap_time = 0.0
        self.current_lap_time = 0.0
        self.starting_line_index = -1
        self.lap_count = 0

        # sdsandbox 新遥测字段(RL):缺省保证 determine_episode_over 可用
        # steps_since_reset 必须在此初始化:车加载后 sim 立刻推异步遥测,
        # 首个 on_telemetry 早于任何 reset()——只在 _clear_episode_state 初始化
        # 会让接收线程在首帧抛 AttributeError 死亡,observe() 退化为
        # 瞬时陈旧观测(假步进,2026-10-18 事故)。
        self.steps_since_reset = 0
        self.collision_impulse = 0.0
        self.flipped = False
        self.stuck_time = 0.0
        self.lap = 0
        self.frame_id = 0
        self.active_node = 0
        self.total_nodes = 1

    def on_connect(self, client: SimClient) -> None:  # pytype: disable=signature-mismatch
        logger.debug("socket connected")
        self.client = client

    def on_disconnect(self) -> None:
        logger.debug("socket disconnected")
        self.client = None

    def on_close(self) -> None:
        self.on_disconnect()

    def on_abort(self, message: Dict[str, Any]) -> None:
        client = self.client
        self.on_disconnect()
        if client is not None:
            client.stop()
        # exit_scene 会触发 sim 端场景切换,menu→track 时客户端模板随旧场景
        # 销毁、TCP 连接被关闭(2026-12-10 实机复现):仅对主动发过 exit_scene
        # 的断连做一次性自动重连,其余断连维持现有终止语义。
        if self._scene_switch_recovering and client is not None and time.monotonic() < self._scene_switch_deadline:
            self._start_scene_reconnect_worker(client)

    def _start_scene_reconnect_worker(self, client: "SimClient") -> None:
        with self._reconnect_worker_lock:
            if self._reconnect_worker_active:
                return
            self._reconnect_worker_active = True
        try:
            threading.Thread(
                target=self._reconnect_worker,
                args=(client,),
                name="donkey-sim-scene-reconnect",
                daemon=True,
            ).start()
        except Exception:
            with self._reconnect_worker_lock:
                self._reconnect_worker_active = False
            logger.warning("failed to start scene reconnect worker", exc_info=True)

    def _reconnect_worker(self, client: "SimClient") -> None:
        try:
            while self._scene_switch_recovering and time.monotonic() < self._scene_switch_deadline:
                try:
                    client.connect()
                    logger.info("reconnected after scene switch")
                    # 滑动窗口:每次成功重连都重置期限。场景往返在慢机器上可能
                    # 超过固定 30s(Windows runner 实测:menu 加载+load_scene+track
                    # 重载后断连才到),固定期限会在下一跳前过期。
                    # 同时重置看门狗基线:此前无消息时 _last_scene_switch_msg
                    # 仍是 0.0 或上次恢复的旧时间戳,首轮检查就会把刚建立的
                    # 连接误判成静默 15s 并强杀,造成每秒重连风暴。
                    self._last_scene_switch_msg = time.monotonic()
                    self._scene_switch_deadline = self._last_scene_switch_msg + self.scene_switch_reconnect_timeout
                except Exception as exc:  # noqa: BLE001 - 重连窗口内连接被拒/未监听属预期
                    logger.warning("reconnect after scene switch failed: %s", exc)
                    time.sleep(0.5)
                    continue

                # 看门狗:重连可能落在正在卸载场景的服务器上,此后永无消息
                # (Windows runner 实测:重连成功但 180s 零流量)。15s 无消息则
                # 主动断开,由下一轮 connect 自愈。
                last_msg = self._last_scene_switch_msg
                while self._scene_switch_recovering and time.monotonic() < self._scene_switch_deadline:
                    time.sleep(1.0)
                    if self.client is not client:
                        # 本轮连接已被下一次场景切换断开;立刻回到外层重连,
                        # 不依赖新一轮 on_abort 另起 worker 并发操作同一连接。
                        break
                    is_connected = getattr(client, "is_connected", None)
                    if callable(is_connected) and not is_connected():
                        break
                    if self._last_scene_switch_msg != last_msg:
                        last_msg = self._last_scene_switch_msg
                        continue
                    if time.monotonic() - last_msg > 15.0:
                        logger.warning("scene switch session silent for 15s; forcing reconnect")
                        try:
                            client.stop()
                        except Exception:  # noqa: BLE001 - stop 幂等,异常也继续重连
                            pass
                        break
            if self._scene_switch_recovering:
                logger.error("gave up reconnecting after scene switch")
        finally:
            with self._reconnect_worker_lock:
                self._reconnect_worker_active = False
                # 退出与新一轮 send_exit_scene/on_abort 的竞态:若新恢复期
                # 已打开且还没有连接,由本线程补起一个 worker 接续处理。
                restart = (
                    self._scene_switch_recovering and self.client is None and time.monotonic() < self._scene_switch_deadline
                )
            if restart:
                self._start_scene_reconnect_worker(client)

    def on_need_car_config(self, message: Dict[str, Any]) -> None:
        logger.info("on need car config")
        self.loaded = True
        self._config_ready.clear()
        try:
            self.send_config(self.conf)
        finally:
            self._config_ready.set()

    def on_collision_with_starting_line(self, message: Dict[str, Any]) -> None:
        if self.current_lap_time == 0.0:
            self.current_lap_time = message["timeStamp"]
            self.starting_line_index = message["starting_line_index"]
        elif self.starting_line_index == message["starting_line_index"]:
            time_at_crossing = message["timeStamp"]
            self.last_lap_time = float(time_at_crossing - self.current_lap_time)
            self.current_lap_time = time_at_crossing
            self.lap_count += 1
            lap_msg = f"New lap time: {round(self.last_lap_time, 2)} seconds"
            logger.info(lap_msg)

    @staticmethod
    def extract_keys(dict_: Dict[str, Any], list_: List[str]) -> Dict[str, Any]:
        return_dict = {}
        for key in list_:
            if key in dict_:
                return_dict[key] = dict_[key]
        return return_dict

    _CAM_CONFIG_KEYS = [
        "img_w",
        "img_h",
        "img_d",
        "img_enc",
        "fov",
        "fish_eye_x",
        "fish_eye_y",
        "offset_x",
        "offset_y",
        "offset_z",
        "rot_x",
        "rot_y",
        "rot_z",
        "fps",
        "jpeg_quality",
    ]
    _CAR_CONFIG_KEYS = [
        "body_style",
        "body_rgb",
        "car_name",
        "font_size",
        "ctl_step_ms",
        "rl_mode",
        "control_timeout_ms",
        "observe_player",
    ]
    _LIDAR_CONFIG_KEYS = [
        "deg_per_sweep_inc",
        "deg_ang_down",
        "deg_ang_delta",
        "num_sweeps_levels",
        "max_range",
        "noise",
        "offset_x",
        "offset_y",
        "offset_z",
        "rot_x",
    ]

    def _prepare_config_values(self, conf: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        if "degPerSweepInc" in conf:
            raise ValueError("LIDAR config keys were renamed to use snake_case name instead of CamelCase")
        for key in ("lidar_config", "cam_config", "cam_config_b", "car_config"):
            if key in conf and not isinstance(conf[key], Mapping):
                raise ValueError(f"{key} must be a mapping")
        if "lidar_config" in conf and "degPerSweepInc" in conf["lidar_config"]:
            raise ValueError("LIDAR config keys were renamed to use snake_case name instead of CamelCase")

        car_config = self.extract_keys(conf, self._CAR_CONFIG_KEYS)
        if "car_config" in conf:
            car_config.update(self.extract_keys(conf["car_config"], self._CAR_CONFIG_KEYS))

        lidar_config = self.extract_keys(conf, self._LIDAR_CONFIG_KEYS)
        if "lidar_config" in conf:
            lidar_config.update(self.extract_keys(conf["lidar_config"], self._LIDAR_CONFIG_KEYS))
        self._validate_lidar_geometry(
            lidar_config.get("deg_per_sweep_inc", 2.0),
            lidar_config.get("max_range", 50.0),
            lidar_config.get("num_sweeps_levels", 1),
        )
        return car_config, lidar_config

    def send_config(self, conf: Dict[str, Any]) -> None:
        car_config, lidar_config = self._prepare_config_values(conf)

        logger.info("sending car config.")
        if car_config:
            self.send_car_config(**car_config)
            logger.info("done sending car config.")

        self._apply_cam_config_from_conf(conf)
        self._apply_cam_config_b_from_conf(conf)

        if lidar_config:
            self.send_lidar_config(**lidar_config)
            logger.info(f"done sending lidar config., {lidar_config}")
            if "lidar_config" not in conf:
                logger.warning("""This way of passing lidar_config is deprecated,
                    please wrap the parameters in a sub-dictionary with the key 'lidar_config'.
                    Example: GYM_CONF = {'lidar_config':""" + str(lidar_config) + "}")

    def _apply_cam_config_from_conf(self, conf: Dict[str, Any]) -> None:
        flat_cam_config = self.extract_keys(conf, self._CAM_CONFIG_KEYS)
        has_cam_config = "cam_config" in conf
        cam_resolution = conf.get("cam_resolution")
        # 非默认 cam_resolution 即使没写 cam_config 也要下发,否则 sim 保持
        # 场景默认尺寸导致所有帧被本地形状校验拒收;默认 120×160 且无相机
        # 键时保持零配置不发消息。全程不修改调用方的 conf。
        resolution_override = cam_resolution is not None and tuple(cam_resolution) != (120, 160, 3)
        if not has_cam_config and not resolution_override and not flat_cam_config:
            return

        # 嵌套 cam_config 优先、顶层扁平键补缺,合并为一条消息:分两条发会让
        # 后一条默认值覆盖嵌套值(如 img_enc='0' 重开 'none' 关闭的采集),并误报弃用警告。
        cam_config = dict(flat_cam_config)
        if has_cam_config:
            cam_config.update(self.extract_keys(conf["cam_config"], self._CAM_CONFIG_KEYS))

        base_size = cam_resolution if cam_resolution is not None else self.camera_img_size
        height, width, depth = base_size
        img_w = cam_config.get("img_w")
        img_h = cam_config.get("img_h")
        if isinstance(img_w, (int, np.integer)) and not isinstance(img_w, bool) and img_w > 0:
            width = img_w
        else:
            cam_config["img_w"] = width
        if isinstance(img_h, (int, np.integer)) and not isinstance(img_h, bool) and img_h > 0:
            height = img_h
        else:
            cam_config["img_h"] = height
        self.camera_img_size = (height, width, depth)
        self.image_array = np.zeros(self.camera_img_size, dtype=np.uint8)
        self.last_obs = self.image_array
        self.send_cam_config(**cam_config)
        logger.info(f"done sending cam config. {cam_config}")
        if not has_cam_config and flat_cam_config:
            logger.warning("""This way of passing cam_config is deprecated,
                please wrap the parameters in a sub-dictionary with the key 'cam_config'.
                Example: GYM_CONF = {'cam_config':""" + str(flat_cam_config) + "}")

    def _apply_cam_config_b_from_conf(self, conf: Dict[str, Any]) -> None:
        if "cam_config_b" not in conf:
            return
        cam_config_b = self.extract_keys(conf["cam_config_b"], self._CAM_CONFIG_KEYS)
        height, width, depth = self.camera_img_size
        img_w = cam_config_b.get("img_w")
        img_h = cam_config_b.get("img_h")
        img_d = cam_config_b.get("img_d")
        if isinstance(img_w, (int, np.integer)) and not isinstance(img_w, bool) and img_w > 0:
            width = img_w
        else:
            cam_config_b["img_w"] = width
        if isinstance(img_h, (int, np.integer)) and not isinstance(img_h, bool) and img_h > 0:
            height = img_h
        else:
            cam_config_b["img_h"] = height
        if isinstance(img_d, (int, np.integer)) and not isinstance(img_d, bool) and img_d > 0:
            depth = img_d
        else:
            cam_config_b["img_d"] = depth
        self.camera_img_size_b = (height, width, depth)
        self.camera_b_configured = True
        self.send_cam_config(**cam_config_b, msg_type="cam_config_b")
        logger.info(f"done sending cam config B. {cam_config_b}")
        self.image_array_b = np.zeros(self.camera_img_size_b, dtype=np.uint8)

    def set_car_config(self, conf: Dict[str, Any]) -> None:
        car_config = self.extract_keys(conf, self._CAR_CONFIG_KEYS)
        if car_config:
            self.send_car_config(**car_config)

    def set_racer_bio(self, conf: Dict[str, Any]) -> None:
        if "bio" in conf:
            self.send_racer_bio(
                conf["racer_name"],
                conf["car_name"],
                conf["bio"],
                conf["country"],
                conf["guid"],
            )

    def on_recv_message(self, message: Dict[str, Any]) -> None:
        if "msg_type" not in message:
            logger.warning("expected msg_type field")
            return
        msg_type = message["msg_type"]
        logger.debug("got message :" + msg_type)
        # 场景切换恢复窗口:任何正常消息都证明链路存活,重置期限。
        # Windows runner 上 menu 场景加载 ~90s,仅靠「重连成功」重置的滑动
        # 窗口会在 menu→track 的第二次断连前过期(2026-12-10 run 12 实测)。
        if self._scene_switch_recovering and msg_type != "aborted":
            self._last_scene_switch_msg = time.monotonic()
            self._scene_switch_deadline = time.monotonic() + self.scene_switch_reconnect_timeout
        if msg_type in self.fns:
            self.fns[msg_type](message)
        else:
            logger.warning(f"unknown message type {msg_type}")

    # ------- Env interface ---------- #

    def _sample_speed_target(self, seed: Optional[int] = None) -> None:
        if self._fixed_speed_target is not None:
            self.speed_target = float(self._fixed_speed_target)
        elif self.speed_targets is not None:
            if seed is not None:
                self._target_rng = np.random.default_rng(seed)
            self.speed_target = float(self._target_rng.choice(self.speed_targets))

    def reset(self, seed: Optional[int] = None) -> None:
        logger.debug("reseting")

        if self.sync_mode:
            client = self.client
            if client is None or not getattr(client, "do_process_msgs", True) or not client.is_connected():
                raise ConnectionError("simulator disconnected before sync reset")

        self.timer.reset()
        self._sample_speed_target(seed=seed)

        if self.sync_mode:
            # 同步模式:先清状态,再发 reset_car,自旋等模拟器的 reset 应答帧
            # (timeScale=0 下没有异步流,必须先等到应答再让上层 observe)
            # Capture the frame id before sending: the acknowledgement can be
            # handled synchronously inside queue_message(), before it returns.
            last_frame_id = self.frame_id
            self._clear_episode_state(reset_frame_id=False)
            self.send_reset_car(seed=seed)
            client = self.client
            if client is None or not getattr(client, "do_process_msgs", True) or not client.is_connected():
                raise ConnectionError("simulator disconnected during sync reset")
            deadline = time.monotonic() + 10.0
            while self.frame_id == last_frame_id and self.steps_since_reset == 0:
                client = self.client
                if client is None or not getattr(client, "do_process_msgs", True) or not client.is_connected():
                    raise ConnectionError("simulator disconnected while waiting for sync reset")
                if time.monotonic() > deadline:
                    logger.warning("reset: timeout waiting for sync reset answer frame")
                    raise TimeoutError("sync reset timed out waiting for an answer frame")
                time.sleep(0.001)
        else:
            # 异步模式保持原行为:先发复位,睡 1s 让模拟器落地,再清本地状态
            self.send_reset_car(seed=seed)
            time.sleep(1)
            self._clear_episode_state()

    def _clear_episode_state(self, *, reset_frame_id: bool = True) -> None:
        self.steps_since_reset = 0
        self.image_array = np.zeros(self.camera_img_size, dtype=np.uint8)
        self.image_array_b = None
        self.last_obs = self.image_array
        self.time_received = time.time()
        self.last_received = self.time_received
        self.hit = "none"
        self.cte = 0.0
        self.x = 0.0
        self.y = 0.0
        self.z = 0.0
        self.speed = 0.0
        self.forward_vel = 0.0
        self.over = False
        self.missed_checkpoint = False
        self.dq = False
        self.gyro_x = 0.0
        self.gyro_y = 0.0
        self.gyro_z = 0.0
        self.accel_x = 0.0
        self.accel_y = 0.0
        self.accel_z = 0.0
        self.vel_x = 0.0
        self.vel_y = 0.0
        self.vel_z = 0.0
        self.lidar = []
        self.current_lap_time = 0.0
        self.last_lap_time = 0.0
        self.lap_count = 0

        # car
        self.roll = 0.0
        self.pitch = 0.0
        self.yaw = 0.0
        # INFLIGHT: reset 后清零在飞指令
        self._inflight = [np.zeros(2, dtype=np.float32), np.zeros(2, dtype=np.float32)]

        # 新遥测字段一并复位
        self.collision_impulse = 0.0
        self.flipped = False
        self.stuck_time = 0.0
        self.lap = 0
        if reset_frame_id:
            self.frame_id = 0
        self.active_node = 0
        # 奖励 v2 无进展滑窗复位(episode 边界不清零会跨局误杀)
        self._np_window = []
        self._np_last_pos = None
        self.total_nodes = 1

    def get_sensor_size(self) -> Tuple[int, int, int]:
        return self.camera_img_size

    def get_obs_size(self):
        if self.state_obs:
            base = (self.OBS_VECTOR_SIZE + (1 if self.has_speed_target else 0)
                    + (4 if self.obs_inflight else 0))
            return (base,)
        return self.camera_img_size

    def take_action(self, action: np.ndarray) -> None:
        try:
            values = np.asarray(action)
        except (TypeError, ValueError) as exc:
            raise ValueError("action must contain exactly two finite in-bounds numbers") from exc
        # donkeycar 侧动作约定是 [steering, throttle, brake]（upstream dgym
        # 自 2020 年起一直传三元素），模拟器没有刹车维度，第三位忽略；
        # 2026-11-30 加固收紧成恰好 2 元素后与 DonkeyDrift dgym 契约撞车
        # （每次 step 抛异常 → 重连风暴），恢复兼容两种形状。
        if values.shape not in ((2,), (3,)):
            raise ValueError("action must contain exactly two finite in-bounds numbers")

        steer, throttle = values[0], values[1]
        for name, value in (("steering", steer), ("throttle", throttle)):
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f"action {name} must be a finite number")

        steer_limit = float(self.conf.get("steer_limit", 1.0))
        throttle_min = float(self.conf.get("throttle_min", 0.0))
        throttle_max = float(self.conf.get("throttle_max", 1.0))
        if not -steer_limit <= steer <= steer_limit:
            raise ValueError(f"action steering must be between {-steer_limit} and {steer_limit}")
        if not throttle_min <= throttle <= throttle_max:
            raise ValueError(f"action throttle must be between {throttle_min} and {throttle_max}")

        # Inflight observations are float32, so reject values that overflow
        # during that conversion before mutating history or queuing a control.
        with np.errstate(over="ignore", invalid="ignore"):
            inflight_action = np.asarray([steer, throttle], dtype=np.float32)
        if not np.isfinite(inflight_action).all():
            raise ValueError("action values must remain finite as float32")

        if self.obs_inflight:
            self._inflight[0] = self._inflight[1]
            self._inflight[1] = inflight_action
        brake = float(values[2]) if self.enable_brake and len(values) >= 3 else 0.0
        self.send_control(steer, throttle, brake)

    def observe(self) -> Tuple[np.ndarray, float, bool, Dict[str, Any]]:
        strict_stale = self.raise_on_stale or "observe_timeout" in self.conf
        deadline = time.monotonic() + self.observe_timeout
        while self.last_received == self.time_received:
            if self.client is None or not self.client.is_connected():
                if strict_stale:
                    raise ConnectionError("simulator disconnected while waiting for telemetry")
                break
            if time.monotonic() >= deadline:
                if strict_stale:
                    raise TimeoutError("no new simulator telemetry before the timeout")
                logger.warning("simulator telemetry stale; returning the last observation")
                break
            time.sleep(0.001)

        if self.client is None or not self.client.is_connected():
            if strict_stale:
                raise ConnectionError("simulator disconnected before observation")
        self.last_received = self.time_received

        if self.state_obs:
            # 状态量观测(无图像遥测模式):8 维定长向量,分量归一化到约 [-1,1]
            observation = np.array(
                [
                    self.cte / 2.0,
                    self.speed / 10.0,
                    self.forward_vel / 10.0,
                    self.yaw / 180.0,
                    self.gyro_z / 90.0,
                    self.active_node / max(self.total_nodes, 1),
                    0.0,
                    0.0,
                ],
                dtype=np.float32,
            )
            if self.has_speed_target:
                observation = np.concatenate(
                    [observation, np.array([self.speed_target / 10.0], dtype=np.float32)]
                )
            if self.obs_inflight:
                # INFLIGHT: 追加在飞指令 [a_{k-1}.steer, a_{k-1}.thr, a_{k-2}.steer, a_{k-2}.thr]
                # _inflight[1]=最新 take_action(a_{k-1}),_inflight[0]=a_{k-2},最新在前
                observation = np.concatenate([observation, self._inflight[1], self._inflight[0]])
            self.last_obs = observation
        else:
            observation = self.image_array

        done = self.is_game_over()
        if not done and self.no_progress_timeout > 0.0:
            done = self._check_no_progress()
        reward = self.calc_reward(done)

        info = {
            "pos": (self.x, self.y, self.z),
            "cte": self.cte,
            "speed": self.speed,
            "forward_vel": self.forward_vel,
            "hit": self.hit,
            "gyro": (self.gyro_x, self.gyro_y, self.gyro_z),
            "accel": (self.accel_x, self.accel_y, self.accel_z),
            "vel": (self.vel_x, self.vel_y, self.vel_z),
            "lidar": (self.lidar),
            "car": (self.roll, self.pitch, self.yaw),
            "last_lap_time": self.last_lap_time,
            "lap_count": self.lap_count,
            "collision_impulse": self.collision_impulse,
            "flipped": self.flipped,
            "stuck_time": self.stuck_time,
            "lap": self.lap,
            "frame_id": self.frame_id,
            "state_obs": self.state_obs,
            "speed_target": self.speed_target,
        }

        # Add the second image to the dict
        if self.image_array_b is not None:
            info["image_b"] = self.image_array_b

        # self.timer.on_frame()

        return observation, reward, done, info

    def render(self, mode: str):
        """Gymnasium 渲染钩子:`rgb_array` 返回最近一帧相机图像(首帧遥测前是
        全零缓冲);`human` 模式由模拟器自己的窗口呈现,返回 None。state_obs
        模式没有相机流,rgb_array 无有效帧,同样返回 None。"""
        if mode == "rgb_array" and not self.state_obs:
            return self.image_array
        return None

    def _check_no_progress(self) -> bool:
        """奖励 v2:滑动窗(默认 10s)内遥测 pos 累计位移 < no_progress_dist(默认 1m)
        即终止——杀停车漏洞(crash_penalty 只罚死不罚不动时,弱策略停车最优)。
        窗内位移=相邻遥测 pos 欧氏距离分段累加,同步/异步通用。"""
        # 窗口时间只用于本进程内的差值,必须用单调钟:NTP 校时或手动改表
        # 会让 time.time() 的窗口突然清空/膨胀,造成漏判或误杀。
        now = time.monotonic()
        pos = (self.x, self.y, self.z)
        if self._np_last_pos is None:
            self._np_last_pos = pos
            self._np_window = [(now, 0.0)]
            return False

        # A clock reset must not leave samples from the future in the window.
        if self._np_window and now < self._np_window[-1][0]:
            self._np_last_pos = pos
            self._np_window = [(now, 0.0)]
            return False

        previous_distance = self._np_window[-1][1] if self._np_window else 0.0
        total_distance = previous_distance + math.dist(pos, self._np_last_pos)
        self._np_window.append((now, total_distance))
        self._np_last_pos = pos
        span = now - self._np_window[0][0]
        dist = total_distance - self._np_window[0][1]
        # Measure before pruning so a sparse sample still spans the elapsed
        # stationary gap instead of discarding the window's starting anchor.
        # 窗满判定容差随实测遥测间隔缩放(上限 0.25s 保留历史行为):固定
        # 0.25s 容差对小 timeout 会让阈值变负、第二个遥测样本即终止
        # (2026-12-10 实测 no_progress_timeout=0.1 秒杀)。稀疏采样
        # (dt>=0.5s)时容差回到 0.25s,既有训练基线行为不变。
        if len(self._np_window) >= 2:
            last_dt = self._np_window[-1][0] - self._np_window[-2][0]
            slack = max(min(0.25, last_dt * 0.5), 1e-6)
        else:
            slack = 0.25
        if span >= self.no_progress_timeout - slack and dist < self.no_progress_dist:
            logger.debug(f"game over: no progress {dist:.2f}m in {span:.1f}s")
            self.over = True
            return True

        cutoff = now - self.no_progress_timeout
        self._np_window = [(t, d) for t, d in self._np_window if t >= cutoff]
        if not self._np_window:
            # Start the next window at the current cumulative total, without
            # carrying movement from before the window into the new one.
            self._np_window = [(now, total_distance)]
        return False

    def is_game_over(self) -> bool:
        return self.over

    # ------ RL interface ----------- #

    def set_reward_fn(self, reward_fn: Callable[[], float]):
        """
        allow users to set their own reward function
        """
        self.calc_reward = types.MethodType(reward_fn, self)
        logger.debug("custom reward fn set.")

    def calc_reward(self, done: bool) -> float:
        # Normalization factor, real max speed is around 30
        # but only attained on a long straight line
        # max_speed = 10

        if done:
            # 环境终止(非截断):conf 门控时统一扣 crash_penalty(默认 0=旧 -1)
            if self.crash_penalty > 0.0:
                return -self.crash_penalty
            return -1.0

        if self.cte > self.max_cte:
            return -1.0

        # Collision
        if self.hit != "none":
            return -2.0

        # going fast close to the center of lane yeilds best reward
        if self.forward_vel > 0.0:
            return (1.0 - (math.fabs(self.cte) / self.max_cte)) * self.forward_vel

        # in reverse, reward doesn't have centering term as this can result in some exploits
        return self.forward_vel

    # ------ Socket interface ----------- #

    def _decode_telemetry_image(
        self, encoded: Any, field: str, expected_size: Optional[Tuple[int, int, int]] = None
    ) -> Optional[np.ndarray]:
        if expected_size is None:
            expected_size = self.camera_img_size
        try:
            if not isinstance(encoded, (str, bytes)):
                raise TypeError("image payload must be base64 text")
            image = _decode_jpeg_to_rgb(base64.b64decode(encoded, validate=True))
        except Exception:
            logger.warning("discarding invalid %s in telemetry", field, exc_info=True)
            return None
        if image is None:
            return None
        if not isinstance(image, np.ndarray) or image.shape != expected_size or image.dtype != np.uint8:
            logger.warning(
                "discarding incompatible %s in telemetry: shape=%r dtype=%r expected=%r uint8",
                field,
                getattr(image, "shape", None),
                getattr(image, "dtype", None),
                expected_size,
            )
            return None
        return image

    @staticmethod
    def _finite_telemetry_number(field: str, value: Any) -> Any:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise ValueError(f"{field} must be a finite number")
        try:
            finite = math.isfinite(value)
        except (TypeError, ValueError, OverflowError):
            finite = False
        if not finite:
            raise ValueError(f"{field} must be a finite number")
        return value

    def _validated_telemetry_updates(self, message: Dict[str, Any]) -> Dict[str, Any]:
        updates = {}
        for key, attr in self.NUMERIC_TELEMETRY_FIELDS:
            if key in message:
                updates[attr] = self._finite_telemetry_number(key, message[key])

        if "flipped" in message:
            if not isinstance(message["flipped"], (bool, np.bool_)):
                raise ValueError("flipped must be a boolean")
            updates["flipped"] = bool(message["flipped"])

        # Derive from staged values so overflow or invalid orientation rejects
        # the complete frame before any live state is changed.
        pitch = float(updates.get("pitch", self.pitch))
        yaw = float(updates.get("yaw", self.yaw))
        roll = float(updates.get("roll", self.roll))
        vel_x = float(updates.get("vel_x", self.vel_x))
        vel_y = float(updates.get("vel_y", self.vel_y))
        vel_z = float(updates.get("vel_z", self.vel_z))
        with np.errstate(over="ignore", invalid="ignore"):
            e = [pitch * np.pi / 180.0, yaw * np.pi / 180.0, roll * np.pi / 180.0]
            q = euler_to_quat(e)
            forward = rotate_vec(q, [0.0, 0.0, 1.0])
            forward_vel = forward[0] * vel_x + forward[1] * vel_y + forward[2] * vel_z
        if not math.isfinite(forward_vel):
            raise ValueError("derived forward velocity must be finite")
        updates["forward_vel"] = float(forward_vel)
        return updates

    def _validated_lidar(self, lidar_info: Any) -> np.ndarray:
        if lidar_info is not None:
            if not isinstance(lidar_info, list):
                raise ValueError("lidar must be a list or null")
            for point in lidar_info:
                if not isinstance(point, dict):
                    raise ValueError("lidar points must be objects")
                for key in ("rx", "ry", "d"):
                    self._finite_telemetry_number(f"lidar.{key}", point[key])
        points = self.process_lidar_packet(lidar_info)
        if not np.issubdtype(points.dtype, np.number) or not np.isfinite(points).all():
            raise ValueError("lidar distances must be finite numbers")
        return points

    def on_telemetry(self, message: Dict[str, Any]) -> None:
        # Decode and validate everything before mutating state. A malformed
        # image or numeric field rejects the whole frame, retaining the last
        # valid observation and leaving the socket reader alive.
        image = None
        if "image" in message:
            image = self._decode_telemetry_image(message["image"], "image")
            if image is None:
                return

        image_b = None
        image_b_key = "imageb" if "imageb" in message else "image_b"
        if image_b_key in message:
            image_b = self._decode_telemetry_image(message[image_b_key], image_b_key, self.camera_img_size_b)
            if image_b is None:
                # 未请求 B 相机(cam_config_b 缺失)时,模拟器可能仍在发送默认
                # 分辨率的 imageb(实测 120×160):把它当可选字段忽略,而不是
                # 拒收整帧——否则主图像也被连带丢弃,源帧率钉死。配置过 B
                # 相机后保持严格:尺寸不符/损坏的 imageb 拒收整帧。
                if not self.camera_b_configured:
                    image_b = None
                else:
                    return

        try:
            updates = self._validated_telemetry_updates(message)
            lidar = self._validated_lidar(message["lidar"]) if "lidar" in message else None
        except (KeyError, TypeError, ValueError, OverflowError, ZeroDivisionError) as exc:
            logger.warning("discarding invalid telemetry: %s", exc)
            return

        if image is not None:
            self.image_array = image
        if image_b is not None:
            self.image_array_b = image_b

        # 记录真实遥测到达时间；reset() 不得伪造该时间。
        self.last_telemetry_ts = time.time()
        self.time_received = self.last_telemetry_ts
        self.steps_since_reset += 1

        for attr, value in updates.items():
            setattr(self, attr, value)
        if "lidar" in message:
            self.lidar = lidar

        # don't update hit once session over
        if self.over:
            return

        if "hit" in message:
            self.hit = message["hit"]

        self.determine_episode_over()

    def on_cross_start(self, message: Dict[str, Any]) -> None:
        logger.info(f"crossed start line: lap_time {message['lap_time']}")

    def on_race_start(self, message: Dict[str, Any]) -> None:
        logger.debug("race started")

    def on_race_stop(self, message: Dict[str, Any]) -> None:
        logger.debug("race stoped")

    def on_missed_checkpoint(self, message: Dict[str, Any]) -> None:
        logger.info("racer missed checkpoint")
        self.missed_checkpoint = True

    def on_DQ(self, message: Dict[str, Any]) -> None:
        logger.info("racer DQ")
        self.dq = True

    def on_ping(self, message: Dict[str, Any]) -> None:
        """
        no reply needed at this point. Server sends these as a keep alive to make sure clients haven't gone away.
        """
        pass

    def set_episode_over_fn(self, ep_over_fn: Callable[[], bool]):
        """
        allow userd to define their own episode over function
        """
        self.determine_episode_over = types.MethodType(ep_over_fn, self)
        logger.debug("custom ep_over fn set.")

    def determine_episode_over(self):
        # 出界判负:|cte|>max_cte 即终止。reset 后前 5 个 step 只容忍 2 倍以内的
        # 出生尖峰;|cte|>2*max 说明车已经冲出去,宽限不保护它。宽限期间也必须
        # 继续检查 hit/missed_checkpoint/DQ——旧的 if/elif 链会让一个处于宽限
        # 窗口的 cte 把碰撞、漏 checkpoint 和判罚全部吞掉。
        cte = math.fabs(self.cte)
        in_spawn_grace = self.steps_since_reset < 5 and cte <= 2.0 * self.max_cte
        if cte > self.max_cte and not in_spawn_grace:
            logger.debug(f"game over: off track cte {self.cte}")
            self.over = True
        elif self.hit != "none":
            logger.debug(f"game over: hit {self.hit}")
            self.over = True
        elif self.missed_checkpoint:
            logger.debug("missed checkpoint")
            self.over = True
        elif self.dq:
            logger.debug("disqualified")
            self.over = True

        # sdsandbox RL 终止条件:翻车/卡死(遥测字段驱动,可经 conf 关闭)
        if self.flipped and self.done_on_flip:
            logger.debug("game over: flipped")
            self.over = True
        if self.stuck_time > self.stuck_time_thresh and self.done_on_stuck:
            logger.debug("game over: stuck")
            self.over = True

        # Disable reset
        if os.environ.get("RACE") == "True":
            self.over = False

    def on_scene_selection_ready(self, message: Dict[str, Any]) -> None:
        logger.debug("SceneSelectionReady")
        self.send_get_scene_names()

    def on_car_loaded(self, message: Dict[str, Any]) -> None:
        logger.debug("car loaded")
        self.loaded = True
        # 场景切换恢复完成:车已加载、遥测恢复,结束重连窗口。
        self._scene_switch_recovering = False
        # Enable hand brake, so the car doesn't move
        self.send_control(0, 0, 1.0)
        self.on_need_car_config({})

    def on_recv_scene_names(self, message: Dict[str, Any]) -> None:
        if message:
            names = message["scene_names"]
            logger.debug(f"SceneNames: {names}")
            print("loading scene", self.SceneToLoad)
            if self.SceneToLoad in names:
                self.send_load_scene(self.SceneToLoad)
            else:
                raise ValueError(f"Scene name {self.SceneToLoad} not in scene list {names}")

    def send_control(self, steer: float, throttle: float, brake: float = 0.0) -> None:
        """
        Send command to simulator.

        :param steer: desired steering
        :param throttle: desired throttle
        :param brake: whether to activate or not hand brake
            (can be a continuous value)
        """
        if not self.loaded:
            return
        msg = {
            "msg_type": "control",
            "steering": str(steer),
            "throttle": str(throttle),
            "brake": str(brake),
        }
        self.queue_message(msg)

    def send_reset_car(self, seed: Optional[int] = None) -> None:
        # sdsandbox 随机出生:spawn_cfg 带 reset_car 可选字段子集,seed 完全可复现。
        # lateral_offset 带符号随机化(±均匀):固定单侧偏移会训出"只会向右回正"的
        # 偏科策略,held-out 评测暴露横向恢复弱、全部以越界收场(2026-10-18 基线:
        # 5 局 crash_rate 1.0,全为 |cte|≈2.6 越界)。seed 决定符号与幅度,可复现。
        if seed is not None:
            self._spawn_rng.seed(seed)
        msg = {"msg_type": "reset_car"}
        if self.spawn_cfg:
            for key, val in self.spawn_cfg.items():
                msg[key] = val
            lat = self.spawn_cfg.get("lateral_offset")
            if lat:
                msg["lateral_offset"] = round(self._spawn_rng.uniform(-lat, lat), 3)
        if seed is not None:
            msg["seed"] = seed
        self.queue_message(msg)

    def send_get_scene_names(self) -> None:
        msg = {"msg_type": "get_scene_names"}
        self.queue_message(msg)

    def send_load_scene(self, scene_name: str) -> None:
        msg = {"msg_type": "load_scene", "scene_name": scene_name}
        self.queue_message(msg)

    def send_exit_scene(self) -> None:
        # exit_scene 之后 sim 端会做 menu↔track 两次场景切换、各销毁一次连接:
        # 打开恢复窗口,期间每次断连都自动重连,car_loaded 到达即结束(见
        # on_abort/on_car_loaded)。2026-12-10 Windows runner 实测单次重连
        # 落在菜单场景后再次被切场景断开,必须允许重复重连。
        self._scene_switch_recovering = True
        self._scene_switch_deadline = time.monotonic() + self.scene_switch_reconnect_timeout
        msg = {"msg_type": "exit_scene"}
        self.queue_message(msg)

    def send_car_config(
        self,
        body_style: str = "donkey",
        body_rgb: Tuple[int, int, int] = (255, 255, 255),
        car_name: str = "car",
        font_size: int = 100,
        ctl_step_ms: Optional[int] = None,
        rl_mode: Optional[int] = None,
        control_timeout_ms: Optional[float] = None,
        observe_player: Optional[int] = None,
    ):
        """
        # body_style = "donkey" | "bare" | "car01" | "f1" | "cybertruck"
        # body_rgb  = (128, 128, 128) tuple of ints
        # car_name = "string less than 64 char"
        """
        assert isinstance(body_style, str)
        assert isinstance(body_rgb, list) or isinstance(body_rgb, tuple)
        assert len(body_rgb) == 3
        assert isinstance(car_name, str)
        assert isinstance(font_size, int) or isinstance(font_size, str)

        msg = {
            "msg_type": "car_config",
            "body_style": body_style,
            "body_r": str(body_rgb[0]),
            "body_g": str(body_rgb[1]),
            "body_b": str(body_rgb[2]),
            "car_name": car_name,
            "font_size": str(font_size),
        }
        # 量化异步控制(相位协议):>0 时 sim 把控制应用与遥测对齐到物理网格边界,
        # 动作-观测配对与同步步进 time_step=ctl_step 同构;0=显式关闭(旧行为)。
        if ctl_step_ms is not None:
            msg["ctl_step_ms"] = str(int(ctl_step_ms))
        if rl_mode is not None:
            msg["rl_mode"] = str(int(rl_mode))
        if control_timeout_ms is not None:
            msg["control_timeout_ms"] = str(float(control_timeout_ms))
        if observe_player is not None:
            msg["observe_player"] = str(int(observe_player))
        self.blocking_send(msg)
        time.sleep(0.1)

    def send_racer_bio(self, racer_name: str, car_name: str, bio: str, country: str, guid: str) -> None:
        # body_style = "donkey" | "bare" | "car01" choice of string
        # body_rgb  = (128, 128, 128) tuple of ints
        # car_name = "string less than 64 char"
        # guid = "some random string"
        msg = {
            "msg_type": "racer_info",
            "racer_name": racer_name,
            "car_name": car_name,
            "bio": bio,
            "country": country,
            "guid": guid,
        }
        self.blocking_send(msg)
        time.sleep(0.1)

    def send_cam_config(
        self,
        msg_type: str = "cam_config",
        img_w: int = 0,
        img_h: int = 0,
        img_d: int = 0,
        img_enc: Union[str, int] = 0,  # 0 is default value
        fov: int = 0,
        fish_eye_x: float = 0.0,
        fish_eye_y: float = 0.0,
        offset_x: float = 0.0,
        offset_y: float = 0.0,
        offset_z: float = 0.0,
        rot_x: float = 0.0,
        rot_y: float = 0.0,
        rot_z: float = 0.0,
        fps: float = 0.0,
        jpeg_quality: int = 0,
    ) -> None:
        """Camera config
        set any field to Zero to get the default camera setting.
        offset_x moves camera left/right
        offset_y moves camera up/down
        offset_z moves camera forward/back
        rot_x will rotate the camera
        with fish_eye_x/y == 0.0 then you get no distortion
        img_enc can be one of JPG|PNG|TGA
        fps requests the telemetry push rate (DonkeyDrift sim patch; 0 = sim default 20)
        """
        msg = {
            "msg_type": msg_type,
            "fov": str(fov),
            "fish_eye_x": str(fish_eye_x),
            "fish_eye_y": str(fish_eye_y),
            "img_w": str(img_w),
            "img_h": str(img_h),
            "img_d": str(img_d),
            "img_enc": str(img_enc),
            "offset_x": str(offset_x),
            "offset_y": str(offset_y),
            "offset_z": str(offset_z),
            "rot_x": str(rot_x),
            "rot_y": str(rot_y),
            "rot_z": str(rot_z),
        }
        # 仅显式请求正帧率时发键，保持旧模拟器协议兼容。
        if fps > 0:
            msg["fps"] = str(fps)
        if jpeg_quality > 0:
            msg["jpeg_quality"] = str(jpeg_quality)
        self.blocking_send(msg)
        time.sleep(0.1)

    @staticmethod
    def _validate_lidar_geometry(deg_per_sweep_inc: float, max_range: float, num_sweeps_levels: int) -> None:
        for name, value in (("deg_per_sweep_inc", deg_per_sweep_inc), ("max_range", max_range)):
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
                raise ValueError(f"lidar {name} must be a finite positive number")  # noqa: TRY004
            try:
                valid = math.isfinite(value) and value > 0
            except (TypeError, ValueError, OverflowError):
                valid = False
            if not valid:
                raise ValueError(f"lidar {name} must be a finite positive number")
        if (
            isinstance(num_sweeps_levels, (bool, np.bool_))
            or not isinstance(num_sweeps_levels, Integral)
            or num_sweeps_levels <= 0
        ):
            raise ValueError("lidar num_sweeps_levels must be a positive integer")

    def send_lidar_config(
        self,
        deg_per_sweep_inc: float = 2.0,
        deg_ang_down: float = 0.0,
        deg_ang_delta: float = -1.0,
        num_sweeps_levels: int = 1,
        max_range: float = 50.0,
        noise: float = 0.5,
        offset_x: float = 0.0,
        offset_y: float = 0.5,
        offset_z: float = 0.5,
        rot_x: float = 0.0,
    ):
        """Lidar config
        offset_x moves lidar left/right
        the offset_y moves lidar up/down
        the offset_z moves lidar forward/back
        deg_per_sweep_inc : as the ray sweeps around, how many degrees does it advance per sample (int)
        deg_ang_down : what is the starting angle for the initial sweep compared to the forward vector
        deg_ang_delta : what angle change between sweeps
        num_sweeps_levels : how many complete 360 sweeps (int)
        max_range : what it max distance we will register a hit
        noise : what is the scalar on the perlin noise applied to point position

        Here's some sample settings that similate a more sophisticated lidar:
        msg = '{ "msg_type" : "lidar_config",
        "degPerSweepInc" : "2.0", "degAngDown" : "25", "degAngDelta" : "-1.0",
        "numSweepsLevels" : "25", "maxRange" : "50.0", "noise" : "0.2",
        "offset_x" : "0.0", "offset_y" : "1.0", "offset_z" : "1.0", "rot_x" : "0.0" }'
        And here's some sample settings that similate a simple RpLidar A2 one level horizontal scan.
        msg = '{ "msg_type" : "lidar_config", "degPerSweepInc" : "2.0",
        "degAngDown" : "0.0", "degAngDelta" : "-1.0", "numSweepsLevels" : "1",
        "maxRange" : "50.0", "noise" : "0.4",
        "offset_x" : "0.0", "offset_y" : "0.5", "offset_z" : "0.5", "rot_x" : "0.0" }'
        """
        self._validate_lidar_geometry(deg_per_sweep_inc, max_range, num_sweeps_levels)
        msg = {
            "msg_type": "lidar_config",
            "degPerSweepInc": str(deg_per_sweep_inc),
            "degAngDown": str(deg_ang_down),
            "degAngDelta": str(deg_ang_delta),
            "numSweepsLevels": str(num_sweeps_levels),
            "maxRange": str(max_range),
            "noise": str(noise),
            "offset_x": str(offset_x),
            "offset_y": str(offset_y),
            "offset_z": str(offset_z),
            "rot_x": str(rot_x),
        }
        self.blocking_send(msg)
        time.sleep(0.1)

        self.lidar_deg_per_sweep_inc = float(deg_per_sweep_inc)
        self.lidar_num_sweep_levels = int(num_sweeps_levels)
        self.lidar_deg_ang_delta = float(deg_ang_delta)

    def process_lidar_packet(self, lidar_info: List[Dict[str, float]]) -> np.ndarray:
        # 退化配置兜底:增量 <=0 时按 1°/采样(360 点)处理,层数/每层点数至少为 1,
        # 否则首个 lidar 包就在接收线程里 ZeroDivisionError/IndexError。
        point_per_sweep = max(int(360 / self.lidar_deg_per_sweep_inc), 1) if self.lidar_deg_per_sweep_inc > 0 else 360
        num_sweeps = max(int(self.lidar_num_sweep_levels), 1)
        points_num = round(abs(num_sweeps * point_per_sweep))
        reconstructed_lidar_info = [-1 for _ in range(points_num)]  # we chose -1 to be the "None" value

        if lidar_info is not None:
            for point in lidar_info:
                rx = point["rx"]
                ry = point["ry"]
                d = point["d"]

                x_index = round(abs(rx / self.lidar_deg_per_sweep_inc)) if self.lidar_deg_per_sweep_inc > 0 else 0
                y_index = round(abs(ry / self.lidar_deg_ang_delta)) if self.lidar_deg_ang_delta else 0

                # 角度贴边(rx→360°)或超出层数时,四舍五入会把索引推到 size 之外,
                # IndexError 会炸掉接收线程并被当成连接断开。lidar 角度按定义环绕,
                # 贴边点 clamp 到边界索引。
                x_index = min(max(x_index, 0), point_per_sweep - 1)
                y_index = min(max(y_index, 0), num_sweeps - 1)

                reconstructed_lidar_info[point_per_sweep * y_index + x_index] = d

        return np.array(reconstructed_lidar_info)

    def blocking_send(self, msg: Dict[str, Any]) -> None:
        if self.client is None:
            logger.debug(f"skipping: \n {msg}")
            return

        logger.debug(f"blocking send \n {msg}")
        self.client.send_now(msg)

    def queue_message(self, msg: Dict[str, Any]) -> None:
        if self.client is None:
            logger.debug(f"skipping: \n {msg}")
            return

        logger.debug(f"sending \n {msg}")
        self.client.queue_message(msg)
