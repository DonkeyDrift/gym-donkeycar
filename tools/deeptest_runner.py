#!/usr/bin/env python
"""Windows runner deep-test: protocol phases without a camera.

Runs against a locally launched Donkey Sim on 127.0.0.1:9091 in
`-batchmode -nographics` mode. All phases use `img_enc=none` so the sim
streams state-only telemetry (no GPU/JPEG needed on the runner); the image
path is exercised separately on GPU machines.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gym_donkeycar.envs.donkey_env import DonkeyEnv

HOST, PORT = "127.0.0.1", 9091
CAM = (120, 160, 3)
NO_IMG = {"img_w": 160, "img_h": 120, "img_enc": "none"}


def make_conf(**kw):
    conf = {
        "exe_path": "remote",
        "host": HOST,
        "port": PORT,
        "cam_resolution": CAM,
        "cam_config": dict(NO_IMG),
        "state_obs": True,
        "max_cte": 8.0,
        "log_level": 20,
        "start_delay": 1,
    }
    conf.update(kw)
    return conf


def phase(name):
    print("\n===== %s =====" % name, flush=True)


def step_n(env, n=30, label=""):
    last = env.viewer.handler.frame_id
    t0 = time.monotonic()
    for i in range(n):
        obs, reward, done, truncated, info = env.step(np.array([0.0, 0.3], dtype=np.float32))
        if done or truncated:
            print("  [%s] done at step %d" % (label, i), flush=True)
            break
    dt = time.monotonic() - t0
    fid = env.viewer.handler.frame_id
    print("  [%s] %d steps in %.2fs, frame_id %s->%s" % (label, n, dt, last, fid), flush=True)
    return fid > last, dt


def phase_sync():
    phase("A: synchronous step mode")
    env = DonkeyEnv(level="mountain_track", conf=make_conf(sync_mode=True, sync_time_step=0.05))
    obs, info = env.reset()
    advancing, dt = step_n(env, 60, "sync")
    print("  A: advancing=%s avg_step=%.2fs" % (advancing, dt / 60), flush=True)
    env.close()
    time.sleep(1)


def phase_ctl():
    phase("B: ctl_step_ms quantized control")
    env = DonkeyEnv(level="mountain_track", conf=make_conf(ctl_step_ms=50))
    env.reset()
    advancing, dt = step_n(env, 30, "ctl50")
    print("  B: advancing=%s" % advancing, flush=True)
    env.close()
    time.sleep(1)


def phase_multiclient():
    phase("C: two concurrent clients")
    e1 = DonkeyEnv(level="mountain_track", conf=make_conf(car_name="carA"))
    e2 = DonkeyEnv(level="mountain_track", conf=make_conf(car_name="carB"))
    e1.reset(); e2.reset()
    a1, _ = step_n(e1, 20, "carA")
    a2, _ = step_n(e2, 20, "carB")
    print("  C: carA advancing=%s carB advancing=%s" % (a1, a2), flush=True)
    e1.close(); e2.close()
    time.sleep(4)


def phase_reconnect():
    phase("D: reconnect after close (car cleanup)")
    e1 = DonkeyEnv(level="mountain_track", conf=make_conf())
    e1.reset(); step_n(e1, 5, "first")
    e1.close()
    time.sleep(4)
    e2 = DonkeyEnv(level="mountain_track", conf=make_conf())
    e2.reset()
    advancing, _ = step_n(e2, 10, "second")
    print("  D: second connection advancing=%s" % advancing, flush=True)
    e2.close()
    time.sleep(4)


def phase_menu():
    phase("E: exit_scene -> menu -> back to track")
    env = DonkeyEnv(level="mountain_track", conf=make_conf())
    env.reset()
    pre = env.viewer.handler.frame_id
    env.viewer.exit_scene()
    h = env.viewer.handler
    ok = False
    saw_disconnect = False
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        time.sleep(0.5)
        connected = env.viewer.client.is_connected()
        if not connected:
            saw_disconnect = True
        if saw_disconnect and connected and h.loaded:
            # 场景往返后新车 handler 的 frame_id 从 0 重新计数,不能用 >pre
            # 判定;改为「重连后观测到任何新遥测(frame_id 变化)」。
            fid0 = h.frame_id
            time.sleep(2.0)
            if h.frame_id != fid0:
                ok = True
                break
    print("  E: recovered with new telemetry=%s (frame %s->%s)" % (ok, pre, h.frame_id), flush=True)
    if ok:
        last = h.frame_id
        for _ in range(8):
            _, _, d, t, info = env.step(np.array([0.0, 0.3], dtype=np.float32))
            if d or t:
                break
        print("  E: post-recovery advancing=%s" % (h.frame_id > last), flush=True)
    env.close()
    time.sleep(2)


def phase_hostile():
    phase("F: hostile cam_config/car_config resilience")
    env = DonkeyEnv(level="mountain_track", conf=make_conf())
    h = env.viewer.handler
    env.reset()
    before = h.frame_id
    for bad in (
        {"msg_type": "cam_config", "fov": "90", "fish_eye_x": "0", "fish_eye_y": "0",
         "img_w": "-100", "img_h": "-100", "img_d": "3", "img_enc": "none",
         "offset_x": "0", "offset_y": "0", "offset_z": "0", "rot_x": "0", "rot_y": "0", "rot_z": "0"},
        {"msg_type": "car_config", "ctl_step_ms": "50"},
    ):
        h.blocking_send(bad)
        time.sleep(1.5)
        obs, reward, done, truncated, info = env.step(np.array([0.0, 0.0], dtype=np.float32))
        key = bad.get("img_w", bad.get("ctl_step_ms"))
        alive = info["frame_id"] > before
        print("  F: after hostile msg %s -> telemetry advancing=%s" % (key, alive), flush=True)
        before = info["frame_id"]
    env.close()


if __name__ == "__main__":
    phase_sync()
    phase_ctl()
    phase_multiclient()
    phase_reconnect()
    phase_menu()
    phase_hostile()
    print("\nDEEPTEST-DONE", flush=True)
