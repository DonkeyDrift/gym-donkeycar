#!/usr/bin/env python
"""Windows runner deep test for the Donkey simulator (protocol corners).

Runs against a locally built donkey_sim.exe started with:
  --port 9091 --host 127.0.0.1 -batchmode -nographics --max_fps 15

Image-free (state_obs + img_enc=none) per workspace test discipline:
no GPU, no JPEG encoding. Exits nonzero on any failed phase.
"""

import sys
import time

import numpy as np

from gym_donkeycar.envs.donkey_env import DonkeyEnv

HOST, PORT = "127.0.0.1", 9091


def make_conf(**kw):
    conf = {
        "exe_path": "remote",
        "host": HOST,
        "port": PORT,
        "state_obs": True,
        "cam_resolution": (120, 160, 3),
        "cam_config": {"img_enc": "none"},
        "max_cte": 8.0,
        "log_level": 20,
        "start_delay": 1,
    }
    conf.update(kw)
    return conf


FAILURES = []


def check(name, ok, detail=""):
    print("CHECK %-28s %s %s" % (name, "PASS" if ok else "FAIL", detail), flush=True)
    if not ok:
        FAILURES.append(name)


def step_n(env, n=20):
    h = env.viewer.handler
    last = h.frame_id
    t0 = time.monotonic()
    for _ in range(n):
        _, _, done, trunc, info = env.step(np.array([0.0, 0.3], dtype=np.float32))
        if done or trunc:
            break
    dt = time.monotonic() - t0
    return h.frame_id > last, dt


def phase_a_sync():
    print("===== A: synchronous step mode =====", flush=True)
    env = DonkeyEnv(level="mountain_track", conf=make_conf(sync_mode=True, sync_time_step=0.05))
    env.reset()
    advancing, dt = step_n(env, 40)
    check("A.sync-advancing", advancing, "%.2fs/step" % (dt / 40))
    env.close()
    time.sleep(1)


def phase_b_ctl():
    print("===== B: ctl_step_ms quantized control =====", flush=True)
    env = DonkeyEnv(level="mountain_track", conf=make_conf(ctl_step_ms=50))
    env.reset()
    advancing, _ = step_n(env, 20)
    check("B.ctl-advancing", advancing)
    env.close()
    time.sleep(1)


def phase_c_multiclient():
    print("===== C: two concurrent clients =====", flush=True)
    e1 = DonkeyEnv(level="mountain_track", conf=make_conf(car_name="carA"))
    e2 = DonkeyEnv(level="mountain_track", conf=make_conf(car_name="carB"))
    e1.reset()
    e2.reset()
    a1, _ = step_n(e1, 15)
    a2, _ = step_n(e2, 15)
    check("C.multi-client", a1 and a2, "carA=%s carB=%s" % (a1, a2))
    e1.close()
    e2.close()
    time.sleep(4)


def phase_d_reconnect():
    print("===== D: reconnect after close =====", flush=True)
    e1 = DonkeyEnv(level="mountain_track", conf=make_conf())
    e1.reset()
    step_n(e1, 5)
    e1.close()
    time.sleep(4)
    e2 = DonkeyEnv(level="mountain_track", conf=make_conf())
    e2.reset()
    advancing, _ = step_n(e2, 10)
    check("D.reconnect", advancing)
    e2.close()
    time.sleep(4)


def phase_e_exit_scene():
    print("===== E: exit_scene round trip + auto reconnect =====", flush=True)
    env = DonkeyEnv(level="mountain_track", conf=make_conf())
    env.reset()
    env.viewer.exit_scene()
    h = env.viewer.handler
    ok = False
    for i in range(120):
        time.sleep(0.5)
        if h.loaded and env.viewer.client.is_connected():
            ok = True
            break
    check("E.recovered", ok, "t~%.1fs" % ((i + 1) * 0.5))
    if ok:
        advancing, _ = step_n(env, 8)
        check("E.post-recovery-advancing", advancing)
    env.close()
    time.sleep(2)


def phase_f_hostile():
    print("===== F: hostile configs resilience =====", flush=True)
    env = DonkeyEnv(level="mountain_track", conf=make_conf())
    h = env.viewer.handler
    env.reset()
    messages = [
        {
            "msg_type": "cam_config",
            "fov": "90",
            "fish_eye_x": "0",
            "fish_eye_y": "0",
            "img_w": "-100",
            "img_h": "-100",
            "img_d": "3",
            "img_enc": "none",
            "offset_x": "0",
            "offset_y": "0",
            "offset_z": "0",
            "rot_x": "0",
            "rot_y": "0",
            "rot_z": "0",
        },
        {"msg_type": "car_config", "ctl_step_ms": "50"},
        {
            "msg_type": "lidar_config",
            "degPerSweepInc": "0",
            "degAngDown": "0",
            "degAngDelta": "-1",
            "numSweepsLevels": "1",
            "maxRange": "nan",
            "noise": "inf",
            "offset_x": "0",
            "offset_y": "0.5",
            "offset_z": "0.5",
            "rot_x": "0",
        },
    ]
    for bad in messages:
        h.blocking_send(bad)
        time.sleep(1.5)
        before = h.frame_id
        _, _, _, _, info = env.step(np.array([0.0, 0.0], dtype=np.float32))
        check("F.hostile-%s" % bad["msg_type"], info["frame_id"] > before)
        if info["frame_id"] <= before:
            break
    env.close()


def main():
    phase_a_sync()
    phase_b_ctl()
    phase_c_multiclient()
    phase_d_reconnect()
    phase_e_exit_scene()
    phase_f_hostile()
    print("DEEPTEST %s (%d failures)" % ("PASSED" if not FAILURES else "FAILED", len(FAILURES)), flush=True)
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())
