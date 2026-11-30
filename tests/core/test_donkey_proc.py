import subprocess
from unittest.mock import Mock

import pytest

from gym_donkeycar.envs.donkey_proc import DonkeyUnityProcess


@pytest.mark.parametrize(
    "headless,keep_graphics,extra_args,expected_graphics_args",
    [
        (False, False, [], []),
        (True, False, ["--foo", "bar"], ["-batchmode", "-nographics"]),
        (True, True, ["--foo"], ["-batchmode"]),
    ],
    ids=["windowed", "headless-no-graphics", "headless-keep-graphics"],
)
def test_start_enables_rl_and_preserves_launch_options(
    tmp_path, monkeypatch, headless, keep_graphics, extra_args, expected_graphics_args
):
    sim_path = tmp_path / "donkey_sim"
    sim_path.write_text("")
    child = Mock(pid=4321)
    child.poll.return_value = None
    popen = Mock(return_value=child)
    monkeypatch.setattr("gym_donkeycar.envs.donkey_proc.subprocess.Popen", popen)
    proc = DonkeyUnityProcess()

    proc.start(
        str(sim_path),
        host="127.0.0.1",
        port=9191,
        headless=headless,
        extra_args=extra_args,
        keep_graphics=keep_graphics,
    )

    argv = popen.call_args.args[0]
    assert argv[0] == str(sim_path)
    assert "--rl" in argv
    assert argv[argv.index("--port") + 1] == "9191"
    assert argv[argv.index("--host") + 1] == "127.0.0.1"
    assert argv[argv.index("-logFile") + 1] == "unitylog_9191.txt"
    for arg in expected_graphics_args:
        assert arg in argv
    if "-nographics" not in expected_graphics_args:
        assert "-nographics" not in argv
    if "-batchmode" not in expected_graphics_args:
        assert "-batchmode" not in argv
    if extra_args:
        assert argv[-len(extra_args) :] == extra_args
    assert proc.proc1 is child
    assert proc.pid == 4321


def test_quit_preserves_child_handle_when_kill_fails_and_allows_retry():
    child = Mock()
    child.pid = 4321
    child.poll.return_value = None
    child.wait.side_effect = [subprocess.TimeoutExpired("donkey_sim", 5.0), 0]
    child.kill.side_effect = [OSError("kill failed"), None]
    proc = DonkeyUnityProcess()
    proc.proc1 = child
    proc.pid = child.pid

    with pytest.raises(OSError, match="kill failed"):
        proc.quit(timeout=5.0)

    assert proc.proc1 is child
    assert proc.pid == 4321
    child.kill.assert_called_once()

    proc.quit(timeout=5.0)

    assert proc.proc1 is None
    assert proc.pid is None
    assert child.wait.call_count == 2
