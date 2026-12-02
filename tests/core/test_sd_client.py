#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Tests for the SDClient outgoing-message slot.

The slot is a documented lossy queue (the last message wins), but the
reader thread's check -> sendall -> clear sequence must still be atomic
against a concurrent send(): a send landing inside that window used to be
wiped by the trailing `self.msg = None` and the control frame was lost.
"""

import socket
import threading
import time

import pytest

from gym_donkeycar.core.client import SDClient
from gym_donkeycar.core.sim_client import SimClient


def _bare_client():
    """SDClient without connect(): only the outgoing-slot attributes."""
    client = SDClient.__new__(SDClient)
    client.msg = None
    client._outgoing_lock = threading.Lock()
    client._write_lock = threading.Lock()
    client._write_buffer = bytearray()
    client.do_process_msgs = False
    client.aborted = False
    client.s = None
    client.th = None
    return client


def test_take_outgoing_returns_stored_message_and_clears():
    client = _bare_client()
    client.send("m1")
    assert client._take_outgoing() == "m1"
    assert client._take_outgoing() is None


def test_send_during_slow_transmit_is_not_swallowed():
    """A send arriving while the reader thread is mid-transmit of an older
    message must stay queued for the next cycle (regression for the lost
    control frame race)."""
    client = _bare_client()
    client.send("m1")
    outgoing = client._take_outgoing()  # reader popped m1, sendall in progress
    assert outgoing == "m1"
    client.send("m2")  # main thread sends during that transmit
    assert client._take_outgoing() == "m2"  # and it must survive the clear


def test_last_send_wins_without_intermediate_take():
    client = _bare_client()
    client.send("m1")
    client.send("m2")
    client.send("m3")
    assert client._take_outgoing() == "m3"
    assert client._take_outgoing() is None


def test_concurrent_senders_keep_last_message_takable():
    """Hammer: many concurrent senders, one taker. Whatever the interleaving,
    after the senders finish the last sent message must still be takable and
    no exception may escape."""
    client = _bare_client()
    errors = []

    def sender(index):
        try:
            for i in range(50):
                client.send("s%d-%d" % (index, i))
                time.sleep(0.001)
        except Exception as exc:  # noqa: BLE001 - report to main thread
            errors.append(exc)

    threads = [threading.Thread(target=sender, args=(n,), daemon=True) for n in range(4)]
    for thread in threads:
        thread.start()
    taken = 0
    deadline = time.time() + 5.0
    while any(thread.is_alive() for thread in threads) and time.time() < deadline:
        if client._take_outgoing() is not None:
            taken += 1
    for thread in threads:
        thread.join(timeout=2.0)
    while client._take_outgoing() is not None:
        taken += 1
    assert errors == []
    assert taken >= 1
    assert client._take_outgoing() is None


class _BackpressuredSocket:
    def __init__(self):
        self.wire = bytearray()
        self.responses = [2, BlockingIOError("would block"), None]

    def setblocking(self, flag):
        pass

    def send(self, data):
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        count = len(data) if response is None else min(response, len(data))
        self.wire.extend(data[:count])
        return count

    def shutdown(self, how):
        pass

    def close(self):
        pass


def test_send_now_retries_partial_write_after_backpressure():
    client = _bare_client()
    sock = _BackpressuredSocket()
    client.s = sock
    message = b'{"msg_type":"get_scene_names"}'

    client.send_now(message.decode("utf-8"))

    assert bytes(sock.wire) == message[:2]
    assert bytes(client._write_buffer) == message[2:]

    sock.responses = [None]
    client._flush_pending_writes(sock)
    assert bytes(sock.wire) == message
    assert not client._write_buffer


def test_proc_msg_retries_backpressured_queued_write(monkeypatch):
    client = _bare_client()
    sock = _BackpressuredSocket()
    client.s = sock
    client.do_process_msgs = True
    client.aborted = False
    client.th = None
    client.poll_socket_sleep_sec = 0.0
    client.on_msg_recv = lambda message: None
    client.send("queued")

    def fake_select(inputs, outputs, except_inputs, timeout):
        if sock.responses:
            return [], [sock], []
        client.do_process_msgs = False
        return [], [], []

    monkeypatch.setattr("gym_donkeycar.core.client.select.select", fake_select)

    client.proc_msg(sock)

    assert bytes(sock.wire) == b"queued"
    assert not client._write_buffer
    assert client.aborted is False


class _ChunkedWriteSocket:
    def __init__(self):
        self.wire = bytearray()

    def send(self, data):
        count = min(3, len(data))
        self.wire.extend(data[:count])
        time.sleep(0)
        return count


def test_concurrent_send_now_calls_keep_frames_contiguous():
    client = _bare_client()
    sock = _ChunkedWriteSocket()
    client.s = sock
    first = b'{"msg_type":"first"}'
    second = b'{"msg_type":"second"}'
    barrier = threading.Barrier(3)
    errors = []

    def sender(message):
        try:
            barrier.wait()
            client.send_now(message.decode("utf-8"))
        except Exception as exc:  # noqa: BLE001 - report to main thread
            errors.append(exc)

    threads = [threading.Thread(target=sender, args=(message,)) for message in (first, second)]
    for thread in threads:
        thread.start()
    barrier.wait()
    for thread in threads:
        thread.join(timeout=2.0)

    assert errors == []
    assert bytes(sock.wire) in (first + second, second + first)


class _ConnectSocket:
    def __init__(self):
        self.closed = False

    def settimeout(self, timeout):
        pass

    def setsockopt(self, level, option, value):
        pass

    def connect(self, address):
        pass

    def setblocking(self, flag):
        pass

    def shutdown(self, how):
        pass

    def close(self):
        self.closed = True

    def fileno(self):
        return -1 if self.closed else 1


def test_sim_client_handler_connects_before_reader_starts(mocker):
    events = []

    class FakeThread:
        def __init__(self, target, args, daemon):
            self.target = target
            self.args = args
            self.daemon = daemon

        def start(self):
            events.append("reader_started")

        def is_alive(self):
            return True

        def join(self, timeout=None):
            pass

    class Handler:
        def on_connect(self, client):
            events.append("handler_connected")
            self.client = client
            client.queue_message({"msg_type": "get_scene_names"})

        def on_recv_message(self, message):
            pass

        def on_close(self):
            events.append("handler_closed")

    mocker.patch("gym_donkeycar.core.client.socket.socket", return_value=_ConnectSocket())
    mocker.patch("gym_donkeycar.core.client.Thread", FakeThread)

    client = SimClient(("127.0.0.1", 9091), Handler())

    assert events == ["handler_connected", "reader_started"]
    assert client.msg == '{"msg_type": "get_scene_names"}'
    client.close()
    client.close()
    client.__del__()
    assert events.count("handler_closed") == 1


class _AlwaysBlockSocket:
    def __init__(self):
        self.closed = False

    def send(self, data):
        raise BlockingIOError("would block")

    def shutdown(self, how):
        pass

    def close(self):
        self.closed = True


def test_write_buffer_is_bounded_and_cleared(monkeypatch):
    monkeypatch.setattr("gym_donkeycar.core.client.MAX_WRITE_BUFFER_SIZE", 16)
    client = _bare_client()
    client.s = _AlwaysBlockSocket()

    client.send_now("a" * 8)
    client.send_now("b" * 8)
    assert len(client._write_buffer) == 16

    try:
        client.send_now("c")
    except ConnectionError as exc:
        assert "write buffer limit" in str(exc)
    else:
        raise AssertionError("expected write buffer overflow")

    assert not client._write_buffer
    client.stop()
    assert not client._write_buffer


class _BrokenSocket:
    def send(self, data):
        raise BrokenPipeError("closed")


def test_terminal_send_failure_discards_unsent_bytes():
    client = _bare_client()
    client._write_buffer.extend(b"stale frame")

    try:
        client._flush_pending_writes(_BrokenSocket())
    except BrokenPipeError:
        pass
    else:
        raise AssertionError("expected BrokenPipeError")

    assert not client._write_buffer


class _FakeThread:
    def __init__(self, target, args, daemon):
        self.target = target
        self.args = args
        self.daemon = daemon

    def start(self):
        pass

    def is_alive(self):
        return True

    def join(self, timeout=None):
        pass


def test_connect_rejects_duplicate_session(mocker):
    socket_factory = mocker.patch("gym_donkeycar.core.client.socket.socket", return_value=_ConnectSocket())
    mocker.patch("gym_donkeycar.core.client.Thread", _FakeThread)
    client = SDClient("127.0.0.1", 9091)

    try:
        client.connect()
    except RuntimeError as exc:
        assert "already connected" in str(exc)
    else:
        raise AssertionError("expected duplicate connect to fail")

    assert socket_factory.call_count == 1
    client.stop()


class _ReconnectSocket(_ConnectSocket):
    def __init__(self, frame=None):
        super().__init__()
        self.frame = frame
        self.sent = []

    def recv(self, size):
        if self.frame is None:
            return b""
        frame, self.frame = self.frame, None
        return frame

    def send(self, data):
        self.sent.append(bytes(data))
        if self.closed:
            raise OSError("socket closed during send")
        return len(data)


@pytest.mark.parametrize("callback_raises", [False, True])
def test_blocked_old_reader_cannot_consume_or_stop_reconnected_session(monkeypatch, callback_raises):
    """A callback that outlives stop() must not act on the next connection's state."""
    callback_entered = threading.Event()
    release_callback = threading.Event()
    new_select_entered = threading.Event()
    release_new_select = threading.Event()
    sockets = []

    class BlockingClient(SDClient):
        def __init__(self):
            self.received = []
            super().__init__("127.0.0.1", 9091, poll_socket_sleep_time=0.0)

        def on_msg_recv(self, message):
            self.received.append(message)
            if message["msg_type"] == "telemetry":
                callback_entered.set()
                if not release_callback.wait(5.0):
                    raise RuntimeError("timed out waiting to release callback")
                if callback_raises:
                    raise RuntimeError("stale callback failure")

    def socket_factory(*args):
        sock = _ReconnectSocket(b'{"msg_type":"telemetry"}' if not sockets else None)
        sockets.append(sock)
        return sock

    def fake_select(inputs, outputs, except_inputs, timeout):
        sock = inputs[0]
        if sock is sockets[0]:
            if sock.frame is not None:
                return [sock], [sock], []
            return [], [], []
        new_select_entered.set()
        release_new_select.wait(5.0)
        return [], [sock], []

    real_join = threading.Thread.join

    def immediate_timeout_join(thread, timeout=None):
        if timeout == 2.0:
            return None
        return real_join(thread, timeout)

    monkeypatch.setattr("gym_donkeycar.core.client.socket.socket", socket_factory)
    monkeypatch.setattr("gym_donkeycar.core.client.select.select", fake_select)
    monkeypatch.setattr(threading.Thread, "join", immediate_timeout_join)
    client = BlockingClient()
    old_sock = sockets[0]
    old_thread = client.th
    try:
        assert callback_entered.wait(2.0)
        client.stop()
        assert old_thread.is_alive(), "stop() must return while the callback remains blocked"

        client.connect()
        new_sock = sockets[1]
        new_thread = client.th
        assert new_select_entered.wait(2.0)
        client.send("new-control")

        release_callback.set()
        real_join(old_thread, 2.0)
        assert not old_thread.is_alive()
        assert old_sock.sent == [], "stale reader consumed or wrote the new session's control frame"
        assert client.received == [{"msg_type": "telemetry"}], "stale reader emitted an abort notification"
        assert client.s is new_sock
        assert client.th is new_thread
        assert client.aborted is False
        assert client.do_process_msgs is True
        assert client.is_connected() is True

        release_new_select.set()
        deadline = time.monotonic() + 2.0
        while b"new-control" not in new_sock.sent and time.monotonic() < deadline:
            time.sleep(0.001)
        assert new_sock.sent == [b"new-control"]
    finally:
        release_callback.set()
        release_new_select.set()
        client.stop()
        for thread in (old_thread, client.th):
            if thread is not None:
                real_join(thread, 2.0)


def test_reconnect_resets_session_state_and_socket(mocker):
    first = _ConnectSocket()
    second = _ConnectSocket()
    mocker.patch("gym_donkeycar.core.client.socket.socket", side_effect=[first, second])
    mocker.patch("gym_donkeycar.core.client.Thread", _FakeThread)
    client = SDClient("127.0.0.1", 9091)
    client.stop()
    client._write_buffer.extend(b"stale")
    client.send("stale")

    client.connect()

    assert first.closed is True
    assert client.s is second
    assert client.aborted is False
    assert client.do_process_msgs is True
    assert client.is_connected() is True
    assert not client._write_buffer
    assert client.msg is None
    client.stop()
