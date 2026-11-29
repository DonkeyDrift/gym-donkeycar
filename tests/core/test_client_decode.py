#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Regression tests for SDClient's inbound buffer decoding.

A UTF-8 multibyte character can straddle two TCP recv() chunks. Decoding each
chunk independently raises UnicodeDecodeError inside the reader thread,
which SDClient reinterpreted as a connection loss and aborted the session.
"""

import json
import socket
import threading

import pytest

from gym_donkeycar.core import client as client_module
from gym_donkeycar.core.client import SDClient
from gym_donkeycar.core.util import replace_float_notation


class _ChunkedSocket:
    """Minimal socket double feeding two byte chunks then blocking on recv."""

    def __init__(self, chunks):
        self.chunks = list(chunks)
        self.setblocking_calls = []
        self.closed = False

    def setblocking(self, flag):
        self.setblocking_calls.append(flag)

    def recv(self, size):
        if self.chunks:
            return self.chunks.pop(0)
        return b""

    def sendall(self, data):
        pass

    def shutdown(self, how):
        pass

    def close(self):
        self.closed = True

    def fileno(self):
        return -1


@pytest.mark.parametrize(
    "chunks,expected",
    [
        # "中" spans the two chunks (e4 b8 ad).
        ([b'{"msg_type":"note","text":"\xe4', b'\xb8\xad"}\n'], "中"),
        # A short ASCII frame split mid-token still parses.
        ([b'{"msg_type":"pi', b'ng"}\n'], None),
    ],
)
def test_split_utf8_frame_is_delivered(monkeypatch, chunks, expected):
    sock = _ChunkedSocket(chunks)
    received = []

    client = SDClient.__new__(SDClient)
    client.msg = None
    client._outgoing_lock = threading.Lock()
    client._write_lock = threading.Lock()
    client._write_buffer = bytearray()
    client.poll_socket_sleep_sec = 0.0
    client.aborted = False
    client.s = sock
    client.th = None
    client.do_process_msgs = True
    client.on_msg_recv = lambda j: received.append(j)

    # Drive select() deterministically: readable on each chunk, then stop.
    def fake_select(inputs, outputs, except_inputs, timeout):
        return ([sock], [], []) if sock.chunks else ([], [], [])

    monkeypatch.setattr(client_module.select, "select", fake_select)

    # With no chunks left the loop would spin; stop it via a readable sentinel.
    def stop_when_drained(json_obj):
        received.append(json_obj)
        client.do_process_msgs = False

    client.on_msg_recv = stop_when_drained

    client.proc_msg(sock)

    assert client.aborted is False
    if expected is not None:
        assert received == [{"msg_type": "note", "text": expected}]
    else:
        assert received[0]["msg_type"] == "ping"


def _receive_frames(monkeypatch, chunks, expected_count):
    sock = _ChunkedSocket(chunks)
    received = []
    client = SDClient.__new__(SDClient)
    client.msg = None
    client._outgoing_lock = threading.Lock()
    client._write_lock = threading.Lock()
    client._write_buffer = bytearray()
    client.poll_socket_sleep_sec = 0.0
    client.aborted = False
    client.s = sock
    client.th = None
    client.do_process_msgs = True
    empty_polls = 0

    def fake_select(inputs, outputs, except_inputs, timeout):
        nonlocal empty_polls
        if sock.chunks:
            empty_polls = 0
            return [sock], [], []
        empty_polls += 1
        if empty_polls > 1:
            client.do_process_msgs = False
        return [], [], []

    def on_message(message):
        received.append(message)
        if len(received) >= expected_count:
            client.do_process_msgs = False

    monkeypatch.setattr(client_module.select, "select", fake_select)
    client.on_msg_recv = on_message
    client.proc_msg(sock)
    return client, received


@pytest.mark.parametrize(
    "chunks,expected",
    [
        ([b'{"msg_type":"ping"}'], [{"msg_type": "ping"}]),
        (
            [b'{"msg_type":"ping"}{"msg_type":"pong"}\n'],
            [{"msg_type": "ping"}, {"msg_type": "pong"}],
        ),
        (
            [b'{"msg_type":"note","text":"}"}{"msg_type":"ping"}'],
            [{"msg_type": "note", "text": "}"}, {"msg_type": "ping"}],
        ),
    ],
)
def test_bare_terminated_frames_are_delivered(monkeypatch, chunks, expected):
    client, received = _receive_frames(monkeypatch, chunks, len(expected))
    assert received == expected
    assert client.aborted is False


@pytest.mark.parametrize("bad_type", [None, 7, []])
def test_non_string_message_type_does_not_poison_connection(monkeypatch, bad_type):
    bad_frame = json.dumps({"msg_type": bad_type}).encode("utf-8") + b"\n"
    client, received = _receive_frames(
        monkeypatch,
        [bad_frame + b'{"msg_type":"ping"}\n'],
        1,
    )
    assert received == [{"msg_type": "ping"}]
    assert client.aborted is False


def test_malformed_frame_does_not_block_next_frame(monkeypatch):
    client, received = _receive_frames(monkeypatch, [b'{bad}\n{"msg_type":"ping"}\n'], 1)
    assert received == [{"msg_type": "ping"}]
    assert client.aborted is False


def test_unterminated_frame_is_bounded(monkeypatch):
    monkeypatch.setattr(client_module, "MAX_MESSAGE_SIZE", 32)
    sock = _ChunkedSocket([b'{"msg_type":"' + b"x" * 64])
    received = []
    client = SDClient.__new__(SDClient)
    client.msg = None
    client._outgoing_lock = threading.Lock()
    client._write_lock = threading.Lock()
    client._write_buffer = bytearray()
    client.poll_socket_sleep_sec = 0.0
    client.aborted = False
    client.s = sock
    client.th = None
    client.do_process_msgs = True
    client.on_msg_recv = received.append
    monkeypatch.setattr(client_module.select, "select", lambda *args: ([sock], [], []))

    client.proc_msg(sock)

    assert client.aborted is True
    assert sock.closed is True
    assert received == [{"msg_type": "aborted"}]


@pytest.mark.parametrize(
    "value,expected",
    [
        ('{"value":1,2,"label":"1,2"}', '{"value":1.2,"label":"1,2"}'),
        ('{"value":-1,2E-3}', '{"value":-1.2E-3}'),
        ('{"value":1,"label":"1,2"}', '{"value":1,"label":"1,2"}'),
    ],
)
def test_float_notation_replacement_only_changes_numeric_values(value, expected):
    assert replace_float_notation(value) == expected
