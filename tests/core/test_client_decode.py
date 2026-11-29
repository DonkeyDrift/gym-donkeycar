#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Regression tests for SDClient's inbound buffer decoding.

A UTF-8 multibyte character can straddle two TCP recv() chunks. Decoding each
chunk independently raises UnicodeDecodeError inside the reader thread,
which SDClient reinterpreted as a connection loss and aborted the session.
"""

import socket
import threading

import pytest

from gym_donkeycar.core import client as client_module
from gym_donkeycar.core.client import SDClient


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
