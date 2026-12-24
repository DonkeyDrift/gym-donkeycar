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
            chunk = self.chunks.pop(0)
            if isinstance(chunk, Exception):
                raise chunk
            return chunk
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


def test_unterminated_malformed_record_resynchronizes_at_newline(monkeypatch):
    client, received = _receive_frames(
        monkeypatch,
        [b'{"msg_type":"broken",\n{"msg_type":"pong"}\n'],
        1,
    )
    assert received == [{"msg_type": "pong"}]
    assert client.aborted is False


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_nonstandard_json_constants_are_rejected(monkeypatch, constant):
    frame = ('{"msg_type":"telemetry","speed":%s}\n{"msg_type":"pong"}\n' % constant).encode()
    client, received = _receive_frames(monkeypatch, [frame], 1)
    assert received == [{"msg_type": "pong"}]
    assert client.aborted is False


def test_large_frame_can_arrive_one_byte_at_a_time(monkeypatch):
    text = "x" * 8192
    frame = json.dumps({"msg_type": "note", "text": text}).encode("utf-8")
    client, received = _receive_frames(monkeypatch, [frame[index : index + 1] for index in range(len(frame))], 1)
    assert received == [{"msg_type": "note", "text": text}]
    assert client.aborted is False


def test_recv_would_block_retries_next_frame(monkeypatch):
    client, received = _receive_frames(monkeypatch, [BlockingIOError("would block"), b'{"msg_type":"ping"}\n'], 1)
    assert received == [{"msg_type": "ping"}]
    assert client.aborted is False


def test_eof_closes_socket(monkeypatch):
    client, received = _receive_frames(monkeypatch, [b""], 1)
    assert received == [{"msg_type": "aborted"}]
    assert client.aborted is True
    assert client.s.closed is True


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
    "chunks,expected",
    [
        (
            # Escaped quote inside a string value must not close the string.
            [b'{"msg_type":"note","text":"a\\"b"}\n{"msg_type":"ping"}\n'],
            [{"msg_type": "note", "text": 'a"b'}, {"msg_type": "ping"}],
        ),
        (
            # An even number of backslashes means the quote is unescaped.
            [b'{"msg_type":"note","text":"a\\\\b"}\n{"msg_type":"ping"}\n'],
            [{"msg_type": "note", "text": "a\\b"}, {"msg_type": "ping"}],
        ),
    ],
    ids=["escaped-quote", "even-backslashes"],
)
def test_escaped_quotes_inside_strings_keep_frame_boundaries(monkeypatch, chunks, expected):
    """The framing scanner must count preceding backslashes before deciding
    whether a quote toggles the in-string state; a dead counter drops every
    frame whose string values contain escaped quotes."""
    client, received = _receive_frames(monkeypatch, chunks, len(expected))
    assert received == expected
    assert client.aborted is False


def test_escaped_quote_split_across_recv_chunks(monkeypatch):
    """A backslash in one chunk and the escaped quote in the next must keep
    the in-string state across the chunk boundary."""
    chunks = [
        b'{"msg_type":"note","text":"a\\',
        b'"b"}\n{"msg_type":"ping"}\n',
    ]
    client, received = _receive_frames(monkeypatch, chunks, 2)
    assert received == [{"msg_type": "note", "text": 'a"b'}, {"msg_type": "ping"}]
    assert client.aborted is False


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


@pytest.mark.parametrize(
    "value,expected",
    [
        ('{"value": 1,2 , "x": 1}', '{"value": 1.2 , "x": 1}'),
        ('{"value": 1,2 }', '{"value": 1.2 }'),
        ('{"a1": 1,2}', '{"a1": 1.2}'),
        ('{"foo-bar": 1,2}', '{"foo-bar": 1.2}'),
        ('{"value":1,2e-3}', '{"value":1.2e-3}'),
        ('{"value":1,2E+3}', '{"value":1.2E+3}'),
        ('{"value":-0,5}', '{"value":-0.5}'),
        ('{"arr":[1,2,3],"x":4,5}', '{"arr":[1,2,3],"x":4.5}'),
    ],
)
def test_float_notation_replacement_handles_locale_edge_cases(value, expected):
    result = replace_float_notation(value)
    assert result == expected
    json.loads(result)


@pytest.mark.parametrize(
    "value",
    [
        '{"a":1,"b":2}',
        '{"a":1, "b":2}',
        '{"arr":[1,2,3]}',
        '{"s":"\\"value\\":1,2"}',
        '{"value":1,"label":"1,2"}',
    ],
)
def test_float_notation_replacement_leaves_valid_json_unchanged(value):
    assert replace_float_notation(value) == value


def test_sd_client_delivers_french_float_frames_with_spaces_and_special_keys(monkeypatch):
    chunks = [
        b'{"msg_type":"telemetry","speed": 3,',
        b'5 ,"a1":-0,25 }\n{"msg_type":"ping","x":1}\n',
    ]

    client, received = _receive_frames(monkeypatch, chunks, 2)

    assert received == [{"msg_type": "telemetry", "speed": 3.5, "a1": -0.25}, {"msg_type": "ping", "x": 1}]
    assert client.aborted is False
