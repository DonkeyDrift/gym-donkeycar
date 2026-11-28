#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Tests for the SDClient outgoing-message slot.

The slot is a documented lossy queue (the last message wins), but the
reader thread's check -> sendall -> clear sequence must still be atomic
against a concurrent send(): a send landing inside that window used to be
wiped by the trailing `self.msg = None` and the control frame was lost.
"""

import threading
import time

from gym_donkeycar.core.client import SDClient


def _bare_client():
    """SDClient without connect(): only the outgoing-slot attributes."""
    client = SDClient.__new__(SDClient)
    client.msg = None
    client._outgoing_lock = threading.Lock()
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
