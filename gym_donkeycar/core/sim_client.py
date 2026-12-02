"""
author: Tawn Kramer
date: 9 Dec 2019
file: sim_client.py
notes: wraps a tcp socket client with a handler to talk to the unity donkey simulator
"""

import json
from typing import Any, Dict, Tuple

from gym_donkeycar.core.message import IMesgHandler

from .client import SDClient


class SimClient(SDClient):
    """
    Handles messages from a single TCP client.
    """

    def __init__(self, address: Tuple[str, int], msg_handler: IMesgHandler):
        # we expect an IMesgHandler derived handler
        # assert issubclass(msg_handler, IMesgHandler)

        # hold onto the handler
        self.msg_handler = msg_handler
        self._closed = False

        # connect to sim; SDClient invokes on_connect before starting its reader.
        super().__init__(*address)

    def on_connect(self) -> None:
        self.msg_handler.on_connect(self)

    def send_now(self, msg: Dict[str, Any]) -> None:  # pytype: disable=signature-mismatch
        # takes a dict input msg, converts to json string
        # and sends immediately. right now, no queue.
        json_msg = json.dumps(msg)
        super().send_now(json_msg)

    def queue_message(self, msg: Dict[str, Any]) -> None:
        # takes a dict input msg, converts to json string
        # and adds to a lossy queue that sends only the last msg
        json_msg = json.dumps(msg)
        self.send(json_msg)

    def on_msg_recv(self, json_obj: Dict[str, Any]) -> None:
        # pass message on to handler
        self.msg_handler.on_recv_message(json_obj)

    def is_connected(self) -> bool:
        return super().is_connected()

    def __del__(self) -> None:
        self.close()

    def close(self) -> None:
        if getattr(self, "_closed", False):
            return
        self._closed = True
        try:
            self.stop()
        finally:
            if getattr(self, "msg_handler", None):
                self.msg_handler.on_close()
