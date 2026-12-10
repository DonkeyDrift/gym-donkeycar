"""
SDClient

A base class for interacting with the sdsim simulator as server.
The server will create on vehicle per client connection. The client
will then interact by createing json message to send to the server.
The server will reply with telemetry and other status messages in an
asynchronous manner.

Author: Tawn Kramer
"""

import codecs
import json
import logging
import re
import select
import socket
import time
from threading import Lock, Thread, current_thread
from typing import Any, Dict, Optional

from .util import replace_float_notation

logger = logging.getLogger(__name__)
MAX_MESSAGE_SIZE = 8 * 1024 * 1024
MAX_WRITE_BUFFER_SIZE = 1024 * 1024

# JSON 分帧结构字符扫描器:遥测帧里只有引号与花括号参与结构判定,
# 单字符类正则以 memchr 级速度跳过 base64 图像等长字符串内容。
_JSON_STRUCT_RE = re.compile(r'["{}]')


def _reject_json_constant(value: str) -> None:
    raise ValueError("invalid JSON constant: %s" % value)


# 分段耗时累计(进程内诊断):recv/parse/telemetry 三段,驱动进程观测用。
# key: recv_wait( select+sleep 等待)、recv_xfer(recv+字符串拼接)、
#      parse(json+分发)、telemetry(图像解码+字段处理,主要在 on_telemetry)
TIMING = {"recv_wait": 0.0, "recv_xfer": 0.0, "parse": 0.0, "telemetry": 0.0, "n": 0}


def _t(key, dt):
    TIMING[key] += dt


class SDClient:
    def __init__(self, host: str, port: int, poll_socket_sleep_time: float = 0.001):
        self.msg = None
        # 出站单槽是有损队列(只留最后一帧),但读写必须原子:主线程 send() 与
        # 读线程"检查→发送→清空"竞争时,恰好在检查后、清空前落下的发送
        # 会被读线程的置 None 吞掉,丢一条控制指令。
        self._outgoing_lock = Lock()
        self._write_lock = Lock()
        self._write_buffer = bytearray()
        self.host = host
        self.port = port
        self.poll_socket_sleep_sec = poll_socket_sleep_time
        self.th = None

        # the aborted flag will be set when we have detected a problem with the socket
        # that we can't recover from.
        self.aborted = False
        self.do_process_msgs = False
        self._connection_generation = 0
        self.s = None
        self.connect()

    def connect(self) -> None:
        if self.is_connected():
            raise RuntimeError("simulator client is already connected")
        if self.s is not None or self.th is not None:
            self.stop()
        with self._outgoing_lock:
            self.msg = None
            self._connection_generation = getattr(self, "_connection_generation", 0) + 1
            generation = self._connection_generation
        with self._write_lock:
            self._write_buffer.clear()
        self.aborted = False
        self.do_process_msgs = False
        self.th = None
        self.s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.s.settimeout(5.0)
        # 大接收缓冲 + 禁 Nagle，避免高频遥测因消费抖动反压模拟器发送线程。
        try:
            self.s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 * 1024 * 1024)
        except OSError:
            pass
        try:
            self.s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass

        # connecting to the server
        logger.info("connecting to %s:%d " % (self.host, self.port))
        try:
            self.s.connect((self.host, self.port))
        except ConnectionRefusedError as err:
            self.s.close()
            self.s = None
            raise Exception(
                "Could not connect to server. Is it running? " "If you specified 'remote', then you must start it manually."
            ) from err
        except OSError:
            self.s.close()
            self.s = None
            raise

        # time.sleep(pause_on_create)
        # A successful (re)connect starts a fresh session; keep the aborted flag
        # from a previous connection from making is_connected() report False.
        with self._outgoing_lock:
            self.aborted = False
            self.do_process_msgs = True
        try:
            self.on_connect()
        except Exception:
            self.s.close()
            self.s = None
            with self._outgoing_lock:
                self.do_process_msgs = False
            raise
        self.th = Thread(target=self.proc_msg, args=(self.s, generation), daemon=True)
        try:
            self.th.start()
        except Exception:
            self.s.close()
            self.s = None
            self.th = None
            with self._outgoing_lock:
                self.do_process_msgs = False
            raise

    def on_connect(self) -> None:
        pass

    def send(self, m: str) -> None:
        with self._outgoing_lock:
            self.msg = m

    def _take_outgoing(self):
        """Atomically pop the queued outgoing message (or None)."""
        with self._outgoing_lock:
            outgoing, self.msg = self.msg, None
        return outgoing

    def _owns_session_locked(self, sock: socket.socket, generation: int) -> bool:
        return self.s is sock and getattr(self, "_connection_generation", 0) == generation

    def _session_matches_locked(self, sock: socket.socket, generation: int) -> bool:
        return self._owns_session_locked(sock, generation) and self.do_process_msgs and not self.aborted

    def _session_matches(self, sock: socket.socket, generation: int) -> bool:
        with self._outgoing_lock:
            return self._session_matches_locked(sock, generation)

    def _take_outgoing_for_connection(self, sock: socket.socket, generation: int):
        """Pop a control frame only while ``sock`` still owns the shared client state."""
        with self._outgoing_lock:
            if not self._session_matches_locked(sock, generation):
                return None, False
            outgoing, self.msg = self.msg, None
        return outgoing, True

    def send_now(self, msg: str) -> None:
        logger.debug("send_now:" + msg)
        self._write_bytes(msg.encode("utf-8"), self.s)

    def _write_bytes(self, data: bytes, sock: socket.socket, generation: Optional[int] = None) -> None:
        with self._write_lock:
            if generation is not None:
                with self._outgoing_lock:
                    if not self._session_matches_locked(sock, generation):
                        return
            if len(data) > MAX_WRITE_BUFFER_SIZE or len(self._write_buffer) + len(data) > MAX_WRITE_BUFFER_SIZE:
                self._write_buffer.clear()
                raise ConnectionError("simulator write buffer limit exceeded")
            self._write_buffer.extend(data)
            self._flush_writes(sock, generation=generation)

    def _flush_writes(self, sock: socket.socket, generation: Optional[int] = None) -> None:
        while self._write_buffer:
            if generation is not None:
                with self._outgoing_lock:
                    if not self._session_matches_locked(sock, generation):
                        return
            try:
                sent = sock.send(self._write_buffer)
            except (BlockingIOError, InterruptedError):
                return
            except OSError:
                self._write_buffer.clear()
                raise
            if sent == 0:
                self._write_buffer.clear()
                raise ConnectionError("simulator socket closed during send")
            del self._write_buffer[:sent]

    def _flush_pending_writes(self, sock: socket.socket, generation: Optional[int] = None) -> None:
        with self._write_lock:
            if generation is not None:
                with self._outgoing_lock:
                    if not self._session_matches_locked(sock, generation):
                        return
            self._flush_writes(sock, generation=generation)

    def on_msg_recv(self, j: Dict[str, Any]) -> None:
        logger.debug("got:" + j["msg_type"])

    def is_connected(self) -> bool:
        """TCP 会话仍健康，且接收线程正在运行。"""
        return (
            not self.aborted
            and getattr(self, "do_process_msgs", False)
            and self.s is not None
            and self.s.fileno() != -1
            and self.th is not None
            and self.th.is_alive()
        )

    def _stop_session(self, expected_sock: Optional[socket.socket] = None, generation: Optional[int] = None) -> None:
        with self._outgoing_lock:
            if expected_sock is not None and (generation is None or not self._owns_session_locked(expected_sock, generation)):
                return
            self.do_process_msgs = False
            self.aborted = True
            self.msg = None
            sock = self.s
            thread = self.th
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            sock.close()
        if thread is not None and thread is not current_thread():
            try:
                thread.join(timeout=2.0)
            except RuntimeError:
                # Python 3.14 解释器收尾阶段 join 抛 PythonFinalizationError
                # (RuntimeError 子类):关闭语义不变,静默处理(2026-12-10 Linux 3.14 实测)。
                pass
        with self._write_lock:
            self._write_buffer.clear()

    def stop(self) -> None:
        # 幂等且可重入：on_abort 可能就在读线程里调用 stop()。
        self._stop_session()

    def proc_msg(self, sock: socket.socket, generation: Optional[int] = None) -> None:  # noqa: C901
        """
        This is the thread message loop to process messages.
        We will send any message that is queued via the self.msg variable
        when our socket is in a writable state.
        And we will read any messages when it's in a readable state and then
        call self.on_msg_recv with the json object message.
        """
        if generation is None:
            with self._outgoing_lock:
                generation = getattr(self, "_connection_generation", 0)
        try:
            sock.setblocking(False)
        except OSError:
            self._stop_session(sock, generation)
            return
        inputs = [sock]
        outputs = [sock]
        localbuffer = ""
        frame_started = False
        scan_index = 0
        depth = 0
        # 增量解码:一个 UTF-8 多字节字符可能跨两次 recv()。逐块 decode 会抛
        # UnicodeDecodeError 并被当成断连;增量解码器把不完整字节留到下一块。
        utf8_decoder = codecs.getincrementaldecoder("utf-8")("replace")

        while self._session_matches(sock, generation):
            # without this sleep, I was getting very consistent socket errors
            # on Windows. Perhaps we don't need this sleep on other platforms.
            time.sleep(self.poll_socket_sleep_sec)
            t0 = time.perf_counter()
            try:
                # test our socket for readable, writable states.
                readable, writable, exceptional = select.select(inputs, outputs, inputs, 0.1)
                t1 = time.perf_counter()
                _t("recv_wait", t1 - t0)
                if not self._session_matches(sock, generation):
                    return

                for s in readable:
                    try:
                        data = s.recv(1024 * 256)
                    except (BlockingIOError, InterruptedError):
                        continue
                    except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError, OSError) as e:
                        if not self._session_matches(sock, generation):
                            return
                        logger.warning("socket recv failed: %s", e)
                        try:
                            self.on_msg_recv({"msg_type": "aborted"})
                        except Exception:
                            logger.exception("on_abort 通知失败")
                        self._stop_session(sock, generation)
                        return

                    if not data:
                        # FIN 也必须收敛，否则 select/recv 会持续空转。
                        if not self._session_matches(sock, generation):
                            return
                        logger.warning("socket closed by peer (EOF)")
                        try:
                            self.on_msg_recv({"msg_type": "aborted"})
                        except Exception:
                            logger.exception("on_abort 通知失败")
                        self._stop_session(sock, generation)
                        return

                    # we don't technically need to convert from bytes to string
                    # for json.loads, but we do need a string in order to do
                    # the split by \n newline char. This seperates each json msg.
                    data = utf8_decoder.decode(data)

                    localbuffer += data
                    t2 = time.perf_counter()
                    _t("recv_xfer", t2 - t1)

                    while self._session_matches(sock, generation):
                        if not frame_started:
                            n0 = localbuffer.find("{")
                            if n0 < 0:
                                if localbuffer.strip():
                                    logger.error("discarding non-JSON input: %r", localbuffer[:200])
                                localbuffer = ""
                                break
                            if n0:
                                prefix = localbuffer[:n0]
                                if prefix.strip():
                                    logger.error("discarding non-JSON input: %r", prefix[:200])
                                localbuffer = localbuffer[n0:]
                            frame_started = True
                            scan_index = 0
                            depth = 0
                            in_string = False

                        end = None
                        # C 级结构字符扫描代替逐字符循环:["{}] 三个字符在
                        # base64 图像内容里一个都不会出现,正则引擎以 memchr
                        # 速度跳过整段长字符串,350KB 遥测帧的分帧耗时从
                        # ~15ms 降到 ~1ms,客户端才能吃满 120fps 源流
                        # (逐字符版实测上限 ~66fps)。转义引号与旧逻辑等价:
                        # 前面连续反斜杠个数为奇数时,该引号不闭合字符串。
                        # 字符串内出现裸换行(旧代码按畸形记录丢弃)时,
                        # json.loads 同样会拒绝该帧,丢弃行为不变。
                        newline_at = localbuffer.find("\n", scan_index)
                        for match in _JSON_STRUCT_RE.finditer(localbuffer, scan_index):
                            if newline_at != -1 and match.start() > newline_at:
                                logger.error(
                                    "discarding malformed JSON record: %r",
                                    localbuffer[: newline_at + 1][:200],
                                )
                                localbuffer = localbuffer[newline_at + 1 :]
                                frame_started = False
                                break
                            char = localbuffer[match.start()]
                            if char == '"':
                                # 反斜杠计数必须用推进前的 scan_index(上一 token
                                # 之后):转义引号前连续奇数个反斜杠不闭合字符串。
                                # 游标在计数后推进,否则 pos >= scan_index 永假,
                                # 计数沦为死代码(2026-12-10 复现:含 \" 的合法帧被弃)。
                                backslashes = 0
                                pos = match.start() - 1
                                while pos >= scan_index and localbuffer[pos] == "\\":
                                    backslashes += 1
                                    pos -= 1
                                scan_index = match.end()
                                if backslashes % 2 == 1:
                                    continue
                                in_string = not in_string
                            else:
                                scan_index = match.end()
                                if not in_string:
                                    if char == "{":
                                        depth += 1
                                    elif char == "}":
                                        depth -= 1
                                        if depth == 0:
                                            end = match.end()
                                            break

                        if not frame_started:
                            continue
                        if end is None:
                            if len(localbuffer) > MAX_MESSAGE_SIZE:
                                raise ValueError("simulator message exceeds %d bytes" % MAX_MESSAGE_SIZE)
                            break

                        m = localbuffer[:end]
                        localbuffer = localbuffer[end:]
                        frame_started = False
                        if len(m) > MAX_MESSAGE_SIZE:
                            raise ValueError("simulator message exceeds %d bytes" % MAX_MESSAGE_SIZE)
                        if len(m) <= 2:
                            continue

                        # Replace comma with dots for floats
                        # useful when using unity in a language different from English
                        m = replace_float_notation(m)
                        try:
                            j = json.loads(m, parse_constant=_reject_json_constant)
                        except Exception as e:
                            logger.error("Exception:" + str(e))
                            logger.error("json: " + m)
                            continue

                        if not isinstance(j, dict) or not isinstance(j.get("msg_type"), str):
                            logger.error("Warning expected string msg_type field")
                            logger.error("json: " + m)
                            continue

                        t3 = time.perf_counter()
                        self.on_msg_recv(j)
                        _t("telemetry", time.perf_counter() - t3)
                        if self._session_matches(sock, generation):
                            TIMING["n"] += 1
                    _t("parse", time.perf_counter() - t2)

                for s in writable:
                    outgoing, current = self._take_outgoing_for_connection(sock, generation)
                    if not current:
                        return
                    if outgoing is not None:
                        logger.debug("sending " + outgoing)
                        self._write_bytes(outgoing.encode("utf-8"), s, generation=generation)
                    else:
                        self._flush_pending_writes(s, generation=generation)

                if not self._session_matches(sock, generation):
                    return
                if len(exceptional) > 0:
                    raise ConnectionError("simulator socket exception")

            except Exception as e:
                if self._session_matches(sock, generation):
                    # exc_info 必须保留:handler 自己抛的异常(如场景名不在列表)
                    # 也从这里出去,没有栈会被误报成纯连接问题,无从排查。
                    logger.warning("simulator connection lost: %s", e, exc_info=True)
                    try:
                        self.on_msg_recv({"msg_type": "aborted"})
                    except Exception:
                        logger.exception("simulator disconnect callback failed")
                self._stop_session(sock, generation)
                break
