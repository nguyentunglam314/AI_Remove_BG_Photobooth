"""Giao thức Hot-IPC nội bộ qua TCP 127.0.0.1 cổng động (< 1ms).

100% Python Stdlib, TCP_NODELAY, xác thực token nội bộ,
đẩy IpcJob vào hàng đợi đơn luồng để bảo vệ tuyệt đối phiên ONNX Runtime.
"""

from __future__ import annotations

import json
import queue
import secrets
import socket
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from core.config import AppPaths


@dataclass(slots=True)
class IpcJob:
    """Một yêu cầu IPC được đóng gói để luồng chính của Daemon xử lý tuần tự."""

    payload: dict[str, Any]
    done_event: threading.Event = field(default_factory=threading.Event)
    response: dict[str, Any] = field(default_factory=dict)


class HotIpcServer:
    """Máy chủ TCP cục bộ cổng động nhận lệnh điều khiển và tác vụ lẻ."""

    def __init__(self, work_queue: queue.Queue[IpcJob]) -> None:
        self.work_queue: queue.Queue[IpcJob] = work_queue
        self.token: str = secrets.token_hex(16)
        self.host: str = "127.0.0.1"
        self.port: int = 0
        self._sock: socket.socket | None = None
        self._accept_thread: threading.Thread | None = None
        self._running: threading.Event = threading.Event()

    def start(self, metadata: dict[str, Any] | None = None) -> int:
        """Mở cổng động trên 127.0.0.1 và ghi nguyên tử thông tin kết nối ra service_ipc.json."""
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        srv.bind((self.host, 0))
        srv.listen(16)
        srv.settimeout(0.5)

        self._sock = srv
        self.port = int(srv.getsockname()[1])
        self._running.set()

        self.write_ipc_metadata(metadata or {})

        self._accept_thread = threading.Thread(
            target=self._accept_loop,
            name="HotIpcAcceptThread",
            daemon=True,
        )
        self._accept_thread.start()
        return self.port

    def write_ipc_metadata(self, extra: dict[str, Any]) -> None:
        """Ghi nguyên tử thông tin IPC ra logs/service_ipc.json."""
        AppPaths.ensure_runtime_dirs()
        info: dict[str, Any] = {
            "pid": extra.get("pid"),
            "host": self.host,
            "port": self.port,
            "token": self.token,
            "model": extra.get("model", ""),
            "device": extra.get("device", ""),
            "filter_type": extra.get("filter_type", 0),
            "trim": extra.get("trim", 1),
            "batch_mode": extra.get("batch_mode", 0),
            "started_at": extra.get("started_at", ""),
        }
        tmp = AppPaths.IPC_FILE.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(AppPaths.IPC_FILE)

    def _accept_loop(self) -> None:
        assert self._sock is not None
        while self._running.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break

            client_thread = threading.Thread(
                target=self._handle_client,
                args=(conn,),
                daemon=True,
            )
            client_thread.start()

    def _handle_client(self, conn: socket.socket) -> None:
        with conn:
            try:
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                conn.settimeout(5.0)
                raw_chunks: list[bytes] = []
                while True:
                    chunk = conn.recv(65536)
                    if not chunk:
                        break
                    raw_chunks.append(chunk)
                    if b"\n" in chunk:
                        break

                if not raw_chunks:
                    return
                line = b"".join(raw_chunks).split(b"\n", 1)[0].decode("utf-8")
                req = json.loads(line)
                if not isinstance(req, dict) or req.get("token") != self.token:
                    resp = {"ok": False, "status": 403, "error": "Invalid IPC token"}
                else:
                    job = IpcJob(payload=req)
                    self.work_queue.put(job)
                    # Tác vụ xử lý ảnh độ phân giải cao trên CPU có thể mất vài giây
                    timeout_sec = float(req.get("timeout", 60.0))
                    if job.done_event.wait(timeout=timeout_sec):
                        resp = job.response
                    else:
                        resp = {"ok": False, "status": 504, "error": "Daemon job timed out"}
            except Exception as exc:
                resp = {"ok": False, "status": 500, "error": str(exc)}

            try:
                encoded = (json.dumps(resp, ensure_ascii=False) + "\n").encode("utf-8")
                conn.sendall(encoded)
            except OSError:
                pass

    def stop(self) -> None:
        """Đóng socket máy chủ IPC an toàn."""
        self._running.clear()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        if self._accept_thread is not None and self._accept_thread.is_alive():
            self._accept_thread.join(timeout=1.5)


class HotIpcClient:
    """Trình khách TCP kết nối tới Hot-Daemon đang chạy qua service_ipc.json."""

    @staticmethod
    def load_endpoint() -> dict[str, Any] | None:
        if not AppPaths.IPC_FILE.is_file():
            return None
        try:
            data = json.loads(AppPaths.IPC_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("port") and data.get("token"):
                return data
        except Exception:
            return None
        return None

    @classmethod
    def send_request(
        cls,
        payload: dict[str, Any],
        connect_timeout: float = 0.5,
        read_timeout: float = 65.0,
    ) -> dict[str, Any] | None:
        """Gửi bản tin NDJSON tới Daemon; trả về None nếu Daemon chưa bật."""
        endpoint = cls.load_endpoint()
        if endpoint is None:
            return None

        host = str(endpoint.get("host", "127.0.0.1"))
        port = int(endpoint["port"])
        message = dict(payload)
        message["token"] = str(endpoint["token"])
        message.setdefault("timeout", max(5.0, read_timeout - 2.0))

        try:
            with socket.create_connection((host, port), timeout=connect_timeout) as sock:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                sock.settimeout(read_timeout)
                wire = (json.dumps(message, ensure_ascii=False) + "\n").encode("utf-8")
                sock.sendall(wire)

                chunks: list[bytes] = []
                while True:
                    data = sock.recv(65536)
                    if not data:
                        break
                    chunks.append(data)
                    if b"\n" in data:
                        break
                if not chunks:
                    return None
                line = b"".join(chunks).split(b"\n", 1)[0].decode("utf-8")
                parsed = json.loads(line)
                return parsed if isinstance(parsed, dict) else None
        except OSError:
            return None
        except Exception:
            return None

    @classmethod
    def wait_until_ready(cls, max_wait_sec: float = 12.0, poll_sec: float = 0.05) -> bool:
        """Đợi cổng IPC của Daemon sẵn sàng phản hồi sau khi vừa Auto-Spawn."""
        deadline = time.perf_counter() + max_wait_sec
        while time.perf_counter() < deadline:
            resp = cls.send_request({"cmd": "ping"}, connect_timeout=0.25, read_timeout=2.0)
            if resp and resp.get("ok"):
                return True
            time.sleep(poll_sec)
        return False
