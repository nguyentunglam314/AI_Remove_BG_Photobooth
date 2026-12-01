"""Quản lý tiến trình Hot-Daemon qua Win32 API (nhẹ, không nháy cửa sổ CMD).

TUÂN THỦ QUY TẮC 1 & 6: 100% Python Stdlib, không dùng CreateFileW lặp trên thư mục input/
để tránh kích hoạt Antivirus MiniFilter trên các máy cấu hình thấp.
"""

from __future__ import annotations

import ctypes
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Sequence

from core.config import AppPaths

_PROCESS_QUERY_LIMITED_INFORMATION: int = 0x1000
_PROCESS_TERMINATE: int = 0x0001
_STILL_ACTIVE: int = 259

_CREATE_NEW_PROCESS_GROUP: int = 0x00000200
_CREATE_NO_WINDOW: int = 0x08000000
_STARTF_USESHOWWINDOW: int = 0x00000001
_SW_HIDE: int = 0

if os.name == "nt":
    _KERNEL32 = ctypes.windll.kernel32
    _KERNEL32.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
    _KERNEL32.OpenProcess.restype = ctypes.c_void_p
    _KERNEL32.GetExitCodeProcess.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
    _KERNEL32.GetExitCodeProcess.restype = ctypes.c_int
    _KERNEL32.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    _KERNEL32.TerminateProcess.restype = ctypes.c_int
    _KERNEL32.CloseHandle.argtypes = [ctypes.c_void_p]
    _KERNEL32.CloseHandle.restype = ctypes.c_int


class ProcessManager:
    """Quản lý vòng đời PID, bật ngầm tiến trình ẩn và dọn file trạng thái."""

    @staticmethod
    def is_pid_alive(pid: int) -> bool:
        """Kiểm tra PID còn đang chạy thực sự trên HĐH hay không."""
        if pid <= 0:
            return False

        if os.name == "nt":
            handle = _KERNEL32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, 0, int(pid))
            if not handle:
                return False
            try:
                exit_code = ctypes.c_ulong(0)
                ok = _KERNEL32.GetExitCodeProcess(handle, ctypes.byref(exit_code))
                return bool(ok and exit_code.value == _STILL_ACTIVE)
            finally:
                _KERNEL32.CloseHandle(handle)

        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    @staticmethod
    def terminate_pid(pid: int) -> bool:
        """Buộc dừng tiến trình khi quá hạn dừng mềm."""
        if pid <= 0:
            return False

        if os.name == "nt":
            handle = _KERNEL32.OpenProcess(_PROCESS_TERMINATE, 0, int(pid))
            if not handle:
                return False
            try:
                return bool(_KERNEL32.TerminateProcess(handle, 1))
            finally:
                _KERNEL32.CloseHandle(handle)

        try:
            os.kill(pid, signal.SIGTERM)
            return True
        except OSError:
            return False

    @classmethod
    def read_active_pid(cls) -> int | None:
        """Đọc PID của Daemon đang chạy; tự động dọn sạch file rác nếu PID đã chết."""
        pid: int | None = None

        if AppPaths.IPC_FILE.is_file():
            try:
                data = json.loads(AppPaths.IPC_FILE.read_text(encoding="utf-8"))
                pid = int(data.get("pid", 0))
            except Exception:
                pid = None

        if not pid and AppPaths.PID_FILE.is_file():
            try:
                pid = int(AppPaths.PID_FILE.read_text(encoding="utf-8").strip())
            except Exception:
                pid = None

        if pid and cls.is_pid_alive(pid):
            return pid

        if pid is not None or AppPaths.PID_FILE.exists() or AppPaths.IPC_FILE.exists():
            cls.cleanup_state_files()
        return None

    @staticmethod
    def write_pid_file(pid: int) -> None:
        """Ghi nguyên tử PID hiện tại ra logs/service.pid."""
        AppPaths.ensure_runtime_dirs()
        tmp = AppPaths.PID_FILE.with_suffix(".pid.tmp")
        tmp.write_text(f"{pid}\n", encoding="utf-8")
        tmp.replace(AppPaths.PID_FILE)

    @staticmethod
    def cleanup_state_files() -> None:
        """Dọn sạch các file trạng thái runtime trong logs/."""
        for fpath in (AppPaths.PID_FILE, AppPaths.IPC_FILE, AppPaths.STOP_FLAG_FILE):
            try:
                fpath.unlink(missing_ok=True)
            except OSError:
                pass

    @classmethod
    def spawn_hidden_daemon(cls, extra_args: Sequence[str] | None = None) -> int:
        """Khởi chạy tiến trình Hot-Daemon chạy ngầm ẩn hoàn toàn cửa sổ console."""
        AppPaths.ensure_runtime_dirs()
        try:
            AppPaths.STOP_FLAG_FILE.unlink(missing_ok=True)
        except OSError:
            pass

        if AppPaths.IS_FROZEN:
            cmd = [str(Path(sys.executable).resolve()), "--daemon-worker"]
        else:
            py_exe = Path(sys.executable).resolve()
            pythonw = py_exe.with_name("pythonw.exe")
            runner = pythonw if (os.name == "nt" and pythonw.is_file()) else py_exe
            main_script = AppPaths.BASE_DIR / "main.py"
            cmd = [str(runner), str(main_script), "--daemon-worker"]

        if extra_args:
            cmd.extend(extra_args)

        kwargs: dict = {
            "cwd": str(AppPaths.BASE_DIR),
            "stdin": subprocess.DEVNULL,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
            "close_fds": True,
        }

        if os.name == "nt":
            startupinfo = subprocess.STARTUPINFO()
            startupinfo.dwFlags |= _STARTF_USESHOWWINDOW
            startupinfo.wShowWindow = _SW_HIDE
            kwargs["startupinfo"] = startupinfo
            kwargs["creationflags"] = _CREATE_NEW_PROCESS_GROUP | _CREATE_NO_WINDOW
        else:
            kwargs["start_new_session"] = True

        proc = subprocess.Popen(cmd, **kwargs)
        return int(proc.pid)

    @classmethod
    def request_stop_flag(cls) -> None:
        """Tạo file cờ báo hiệu dừng mềm cho Daemon."""
        AppPaths.ensure_runtime_dirs()
        AppPaths.STOP_FLAG_FILE.write_text(str(time.time()), encoding="utf-8")
