"""Bộ điều khiển lệnh CLI 3 tầng (Hot-IPC -> Auto-Spawn -> In-Process Fallback).

Chuyên trách duy nhất việc xử lý các lệnh từ người dùng/phần mềm gọi qua CLI:
`--start`, `--stop`, `--status` và `--photo` (100% Python Stdlib ở mức module).
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from core.config import AppPaths, ConfigManager, PathResolver, configure_logger
from core.ipc_transport import HotIpcClient
from core.process_manager import ProcessManager


class RemoveBgCommandController:
    """Thực thi các tác vụ quản trị Daemon và tách nền lẻ qua CLI."""

    @classmethod
    def start_daemon_from_args(cls, args: argparse.Namespace) -> int:
        """Chuyển đổi các cờ CLI thành danh sách đối số và khởi chạy Daemon ngầm."""
        extra: list[str] = []
        if args.input is not None:
            extra.extend(["--input", str(args.input.expanduser().resolve())])
        if args.output is not None:
            extra.extend(["--output", str(args.output.expanduser().resolve())])
        if args.batch_mode is not None:
            extra.extend(["--batch-mode", str(args.batch_mode)])
        if args.device is not None:
            extra.extend(["--device", args.device])
        if args.idle_unload is not None:
            extra.extend(["--idle-unload", str(args.idle_unload)])
        return cls.start_daemon(extra_args=extra)

    @staticmethod
    def start_daemon(extra_args: list[str] | None = None) -> int:
        """Khởi động tiến trình Hot-Daemon ngầm (nếu chưa chạy) và đợi sẵn sàng."""
        active_pid = ProcessManager.read_active_pid()
        if active_pid is not None:
            resp = HotIpcClient.send_request({"cmd": "status"}, connect_timeout=0.5, read_timeout=3.0)
            if resp and resp.get("ok"):
                print(
                    f"[OK] Hot-Daemon đã chạy sẵn (PID={active_pid}, Model={resp.get('active_model')}, "
                    f"Backend={resp.get('active_backend')})."
                )
                return 0

        pid = ProcessManager.spawn_hidden_daemon(extra_args=extra_args)
        print(f"Đang khởi chạy Hot-Daemon ngầm (PID={pid})...", flush=True)

        deadline = time.perf_counter() + 90.0
        while time.perf_counter() < deadline:
            real_pid = ProcessManager.read_active_pid()
            if not ProcessManager.is_pid_alive(pid) and real_pid is None:
                print(f"[LỖI] Tiến trình ngầm (PID={pid}) đã thoát sớm. Xem logs/service.log.")
                return 1

            resp = HotIpcClient.send_request({"cmd": "status"}, connect_timeout=0.3, read_timeout=3.0)
            if resp and resp.get("ok"):
                shown_pid = resp.get("pid", real_pid or pid)
                print(
                    f"[OK] Hot-Daemon sẵn sàng! PID={shown_pid} | Model={resp.get('active_model')} | "
                    f"Backend={resp.get('active_backend')} | Đang quét ngầm: {resp.get('input_dir')}"
                )
                return 0

            ipc_meta = HotIpcClient.load_endpoint()
            if real_pid is not None and ipc_meta is not None and ipc_meta.get("model"):
                time.sleep(0.2)
                resp_retry = HotIpcClient.send_request({"cmd": "status"}, connect_timeout=0.3, read_timeout=2.0)
                if resp_retry and resp_retry.get("ok"):
                    print(
                        f"[OK] Hot-Daemon sẵn sàng! PID={resp_retry.get('pid', real_pid)} | "
                        f"Model={resp_retry.get('active_model')} | Backend={resp_retry.get('active_backend')} | "
                        f"Đang quét ngầm: {resp_retry.get('input_dir')}"
                    )
                    return 0
                print(
                    f"[OK] Hot-Daemon sẵn sàng (Folder Watcher Mode)! PID={real_pid} | "
                    f"Model={ipc_meta.get('model')} | Backend={ipc_meta.get('device')}"
                )
                return 0
            time.sleep(0.1)

        print(f"[CẢNH BÁO] Daemon (PID={pid}) vẫn đang nạp/tải model. Xem tiến độ tại logs/service.log.")
        return 0

    @staticmethod
    def stop_daemon() -> int:
        """Dừng an toàn tiến trình Hot-Daemon đang chạy ngầm."""
        active_pid = ProcessManager.read_active_pid()
        if active_pid is None:
            ProcessManager.cleanup_state_files()
            print("[OK] Hot-Daemon hiện không chạy.")
            return 0

        ProcessManager.request_stop_flag()
        HotIpcClient.send_request({"cmd": "stop"}, connect_timeout=0.4, read_timeout=3.0)

        deadline = time.perf_counter() + 15.0
        while time.perf_counter() < deadline:
            if not ProcessManager.is_pid_alive(active_pid):
                ProcessManager.cleanup_state_files()
                print(f"[OK] Đã dừng an toàn Hot-Daemon (PID={active_pid}).")
                return 0
            time.sleep(0.1)

        ProcessManager.terminate_pid(active_pid)
        time.sleep(0.25)
        ProcessManager.cleanup_state_files()
        print(f"[OK] Đã buộc dừng Hot-Daemon (PID={active_pid}).")
        return 0

    @staticmethod
    def status_daemon() -> int:
        """In thông tin trạng thái hoạt động và cấu hình hiện hành dưới dạng JSON."""
        cfg, _ = ConfigManager(AppPaths.CONFIG_FILE).get_config()
        active_pid = ProcessManager.read_active_pid()

        if active_pid is not None:
            resp = HotIpcClient.send_request({"cmd": "status"}, connect_timeout=0.5, read_timeout=4.0)
            if resp and resp.get("ok"):
                print(json.dumps(resp, indent=2, ensure_ascii=False))
                return 0

            ipc_meta = HotIpcClient.load_endpoint() or {}
            fallback_running = {
                "ok": True,
                "status": 200,
                "running": True,
                "ipc_reachable": False,
                "pid": active_pid,
                "started_at": ipc_meta.get("started_at", ""),
                "input_dir": str(AppPaths.INPUT_DIR),
                "output_dir": str(AppPaths.OUTPUT_DIR),
                "config_file": str(AppPaths.CONFIG_FILE),
                "model_loaded": bool(ipc_meta.get("model")),
                "active_model": ipc_meta.get("model", ""),
                "active_backend": ipc_meta.get("device", ""),
                "config": cfg.to_public_dict(),
            }
            print(json.dumps(fallback_running, indent=2, ensure_ascii=False))
            return 0

        offline_info = {
            "ok": True,
            "status": 200,
            "running": False,
            "pid": None,
            "input_dir": str(AppPaths.INPUT_DIR),
            "output_dir": str(AppPaths.OUTPUT_DIR),
            "config_file": str(AppPaths.CONFIG_FILE),
            "config": cfg.to_public_dict(),
        }
        print(json.dumps(offline_info, indent=2, ensure_ascii=False))
        return 0

    @classmethod
    def execute_photo(
        cls,
        photo_spec: str,
        output_dir: Path | None = None,
        filter_type: int | None = None,
        trim: int | None = None,
        device: str | None = None,
    ) -> int:
        """Tách nền 1 ảnh chỉ định theo cơ chế 3 tầng (Hot-IPC -> Auto-Spawn -> Fallback trực tiếp)."""
        t0 = time.perf_counter()
        try:
            photo_path = PathResolver.resolve_photo(photo_spec)
        except FileNotFoundError as err:
            print(f"[LỖI] {err}")
            return 1

        target_out = (output_dir or AppPaths.OUTPUT_DIR).expanduser().resolve()
        payload: dict[str, Any] = {
            "cmd": "process_photo",
            "photo_path": str(photo_path),
            "output_dir": str(target_out),
            "filter_type": filter_type,
            "trim": trim,
            "device": device,
        }

        # Tầng 1: Gửi qua Hot-IPC nếu Daemon đang chạy sẵn
        resp = HotIpcClient.send_request(payload, connect_timeout=0.3, read_timeout=90.0)

        # Tầng 2: Tự động bật Daemon ngầm nếu chưa chạy
        if resp is None:
            spawn_args = ["--device", device] if device else []
            pid = ProcessManager.spawn_hidden_daemon(extra_args=spawn_args)
            if HotIpcClient.wait_until_ready(max_wait_sec=20.0, poll_sec=0.05):
                resp = HotIpcClient.send_request(payload, connect_timeout=0.5, read_timeout=90.0)
            elif ProcessManager.is_pid_alive(pid) and HotIpcClient.wait_until_ready(max_wait_sec=70.0, poll_sec=0.2):
                resp = HotIpcClient.send_request(payload, connect_timeout=0.5, read_timeout=90.0)

        if resp is not None:
            if resp.get("ok"):
                total_ms = (time.perf_counter() - t0) * 1000.0
                print(
                    f"[OK] {photo_path.name} -> {resp['output_file']} "
                    f"(Engine: {resp['processing_time_ms']} ms | Toàn trình CLI: {total_ms:.1f} ms)"
                )
                return 0
            print(f"[LỖI] Daemon báo lỗi khi xử lý {photo_path.name}: {resp.get('error')}")
            return 1

        # Tầng 3: Chạy dự phòng trực tiếp trong tiến trình hiện tại nếu socket bị chặn
        return cls._run_in_process_fallback(photo_path, target_out, filter_type, trim, device)

    @staticmethod
    def _run_in_process_fallback(
        photo_path: Path,
        output_dir: Path,
        filter_type: int | None,
        trim: int | None,
        device: str | None,
    ) -> int:
        logger = configure_logger("photobooth_fallback")
        cfg, _ = ConfigManager(AppPaths.CONFIG_FILE).get_config(logger)
        if filter_type is not None:
            cfg = replace(cfg, filter_type=1 if int(filter_type) == 1 else 0)
        if trim is not None:
            cfg = replace(cfg, trim=1 if int(trim) != 0 else 0)
        if device:
            cfg = replace(cfg, device=device.lower())

        from remove_bg_engine import RemoveBgEngine

        engine = RemoveBgEngine(logger=logger)
        try:
            res = engine.process_image_file(src_path=photo_path, output_dir=output_dir, config=cfg)
            print(f"[OK-FALLBACK] {photo_path.name} -> {res['output_file']} ({res['processing_time_ms']} ms)")
            return 0
        except Exception as exc:
            print(f"[LỖI] Không thể xử lý ảnh ở chế độ Fallback: {exc}")
            return 1
        finally:
            engine.unload_model()
