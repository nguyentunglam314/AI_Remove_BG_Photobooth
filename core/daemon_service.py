"""Dịch vụ Hot-Daemon quét liên tục thư mục input/, Hot-Reload config.json và xử lý 3 tầng CLI.

Hỗ trợ 2 chế độ quét input/ theo `batch_mode` trong config.json:
- `batch_mode = 0` (Đơn ảnh tức thì): Quét mỗi ~50ms + kiểm tra khóa đóng file Win32 (< 0.02ms),
  lọc ngay lập tức từng ảnh vừa đóng file xong (tiết kiệm >1.1 giây chờ đợi).
- `batch_mode = 1` (Theo lô): Đợi cửa sổ gom lô (~0.8s) để chốt và xử lý tuần tự cả lô.
"""

from __future__ import annotations

import json
import os
import queue
import signal
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

from core.config import (
    AppPaths,
    ConfigManager,
    PathResolver,
    PhotoboothConfig,
    configure_logger,
)
from core.ipc_transport import HotIpcClient, HotIpcServer, IpcJob
from core.process_manager import ProcessManager

MAX_WRITE_RETRIES: int = 15
MAX_STAGNANT_DECODE_RETRIES: int = 3


class HotDaemonService:
    """Tiến trình giữ nóng Model AI, quét liên tục thư mục input/ và phục vụ IPC."""

    def __init__(
        self,
        input_dir: Path | None = None,
        output_dir: Path | None = None,
        device_override: str | None = None,
        idle_unload_override: int | None = None,
        batch_mode_override: int | None = None,
    ) -> None:
        self.logger = configure_logger("photobooth_daemon")
        self.config_manager = ConfigManager(AppPaths.CONFIG_FILE)

        raw_in = input_dir or AppPaths.INPUT_DIR
        raw_out = output_dir or AppPaths.OUTPUT_DIR
        self.input_dir, self.output_dir = PathResolver.validate_io_dirs(raw_in, raw_out)

        self.device_override = device_override
        self.idle_unload_override = idle_unload_override
        self.batch_mode_override = batch_mode_override

        self.work_queue: queue.Queue[IpcJob] = queue.Queue()
        self.ipc_server = HotIpcServer(self.work_queue)

        self._stop_requested: bool = False
        self._started_at_iso: str = ""
        self._started_mono: float = 0.0

        self._processed_identities: set[tuple[str, int, int]] = set()
        self._stable_tracker: dict[str, tuple[tuple[str, int, int], float]] = {}
        self._retry_tracker: dict[str, tuple[tuple[str, int, int], int, int]] = {}
        self._batch_count: int = 0
        self._totals: dict[str, int] = {"ok": 0, "fail": 0}

    def _effective_config(self) -> tuple[PhotoboothConfig, bool]:
        cfg, changed = self.config_manager.get_config(self.logger)
        if self.device_override is not None and cfg.device != self.device_override:
            cfg = replace(cfg, device=self.device_override)
        if self.idle_unload_override is not None and cfg.idle_unload != self.idle_unload_override:
            cfg = replace(cfg, idle_unload=self.idle_unload_override)
        if self.batch_mode_override is not None and cfg.batch_mode != self.batch_mode_override:
            cfg = replace(cfg, batch_mode=self.batch_mode_override)
        return cfg, changed

    def _install_signal_handlers(self) -> None:
        def _handle_sig(_signum: int, _frame: Any) -> None:
            self._stop_requested = True

        for sig_name in ("SIGINT", "SIGTERM"):
            sig = getattr(signal, sig_name, None)
            if sig is not None:
                try:
                    signal.signal(sig, _handle_sig)
                except ValueError:
                    pass

    def _snapshot_existing_inputs(self, keep_mask_normcase: str | None) -> int:
        """Quét siêu nhẹ các ảnh có sẵn lúc bật bằng os.scandir (0 syscall phụ trên Windows)."""
        ignored_count = 0
        supported = AppPaths.SUPPORTED_EXTS
        try:
            with os.scandir(self.input_dir) as it:
                for entry in it:
                    try:
                        if not entry.is_file():
                            continue
                        dot_idx = entry.name.rfind(".")
                        if dot_idx < 0 or entry.name[dot_idx:].lower() not in supported:
                            continue
                        norm_p = os.path.normcase(entry.path)
                        if keep_mask_normcase and norm_p == keep_mask_normcase:
                            continue
                        st = entry.stat()
                        self._processed_identities.add((norm_p, int(st.st_size), int(st.st_mtime_ns)))
                        ignored_count += 1
                    except OSError:
                        continue
        except OSError:
            pass
        return ignored_count

    def _scan_ready_inputs(
        self,
        cfg: PhotoboothConfig,
    ) -> list[tuple[Path, tuple[str, int, int]]]:
        """Quét không chặn thư mục input/ bằng os.scandir (~0.0% CPU ngay cả trên máy cấu hình yếu)."""
        ready: list[tuple[Path, tuple[str, int, int]]] = []
        now = time.monotonic()
        seen_keys: set[str] = set()
        quiet_target = cfg.effective_quiet_seconds
        supported = AppPaths.SUPPORTED_EXTS

        keep_mask_norm: str | None = None
        if cfg.keep_mask:
            km = Path(cfg.keep_mask).expanduser()
            keep_mask_norm = os.path.normcase(str((km if km.is_absolute() else (AppPaths.BASE_DIR / km)).resolve()))

        candidates: list[tuple[str, str, tuple[str, int, int]]] = []
        try:
            with os.scandir(self.input_dir) as it:
                for entry in it:
                    try:
                        if not entry.is_file():
                            continue
                        dot_idx = entry.name.rfind(".")
                        if dot_idx < 0 or entry.name[dot_idx:].lower() not in supported:
                            continue
                        norm_p = os.path.normcase(entry.path)
                        if keep_mask_norm and norm_p == keep_mask_norm:
                            continue
                        st = entry.stat()
                        if st.st_size <= 0:
                            continue
                        ident = (norm_p, int(st.st_size), int(st.st_mtime_ns))
                        candidates.append((entry.name, entry.path, ident))
                    except OSError:
                        continue
        except OSError:
            return ready

        candidates.sort(key=lambda item: item[0])

        for _name, full_path, identity in candidates:
            key = identity[0]
            seen_keys.add(key)

            if identity in self._processed_identities:
                self._stable_tracker.pop(key, None)
                continue

            prev = self._stable_tracker.get(key)
            if prev is None or prev[0] != identity:
                self._stable_tracker[key] = (identity, now)
                continue

            if now - prev[1] >= quiet_target:
                ready.append((Path(full_path), identity))
                if cfg.batch_mode == 0:
                    break

        if len(self._stable_tracker) > len(seen_keys):
            stale_keys = [k for k in self._stable_tracker if k not in seen_keys]
            for k in stale_keys:
                self._stable_tracker.pop(k, None)
                self._retry_tracker.pop(k, None)

        return ready

    def _sync_ipc_metadata(self, engine: Any, cfg: PhotoboothConfig) -> None:
        self.ipc_server.write_ipc_metadata(
            {
                "pid": os.getpid(),
                "model": engine.active_model_name,
                "device": engine.active_backend_name,
                "filter_type": cfg.filter_type,
                "trim": cfg.trim,
                "batch_mode": cfg.batch_mode,
                "started_at": self._started_at_iso,
            }
        )

    def _build_status_payload(self, engine: Any, cfg: PhotoboothConfig) -> dict[str, Any]:
        return {
            "ok": True,
            "status": 200,
            "running": True,
            "pid": os.getpid(),
            "started_at": self._started_at_iso,
            "uptime_sec": round(time.monotonic() - self._started_mono, 1),
            "input_dir": str(self.input_dir),
            "output_dir": str(self.output_dir),
            "config_file": str(self.config_manager.config_path),
            "model_loaded": engine.is_loaded,
            "active_model": engine.active_model_name,
            "active_backend": engine.active_backend_name,
            "config": cfg.to_public_dict(),
            "totals": dict(self._totals),
        }

    def _handle_ipc_job(
        self,
        job: IpcJob,
        engine: Any,
        file_identity_fn: Any,
    ) -> None:
        cmd = str(job.payload.get("cmd", "")).strip().lower()
        cfg, _ = self._effective_config()

        try:
            if cmd == "ping":
                job.response = {"ok": True, "status": 200, "pid": os.getpid()}
            elif cmd == "status":
                job.response = self._build_status_payload(engine, cfg)
            elif cmd == "stop":
                self._stop_requested = True
                job.response = {"ok": True, "status": 200, "message": "Daemon đang dừng an toàn."}
            elif cmd == "process_photo":
                photo_path = Path(str(job.payload["photo_path"])).resolve()
                out_dir = Path(str(job.payload.get("output_dir") or self.output_dir)).resolve()

                job_cfg = cfg
                if job.payload.get("filter_type") is not None:
                    job_cfg = replace(job_cfg, filter_type=1 if int(job.payload["filter_type"]) == 1 else 0)
                if job.payload.get("trim") is not None:
                    job_cfg = replace(job_cfg, trim=1 if int(job.payload["trim"]) != 0 else 0)
                if job.payload.get("device"):
                    job_cfg = replace(job_cfg, device=str(job.payload["device"]).lower())

                try:
                    ident = file_identity_fn(photo_path)
                except OSError:
                    ident = None

                result = engine.process_image_file(
                    src_path=photo_path,
                    output_dir=out_dir,
                    config=job_cfg,
                    expected_identity=None,
                )
                if ident is not None and photo_path.parent == self.input_dir:
                    self._processed_identities.add(ident)
                self._totals["ok"] += 1
                self.logger.info(
                    "[IPC] OK  %s -> %s (%.1f ms | filter_type=%d | trim=%d)",
                    photo_path.name,
                    Path(result["output_file"]).name,
                    result["processing_time_ms"],
                    job_cfg.filter_type,
                    job_cfg.trim,
                )
                job.response = result
            else:
                job.response = {"ok": False, "status": 400, "error": f"Unknown IPC command: {cmd}"}
        except Exception as exc:
            self._totals["fail"] += 1
            self.logger.error("[IPC] Lỗi xử lý lệnh '%s': %s", cmd, exc)
            job.response = {"ok": False, "status": 500, "error": str(exc)}
        finally:
            job.done_event.set()

    def _drain_ipc_queue(self, engine: Any, file_identity_fn: Any) -> None:
        while True:
            try:
                job = self.work_queue.get_nowait()
            except queue.Empty:
                break
            self._handle_ipc_job(job, engine, file_identity_fn)
            if self._stop_requested:
                break

    def run_forever(self) -> int:
        """Khởi chạy vòng lặp chính của Hot-Daemon & Folder Watcher."""
        existing_pid = ProcessManager.read_active_pid()
        if existing_pid is not None and existing_pid != os.getpid():
            self.logger.info("Hot-Daemon đã đang chạy sẵn (PID=%d).", existing_pid)
            return 0

        self.input_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        AppPaths.STOP_FLAG_FILE.unlink(missing_ok=True)
        ProcessManager.write_pid_file(os.getpid())
        self._install_signal_handlers()

        self._started_at_iso = datetime.now().isoformat(timespec="seconds")
        self._started_mono = time.monotonic()

        from remove_bg_engine import InputNotReadyError, RemoveBgEngine, file_identity

        engine = RemoveBgEngine(logger=self.logger)

        try:
            cfg, _ = self._effective_config()

            keep_mask_norm: str | None = None
            if cfg.keep_mask:
                km = Path(cfg.keep_mask).expanduser()
                keep_mask_norm = os.path.normcase(
                    str((km if km.is_absolute() else (AppPaths.BASE_DIR / km)).resolve())
                )

            ignored = self._snapshot_existing_inputs(keep_mask_norm)

            self.logger.info("==========================================================")
            self.logger.info("KHỞI ĐỘNG %s (PID=%d)", AppPaths.APP_NAME, os.getpid())
            self.logger.info("Thư mục theo dõi (input) : %s", self.input_dir)
            self.logger.info("Thư mục kết quả (output) : %s", self.output_dir)
            self.logger.info("Tệp cấu hình (Hot-Reload): %s", self.config_manager.config_path)
            self.logger.info(
                "Cấu hình ban đầu         : filter_type=%d, trim=%d (padding=%dpx), batch_mode=%d (%s)",
                cfg.filter_type,
                cfg.trim,
                cfg.trim_padding,
                cfg.batch_mode,
                "Đơn ảnh tức thì" if cfg.batch_mode == 0 else "Theo lô",
            )
            if ignored > 0:
                self.logger.info(
                    "Bỏ qua %d ảnh có sẵn lúc khởi động; chỉ lọc ảnh mới thêm hoặc ghi đè.",
                    ignored,
                )

            # Nạp và làm nóng sẵn shader DirectX 12 ngay khi bật để ảnh đầu tiên chạy ở tốc độ đỉnh
            engine.preload_both_if_configured(cfg)

            ipc_port = self.ipc_server.start(
                {
                    "pid": os.getpid(),
                    "model": engine.active_model_name,
                    "device": engine.active_backend_name,
                    "filter_type": cfg.filter_type,
                    "trim": cfg.trim,
                    "batch_mode": cfg.batch_mode,
                    "started_at": self._started_at_iso,
                }
            )
            self.logger.info("Hot-IPC sẵn sàng tại 127.0.0.1:%d | Đang quét liên tục input/...", ipc_port)
            self.logger.info("==========================================================")

            while not self._stop_requested:
                if AppPaths.STOP_FLAG_FILE.exists():
                    self.logger.info("Nhận tín hiệu dừng từ .stop_service.")
                    break

                self._drain_ipc_queue(engine, file_identity)
                if self._stop_requested:
                    break

                cfg, cfg_changed = self._effective_config()
                if cfg_changed:
                    if cfg.idle_unload == 0:
                        engine.ensure_loaded(cfg, warmup=True)
                    self._sync_ipc_metadata(engine, cfg)

                ready_items = self._scan_ready_inputs(cfg)
                if ready_items:
                    is_batch = cfg.batch_mode == 1
                    self._batch_count += 1
                    batch_ok = 0
                    batch_fail = 0
                    total_in_batch = len(ready_items)

                    if is_batch:
                        self.logger.info(
                            "[LÔ %d] Đã chốt %d ảnh ổn định; bắt đầu lọc tuần tự...",
                            self._batch_count,
                            total_in_batch,
                        )

                    for idx, (src_path, expected_ident) in enumerate(ready_items, 1):
                        if self._stop_requested or AppPaths.STOP_FLAG_FILE.exists():
                            self._stop_requested = True
                            break

                        self._drain_ipc_queue(engine, file_identity)
                        if self._stop_requested:
                            break

                        cfg, _ = self._effective_config()
                        path_key = expected_ident[0]

                        try:
                            prev_backend = engine.active_backend_name
                            res = engine.process_image_file(
                                src_path=src_path,
                                output_dir=self.output_dir,
                                config=cfg,
                                expected_identity=expected_ident,
                            )
                            if engine.active_backend_name != prev_backend:
                                self._sync_ipc_metadata(engine, cfg)

                            self._processed_identities.add(expected_ident)
                            self._stable_tracker.pop(path_key, None)
                            self._retry_tracker.pop(path_key, None)
                            batch_ok += 1
                            self._totals["ok"] += 1

                            prefix = f"[{idx}/{total_in_batch}]" if is_batch else "[ẢNH MỚI]"
                            self.logger.info(
                                "%s OK  %s -> %s (%dx%d -> %dx%d | %.2fs | filter=%d | trim=%d)",
                                prefix,
                                src_path.name,
                                Path(res["output_file"]).name,
                                res["orig_size"][0],
                                res["orig_size"][1],
                                res["output_size"][0],
                                res["output_size"][1],
                                res["processing_time_ms"] / 1000.0,
                                res["filter_type"],
                                res["trim"],
                            )
                        except InputNotReadyError as not_ready_err:
                            prev_retry = self._retry_tracker.get(path_key)
                            if prev_retry is None:
                                total_r, stag_r = 1, 1
                            else:
                                prev_ident, prev_total, prev_stag = prev_retry
                                total_r = prev_total + 1
                                stag_r = (prev_stag + 1) if prev_ident == expected_ident else 1

                            if total_r >= MAX_WRITE_RETRIES or stag_r >= MAX_STAGNANT_DECODE_RETRIES:
                                self._processed_identities.add(expected_ident)
                                self._stable_tracker.pop(path_key, None)
                                self._retry_tracker.pop(path_key, None)
                                batch_fail += 1
                                self._totals["fail"] += 1
                                self.logger.error(
                                    "LỖI %s: Tệp ảnh lỗi hoặc không hoàn tất sau %d lần thử (%s).",
                                    src_path.name,
                                    total_r,
                                    not_ready_err,
                                )
                            else:
                                self._retry_tracker[path_key] = (expected_ident, total_r, stag_r)
                                self._stable_tracker.pop(path_key, None)
                                self.logger.warning(
                                    "Ảnh %s đang ghi dở (%s); chờ đóng file rồi thử lại (%d/%d)...",
                                    src_path.name,
                                    not_ready_err,
                                    total_r,
                                    MAX_WRITE_RETRIES,
                                )
                        except Exception as err:
                            self._processed_identities.add(expected_ident)
                            self._stable_tracker.pop(path_key, None)
                            self._retry_tracker.pop(path_key, None)
                            batch_fail += 1
                            self._totals["fail"] += 1
                            self.logger.error("LỖI %s: %s", src_path.name, err)

                    if is_batch and not self._stop_requested:
                        self.logger.info(
                            "[LÔ %d] HOÀN TẤT: thành công %d, lỗi %d | Đang canh lô tiếp theo...",
                            self._batch_count,
                            batch_ok,
                            batch_fail,
                        )
                    continue

                engine.check_idle_unload(cfg.idle_unload)

                try:
                    job = self.work_queue.get(timeout=cfg.effective_poll_interval)
                    self._handle_ipc_job(job, engine, file_identity)
                except queue.Empty:
                    pass

            return 0
        except KeyboardInterrupt:
            self.logger.info("Đã nhận Ctrl+C từ người dùng; đang dừng dịch vụ...")
            return 0
        except Exception as fatal_err:
            self.logger.exception("Lỗi nghiêm trọng khiến Daemon dừng: %s", fatal_err)
            return 1
        finally:
            self.ipc_server.stop()
            engine.unload_model()
            ProcessManager.cleanup_state_files()
            self.logger.info(
                "ĐÃ DỪNG %s | Tổng kết phiên: thành công=%d, lỗi=%d.",
                AppPaths.APP_NAME,
                self._totals["ok"],
                self._totals["fail"],
            )
            for handler in list(self.logger.handlers):
                try:
                    handler.flush()
                    handler.close()
                except Exception:
                    pass
                self.logger.removeHandler(handler)


class RemoveBgCommandController:
    """Bộ điều khiển lệnh CLI 3 tầng tự phục hồi (Hot-IPC -> Auto-Spawn -> In-Process Fallback)."""

    @staticmethod
    def start_daemon(extra_args: list[str] | None = None) -> int:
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
                print(
                    f"[LỖI] Tiến trình ngầm (PID={pid}) đã thoát sớm. Hãy kiểm tra logs/service.log."
                )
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
        cfg_mgr = ConfigManager(AppPaths.CONFIG_FILE)
        cfg, _ = cfg_mgr.get_config()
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
        """QUY TẮC 2: Thực thi 3 tầng (Hot-IPC -> Auto-Spawn -> In-Process Fallback)."""
        t0 = time.perf_counter()
        try:
            photo_path = PathResolver.resolve_photo(photo_spec)
        except FileNotFoundError as err:
            print(f"[LỖI] {err}")
            return 1

        target_out = (output_dir or AppPaths.OUTPUT_DIR).expanduser().resolve()
        req_payload: dict[str, Any] = {
            "cmd": "process_photo",
            "photo_path": str(photo_path),
            "output_dir": str(target_out),
            "filter_type": filter_type,
            "trim": trim,
            "device": device,
        }

        resp = HotIpcClient.send_request(req_payload, connect_timeout=0.3, read_timeout=90.0)

        if resp is None:
            spawn_args: list[str] = []
            if device:
                spawn_args.extend(["--device", device])
            pid = ProcessManager.spawn_hidden_daemon(extra_args=spawn_args)
            if HotIpcClient.wait_until_ready(max_wait_sec=20.0, poll_sec=0.05):
                resp = HotIpcClient.send_request(req_payload, connect_timeout=0.5, read_timeout=90.0)
            elif ProcessManager.is_pid_alive(pid) and HotIpcClient.wait_until_ready(max_wait_sec=70.0, poll_sec=0.2):
                resp = HotIpcClient.send_request(req_payload, connect_timeout=0.5, read_timeout=90.0)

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

        return cls._run_in_process_fallback(
            photo_path=photo_path,
            output_dir=target_out,
            filter_type=filter_type,
            trim=trim,
            device=device,
        )

    @staticmethod
    def _run_in_process_fallback(
        photo_path: Path,
        output_dir: Path,
        filter_type: int | None,
        trim: int | None,
        device: str | None,
    ) -> int:
        logger = configure_logger("photobooth_fallback")
        cfg_mgr = ConfigManager(AppPaths.CONFIG_FILE)
        cfg, _ = cfg_mgr.get_config(logger)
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
            print(
                f"[OK-FALLBACK] {photo_path.name} -> {res['output_file']} ({res['processing_time_ms']} ms)"
            )
            return 0
        except Exception as exc:
            print(f"[LỖI] Không thể xử lý ảnh ở chế độ Fallback: {exc}")
            return 1
        finally:
            engine.unload_model()
