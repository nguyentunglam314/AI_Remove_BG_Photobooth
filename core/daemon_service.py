"""Dịch vụ Hot-Daemon điều phối vòng lặp sự kiện giữa Folder Watcher, IPC và AI Engine.

Chuyên trách duy nhất vòng đời Daemon (khởi tạo, lắng nghe IPC đơn luồng, Hot-Reload config,
giao việc cho `InputFolderWatcher` + `RemoveBgEngine` và dọn dẹp tài nguyên khi dừng).
"""

from __future__ import annotations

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
from core.folder_watcher import MAX_WRITE_RETRIES, FileIdentity, InputFolderWatcher
from core.ipc_transport import HotIpcServer, IpcJob
from core.process_manager import ProcessManager


class HotDaemonService:
    """Tiến trình giữ nóng Model AI, điều phối quét thư mục input/ và phục vụ IPC."""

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

        self.watcher = InputFolderWatcher(self.input_dir)
        self.work_queue: queue.Queue[IpcJob] = queue.Queue()
        self.ipc_server = HotIpcServer(self.work_queue)

        self._stop_requested: bool = False
        self._started_at_iso: str = ""
        self._started_mono: float = 0.0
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
        def _on_signal(_signum: int, _frame: Any) -> None:
            self._stop_requested = True

        for sig_name in ("SIGINT", "SIGTERM"):
            sig = getattr(signal, sig_name, None)
            if sig is not None:
                try:
                    signal.signal(sig, _on_signal)
                except ValueError:
                    pass

    def _ipc_metadata_dict(self, engine: Any, cfg: PhotoboothConfig) -> dict[str, Any]:
        return {
            "pid": os.getpid(),
            "model": engine.active_model_name,
            "device": engine.active_backend_name,
            "filter_type": cfg.filter_type,
            "trim": cfg.trim,
            "batch_mode": cfg.batch_mode,
            "started_at": self._started_at_iso,
        }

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

    def _handle_ipc_job(self, job: IpcJob, engine: Any) -> None:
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

                result = engine.process_image_file(
                    src_path=photo_path,
                    output_dir=out_dir,
                    config=job_cfg,
                    expected_identity=None,
                )
                self.watcher.mark_path_processed_if_watched(photo_path)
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

    def _drain_ipc_queue(self, engine: Any) -> None:
        while not self._stop_requested:
            try:
                job = self.work_queue.get_nowait()
            except queue.Empty:
                break
            self._handle_ipc_job(job, engine)

    def _process_ready_items(
        self,
        ready_items: list[tuple[Path, FileIdentity]],
        is_batch: bool,
        engine: Any,
        not_ready_error_cls: type[Exception],
    ) -> None:
        """Xử lý tuần tự 1 ảnh đơn hoặc 1 lô ảnh đã ổn định từ InputFolderWatcher."""
        self._batch_count += 1
        batch_ok = 0
        batch_fail = 0
        total_items = len(ready_items)

        if is_batch:
            self.logger.info(
                "[LÔ %d] Đã chốt %d ảnh ổn định; bắt đầu lọc tuần tự...",
                self._batch_count,
                total_items,
            )

        for idx, (src_path, expected_ident) in enumerate(ready_items, 1):
            if self._stop_requested or AppPaths.STOP_FLAG_FILE.exists():
                self._stop_requested = True
                break

            self._drain_ipc_queue(engine)
            if self._stop_requested:
                break

            cfg, _ = self._effective_config()
            try:
                prev_backend = engine.active_backend_name
                res = engine.process_image_file(
                    src_path=src_path,
                    output_dir=self.output_dir,
                    config=cfg,
                    expected_identity=expected_ident,
                )
                if engine.active_backend_name != prev_backend:
                    self.ipc_server.write_ipc_metadata(self._ipc_metadata_dict(engine, cfg))

                self.watcher.mark_processed(expected_ident)
                batch_ok += 1
                self._totals["ok"] += 1

                prefix = f"[{idx}/{total_items}]" if is_batch else "[ẢNH MỚI]"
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
            except not_ready_error_cls as not_ready_err:
                should_retry, tries = self.watcher.record_incomplete_read(expected_ident)
                if should_retry:
                    self.logger.warning(
                        "Ảnh %s đang ghi dở (%s); chờ ổn định rồi thử lại (%d/%d)...",
                        src_path.name,
                        not_ready_err,
                        tries,
                        MAX_WRITE_RETRIES,
                    )
                else:
                    batch_fail += 1
                    self._totals["fail"] += 1
                    self.logger.error(
                        "LỖI %s: Tệp ảnh lỗi hoặc không hoàn tất sau %d lần thử (%s).",
                        src_path.name,
                        tries,
                        not_ready_err,
                    )
            except Exception as err:
                self.watcher.mark_processed(expected_ident)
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

    def _shutdown(self, engine: Any) -> None:
        """Đóng cổng IPC, giải phóng model khỏi VRAM và nhả khóa file log."""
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

    def run_forever(self) -> int:
        """Khởi chạy vòng lặp sự kiện chính của Hot-Daemon."""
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

        # Lazy Import tầng AI để các module điều khiển CLI luôn đạt tốc độ khởi chạy < 5ms
        from core.image_io import InputNotReadyError
        from remove_bg_engine import RemoveBgEngine

        engine = RemoveBgEngine(logger=self.logger)

        try:
            cfg, _ = self._effective_config()
            ignored = self.watcher.snapshot_existing(cfg.keep_mask)

            self.logger.info("==========================================================")
            self.logger.info("KHỞI ĐỘNG %s (PID=%d)", AppPaths.APP_NAME, os.getpid())
            self.logger.info("Thư mục theo dõi (input) : %s", self.input_dir)
            self.logger.info("Thư mục kết quả (output) : %s", self.output_dir)
            self.logger.info("Tệp cấu hình (Hot-Reload): %s", self.config_manager.config_path)
            self.logger.info("Cấu hình ban đầu         : %s", cfg.summary_text())
            if ignored > 0:
                self.logger.info(
                    "Bỏ qua %d ảnh có sẵn lúc khởi động; chỉ lọc ảnh mới thêm hoặc ghi đè.",
                    ignored,
                )

            engine.preload_both_if_configured(cfg)
            ipc_port = self.ipc_server.start(self._ipc_metadata_dict(engine, cfg))
            self.logger.info("Hot-IPC sẵn sàng tại 127.0.0.1:%d | Đang quét liên tục input/...", ipc_port)
            self.logger.info("==========================================================")

            while not self._stop_requested:
                if AppPaths.STOP_FLAG_FILE.exists():
                    self.logger.info("Nhận tín hiệu dừng từ .stop_service.")
                    break

                self._drain_ipc_queue(engine)
                if self._stop_requested:
                    break

                cfg, cfg_changed = self._effective_config()
                if cfg_changed:
                    if cfg.idle_unload == 0:
                        engine.ensure_loaded(cfg, warmup=True)
                    self.ipc_server.write_ipc_metadata(self._ipc_metadata_dict(engine, cfg))

                ready_items = self.watcher.scan_ready(cfg)
                if ready_items:
                    self._process_ready_items(
                        ready_items=ready_items,
                        is_batch=(cfg.batch_mode == 1),
                        engine=engine,
                        not_ready_error_cls=InputNotReadyError,
                    )
                    continue

                engine.check_idle_unload(cfg.idle_unload)

                try:
                    job = self.work_queue.get(timeout=cfg.effective_poll_interval)
                    self._handle_ipc_job(job, engine)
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
            self._shutdown(engine)
