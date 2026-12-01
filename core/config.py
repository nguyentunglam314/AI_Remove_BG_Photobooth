"""Quản lý đường dẫn ứng dụng, cấu hình Hot-Reload (config.json) và hệ thống Logger.

Module này chỉ sử dụng 100% thư viện chuẩn Python (stdlib) để thời gian nạp < 1ms.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from dataclasses import dataclass, field
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any


def _bootstrap_console_streams() -> bool:
    """Bảo vệ tiến trình chạy ẩn (pythonw.exe / CREATE_NO_WINDOW) và ép chuẩn UTF-8 cho Console."""
    has_console = sys.stdout is not None and hasattr(sys.stdout, "write")
    if sys.stdout is None or sys.stderr is None:
        devnull = open(os.devnull, "w", encoding="utf-8")
        if sys.stdout is None:
            sys.stdout = devnull
        if sys.stderr is None:
            sys.stderr = devnull
        for fd in (1, 2):
            try:
                os.fstat(fd)
            except OSError:
                os.dup2(devnull.fileno(), fd)
        return False

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    return has_console


HAS_CONSOLE_STDOUT: bool = _bootstrap_console_streams()


class AppPaths:
    """Tập trung toàn bộ đường dẫn tĩnh/động cho cả chế độ chạy mã nguồn (.py) và đóng gói (.exe)."""

    APP_NAME: str = "AI_Remove_BG_Photobooth"
    IS_FROZEN: bool = bool(getattr(sys, "frozen", False))

    if IS_FROZEN:
        BASE_DIR: Path = Path(sys.executable).resolve().parent
        BUNDLE_DIR: Path = Path(getattr(sys, "_MEIPASS", BASE_DIR)).resolve()
    else:
        BASE_DIR: Path = Path(__file__).resolve().parent.parent
        BUNDLE_DIR: Path = BASE_DIR

    INPUT_DIR: Path = BASE_DIR / "input"
    OUTPUT_DIR: Path = BASE_DIR / "output"
    LOGS_DIR: Path = BASE_DIR / "logs"
    MODELS_DIR: Path = BASE_DIR / "models"
    BUNDLED_MODELS_DIR: Path = BUNDLE_DIR / "models"
    ORT_CACHE_DIR: Path = LOGS_DIR / ".ort_cache"
    CONFIG_FILE: Path = BASE_DIR / "config.json"

    LOG_FILE: Path = LOGS_DIR / "service.log"
    PID_FILE: Path = LOGS_DIR / "service.pid"
    IPC_FILE: Path = LOGS_DIR / "service_ipc.json"
    STOP_FLAG_FILE: Path = LOGS_DIR / ".stop_service"

    SUPPORTED_EXTS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

    @classmethod
    def ensure_runtime_dirs(cls) -> None:
        """Tạo sẵn các thư mục dữ liệu runtime nếu chưa có."""
        for folder in (cls.INPUT_DIR, cls.OUTPUT_DIR, cls.LOGS_DIR):
            folder.mkdir(parents=True, exist_ok=True)
        if not cls.IS_FROZEN:
            cls.MODELS_DIR.mkdir(parents=True, exist_ok=True)


@dataclass(slots=True)
class PhotoboothConfig:
    """Dữ liệu cấu hình nghiệp vụ ánh xạ từ config.json (hỗ trợ mở rộng về sau)."""

    # 3 thuộc tính chính hiển thị trong config.json mặc định:
    trim: int = 1          # 1: cắt sát chủ thể + đệm 12px; 0: giữ nguyên kích thước gốc
    filter_type: int = 0   # 0: chân dung (BEN2_Base); 1: vật thể (BiRefNet-lite FP16)
    batch_mode: int = 0    # 0: xử lý đơn ảnh tức thì; 1: xử lý gom theo lô

    # Các thuộc tính mở rộng tùy chọn (ẩn mặc định, tự nhận nếu người dùng thêm vào config.json):
    trim_padding: int = 12
    alpha_threshold: int = 8
    device: str = "auto"
    idle_unload: int = 0
    keep_both_models: int = 0
    single_quiet_seconds: float = 0.15
    batch_quiet_seconds: float = 0.8
    poll_interval: float = 0.15
    png_compress_level: int = 1
    keep_mask: str = ""
    extras: dict[str, Any] = field(default_factory=dict)

    _KNOWN_KEYS = frozenset(
        {
            "trim",
            "filter_type",
            "batch_mode",
            "trim_padding",
            "alpha_threshold",
            "device",
            "idle_unload",
            "keep_both_models",
            "single_quiet_seconds",
            "batch_quiet_seconds",
            "quiet_seconds",
            "poll_interval",
            "png_compress_level",
            "keep_mask",
        }
    )

    @property
    def effective_quiet_seconds(self) -> float:
        """Khoảng thời gian file cần đứng yên trước khi đọc tùy theo batch_mode."""
        return self.batch_quiet_seconds if self.batch_mode == 1 else self.single_quiet_seconds

    @property
    def effective_poll_interval(self) -> float:
        """Chu kỳ quét thư mục input/ tối ưu theo chế độ đơn ảnh hoặc gom lô."""
        if self.batch_mode == 0:
            return max(0.08, min(self.poll_interval, 0.20))
        return max(self.poll_interval, 0.25)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> PhotoboothConfig:
        """Chuyển đổi từ dict JSON sang PhotoboothConfig đã kiểm tra biên hợp lệ."""
        device_raw = str(raw.get("device", "auto")).strip().lower()
        default_batch_quiet = float(raw.get("quiet_seconds", 0.8))

        return cls(
            trim=1 if int(raw.get("trim", 1)) != 0 else 0,
            filter_type=1 if int(raw.get("filter_type", 0)) == 1 else 0,
            batch_mode=1 if int(raw.get("batch_mode", 0)) == 1 else 0,
            trim_padding=max(0, int(raw.get("trim_padding", 12))),
            alpha_threshold=max(0, min(254, int(raw.get("alpha_threshold", 8)))),
            device=device_raw if device_raw in ("auto", "gpu", "cpu") else "auto",
            idle_unload=max(0, int(raw.get("idle_unload", 0))),
            keep_both_models=1 if int(raw.get("keep_both_models", 0)) == 1 else 0,
            single_quiet_seconds=max(0.05, float(raw.get("single_quiet_seconds", 0.15))),
            batch_quiet_seconds=max(0.1, float(raw.get("batch_quiet_seconds", default_batch_quiet))),
            poll_interval=max(0.05, float(raw.get("poll_interval", 0.15))),
            png_compress_level=max(0, min(9, int(raw.get("png_compress_level", 1)))),
            keep_mask=str(raw.get("keep_mask", "")).strip(),
            extras={k: v for k, v in raw.items() if k not in cls._KNOWN_KEYS},
        )

    def summary_text(self) -> str:
        """Chuỗi mô tả ngắn gọn cấu hình hiện tại dùng cho ghi log."""
        mode_name = "Chân dung (BEN2_Base)" if self.filter_type == 0 else "Vật thể (BiRefNet-lite FP16)"
        trim_name = f"Bật (padding {self.trim_padding}px)" if self.trim == 1 else "Tắt (giữ kích thước gốc)"
        batch_name = "Đơn ảnh tức thì" if self.batch_mode == 0 else "Theo lô"
        return (
            f"filter_type={self.filter_type} [{mode_name}], "
            f"trim={self.trim} [{trim_name}], "
            f"batch_mode={self.batch_mode} [{batch_name}]"
        )

    def to_public_dict(self) -> dict[str, Any]:
        """Xuất dict sạch phục vụ phản hồi JSON của lệnh --status."""
        data: dict[str, Any] = {
            "trim": self.trim,
            "filter_type": self.filter_type,
            "batch_mode": self.batch_mode,
            "trim_padding": self.trim_padding,
            "alpha_threshold": self.alpha_threshold,
            "device": self.device,
            "idle_unload": self.idle_unload,
            "keep_both_models": self.keep_both_models,
            "effective_quiet_seconds": self.effective_quiet_seconds,
        }
        if self.keep_mask:
            data["keep_mask"] = self.keep_mask
        if self.extras:
            data["extras"] = dict(self.extras)
        return data


class ConfigManager:
    """Quản lý đọc và tự động nạp lại nóng (Hot-Reload) file config.json theo mtime."""

    DEFAULT_MINIMAL_JSON: dict[str, int] = {
        "trim": 1,
        "filter_type": 0,
        "batch_mode": 0,
    }

    def __init__(self, config_path: Path | None = None) -> None:
        self.config_path: Path = (config_path or AppPaths.CONFIG_FILE).resolve()
        self._cached_config: PhotoboothConfig = PhotoboothConfig()
        self._cached_mtime_ns: int = -1

    def ensure_default_file(self) -> None:
        """Tạo file config.json mặc định nếu người dùng lỡ xóa."""
        if self.config_path.is_file():
            return
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.config_path.with_suffix(".json.tmp")
        tmp_path.write_text(
            json.dumps(self.DEFAULT_MINIMAL_JSON, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        tmp_path.replace(self.config_path)

    def get_config(self, logger: logging.Logger | None = None) -> tuple[PhotoboothConfig, bool]:
        """Trả về (cấu_hình_hiện_hành, có_thay_đổi_mới_không)."""
        self.ensure_default_file()
        try:
            mtime_ns = self.config_path.stat().st_mtime_ns
        except OSError:
            return self._cached_config, False

        if mtime_ns == self._cached_mtime_ns:
            return self._cached_config, False

        try:
            parsed = json.loads(self.config_path.read_text(encoding="utf-8-sig"))
            if not isinstance(parsed, dict):
                raise ValueError("Nội dung config.json phải là một JSON Object {}")
            new_cfg = PhotoboothConfig.from_dict(parsed)
        except Exception as exc:
            if logger is not None:
                logger.warning("Bỏ qua config.json lỗi cú pháp (%s); giữ cấu hình cũ.", exc)
            return self._cached_config, False

        is_hot_reload = self._cached_mtime_ns >= 0 and new_cfg != self._cached_config
        self._cached_config = new_cfg
        self._cached_mtime_ns = mtime_ns

        if is_hot_reload and logger is not None:
            logger.info("Hot-Reload config.json -> %s", new_cfg.summary_text())
        return self._cached_config, is_hot_reload


class PathResolver:
    """Xác thực đường dẫn thư mục I/O và tìm kiếm file ảnh cho cờ --photo."""

    @staticmethod
    def validate_io_dirs(input_dir: Path, output_dir: Path) -> tuple[Path, Path]:
        """Đảm bảo thư mục input và output không trỏ vào cùng một nơi."""
        in_resolved = input_dir.expanduser().resolve()
        out_resolved = output_dir.expanduser().resolve()
        if in_resolved == out_resolved:
            raise ValueError(f"Thư mục input và output không được trùng nhau: {in_resolved}")
        return in_resolved, out_resolved

    @staticmethod
    def resolve_photo(photo_spec: str, input_dir: Path | None = None) -> Path:
        """Tìm file ảnh từ đường dẫn bất kỳ hoặc tên file không kèm phần mở rộng trong input/."""
        base_input = (input_dir or AppPaths.INPUT_DIR).resolve()
        candidate = Path(photo_spec).expanduser()
        targets = (
            [candidate]
            if candidate.is_absolute()
            else [Path.cwd() / candidate, base_input / candidate]
        )

        for target in targets:
            if target.is_file() and target.suffix.lower() in AppPaths.SUPPORTED_EXTS:
                return target.resolve()
            if not target.suffix:
                for ext in AppPaths.SUPPORTED_EXTS:
                    with_ext = target.with_suffix(ext)
                    if with_ext.is_file():
                        return with_ext.resolve()

        available = []
        if base_input.is_dir():
            available = sorted(
                p.name
                for p in base_input.iterdir()
                if p.is_file() and p.suffix.lower() in AppPaths.SUPPORTED_EXTS
            )
        hint = ", ".join(available[:15]) if available else "(trống)"
        raise FileNotFoundError(
            f"Không tìm thấy ảnh hợp lệ '{photo_spec}'. "
            f"Định dạng hỗ trợ: {', '.join(AppPaths.SUPPORTED_EXTS)}. "
            f"Các ảnh hiện có trong input/: {hint}"
        )


def configure_logger(name: str = "photobooth_daemon", level: int = logging.INFO) -> logging.Logger:
    """Khởi tạo Logger ghi đồng thời ra file xoay vòng logs/service.log và Console (nếu có)."""
    AppPaths.ensure_runtime_dirs()
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(level)
    logger.propagate = False
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = RotatingFileHandler(
        AppPaths.LOG_FILE,
        maxBytes=5 * 1024 * 1024,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    if HAS_CONSOLE_STDOUT:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    return logger
