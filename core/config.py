"""Cấu hình trung tâm, quản lý đường dẫn Dual-Runtime, Hot-Reload config.json và Logger.

TUÂN THỦ QUY TẮC 1: Chỉ import 100% thư viện chuẩn Python (stdlib) để nạp < 1ms.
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

# ==============================================================================
# QUY TẮC 3: Bản vá lỗi sập ngầm pythonw.exe / CREATE_NO_WINDOW & ép chuẩn UTF-8
# ==============================================================================
HAS_CONSOLE_STDOUT: bool = sys.stdout is not None and hasattr(sys.stdout, "write")
_DEVNULL_STREAM = None
if sys.stdout is None or sys.stderr is None:
    _DEVNULL_STREAM = open(os.devnull, "w", encoding="utf-8")
    if sys.stdout is None:
        sys.stdout = _DEVNULL_STREAM
    if sys.stderr is None:
        sys.stderr = _DEVNULL_STREAM
    for _fd in (1, 2):
        try:
            os.fstat(_fd)
        except OSError:
            os.dup2(_DEVNULL_STREAM.fileno(), _fd)
else:
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            try:
                _stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


# ==============================================================================
# QUY TẮC 4: Tương thích Dual-Runtime (.py & PyInstaller .exe)
# ==============================================================================
class AppPaths:
    """Quản lý tập trung toàn bộ đường dẫn của công cụ AI_Remove_BG_Photobooth."""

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
        """Đảm bảo các thư mục vận hành luôn tồn tại."""
        for folder in (cls.INPUT_DIR, cls.OUTPUT_DIR, cls.LOGS_DIR):
            folder.mkdir(parents=True, exist_ok=True)
        if not cls.IS_FROZEN:
            cls.MODELS_DIR.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# Cấu hình nghiệp vụ Photobooth (config.json + hỗ trợ mở rộng tương lai)
# ==============================================================================
@dataclass(slots=True)
class PhotoboothConfig:
    """Đối tượng cấu hình đọc từ config.json kèm các tham số mở rộng ngầm."""

    # 3 thuộc tính cốt lõi hiển thị mặc định trong config.json:
    # trim: 1 = cắt sát chủ thể + đệm 12px xung quanh; 0 = giữ nguyên kích thước gốc
    trim: int = 1
    # filter_type: 0 = lọc nền chân dung (BEN2_Base); 1 = lọc nền vật thể (BiRefNet-lite FP16)
    filter_type: int = 0
    # batch_mode: 0 = xử lý 1 ảnh tức thì ngay khi đóng file; 1 = xử lý gom theo lô
    batch_mode: int = 0

    # Các thuộc tính mở rộng ngầm (chỉ cần thêm vào config.json khi muốn ghi đè):
    trim_padding: int = 12
    alpha_threshold: int = 8
    device: str = "auto"  # "auto" | "gpu" | "cpu"
    idle_unload: int = 0  # 0 = giữ nóng model liên tục
    keep_both_models: int = 0  # 1 = giữ đồng thời cả 2 model trong RAM/VRAM để đổi 0ms
    single_quiet_seconds: float = 0.15  # Khoảng tĩnh ngắn 150ms khi batch_mode = 0 (không cần mở khóa file)
    batch_quiet_seconds: float = 0.8  # Cửa sổ gom lô khi batch_mode = 1
    poll_interval: float = 0.15  # Chu kỳ quét thư mục input bằng os.scandir (~0% CPU)
    png_compress_level: int = 1  # Mức nén PNG nhanh (0-9) tối ưu tốc độ Photobooth
    keep_mask: str = ""  # Đường dẫn tùy chọn tới ảnh mask trắng-đen giữ lại vật thể
    extras: dict[str, Any] = field(default_factory=dict)

    @property
    def effective_quiet_seconds(self) -> float:
        """Thời gian chờ ổn định thực tế tùy theo batch_mode (0: đơn ảnh tức thì, 1: gom lô)."""
        return self.batch_quiet_seconds if self.batch_mode == 1 else self.single_quiet_seconds

    @property
    def effective_poll_interval(self) -> float:
        """Chu kỳ quét input/ nhẹ nhàng (~0% CPU trên cả máy yếu) theo batch_mode."""
        if self.batch_mode == 0:
            return max(0.08, min(self.poll_interval, 0.20))
        return max(self.poll_interval, 0.25)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> PhotoboothConfig:
        """Chuẩn hóa dữ liệu JSON sang PhotoboothConfig an toàn, giữ lại các trường mở rộng."""
        known_keys = {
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

        trim_val = 1 if int(raw.get("trim", 1)) != 0 else 0
        filter_type_val = 1 if int(raw.get("filter_type", 0)) == 1 else 0
        batch_mode_val = 1 if int(raw.get("batch_mode", 0)) == 1 else 0

        padding_val = max(0, int(raw.get("trim_padding", 12)))
        alpha_thresh_val = max(0, min(254, int(raw.get("alpha_threshold", 8))))

        device_raw = str(raw.get("device", "auto")).strip().lower()
        device_val = device_raw if device_raw in ("auto", "gpu", "cpu") else "auto"

        idle_val = max(0, int(raw.get("idle_unload", 0)))
        keep_both_val = 1 if int(raw.get("keep_both_models", 0)) == 1 else 0

        single_quiet = max(0.05, float(raw.get("single_quiet_seconds", 0.15)))
        default_batch_q = float(raw.get("quiet_seconds", 0.8))
        batch_quiet = max(0.1, float(raw.get("batch_quiet_seconds", default_batch_q)))
        poll_val = max(0.05, float(raw.get("poll_interval", 0.15)))

        compress_val = max(0, min(9, int(raw.get("png_compress_level", 1))))
        keep_mask_val = str(raw.get("keep_mask", "")).strip()

        extra_fields = {k: v for k, v in raw.items() if k not in known_keys}

        return cls(
            trim=trim_val,
            filter_type=filter_type_val,
            batch_mode=batch_mode_val,
            trim_padding=padding_val,
            alpha_threshold=alpha_thresh_val,
            device=device_val,
            idle_unload=idle_val,
            keep_both_models=keep_both_val,
            single_quiet_seconds=single_quiet,
            batch_quiet_seconds=batch_quiet,
            poll_interval=poll_val,
            png_compress_level=compress_val,
            keep_mask=keep_mask_val,
            extras=extra_fields,
        )

    def to_public_dict(self) -> dict[str, Any]:
        """Xuất thông tin cấu hình hiện hành phục vụ log và lệnh --status."""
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
    """Bộ đọc config.json có cache mtime_ns để Hot-Reload tức thì không tốn I/O."""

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
        """Tạo file config.json mặc định tối giản nếu chưa tồn tại trên đĩa."""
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
        """Trả về (PhotoboothConfig, changed_flag). Tự nạp lại khi mtime thay đổi."""
        self.ensure_default_file()
        try:
            stat = self.config_path.stat()
        except OSError:
            return self._cached_config, False

        if stat.st_mtime_ns == self._cached_mtime_ns:
            return self._cached_config, False

        try:
            raw_text = self.config_path.read_text(encoding="utf-8-sig")
            parsed = json.loads(raw_text)
            if not isinstance(parsed, dict):
                raise ValueError("Nội dung config.json phải là một JSON Object {}")
            new_cfg = PhotoboothConfig.from_dict(parsed)
        except Exception as exc:
            if logger is not None:
                logger.warning(
                    "Không thể đọc config.json mới (%s); giữ nguyên cấu hình hợp lệ trước đó.",
                    exc,
                )
            return self._cached_config, False

        was_initial = self._cached_mtime_ns < 0
        changed = (not was_initial) and (new_cfg != self._cached_config)
        self._cached_config = new_cfg
        self._cached_mtime_ns = stat.st_mtime_ns

        if changed and logger is not None:
            mode_label = (
                "Chân dung (BEN2_Base)"
                if new_cfg.filter_type == 0
                else "Vật thể (BiRefNet-lite FP16)"
            )
            trim_label = (
                f"Bật (padding {new_cfg.trim_padding}px)"
                if new_cfg.trim == 1
                else "Tắt (giữ kích thước gốc)"
            )
            batch_label = "Đơn ảnh tức thì" if new_cfg.batch_mode == 0 else "Theo lô"
            logger.info(
                "Hot-Reload config.json -> filter_type=%d [%s], trim=%d [%s], batch_mode=%d [%s]",
                new_cfg.filter_type,
                mode_label,
                new_cfg.trim,
                trim_label,
                new_cfg.batch_mode,
                batch_label,
            )
        return self._cached_config, changed


# ==============================================================================
# Bộ phân giải đường dẫn ảnh đầu vào & Kiểm tra hợp lệ
# ==============================================================================
class PathResolver:
    """Xác thực đường dẫn file ảnh (--photo) và bảo vệ thư mục input/output."""

    @staticmethod
    def validate_io_dirs(input_dir: Path, output_dir: Path) -> tuple[Path, Path]:
        """Chặn lỗi cấu hình thư mục input và output trùng nhau gây lặp vô tận."""
        in_resolved = input_dir.expanduser().resolve()
        out_resolved = output_dir.expanduser().resolve()
        if in_resolved == out_resolved:
            raise ValueError(
                f"Thư mục input và output không được trùng nhau: {in_resolved}"
            )
        return in_resolved, out_resolved

    @staticmethod
    def resolve_photo(photo_spec: str, input_dir: Path | None = None) -> Path:
        """Tìm file ảnh từ đường dẫn tuyệt đối, tương đối hoặc tên gốc trong input/."""
        base_input = (input_dir or AppPaths.INPUT_DIR).resolve()
        candidate = Path(photo_spec).expanduser()

        search_targets: list[Path] = []
        if candidate.is_absolute():
            search_targets.append(candidate)
        else:
            search_targets.append(Path.cwd() / candidate)
            search_targets.append(base_input / candidate)

        for target in search_targets:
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
        available_hint = ", ".join(available[:15]) if available else "(trống)"
        raise FileNotFoundError(
            f"Không tìm thấy ảnh hợp lệ '{photo_spec}'. "
            f"Định dạng hỗ trợ: {', '.join(AppPaths.SUPPORTED_EXTS)}. "
            f"Các ảnh hiện có trong input/: {available_hint}"
        )


# ==============================================================================
# Hệ thống Logger chuẩn UTF-8 an toàn cho cả Console và Chạy ngầm
# ==============================================================================
def configure_logger(name: str = "photobooth_daemon", level: int = logging.INFO) -> logging.Logger:
    """Thiết lập RotatingFileHandler (logs/service.log) và StreamHandler có điều kiện."""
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
