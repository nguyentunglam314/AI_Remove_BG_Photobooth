"""Đọc/ghi ảnh an toàn Unicode, chống đọc file đang ghi dở và bộ nhớ đệm Keep-Mask.

Chuyên trách toàn bộ thao tác I/O hình ảnh:
- `ImageIO`: Đọc snapshot ảnh vào RAM 1 lượt + xoay EXIF chuẩn chiều chụp; ghi PNG nguyên tử.
- `KeepMaskCache`: Lưu cache ảnh mặt nạ giữ vùng trắng trong RAM theo `mtime_ns`.
"""

from __future__ import annotations

import io
import logging
import os
import time
from pathlib import Path

from PIL import Image, ImageOps

from core.config import AppPaths
from core.folder_watcher import FileIdentity, compute_file_identity


class InputNotReadyError(Exception):
    """Ném ra khi file ảnh đầu vào đang được ghi dở hoặc chưa thể giải mã hoàn chỉnh."""


class ImageIO:
    """Đọc/ghi file ảnh hỗ trợ 100% đường dẫn Tiếng Việt Unicode trên Windows."""

    @staticmethod
    def load_stable_rgb(
        path: Path,
        expected_identity: FileIdentity | None = None,
    ) -> Image.Image:
        """Đọc snapshot ổn định của ảnh trong RAM (đối chiếu dấu vân tay trước & sau khi đọc)."""
        try:
            if expected_identity is not None and compute_file_identity(path) != expected_identity:
                raise InputNotReadyError("Tệp ảnh đang thay đổi trước khi đọc")

            raw_bytes = path.read_bytes()
            if not raw_bytes:
                raise InputNotReadyError("Tệp ảnh đang rỗng (0 bytes)")

            if expected_identity is not None and compute_file_identity(path) != expected_identity:
                raise InputNotReadyError("Tệp ảnh thay đổi trong lúc tạo snapshot RAM")

            with Image.open(io.BytesIO(raw_bytes)) as opened_img:
                opened_img.load()
                transposed = ImageOps.exif_transpose(opened_img)
                return transposed.convert("RGB")
        except InputNotReadyError:
            raise
        except Exception as exc:
            raise InputNotReadyError(f"Chưa giải mã được ảnh hoàn chỉnh: {exc}") from exc

    @staticmethod
    def load_grayscale_mask(path: Path) -> Image.Image:
        """Đọc ảnh mặt nạ đen-trắng sang kênh đơn 'L'."""
        raw_bytes = path.read_bytes()
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img.load()
            return ImageOps.exif_transpose(img).convert("L")

    @staticmethod
    def save_atomic_png(
        image: Image.Image,
        dst_path: Path,
        compress_level: int = 1,
    ) -> None:
        """Lưu ảnh PNG vào file tạm `.tmp` cùng thư mục rồi hoán đổi nguyên tử sang đích."""
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_name = f".{dst_path.stem}_{os.getpid()}_{time.perf_counter_ns()}.tmp"
        tmp_path = dst_path.parent / tmp_name
        try:
            with tmp_path.open("wb") as out_stream:
                image.save(
                    out_stream,
                    format="PNG",
                    compress_level=max(0, min(9, int(compress_level))),
                )
                out_stream.flush()
            os.replace(tmp_path, dst_path)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass


class KeepMaskCache:
    """Cache ảnh `keep_mask` trong RAM, chỉ đọc lại từ đĩa nếu đường dẫn hoặc `mtime_ns` thay đổi."""

    def __init__(self) -> None:
        self._path: Path | None = None
        self._mtime_ns: int = -1
        self._image: Image.Image | None = None

    def clear(self) -> None:
        self._path = None
        self._mtime_ns = -1
        self._image = None

    def get(self, keep_mask_spec: str, logger: logging.Logger | None = None) -> Image.Image | None:
        if not keep_mask_spec:
            self.clear()
            return None

        candidate = Path(keep_mask_spec).expanduser()
        if not candidate.is_absolute():
            candidate = (AppPaths.BASE_DIR / candidate).resolve()
        if not candidate.is_file():
            if logger is not None:
                logger.warning("Không tìm thấy keep_mask '%s'; bỏ qua bước giữ vùng trắng.", candidate)
            return None

        mtime_ns = candidate.stat().st_mtime_ns
        if self._path == candidate and self._mtime_ns == mtime_ns:
            return self._image

        self._image = ImageIO.load_grayscale_mask(candidate)
        self._path = candidate
        self._mtime_ns = mtime_ns
        return self._image
