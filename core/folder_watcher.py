"""Bộ theo dõi thư mục input/ siêu nhẹ sử dụng os.scandir (100% Python Stdlib).

Chuyên trách duy nhất một nhiệm vụ (Single Responsibility):
- Chụp danh sách ảnh cũ lúc khởi động để bỏ qua (nhưng vẫn bắt được nếu file bị ghi đè).
- Quét phát hiện ảnh mới đã đứng yên kích thước/mtime theo chế độ đơn ảnh (batch_mode=0) hoặc theo lô (batch_mode=1).
- Quản lý bộ đếm thử lại (retry) khi file ảnh đang được máy ảnh ghi dở.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from core.config import AppPaths, PhotoboothConfig

# Dấu vân tay nhận diện trạng thái file: (normcase_resolved_path, size_bytes, mtime_ns)
FileIdentity = tuple[str, int, int]

MAX_WRITE_RETRIES: int = 15
MAX_STAGNANT_DECODE_RETRIES: int = 3


def compute_file_identity(path: Path) -> FileIdentity:
    """Tính dấu vân tay hiện tại của một file trên đĩa."""
    stat = path.stat()
    return (os.path.normcase(str(path.resolve())), int(stat.st_size), int(stat.st_mtime_ns))


class InputFolderWatcher:
    """Theo dõi trạng thái file mới trong thư mục input/ với ~0.0% tải CPU khi chờ."""

    def __init__(self, input_dir: Path) -> None:
        self.input_dir: Path = input_dir.resolve()
        self._processed: set[FileIdentity] = set()
        self._stable_since: dict[str, tuple[FileIdentity, float]] = {}
        # Map path_key -> (last_identity, total_retries, stagnant_retries)
        self._retries: dict[str, tuple[FileIdentity, int, int]] = {}

    @staticmethod
    def _resolve_keep_mask_normcase(keep_mask_spec: str) -> str | None:
        if not keep_mask_spec:
            return None
        km = Path(keep_mask_spec).expanduser()
        resolved = (km if km.is_absolute() else (AppPaths.BASE_DIR / km)).resolve()
        return os.path.normcase(str(resolved))

    def _iter_valid_entries(self, keep_mask_spec: str = "") -> list[tuple[str, str, FileIdentity]]:
        """Đọc danh sách ảnh hợp lệ qua os.scandir (0 syscall phụ trên Windows)."""
        keep_mask_norm = self._resolve_keep_mask_normcase(keep_mask_spec)
        supported = AppPaths.SUPPORTED_EXTS
        items: list[tuple[str, str, FileIdentity]] = []

        try:
            with os.scandir(self.input_dir) as scanner:
                for entry in scanner:
                    try:
                        if not entry.is_file():
                            continue
                        dot_idx = entry.name.rfind(".")
                        if dot_idx < 0 or entry.name[dot_idx:].lower() not in supported:
                            continue
                        norm_path = os.path.normcase(entry.path)
                        if keep_mask_norm and norm_path == keep_mask_norm:
                            continue
                        stat = entry.stat()
                        if stat.st_size <= 0:
                            continue
                        ident: FileIdentity = (norm_path, int(stat.st_size), int(stat.st_mtime_ns))
                        items.append((entry.name, entry.path, ident))
                    except OSError:
                        continue
        except OSError:
            return []

        items.sort(key=lambda item: item[0])
        return items

    def snapshot_existing(self, keep_mask_spec: str = "") -> int:
        """Đánh dấu toàn bộ ảnh đang có sẵn lúc mới bật để bỏ qua không lọc lại."""
        entries = self._iter_valid_entries(keep_mask_spec)
        for _name, _full_path, ident in entries:
            self._processed.add(ident)
        return len(entries)

    def scan_ready(self, cfg: PhotoboothConfig) -> list[tuple[Path, FileIdentity]]:
        """Trả về danh sách các ảnh mới đã đứng yên đủ thời gian theo batch_mode."""
        ready: list[tuple[Path, FileIdentity]] = []
        now = time.monotonic()
        quiet_seconds = cfg.effective_quiet_seconds
        seen_keys: set[str] = set()

        for _name, full_path, ident in self._iter_valid_entries(cfg.keep_mask):
            key = ident[0]
            seen_keys.add(key)

            if ident in self._processed:
                self._stable_since.pop(key, None)
                continue

            prev = self._stable_since.get(key)
            if prev is None or prev[0] != ident:
                self._stable_since[key] = (ident, now)
                continue

            if now - prev[1] >= quiet_seconds:
                ready.append((Path(full_path), ident))
                if cfg.batch_mode == 0:
                    break

        if len(self._stable_since) > len(seen_keys):
            for stale_key in [k for k in self._stable_since if k not in seen_keys]:
                self._stable_since.pop(stale_key, None)
                self._retries.pop(stale_key, None)

        return ready

    def mark_processed(self, identity: FileIdentity) -> None:
        """Ghi nhận file đã xử lý xong (hoặc bỏ qua sau khi hết lượt thử lại)."""
        key = identity[0]
        self._processed.add(identity)
        self._stable_since.pop(key, None)
        self._retries.pop(key, None)

    def mark_path_processed_if_watched(self, photo_path: Path) -> None:
        """Đồng bộ dấu vân tay khi lệnh CLI --photo xử lý một file nằm ngay trong input/."""
        try:
            resolved = photo_path.resolve()
            if resolved.parent == self.input_dir:
                self.mark_processed(compute_file_identity(resolved))
        except OSError:
            pass

    def record_incomplete_read(self, identity: FileIdentity) -> tuple[bool, int]:
        """Cập nhật bộ đếm khi file chưa đọc/giải mã xong; trả về (còn_thử_lại_không, lần_thứ)."""
        key = identity[0]
        prev = self._retries.get(key)
        if prev is None:
            total_tries, stagnant_tries = 1, 1
        else:
            prev_ident, prev_total, prev_stagnant = prev
            total_tries = prev_total + 1
            stagnant_tries = (prev_stagnant + 1) if prev_ident == identity else 1

        if total_tries >= MAX_WRITE_RETRIES or stagnant_tries >= MAX_STAGNANT_DECODE_RETRIES:
            self.mark_processed(identity)
            return False, total_tries

        self._retries[key] = (identity, total_tries, stagnant_tries)
        self._stable_since.pop(key, None)
        return True, total_tries
