"""Quản lý kho trọng số ONNX Offline, tự động tải lần đầu và chuyển đổi tối ưu FP16.

Chuyên trách duy nhất vòng đời file model trên đĩa (`models/` & `_internal/models/`).
"""

from __future__ import annotations

import gc
import logging
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from core.config import AppPaths


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Đặc tả siêu dữ liệu của một mô hình ONNX theo chế độ filter_type."""

    filter_type: int
    key: str
    display_name: str
    filename: str
    fp32_source_filename: str
    url: str
    min_size_bytes: int
    needs_local_fp16_convert: bool = False


MODEL_REGISTRY: dict[int, ModelSpec] = {
    0: ModelSpec(
        filter_type=0,
        key="portrait_ben2",
        display_name="BEN2_Base (Chân dung)",
        filename="BEN2_Base.onnx",
        fp32_source_filename="BEN2_Base.onnx",
        url="https://huggingface.co/PramaLLC/BEN2/resolve/main/BEN2_Base.onnx",
        min_size_bytes=100 * 1024 * 1024,
        needs_local_fp16_convert=False,
    ),
    1: ModelSpec(
        filter_type=1,
        key="object_birefnet_lite",
        display_name="BiRefNet-general-lite FP16 (Vật thể)",
        filename="BiRefNet-general-lite-fp16.onnx",
        fp32_source_filename="BiRefNet-general-lite.onnx",
        url=(
            "https://github.com/danielgatis/rembg/releases/download/v0.0.0/"
            "BiRefNet-general-bb_swin_v1_tiny-epoch_232.onnx"
        ),
        min_size_bytes=80 * 1024 * 1024,
        needs_local_fp16_convert=True,
    ),
}


class ModelManager:
    """Tra cứu model Offline trên đĩa, tải an toàn qua file tạm và chuyển đổi FP16."""

    @classmethod
    def get_spec(cls, filter_type: int) -> ModelSpec:
        return MODEL_REGISTRY.get(1 if int(filter_type) == 1 else 0, MODEL_REGISTRY[0])

    @classmethod
    def find_local_model(cls, spec: ModelSpec, prefer_fp32_cpu: bool = False) -> Path | None:
        """Tìm model sẵn có theo thứ tự ưu tiên: models/ bên ngoài -> _internal/models/ đóng gói."""
        ordered_names: list[str] = []
        if prefer_fp32_cpu and spec.fp32_source_filename != spec.filename:
            ordered_names.append(spec.fp32_source_filename)
        ordered_names.append(spec.filename)
        if spec.fp32_source_filename not in ordered_names:
            ordered_names.append(spec.fp32_source_filename)

        for fname in ordered_names:
            for folder in (AppPaths.MODELS_DIR, AppPaths.BUNDLED_MODELS_DIR):
                candidate = folder / fname
                if candidate.is_file() and candidate.stat().st_size >= spec.min_size_bytes:
                    return candidate
        return None

    @staticmethod
    def _download_file(url: str, target_path: Path, min_bytes: int, logger: logging.Logger | None) -> None:
        """Tải trọng số qua file tạm `.downloading` rồi đổi tên nguyên tử."""
        target_path.parent.mkdir(parents=True, exist_ok=True)
        downloading_path = target_path.with_name(f"{target_path.name}.downloading")
        last_bucket = -1

        try:
            req = urllib.request.Request(url, headers={"User-Agent": "AI_Remove_BG_Photobooth/2.1"})
            with urllib.request.urlopen(req, timeout=60) as resp, downloading_path.open("wb") as out_f:
                total = int(resp.headers.get("Content-Length", "0") or "0")
                downloaded = 0
                block_size = 4 * 1024 * 1024
                while True:
                    chunk = resp.read(block_size)
                    if not chunk:
                        break
                    out_f.write(chunk)
                    downloaded += len(chunk)
                    if total > 0:
                        pct = min(100, int(downloaded * 100 / total))
                        bucket = pct // 10
                        if bucket > last_bucket:
                            last_bucket = bucket
                            if logger:
                                logger.info("Tiến độ tải %s: %d%%", target_path.name, pct)

            if downloading_path.stat().st_size < min_bytes:
                raise RuntimeError(
                    f"Dung lượng model tải về bất thường ({downloading_path.stat().st_size} bytes)."
                )
            downloading_path.replace(target_path)
        except Exception:
            downloading_path.unlink(missing_ok=True)
            raise

    @staticmethod
    def _try_convert_fp32_to_fp16(src_fp32: Path, dst_fp16: Path, logger: logging.Logger | None) -> bool:
        """Chuyển đổi model FP32 sang FP16 một lần duy nhất nếu môi trường có cài gói `onnx`."""
        if dst_fp16.is_file() and dst_fp16.stat().st_size >= 80 * 1024 * 1024:
            return True
        try:
            import onnx
            from onnxruntime.transformers.float16 import convert_float_to_float16
        except ImportError:
            return False

        if logger:
            logger.info("Đang tối ưu hóa %s -> %s (FP16 giảm 50%% VRAM)...", src_fp32.name, dst_fp16.name)
        tmp_fp16 = dst_fp16.with_name(f"{dst_fp16.name}.converting")
        try:
            fp16_model = convert_float_to_float16(
                str(src_fp32),
                keep_io_types=True,
                disable_shape_infer=True,
            )
            onnx.save(fp16_model, str(tmp_fp16), save_as_external_data=False)
            del fp16_model
            gc.collect()
            tmp_fp16.replace(dst_fp16)
            if logger:
                logger.info(
                    "Đã tạo hoàn tất %s (%.1f MB).",
                    dst_fp16.name,
                    dst_fp16.stat().st_size / (1024 * 1024),
                )
            return True
        except Exception as exc:
            tmp_fp16.unlink(missing_ok=True)
            if logger:
                logger.warning("Không chuyển đổi được FP16 (%s); dùng trực tiếp bản FP32.", exc)
            return False

    @classmethod
    def ensure_model(
        cls,
        filter_type: int,
        logger: logging.Logger | None = None,
        allow_fallback_variant: bool = True,
        prefer_fp32_cpu: bool = False,
    ) -> tuple[Path, ModelSpec]:
        """Trả về đường dẫn model sẵn sàng sử dụng; tự tải hoặc chuyển đổi FP16 nếu thiếu."""
        spec = cls.get_spec(filter_type)

        if spec.needs_local_fp16_convert and not prefer_fp32_cpu:
            for folder in (AppPaths.MODELS_DIR, AppPaths.BUNDLED_MODELS_DIR):
                fp16_file = folder / spec.filename
                if fp16_file.is_file() and fp16_file.stat().st_size >= spec.min_size_bytes:
                    return fp16_file, spec

            fp32_local = AppPaths.MODELS_DIR / spec.fp32_source_filename
            fp16_target = AppPaths.MODELS_DIR / spec.filename
            if fp32_local.is_file() and cls._try_convert_fp32_to_fp16(fp32_local, fp16_target, logger):
                return fp16_target, spec

        found = cls.find_local_model(spec, prefer_fp32_cpu=prefer_fp32_cpu)
        if found is not None:
            return found, spec

        download_target = AppPaths.MODELS_DIR / spec.fp32_source_filename
        if logger:
            logger.info("Đang tải model %s -> %s...", spec.display_name, download_target.name)
        try:
            cls._download_file(spec.url, download_target, spec.min_size_bytes, logger)
            if spec.needs_local_fp16_convert and not prefer_fp32_cpu:
                fp16_target = AppPaths.MODELS_DIR / spec.filename
                if cls._try_convert_fp32_to_fp16(download_target, fp16_target, logger):
                    return fp16_target, spec
            return download_target, spec
        except Exception as download_err:
            if allow_fallback_variant:
                other_spec = cls.get_spec(1 if spec.filter_type == 0 else 0)
                other_local = cls.find_local_model(other_spec)
                if other_local is not None:
                    if logger:
                        logger.warning(
                            "Không tải được %s (%s); dùng tạm model sẵn có trên đĩa: %s",
                            spec.filename,
                            download_err,
                            other_local.name,
                        )
                    return other_local, other_spec
            raise RuntimeError(
                f"Không tìm thấy model {spec.filename} trên đĩa và không thể tải từ Internet: {download_err}"
            ) from download_err

    @classmethod
    def ensure_all_models_for_packaging(cls, logger: logging.Logger | None = None) -> list[Path]:
        """Chuẩn bị đủ cặp model gọn nhẹ nhất để nhúng vào gói Portable EXE."""
        paths: list[Path] = []
        for ft in sorted(MODEL_REGISTRY):
            path, _ = cls.ensure_model(
                ft,
                logger=logger,
                allow_fallback_variant=False,
                prefer_fp32_cpu=False,
            )
            paths.append(path)
        return paths
