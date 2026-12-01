"""AI Engine tách nền 2 chế độ tốc độ cao (BEN2_Base Chân dung & BiRefNet-lite FP16 Vật thể).

Các tối ưu hiệu năng đã tích hợp:
- Hybrid Model Loader: Nạp trực tiếp từ Page Cache của HĐH khi đường dẫn thuần ASCII
  (giảm ~26% thời gian nạp & 213 MB RAM); tự chuyển sang đọc memory buffer khi đường dẫn có dấu tiếng Việt.
- DirectML ORT_DISABLE_ALL + Shader Pre-Warmup: Chạy trực tiếp trình biên dịch MetaCommand của DirectX 12,
  đạt ~1.34s/ảnh (BEN2_Base) và ~2.3s/ảnh (BiRefNet-lite FP16) ngay từ tấm ảnh đầu tiên.
- CPU Graph Cache (.opt.onnx) & Đa luồng vật lý cho nhánh dự phòng CPU.
- Hậu xử lý ROI-First & Giải mã ảnh 1 lượt (Single-Pass Decode) nhanh gấp >2 lần trên ảnh 24MP.
"""

from __future__ import annotations

import gc
import io
import logging
import os
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

from core.config import AppPaths, PhotoboothConfig
from core.cutout_math import (
    compose_and_trim_fast,
    postprocess_matte_to_mask,
    preprocess_rgb_to_nchw,
)


class InputNotReadyError(Exception):
    """Ảnh đầu vào đang được máy ảnh/phần mềm ghi dở hoặc chưa thể giải mã hoàn chỉnh."""


def file_identity(path: Path) -> tuple[str, int, int]:
    """Dấu vân tay nhận diện trạng thái file chuẩn hóa cho Windows (normcase_path, size, mtime_ns)."""
    stat = path.stat()
    return (os.path.normcase(str(path.resolve())), int(stat.st_size), int(stat.st_mtime_ns))


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Đặc tả model ONNX cho từng chế độ filter_type."""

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
    """Quản lý tìm kiếm model cục bộ (Offline 100%), tải lần đầu và chuyển đổi FP16."""

    @classmethod
    def get_spec(cls, filter_type: int) -> ModelSpec:
        return MODEL_REGISTRY.get(1 if int(filter_type) == 1 else 0, MODEL_REGISTRY[0])

    @classmethod
    def find_local_model(cls, spec: ModelSpec, prefer_fp32_cpu: bool = False) -> Path | None:
        """Tìm model theo thứ tự: models/ bên ngoài -> _internal/models/ đóng gói."""
        names_to_check: list[str] = []
        if prefer_fp32_cpu and spec.fp32_source_filename != spec.filename:
            names_to_check.append(spec.fp32_source_filename)
        names_to_check.append(spec.filename)
        if spec.fp32_source_filename not in names_to_check:
            names_to_check.append(spec.fp32_source_filename)

        for fname in names_to_check:
            for folder in (AppPaths.MODELS_DIR, AppPaths.BUNDLED_MODELS_DIR):
                candidate = folder / fname
                if candidate.is_file() and candidate.stat().st_size >= spec.min_size_bytes:
                    return candidate
        return None

    @staticmethod
    def _download_file(url: str, target_path: Path, min_bytes: int, logger: logging.Logger | None) -> None:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        downloading_path = target_path.with_name(f"{target_path.name}.downloading")
        last_bucket = -1

        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "AI_Remove_BG_Photobooth/2.1"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                total = int(resp.headers.get("Content-Length", "0") or "0")
                downloaded = 0
                block_sz = 4 * 1024 * 1024
                while True:
                    chunk = resp.read(block_sz)
                    if not chunk:
                        break
                    with downloading_path.open("ab") as out_f:
                        if downloaded == 0:
                            out_f.seek(0)
                            out_f.truncate()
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
        """Chuyển đổi model FP32 sang FP16 một lần nếu môi trường có cài gói `onnx`."""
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
        """Đảm bảo có file ONNX tối ưu; tự động tải/chuyển đổi FP16 ở lần đầu nếu thiếu."""
        spec = cls.get_spec(filter_type)

        # Nếu cần bản FP16 mà mới chỉ có bản FP32 trên đĩa thì tự động chuyển đổi sang FP16
        if spec.needs_local_fp16_convert and not prefer_fp32_cpu:
            fp16_direct = AppPaths.MODELS_DIR / spec.filename
            fp16_bundled = AppPaths.BUNDLED_MODELS_DIR / spec.filename
            if fp16_direct.is_file() and fp16_direct.stat().st_size >= spec.min_size_bytes:
                return fp16_direct, spec
            if fp16_bundled.is_file() and fp16_bundled.stat().st_size >= spec.min_size_bytes:
                return fp16_bundled, spec

            fp32_local = AppPaths.MODELS_DIR / spec.fp32_source_filename
            if fp32_local.is_file() and cls._try_convert_fp32_to_fp16(fp32_local, fp16_direct, logger):
                return fp16_direct, spec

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
                other_ft = 1 if spec.filter_type == 0 else 0
                other_spec = cls.get_spec(other_ft)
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
        """Chuẩn bị đúng cặp model gọn nhẹ nhất (BEN2_Base.onnx + BiRefNet-general-lite-fp16.onnx) để đóng gói EXE."""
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


class ImageIO:
    """Đọc/ghi ảnh 1 lượt tốc độ cao, hỗ trợ 100% đường dẫn Tiếng Việt Unicode."""

    @staticmethod
    def load_stable_rgb(
        path: Path,
        expected_identity: tuple[str, int, int] | None = None,
    ) -> Image.Image:
        """Đọc snapshot ổn định của ảnh trong RAM bằng 1 lượt giải mã duy nhất + xoay EXIF."""
        try:
            if expected_identity is not None and file_identity(path) != expected_identity:
                raise InputNotReadyError("Tệp ảnh đang thay đổi trước khi đọc")

            raw_bytes = path.read_bytes()
            if not raw_bytes:
                raise InputNotReadyError("Tệp ảnh đang rỗng (0 bytes)")

            if expected_identity is not None and file_identity(path) != expected_identity:
                raise InputNotReadyError("Tệp ảnh thay đổi trong lúc tạo snapshot RAM")

            # Giải mã toàn bộ pixel 1 lượt duy nhất (load() tự động ném lỗi nếu JPEG/PNG ghi thiếu byte)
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
        """Đọc ảnh keep_mask trắng-đen hỗ trợ đường dẫn Unicode."""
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
        """Ghi PNG qua file tạm cùng thư mục rồi os.replace nguyên tử (hỗ trợ Unicode)."""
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


@dataclass(slots=True)
class _LoadedSessionEntry:
    session: ort.InferenceSession
    input_name: str
    input_dtype: Any
    filter_type: int
    device_pref: str
    tier_index: int
    runtime_tiers: list[tuple[str, list[str], str]]
    tier_name: str
    model_name: str
    model_path: Path
    tier_confirmed: bool = False


class RemoveBgEngine:
    """Điều phối ONNX Runtime Session tốc độ cao, Hybrid Loader và tách nền ROI-First."""

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self.logger: logging.Logger = logger or logging.getLogger("photobooth_daemon")
        self._pool: dict[int, _LoadedSessionEntry] = {}
        self._active_entry: _LoadedSessionEntry | None = None
        self._last_used_mono: float = time.monotonic()

        self._keep_mask_path: Path | None = None
        self._keep_mask_mtime_ns: int = -1
        self._keep_mask_img: Image.Image | None = None

    @property
    def is_loaded(self) -> bool:
        return self._active_entry is not None

    @property
    def active_model_name(self) -> str:
        return self._active_entry.model_name if self._active_entry else ""

    @property
    def active_backend_name(self) -> str:
        return self._active_entry.tier_name if self._active_entry else "unloaded"

    def unload_model(self) -> None:
        """Giải phóng hoàn toàn mọi phiên ONNX khỏi RAM/VRAM."""
        if self._pool or self._active_entry is not None:
            self.logger.info("Giải phóng phiên model khỏi RAM/VRAM.")
        self._pool.clear()
        self._active_entry = None
        gc.collect()

    def check_idle_unload(self, idle_unload_sec: int) -> bool:
        """Tự động xả model nếu tiến trình ngầm nghỉ quá thời gian cấu hình (--idle-unload)."""
        if idle_unload_sec <= 0 or not self.is_loaded:
            return False
        if time.monotonic() - self._last_used_mono >= idle_unload_sec:
            self.logger.info("Đã nghỉ quá %ds; tạm xả model để tiết kiệm RAM/VRAM.", idle_unload_sec)
            self.unload_model()
            return True
        return False

    @staticmethod
    def _build_runtime_tiers(device_pref: str) -> list[tuple[str, list[str], str]]:
        available = ort.get_available_providers()
        tiers: list[tuple[str, list[str], str]] = []
        if device_pref in ("auto", "gpu"):
            if "DmlExecutionProvider" in available:
                tiers.append(("DirectML GPU", ["DmlExecutionProvider", "CPUExecutionProvider"], "dml"))
            elif "CUDAExecutionProvider" in available:
                tiers.append(("CUDA GPU", ["CUDAExecutionProvider", "CPUExecutionProvider"], "cuda"))
        tiers.append(("CPU ExecutionProvider", ["CPUExecutionProvider"], "cpu"))
        return tiers

    @staticmethod
    def _create_ort_session_hybrid(
        model_path: Path,
        providers: list[str],
        mode: str,
    ) -> ort.InferenceSession:
        """Hybrid Model Loader:

        - Đường dẫn thuần ASCII: nạp thẳng từ file trên đĩa (nhanh hơn ~26%, không nhân đôi 213 MB RAM).
        - Đường dẫn chứa ký tự Unicode (Tiếng Việt): đọc qua memory buffer an toàn tuyệt đối.
        - DirectML dùng ORT_DISABLE_ALL để trình biên dịch MetaCommand của DirectX 12 tự gộp TensorCore
          (nhanh gấp ~10 lần so với ORT_ENABLE_BASIC và không tràn VRAM).
        - CPU dùng ORT_ENABLE_ALL + đa luồng vật lý + lưu cache đồ thị .opt.onnx.
        """
        opts = ort.SessionOptions()
        opts.log_severity_level = 3

        path_str = str(model_path)
        is_ascii_path = path_str.isascii()

        if mode == "dml":
            opts.enable_mem_pattern = False
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            target_source_path = model_path
        elif mode == "cuda":
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            target_source_path = model_path
        else:
            # Không ép intra_op_num_threads = os.cpu_count() để ONNX Runtime tự dùng đúng
            # số nhân vật lý (tránh nghẽn Hyper-Threading làm đơ máy và chậm hơn ~20-30%).
            target_source_path = model_path
            if is_ascii_path and str(AppPaths.ORT_CACHE_DIR).isascii():
                try:
                    AppPaths.ORT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
                    stat = model_path.stat()
                    cache_file = AppPaths.ORT_CACHE_DIR / f"{model_path.stem}_{stat.st_size}.cpu.opt.onnx"
                    if cache_file.is_file() and cache_file.stat().st_size > 1024 * 1024:
                        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
                        target_source_path = cache_file
                    else:
                        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                        opts.optimized_model_filepath = str(cache_file)
                except OSError:
                    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            else:
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        if str(target_source_path).isascii():
            return ort.InferenceSession(str(target_source_path), sess_options=opts, providers=providers)

        model_bytes = target_source_path.read_bytes()
        try:
            return ort.InferenceSession(model_bytes, sess_options=opts, providers=providers)
        finally:
            del model_bytes
            gc.collect()

    def ensure_loaded(self, config: PhotoboothConfig, warmup: bool = False) -> None:
        """Nạp model đúng theo filter_type & device; hỗ trợ cả chế độ đơn model và keep_both_models."""
        desired_ft = 1 if int(config.filter_type) == 1 else 0
        desired_dev = config.device

        cached = self._pool.get(desired_ft)
        if cached is not None and cached.device_pref == desired_dev:
            self._active_entry = cached
            return

        if int(config.keep_both_models) == 0 and self._pool:
            self.unload_model()

        t0 = time.perf_counter()
        tiers = self._build_runtime_tiers(desired_dev)
        last_err: Exception | None = None

        for idx, (tier_name, providers, mode) in enumerate(tiers):
            prefer_fp32 = mode == "cpu"
            model_path, spec = ModelManager.ensure_model(
                desired_ft,
                logger=self.logger,
                prefer_fp32_cpu=prefer_fp32,
            )
            try:
                sess = self._create_ort_session_hybrid(model_path, providers, mode)
                in_meta = sess.get_inputs()[0]
                entry = _LoadedSessionEntry(
                    session=sess,
                    input_name=in_meta.name,
                    input_dtype=np.float16 if "float16" in in_meta.type else np.float32,
                    filter_type=desired_ft,
                    device_pref=desired_dev,
                    tier_index=idx,
                    runtime_tiers=tiers,
                    tier_name=tier_name,
                    model_name=model_path.name,
                    model_path=model_path,
                    tier_confirmed=False,
                )
                self._pool[desired_ft] = entry
                self._active_entry = entry
                self._last_used_mono = time.monotonic()

                # Chỉ làm nóng shader trên GPU (DirectML / CUDA); trên CPU không có shader GPU,
                # bỏ qua warmup giúp khởi động CPU nhanh ~2s thay vì tốn 13-18s chạy nháp!
                did_gpu_warmup = False
                if warmup and mode in ("dml", "cuda"):
                    dummy = np.zeros((1, 3, 1024, 1024), dtype=np.float32)
                    self._run_inference_with_fallback(dummy)
                    did_gpu_warmup = self._active_entry is not None and self._active_entry.tier_name != "CPU ExecutionProvider"

                elapsed = time.perf_counter() - t0
                self.logger.info(
                    "Sẵn sàng model %s (%s) trên [%s]%s trong %.2fs.",
                    spec.display_name,
                    self._active_entry.model_name,
                    self._active_entry.tier_name,
                    " (đã làm nóng shader GPU)" if did_gpu_warmup else "",
                    elapsed,
                )
                return
            except Exception as exc:
                last_err = exc
                self.logger.warning("Không khởi tạo được tầng %s: %s", tier_name, exc)
                gc.collect()

        raise RuntimeError(f"Không thể khởi tạo ONNX Runtime trên mọi tầng phần cứng: {last_err}")

    def preload_both_if_configured(self, config: PhotoboothConfig) -> None:
        """Làm nóng sẵn cả 2 model nếu người dùng bật keep_both_models=1."""
        if int(config.keep_both_models) != 1:
            self.ensure_loaded(config, warmup=True)
            return

        other_ft = 1 if int(config.filter_type) == 0 else 0
        from dataclasses import replace

        self.ensure_loaded(replace(config, filter_type=other_ft), warmup=True)
        self.ensure_loaded(config, warmup=True)

    def _run_inference_with_fallback(self, input_tensor: np.ndarray) -> np.ndarray:
        """Chạy suy luận; nếu GPU lỗi ở lượt đầu thì giải phóng VRAM và chuyển sang CPU (ưu tiên FP32 trên CPU)."""
        assert self._active_entry is not None
        entry = self._active_entry

        while True:
            try:
                cast_tensor = input_tensor.astype(entry.input_dtype, copy=False)
                outputs = entry.session.run(None, {entry.input_name: cast_tensor})
                if not entry.tier_confirmed:
                    entry.tier_confirmed = True
                    self.logger.info(
                        "Xác nhận suy luận ổn định trên [%s] cho %s.",
                        entry.tier_name,
                        entry.model_name,
                    )
                self._last_used_mono = time.monotonic()
                return outputs[-1]
            except Exception as infer_err:
                next_idx = entry.tier_index + 1
                if next_idx >= len(entry.runtime_tiers):
                    raise

                self.logger.warning(
                    "Tầng [%s] gặp lỗi suy luận (%s); giải phóng VRAM và chuyển sang tầng kế tiếp...",
                    entry.tier_name,
                    infer_err,
                )
                # Giải phóng hoàn toàn session GPU lỗi trước khi tạo session CPU
                self._pool.pop(entry.filter_type, None)
                entry.session = None  # type: ignore[assignment]
                gc.collect()

                switched = False
                while next_idx < len(entry.runtime_tiers):
                    tier_name, providers, mode = entry.runtime_tiers[next_idx]
                    model_path, _ = ModelManager.ensure_model(
                        entry.filter_type,
                        logger=self.logger,
                        prefer_fp32_cpu=(mode == "cpu"),
                    )
                    try:
                        sess = self._create_ort_session_hybrid(model_path, providers, mode)
                        in_meta = sess.get_inputs()[0]
                        new_entry = _LoadedSessionEntry(
                            session=sess,
                            input_name=in_meta.name,
                            input_dtype=np.float16 if "float16" in in_meta.type else np.float32,
                            filter_type=entry.filter_type,
                            device_pref=entry.device_pref,
                            tier_index=next_idx,
                            runtime_tiers=entry.runtime_tiers,
                            tier_name=tier_name,
                            model_name=model_path.name,
                            model_path=model_path,
                            tier_confirmed=False,
                        )
                        self._pool[entry.filter_type] = new_entry
                        self._active_entry = new_entry
                        entry = new_entry
                        self.logger.info("Đã chuyển sang [%s] (%s); thử lại ảnh hiện tại.", tier_name, model_path.name)
                        switched = True
                        break
                    except Exception as init_err:
                        self.logger.warning("Không khởi tạo được [%s]: %s", tier_name, init_err)
                        gc.collect()
                        next_idx += 1

                if not switched:
                    raise RuntimeError("Đã hết các tầng dự phòng GPU/CPU.") from infer_err

    def _get_keep_mask(self, keep_mask_spec: str) -> Image.Image | None:
        """Đọc và cache ảnh keep_mask trong RAM."""
        if not keep_mask_spec:
            self._keep_mask_path = None
            self._keep_mask_img = None
            self._keep_mask_mtime_ns = -1
            return None

        candidate = Path(keep_mask_spec).expanduser()
        if not candidate.is_absolute():
            candidate = (AppPaths.BASE_DIR / candidate).resolve()
        if not candidate.is_file():
            self.logger.warning("Không tìm thấy keep_mask '%s'; bỏ qua bước giữ vùng trắng.", candidate)
            return None

        stat = candidate.stat()
        if self._keep_mask_path == candidate and self._keep_mask_mtime_ns == stat.st_mtime_ns:
            return self._keep_mask_img

        mask_img = ImageIO.load_grayscale_mask(candidate)
        self._keep_mask_path = candidate
        self._keep_mask_mtime_ns = stat.st_mtime_ns
        self._keep_mask_img = mask_img
        return mask_img

    def process_image_file(
        self,
        src_path: Path,
        output_dir: Path,
        config: PhotoboothConfig,
        expected_identity: tuple[str, int, int] | None = None,
    ) -> dict[str, Any]:
        """Xử lý trọn vẹn 1 file ảnh với ROI-First Postprocessing và xuất PNG nguyên tử."""
        t_start = time.perf_counter()
        self.ensure_loaded(config, warmup=False)

        rgb_image = ImageIO.load_stable_rgb(src_path, expected_identity=expected_identity)
        orig_w, orig_h = rgb_image.size

        tensor = preprocess_rgb_to_nchw(rgb_image)
        raw_out = self._run_inference_with_fallback(tensor)
        alpha_mask = postprocess_matte_to_mask(
            raw_out,
            orig_size=(orig_w, orig_h),
            filter_type=config.filter_type,
        )

        keep_mask = self._get_keep_mask(config.keep_mask)
        rgba_result = compose_and_trim_fast(
            rgb_image=rgb_image,
            alpha_mask=alpha_mask,
            trim=config.trim,
            padding=config.trim_padding,
            alpha_threshold=config.alpha_threshold,
            keep_mask=keep_mask,
        )

        out_w, out_h = rgba_result.size
        dst_path = output_dir / f"{src_path.stem}.png"
        ImageIO.save_atomic_png(
            rgba_result,
            dst_path,
            compress_level=config.png_compress_level,
        )

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        return {
            "ok": True,
            "status": 200,
            "input_file": src_path.name,
            "output_file": str(dst_path),
            "orig_size": [orig_w, orig_h],
            "output_size": [out_w, out_h],
            "filter_type": config.filter_type,
            "trim": config.trim,
            "batch_mode": config.batch_mode,
            "trim_padding": config.trim_padding if config.trim == 1 else 0,
            "model": self.active_model_name,
            "backend": self.active_backend_name,
            "processing_time_ms": round(elapsed_ms, 1),
        }
