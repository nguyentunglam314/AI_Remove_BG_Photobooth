"""Bộ máy suy luận AI tách nền trên ONNX Runtime (DirectML / CUDA / CPU).

Chuyên trách duy nhất việc quản lý phiên `ort.InferenceSession` (nạp Hybrid, làm nóng shader,
tự động hạ cấp phần cứng khi thiếu VRAM) và điều phối pipeline xử lý 1 bức ảnh.
"""

from __future__ import annotations

import gc
import logging
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

from core.config import AppPaths, PhotoboothConfig
from core.cutout_math import (
    compose_and_trim_fast,
    postprocess_matte_to_mask,
    preprocess_rgb_to_nchw,
)
from core.folder_watcher import FileIdentity
from core.image_io import ImageIO, KeepMaskCache
from core.model_manager import ModelManager, ModelSpec


@dataclass(slots=True)
class _SessionEntry:
    """Trạng thái nội bộ của một phiên ONNX Runtime đang mở."""

    session: ort.InferenceSession
    input_name: str
    input_dtype: Any
    filter_type: int
    device_pref: str
    tier_index: int
    runtime_tiers: list[tuple[str, list[str], str]]
    tier_name: str
    model_name: str
    tier_confirmed: bool = False


class RemoveBgEngine:
    """Quản lý vòng đời phiên ONNX Runtime và thực thi pipeline tách nền ảnh."""

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self.logger: logging.Logger = logger or logging.getLogger("photobooth_daemon")
        self._pool: dict[int, _SessionEntry] = {}
        self._active_entry: _SessionEntry | None = None
        self._keep_mask_cache = KeepMaskCache()
        self._last_used_mono: float = time.monotonic()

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
        """Giải phóng toàn bộ phiên ONNX và cache khỏi RAM/VRAM."""
        if self._pool or self._active_entry is not None:
            self.logger.info("Giải phóng phiên model khỏi RAM/VRAM.")
        self._pool.clear()
        self._active_entry = None
        self._keep_mask_cache.clear()
        gc.collect()

    def check_idle_unload(self, idle_unload_sec: int) -> bool:
        """Xả model khỏi RAM/VRAM nếu thời gian nghỉ vượt ngưỡng `idle_unload_sec`."""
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
    def _create_ort_session(model_path: Path, providers: list[str], mode: str) -> ort.InferenceSession:
        """Khởi tạo phiên ONNX Runtime bằng cơ chế Hybrid (trực tiếp từ đĩa cho ASCII, buffer cho Unicode)."""
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        target_path = model_path

        if mode == "dml":
            opts.enable_mem_pattern = False
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        elif mode == "cuda":
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        else:
            if str(model_path).isascii() and str(AppPaths.ORT_CACHE_DIR).isascii():
                try:
                    AppPaths.ORT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
                    cache_file = AppPaths.ORT_CACHE_DIR / f"{model_path.stem}_{model_path.stat().st_size}.cpu.opt.onnx"
                    if cache_file.is_file() and cache_file.stat().st_size > 1024 * 1024:
                        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
                        target_path = cache_file
                    else:
                        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                        opts.optimized_model_filepath = str(cache_file)
                except OSError:
                    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            else:
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        if str(target_path).isascii():
            return ort.InferenceSession(str(target_path), sess_options=opts, providers=providers)

        model_bytes = target_path.read_bytes()
        try:
            return ort.InferenceSession(model_bytes, sess_options=opts, providers=providers)
        finally:
            del model_bytes
            gc.collect()

    def _open_tier_from(
        self,
        filter_type: int,
        device_pref: str,
        tiers: list[tuple[str, list[str], str]],
        start_index: int,
    ) -> tuple[_SessionEntry, ModelSpec, str]:
        """Thử mở tuần tự các tầng phần cứng từ `start_index` cho tới khi thành công."""
        last_err: Exception | None = None
        for idx in range(start_index, len(tiers)):
            tier_name, providers, mode = tiers[idx]
            model_path, spec = ModelManager.ensure_model(
                filter_type,
                logger=self.logger,
                prefer_fp32_cpu=(mode == "cpu"),
            )
            try:
                sess = self._create_ort_session(model_path, providers, mode)
                in_meta = sess.get_inputs()[0]
                entry = _SessionEntry(
                    session=sess,
                    input_name=in_meta.name,
                    input_dtype=np.float16 if "float16" in in_meta.type else np.float32,
                    filter_type=filter_type,
                    device_pref=device_pref,
                    tier_index=idx,
                    runtime_tiers=tiers,
                    tier_name=tier_name,
                    model_name=model_path.name,
                )
                return entry, spec, mode
            except Exception as exc:
                last_err = exc
                self.logger.warning("Không khởi tạo được tầng [%s]: %s", tier_name, exc)
                gc.collect()

        raise RuntimeError(f"Không thể khởi tạo ONNX Runtime trên mọi tầng phần cứng: {last_err}")

    def ensure_loaded(self, config: PhotoboothConfig, warmup: bool = False) -> None:
        """Đảm bảo phiên ONNX tương ứng với `config` đã sẵn sàng."""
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
        entry, spec, mode = self._open_tier_from(desired_ft, desired_dev, tiers, start_index=0)

        self._pool[desired_ft] = entry
        self._active_entry = entry
        self._last_used_mono = time.monotonic()

        did_gpu_warmup = False
        if warmup and mode in ("dml", "cuda"):
            dummy = np.zeros((1, 3, 1024, 1024), dtype=np.float32)
            self._run_inference_with_fallback(dummy)
            did_gpu_warmup = self.active_backend_name != "CPU ExecutionProvider"

        self.logger.info(
            "Sẵn sàng model %s (%s) trên [%s]%s trong %.2fs.",
            spec.display_name,
            self.active_model_name,
            self.active_backend_name,
            " (đã làm nóng shader GPU)" if did_gpu_warmup else "",
            time.perf_counter() - t0,
        )

    def preload_both_if_configured(self, config: PhotoboothConfig) -> None:
        """Nạp trước cả 2 model nếu `keep_both_models=1`, ngược lại chỉ nạp model hiện hành."""
        if int(config.keep_both_models) == 1:
            other_ft = 1 if int(config.filter_type) == 0 else 0
            self.ensure_loaded(replace(config, filter_type=other_ft), warmup=True)
        self.ensure_loaded(config, warmup=True)

    def _run_inference_with_fallback(self, input_tensor: np.ndarray) -> np.ndarray:
        """Thực thi suy luận; tự động giải phóng VRAM và hạ cấp sang CPU nếu GPU báo lỗi."""
        assert self._active_entry is not None
        entry = self._active_entry

        while True:
            try:
                cast_tensor = input_tensor.astype(entry.input_dtype, copy=False)
                outputs = entry.session.run(None, {entry.input_name: cast_tensor})
                if not entry.tier_confirmed:
                    entry.tier_confirmed = True
                    self.logger.info("Xác nhận suy luận ổn định trên [%s] cho %s.", entry.tier_name, entry.model_name)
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
                self._pool.pop(entry.filter_type, None)
                entry.session = None  # type: ignore[assignment]
                gc.collect()

                entry, _spec, _mode = self._open_tier_from(
                    entry.filter_type,
                    entry.device_pref,
                    entry.runtime_tiers,
                    start_index=next_idx,
                )
                self._pool[entry.filter_type] = entry
                self._active_entry = entry
                self.logger.info("Đã chuyển sang [%s] (%s); thử lại ảnh hiện tại.", entry.tier_name, entry.model_name)

    def process_image_file(
        self,
        src_path: Path,
        output_dir: Path,
        config: PhotoboothConfig,
        expected_identity: FileIdentity | None = None,
    ) -> dict[str, Any]:
        """Điều phối tuần tự pipeline tách nền 1 file ảnh và lưu kết quả PNG nguyên tử."""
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

        keep_mask = self._keep_mask_cache.get(config.keep_mask, logger=self.logger)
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
        ImageIO.save_atomic_png(rgba_result, dst_path, compress_level=config.png_compress_level)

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
