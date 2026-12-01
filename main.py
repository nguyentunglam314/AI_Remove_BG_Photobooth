"""Điểm vào CLI Router siêu nhẹ cho AI_Remove_BG_Photobooth.

Chỉ đọc tham số dòng lệnh và điều hướng sang `RemoveBgCommandController` hoặc `HotDaemonService`
(100% Python Stdlib, không import thư viện AI nặng để thời gian khởi chạy < 5ms).
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import subprocess
import sys
from pathlib import Path


def _ensure_project_venv() -> None:
    """Tự động chuyển sang `.venv` của dự án nếu người dùng gõ `python main.py` ngoài hệ thống."""
    if getattr(sys, "frozen", False) or os.environ.get("_PHOTOBOOTH_VENV_REDIRECTED") == "1":
        return
    venv_py = Path(__file__).resolve().parent / ".venv" / "Scripts" / "python.exe"
    if venv_py.is_file() and Path(sys.executable).resolve() != venv_py.resolve():
        env = dict(os.environ, _PHOTOBOOTH_VENV_REDIRECTED="1")
        raise SystemExit(subprocess.call([str(venv_py), str(Path(__file__).resolve()), *sys.argv[1:]], env=env))


_ensure_project_venv()

from core.cli_controller import RemoveBgCommandController
from core.config import AppPaths
from core.daemon_service import HotDaemonService


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=AppPaths.APP_NAME,
        description=(
            "AI_Remove_BG_Photobooth (Offline 100%): Hot-Daemon tự động quét thư mục input/, "
            "tách nền chân dung (BEN2_Base) / vật thể (BiRefNet-lite FP16) và xuất PNG ra output/."
        ),
    )

    svc_group = parser.add_mutually_exclusive_group()
    svc_group.add_argument("--start", action="store_true", help="Bật ngầm Hot-Daemon (ẩn cửa sổ) luôn quét input/.")
    svc_group.add_argument("--stop", action="store_true", help="Dừng an toàn tiến trình Hot-Daemon đang chạy ngầm.")
    svc_group.add_argument("--status", action="store_true", help="Xem trạng thái hoạt động & cấu hình (JSON).")
    svc_group.add_argument("--photo", type=str, metavar="SPEC", help="Tách nền tức thì 1 file ảnh qua Hot-Daemon.")
    svc_group.add_argument("--daemon-worker", action="store_true", help=argparse.SUPPRESS)

    parser.add_argument("--input", type=Path, default=None, help="Thư mục theo dõi ảnh đầu vào (mặc định: ./input).")
    parser.add_argument("--output", type=Path, default=None, help="Thư mục lưu ảnh PNG kết quả (mặc định: ./output).")
    parser.add_argument("--filter-type", type=int, choices=(0, 1), default=None, help="Ghi đè chế độ lọc cho --photo.")
    parser.add_argument("--trim", type=int, choices=(0, 1), default=None, help="Ghi đè cắt viền + 12px cho --photo.")
    parser.add_argument("--batch-mode", type=int, choices=(0, 1), default=None, help="Ghi đè chế độ đơn ảnh(0)/lô(1).")
    parser.add_argument("--device", type=str, choices=("auto", "gpu", "cpu"), default=None, help="Thiết bị suy luận.")
    parser.add_argument("--idle-unload", type=int, default=None, help="Số giây rảnh để tạm xả model (0 = giữ nóng).")
    return parser


def main(argv: list[str] | None = None) -> int:
    if AppPaths.IS_FROZEN:
        multiprocessing.freeze_support()

    args = build_arg_parser().parse_args(argv)

    if args.stop:
        return RemoveBgCommandController.stop_daemon()
    if args.status:
        return RemoveBgCommandController.status_daemon()
    if args.start:
        return RemoveBgCommandController.start_daemon_from_args(args)
    if args.photo:
        return RemoveBgCommandController.execute_photo(
            photo_spec=args.photo,
            output_dir=args.output,
            filter_type=args.filter_type,
            trim=args.trim,
            device=args.device,
        )

    service = HotDaemonService(
        input_dir=args.input,
        output_dir=args.output,
        device_override=args.device,
        idle_unload_override=args.idle_unload,
        batch_mode_override=args.batch_mode,
    )
    return service.run_forever()


if __name__ == "__main__":
    raise SystemExit(main())
