"""Điểm vào CLI Router siêu nhẹ cho AI_Remove_BG_Photobooth.

TUÂN THỦ QUY TẮC 1, 4 & 10:
- 100% Python Stdlib + core nhẹ (<= 160 dòng, khởi động < 5ms).
- Không đối số: chạy trực tiếp Hot-Daemon & Folder Watcher trên cửa sổ hiện tại.
- Hỗ trợ đầy đủ --start, --stop, --status, --photo và cấu hình thông qua config.json.
"""

from __future__ import annotations

import argparse
import multiprocessing
import os
import subprocess
import sys
from pathlib import Path

# Nếu người dùng gõ `python main.py` bằng Python ngoài hệ thống (thiếu DirectML GPU)
# trong khi dự án đã có sẵn `.venv\Scripts\python.exe`, tự động chuyển sang `.venv`!
if not getattr(sys, "frozen", False):
    _venv_py = Path(__file__).resolve().parent / ".venv" / "Scripts" / "python.exe"
    if (
        _venv_py.is_file()
        and Path(sys.executable).resolve() != _venv_py.resolve()
        and os.environ.get("_PHOTOBOOTH_VENV_REDIRECTED") != "1"
    ):
        _env = dict(os.environ)
        _env["_PHOTOBOOTH_VENV_REDIRECTED"] = "1"
        raise SystemExit(subprocess.call([str(_venv_py), str(Path(__file__).resolve()), *sys.argv[1:]], env=_env))

from core.config import AppPaths
from core.daemon_service import HotDaemonService, RemoveBgCommandController


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=AppPaths.APP_NAME,
        description=(
            "AI_Remove_BG_Photobooth (Offline 100%): Hot-Daemon tự động quét thư mục input/, "
            "tách nền chân dung (BEN2_Base) / vật thể (BiRefNet-lite FP16) và xuất PNG ra output/."
        ),
    )

    svc_group = parser.add_mutually_exclusive_group()
    svc_group.add_argument(
        "--start",
        action="store_true",
        help="Khởi chạy tiến trình Hot-Daemon ngầm (ẩn cửa sổ) luôn quét input/.",
    )
    svc_group.add_argument(
        "--stop",
        action="store_true",
        help="Dừng an toàn tiến trình Hot-Daemon đang chạy ngầm.",
    )
    svc_group.add_argument(
        "--status",
        action="store_true",
        help="Xem trạng thái hoạt động, model đang nạp và cấu hình config.json (JSON).",
    )
    svc_group.add_argument(
        "--photo",
        type=str,
        metavar="SPEC",
        help="Tách nền tức thì 1 file ảnh chỉ định thông qua Hot-Daemon.",
    )
    svc_group.add_argument(
        "--daemon-worker",
        action="store_true",
        help=argparse.SUPPRESS,
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Thư mục theo dõi ảnh đầu vào (mặc định: ./input).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Thư mục lưu ảnh PNG đã tách nền (mặc định: ./output).",
    )
    parser.add_argument(
        "--filter-type",
        type=int,
        choices=(0, 1),
        default=None,
        help="Ghi đè tạm thời chế độ lọc cho --photo (0: chân dung, 1: vật thể).",
    )
    parser.add_argument(
        "--trim",
        type=int,
        choices=(0, 1),
        default=None,
        help="Ghi đè tạm thời chế độ cắt viền + đệm 12px cho --photo (1: bật, 0: tắt).",
    )
    parser.add_argument(
        "--batch-mode",
        type=int,
        choices=(0, 1),
        default=None,
        help="Ghi đè chế độ quét input (0: đơn ảnh tức thì, 1: gom theo lô).",
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=("auto", "gpu", "cpu"),
        default=None,
        help="Chọn thiết bị suy luận (auto: ưu tiên GPU DirectML rồi hạ cấp CPU).",
    )
    parser.add_argument(
        "--idle-unload",
        type=int,
        default=None,
        help="Số giây không có ảnh mới để tạm xả model khỏi RAM/VRAM (0 = giữ nóng liên tục).",
    )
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
        extra: list[str] = []
        if args.input is not None:
            extra.extend(["--input", str(args.input.expanduser().resolve())])
        if args.output is not None:
            extra.extend(["--output", str(args.output.expanduser().resolve())])
        if args.batch_mode is not None:
            extra.extend(["--batch-mode", str(args.batch_mode)])
        if args.device is not None:
            extra.extend(["--device", args.device])
        if args.idle_unload is not None:
            extra.extend(["--idle-unload", str(args.idle_unload)])
        return RemoveBgCommandController.start_daemon(extra_args=extra)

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
