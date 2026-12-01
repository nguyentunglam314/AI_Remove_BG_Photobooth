"""Trình đóng gói tự động 6 bước tạo bản Portable EXE độc lập 100% trên Windows.

Tuân thủ quy chuẩn đóng gói SKILL.md:
[1/6] Kiểm tra / cài đặt PyInstaller.
[2/6] Chuẩn bị đầy đủ 2 model ONNX (BEN2_Base & BiRefNet-general-lite) trong models/.
[3/6] Dừng an toàn Daemon đang chạy (nếu có) và dọn sạch build/ + dist/<APP_NAME>/.
[4/6] Sinh động file .spec tối ưu (EXCLUDED_PACKAGES, upx=False, nhúng DLL ONNX Runtime & models) và chạy PyInstaller.
[5/6] Nhúng VC++ Runtime DLLs, chép config.json/bat/README, sinh script kiểm chứng & chạy Isolated Smoke-Test.
[6/6] Tùy chọn nén thành dist/AI_Remove_BG_Photobooth_Portable.zip (--zip).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
APP_NAME = "AI_Remove_BG_Photobooth"
BUILD_DIR = ROOT_DIR / "build"
DIST_ROOT = ROOT_DIR / "dist"
APP_DIST_DIR = DIST_ROOT / APP_NAME
SPEC_PATH = ROOT_DIR / f"{APP_NAME}.spec"

EXCLUDED_PACKAGES = [
    "PyQt5",
    "PyQt6",
    "PySide2",
    "PySide6",
    "tkinter",
    "matplotlib",
    "scipy",
    "pytest",
    "IPython",
    "notebook",
    "jupyter",
    "pandas",
    "torch",
    "torchvision",
    "torchaudio",
    "cv2",
    "sympy",
    "onnx",
    "ml_dtypes",
]


def step_1_ensure_pyinstaller() -> None:
    print("\n[1/6] Kiểm tra công cụ đóng gói PyInstaller...", flush=True)
    if importlib.util.find_spec("PyInstaller") is not None:
        print("  -> PyInstaller đã sẵn sàng.", flush=True)
        return
    print("  -> Chưa có PyInstaller; đang tự động cài đặt qua pip...", flush=True)
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "pyinstaller>=6.0.0"],
        check=True,
    )


def step_2_prepare_models() -> list[Path]:
    print("\n[2/6] Kiểm tra và chuẩn bị bộ đôi Model ONNX tối ưu trong models/...", flush=True)
    from core.config import configure_logger
    from core.model_manager import ModelManager

    logger = configure_logger("photobooth_builder")
    paths = ModelManager.ensure_all_models_for_packaging(logger=logger)
    for p in paths:
        size_mb = p.stat().st_size / (1024 * 1024)
        print(f"  -> Sẵn sàng: {p.name} ({size_mb:.1f} MB)", flush=True)
    return paths


def step_3_stop_and_clean() -> None:
    print("\n[3/6] Dừng tiến trình ngầm (nếu đang chạy) và dọn thư mục build/dist...", flush=True)
    existing_exe = APP_DIST_DIR / "main.exe"
    if existing_exe.is_file():
        subprocess.run([str(existing_exe), "--stop"], check=False, cwd=str(APP_DIST_DIR))

    # Dừng cả daemon đang chạy ở thư mục mã nguồn nếu có
    subprocess.run([sys.executable, str(ROOT_DIR / "main.py"), "--stop"], check=False, cwd=str(ROOT_DIR))
    time.sleep(0.5)

    for folder in (BUILD_DIR, APP_DIST_DIR):
        if folder.exists():
            shutil.rmtree(folder, ignore_errors=False)
    SPEC_PATH.unlink(missing_ok=True)
    print("  -> Đã dọn sạch build/ và dist/AI_Remove_BG_Photobooth/.", flush=True)


def step_4_run_pyinstaller(model_paths: list[Path]) -> None:
    print("\n[4/6] Sinh cấu hình .spec và đóng gói bằng PyInstaller...", flush=True)
    datas_entries = ",\n        ".join(
        f"({ repr(str(p)) }, 'models')" for p in model_paths
    )
    excludes_repr = repr(EXCLUDED_PACKAGES)

    spec_content = f"""# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

ort_binaries = collect_dynamic_libs('onnxruntime')
ort_datas = collect_data_files('onnxruntime')

a = Analysis(
    [{repr(str(ROOT_DIR / 'main.py'))}],
    pathex=[{repr(str(ROOT_DIR))}],
    binaries=ort_binaries,
    datas=ort_datas + [
        {datas_entries}
    ],
    hiddenimports=[
        'remove_bg_engine',
        'core.config',
        'core.process_manager',
        'core.ipc_transport',
        'core.folder_watcher',
        'core.daemon_service',
        'core.cli_controller',
        'core.model_manager',
        'core.image_io',
        'core.cutout_math',
        'onnxruntime',
        'onnxruntime.capi._pybind_state',
        'PIL',
        'PIL.Image',
        'PIL.ImageOps',
        'PIL.PngImagePlugin',
        'PIL.JpegImagePlugin',
        'PIL.WebPImagePlugin',
        'PIL.BmpImagePlugin',
        'numpy',
    ],
    hookspath=[],
    hooksconfig={{}},
    runtime_hooks=[],
    excludes={excludes_repr},
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name='main',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=True,
    disable_windowed_traceback=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name={repr(APP_NAME)},
)
"""
    SPEC_PATH.write_text(spec_content, encoding="utf-8")

    subprocess.run(
        [
            sys.executable,
            "-m",
            "PyInstaller",
            "--noconfirm",
            "--clean",
            "--workpath",
            str(BUILD_DIR),
            "--distpath",
            str(DIST_ROOT),
            str(SPEC_PATH),
        ],
        check=True,
        cwd=str(ROOT_DIR),
    )
    SPEC_PATH.unlink(missing_ok=True)


def _bundle_vc_redist_dlls(internal_dir: Path) -> int:
    """Sao chép bổ sung các thư viện VC++ Runtime vào _internal/ để chạy trên Windows trắng."""
    patterns = (
        "vcruntime140.dll",
        "vcruntime140_1.dll",
        "msvcp140.dll",
        "msvcp140_1.dll",
        "msvcp140_2.dll",
        "concrt140.dll",
        "vcomp140.dll",
    )
    search_dirs: list[Path] = [Path(sys.executable).resolve().parent]
    sys_root = os.environ.get("SystemRoot", r"C:\Windows")
    search_dirs.append(Path(sys_root) / "System32")

    copied = 0
    for dll_name in patterns:
        target = internal_dir / dll_name
        if target.exists():
            continue
        for sdir in search_dirs:
            candidate = sdir / dll_name
            if candidate.is_file():
                shutil.copy2(candidate, target)
                copied += 1
                break
    return copied


def _write_verification_helpers(dist_app_dir: Path) -> None:
    verify_bat = dist_app_dir / "verify_portable.bat"
    verify_bat.write_text(
        "@echo off\n"
        "chcp 65001 >nul\n"
        "cd /d \"%~dp0\"\n"
        "echo [1/3] Khoi dong Hot-Daemon...\n"
        "\"main.exe\" --start\n"
        "if errorlevel 1 exit /b 1\n"
        "echo [2/3] Kiem tra trang thai...\n"
        "\"main.exe\" --status\n"
        "if errorlevel 1 exit /b 1\n"
        "echo [3/3] Dung Hot-Daemon...\n"
        "\"main.exe\" --stop\n"
        "echo KIEM TRA PORTABLE THANH CONG!\n"
        "pause\n",
        encoding="utf-8",
    )

    wsb_path = dist_app_dir / "test_in_windows_sandbox.wsb"
    wsb_path.write_text(
        "<Configuration>\n"
        "  <Networking>Disable</Networking>\n"
        "  <MappedFolders>\n"
        "    <MappedFolder>\n"
        f"      <HostFolder>{dist_app_dir}</HostFolder>\n"
        "      <SandboxFolder>C:\\Users\\WDAGUtilityAccount\\Desktop\\AI_Remove_BG_Photobooth</SandboxFolder>\n"
        "      <ReadOnly>false</ReadOnly>\n"
        "    </MappedFolder>\n"
        "  </MappedFolders>\n"
        "  <LogonCommand>\n"
        "    <Command>cmd.exe /c start cmd.exe /k \"cd /d C:\\Users\\WDAGUtilityAccount\\Desktop\\AI_Remove_BG_Photobooth && verify_portable.bat\"</Command>\n"
        "  </LogonCommand>\n"
        "</Configuration>\n",
        encoding="utf-8",
    )


def _run_isolated_smoke_test(dist_app_dir: Path) -> None:
    """Kiểm thử cô lập bản main.exe khi đã rút hoàn toàn Python khỏi PATH."""
    print("  -> Chạy Isolated Smoke-Test (môi trường cô lập không có Python)...", flush=True)
    from PIL import Image, ImageDraw

    smoke_env_dir = dist_app_dir / "logs" / "_smoke_env"
    smoke_env_dir.mkdir(parents=True, exist_ok=True)
    sys_root = os.environ.get("SystemRoot", r"C:\Windows")
    isolated_env = {
        "SystemRoot": sys_root,
        "WINDIR": sys_root,
        "PATH": str(Path(sys_root) / "System32") + os.pathsep + sys_root,
        "TEMP": str(smoke_env_dir),
        "TMP": str(smoke_env_dir),
        "USERPROFILE": str(smoke_env_dir),
        "LOCALAPPDATA": str(smoke_env_dir),
        "APPDATA": str(smoke_env_dir),
    }

    exe_path = dist_app_dir / "main.exe"
    smoke_in = dist_app_dir / "input" / "_smoke_test.jpg"
    smoke_out = dist_app_dir / "output" / "_smoke_test.png"

    try:
        # 1. Khởi chạy main.exe --start
        res_start = subprocess.run(
            [str(exe_path), "--start"],
            cwd=str(dist_app_dir),
            env=isolated_env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=90,
        )
        if res_start.returncode != 0:
            raise RuntimeError(f"main.exe --start thất bại:\n{res_start.stdout}\n{res_start.stderr}")

        # 2. Kiểm tra main.exe --status
        res_status = subprocess.run(
            [str(exe_path), "--status"],
            cwd=str(dist_app_dir),
            env=isolated_env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
        )
        status_json = json.loads(res_status.stdout)
        if not status_json.get("running"):
            raise RuntimeError(f"Daemon không ở trạng thái running: {res_status.stdout}")

        # 3. Thả 1 ảnh test mới vào input/ để xác minh Folder Watcher tự động lọc ra output/
        test_img = Image.new("RGB", (320, 400), (235, 240, 245))
        draw = ImageDraw.Draw(test_img)
        draw.ellipse((110, 60, 210, 170), fill=(210, 150, 125))
        draw.rounded_rectangle((85, 165, 235, 400), radius=30, fill=(35, 65, 130))
        t_drop = time.perf_counter()
        test_img.save(smoke_in, format="JPEG", quality=92)

        deadline = time.perf_counter() + 45.0
        while time.perf_counter() < deadline:
            if smoke_out.is_file() and smoke_out.stat().st_size > 0:
                break
            time.sleep(0.05)
        else:
            log_tail = ""
            log_file = dist_app_dir / "logs" / "service.log"
            if log_file.is_file():
                log_tail = log_file.read_text(encoding="utf-8", errors="replace")[-1500:]
            raise RuntimeError(f"Quá hạn chờ Folder Watcher xuất ảnh PNG. Log:\n{log_tail}")

        turnaround_s = time.perf_counter() - t_drop
        with Image.open(smoke_out) as check_png:
            check_png.load()
            if check_png.mode != "RGBA":
                raise RuntimeError(f"Ảnh xuất ra không phải RGBA: {check_png.mode}")
            out_size = check_png.size

        print(
            f"  -> Smoke-Test OK! Watcher tự lọc _smoke_test.jpg -> PNG RGBA {out_size} "
            f"trong {turnaround_s:.2f}s toàn trình.",
            flush=True,
        )
    finally:
        subprocess.run(
            [str(exe_path), "--stop"],
            cwd=str(dist_app_dir),
            env=isolated_env,
            check=False,
            capture_output=True,
            timeout=20,
        )
        smoke_in.unlink(missing_ok=True)
        smoke_out.unlink(missing_ok=True)
        shutil.rmtree(smoke_env_dir, ignore_errors=True)
        shutil.rmtree(dist_app_dir / "NVIDIA Corporation", ignore_errors=True)
        for lf in (dist_app_dir / "logs").glob("*"):
            if lf.name != ".gitkeep":
                if lf.is_dir():
                    shutil.rmtree(lf, ignore_errors=True)
                else:
                    lf.unlink(missing_ok=True)


def step_5_postprocess_and_verify() -> None:
    print("\n[5/6] Hậu xử lý gói Portable & Chạy kiểm thử cô lập...", flush=True)
    internal_dir = APP_DIST_DIR / "_internal"
    copied_vc = _bundle_vc_redist_dlls(internal_dir)
    print(f"  -> Đã bổ sung {copied_vc} thư viện VC++ Runtime vào _internal/.", flush=True)

    for sub in ("input", "output", "logs"):
        target_sub = APP_DIST_DIR / sub
        target_sub.mkdir(parents=True, exist_ok=True)
        (target_sub / ".gitkeep").touch()

    # Ghi config.json sạch mặc định ra cạnh main.exe để người dùng chỉnh trực tiếp
    dist_cfg = APP_DIST_DIR / "config.json"
    root_cfg = ROOT_DIR / "config.json"
    if root_cfg.is_file():
        shutil.copy2(root_cfg, dist_cfg)
    else:
        dist_cfg.write_text(
            json.dumps({"trim": 1, "filter_type": 0, "batch_mode": 0}, indent=2) + "\n",
            encoding="utf-8",
        )

    for asset_name in ("start_background.bat", "stop_background.bat", "README.md"):
        src_asset = ROOT_DIR / asset_name
        if src_asset.is_file():
            shutil.copy2(src_asset, APP_DIST_DIR / asset_name)

    _write_verification_helpers(APP_DIST_DIR)
    _run_isolated_smoke_test(APP_DIST_DIR)


def step_6_optional_zip(do_zip: bool) -> None:
    print("\n[6/6] Hoàn tất đóng gói bản phân phối...", flush=True)
    if not do_zip:
        print(f"  -> Gói Portable đã sẵn sàng tại: {APP_DIST_DIR}", flush=True)
        print("  -> (Thêm cờ --zip nếu muốn nén thành file .zip).", flush=True)
        return

    zip_base = DIST_ROOT / f"{APP_NAME}_Portable"
    zip_file = Path(f"{zip_base}.zip")
    zip_file.unlink(missing_ok=True)
    print(f"  -> Đang nén {zip_file.name}...", flush=True)
    archive_path = shutil.make_archive(str(zip_base), "zip", root_dir=DIST_ROOT, base_dir=APP_NAME)
    size_mb = Path(archive_path).stat().st_size / (1024 * 1024)
    print(f"  -> Đã tạo gói ZIP: {archive_path} ({size_mb:.1f} MB)", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=f"Đóng gói Portable EXE cho {APP_NAME}.")
    parser.add_argument(
        "--zip",
        action="store_true",
        help=f"Nén thư mục đóng gói thành dist/{APP_NAME}_Portable.zip.",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    try:
        step_1_ensure_pyinstaller()
        model_paths = step_2_prepare_models()
        step_3_stop_and_clean()
        step_4_run_pyinstaller(model_paths)
        step_5_postprocess_and_verify()
        step_6_optional_zip(args.zip)
        print(f"\nBUILD THÀNH CÔNG TRONG {time.perf_counter() - t0:.1f} GIÂY!")
        return 0
    except Exception as exc:
        print(f"\n[BUILD THẤT BẠI] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
