# AI_Remove_BG_Photobooth (Offline 100%)

**AI_Remove_BG_Photobooth** là công cụ tách nền ảnh tự động chạy **Offline 100%** trên Windows theo kiến trúc **Hot-Daemon** kết hợp **Zero-Syscall Folder Watcher (`os.scandir`)**. Công cụ giữ nóng mô hình AI và shader DirectX 12 sẵn dưới nền (mức chiếm dụng CPU khi chờ `~0.0%` kể cả trên máy cấu hình thấp), sử dụng bộ đôi mô hình ONNX tối ưu **`BEN2_Base`** (chuyên chân dung/tóc tơ) và **`BiRefNet-general-lite FP16`** (chuyên vật thể/sản phẩm) trên **ONNX Runtime DirectML (GPU) / CPU**.

---

## 1. Tính năng chính

- **Quét thư mục siêu nhẹ (`os.scandir`, `~0.0% CPU`) & Chế độ Đơn ảnh / Theo lô (`batch_mode`)**:
  - Đọc trực tiếp bảng thư mục Windows (`WIN32_FIND_DATA`) không phát sinh lệnh mở file phụ, không kích hoạt Antivirus quét lặp trên các máy cấu hình thấp (như Core i7 Gen 8 + Quadro P1000).
  - Hỗ trợ chuyển đổi linh hoạt giữa **`"batch_mode": 0`** (xử lý 1 ảnh tức thì chỉ sau `0.15s` tĩnh) và **`"batch_mode": 1`** (đợi cửa sổ `0.8s` gom theo lô).
- **Bộ đôi Model AI FP16 siêu gọn (~321 MB tổng 2 model, nhẹ hơn ~5 lần bản cũ) chạy thẳng trên GPU DirectML**:
  - `filter_type = 0` (**Chân dung**): **`BEN2_Base.onnx`** (`212.6 MB`) với kiến trúc *Confidence Guided Matting* giữ trọn sợi tóc tơ, voan mỏng (~`1.3s`/ảnh trên GPU DirectML phổ thông).
  - `filter_type = 1` (**Vật thể**): **`BiRefNet-general-lite-fp16.onnx`** (`108.1 MB`, backbone `swin_v1_tiny` tối ưu FP16 giảm 50% VRAM, sai lệch kênh Alpha `< 0.012/255`), cho đường cắt sản phẩm/đạo cụ sắc gọn (~`2.3s`/ảnh trên GPU DirectML).
- **Tối ưu tốc độ toàn diện (`Hybrid Model Loader` + `Shader Pre-Warmup` + `ROI-First Postprocessing`)**:
  - Nạp model trực tiếp từ Page Cache HĐH khi đường dẫn thuần ASCII (nhanh hơn ~26%, giảm 213 MB RAM) và tự chuyển sang đọc memory buffer khi thư mục có dấu tiếng Việt.
  - Làm nóng sẵn shader DirectX 12 ngay lúc bật Daemon để bức ảnh đầu tiên của khách đạt tốc độ tối đa.
  - Thuật toán hậu xử lý **ROI-First**: tìm hộp bao trên mặt nạ trước rồi chỉ cắt đúng vùng chứa người trên ảnh gốc để ghép kênh RGBA, nhanh gấp **~2.5 lần** trên ảnh máy cơ 24MP.
- **Cắt viền thông minh (`trim`) kèm đệm cứng `12px` (Expand Canvas)**: Khi `"trim": 1`, tự động cắt sát hộp bao chủ thể và mở rộng khung đệm đúng `12px` trong suốt ở cả 4 phía (kể cả khi chủ thể chạm sát mép ảnh gốc — lý tưởng làm sticker hoặc vẽ viền stroke trắng).
- **Cấu hình `config.json` Hot-Reload tức thì**: Sửa `"trim"`, `"filter_type"` hoặc `"batch_mode"` trong `config.json` lúc tool đang chạy ngầm sẽ tự động áp dụng ngay cho bức ảnh kế tiếp mà không cần khởi động lại Daemon.
- **Bỏ qua ảnh cũ an toàn & Ghi PNG nguyên tử**: Bỏ qua ảnh tồn đọng lúc mới bật tool nhưng vẫn nhận diện nếu ảnh bị ghi đè nội dung mới; xuất duy nhất `output/<tên_file>.png` qua file tạm `.tmp` (`compress_level=1`) rồi `os.replace()`.

---

## 2. Cấu trúc thư mục dự án

```text
AI_Remove_BG_Photobooth/
├── models/                           # Trọng số Offline: BEN2_Base.onnx & BiRefNet-general-lite-fp16.onnx
├── input/                            # Thư mục theo dõi ảnh chụp đầu vào (.jpg, .jpeg, .png, .webp, .bmp)
├── output/                           # Xuất duy nhất ảnh tách nền trong suốt <tên_file>.png
├── logs/                             # Chứa service.log (xoay vòng), service.pid, service_ipc.json
│
├── core/                             # Gói hạ tầng & xử lý tách lớp theo Single Responsibility (Clean OOP):
│   ├── __init__.py                   # Khởi tạo gói rỗng (0ms cold-import overhead)
│   ├── config.py                     # AppPaths, PhotoboothConfig, ConfigManager (Hot-Reload), PathResolver, Logger
│   ├── process_manager.py            # Quản lý PID bằng Win32 API & bật tiến trình ngầm ẩn cửa sổ CMD
│   ├── ipc_transport.py              # HotIpcServer & HotIpcClient qua TCP 127.0.0.1 cổng động (< 1ms)
│   ├── folder_watcher.py             # InputFolderWatcher: quét os.scandir (~0% CPU), độ tĩnh & đếm thử lại file lỗi
│   ├── daemon_service.py             # HotDaemonService: vòng lặp điều phối sự kiện giữa Watcher, IPC và AI Engine
│   ├── cli_controller.py             # RemoveBgCommandController: thực thi CLI --start/--stop/--status/--photo 3 tầng
│   ├── model_manager.py              # ModelSpec & ModelManager: quản lý kho model Offline, tải & chuyển đổi FP16
│   ├── image_io.py                   # ImageIO (đọc snapshot RAM + EXIF, ghi PNG nguyên tử) & KeepMaskCache
│   └── cutout_math.py                # Tiền xử lý float32 ImageNet, hậu xử lý Alpha & ROI-First Trim + Pad 12px
│
├── remove_bg_engine.py               # RemoveBgEngine: quản lý phiên ONNX Runtime (GPU/CPU) & điều phối 1 ảnh
├── main.py                           # CLI Router siêu nhẹ (95 dòng, 100% Stdlib, khởi động < 5ms)
├── config.json                       # Cấu hình vận hành {"trim": 1, "filter_type": 0, "batch_mode": 0}
│
├── build_exe.py                      # Script tự động đóng gói PyInstaller 6 bước + VC++ DLL + Smoke-Test cô lập
├── build_exe.bat                     # 1-click đóng gói ra dist/AI_Remove_BG_Photobooth/
├── start_background.bat              # 1-click bật Hot-Daemon chạy ngầm ẩn cửa sổ & canh quét input/
├── stop_background.bat               # 1-click dừng an toàn Hot-Daemon
├── .gitignore                        # Loại trừ file runtime/build, giữ nguyên khung thư mục
├── requirements.txt                  # Thư viện runtime tối giản (numpy, Pillow, onnxruntime-directml)
└── README.md                         # Tài liệu hướng dẫn vận hành, thuật toán & đặc tả cấu hình
```

---

## 3. Cài đặt môi trường (Chạy từ mã nguồn)

Yêu cầu **Windows 10/11 x64** và **Python 3.10 – 3.12+**:

```powershell
# 1. Tạo môi trường ảo (khuyên dùng)
python -m venv .venv
.\.venv\Scripts\activate

# 2. Cài đặt thư viện runtime
pip install -r requirements.txt
```

*(Nếu muốn tự chuyển đổi từ model FP32 sang FP16 khi phát triển từ mã nguồn trống, cài thêm `pip install onnx`. Bản đóng gói Portable EXE đã nhúng sẵn model FP16 tối ưu).*

---

## 4. Cách chạy CLI & Quản lý Hot-Daemon

### A. Chế độ chạy ngầm tự động quét `input/` (Khuyên dùng cho Photobooth)

```powershell
# Bật chạy ngầm ẩn hoàn toàn cửa sổ (nhấp đúp start_background.bat hoặc chạy lệnh):
.\start_background.bat
python main.py --start
main.exe --start

# Xem trạng thái Daemon, model đang nạp, cấu hình hiện hành và thống kê số ảnh:
python main.py --status
main.exe --status

# Dừng an toàn Daemon chạy ngầm (nhấp đúp stop_background.bat hoặc chạy lệnh):
.\stop_background.bat
python main.py --stop
main.exe --stop

# Chạy trực tiếp trên cửa sổ Console hiện tại để theo dõi log thời gian thực (Ctrl+C để dừng):
python main.py
main.exe
```

### B. Tách lẻ tức thì 1 ảnh qua CLI & Tùy chọn tiết kiệm tài nguyên

```powershell
# Tách lẻ 1 bức ảnh thông qua Hot-Daemon đang nóng sẵn:
python main.py --photo "input/IMG_0001.jpg"
main.exe --photo "IMG_0001"

# Ghi đè tạm thời chế độ lọc vật thể (filter_type=1) hoặc tắt trim (trim=0) cho 1 ảnh lẻ:
python main.py --photo "product.jpg" --filter-type 1 --trim 0

# Bật Daemon ép chạy CPU và tự động xả model khỏi RAM nếu nghỉ quá 60 giây:
python main.py --start --device cpu --idle-unload 60
```

---

## 5. Giải thích Thuật toán xử lý & Đặc tả `config.json`

### A. Quy trình xử lý tối ưu tốc độ trên mỗi bức ảnh
1. **Kiểm tra khóa đóng file Win32 & Giải mã 1 lượt (`CreateFileW` + `load_stable_rgb`)**: Kiểm tra file đã được đóng hoàn toàn bởi tiến trình chụp (`FILE_SHARE_READ`), đọc snapshot vào RAM 1 lượt duy nhất và xoay chuẩn chiều chụp `EXIF transpose`.
2. **Tiền xử lý Vector hóa `float32` (`preprocess_rgb_to_nchw`)**: Thu phóng bản sao về `1024x1024`, chia `255.0` và chuẩn hóa ImageNet `mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`.
3. **Suy luận GPU DirectML MetaCommand (`ORT_DISABLE_ALL`)**: Cho phép trình biên dịch nội bộ của DirectX 12 gộp thẳng TensorCore FP16 không tốn bước biến đổi trung gian của CPU, tăng tốc gấp nhiều lần và giảm một nửa VRAM.
4. **Hậu xử lý `ROI-First` & Đệm cứng `12px` (`compose_and_trim_fast`)**:
   - Nếu `"trim": 0`: Giữ nguyên kích thước `(orig_w, orig_h)` của ảnh gốc.
   - Nếu `"trim": 1`: Xác định hộp bao `(x1, y1, x2, y2)` trực tiếp trên mặt nạ đơn kênh (`alpha > 8`), chỉ cắt vùng giao nhau trên ảnh RGB gốc rồi đặt vào khung **Expand Canvas** rộng `(x2 - x1 + 24, y2 - y1 + 24)` — đảm bảo đủ đúng `12px` trong suốt ở cả 4 phía kể cả cạnh chạm sát mép ảnh gốc, đồng thời giảm >50% thời gian hậu xử lý trên ảnh 24MP.
5. **Xuất PNG nguyên tử (`ImageIO.save_atomic_png`)**: Nén nhanh Lossless (`compress_level=1`) ra file `.tmp` rồi `os.replace()` sang `output/<tên_file>.png`.

### B. Đặc tả file cấu hình `config.json` (Hỗ trợ Hot-Reload & Mở rộng)

Mặc định `config.json` đặt ở thư mục gốc gồm 3 thuộc tính chính:

```json
{
  "trim": 1,
  "filter_type": 0,
  "batch_mode": 0
}
```

Bảng đặc tả đầy đủ các trường hỗ trợ trong `config.json`:

| Tên trường | Kiểu | Mặc định | Ý nghĩa & Giá trị hợp lệ |
| :--- | :---: | :---: | :--- |
| `trim` | `int` | `1` | **`1`**: Thực hiện `trim()` sau khi lọc kèm padding xung quanh `12px` (Expand Canvas).<br>**`0`**: Giữ nguyên kích thước khung ảnh gốc. |
| `filter_type` | `int` | `0` | **`0`**: Lọc nền cho **chân dung** (`BEN2_Base.onnx`).<br>**`1`**: Lọc nền cho **vật thể** (`BiRefNet-general-lite-fp16.onnx`). |
| `batch_mode` | `int` | `0` | **`0`**: **Xử lý 1 ảnh tức thì** ngay khi file vừa đóng xong (`~0.05s`, tối ưu cho Photobooth Live).<br>**`1`**: **Xử lý gom theo lô** (đợi cửa sổ `0.8s` để gom nhiều ảnh copy cùng lúc thành 1 lô). |
| `trim_padding` *(mở rộng)* | `int` | `12` | Độ rộng viền trong suốt đệm xung quanh chủ thể (pixel) khi `trim = 1`. |
| `alpha_threshold` *(mở rộng)* | `int` | `8` | Ngưỡng kênh Alpha (`0–254`) để xác định ranh giới chủ thể khi tính hộp bao `trim`. |
| `keep_both_models` *(mở rộng)* | `int` | `0` | **`1`**: Giữ nóng đồng thời cả 2 model trong RAM/VRAM để đổi `filter_type` tức thì `0ms` (dành cho máy dư RAM). |
| `device` *(mở rộng)* | `str` | `"auto"` | `"auto"` (ưu tiên GPU DirectML rồi hạ cấp CPU), `"gpu"` hoặc `"cpu"`. |
| `idle_unload` *(mở rộng)* | `int` | `0` | Số giây không có ảnh mới để tạm giải phóng model khỏi RAM/VRAM (`0` = giữ nóng liên tục). |
| `single_quiet_seconds` *(mở rộng)* | `float` | `0.15` | Khoảng tĩnh ngắn (giây) khi `batch_mode = 0` trước khi đọc ảnh. |
| `batch_quiet_seconds` *(mở rộng)* | `float` | `0.8` | Thời gian chờ gom lô (giây) khi `batch_mode = 1`. |
| `png_compress_level` *(mở rộng)* | `int` | `1` | Mức nén PNG không mất dữ liệu (`0–9`); mức `1` tối ưu tốc độ lưu cho ảnh độ phân giải lớn. |
| `keep_mask` *(mở rộng)* | `str` | `""` | Đường dẫn tới ảnh mask đen-trắng tùy chọn (vùng trắng được ép giữ lại không bị xóa). |

### C. Đặc tả JSON phản hồi khi kiểm tra trạng thái (`main.exe --status`)

Khi gọi `python main.py --status` hoặc `main.exe --status`, chương trình in ra chuỗi JSON chuẩn để phần mềm Photobooth bên ngoài dễ dàng đọc tự động (kiểm tra tiến trình ngầm, hiển thị trạng thái phần cứng) hoặc để kỹ thuật viên kiểm tra nhanh cấu hình đang áp dụng:

```json
{
  "ok": true,
  "status": 200,
  "running": true,
  "pid": 14820,
  "started_at": "2026-12-02T01:45:00",
  "uptime_sec": 64.2,
  "input_dir": "D:\\AI_Remove_BG_Photobooth\\input",
  "output_dir": "D:\\AI_Remove_BG_Photobooth\\output",
  "config_file": "D:\\AI_Remove_BG_Photobooth\\config.json",
  "model_loaded": true,
  "active_model": "BEN2_Base.onnx",
  "active_backend": "DirectML GPU",
  "config": {
    "trim": 1,
    "filter_type": 0,
    "batch_mode": 0,
    "trim_padding": 12,
    "alpha_threshold": 8,
    "device": "auto",
    "idle_unload": 0,
    "keep_both_models": 0,
    "effective_quiet_seconds": 0.15
  },
  "totals": {
    "ok": 8,
    "fail": 0
  }
}
```

Bảng giải thích ý nghĩa các trường dữ liệu trong JSON phản hồi:

| Tên trường | Kiểu | Ý nghĩa & Giá trị trả về |
| :--- | :---: | :--- |
| `ok` | `bool` | **`true`**: Lệnh kiểm tra trạng thái thực thi thành công.<br>**`false`**: Gặp lỗi khi giao tiếp IPC nội bộ. |
| `status` | `int` | Mã trạng thái phản hồi chuẩn (`200` = bình thường; `400` / `500` = lỗi truy vấn IPC). |
| `running` | `bool` | **`true`**: Tiến trình ngầm Hot-Daemon đang hoạt động.<br>**`false`**: Daemon hiện đang tắt (cần gọi `--start` nếu muốn chạy ngầm). |
| `pid` | `int` / `null` | Mã tiến trình Windows (Process ID) của Daemon đang chạy; trả về `null` khi `running = false`. |
| `started_at` | `str` | Thời điểm bắt đầu bật Daemon theo định dạng ISO-8601 (chỉ xuất hiện khi `running = true`). |
| `uptime_sec` | `float` | Tổng số giây Daemon đã hoạt động liên tục kể từ lúc bật (chỉ xuất hiện khi kết nối trực tiếp qua IPC). |
| `input_dir` | `str` | Đường dẫn tuyệt đối của thư mục đầu vào mà Daemon đang canh quét ảnh mới. |
| `output_dir` | `str` | Đường dẫn tuyệt đối của thư mục xuất ảnh tách nền `.png`. |
| `config_file` | `str` | Đường dẫn tuyệt đối tới tệp `config.json` đang được theo dõi Hot-Reload. |
| `model_loaded` | `bool` | **`true`**: Model AI đã nạp sẵn trong VRAM/RAM, sẵn sàng tách nền tức thì.<br>**`false`**: Model đang tạm xả khỏi bộ nhớ (khi bật `idle_unload > 0` và nghỉ quá hạn) hoặc đang khởi tạo. |
| `active_model` | `str` | Tên file model ONNX đang giữ nóng (`"BEN2_Base.onnx"` hoặc `"BiRefNet-general-lite-fp16.onnx"`; `""` nếu chưa nạp). |
| `active_backend` | `str` | Phần cứng thực tế đang chạy suy luận AI: `"DirectML GPU"` (chạy bằng card đồ họa) hoặc `"CPU"`. |
| `config` | `object` | Toàn bộ thông số cấu hình hiện hành đang áp dụng thực tế sau khi đọc/Hot-Reload từ `config.json` (xem chi tiết tại Mục 5.B). |
| `config.effective_quiet_seconds` | `float` | Thời gian đợi file đóng ổn định thực tế đang áp dụng (giây): tự động lấy `single_quiet_seconds` khi `batch_mode = 0` hoặc `batch_quiet_seconds` khi `batch_mode = 1`. |
| `totals.ok` | `int` | Tổng số ảnh đã tách nền và lưu PNG **thành công** kể từ lúc bật phiên Daemon hiện tại. |
| `totals.fail` | `int` | Tổng số ảnh xử lý **thất bại** trong phiên hiện tại (ví dụ: file ảnh đầu vào bị hỏng nặng). |
| `ipc_reachable` *(dự phòng)* | `bool` | Chỉ xuất hiện với giá trị `false` khi tiến trình `pid` vẫn đang sống nhưng socket IPC tạm thời chưa phản hồi (trạng thái lúc này được đọc dự phòng từ `logs/service_ipc.json`). |

*(Lưu ý: Khi Daemon đang tắt — `"running": false`, `"pid": null` — phản hồi JSON chỉ trả về các thông tin tĩnh gồm `ok`, `status`, `running`, `pid`, `input_dir`, `output_dir`, `config_file` và `config`).*

---

## 6. Hướng dẫn đóng gói Portable `EXE` độc lập

```powershell
# Đóng gói ra thư mục dist/AI_Remove_BG_Photobooth/
python build_exe.py
# (Hoặc nhấp đúp build_exe.bat)

# Đóng gói kèm nén thành dist/AI_Remove_BG_Photobooth_Portable.zip
python build_exe.py --zip
```

Trình đóng gói tự động thực hiện đủ **6 bước** (chuẩn bị cặp model gọn nhẹ `BEN2_Base.onnx` + `BiRefNet-general-lite-fp16.onnx`, nhúng VC++ Runtime DLL, chép `config.json`, và chạy **Isolated Smoke-Test** đo thời gian phản hồi thực tế trong môi trường cô lập không có Python).
