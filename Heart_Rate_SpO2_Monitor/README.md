# Heart Rate (BPM) & Oxygen Saturation (SpO2) Contactless rPPG Monitor (v2.0)

Ứng dụng đo đồng thời **Nhịp tim (BPM)** và **Độ bão hòa Oxy trong máu ngoại vi (SpO2 %)** không tiếp xúc qua webcam RGB theo kiến trúc **rPPG (POS + FFT)** kết hợp **Ratio-of-Ratios (Red/Blue AC/DC)**.

> **Cảnh báo y tế & kỹ thuật (Wellness / Screening Constraint):**  
> Phép đo SpO2 bằng camera ánh sáng khả kiến RGB phục vụ mục đích theo dõi sức khỏe tham khảo (*Wellness / Screening Only*), không thay thế thiết bị Pulse Oximeter hồng ngoại y tế chuyên dụng.

---

## 1. Cấu trúc dự án

```text
Heart_Rate_SpO2_Monitor/
├── models/
│   └── shape_predictor_68_face_landmarks.dat   # Trọng số Dlib 68 điểm mốc khuôn mặt
├── core/
│   ├── __init__.py
│   ├── face_tracker.py                         # Nhận diện mặt (0.5x HOG), 68 landmarks, ROI trán & 2 má, kiểm tra ánh sáng
│   ├── vital_signs_processor.py                # Xử lý kép: BPM (POS + Butterworth + FFT 4096) & SpO2 (AC/DC Ratio-of-Ratios)
│   └── visualizer.py                           # Vẽ khung xanh xoay theo góc đầu, 68 chấm đỏ đánh số, BPM/SpO2 & nhãn Wellness
├── tests/                                      # Bộ kiểm thử tự động (pytest)
├── main.py                                     # Điểm khởi chạy chính (đa luồng camera + khóa CAP_PROP_AUTO_WB = 0)
├── run_monitor.bat                             # Script khởi chạy nhanh trên Windows
├── requirements.txt                            # Phiên bản thư viện khóa chuẩn
└── environment.yml                             # Cấu hình môi trường Conda 'HR' (Python 3.9.18)
```

---

## 2. Cách chạy ứng dụng

### Cách 1: Chạy trực tiếp bằng môi trường `.venv` đã cài sẵn
```powershell
cd "Heart_Rate_SpO2_Monitor"
.\run_monitor.bat
```
Hoặc gọi trực tiếp Python:
```powershell
.\.venv\Scripts\python.exe main.py
```
*(Nhấn phím `q` trên cửa sổ video để thoát).*

### Cách 2: Khởi tạo qua Conda (`HR` - Python 3.9.18)
```powershell
conda env create -f environment.yml
conda activate HR
python main.py
```

---

## 3. Tham số tùy chỉnh & Hiệu chuẩn thực nghiệm

```powershell
.\.venv\Scripts\python.exe main.py --camera 0 --calib-a 100.0 --calib-b 5.5 --min-lum 80 --max-lum 220
```
- `--camera`: Chỉ số thiết bị webcam (mặc định `0`).
- `--video`: Đường dẫn file video `.mp4`/`.avi` để đo thử nghiệm offline.
- `--calib-a`, `--calib-b`: Hệ số hồi quy tuyến tính `SpO2 (%) = A - B * RoR` (mặc định `A = 100.0`, `B = 5.5`).
- `--detect-scale`: Tỷ lệ thu nhỏ khung hình khi chạy Dlib HOG detector để giữ tốc độ `>= 30 FPS` (mặc định `0.5`).

---

## 4. Điều kiện đo chuẩn cho SpO2 & BPM
1. **Ánh sáng trắng toàn phổ (CRI >= 85):** Độ sáng kênh `Y` từ `80` đến `220` và có đủ phổ kênh Xanh dương (`Blue`). Không đo dưới đèn ngủ vàng đơn sắc.
2. **Tắt các bộ lọc làm mịn da (Beauty Filter):** Đảm bảo webcam truyền tín hiệu RGB tự nhiên; ứng dụng tự động khóa `CAP_PROP_AUTO_WB = 0`.
3. **Giữ yên khuôn mặt trước camera 10–15 giây:** Sau giai đoạn nạp bộ đệm (`Calculating BPM & SpO2...`), màn hình sẽ xuất đồng thời `BPM: XX.XX` và `SpO2: XX.X%`.
