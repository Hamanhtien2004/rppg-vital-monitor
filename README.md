# Hệ Thống Đo Nhịp Tim (BPM) & Nồng Độ Oxy Máu (SpO2) Không Tiếp Xúc Qua Camera (rPPG v2.0)

Ứng dụng đa nền tảng (**GitHub Pages Web App** & **Python Desktop**) đo đồng thời **Nhịp tim (BPM)** và **Độ bão hòa Oxy trong máu ngoại vi (SpO2 %)** theo thời gian thực qua camera RGB, tích hợp **Tab Lịch sử đo trực tiếp cạnh màn hình** và xuất dữ liệu CSV / Báo cáo công nghệ.

- **Web App trực tuyến (GitHub Pages):** `https://hamanhtien2004.github.io/rppg-vital-monitor/`
- **Báo cáo công nghệ sử dụng:**
  - Bản Word: [`Bao_Cao_Cong_Nghe_Su_Dung_rPPG_BPM_SpO2.docx`](./Bao_Cao_Cong_Nghe_Su_Dung_rPPG_BPM_SpO2.docx)
  - Bản Markdown: [`Bao_Cao_Cong_Nghe_Su_Dung_rPPG_BPM_SpO2.md`](./Bao_Cao_Cong_Nghe_Su_Dung_rPPG_BPM_SpO2.md)

---

## Tính năng nổi bật
1. **Xử lý kép BPM & SpO2 100% tại thiết bị (Edge / Client-side):**
   - **Nhánh BPM:** Thuật toán chiếu trực giao tông da **POS (Plane-Orthogonal-to-Skin)** + Lọc thông dải **Butterworth bậc 4 không dịch pha (`0.75 – 3.0 Hz`)** + Cửa sổ Hamming + **FFT 4096 điểm** + Kiểm định SNR búp sóng chính.
   - **Nhánh SpO2:** Tỷ số hấp thụ quang học **Ratio-of-Ratios (`Red/Blue AC/DC`)** + Khóa cân bằng trắng `AWB` + Kiểm tra độ sáng kênh `Y` (`80..220`) & phổ kênh `Blue` + Kẹp sinh lý `[90.0%, 99.9%]`.
2. **Tab Lịch sử đo nằm ngay bên cạnh khung Camera:**
   - Tự động chốt kết quả đo mỗi 5 giây khi tín hiệu ổn định hoặc lưu thủ công 1 chạm.
   - Thống kê Trung bình / Thấp nhất / Cao nhất, xuất tệp Excel `.csv` (UTF-8 BOM) và tải trực tiếp Báo cáo Công nghệ `.docx`.
3. **Hai phiên bản song song:**
   - **`web/` & `docs/`:** Bản Web App tĩnh (`TypeScript + Vite + MediaPipe Face Landmarker WebAssembly`) chạy trên mọi trình duyệt máy tính & điện thoại qua HTTPS GitHub Pages.
   - **`Heart_Rate_SpO2_Monitor/`:** Bản Python Desktop (`OpenCV + Dlib 68 Landmarks + SciPy`) đạt `~45 FPS @ 720p`.

---

## Cách chạy trên máy cục bộ

### 1. Chạy bản Web App
```bash
cd web
npm install
npm run dev
```

### 2. Chạy bản Python Desktop
```powershell
python run_monitor.py
```
*(Nếu mới clone từ GitHub lần đầu, chạy `python Heart_Rate_SpO2_Monitor/download_model.py` để tự động tải bộ trọng số Dlib 68 điểm mốc).*
