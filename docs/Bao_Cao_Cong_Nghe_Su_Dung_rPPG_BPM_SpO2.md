# BÁO CÁO CÔNG NGHỆ SỬ DỤNG
## HỆ THỐNG ĐO NHỊP TIM (BPM) & NỒNG ĐỘ OXY TRONG MÁU (SpO2) KHÔNG TIẾP XÚC QUA CAMERA (rPPG v2.0 — DESKTOP & GITHUB PAGES WEB APP)

- **Chủ sở hữu / Triển khai:** `Hamanhtien2004`
- **Chỉ số sinh tồn đo đồng thời:** Nhịp tim (`BPM`) & Độ bão hòa Oxy máu ngoại vi (`SpO2 %`)
- **Công nghệ lõi:** Remote Photoplethysmography (`rPPG - POS + FFT 4096`) & Quang phổ hấp thụ kép (`Red/Blue Ratio-of-Ratios`)
- **Kiến trúc triển khai:** Đa nền tảng — **Web App tĩnh trên tên miền GitHub Pages (100% Client-side WebAssembly/TypeScript)** & **Desktop App (Python 3.10 + OpenCV + Dlib)**
- **Sai số mục tiêu & đạt được:** Mục tiêu `BPM ±4`, `SpO2 ±2%` | Kiểm thử mô phỏng đạt `BPM <= ±2.0`, `SpO2 <= ±1.0%` @ `44.9 FPS (720p)`

---

## 1. Tổng Quan Kiến Trúc Đa Nền Tảng

Hệ thống được thiết kế theo kiến trúc xử lý biên (**100% Edge / Client-side Computing**) giúp toàn bộ luồng hình ảnh khuôn mặt được xử lý trực tiếp trên thiết bị của người dùng, không truyền video về máy chủ trung gian, đảm bảo quyền riêng tư tuyệt đối và cho phép vận hành trực tiếp trên **tên miền GitHub Pages (`HTTPS`)** mà không cần máy chủ phụ trợ (Backend Server).

| Thành phần hệ thống | Bản Web App (GitHub Pages HTTPS) | Bản Desktop (Windows Local) |
| :--- | :--- | :--- |
| **Thu nhận Video** | WebRTC `navigator.mediaDevices.getUserMedia` (720p @ 30 FPS, yêu cầu khóa `whiteBalanceMode: manual`) | OpenCV `VideoCapture` đa luồng (`ThreadedCamera`, khóa cứng `CAP_PROP_AUTO_WB = 0`) |
| **Định vị Khuôn mặt & Điểm mốc** | **MediaPipe Face Landmarker** (`@mediapipe/tasks-vision` WebAssembly / WebGL GPU, 478 điểm mốc 3D) | **Dlib HOG Detector** (thu nhỏ `0.5x` tăng tốc 4 lần) + `shape_predictor_68_face_landmarks.dat` |
| **Tách Vùng Da Sạch (ROI)** | Đa giác Trán + Má trái + Má phải trên HTML5 Offscreen Canvas, loại bỏ mắt/lông mày/miệng & điểm lóa trắng `>= 252` | Mặt nạ đa giác `cv2.fillPoly` xoay theo trục lông mày `19..24` & hai gò má, khử bão hòa trắng |
| **Xử lý Tín hiệu Kép (DSP)** | Engine **TypeScript DSP** thuần: Nội suy 30 Hz, lọc IIR Butterworth bậc 4 hai chiều (`filtfilt`), POS, FFT Radix-2 4096 điểm, RoR | **NumPy 1.23.5 + SciPy 1.10.1**: `np.interp` 30 Hz, `signal.butter` + `signal.filtfilt`, `scipy.fft.rfft` 4096 điểm, RoR |
| **Tab Lịch sử đo & Xuất dữ liệu** | Cột/Tab **Lịch sử đo** cạnh khung camera, lưu bền vững vào `localStorage`, thống kê TB/Min/Max, xuất `.csv` & tải Báo cáo `.docx` | Cột/Tab **Lịch sử đo & Thống kê** gắn trực tiếp cạnh khung OpenCV (`1640×720`), tự động lưu `history/measurement_history.csv` |
| **Hạ tầng Triển khai** | **Vite 6 + GitHub Actions CI/CD** tự động xuất bản lên **GitHub Pages** (`docs/` & `gh-pages`) | Môi trường ảo `.venv` / Conda `HR` + tích hợp nút chạy **▶️ (`F5`)** trong VS Code / Antigravity |

---

## 2. Cơ Sở Quang Học & Thuật Toán Lõi

### 2.1. Nhánh 1 — Tính toán Nhịp tim (BPM) bằng Thuật toán POS & FFT 4096 điểm
1. **Chuẩn hóa & Chiếu trực giao tông da (Plane-Orthogonal-to-Skin — POS):**
   Trên cửa sổ trượt `10–15 giây` đã nội suy đều về tần số lấy mẫu $f_s = 30.0\text{ Hz}$, ba chuỗi trung bình không gian $R(t), G(t), B(t)$ được chuẩn hóa theo giá trị trung bình cửa sổ để triệt tiêu cường độ sáng nền:
   $$C_n(t) = \frac{C(t)}{\mu_C} - 1, \quad C \in \{R, G, B\}$$
   Chiếu lên hai trục trực giao với vector phản xạ bề mặt da:
   $$S_1(t) = G_n(t) - B_n(t), \qquad S_2(t) = G_n(t) + B_n(t) - 2R_n(t)$$
   $$h(t) = S_1(t) + \frac{\sigma(S_1)}{\sigma(S_2) + \varepsilon} S_2(t)$$
2. **Lọc số không dịch pha & Phân tích phổ tần số:**
   - Khử xu hướng tuyến tính (`Linear Detrending`) và lọc qua bộ lọc thông dải **Butterworth bậc 4 hai chiều (`Zero-phase filtfilt`)** trong dải tần sinh lý $[0.75\text{ Hz}, 3.0\text{ Hz}]$ (tương ứng `45 – 180 BPM`).
   - Nhân cửa sổ **Hamming** để giảm rò phổ và biến đổi **FFT 4096 điểm** (độ phân giải lưới tần số `0.0073 Hz ≈ 0.44 BPM`).
3. **Cổng kiểm soát chất lượng tín hiệu (Main-Lobe Integrated SNR Gate):**
   - Tích phân công suất trên búp sóng chính quanh đỉnh phổ $|f - f_{\text{peak}}| \le 0.10\text{ Hz}$ chia cho tổng công suất toàn dải $[0.75, 3.0]\text{ Hz}$. Chỉ xuất nhịp tim $\text{BPM} = 60 \times f_{\text{peak}}$ khi tỷ số $\text{SNR}_{\text{lobe}} \ge 0.42$ và làm mượt qua trung bình trượt 8 kết quả gần nhất.

### 2.2. Nhánh 2 — Tính toán Nồng độ Oxy máu ($\text{SpO}_2$) bằng Ratio-of-Ratios (Red/Blue)
1. **Nguyên lý hấp thụ quang phổ khả kiến:**
   - **Kênh Đỏ (`Red ~ 620–700 nm`):** $\text{HbO}_2$ phản xạ mạnh, $\text{Hb}$ khử oxy hấp thụ mạnh → biên độ dao động xung kênh Red biến thiên nhạy theo tỷ lệ khử oxy.
   - **Kênh Xanh dương (`Blue ~ 450–495 nm`):** Đóng vai trò bước sóng tham chiếu thay thế hồng ngoại trên cảm biến CMOS RGB thương mại.
2. **Tách thành phần nền tĩnh (`DC`) và xung động mạch (`AC`):**
   - `DC_Red`, `DC_Blue`: Trung bình đầu ra bộ lọc thông thấp **Butterworth bậc 4** ($f_c = 0.5\text{ Hz}$).
   - `AC_Red`, `AC_Blue`: Giá trị hiệu dụng **RMS** đầu ra bộ lọc thông dải **Butterworth bậc 4** ($0.75\text{–}3.0\text{ Hz}$).
3. **Công thức Ratio-of-Ratios & Hồi quy hiệu chuẩn:**
   $$\text{RoR} = \frac{\text{RMS}(AC_{\text{Red}}) / \overline{DC_{\text{Red}}}}{\text{RMS}(AC_{\text{Blue}}) / \overline{DC_{\text{Blue}}}}, \qquad \text{SpO}_2(\%) = A - B \times \text{RoR}$$
   với hệ số mặc định cho ánh sáng trắng chuẩn $A = 100.0, B = 5.5$ (cho phép hiệu chuẩn trực tiếp trên giao diện).
4. **Ràng buộc kẹp sinh lý & Chống nhiễu đèn vàng:**
   - Nếu kết quả thô rơi ngoài ngưỡng `[85.0%, 100.0%]` (do cử động mạnh hoặc ánh đèn vàng thiếu phổ kênh Blue làm mẫu số tiến về 0), hệ thống từ chối mẫu nhiễu và giữ nguyên giá trị hiệu chuẩn hợp lệ trước đó thay vì xuất số ảo. Giá trị hợp lệ được giới hạn trong `[90.0%, 99.9%]` và làm mượt qua 10 chu kỳ.

---

## 3. Danh Mục Chi Tiết Công Nghệ & Thư Viện Sử Dụng

| Nhóm chức năng | Công nghệ / Thư viện | Phiên bản | Vai trò kỹ thuật cụ thể |
| :--- | :--- | :--- | :--- |
| **Ngôn ngữ Web & Build** | TypeScript + Vite | TS 5.6 / Vite 6.0 | Biên dịch tối ưu tĩnh (`base: './'`) phục vụ trực tiếp trên tên miền GitHub Pages. |
| **AI Thị giác Trình duyệt** | `@mediapipe/tasks-vision` | 0.10.x (WASM) | Nhận diện khuôn mặt & lưới điểm mốc thời gian thực ngay trên GPU trình duyệt. |
| **Xử lý Tín hiệu Web** | Custom TypeScript DSP Engine | ES2022 | Tự cài đặt chuẩn xác bộ lọc Butterworth bậc 4 `filtfilt`, FFT Radix-2 4096 điểm, POS & RoR. |
| **Lưu trữ & Xuất Báo cáo Web** | Web Storage API + Blob CSV | HTML5 | Lưu lịch sử đo bền vững trên trình duyệt, xuất tệp Excel CSV UTF-8 BOM & tải báo cáo `.docx`. |
| **Ngôn ngữ & Môi trường Desktop** | Python (`.venv` / Conda `HR`) | 3.10.11 / 3.9.18 | Môi trường thực thi nhị phân ổn định cho bản máy tính cá nhân. |
| **Thị giác & Điểm mốc Desktop** | OpenCV + Dlib + imutils | 4.8.1.78 / 19.24+ | Khoá cứng `CAP_PROP_AUTO_WB = 0`, HOG 0.5x và định vị 68 điểm mốc khuôn mặt. |
| **Toán học & Lọc số Desktop** | NumPy + SciPy | 1.23.5 / 1.10.1 | Tính toán ma trận, nội suy `30 Hz`, lọc Butterworth & biến đổi `rfft` 4096 điểm. |
| **Kiểm thử Tự động (TDD)** | `pytest` & `vitest` | 9.2 / 2.1 | Kiểm thử đơn vị và tích hợp toàn bộ nhánh toán học BPM, SpO2, ánh sáng và Lịch sử đo. |
| **Triển khai Cloud / Domain** | GitHub Pages + GitHub Actions | Pages v4 | Cung cấp HTTPS miễn phí trên tên miền `github.io` (bắt buộc để mở quyền Camera WebRTC). |

---

## 4. Ràng Buộc Quang Học, Y Tế & Kiểm Chứng Chất Lượng

1. **Khóa Cân bằng trắng (Disable Auto White Balance):** Bắt buộc tắt AWB trên phần cứng camera để ngăn mạch ISP tự động thay đổi độ lợi kênh Đỏ/Xanh dương làm trôi chỉ số SpO2.
2. **Kiểm soát Ánh sáng Đầu vào:** Kiểm tra liên tục độ sáng kênh `Y` (`80 <= Y <= 220`) và tỷ lệ phổ kênh Xanh dương (`Blue >= 20` và `Blue/Red >= 0.18`). Tự động dừng đo và cảnh báo khi thiếu sáng hoặc dùng đèn vàng đơn sắc.
3. **Nhãn Cảnh báo Y tế (Regulatory Disclaimer):** Hiển thị cố định nhãn *"Wellness / Screening Only (RGB rPPG) - Not a Medical Device"* trên mọi giao diện đo.
4. **Kết quả Kiểm chứng Thực tế:**
   - **Bộ kiểm thử Python (`pytest`):** `23/23` bài kiểm thử đạt (`100%`).
   - **Bộ kiểm thử Web DSP & History (`vitest`):** Xác thực khôi phục chính xác nhịp tim và SpO2 với sai số `< ±2.0 BPM` và `< ±1.0%`.
   - **Hiệu năng thời gian thực:** Đạt `44.9 FPS` (`22.29 ms/khung`) ở độ phân giải `1280×720`.
