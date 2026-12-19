# ThiHo — Hệ thống Sàng lọc Thi hộ qua Chữ viết tay

Ứng dụng hỗ trợ Giảng viên và Phòng Khảo thí phát hiện dấu hiệu thi hộ trên bài thi giấy (được quét thành PDF hoặc ảnh) qua nhiều đợt kiểm tra trong cùng một học phần.

Hệ thống đối chiếu chữ viết của từng sinh viên theo **2 nhánh độc lập**:
- **Nhánh Bài làm tự luận:** Phân tích thói quen nét chữ trên phần bài làm (không phụ thuộc nội dung câu trả lời) khi bài viết có từ khoảng 2–3 dòng chữ trở lên.
- **Nhánh Thông tin đầu trang:** Tự động tách sạch và so sánh *Họ tên*, *Ngày sinh*, *Chữ ký* — xử lý trọn vẹn cả đề **100% trắc nghiệm** lẫn các bài bỏ giấy trắng.

> Xem chi tiết kiến trúc, cách hoạt động của thuật toán và kết quả kiểm chứng thực tế trong **[báo cáo đề tài (PDF)](bao_cao_latex/bao_cao.pdf)**.  


---

## 1. Cài đặt

Yêu cầu **Python ≥ 3.10**, RAM từ 8 GB trở lên (chạy được trên cả CPU văn phòng lẫn GPU NVIDIA).

### Bước 1: Tải mã nguồn
```bash
git clone https://github.com/omanthuswine/fraud_exam_detection.git
cd fraud_exam_detection
```

### Bước 2: Tạo môi trường ảo và cài thư viện

Trên **Windows (PowerShell)**:
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install .
```

Trên **Linux / macOS**:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install .
```

*(Tuỳ chọn GPU NVIDIA: nếu máy có card đồ hoạ rời và muốn chạy nhanh hơn, cài bản PyTorch hỗ trợ CUDA từ [pytorch.org](https://pytorch.org/get-started/locally/) trước khi chạy `pip install .`.)*

### Bước 3: Tải bộ trọng số mô hình (`weights/`)
Vì dung lượng bộ trọng số (~860 MB) vượt giới hạn tệp tin trực tiếp của GitHub, các tệp trọng số được phát hành riêng ở mục **Releases** của repository này:

1. Tải hai tệp `weights.zip` và `digit_ocr.pth` từ mục **Releases** (hoặc nhận thư mục `weights/` từ nhóm phát triển).
2. Giải nén `weights.zip` vào thư mục `weights/` ngay tại thư mục gốc dự án, rồi chép `digit_ocr.pth` (bản mới nhất của mô hình đọc chữ số MSSV) vào cùng thư mục, ghi đè nếu đã có. Bên trong cần có đủ 8 cặp tệp `.pth`/`.json` (`m1_hoc_*`, `m2_tru_*`, `h1_hoc_*`) và tệp `digit_ocr.pth`.

---

## 2. Cách chạy ứng dụng

### Giao diện Web (Khuyên dùng)

Sau khi đã kích hoạt môi trường ảo `.venv`:
```bash
thiho serve --host 127.0.0.1 --port 8000
```
*(Hoặc trên Windows có thể chạy trực tiếp không cần kích hoạt `.venv`: `.venv\Scripts\thiho.exe serve`)*

Mở trình duyệt tại **`http://127.0.0.1:8000`** và thao tác theo 3 bước:
1. **Tạo lớp & Nạp bài thi:** Tải lên xấp PDF quét chung cả lớp cho từng đợt thi (hệ thống tự bỏ qua trang trắng/đề thi/phiếu trống, đọc cả ô tô tròn lẫn ô chữ số MSSV viết tay, tự ghép tờ tự luận đi kèm, cho rà sửa nhanh các trang nghi ngờ và tải về bộ bài đã tách `.zip`).
2. **Chạy đối chiếu:** Bấm nút **Chạy đối chiếu** ở góc trên bên phải — hệ thống tự nhận diện lớp đang thi Tự luận, Trắc nghiệm hay Kết hợp để chọn nhánh phân tích phù hợp và hiển thị tiến độ trực tiếp.
3. **So sánh trực quan & Xuất biên bản:** Đặt hai bài thi cạnh nhau để phóng to đối chiếu (*Họ tên & Chữ ký*, *Bài làm tự luận*, hoặc *Nguyên trang giấy gốc*), đánh dấu xác nhận của giảng viên và xuất bảng **Excel (CSV)** hoặc **Báo cáo HTML**.

### Chạy qua dòng lệnh (tuỳ chọn)

Nếu bạn đã có sẵn thư mục bài thi chia theo từng sinh viên (vd `data/lop_A/<MSSV>/<dot_thi>.pdf`):
```bash
thiho check --class-dir data/lop_A --out-dir outputs/lop_A
```

---

## 3. Cấu trúc mã nguồn (`src/thiho/`)

```text
├── configs/default.yaml       # Cấu hình khổ giấy, toạ độ cắt vùng và ngưỡng chấm
├── src/thiho/
│   ├── config.py              # Đọc cấu hình chuẩn
│   ├── preprocess.py          # Đọc PDF, căn phẳng 4 góc đen, nhận diện loại phiếu & xoá dòng kẻ
│   ├── essay_engine.py        # Nhánh đối chiếu bài làm tự luận và tổng hợp kết luận theo lớp
│   ├── header_engine.py       # Nhánh tách sạch & đối chiếu Họ tên, Ngày sinh, Chữ ký đầu trang
│   ├── ingest.py              # Lọc trang trống, đọc MSSV (ô tô tròn & chữ số viết tay) và xẻ xấp PDF cả lớp
│   ├── report.py              # Xuất bảng kết quả Excel CSV và báo cáo HTML độc lập
│   ├── cli.py                 # Giao diện dòng lệnh (`serve` và `check`)
│   └── web/                   # Máy chủ FastAPI, quản lý lớp chạy ngầm và giao diện Web
└── tests/test_product.py      # Bộ kiểm thử tự động toàn diện
```

---

## 4. Kiểm thử tự động

Cài thêm pytest rồi chạy (cần có thư mục `weights/` như Bước 3):
```powershell
pip install ".[dev]"
.venv\Scripts\pytest.exe -v
```

---

## 5. Tài liệu đề tài

- [`bao_cao_latex/bao_cao.pdf`](bao_cao_latex/bao_cao.pdf): báo cáo đề tài.

---

## 6. Dữ liệu và tái hiện kết quả

```text
├── data/data_thi/<MSSV_HoTen>/<dot_thi>.pdf    # Bài thi đã tách theo từng sinh viên (đầu vào của `thiho check`)
└── du_phong/
    ├── code_nghien_cuu_va_train/                # Mã huấn luyện, đánh giá (bộ nhãn chéo, bootstrap) và notebook chạy trên Kaggle
    └── du_lieu_va_ket_qua_cu/
        ├── raw data/                            # Xấp PDF quét gốc của cả lớp (đầu vào của giao diện Web)
        ├── chia_nua.csv, chia_4_phan.csv        # Cách chia sinh viên dùng khi huấn luyện và đánh giá
        ├── outputs/                             # Kết quả đánh giá và kết quả chạy thật dùng trong báo cáo
        ├── DAC_TA_HE_THONG_THI_HO.md            # Đặc tả hệ thống
        └── TAI_HIEN.md                          # Nhật ký tái hiện và đối chiếu số liệu
```

Chạy lại kết quả trên lớp thật (sau khi đã có `weights/` như Bước 3):
```bash
thiho check --class-dir data/data_thi --out-dir outputs/data_thi
```

Huấn luyện lại mô hình cần thêm bộ dữ liệu công khai **CVL Database** (tải riêng, không kèm trong repo).
