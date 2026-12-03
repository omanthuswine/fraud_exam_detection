# ThiHo — Hệ thống Sàng lọc Thi hộ qua Chữ viết tay

Ứng dụng hỗ trợ Giảng viên và Phòng Khảo thí phát hiện dấu hiệu thi hộ trên bài thi giấy (được quét thành PDF hoặc ảnh) qua nhiều đợt kiểm tra trong cùng một học phần.

Hệ thống đối chiếu chữ viết của từng sinh viên theo **2 nhánh độc lập**:
- **Nhánh Bài làm tự luận:** Phân tích thói quen nét chữ trên phần bài làm (không phụ thuộc nội dung câu trả lời) khi bài viết có từ khoảng 2–3 dòng chữ trở lên.
- **Nhánh Thông tin đầu trang:** Tự động tách sạch và so sánh *Họ tên*, *Ngày sinh*, *Chữ ký* — xử lý trọn vẹn cả đề **100% trắc nghiệm** lẫn các bài bỏ giấy trắng.

> Xem chi tiết kiến trúc, cách hoạt động của thuật toán và kết quả kiểm chứng thực tế tại **[BAO_CAO.md](BAO_CAO.md)**.  


---

## 1. Cài đặt

Yêu cầu **Python ≥ 3.10**, RAM từ 8 GB trở lên (chạy được trên cả CPU văn phòng lẫn GPU NVIDIA).

```powershell
# 1. Tạo và kích hoạt môi trường ảo
python -m venv .venv
.venv\Scripts\activate

# 2. Cài đặt thư viện và gói thiho
pip install .
```

*(Sao chép thư mục trọng số `weights/` nội bộ vào thư mục gốc dự án trước khi chạy đối chiếu).*

---

## 2. Chạy Giao diện Web (Khuyên dùng)

```powershell
.venv\Scripts\python.exe -m thiho.cli serve --host 127.0.0.1 --port 8000
```

Mở trình duyệt tại **`http://127.0.0.1:8000`** để sử dụng trọn bộ quy trình:
1. **Nạp & Tách bài thi:** Tải lên xấp PDF quét chung cả lớp cho từng đợt thi (hệ thống tự đọc ô tô tròn MSSV 8 chữ số, tự ghép tờ tự luận đi kèm và cho rà sửa nhanh các trang tô mờ/bỏ trống), hoặc tải lên tệp `.zip` chia sẵn.
2. **Chạy đối chiếu tự động:** Chỉ cần bấm 1 nút — hệ thống tự nhận diện lớp đang thi Tự luận, Trắc nghiệm hay Kết hợp để chọn nhánh phân tích phù hợp và hiển thị tiến độ trực tiếp.
3. **So sánh trực quan & Xuất biên bản:** Đặt hai bài thi cạnh nhau để phóng to đối chiếu (*Họ tên & Chữ ký*, *Bài làm tự luận*, hoặc *Nguyên trang giấy gốc*), đánh dấu xác nhận của giảng viên và xuất bảng **Excel (CSV)** hoặc **Báo cáo HTML**.

---

## 3. Cấu trúc mã nguồn (`src/thiho/`)

```text
├── configs/default.yaml       # Cấu hình khổ giấy, toạ độ cắt vùng và ngưỡng chấm
├── src/thiho/
│   ├── config.py              # Đọc cấu hình chuẩn
│   ├── preprocess.py          # Đọc PDF, căn phẳng 4 góc đen, nhận diện loại phiếu & xoá dòng kẻ
│   ├── essay_engine.py        # Nhánh đối chiếu bài làm tự luận và tổng hợp kết luận theo lớp
│   ├── header_engine.py       # Nhánh tách sạch & đối chiếu Họ tên, Ngày sinh, Chữ ký đầu trang
│   ├── ingest.py              # Đọc lưới tô tròn MSSV, xẻ xấp PDF cả lớp & nhập tệp ZIP
│   ├── report.py              # Xuất bảng kết quả Excel CSV và báo cáo HTML độc lập
│   ├── cli.py                 # Giao diện dòng lệnh (`serve` và `check`)
│   └── web/                   # Máy chủ FastAPI, quản lý lớp chạy ngầm và giao diện Web
└── tests/test_product.py      # Bộ kiểm thử tự động toàn diện
```

---

## 4. Kiểm thử tự động

```powershell
.venv\Scripts\pytest.exe -v
```
