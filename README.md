# ThiHo AI — Hệ thống sàng lọc thi hộ qua chữ viết tay

Ứng dụng sản phẩm hỗ trợ Giảng viên & Phòng Khảo thí phát hiện dấu hiệu thi hộ qua chữ viết tay trên bài thi giấy quét PDF qua nhiều đợt kiểm tra, kết hợp **2 nhánh độc lập**:
- **Nhánh 1 — Bài làm tự luận (`M1 + M2`):** Mạng ConvNeXt-tiny + VLAD (`16.896` chiều) + Exemplar-SVM + LOO (`z_M1`, `z_M2`).
- **Nhánh 2 — Thông tin đầu trang (`H1`):** Tách thông minh Họ tên, Ngày sinh & Chữ ký (`96×256`) + đối sánh đàn hồi theo cột (`z_hoten`), xử lý trọn vẹn cả đề thi **100% trắc nghiệm** và bài bỏ giấy trắng.

> **Lưu ý riêng tư:** Không đưa dữ liệu bài thi thật (`data/`, `app_data/`), trọng số (`weights/`), hay thư mục dự phòng (`du_phong/`) lên kho mã công khai (đã khoá sẵn trong `.gitignore`).

---

## 1. Khởi chạy Giao diện Web Sản phẩm (`thiho serve`)

```powershell
# Trên Windows (.venv):
.venv\Scripts\python.exe -m thiho.cli serve --host 127.0.0.1 --port 8000
```

Mở trình duyệt tại **`http://127.0.0.1:8000`** để sử dụng trọn bộ tính năng:
1. **Tự động đọc ô tô tròn MSSV (`8×10`)** để xẻ xấp PDF quét chung cả lớp về đúng từng sinh viên (có bước rà sửa trực quan cho trang tô mờ / bỏ trống), hoặc nhập tệp `.zip`.
2. **Chạy rà soát AI ngầm** có thanh tiến độ thực tế.
3. **Đối chiếu bài thi Side-by-Side** (xem gộp, xem mảnh cắt sạch AI, hoặc lật từng trang giấy gốc + phóng to `60%–220%`), gắn nhãn quyết định duyệt của giảng viên và xuất biên bản **Excel CSV / HTML**.

---

## 2. Cấu trúc mã nguồn tinh gọn (`src/thiho/`)

```text
src/thiho/
  ├── config.py          # Đọc cấu hình chuẩn từ configs/default.yaml
  ├── preprocess.py      # Đọc PDF 200 DPI, căn phẳng 4 góc đen, nhận diện loại phiếu & xoá dòng kẻ
  ├── essay_engine.py    # Nhánh 1 (Tự luận): Mạng ConvNeXt, nạp trọng số, VLAD, E-SVM, LOO & hợp nhất kết luận
  ├── header_engine.py   # Nhánh 2 (Đầu trang): Tách sạch Họ tên/Ngày sinh/Chữ ký & chấm chữ ngắn H1 (z_hoten)
  ├── ingest.py          # Đọc ô tô tròn MSSV + Tự động xẻ xấp PDF cả lớp / nhập ZIP / nhập thư mục
  ├── report.py          # Xuất file Excel CSV & báo cáo HTML độc lập
  ├── cli.py             # Lệnh sản phẩm: `thiho serve` (mở Web) và `thiho check` (chấm bằng dòng lệnh)
  └── web/               # Backend FastAPI, quản lý lớp chạy ngầm & giao diện Web (static/)
```

*(Toàn bộ mã nguồn huấn luyện/đánh giá nhãn chéo cũ, tài liệu đặc tả cũ và dữ liệu đối chứng được lưu trữ nguyên vẹn trong thư mục `du_phong/` — đã đưa vào `.gitignore`).*

---

## 3. Chạy bằng dòng lệnh (`thiho check`) & Kiểm thử

```powershell
# Chấm trực tiếp một thư mục lớp bằng CLI:
.venv\Scripts\python.exe -m thiho.cli check data/data_thi `
    --m1 weights/m1_hoc_dev.pth weights/m1_hoc_test.pth `
    --m2 weights/m2_tru_0.pth weights/m2_tru_1.pth weights/m2_tru_2.pth weights/m2_tru_3.pth `
    --h1 weights/h1_hoc_dev.pth weights/h1_hoc_test.pth `
    --out app_data/cli_ket_qua

# Chạy bộ kiểm thử tự động:
.venv\Scripts\pytest.exe -v
```
