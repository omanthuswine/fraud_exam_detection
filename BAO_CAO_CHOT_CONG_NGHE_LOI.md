# BÁO CÁO CHỐT CÔNG NGHỆ LÕI & ĐỊNH HƯỚNG XÂY DỰNG SẢN PHẨM
**Dự án:** Hệ thống sàng lọc thi hộ qua chữ viết tay (`thiho`)  
**Trạng thái lõi AI:** Đã hoàn thiện, kiểm chứng thực nghiệm & đóng băng công nghệ lõi (*Core Tech Freeze*)  
**Mục tiêu tài liệu:** Giúp cả nhóm nắm rõ phần việc đã hoàn tất, hiểu bản chất kỹ thuật của bộ lõi và thống nhất giao diện ghép nối để chuyển sang giai đoạn làm sản phẩm thực tế.

---

## 1. Tóm tắt trọng tâm: Đã làm được gì & Chốt ở mức nào?

### 1.1 Định vị bài toán sản phẩm
Hệ thống đóng vai trò **bộ sàng lọc thông minh cho Phòng Khảo thí / Giảng viên**: từ hàng trăm tờ bài thi giấy quét PDF qua nhiều đợt (giữa kỳ, bài kiểm tra buổi học, cuối kỳ), máy tự động gom **1–3 hồ sơ có chữ viết bất thường nhất lớp** kèm ảnh cắt trực quan từng buổi để người thật duyệt cuối cùng trong vài chục giây (thay vì dò tay cả lớp).

### 1.2 Những hạng mục kỹ thuật đã hoàn tất 100%
1. **Xây dựng hoàn chỉnh gói lõi Python `thiho`** (`src/thiho/`, 14/14 bài test tự động đạt chuẩn): gồm trọn vẹn luồng đọc PDF, căn chỉnh trang giấy, tách vùng, trích đặc trưng sâu, chấm điểm thống kê và xuất báo cáo CSV/HTML.
2. **Kiểm toán độc lập & sửa lỗ hổng đánh giá của đặc tả cũ:** Phát hiện phép đo cũ bị rò rỉ bài kiểm tra vào tập nền `cohort` (làm kết quả lý thuyết cũ bị cộng dư `3,5% – 4,7%`), đã tách bạch và đo lại con số thực chất 100% không rò rỉ.
3. **Bổ sung mới nhánh chữ ngắn `H1` (`z_hoten`):** Giải quyết dứt điểm "điểm mù" lớn nhất trước đây là **đề thi 100% trắc nghiệm** hoặc **sinh viên bỏ giấy trắng / viết dưới 80 nét**.
4. **Huấn luyện xong toàn bộ trọng số trên GPU** (`weights/`) và kiểm chứng trực tiếp trên dữ liệu thật lớp `AIT2004_2` (`48` sinh viên, `131` bài thi, `239` trang).

### 1.3 Bảng hiệu năng thực tế đã kiểm chứng (sau khi khử sạch rò rỉ)

| Nhánh công nghệ | Phạm vi áp dụng | Hiệu năng kiểm chứng thực chất | Ý nghĩa vận hành sản phẩm |
|---|---|---|---|
| **Nhánh 1: Tự luận (`M1 + M2`)** | Sinh viên có `>= 2` bài viết từ `80` nét trở lên | • Tự động gắn cờ (`z < -2`): bắt **`84,5%`** gian lận (báo nhầm `1/41`)<br>• Duyệt Top 1–2 lớp: bắt **`91,9%`**<br>• Duyệt Top 3–4 lớp: bắt **`96,7%`** (`AUROC = 0,983`) | Hơn **9,6/10** ca thi hộ nằm gọn trong 3–4 cái tên đầu bảng cảnh báo của lớp. |
| **Nhánh 2: Đầu trang (`H1` → `z_hoten`)** | Mọi loại đề (kể cả **100% trắc nghiệm** hoặc bài tự luận ít chữ) | • Đối chứng cùng chữ Họ (`Nguyễn`, `Bùi`...): `AUROC = 0,882` (cao hơn `+11,5%` so với lấy mô hình bài dài áp vào)<br>• Giả lập 100% trắc nghiệm: chấm đủ **`46/46`** SV (cứu `5/5` SV ít chữ), vẫn xếp đúng ca nghi thật `24020607` đứng **`#1` (`z = -4,03`)** | Xoá hoàn toàn vùng mù bài trắc nghiệm; đóng vai trò kênh kiểm chứng độc lập thứ hai bên cạnh tự luận. |

---

## 2. Kiến trúc công nghệ lõi đã chốt (Vì sao tách 2 nhánh độc lập?)

Trên một tờ giấy thi có **2 vùng chữ mang bản chất trái ngược nhau**:
- **Vùng bài làm tự luận:** Mỗi buổi đề hỏi một câu khác nhau → chữ viết ra **khác nội dung**. Muốn biết cùng một người hay không, máy phải thống kê *"thói quen nét bút lặp đi lặp lại"* trên một lượng chữ đủ nhiều (`>= 80` nét).
- **Vùng thông tin thí sinh (Họ tên, Ngày sinh, Chữ ký):** Buổi nào sinh viên đó cũng viết **cùng một nội dung chữ**, nhưng lượng chữ rất ít. Nếu ném vào mô hình tự luận sẽ bị loãng thống kê; nếu cộng gộp điểm vào nhau sẽ làm nhiễu khi sinh viên điền thiếu hoặc gạch xoá.

👉 **Quyết định kiến trúc chốt:** Hệ thống chạy **2 nhánh song song, độc lập hoàn toàn**, xuất ra 2 thước đo riêng (`z_tuluan` và `z_hoten`):

```mermaid
flowchart TD
    PDF["File PDF / Ảnh bài thi các đợt của lớp"] --> ALIGN["Tầng 1: Render 200 DPI + Bắt 4 góc đen căn phẳng trang"]
    ALIGN --> TYPE["Nhận diện tự động loại phiếu: Phiếu Gộp / Tự luận / Trắc nghiệm"]
    
    TYPE --> WORK["Vùng bài làm tự luận (xoá dòng kẻ, đếm nét)"]
    TYPE --> HDR["Vùng thông tin đầu trang (giữ nét cắt dòng kẻ, tách ô sạch)"]

    WORK -->|"Đủ >= 80 nét"| B1["NHÁNH 1 (M1 + M2): Cửa sổ 224x224 -> ConvNeXt -> VLAD + E-SVM"]
    HDR -->|"Lọc gạch xoá & ô trống"| B2["NHÁNH 2 (H1): Dải chữ 96x256 -> ConvNeXt -> Đối sánh cột đàn hồi + s-norm"]

    B1 --> Z1["Điểm tự luận: z_M1, z_M2 + Bài lệch nhất"]
    B2 --> Z2["Điểm đầu trang: z_hoten + Bài lệch nhất"]

    Z1 --> REPORT["Bảng tổng hợp & Báo cáo HTML trực quan (Mức: Rõ / Cần xem)"]
    Z2 --> REPORT
```

---

## 3. Giải thích kỹ thuật từng tầng (Dễ hiểu cho cả Team)

### Tầng 1: Tiền xử lý trang giấy & Tách ô thông minh (`src/thiho/preprocess/` & `header/fields.py`)
1. **Đưa giấy xiên/lệch về khung chuẩn:**
   - Đọc PDF ở `200 dpi` bằng `pdftoppm`.
   - Tìm 4 ô vuông đen ở 4 góc phiếu thi → dùng phép biến đổi phối cảnh (*Homography*, hoặc *Affine* nếu rách/mất 1 góc) kéo trang giấy phẳng phiu về đúng kích thước chuẩn.
2. **Tự phân biệt 3 mẫu phiếu của trường:**
   - Dựa vào mật độ vòng tròn trắc nghiệm (`HoughCircles`), máy tự biết trang đó là **Phiếu gộp** (nửa trên trắc nghiệm, nửa dưới tự luận), **Phiếu trắc nghiệm thuần**, hay **Phiếu tự luận thuần** để cắt đúng toạ độ từng vùng (`configs/default.yaml`).
3. **Làm sạch nét chữ & chống nhiễu thực địa (Rất quan trọng):**
   - **Ở vùng tự luận:** Nhị phân hoá thích nghi (`Adaptive Threshold`) + dùng nhân hình thái học ngang dài (`90 px`) để xoá sạch dòng kẻ in sẵn, sau đó đếm số thành phần liên thông làm số nét. Bài dưới `80` nét được đánh dấu ít chữ để không ép chấm tự luận.
   - **Ở vùng thông tin đầu trang:** Vì chữ họ tên ngắn và nằm đè lên dòng kẻ, hệ thống **chỉ xoá dòng kẻ ở nơi không có nét bút cắt dọc qua** (giữ nguyên vẹn nét chữ), rồi tách riêng các dải: `Họ tên` (kèm từ đầu & từ cuối), `Ngày sinh` (kèm 4 số năm sinh) và `Chữ ký`.
   - **Xử lý thói quen điền ẩu của sinh viên:**
     - *Bỏ hẳn dòng Lớp:* Sinh viên lúc ghi lớp hành chính (`K69E-CE2`), lúc ghi mã học phần (`AIT2004-2`), giữ lại sẽ gây báo nhầm giả.
     - *Tự bỏ từ gạch xoá & cụm ghi thừa:* Nếu sinh viên viết nhầm rồi gạch ngang trên dòng tên, hoặc viết kèm MSSV cách xa ở cuối tên (như `"Ngọ Tuấn Kiệt   24020546"`), thuật toán tự phát hiện khoảng cách bất thường để gọt bỏ phần thừa trước khi chấm.

---

### Tầng 2: Nhánh 1 — Chấm bài làm tự luận (`src/thiho/features/` & `scoring/`)
Để so 2 trang viết hai nội dung hoàn toàn khác nhau mà vẫn biết cùng một người viết, Nhánh 1 đi qua **4 bước**:

1. **Băm trang viết thành các ô cửa sổ `224×224` (bước trượt `112 px`):**
   - Giữ lại các ô có chữ (`>= 2%` diện tích mực) và đưa qua mạng **ConvNeXt-tiny** (trích ở tầng giữa `stages[2]`, cho ra lưới `14×14` điểm đặc trưng địa phương, mỗi điểm là 1 vector `512` chiều mô tả độ nghiêng, độ cong, nét móc, khoảng hở của nét bút).
   - Mỗi bài lấy tối đa `2.000` mẫu nét cục bộ có mực để bài dài 4 trang không lấn át bài 1 trang.
2. **Đóng gói "Vân tay nét chữ" của cả bài bằng VLAD (`16.896` chiều):**
   - Gom tất cả nét chữ trong lớp bằng `MiniBatchKMeans` thành **`32` kiểu nét cơ bản** (32 tâm cụm).
   - Với mỗi bài thi, **VLAD** tính tổng độ lệch của nét chữ người đó so với từng kiểu nét trong 32 kiểu (`32 × 512 = 16.384` chiều), nối thêm vector trung bình toàn bài (`512` chiều) → mỗi bài thi biến thành **1 vector vân tay cố định `16.896` chiều**, bất kể bài đó viết câu gì hay dài bao nhiêu trang.
3. **Chấm độ giống từng cặp bài bằng Exemplar-SVM (`E-SVM`):**
   - Thay vì chỉ đo góc `cosine` đơn thuần (dễ bị đánh lừa nếu 2 bài cùng quét bằng một máy scan đậm mực), khi cần so bài `i` với bài `j` của sinh viên `A`, máy huấn luyện tức thời một bộ phân loại tuyến tính **SVM**: lấy duy nhất bài `i` làm mẫu dương (`+1`), và lấy các bài ở đợt khác của những bạn khác trong lớp (`cohort`) làm mẫu âm (`0`), rồi chấm xem bài `j` giống `i` hơn đám đông bao nhiêu. Làm đối xứng 2 chiều `(i → j)` và `(j → i)` rồi lấy trung bình.
4. **Tìm bài khả nghi nhất bằng LOO (*Leave-One-Out*):**
   - Nếu sinh viên có 3 bài (`buoi2`, `buoi8`, `giuaki`), giả sử `buoi8` nhờ người thi hộ: cặp `(buoi2, giuaki)` điểm sẽ cao, còn 2 cặp dính tới `buoi8` điểm tụt sâu. Công thức LOO lấy trung bình của đợt thấp điểm nhất → tự động vừa ra điểm tổng của sinh viên, vừa **chỉ đích danh tờ bài nào là tờ bị lệch (`buoi8`)**.

---

### Tầng 3: Nhánh 2 — Chấm Họ tên, Ngày sinh & Chữ ký (`src/thiho/header/matcher.py`)
1. **Chuẩn hoá dải chữ ngắn `96×256`:** Từng ô (`Họ tên`, `Chữ đầu`, `Chữ cuối`, `Ngày sinh`, `Năm sinh`, `Chữ ký`) được co giãn giữ nguyên tỷ lệ khung hình đặt vào giữa nền `96×256`, đưa qua mạng **ConvNeXt-tiny (`H1`)** đã được dạy chuyên biệt trên các mảnh chữ ngắn.
2. **Đối sánh đàn hồi theo cột ngang (`±1` cột lân cận):**
   - Khác với bài tự luận (trộn nét khắp trang), hai dòng `"Hoàng Tuấn Phúc"` có thứ tự chữ từ trái sang phải giống nhau. Máy chia chiều ngang thành `16` cột, cho phép mỗi cột ở bài A khớp với cột tương ứng hoặc lệch trái/phải `±1` cột ở bài B (chịu được việc buổi này viết hơi giãn tay hơn buổi kia một chút).
3. **Chuẩn hoá `s-norm` & Trọng số linh hoạt khi bỏ trống ô:**
   - Điểm giống của từng cặp ô được chuẩn hoá với điểm trung bình khi so vào các ô cùng loại của bạn khác trong lớp (`s-norm`), giúp triệt tiêu hiện tượng "cứ tên dài thì điểm khác tên ngắn".
   - Sinh viên bỏ trống ô nào ở một trong hai bài (ví dụ quên ký tên hoặc không ghi ngày sinh) thì hệ thống **tự bỏ ô đó ra khỏi phép chia trung bình**, chỉ chấm trên những ô cả 2 bài đều có mặt chữ hợp lệ (và độ dài không lệch quá `1,6` lần).

---

### Tầng 4: Thước đo tương đối theo lớp (`z-score` kháng nhiễu) & Quy tắc báo động
Mỗi lớp có chất lượng máy scan và loại bút khác nhau, nên **không dùng ngưỡng điểm thô cố định**, mà quy đổi sang độ lệch chuẩn bền vững trong nội bộ lớp đang chấm:

$$z = \frac{\text{Điểm của SV} - \text{Trung vị (Median) của lớp}}{1.4826 \times \text{MAD của lớp}}$$

*(Dùng **Trung vị & MAD** thay cho Trung bình cộng để dù trong lớp có 2–3 ca thi hộ điểm cực thấp cũng không kéo lệch thước đo chung của cả lớp).*

- **Ngưỡng cảnh báo chuẩn:** `z < -2.0` (tương đương lệch xấu hơn mặt bằng chung của lớp quá 2 độ lệch chuẩn).
- **Phân mức rõ ràng cho người duyệt (`consensus.py`):**
  - **`CÓ THỂ THI HỘ` — Mức `Rõ`:** Cả 2 họ mô hình tự luận (`M1` và `M2`) cùng báo `z < -2.0` (độ chắc chắn rất cao, ưu tiên kiểm tra số 1).
  - **`CÓ THỂ THI HỘ` — Mức `Cần xem`:** Chỉ 1 mô hình tự luận báo `z < -2.0`, HOẶC tự luận bình thường/ít chữ nhưng nhánh đầu trang báo `z_hoten < -2.0` (kèm ghi chú rõ trong báo cáo là *"nghi vấn ở vùng họ tên/chữ ký đầu trang"* để người duyệt nhìn đúng chỗ).
- **Lớp quá nhỏ (`< 10` sinh viên đủ điều kiện):** Hệ thống tự khoá không phán `z-score` tự động để tránh thống kê sai trên mẫu nhỏ, chỉ xuất thứ hạng từ thấp lên cao.

---

## 4. Quy tắc chọn Trọng số khi đóng gói lên Sản phẩm thật (Production)

Đây là điểm Team Backend/MLOps cần nắm rõ để không nhầm giữa **bộ trọng số kiểm thử chéo** và **bộ trọng số chạy sản phẩm**:

- **Lúc nghiên cứu trên lớp `AIT2004_2` vừa qua:** Vì dùng chính lớp này vừa dạy thêm chữ tiếng Việt vừa chấm kiểm tra, ta bắt buộc phải cắt đôi/cắt tư lớp (`m1_hoc_dev`, `m1_hoc_test`, `m2_tru_0..3`, `h1_hoc_dev`, `h1_hoc_test`) để bài của sinh viên nào thì dùng mô hình **chưa từng nhìn thấy sinh viên đó** chấm.
- **Khi đóng gói Sản phẩm đem chấm các lớp mới của trường (không trùng SV với `AIT2004_2`):**
  - Không cần truyền `--split` nữa.
  - Có thể truyền nguyên cặp trọng số hiện có vào `thiho check` (hệ thống tự lấy trung bình embedding của các bản trọng số giúp kết quả càng mượt và ổn định hơn), **hoặc** huấn luyện gộp 1 lần toàn bộ dữ liệu sạch hiện có thành **1 cặp trọng số sản xuất gọn nhẹ** (`m1_prod.pth` cho tự luận + `h1_prod.pth` cho đầu trang) giúp tốc độ chấm trên server nhanh gấp đôi.

---

## 5. Hợp đồng Đầu vào / Đầu ra & Thông số vận hành (Cho Team làm Web/App)

### 5.1 Đầu vào hiện tại của Engine (`thiho check`)
Thư mục lớp gồm các thư mục con theo từng sinh viên, mỗi đợt thi là 1 file PDF (hoặc các file ảnh rời `_trang1.jpg`, `_trang2.jpg`):
```text
lop_thi_input/
  24020607_HoangTuanPhuc/
    buoi2.pdf
    buoi8.pdf
    giuaki.pdf
  24020546_NgoTuanKiet/
    buoi2.pdf
    giuaki.pdf
```

### 5.2 Đầu ra chuẩn của Engine
Gọi qua CLI hoặc gọi hàm Python trực tiếp sẽ sinh ra 3 tệp trong thư mục kết quả:
1. **`ket_qua.csv`** (UTF-8 BOM): Bảng dữ liệu có cấu trúc để Backend đọc thẳng lên Database / Web UI (gồm `mssv`, `ket_luan`, `muc`, `z_M1`, `z_M2`, `z_hoten`, `hang_*`, `bai_lech_nhat_*`, `diem_tung_cap_M1`, `ghi_chu`).
2. **`bao_cao.html`**: Báo cáo độc lập đã nhúng sẵn ảnh cắt vùng tự luận & vùng họ tên dạng `base64` để xem ngay trên trình duyệt không cần server ảnh phụ.
3. **`run.json`**: Lưu vết phiên bản, mã băm trọng số, ngưỡng cắt của lớp và thống kê số lượng từng nhóm để phục vụ hậu kiểm.

### 5.3 Tốc độ xử lý & Yêu cầu phần cứng khi chạy sản phẩm
- **Huấn luyện (`train`):** Bắt buộc có GPU CUDA (~6 GB VRAM trở lên; mất ~15–20 phút / mô hình trên RTX 4050 hoặc T4). Chỉ chạy nội bộ khi cập nhật phiên bản mô hình mới, khách hàng/giảng viên không bao giờ chạy lệnh này.
- **Chấm rà soát lớp (`check`):**
  - Có **GPU nhỏ (T4 / RTX 3050 / 4050)**: Chấm cả lớp **50 sinh viên (~130 bài PDF, ~240 trang)** mất tổng cộng **~1,5 – 2 phút** (đã bao gồm render PDF, cắt ảnh, chạy cả 2 nhánh tự luận + họ tên và xuất HTML). Lần chạy lại trên cùng lớp nhờ bộ nhớ đệm `.cache/exams` chỉ mất ~45 giây.
  - Chỉ có **CPU Server**: Chạy hoàn toàn bình thường cho lệnh `check` (mất khoảng 5–8 phút / lớp 50 SV → phù hợp chạy dưới dạng *Background Job / Queue* sau khi giáo vụ upload file).

---

## 6. Lộ trình 3 việc cần làm tiếp để thành Sản phẩm hoàn chỉnh

> **Nguyên tắc chốt cho cả nhóm:** **Đóng băng lõi AI hiện tại** (không sửa đổi kiến trúc mạng hay công thức chấm nữa để tránh học vẹt). Toàn bộ nguồn lực của nhóm tập trung vào **3 mảnh ghép sản phẩm hoá** dưới đây:

1. **Mảnh ghép 1 — Tự động cắt & gom bài từ xấp PDF quét chung (`Auto-Split & MSSV Reader` — Ưu tiên #1):**
   - *Vấn đề thực tế:* Giáo vụ quét cả xấp 50 bài ra 1 file `giuaki_ca_lop.pdf` chứ chưa chia sẵn thư mục từng sinh viên.
   - *Giải pháp kỹ thuật:* Trong `src/thiho/preprocess/sheet_type.py` đã định vị sẵn lưới vòng tròn tô MSSV (`mssv_roi`). Chỉ cần viết thêm hàm đọc các ô tô đen trên lưới 10 hàng × 8 cột đó (kèm giao diện sửa nhanh các tờ tô mờ/tô nhầm) để tự động xẻ file PDF tổng về đúng từng mã sinh viên.
2. **Mảnh ghép 2 — Backend API & Hàng đợi xử lý bất đồng bộ (`FastAPI + Celery/Redis` hoặc tương đương):**
   - Bọc luồng `Ingest PDF → Auto-Split MSSV → thiho check → Lưu kết quả + ảnh cắt` thành tiến trình chạy nền có thanh tiến độ (`0% -> 100%`), tránh treo trình duyệt trong 1–2 phút chờ chấm.
3. **Mảnh ghép 3 — Giao diện Web duyệt kết quả cho Giảng viên & Cấu hình mẫu phiếu mới:**
   - Màn hình danh sách lớp xếp sẵn các ca `CÓ THỂ THI HỘ (Rõ / Cần xem)` lên đầu; bấm vào 1 sinh viên hiện **chế độ đặt 2 bài cạnh nhau (*Side-by-Side Viewer*)** cho cả vùng Họ tên/Chữ ký lẫn vùng Tự luận, kèm nút xác nhận *"Đánh dấu vi phạm"* / *"Bỏ qua"*.
   - Bổ sung màn hình kéo-thả khung chữ nhật (*Template Mapper*) lưu ra file YAML mới cho những môn học dùng mẫu giấy thi riêng của khoa khác không theo mẫu 4 góc đen mặc định.
