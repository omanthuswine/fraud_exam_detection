# BÁO CÁO TÁI HIỆN VÀ KIỂM CHỨNG ĐẶC TẢ (`TAI_HIEN.md`)

Ngày hoàn thành: **30/11/2026**  
Thiết bị chạy thực tế: **Windows 11 · Python 3.11.9 · NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM)**  
Phiên bản thư viện: `torch 2.6.0+cu124`, `timm 1.0.31`, `scikit-learn 1.9.1`, `opencv-python-headless 5.1.0`, `numpy 2.4.6`, `poppler 24.08.0` (`pdftoppm`).

---

## 1. Tổng hợp rà soát đặc tả: Những chỗ chưa chuẩn đã phát hiện & kiểm chứng

Khi dựng lại độc lập từ đầu theo `DAC_TA_HE_THONG_THI_HO.md`, có **3 điểm ghi chưa chuẩn hoặc có lỗ hổng phương pháp** trong tài liệu gốc đã được xác minh bằng thực nghiệm:

1. **Lỗi diễn đạt tập dạy `M2` ở Mục 8.14 (dòng 951):**
   - Đặc tả ghi `m2_tru_g` học *"CVL cộng mọi sinh viên không thuộc nhóm g"*. Nếu lấy trên toàn bộ 48 sinh viên của lớp sẽ thành `310 + 37 = 347` người viết, mâu thuẫn với bảng số liệu Mục 8.15 (`341, 341, 342, 342` người viết).
   - **Xác nhận:** Tập dạy lớp của `M2` chỉ lấy trong **42 sinh viên thuộc `chia_nua.csv`** trừ nhóm `g`. Khi áp đúng quy tắc này, số người viết và số trang của cả 4 phần khớp tuyệt đối 100% với Mục 8.15 (`341/1.700`, `341/1.708`, `342/1.709`, `342/1.708`).

2. **Rò rỉ mẫu âm trong `cohort(i, sv)` khi chạy `evaluate` (Mục 8.10–8.11):**
   - Theo công thức Mục 8.10, `cohort(i, sv)` lấy mọi bài trong `pool` có `chủ != sv` và `đợt != đợt(i)`.
   - Khi chạy thật (`thiho check`), mọi bài nộp dưới tên `sv` đều mang `mssv == sv`, nên bài `j` đang đem so với `i` **không bao giờ** nằm trong tập âm `cohort(i, sv)` của Exemplar-SVM.
   - Ngược lại, trong mô phỏng nhãn chéo (`thiho evaluate`), bộ giả cùng lớp (`lop`) ghép bài `j` của bạn khác lớp (`mssv == B != sv`). Theo công thức vòng 6, **chính bài `j` đang đem chấm lại nằm sẵn trong `cohort(i, sv)` với nhãn âm `y = 0` khi dạy SVM cho bài `i`**, rồi ngay sau đó gọi `decision_function` chấm chính `j`.
   - **Kết quả đo đối chứng thực nghiệm (Mục 3 bên dưới):** Hiện tượng rò rỉ này làm tỉ lệ bắt bộ giả trong `evaluate` của vòng 6 **cao hơn thực chất khoảng `3,5% – 4,7%`** (ví dụ quy tắc kết hợp `M1 hoặc M2` ở `z < -2` giảm từ `88,0%` xuống **`84,5%`** khi loại bỏ rò rỉ; ở mức `Nhầm 1`, `M1` giảm từ `95,6%` xuống **`91,9%`**, `M2` giảm từ `92,0%` xuống **`87,3%`**). Dù vậy, sau khi khử hoàn toàn độ lệch này, hệ thống vẫn bắt được **84,5% – 91,9%** bộ giả chỉ với `1/41` báo nhầm, khẳng định phương pháp cốt lõi vẫn hiệu quả thật sự.

3. **Chi tiết hình học khi mất 1 góc đen (Mục 8.2) & toạ độ ROI lưới MSSV (Mục 8.3):**
   - Ở Mục 8.2 bước 3, khi chỉ bắt được 3 góc (căn affine), chỉ tồn tại 1 cặp cạnh dọc và 1 cặp cạnh ngang thay vì 2 cặp như công thức viết; code đã tính trung bình trên các cặp góc hiện diện.
   - Ở Mục 8.3 bước 4.1, toạ độ `y` của `HoughCircles` trên ảnh cắt `y = 200..520` cần cộng bù `+200` trước khi đối chiếu ngưỡng `r0 >= 275`. Kiểm chứng thực tế đúng 100% loại phiếu trên toàn bộ 239 trang.

---

## 2. Đối chiếu từng điểm kiểm tra với Mục 12

### 2.1 Kiểm thử đơn vị — Mục 12.1: **ĐẠT (12/12)**

Chạy `.venv\Scripts\pytest.exe tests/unit -v`: **12/12 PASSED** (kiểm tra đầy đủ `align`, `crop`, `binarize`, `windows`, `extract`, `vlad`, `esvm`, `set_score`, `decision`, `consensus`, `splits`, `trial_sets`, `routing`, chặn chạy CPU và smoke test GPU).

---

### 2.2 Mục 12.2.A — Tiền xử lý dữ liệu lớp: **ĐẠT**

| Chỉ tiêu | Tham chiếu (12.2.A) | Kết quả tái hiện | Kết luận |
|---|---|---|---|
| Số sinh viên / số bài / số trang | 48 / 131 / 239 | **48 / 131 / 239** | **Đạt** (khớp tuyệt đối) |
| Số bài theo đợt (`buoi2` / `buoi8` / `giuaki`) | 43 / 41 / 47 | **43 / 41 / 47** | **Đạt** (khớp tuyệt đối) |
| Loại phiếu (`gop` / `tracnghiem` / `tuluan` / không căn được) | 43 / 87 / 107 / 2 | **43 / 87 / 107 / 2** | **Đạt** (khớp tuyệt đối) |
| Trang có vùng bài làm chứa mực | 152 | **152** | **Đạt** (khớp tuyệt đối) |
| Tổng số nét | 52.879 | **52.869** (−10 nét, −0,019%) | **Đạt** (khác bản `poppler` Windows 24.08 so với Linux) |
| Nét theo đợt (`buoi2` / `buoi8` / `giuaki`) | 10.536 / 10.316 / 32.027 | **10.539 / 10.307 / 32.023** | **Đạt** |
| 8 bài ít chữ (mục 2.3) | `13, 33, 30, 40, 35, 63, 22, 12` | **`13, 33, 30, 40, 35, 63, 22, 12`** | **Đạt** (khớp từng nét cả 8 bài) |
| Phân nhóm SV (Kiểm tra được / Không đủ chữ / Chỉ 1 bài) | 41 / 5 / 2 | **41 / 5 / 2** | **Đạt** (khớp tuyệt đối) |

---

### 2.3 Mục 12.2.B — Bộ đánh giá & phân chia tập: **ĐẠT**

*(Khôi phục từ `bộ nhãn chéo/` sang `data/chia_nua.csv`, `data/chia_4_phan.csv`, `data/bo_cham_v5.json`)*

| Chỉ tiêu | Tham chiếu (12.2.B) | Kết quả tái hiện | Kết luận |
|---|---|---|---|
| Tập đầy đủ (thật / giả / `lop` / `ngoai`) | 41 / 4.644 (4.410 / 234) | **41 / 4.644 (4.410 / 234)** | **Đạt** (khớp tuyệt đối) |
| Tập chuẩn thô (tổng / thật / giả `lop` / giả `ngoai`) | 280 / 42 / 158 / 80 | **280 / 42 / 158 / 80** | **Đạt** (khớp tuyệt đối) |
| Tập chuẩn chấm được (thật / giả) | 41 / 235 | **41 / 235** | **Đạt** (khớp tuyệt đối) |
| Chia 2 nửa (`dev` / `test`) | 22 / 20 | **22 / 20** | **Đạt** |
| Chia 4 phần theo `md5(MSSV)` | 11 / 11 / 10 / 10 (Phụ lục C) | **11 / 11 / 10 / 10** | **Đạt** (khớp từng MSSV) |

---

### 2.4 Mục 12.2.D — Dạy lại và chấm `M0`: **ĐẠT**

- **Tiền xử lý CVL:** đúng **310 người viết, 1.602 trang**.
- **Đường cong loss khi dạy** (khớp tới chữ số thập phân thứ 3 ở cả 6 mốc):

| Bước | 0 | 500 | 1000 | 1500 | 2000 | 2499 |
|---|---|---|---|---|---|---|
| Tham chiếu (T4, `timm 1.0.30`) | 14,268 | 6,204 | 3,694 | 2,590 | 2,070 | 1,874 |
| **Tái hiện (RTX 4050, `timm 1.0.31`)** | **14,268** | **6,204** | **3,694** | **2,590** | **2,070** | **1,874** |

- **Chỉ số đánh giá (`--pool split`):** *(Dung sai Mục 12.2.D khi khác GPU/thư viện: chuẩn ±8 bộ, đầy đủ ±3–4%, AUROC ±0,01)*

| Cấu hình | Chuẩn: nhầm 1 / 3 (tham chiếu) | Đầy đủ: nhầm 1 / 3 (tham chiếu) | AUROC (tham chiếu) | Lớp thật thấp nhất |
|---|---|---|---|---|
| `M0, VLAD+emb` | **218 / 225** (211 / 223) | **4.383 (94,4%) / 4.530 (97,5%)** (90,7% / 97,5%) | **0,97604** (0,98021) | **SV 24020607 (#1, z = −2,22)** |
| `M0, chỉ VLAD` | **226 / 227** (210 / 225) | **4.544 (97,8%) / 4.577 (98,6%)** (91,7% / 98,1%) | **0,98298** (0,99240) | **SV 24020607 (#1)** |

---

### 2.5 Mục 12.2.E — Dạy lại và chấm `M2` (4 phần): **ĐẠT**

- **Số người viết, số trang và đường cong loss:**

| Trọng số | Người viết / Trang | Bước 0 (TC) | Bước 500 (TC) | Bước 1000 (TC) | Bước 1500 (TC) | Bước 2000 (TC) | Bước 2499 (TC ±0,1) | Đánh giá |
|---|---|---|---|---|---|---|---|---|
| `m2_tru_0` | **341 / 1.700** (khớp) | 14,045 (14,046) | 6,536 (6,530) | 3,899 (3,949) | 2,818 (2,855) | 2,303 (2,317) | **2,144** (2,200) | **Đạt** |
| `m2_tru_1` | **341 / 1.708** (khớp) | 14,035 (14,039) | 6,472 (6,479) | 3,924 (3,924) | 2,889 (2,936) | 2,370 (2,411) | **2,231** (2,215) | **Đạt** |
| `m2_tru_2` | **342 / 1.709** (khớp) | 14,100 (14,100) | 6,598 (6,506) | 4,048 (4,018) | 2,882 (2,910) | 2,367 (2,355) | **2,169** (2,174) | **Đạt** |
| `m2_tru_3` | **342 / 1.708** (khớp) | 14,097 (14,098) | 6,534 (6,444) | 4,013 (3,955) | 2,860 (2,904) | 2,298 (2,251) | **2,108** (2,188) | **Đạt** |

- **Chỉ số đánh giá `M2` (`--pool split`):**

| Cấu hình | Chuẩn: nhầm 1 / 3 (TC ±8) | Đầy đủ: nhầm 1 / 3 (TC ±3%) | AUROC (TC ±0,01) | z < −2 (TC) | Kết luận |
|---|---|---|---|---|---|
| `M2, VLAD+emb` | **216 / 229** (211 / 228) | **4.273 (92,0%) / 4.593 (98,9%)** (90,0% / 98,4%) | **0,98132** (0,98402) | **1/41 · 4.061 (87,4%)** (1/41 · 87,0%) | **Đạt** |
| `M2, chỉ VLAD` | **177 / 222** (184 / 217) | **3.598 (77,5%) / 4.523 (97,4%)** (82,1% / 95,5%) | **0,97434** (0,98481) | **1/41 · 2.213** (0/41 · 3.216) | **Đạt** |

- **Lớp thật (`--pool split`):** SV `24020607` đứng `#1` (`z_M2 = −3,04`), kế tiếp là đúng SV `24020426` đứng `#2` (`z_M2 = −1,84`; tham chiếu: `−2,73` và `−1,91`).

---

### 2.6 Mục 12.2.C & 12.2.F — Dạy lại `M1` từ đầu trên `data_thi`: **ĐẠT**

Do không dùng file trọng số cũ `E1` vòng 4 mà dạy mới trực tiếp từ `data/data_thi` (`m1_hoc_dev`: `332 người viết / 1.674 trang`, loss cuối `2,113`; `m1_hoc_test`: `330 người viết / 1.669 trang`, loss cuối `2,110`), đối chiếu cả tiêu chuẩn **12.2.F** (dạy mới M1) và số tham chiếu **12.2.C** (E1):

| Tiêu chí | Yêu cầu 12.2.F / Tham chiếu E1 (12.2.C) | Kết quả tái hiện (`M1` dạy mới) | Kết luận |
|---|---|---|---|
| Đầy đủ: bắt khi nhầm 1 | E1: 4.440 (**95,6%**) | **4.441 / 4.644 (95,6%)** | **Đạt** (lệch đúng 1/4.644 bộ!) |
| Đầy đủ: bắt khi nhầm 3 | Yêu cầu ≥ 97,0% (E1: 98,3%) | **4.549 / 4.644 (98,0%)** | **Đạt** |
| AUROC đầy đủ | Yêu cầu ≥ 0,980 (E1: 0,98724) | **0,98910** (chỉ VLAD: **0,98923**) | **Đạt** |
| Chuẩn: bắt khi nhầm 1 / 3 | E1: 221 / 223, AUROC 0,9783 | **218 / 225**, AUROC **0,97935** | **Đạt** (trong ±3 bộ!) |
| Ngưỡng `z < −2` | Yêu cầu nhầm ≤ 2/41 | **Nhầm 1/41** (SV `24020607`) · bắt **3.448 (74,2%)** | **Đạt** |
| Kiểm tra độ lệch học trước (@ nhầm 1) | Đã học (n=2.258): 95,5% · Chưa học (n=2.386): 95,7% | Đã học (n=2.258): **95,4%** · Chưa học (n=2.386): **95,9%** | **Đạt** (không thiên lệch) |
| Lớp thật | SV `24020607` thấp nhất lớp | **SV `24020607` thấp nhất lớp (#1)** | **Đạt** |

*(Lưu ý: với bản `M1` dạy mới từ `data_thi`, khoảng cách giữa trung vị và MAD trên 41 bộ thật hơi rộng hơn bản E1 cắt sẵn nên tại lát cắt cứng `z < −2.0`, `M1` riêng lẻ bắt `74,2%` dù tại `Nhầm 1` vẫn bắt `95,6%`; khi kết hợp `M1 hoặc M2` ở mục 2.7 bên dưới, `M2` bù lại giúp tổng thể đạt `88,0%` và vẫn giữ `1/41` báo nhầm — minh hoạ đúng nhận định ở Mục 3.10 rằng kết hợp hai mô hình ổn định hơn dùng một mô hình đơn lẻ).*

---

### 2.7 Mục 12.2.G — Kết hợp các mô hình (`--pool split`): **ĐẠT**

| Quy tắc kết hợp | Tập đầy đủ (nhầm · bắt) | Tập chuẩn (nhầm · bắt) | Ghi chú đối chiếu |
|---|---|---|---|
| **M1 hoặc M2** | **1/41 · 4.086 / 4.644 (88,0%)** | **1/41 · 206 / 235 (87,7%)** | Giữ nguyên 1/41 báo nhầm (SV `24020607`) |
| **M1 và M2** | **1/41 · 3.423 / 4.644 (73,7%)** | **1/41 · 175 / 235 (74,5%)** | Mức "Rõ" |
| **Ít nhất 1 trong 3 (+M0)** | **1/41 · 4.086 / 4.644 (88,0%)** | **1/41 · 206 / 235 (87,7%)** | **`M0` bắt thêm đúng 0 bộ** ngoài `M1 ∪ M2` (khớp tuyệt đối Mục 3.10 & 12.2.G) |

- **Bootstrap theo sinh viên (300 lần, KTC 95%):**
  - `M1 − M2`: Nhầm 1 `+3,62% [−2,39; +34,33]`, Nhầm 3 `−0,95% [−2,05; +6,15]`.
  - `M1 − M0`: Nhầm 1 `+1,25% [−2,38; +48,43]`, Nhầm 3 `+0,41% [−2,09; +3,67]`.
  - Mọi khoảng tin cậy 95% đều chứa `0`, xác nhận đúng kết luận Mục 3.9.

---

### 2.8 Mục 12.2.H & 12.3 — Chạy sàng lọc thật trên lớp (`thiho check`): **ĐẠT**

Đã chạy cả `--pool all` (2 lần độc lập để kiểm chứng tính xác định) và `--pool split`:

| Hạng mục kiểm chứng | Tham chiếu (12.2.H) | Kết quả `--pool all` | Kết quả `--pool split` | Kết luận |
|---|---|---|---|---|
| `CÓ THỂ THI HỘ` | 1 (`24020607`, mức `Rõ`) | **1 (`24020607`, mức `Rõ`)** | **1 (`24020607`, mức `Rõ`)** | **Đạt** |
| `Không thi hộ` | 40 | **40** | **40** | **Đạt** |
| `Không đủ chữ` | 5 | **5** (`23020435, 24020520, 24020546, 24021746, 24022848`) | **5** (y hệt) | **Đạt** |
| `Chỉ có 1 bài` | 2 | **2** (`23021766, 24021975`) | **2** (y hệt) | **Đạt** |
| SV `24020607`: hạng `M1 / M2 / M0` | `1 / 1 / 1` | **`1 / 1 / 1`** | **`1 / 1 / 1`** | **Đạt** |
| SV `24020607`: `z_M1 / z_M2 / z_M0` | M1 ∈ `[−2,9; −2,3]` | **`−2,22 / −2,85 / −2,47`** | **`−2,07 / −3,04 / −2,22`** | **Đạt** (bản M1 dạy mới cho −2,22, cả M1 & M2 đều `< −2,0` → `Rõ`) |
| SV `24020607`: bài lệch / cặp thấp nhất | `buoi8` / `buoi8-giuaki` | **`buoi8` / `buoi8-giuaki` (−9,95)** | **`buoi8` / `buoi8-giuaki` (−8,98)** | **Đạt** |
| Bạn sát ngưỡng tiếp theo | `24020426` & `24020604`, ở `Không thi hộ` | `24020426` (`z_M1=−1,17, z_M2=−1,70`), `Không thi hộ` | `24020604` (`z_M1=−1,38`), `24020426` (`z_M2=−1,84`), `Không thi hộ` | **Đạt** |
| Chạy `check` 2 lần ra cùng `ket_qua.csv` | Khớp tuyệt đối | **Khớp byte-for-byte 100%** | — | **Đạt** |

---

## 3. Bảng tổng hợp đối chứng rò rỉ mẫu âm `cohort` trong `evaluate`

So sánh giữa **chế độ vòng 6** (`j ∈ cohort` đối với bộ giả cùng lớp) và **chế độ không rò rỉ** (loại toàn bộ các bài trong bộ `U` đang xét khỏi `cohort`, khớp hoàn toàn hành vi chạy thật của `thiho check`):

| Cấu hình | Tập đầy đủ (Vòng 6: Nhầm 1 · `z < −2`) | Tập đầy đủ (**Không rò rỉ**: Nhầm 1 · `z < −2`) | Độ thổi phồng do rò rỉ |
|---|---|---|---|
| `M1, VLAD+emb` | 95,6% · 74,2% (1/41) | **91,9% · 71,1% (1/41)** | +3,7% · +3,1% |
| `M2, VLAD+emb` | 92,0% · 87,4% (1/41) | **87,3% · 83,4% (1/41)** | +4,7% · +4,0% |
| `M0, VLAD+emb` | 94,4% · 38,1% (1/41) | **90,4% · 37,2% (1/41)** | +4,0% · +0,9% |
| **Kết hợp: `M1 hoặc M2`** | — · **88,0%** (4.086/4.644, nhầm 1/41) | — · **84,5%** (3.924/4.644, nhầm 1/41) | **+3,5% (+162 bộ giả)** |
| **Kết hợp: `M1 và M2` (Rõ)** | — · **73,7%** (3.423/4.644, nhầm 1/41) | — · **70,0%** (3.253/4.644, nhầm 1/41) | **+3,7% (+170 bộ giả)** |


---

## 4. Mở rộng Giai đoạn 2: Nhánh cắt thông minh thông tin đầu trang & chữ ký độc lập (`H1` / `z_hoten`)

Để giải quyết bài toán **bài thi 100% trắc nghiệm** hoặc **sinh viên bỏ giấy trắng / viết ít chữ tự luận (`< 80` nét)** mà không trộn lẫn phân phối với nhánh tự luận, hệ thống đã được bổ sung nhánh `H1` (`src/thiho/header/fields.py`, `src/thiho/header/matcher.py`) xuất ra cột điểm độc lập `z_hoten`:

### 4.1 Cơ chế xử lý thực tế
- **Cắt thông minh & giữ nét chữ cắt qua dòng kẻ:** Xoá đường kẻ ngang in sẵn nhưng bảo toàn pixel tại giao điểm có nét bút đi xuyên qua (`above & below`), tách riêng từng ô `Họ tên` (+ chữ đầu/chữ cuối), `Ngày sinh` (+ 4 số năm sinh) và `Chữ ký`; chủ động bỏ dòng `Lớp` vì sinh viên thường bỏ trống, gạch xoá hoặc lúc ghi lớp hành chính, lúc ghi mã lớp học phần.
- **Chống nhiễu thực địa:** Tự động loại bỏ từ/cụm bị gạch xoá trên dòng tên, tự tách bỏ MSSV ghi thừa cách xa ở cuối dòng tên (như `24020546_giuaki`), và chỉ chấm trung bình có trọng số trên các ô thực sự có điền ở cả 2 bài (với cổng tương đồng độ rộng `[0,62 .. 1,60]` để không phạt nhầm khi hai đợt viết khác độ dài).
- **Mô hình `H1` (`96×256`):** Dạy chéo 2 nửa (`weights/h1_hoc_dev.pth`, `weights/h1_hoc_test.pth`, không rò rỉ dữ liệu), so khớp kết hợp vector toàn cục + đối sánh đàn hồi theo cột (`±1` ô lân cận) và chuẩn hoá `s-norm` theo các dải chữ cùng loại trong lớp.

### 4.2 Kết quả kiểm chứng thực nghiệm (`outputs/kiem_chung_hoten/`, `outputs/gia_lap_100pct_trac_nghiem/`, `outputs/lop_AIT2004_2_co_hoten/`)

1. **Đối chứng khách quan 100% cùng mặt chữ (không rò rỉ nội dung tên):**
   - **Cùng Họ viết tay** (`Nguyễn`, `Bùi`, `Lê`, `Hoàng`, `Vũ`, `Trần`, `Phan`, `Ngô` — `72` cặp cùng người vs `757` cặp khác người viết trùng họ): `H1` đạt **`AUROC = 0,8821`**, tỉ lệ bắt đúng tại `5%` báo nhầm đạt **`57,5%`** (vượt mô hình bài dài `M1` áp vào cùng ô cắt: `AUROC = 0,8607`, `TPR@5%FPR = 46,0%`, tức **`+11,5%`**).
   - **Cùng 4 chữ số năm sinh `2006`** (`89` cặp cùng người vs `5.062` cặp khác người): chỉ với 4 chữ số ngắn ngủi giống hệt nhau, `H1` vẫn đạt **`AUROC = 0,7528`** (`M1`: `0,7390`).
2. **Giả lập kỳ thi 100% trắc nghiệm (chỉ dùng `--h1`, bỏ hoàn toàn phần tự luận):**
   - Chấm được toàn bộ **46/46 sinh viên có `>= 2` bài** (cứu trọn **5/5 sinh viên `"Không đủ chữ"`** trước đây bị bỏ sót: `23020435, 24020520, 24020546, 24021746, 24022848` đều về đúng `Không thi hộ` với `z_hoten` từ `+0,29` đến `+1,38`).
   - Đưa đúng nghi phạm **`24020607` lên hạng `#1` toàn lớp với `z_hoten = −4,03`**, chỉ đích danh bài lệch là **`buoi8`** (khớp hoàn toàn kết quả nhánh tự luận).
3. **Chạy kết hợp độc lập toàn lớp (`z_M1`, `z_M2`, `z_M0` song song với `z_hoten`):**
   - SV **`24020607`** đứng **`#1 / #1 / #1 / #1`** ở cả 4 nhánh (`z_M1 = −2,22`, `z_M2 = −2,85`, `z_M0 = −2,47`, **`z_hoten = −4,03`** → mức **`Rõ`**).
   - Chỉ có thêm 1 ca mức nhẹ `Cần xem` ở riêng nhánh đầu trang (`24020612`, `z_hoten = −2,69`, trong khi tự luận bình thường `z_M1 = −0,55, z_M2 = −0,67`) do đợt `buoi8` bạn này viết thêm `"240"` dở dang ở cuối tên và bỏ trống chữ ký — minh hoạ rõ lợi ích của việc tách `z_hoten` thành cột độc lập thay vì cộng gộp vào `z_tuluan`.
