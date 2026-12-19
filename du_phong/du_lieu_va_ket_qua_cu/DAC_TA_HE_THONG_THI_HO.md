# BÁO CÁO TIẾN ĐỘ VÀ ĐẶC TẢ DỰNG LẠI: HỆ THỐNG PHÁT HIỆN THI HỘ QUA CHỮ VIẾT TAY

Bản 30/11/2026. Tài liệu có hai phần:

- **Phần A, báo cáo tiến độ.** Ghi lại đầy đủ mọi việc đã làm, kèm số liệu và lý do của từng quyết định, để người hay agent mới đọc nắm được toàn bộ bối cảnh.
- **Phần B, đặc tả dựng lại.** Hướng dẫn agent dựng lại hệ thống một cách gọn gàng với các mô hình đã có kết quả tốt, kèm số tham chiếu để tự kiểm chứng.

Mọi con số lấy từ một trong ba nguồn: log, kết quả các lần chạy thật trên Kaggle (GPU T4), hoặc tính lại trên máy từ các vector đặc trưng đã lưu.

Tài liệu có MSSV (không có họ tên) vì cần cho bước tự kiểm chứng. Không đưa tài liệu, dữ liệu hay kết quả lên chỗ công khai.

---

## Mục lục

- Tóm tắt tiến độ
- **Phần A. Báo cáo tiến độ**
  1. Bài toán
  2. Dữ liệu
  3. Tiến độ theo từng giai đoạn
  4. Kết quả trên lớp thật
  5. Tổng kết: rút ra gì, giữ gì, bỏ gì
- **Phần B. Đặc tả dựng lại (cho agent)**
  6. Nhiệm vụ của agent
  7. Cấu hình chốt: bảng tham số
  8. Đặc tả thuật toán từng bước
  9. Kết hợp các mô hình và kết luận cuối
  10. Giao thức đánh giá
  11. Kiến trúc code đề xuất
  12. Kiểm thử và số tham chiếu để tự kiểm chứng
  13. Những thứ không dựng lại
  14. Các bẫy đã gặp
  15. Giới hạn và hướng mở
- Phụ lục A–E

---

## Tóm tắt tiến độ

**Mục tiêu.** Đưa vào các bài kiểm tra đang ghi tên một sinh viên. Máy cho biết có dấu hiệu thi hộ hay không, kèm bài hoặc cặp bài nghi vấn để người duyệt xem lại.

**Đã làm được:**
1. **Dữ liệu.** Tách 266 trang quét của lớp AIT2004-2 thành 131 bài của 48 sinh viên, ba đợt: buổi 2, buổi 8, giữa kì.
2. **Bộ thử thi hộ mô phỏng (nhãn chéo).** Thay một bài bằng bài cùng đợt của người khác. Có hai tập:
   - tập chuẩn: 41 bộ thật, 235 bộ giả;
   - tập đầy đủ: 41 bộ thật, 4.644 bộ giả.
3. **6 vòng thử nghiệm trên Kaggle**, lần lượt:
   1. đặc trưng cổ điển;
   2. mô hình có sẵn;
   3. dạy thêm trên bộ chữ viết tay CVL;
   4. thêm chữ của lớp khi dạy, đổi sang chấm bằng Exemplar-SVM;
   5. chạy trên bài quét nguyên trang;
   6. ngưỡng theo lớp và đo đường học.
4. **Chương trình chạy thật** `kiem_tra_thi_ho.py`, đã ra báo cáo chính thức cho lớp.

**Kết quả chính** (tập đầy đủ):

| Mô hình / quy tắc | Bắt khi nhầm 1/41 | Ngưỡng dùng thật z < −2 (nhầm · bắt) |
|---|---|---|
| M1: ConvNeXt, CVL + nửa lớp | 95,6% | 1/41 · 91,4% |
| M2: ConvNeXt, CVL + 3/4 lớp | 90,0% | 1/41 · 87,0% |
| M1 hoặc M2 báo (quy tắc kết hợp, mục 9) | — | 1/41 · 92,5% |

**Lớp thật:** chỉ SV 24020607 bị báo. Cả M1 và M2 cùng báo bạn này, và bạn này thấp nhất lớp ở cả 3 mô hình.

**Trạng thái:** đã chạm trần đo được. Các khác biệt còn lại giữa các cấu hình nằm trong nhiễu, vì chỉ có 41 bộ thật.

**Việc tiếp theo:**
- Dựng lại gọn gàng theo Phần B, với 3 mô hình tốt chạy cùng nhau: M1, M2, M0.
- Dùng thật cho các lớp tiếp theo, ghi lại kết quả người duyệt.

---

# PHẦN A. BÁO CÁO TIẾN ĐỘ

## 1. Bài toán

- **Bối cảnh.** Mỗi sinh viên có nhiều bài kiểm tra viết tay (buổi 2, buổi 8, giữa kì). Nếu có bài do người khác làm (thi hộ), chữ viết trong bộ bài của bạn đó sẽ không nhất quán.
- **Đầu vào khi chạy thật.** Một thư mục lớp, mỗi sinh viên một thư mục con chứa các bài. Mỗi bài là một PDF quét nguyên trang (cả phần họ tên và MSSV ở đầu trang), một hoặc nhiều trang; hoặc là ảnh. Không có nhãn thật/giả.
- **Đầu ra.** Mỗi sinh viên nhận một trong bốn kết luận:
  - `CÓ THỂ THI HỘ`, kèm mức `Rõ` hoặc `Cần xem` (mục 9);
  - `Không thi hộ`;
  - `Không đủ chữ`;
  - `Chỉ có 1 bài`.

  Kèm theo: điểm bộ bài, z so với lớp của từng mô hình, bài lệch nhất, cặp bài thấp nhất, điểm từng cặp và ghi chú. Báo cáo HTML có ảnh bài để người duyệt tự so.
- **Bản chất.** Đây là xác minh người viết theo tập (set-based writer verification): kiểm tra các bài mang cùng một tên có do cùng một người viết không.
- **Độc lập nội dung (text-independent).** Chỉ dùng phần bài làm tự luận; không dùng họ tên, MSSV, chữ ký (lý do ở mục 3.8).
- **Vai trò.** Đây là công cụ sàng lọc: chỉ ra ca cần người xem lại. Nó không tự kết luận gian lận và không tìm ra người thi hộ là ai.

## 2. Dữ liệu

### 2.1 Nguồn và cách đã dựng (đã làm một lần, không cần làm lại)

- **Ba file PDF quét phiếu trả lời** của lớp AIT2004-2, học kì 1 năm 2026–2027, tổng 266 trang:

  | Đợt | Số trang | Loại phiếu |
  |---|---|---|
  | Buổi 2 | 44 | Phiếu gộp: trắc nghiệm và tự luận trên một tờ |
  | Buổi 8 | 82 | Phiếu trắc nghiệm và phiếu tự luận |
  | Giữa kì | 140 | Phiếu trắc nghiệm và 1–2 phiếu tự luận |

- **Xác định chủ của từng trang:**
  1. Căn trang theo 4 ô đen ở góc, rồi đọc ô tô MSSV bằng OMR (221 trang).
  2. Đối chiếu thủ công 18 trang mà sinh viên không tô MSSV, dựa vào MSSV và họ tên viết tay.
  3. Sửa 1 trang tô sai MSSV.
- **Loại 27 trang:** 21 trang trắng (mặt sau), 5 trang đề thi, 1 phiếu tự luận để trống.
- **Còn lại** 239 trang của 48 sinh viên: 37 bạn đủ 3 bài, 9 bạn có 2 bài, 2 bạn chỉ có bài giữa kì.
- **Đóng gói** thành bộ `data_thi` (mục 2.2): mỗi bạn một thư mục, mỗi đợt một PDF.

**Lưu ý về dữ liệu:**
- Đợt buổi 8 được quét theo cách khác. Các cặp bài thật có buổi 8 thường có điểm thấp hơn (mục 4).
- Trang giữa kì của SV 24020607 in mẫu đầu phiếu của lớp "AIT2004 4", bố cục hơi khác.
- 2 trang giữa kì của SV 24021975 bị quét mất mép trên nên không căn được.

### 2.2 Thư mục đầu vào (định dạng chạy thật)

```
<thu_muc_lop>/
  24020607_HoangTuanPhuc/        # <MSSV 8 chữ số>_<Họ tên không dấu>
    buoi2.pdf                    # PDF quét nguyên trang, 1 hoặc nhiều trang
    buoi8.pdf
    giuaki.pdf
  23021766_NguyenHoangAnh/
    giuaki.pdf
  ...
```

- **File được nhận:** `.pdf`, `.jpg`, `.jpeg`, `.png`, `.tif`, `.tiff`, `.bmp`.
- **Bài nhiều trang dạng ảnh:** đặt tên kiểu `giuaki_trang1.jpg`, `giuaki_trang2.jpg`. Tên bài là tên file sau khi bỏ hậu tố theo regex `[_\- ]?(trang|page)[_\- ]?\d+$` (không phân biệt hoa thường). Các trang ghép theo thứ tự tên file.
- **Tên bài chính là đợt.** Mọi sinh viên phải dùng cùng tên cho cùng một đợt, vì cohort và bộ giả đều dựa vào đợt.
- **Định danh:** mã sinh viên là tên thư mục; MSSV là phần trước dấu `_` đầu tiên.

### 2.3 Số liệu lớp (để kiểm tra bước đọc)

| Mục | Giá trị |
|---|---|
| Sinh viên / bài / trang | 48 / 131 / 239 |
| Số bài theo đợt | buoi2 43, buoi8 41, giuaki 47 |
| Số trang mỗi bài | 1 trang: 43 bài; 2 trang: 70; 3 trang: 16; 4 trang: 2 |
| Loại phiếu theo trang | gộp 43, trắc nghiệm 87, tự luận 107, không căn được 2 |
| Trang có vùng bài làm chứa mực | 152 |
| Tổng số nét | 52.879 (buoi2 10.536; buoi8 10.316; giuaki 32.027) |
| Số nét mỗi bài | nhỏ nhất 12, trung vị 293, lớn nhất 1.767 |
| Bài đủ chữ / ít chữ | 123 / 8 |
| Sinh viên theo số bài đủ chữ | 3 bài: 34; 2 bài: 7; 1 bài: 7 |
| Kiểm tra được / Không đủ chữ / Chỉ có 1 bài | 41 / 5 / 2 |

Bài đủ chữ ít nhất có 118 nét; bài ít chữ nhiều nhất có 63 nét. Ngưỡng 80 nằm gọn trong khoảng trống giữa hai nhóm.

**8 bài ít chữ:**

| MSSV | Đợt | Số nét |
|---|---|---|
| 23020435 | giuaki | 13 |
| 24020489 | buoi8 | 33 |
| 24020520 | buoi8 | 30 |
| 24020546 | buoi8 | 40 |
| 24020546 | giuaki | 35 |
| 24021266 | buoi2 | 63 |
| 24021746 | giuaki | 22 |
| 24022848 | giuaki | 12 |

### 2.4 Bộ CVL (để dạy mô hình)

- **Nguồn:** CVL Database, bản đã cắt (cropped) v1.1, Zenodo record 1492267, file `cvl-database-cropped-1-1.zip`, khoảng 1,2 GB. Đường dẫn: `https://zenodo.org/records/1492267/files/cvl-database-cropped-1-1.zip?download=1`.
- **Sau tiền xử lý (mục 8.15):** 1.602 trang, 310 người viết.
- **Nội dung:** văn bản tiếng Anh và tiếng Đức. Mô hình học phong cách nét chữ, không học nội dung.

### 2.5 File phụ trợ (người dùng cung cấp)

| File | Nội dung | Lấy ở đâu |
|---|---|---|
| `data_thi/bai_that_quet_nguyen_trang/` | 48 thư mục như mục 2.2 | Kaggle dataset private `keitomixiaomi/data-thi` |
| `chia_nua.csv` | `mssv,nua`; 42 dòng: 22 `dev`, 20 `test` | output notebook vòng 6 |
| `bo_cham_v5.json` | `{"nua": {...}, "chuan": [280 bộ]}`; phần `nua` giống hệt `chia_nua.csv` | output notebook vòng 6 |
| `mo_hinh_E1_convnext_cvl_lop_hoc_dev.pth`, `..._hoc_test.pth` | Trọng số M1 dạy ở vòng 4, khoảng 113 MB mỗi file | output notebook vòng 4 |
| `kiem_tra_thi_ho.py`, `vong6.py` (tuỳ chọn) | Code cũ: chương trình chạy thật và luồng đánh giá vòng 6. Chỉ để đối chiếu khi số không khớp. | output notebook vòng 6 |

- **`hoc_dev`** đã học CVL + nửa dev, nên dùng để chấm sinh viên nửa test. **`hoc_test`** thì ngược lại.
- **42 sinh viên trong `chia_nua.csv`** là các "chủ bài" của bộ test nhãn chéo (mục 3.3). 6 bạn còn lại chỉ có 1 bài dùng được nên không có trong file: 23020435, 24020520, 24021746, 24022848, 23021766, 24021975.
- **Cách chia 4 phần cho M2** suy ra được từ chính danh sách 42 MSSV này (mục 8.14, Phụ lục C).
- **Trọng số vòng 3** (`mo_hinh_convnext_cvl.pth`, không có đầu embedding; `mo_hinh_resnet50_cvl.pth`) không cần dùng.
- **Trọng số M0 và M2 của vòng 6** không được lưu, nên phải dạy lại theo mục 8.15.

### 2.6 Riêng tư

- Dữ liệu là chữ viết, họ tên và MSSV thật của sinh viên, chỉ dùng nội bộ.
- Kaggle dataset và notebook để Private.
- File `bang_tra_ma_gia_SV_KHONG_dua_len_Kaggle.csv` (bảng tra mã giả SV## sang MSSV của bộ test cũ) không bao giờ được đưa lên.
- Báo cáo HTML/CSV do hệ thống sinh ra có họ tên, chỉ chia sẻ trong nhóm.

## 3. Tiến độ theo từng giai đoạn

### 3.1 Dòng thời gian

| Giai đoạn | Ngày | Notebook / script | Làm gì | Kết quả chính |
|---|---|---|---|---|
| Trước đó | trước 25/11 | (nhóm tự làm) | WriteViT ở mức từ | AUROC 0,65 theo cặp, 0,80 nhiều ảnh tham chiếu |
| Chuẩn bị | 25–26/11 | script dựng dữ liệu, `make_testset.py`, baseline | dựng dữ liệu, bộ test nhãn chéo, mô phỏng | hinge + s-norm AUROC 0,865 |
| Vòng 1 | 26/11 | `thu_nghiem_qua_dem_kaggle.ipynb` | 169 cấu hình mô hình có sẵn | ResNet50 AUROC 0,941 |
| Vòng 2 | 26/11 | `vong2_thu_moi_huong_kaggle.ipynb` | 45 cấu hình, dạy thêm trên CVL | ConvNeXt-CVL 212/235 |
| Vòng 3 | 26/11 | `chay_2_mo_hinh_tot_nhat_kaggle.ipynb` | chạy thật lần đầu trên lớp | SV 24020607 lệch rõ nhất |
| Vòng 4 | 27/11 | `vong4_thu_moi_huong_cai_thien.ipynb` | 7 lần dạy, Exemplar-SVM | E1 (M1) 227/235 |
| Vòng 5 | 27/11 | `vong5_bai_lam_hay_ca_trang.ipynb` | so kiểu đầu vào, thêm tập đầy đủ | chỉ bài làm: 95,6% |
| Vòng 6 | 28–29/11 | `vong6_bao_cao_chinh_thuc_va_duong_hoc.ipynb` | báo cáo chính thức, đường học | ngưỡng z < −2; chạm trần |
| Sau vòng 6 | 30/11 | phân tích trên máy | kết hợp nhiều mô hình | M1 hoặc M2: 92,5% |

### 3.2 Trước đó: nhóm thử WriteViT ở mức từ

- **Đã thử:** bộ mã hoá người viết của WriteViT (`vn_ckpt.pth`) trên bộ chữ tiếng Việt mức từ VN.pickle, gồm 200 người viết và 110.659 ảnh từ.
- **Kết quả:**

  | Thí nghiệm | AUROC |
  |---|---|
  | Đóng băng encoder | 0,62–0,65 theo cặp |
  | Masked mean pooling | 0,648 |
  | Chỉ dạy projection head | 0,651 |
  | Prototypical learning, mở 1–2 khối Transformer, nhiều ảnh tham chiếu | 0,78 (validation), 0,80 (test) |

- **Phát hiện chính:** embedding phụ thuộc nội dung chữ. Ở ca khó, tức cùng người khác từ so với khác người cùng từ, AUROC chỉ khoảng 0,57.
- **Kết luận của nhóm:** chưa đủ tin cậy; cần chuyển sang xác minh ở mức bài thi. Hướng hiện tại làm đúng việc đó.

### 3.3 Chuẩn bị: dữ liệu, baseline, bộ test nhãn chéo (25–26/11)

**Dữ liệu.** Như mục 2.1. Mỗi trang được cắt thành hai phần:
- vùng tên: họ tên, ngày sinh, lớp, chữ ký, MSSV;
- vùng bài làm tự luận.

**Baseline cổ điển:**
- Đặc trưng: contour-hinge và hướng nét (Bulacu & Schomaker 2007).
- So bằng cosine, chuẩn hoá điểm bằng s-norm.
- Kết quả: AUROC 0,865 trên 5.203 cặp bài khác đợt.

**Bộ test nhãn chéo (thi hộ mô phỏng):**
- Coi mọi bài hiện có là thật.
- Bài giả là bài cùng đợt của người khác, gán sang tên mình, tức người "thi hộ" đã làm đúng đề đó.
- Chỉ dùng vùng bài làm, vì vùng tên của bài giả mang tên người khác và sẽ lộ đáp án.
- Bỏ các trang gần như trắng (tỉ lệ mực ≤ 0,004).
- Phân vai:
  - "chủ bài": 42 bạn còn ít nhất 2 bài, chia thành hai nửa dev/test;
  - "người ngoài": 6 bạn chỉ còn 1 bài, bài của họ chỉ dùng làm bài giả.
- Sinh 3 kiểu ca: 2 bài (1.572 ca); 3 bài, biết bài cần kiểm tra (736 ca); bộ 3 bài, tìm bài bị tráo (666 ca).
- Ẩn danh thành D###/SV## để chạy trên Kaggle.

**Mô phỏng bằng baseline:**

| Kịch bản | Kết quả |
|---|---|
| 2 bài | AUROC 0,872 |
| 3 bài, so với trung bình 2 bài kia | AUROC 0,910 |
| Bộ 3 bài, tìm bài bị tráo | Đúng 80% (đoán bừa: 33%) |
| Người thi hộ làm 2/3 bài | Logic "bài lệch nhất" chỉ nhầm sang bài THẬT ở 87% ca |

Lỗ hổng ở dòng cuối vẫn còn với hệ thống hiện tại (mục 15).

**Thử hàm quyết định học được trên cặp đặc trưng hinge:**

| Cách quyết định | AUROC |
|---|---|
| Random Forest | 0,886 |
| Logistic | 0,859 |
| Cosine (không học) | 0,853 |
| RF thêm độ dài bài và độ dày nét | 0,838 |

Hướng này không đi tiếp vì các vòng sau chuyển sang mạng nơ-ron.

### 3.4 Vòng 1: mô hình có sẵn, không dạy thêm (169 cấu hình)

- **Đã thử:**
  - Mô hình: ResNet50 (tầng layer2/layer3), CLIP ViT-B/16, DINOv2 S/B/L và bản có register.
  - Đầu vào: ảnh nhị phân hoặc ảnh xám, tỉ lệ 0,35–1,0.
  - Cách gộp: trung bình, trung bình + L2, VLAD 32 cụm.
  - Có hoặc không ghép thêm hinge.
- **Cách chọn:** chọn cấu hình trên nửa dev, báo kết quả trên nửa test.
- **Tốt nhất:** ResNet50, ảnh nhị phân, tỉ lệ 1,0, layer2, VLAD 32. So với hinge cổ điển (AUROC trên nửa test):

  | Kiểu ca | ResNet50 tốt nhất | Hinge cổ điển |
  |---|---|---|
  | 2 bài | 0,941 | 0,874 |
  | 3 bài | 0,977 | 0,916 |
  | Bộ 3 bài | 0,959 | 0,874 |

- DINOv2 và CLIP kém hơn ResNet.

### 3.5 Vòng 2: dạy thêm trên CVL (45 cấu hình)

- **Bốn nhóm:**
  - A: CNN có sẵn (ResNet18/34/50/101, VGG16-bn, VATr).
  - B: dạy thêm trên CVL (ResNet18/50, ConvNeXt-tiny; tầng stride 8 hoặc 16).
  - C: ghép mô hình.
  - D: thêm bài của lớp khi dạy.
- **Thắng:** ConvNeXt-tiny dạy trên CVL, tầng stride 16, VLAD. Trên nửa test (chưa dùng để chọn), AUROC 0,969 với ca 2 bài và 0,984 với bộ 3 bài.

Từ vòng này, mọi mô hình được quy về một thước đo đếm chung: bộ chuẩn 41 bộ thật và 235 bộ giả, chấm s-norm, ngưỡng sao cho báo nhầm 3/41.

| Mô hình | Cách dùng | Bộ giả bắt được (trên 235) |
|---|---|---|
| ConvNeXt-tiny | dạy thêm trên CVL | 212 (90%) |
| ResNet50 | dạy thêm trên CVL | 204 (87%) |
| ResNet34 | có sẵn | 191 (81%) |
| VATr (chuyên chữ viết) | có sẵn | 191 (81%) |
| ResNet50 | có sẵn | 190 (81%) |
| CLIP | có sẵn | 171 (73%) |
| DINOv2 (bản tốt nhất) | có sẵn | 132 (56%) |

**Rút ra:**
- Dạy thêm trên chữ viết tay bên ngoài bắt thêm khoảng 10% bộ giả.
- Mô hình to hơn không tốt hơn.
- Ghép nhiều mô hình không hơn ConvNeXt dùng riêng.
- Thêm bài của lớp khi dạy (mới thử với ResNet50, đặc trưng embedding, AUROC ca 2 bài):

| Cách dạy | Kiểm tra nửa test | Kiểm tra nửa dev |
|---|---|---|
| Chỉ CVL | 0,904 | 0,900 |
| Chỉ bài của nửa lớp kia | 0,888 | 0,920 |
| CVL + bài của nửa lớp kia | **0,951** | **0,932** |

  Chỉ dạy trên bài lớp thì kết quả không ổn định. Gộp bài lớp vào CVL thì tốt nhất ở cả hai nửa. Đây là tiền đề cho M1.

### 3.6 Vòng 3: chạy thật lần đầu trên lớp

- **Dựng lại 2 mô hình tốt nhất** (ConvNeXt-CVL, ResNet50-CVL) bằng script `day_tren_cvl.py`. Công thức như mục 8.15 nhưng không lưu đầu embedding.
- **Chạy trên 48 bạn quét nguyên trang**, với cách chấm lúc đó:
  - điểm cặp tính bằng s-norm;
  - điểm bộ là cặp thấp nhất;
  - ngưỡng tuyệt đối τ = 1,1 cho ConvNeXt và 0,9 cho ResNet50, chọn ở mức báo nhầm 3/41.
- **Kết quả:**
  - SV 24020607 bị cả hai mô hình đánh dấu và thấp nhất lớp.
  - 3 bạn bị cả hai đánh dấu nhẹ: 23020896, 24020596, 24020483.
  - 3 bạn chỉ bị một mô hình đánh dấu: 24021896, 24020612, 24020447.
- **Rút ra:**
  - Ở vùng sát ngưỡng, kết luận thay đổi theo mô hình.
  - Nhiều cặp lệch có bài buổi 8 (do máy quét).
  - Báo cáo theo mức đồng thuận giữa các mô hình (Rõ / Nhẹ / Sát ngưỡng) giúp người duyệt dễ đọc.

### 3.7 Vòng 4: thử mọi hướng cải thiện (trên ảnh bài làm cắt sẵn của bộ test)

**Thiết lập:**
- Dữ liệu: 125 bài, 145 trang bài làm đã cắt sẵn.
- 7 lần dạy:

  | Mã | Thay đổi |
  |---|---|
  | E0 | CVL (mốc) |
  | E1 | CVL + nửa lớp, dạy chéo |
  | E2 | chuẩn hoá độ dày nét |
  | E3 | giả lập khác biệt máy quét |
  | E4 | ConvNeXt-small |
  | E5 | 5.000 bước |
  | E6 | gộp E1, E2, E3 |

- Mỗi mô hình được chấm với mọi tổ hợp:
  - đặc trưng: VLAD / embedding / VLAD + embedding;
  - cách chấm: s-norm / Exemplar-SVM;
  - quy tắc: cặp thấp nhất / LOO.
- Hai cách đo:
  - **cách chính:** bắt khi nhầm 3/41;
  - **chấm chéo:** ngưỡng chọn trên nửa này rồi áp lên nửa kia, gần với lúc dùng thật hơn.

| Cấu hình | Cách chính: bắt / nhầm | Chấm chéo: bắt / nhầm |
|---|---|---|
| Mốc dựng lại (ConvNeXt-CVL, s-norm) | 220 / 3 | 211 / 3 |
| Mốc + Exemplar-SVM | 225 / 3 | 220 / 5 |
| **E1: CVL + nửa lớp, VLAD + embedding, Exemplar-SVM** | **227 / 3** (LOO: 226) | **222 / 2** |

**Rút ra:**
- Exemplar-SVM tốt hơn s-norm ở mọi mô hình: trung bình bắt thêm 5 bộ, chấm chéo thêm 8 bộ.
- Dạy thêm trên chữ của lớp là tốt nhất.
- Không giúp: chuẩn hoá độ dày nét, giả lập máy quét, ConvNeXt-small, 5.000 bước, gộp tất cả, ghép nhiều mô hình.
- Chênh lệch nhỏ chưa đáng tin. Hai lần dạy cùng công thức mốc ở vòng 2 và vòng 4 (code và môi trường hơi khác) đã lệch 8 bộ (212 lên 220). Từ vòng 4 trở đi, cùng code và cùng seed cho kết quả giống hệt (mục 12.2.D).
- Ở mức báo nhầm 1/41: cấu hình mới bắt 217, hệ thống cũ chỉ 139. Báo nhầm 0 thì bắt 103.
- Trọng số E1 của hai nửa được lưu lại. Đây là M1 dùng đến nay.

### 3.8 Vòng 5: bài quét nguyên trang, so kiểu đầu vào, thêm tập đầy đủ

- **Dữ liệu:** từ vòng này dùng `data_thi`, đọc từ PDF qua luồng tiền xử lý ở mục 8.
- **Tập đầy đủ:** mỗi bài đủ chữ của mỗi bạn lần lượt bị thay bằng bài cùng đợt của **mọi** người khác. Được 41 bộ thật và 4.644 bộ giả.
- **Thước đo chính** đổi thành "bắt khi nhầm 1/41".

| Đầu vào | Cấu hình tốt nhất | Chuẩn: nhầm 1 | Chuẩn: nhầm 3 | Đầy đủ: nhầm 1 | Đầy đủ: nhầm 3 |
|---|---|---|---|---|---|
| **Chỉ bài làm** | M1, VLAD + emb, E-SVM, LOO | **221/235** | 223 | **95,6%** | 98,3% |
| Cả trang | M0, VLAD, E-SVM, LOO | 212 | 218 | 93,5% | 95,8% |
| Bài làm + phần tên | M0, VLAD, E-SVM, LOO | 224 | 226 | 97,7% | 99,0% |
| Chỉ phần tên | M1, VLAD + emb, s-norm, cặp thấp nhất | 90 | 106 | 43,4% | 50,8% |

**Rút ra:**
- Cả trang kém hơn chỉ bài làm, vì ô trắc nghiệm và lưới MSSV thêm nhiễu.
- "Bài làm + phần tên" cao hơn là do bị thổi phồng: bài giả mang tên người khác nên phần tên lộ đáp án.
- **Chốt: chỉ dùng bài làm.**

**Phân tích thêm trên máy, từ vector đã lưu.** Mốc so sánh là 95,6%.

| Thử | Kết quả |
|---|---|
| 204 bộ giả bị lọt | Rải đều theo đợt, lượng chữ, kiểu bài giả |
| Chuẩn hoá theo cặp đợt | 95,2% (không giúp) |
| Lọc bài ít chữ chặt hơn | Kém hơn |
| Bộ phân loại logistic trên đặc trưng cả bộ | 96,4% |
| Ghép điểm M0 + M1 | 96,6% |
| Đặc trưng hình dạng nét (codebook 300 cụm mảnh nét 16×16), dùng riêng | 42,6% |
| Ghép đặc trưng hình dạng nét với M1 | 92,9–95,0% (kém đi) |

Các mức tăng nhỏ này đều nằm trong nhiễu đo (mục 3.9).

### 3.9 Vòng 6: báo cáo chính thức và đường học (chạy 2 lần)

**Lần 1 hỏng vì hai lỗi.**

1. **Chạy trên CPU vì chưa bật GPU.** Dạy M0 mất khoảng 150 phút cho mỗi 500 bước, nên Kaggle cắt ở mốc 12 giờ khi đang dạy. Phần đường học không có kết quả.
2. **Ngưỡng tuyệt đối không mang sang được giữa hai luồng.**
   - Chương trình chạy thật dùng τ = −7,55, chọn từ luồng đánh giá vòng 5, nên báo 4 bạn thay vì 1.
   - Thứ hạng hai luồng gần như trùng (tương quan 0,98), nhưng thang điểm của chương trình lệch xuống khoảng 0,3. Nguyên nhân:
     - tập mốc có thêm 6 bài của các bạn chỉ có 1 bài dùng được;
     - hằng số chia thang tính trên 40 bài khác;
     - seed lấy mẫu token khác;
     - lần đó suy luận trên CPU (fp32) thay vì GPU (fp16).
   - τ = −7,55 lại nằm đúng điểm của bạn thứ hai trong luồng vòng 5 (−7,547), nên chỉ cần lệch nhẹ là kết luận đổi.

   → **Sửa:** chuyển sang ngưỡng theo lớp z < −2 (mục 8.13). Thử các mức z trên tập đầy đủ vòng 5 với M1:

| Ngưỡng | Bộ thật bị báo nhầm | Bộ giả bắt được |
|---|---|---|
| τ = −7,547 (mức nhầm 1, sát bạn thứ hai) | 1/41 | 95,6% |
| z < −1,5 | 3/41 | 98,3% |
| z < −1,75 | 2/41 | 96,0% |
| **z < −2 (chốt)** | **1/41** | **91,4%** |
| z < −2,25 | 1/41 | 84,2% |
| z < −2,5 | 1/41 | 74,5% |

**Lần 2 (GPU T4) chạy đủ, mất khoảng 116 phút.**

- **Báo cáo chính thức** (chương trình chạy thật, M1, z < −2): chỉ SV 24020607 bị báo.
- **Đường học:** cho mô hình học thêm bao nhiêu người của lớp.

| Mô hình | Số người của lớp khi dạy | Đầy đủ: nhầm 1 | Đầy đủ: nhầm 3 | Đầy đủ: z < −2 (nhầm · bắt) | AUROC |
|---|---|---|---|---|---|
| M0 | 0 | 90,7% | 97,5% | 0/41 · 34,7% | 0,980 |
| M1 | 21 | **95,6%** | 98,3% | **1/41 · 91,4%** | 0,987 |
| M2 (4 phần dạy chéo) | 32 | 90,0% | 98,4% | 1/41 · 87,0% | 0,984 |

- **Bootstrap theo sinh viên** (300 lần, chênh lệch theo cặp):

| So sánh | Nhầm 1: chênh / KTC 95% | Nhầm 3: chênh / KTC 95% |
|---|---|---|
| M1 − M2 | +5,6 / [−3,0; 8,1] | −0,15 / [−2,8; 7,5] |
| M1 − M0 | +4,9 / [−2,1; 16,2] | +0,8 / [−1,7; 6,8] |

  Mọi khoảng tin cậy đều chứa 0. Với chỉ 41 bộ thật, chênh khoảng 5% vẫn là nhiễu. Thứ hạng giữa M0, M1, M2 vì vậy **không chắc chắn**.
- **Ghép điểm và bộ phân loại:** PL[M2] 97,5%, M0+M1 96,6%, M1+HD 96,4% ở mức nhầm 1, nhưng phần hơn nằm trong nhiễu. Với ngưỡng z < −2 thì chúng tụt còn 69–85%, so với 91,4% của M1 (Phụ lục A).
- **Kiểm tra rò rỉ (M1).** Người viết giả đã được mô hình học hay chưa không làm kết quả thiên lệch:

  | Bộ giả | Bắt khi nhầm 1 | z < −2 |
  |---|---|---|
  | Người viết giả đã được học | 95,5% | 91,1% |
  | Người viết giả chưa được học | 95,7% | 91,7% |

**Kết luận:**
- Với cách tiếp cận và dữ liệu này đã chạm trần đo được.
- Thêm bài của lớp khi dạy, quá khoảng 20 người, không còn giúp rõ.

### 3.10 Sau vòng 6: kết hợp nhiều mô hình (30/11, tính trên máy)

Vì thứ hạng giữa các mô hình không chắc chắn (mục 3.9), mô hình tốt nhất trên bộ thử chưa chắc là tốt nhất khi chạy thật. Đã đo các cách cho M0, M1, M2 cùng chấm. Mỗi mô hình dùng ngưỡng z < −2 tính theo phân bố của chính nó.

| Quy tắc | Đầy đủ (nhầm · bắt) | Chuẩn (nhầm · bắt) |
|---|---|---|
| M1 riêng | 1/41 · 4.245 (91,4%) | 1/41 · 210/235 |
| M2 riêng | 1/41 · 4.041 (87,0%) | 1/41 · 205/235 |
| M0 riêng | 0/41 · 1.613 (34,7%) | 0/41 · 76/235 |
| **M1 hoặc M2 báo** | **1/41 · 4.296 (92,5%)** | **1/41 · 215/235** |
| **M1 và M2 cùng báo** | **1/41 · 3.990 (85,9%)** | **1/41 · 200/235** |
| Ít nhất 1 trong 3 (thêm M0) | 1/41 · 4.296 (92,5%) | 1/41 · 215/235 |
| Ít nhất 2 trong 3 | 1/41 · 3.992 (86,0%) | 1/41 · 200/235 |
| Cả 3 cùng báo | 0/41 · 1.611 (34,7%) | 0/41 · 76/235 |
| Trung bình z của M1, M2 rồi lấy z < −2 | 1/41 · 4.123 (88,8%) | 1/41 · 207/235 |
| Trung bình z của M0, M1, M2 rồi lấy z < −2 | 1/41 · 3.486 (75,1%) | 1/41 · 170/235 |

**Phân tích thêm:**
- **Bộ giả bắt được, chia theo mô hình:** chỉ M1 bắt 255; chỉ M2 bắt 51; cả hai bắt 3.990. Không có bộ nào M0 bắt mà M1 và M2 bỏ sót.
- **Tương quan z giữa các mô hình** (bộ thật / bộ giả): M1–M2 0,97 / 0,90; M0–M1 0,95 / 0,86; M0–M2 0,97 / 0,85. Các mô hình khá giống nhau nhưng không trùng hẳn.

**Rút ra:**
- "M1 hoặc M2 báo" bắt nhiều nhất mà không tăng báo nhầm: vẫn 1/41, và bộ bị báo nhầm vẫn là của SV 24020607.
- "Cả hai cùng báo" là mức chắc chắn hơn.
- M0 không thêm được gì vào kết luận, nhưng là mô hình duy nhất không học chữ lớp này. Vì vậy M0 có ích làm ý kiến tham khảo và làm mốc kiểm tra code dạy.

→ Đây là căn cứ cho quy tắc kết hợp ở mục 9.

## 4. Kết quả trên lớp thật

**Chương trình chạy thật** (vòng 6 lần 2; M1 và z < −2; tập mốc gồm mọi bài đủ chữ):

| Kết luận | Số bạn | MSSV |
|---|---|---|
| `CÓ THỂ THI HỘ` | 1 | 24020607 |
| `Không thi hộ` | 40 | |
| `Không đủ chữ` | 5 | 23020435, 24020520, 24020546, 24021746, 24022848 |
| `Chỉ có 1 bài` | 2 | 23021766, 24021975 |

- **SV 24020607:** điểm bộ −9,14, z = −2,40. Bài lệch nhất là buổi 8; cặp thấp nhất là buổi 8 ↔ giữa kì.
- **Ngưỡng:** τ = −8,51 (trung vị −5,38, MAD 1,56).
- **Các bạn kế tiếp:** 24020604 (z −1,43), 24020426 (−1,33), 24021896 (−1,14), 24020483 (−1,11).

**Luồng đánh giá với tập mốc kiểu vòng 6** (`--pool split`, trọng số E1):
- Phân bố M1: trung vị −5,002, MAD 1,422, τ = −7,847.
- SV 24020607: điểm −8,983, z −2,80, bài lệch buổi 8, cặp thấp buổi 8 ↔ giữa kì (−9,28).

**Ba mô hình trên lớp thật** (luồng đánh giá, 8 bạn có z của M1 thấp nhất):

| MSSV | z M0 | z M1 | z M2 | Số mô hình báo (M1, M2) |
|---|---|---|---|---|
| 24020607 | −1,88 | **−2,80** | **−2,73** | 2 → mức Rõ |
| 24020604 | −0,91 | −1,79 | −1,28 | 0 |
| 24020426 | −1,19 | −1,60 | −1,91 | 0 (sát ngưỡng ở M2) |
| 24021896 | −0,57 | −1,49 | −1,36 | 0 |
| 24020483 | −0,75 | −1,20 | −1,13 | 0 |
| 24020596 | −0,77 | −1,16 | −1,24 | 0 |
| 24020447 | −0,87 | −1,16 | −1,05 | 0 |
| 23021845 | −0,61 | −0,87 | −0,71 | 0 |

- SV 24020607 thấp nhất lớp ở cả 3 mô hình. Khoảng cách tới bạn thứ hai: 0,69 (M0), 1,01 (M1), 0,82 (M2) đơn vị z.
- Bạn thứ hai mỗi mô hình một khác: 24020426 với M0 và M2, 24020604 với M1. Đây đúng là vùng mà một mô hình riêng lẻ không đáng tin.

**Ảnh hưởng máy quét buổi 8** (điểm trung bình các cặp bài thật, M1):

| Cặp đợt | Điểm trung bình | Số cặp |
|---|---|---|
| buổi 2 ↔ buổi 8 | −5,10 | 35 |
| buổi 8 ↔ giữa kì | −4,73 | 37 |
| buổi 2 ↔ giữa kì | −4,35 | 37 |

Cặp có buổi 8 thấp hơn. Người duyệt cần xem kỹ khi bài lệch là bài buổi 8.

## 5. Tổng kết: rút ra gì, giữ gì, bỏ gì

### 5.1 Những điều rút ra

1. Dạy thêm trên chữ viết tay bên ngoài (CVL) giúp nhiều nhất. Thêm chữ của chính lớp giúp thêm một chút.
2. Exemplar-SVM chấm tốt hơn s-norm. Quy tắc LOO (mỗi bài so với các bài còn lại) tốt hơn quy tắc lấy cặp thấp nhất.
3. Chỉ dùng phần bài làm. Cả trang thêm nhiễu; phần tên làm lộ đáp án trong bộ thử.
4. Ngưỡng phải theo chính lớp (z), vì thang điểm tuyệt đối xê dịch.
5. Chỉ với 41 bộ thật, chênh lệch dưới khoảng 5% là nhiễu. Không chọn một mô hình duy nhất, mà dùng vài mô hình tốt cùng chấm.
6. Code chạy thật và code đánh giá phải là một luồng.

### 5.2 Các mô hình tốt (sẽ dựng lại)

| Mô hình | Dạy trên | Đầy đủ: nhầm 1 | Đầy đủ: nhầm 3 | z < −2 (nhầm · bắt) | AUROC | Vai trò |
|---|---|---|---|---|---|---|
| **M1** | CVL + nửa lớp (2 phần) | 95,6% | 98,3% | 1/41 · 91,4% | 0,987 | ra kết luận |
| **M2** | CVL + 3/4 lớp (4 phần) | 90,0% | 98,4% | 1/41 · 87,0% | 0,984 | ra kết luận |
| **M0** | chỉ CVL | 90,7% | 97,5% | 0/41 · 34,7% | 0,980 | tham khảo; mốc kiểm tra code dạy |

Cả ba đều là ConvNeXt-tiny dạy CosFace, đặc trưng VLAD + embedding, chấm Exemplar-SVM, quy tắc LOO. M0 chỉ dùng VLAD thì AUROC đạt 0,992, cao nhất trong mọi cấu hình.

### 5.3 Giữ và bỏ

| Thành phần | Quyết định | Căn cứ |
|---|---|---|
| Chỉ vùng bài làm tự luận | Giữ | 3.8 |
| Căn trang 4 ô đen, nhận loại phiếu bằng Hough | Giữ | đúng 266/266 trang khi kiểm |
| ConvNeXt-tiny dạy CosFace trên CVL | Giữ | 3.5 |
| Thêm chữ của lớp khi dạy, dạy chéo (M1, M2) | Giữ | 3.7, 3.9 |
| Token tầng stride 16 + VLAD 32, ghép embedding | Giữ | 3.7 |
| Exemplar-SVM, quy tắc LOO | Giữ | 3.7, 3.8, 3.9 |
| Ngưỡng theo lớp z < −2 | Giữ | 3.9 |
| Kết hợp M1 hoặc M2, có mức Rõ / Cần xem | Giữ | 3.10 |
| M0 làm tham khảo | Giữ | 3.10 |
| Mọi thứ khác | Bỏ | mục 13 |

---

# PHẦN B. ĐẶC TẢ DỰNG LẠI (CHO AGENT)

## 6. Nhiệm vụ của agent

### 6.1 Nhiệm vụ

**Đọc Phần A trước để nắm bối cảnh.** Sau đó dựng lại từ đầu, gọn và có cấu trúc, hệ thống với **3 mô hình tốt chạy cùng nhau**. Các notebook cũ chỉ là thí nghiệm.

| Mô hình | Dạy trên | Số file trọng số | Có sẵn? | Vai trò |
|---|---|---|---|---|
| M1 | CVL + nửa lớp, dạy chéo 2 phần | 2 (`m1_hoc_dev`, `m1_hoc_test`) | có (E1, vòng 4) | ra kết luận |
| M2 | CVL + 3/4 lớp, dạy chéo 4 phần | 4 (`m2_tru_0` … `m2_tru_3`) | không, phải dạy | ra kết luận |
| M0 | chỉ CVL | 1 (`m0_cvl`) | không, phải dạy | tham khảo, mốc kiểm tra |
| R0 (tuỳ chọn) | ResNet50 trên CVL | 1 (`r0_cvl`) | không | tham khảo |

**Điểm chung của cả ba mô hình chính:**
- mạng ConvNeXt-tiny dạy bằng CosFace;
- đặc trưng: VLAD trên token tầng stride 16, cộng embedding;
- chấm từng cặp bài bằng Exemplar-SVM;
- điểm bộ bài theo quy tắc LOO;
- ngưỡng theo lớp z < −2, tính riêng cho từng mô hình.

**Kết luận cuối** kết hợp M1 và M2 theo mục 9. M0 (và R0 nếu có) chỉ in ra để tham khảo, không làm đổi kết luận.

**R0 là phần mở rộng tuỳ chọn.** ResNet50-CVL đứng thứ hai ở vòng 2 (204 so với 212) nhưng chưa được đo trong luồng chốt. Nếu dựng, chỉ in ra để tham khảo, kèm số đo của nó trên bộ thử.

**Giới hạn phạm vi:**
- Không thêm mô hình khác.
- Không thử hướng mới.
- Không chỉnh tham số hay ngưỡng để khớp số.
- Những thứ đã thử và bỏ nằm ở mục 13.

**Code cũ** (`kiem_tra_thi_ho.py`, `vong6.py`) chỉ dùng để đối chiếu khi số không khớp. Code mới tổ chức theo mục 11. Khi code cũ và tài liệu khác nhau, theo tài liệu. Riêng những chỗ ghi "giống vòng 6" thì theo đúng vòng 6, để tái hiện được số.

### 6.2 Bàn giao

1. **Một gói Python** theo cấu trúc mục 11, với 3 lệnh:
   - `thiho train`: dạy mô hình;
   - `thiho check`: chạy thật trên một lớp;
   - `thiho evaluate`: tự chấm trên bộ nhãn chéo sinh ra từ chính lớp đó.
2. **Bộ test tự động** (mục 12.1), chạy được khi không có dữ liệu thật.
3. **File `TAI_HIEN.md`** do bạn viết: so số của bạn với số tham chiếu mục 12.2, ghi rõ từng dòng đạt hay không đạt.
4. **Một notebook Kaggle mỏng**: cài gói, kiểm tra GPU, gọi các lệnh.
5. **Bộ trọng số** M0, M2 (dạy mới) và M1 (dùng E1), mỗi file kèm manifest.

### 6.3 Thứ tự làm và điểm kiểm tra

| Bước | Việc | Phải khớp |
|---|---|---|
| P1 | Đọc thư mục lớp, căn trang, nhận loại phiếu, cắt vùng, nhị phân hoá, đếm nét | 12.2.A |
| P2 | Sinh bộ thật và bộ giả, đọc bộ chuẩn, sinh chia 4 phần | 12.2.B |
| P3 | Trích đặc trưng và chấm bằng trọng số E1, chế độ `--pool split` | 12.2.C (gần như tuyệt đối) |
| P4 | Dạy M0 | 12.2.D |
| P5 | Dạy M2 (4 lần) | 12.2.E |
| P6 | Kết hợp M1, M2, M0 | 12.2.G |
| P7 | Chạy thật trên lớp | 12.2.H |
| P8 | (Tuỳ chọn) Dạy lại M1 từ đầu; dựng R0 | 12.2.F |
| P9 | Báo cáo HTML/CSV, CLI, notebook | 12.3 |

Bước nào không khớp thì dừng lại, so từng kết quả trung gian để tìm chỗ lệch, rồi mới sang bước sau.

### 6.4 Quy tắc bắt buộc

1. **Một luồng duy nhất.** Chạy thật và đánh giá gọi chung đúng một hàm trích đặc trưng và một bộ chấm điểm: cùng tập mốc, cùng seed, cùng hằng số. Vòng 6 từng ra kết luận sai vì vi phạm điều này (mục 3.9).
2. **Không có ngưỡng tuyệt đối trong code.** Chỉ dùng ngưỡng theo lớp (z), tính riêng cho từng mô hình.
3. **Không dạy trên CPU.** Lệnh `train` kiểm tra CUDA; không có thì dừng ngay với thông báo rõ.
4. **Không rò rỉ.** Không bao giờ chấm một sinh viên bằng mô hình đã học chữ của chính sinh viên đó. Mỗi file trọng số kèm manifest liệt kê người viết đã học (Phụ lục B); khi chấm phải assert.
5. **Xác định (deterministic).**
   - Seed cố định như mục 8.
   - Giữ mặc định của PyTorch (`torch.backends.cudnn.benchmark = False`).
   - Không dùng DataLoader nhiều tiến trình khi dạy.
   - Chạy hai lần trên cùng dữ liệu phải ra cùng kết quả.
6. **Riêng tư.** Dữ liệu, kết quả, trọng số không commit. Repo private, có `.gitignore` cho `data/`, `weights/`, `outputs/`, `.cache/`.
7. **Giao diện tiếng Việt.** Không hiển thị "% giống". Chỉ hiển thị điểm và z, kèm một câu giải thích cách đọc.
8. **Mọi hằng số nằm trong một file cấu hình** (mục 7).

### 6.5 Thuật ngữ

| Thuật ngữ | Nghĩa |
|---|---|
| bài | Mọi trang của một sinh viên trong một đợt kiểm tra. |
| đợt | `buoi2`, `buoi8`, `giuaki`: tên file sau khi bỏ hậu tố `_trangN`. |
| bộ bài | Mọi bài đang ghi tên một sinh viên. |
| nét | Thành phần liên thông có từ 30 điểm ảnh mực trở lên, đếm ở 200 dpi. |
| bài đủ chữ | Bài có ít nhất 80 nét. Bài dưới 80 nét bị bỏ khi so. |
| sinh viên kiểm tra được | Có ít nhất 2 bài đủ chữ. |
| tập mốc (pool) | Các bài đủ chữ dùng làm nền: học cụm VLAD, chuẩn hoá, làm mẫu âm cho SVM. |
| cohort(i, sv) | Các bài trong tập mốc không phải của sv và không cùng đợt với bài i. |
| bộ thật / bộ giả | Dùng khi đánh giá. Bộ giả là bộ thật bị thay một bài bằng bài cùng đợt của người khác. |
| "bắt khi nhầm k/41" | Đặt ngưỡng sao cho đúng k trong 41 bộ thật bị báo nhầm, rồi đếm số bộ giả bắt được. |
| z | (điểm bộ − trung vị điểm của lớp) / MAD, với MAD = 1,4826 × trung vị độ lệch tuyệt đối. Tính riêng cho từng mô hình. |
| M0 / M1 / M2 | ConvNeXt-tiny dạy trên CVL / CVL + nửa lớp / CVL + 3/4 lớp. |
| E1 | Tên file trọng số M1 dạy ở vòng 4: `mo_hinh_E1_convnext_cvl_lop_hoc_{dev,test}.pth`. |
| dạy chéo | Chia lớp thành 2 (M1) hoặc 4 (M2) phần. Mô hình học các phần khác chỉ dùng để chấm phần còn lại. |
| mức Rõ / Cần xem | Cả M1 và M2 cùng báo / chỉ một trong hai báo (mục 9). |

## 7. Cấu hình chốt: bảng tham số

Toàn bộ bảng này nằm trong `configs/default.yaml`. Code đọc từ file này, không viết cứng.

**Đọc ảnh và căn trang**

| Tham số | Giá trị |
|---|---|
| Render PDF | 200 dpi, ảnh xám (`pdftoppm -gray -r 200 -png`) |
| S | 200/150 (toạ độ mẫu đo ở 150 dpi) |
| FW / FH / PAD | int(1000·S) = 1333; int(1500·S) = 2000; int(40·S) = 53 |
| Ảnh sau căn | 1439 × 2106 |
| Bề ngang ảnh cắt sẵn (CROP_W) | round(1040·S) = 1387 |
| Ô đen góc: ngưỡng nhị phân | < 100 |
| Ô đen góc: kích thước, độ đặc | ngang 19–30·S·k; cao 13–30·S·k; diện tích > 0,8·w·h |
| Kiểm tra hình học | dọc/ngang trong [1,35; 1,65]; ngang ≥ 0,6 × bề ngang ảnh |

**Loại phiếu và vùng cắt**

| Tham số | Giá trị |
|---|---|
| Hough | dp 1, minDist 12, param1 100, param2 14, bán kính 6–10 |
| Nhận phiếu trắc nghiệm | > 300 ô tròn trong vùng y 560–1520, x 40–1060 |
| Nhận phiếu gộp | dòng đầu lưới MSSV ≥ 275; ngược lại là tự luận |
| Vùng phiếu gộp (toạ độ 150 dpi) | tên (150,160,640,325); bài (20,770,1060,1352) |
| Vùng phiếu tự luận | tên (185,158,640,335); bài (20,450,1060,1545) |
| Vùng phiếu trắc nghiệm | tên (185,158,640,335); không có vùng bài làm |

**Nhị phân hoá và đếm nét**

| Tham số | Giá trị |
|---|---|
| Bỏ lề trái | 190 px với bài thi; 0 px với CVL |
| Adaptive threshold | Gaussian, khối 41, C = 18 |
| Xoá dòng kẻ | mở hình thái 90×1 và 1×90, nở 3×3 rồi trừ |
| Lọc chấm | giữ thành phần ≥ 12 px |
| Nét | thành phần ≥ 30 px |
| Bài đủ chữ | ≥ 80 nét |

**Mạng và đặc trưng**

| Tham số | Giá trị |
|---|---|
| Backbone | timm `convnext_tiny.fb_in1k` (R0: `resnet50.a1_in1k`) |
| Embedding | Linear (số đặc trưng gộp → 512), chuẩn hoá L2 |
| Tầng token | ConvNeXt: `stages[2]` (384 kênh, stride 16, lưới 14×14 với ảnh 224). R0: `layer3` (1024 kênh) |
| Cửa sổ | 224, bước 112 |
| Lọc cửa sổ | tỉ lệ mực ≥ 0,02; giữ tối thiểu 4 cửa sổ |
| Ô có mực | ≥ 10 điểm mực trong ô 16×16; không có ô nào thì lấy 8 ô nhiều mực nhất |
| Lấy mẫu token | 24 mỗi cửa sổ; tối đa 2.000 mỗi bài |
| VLAD | 32 cụm; học cụm trên 60.000 token lấy từ tập mốc |
| k-means | MiniBatchKMeans(n_init 3, random_state 0, batch 4096) |

**Chấm điểm và kết luận**

| Tham số | Giá trị |
|---|---|
| E-SVM | SVC(kernel 'precomputed', C 1,0, class_weight 'balanced') |
| Hằng số thang | độ lệch chuẩn điểm cặp trên 40 bài mốc đầu tiên |
| Quy tắc bộ | LOO |
| Ngưỡng mỗi mô hình | z < −2,0, với MAD × 1,4826 |
| Kết hợp | M1 hoặc M2 báo → `CÓ THỂ THI HỘ`; cả hai cùng báo → mức Rõ, một trong hai → mức Cần xem |
| Số sinh viên tối thiểu | 10 sinh viên kiểm tra được |

**Dạy mô hình**

| Tham số | Giá trị |
|---|---|
| Số bước / batch | 2.500 / 64 |
| Loss | CosFace, s = 30, m = 0,25 |
| AdamW | lr thân 1e-4; lr đầu 1e-3; weight decay 1e-4 |
| Lịch lr | OneCycle, pct_start 0,1 |
| Khác | AMP fp16; seed 0 |
| Crop khi dạy | tỉ lệ U(0,8; 1,25); 20% nở 2×2; 20% co 2×2 |
| Chia phần | M1: theo `chia_nua.csv`. M2: 4 phần theo md5 (mục 8.14) |

## 8. Đặc tả thuật toán từng bước

### 8.1 Đọc lớp

1. **Quét thư mục.** Liệt kê thư mục con, bỏ thư mục ẩn, sắp theo tên. Gom file của mỗi sinh viên thành bài (mục 2.2).
2. **Danh sách bài** sắp theo (MSSV, đợt). **Chỉ số của bài trong danh sách này là seed lấy mẫu token** (mục 8.8), giống vòng 6.
3. **Render.**
   - PDF: `pdftoppm -gray -r 200 -png`. Nếu không có poppler thì dùng PyMuPDF, dpi 200, ảnh xám.
   - Ảnh: đọc xám bằng `cv2.imdecode` (đọc được đường dẫn có dấu).

### 8.2 Căn trang

1. **Hệ số khổ giấy.** Ảnh xám kích thước h×w: k = max(w, h·8,5/11) / (8,5·200).
2. **Tìm ô đen góc.**
   1. Nhị phân ngược với ngưỡng 100, lấy các thành phần liên thông.
   2. Nhận một thành phần nếu thoả cả ba điều kiện:
      - 19·S·k ≤ ngang ≤ 30·S·k;
      - 13·S·k ≤ cao ≤ 30·S·k;
      - diện tích > 0,8 × ngang × cao.
   3. Tính tâm. cx = x + ngang/2. Ô bị cắt ở mép trên (y = 0 và cao < 22·S·k) thì cy = y + cao − 11,5·S·k; ngược lại cy = y + cao/2.
   4. Chỉ giữ ô ở góc: (cx < 0,25w hoặc cx > 0,75w) và (cy < 0,15h hoặc cy > 0,85h).
   5. Gán nhãn TL/TR/BL/BR theo nửa ảnh. Nếu một góc có nhiều ô thì ô sau cùng thắng.
3. **Kiểm tra.** Cần ít nhất 3 góc. Thêm hai điều kiện hình học:
   - (trung bình khoảng cách dọc TL–BL, TR–BR) / (trung bình khoảng cách ngang TL–TR, BL–BR) nằm trong [1,35; 1,65];
   - khoảng cách ngang trung bình ≥ 0,6 × bề ngang ảnh.

   Sai một điều kiện thì coi là **không căn được**. Bước này chặn các ô đen giả trên ảnh đã cắt sẵn.
4. **Warp.**
   - Toạ độ đích: TL (53,53), TR (1386,53), BL (53,2053), BR (1386,2053).
   - Đủ 4 góc thì dùng phép perspective; 3 góc thì dùng affine.
   - Ảnh ra 1439×2106, nền 255.
5. **Không căn được.**
   - Trang nguyên mà mất góc (h > 1,2·w):
     1. Resize về ngang 1700 (INTER_AREA nếu thu nhỏ, CUBIC nếu phóng to).
     2. Bỏ 22% phía trên, phần còn lại là vùng bài làm.
     3. Ghi chú "có trang không thấy góc đen, đã dùng cả trang".
   - Ảnh đã cắt sẵn phần bài làm: resize về ngang 1387, dùng cả ảnh.

### 8.3 Nhận loại phiếu (chỉ với trang đã căn)

1. Resize ảnh đã căn về 1080×1580 bằng INTER_AREA.
2. **Hàm tìm ô tròn:** làm mờ Gaussian 3×3 vùng cần xét, rồi chạy HoughCircles(HOUGH_GRADIENT, dp 1, minDist 12, param1 100, param2 14, minRadius 6, maxRadius 10).
3. **Phiếu trắc nghiệm:** vùng y 560–1520, x 40–1060 có hơn 300 ô tròn thì là `tracnghiem`.
4. **Tìm dòng đầu lưới MSSV (r0):**
   1. Tìm ô tròn trong vùng y 200–520, x 650–1075. Cần ít nhất 40 ô.
   2. Sắp các toạ độ y. Cách nhau hơn 7 thì tách nhóm. Giữ các nhóm có ít nhất 4 ô, lấy trung bình y của mỗi nhóm.
   3. Lần lượt lấy từng dòng làm điểm bắt đầu chuỗi, rồi duyệt các dòng sau nó:
      - cách dòng cuối của chuỗi từ 17 đến 25 thì nối vào chuỗi;
      - cách hơn 25 thì dừng;
      - gần hơn 17 thì bỏ qua dòng đó.
   4. Chuỗi đầu tiên có ít nhất 10 dòng thì r0 là dòng đầu chuỗi.
5. **Kết luận:** r0 ≥ 275 thì là `gop`; ngược lại (kể cả không tìm được r0) là `tuluan`.

Đã kiểm trên 266 trang của lớp: đúng 100%.

### 8.4 Cắt vùng

- **Cách cắt:** trên ảnh đã căn, `a[round(y0·S):round(y1·S), round(x0·S):round(x1·S)]`, toạ độ lấy ở mục 7. Đổi ra điểm ảnh 200 dpi, dạng (x0, y0, x1, y1):

  | Loại phiếu | Vùng tên | Vùng bài làm |
  |---|---|---|
  | gộp | (200, 213, 853, 433) | (27, 1027, 1413, 1803) |
  | tự luận | (247, 211, 853, 447) | (27, 600, 1413, 2060) |

- **Phiếu trắc nghiệm** không có vùng bài làm.
- **Vùng tên chỉ để hiển thị** cho người duyệt, không đưa vào chấm điểm.

### 8.5 Nhị phân hoá và đếm nét

1. Bỏ 190 cột bên trái (cột nhãn "Câu số").
2. Làm mờ Gaussian 3×3.
3. Adaptive threshold: Gaussian, BINARY_INV, khối 41, C = 18.
4. **Xoá dòng kẻ in sẵn:** mở hình thái với kernel 90×1 và 1×90, hợp hai kết quả, nở 3×3, rồi trừ khỏi ảnh.
5. Thành phần liên thông 8 hướng: giữ thành phần ≥ 12 px.
6. **Số nét** = số thành phần ≥ 30 px.
7. **Đầu ra:** ảnh nhị phân (mực = 255, nền = 0) và số nét.

Trang có 0 nét bị bỏ khỏi bài. Số nét của bài là tổng số nét các trang.

### 8.6 Trạng thái bài và sinh viên

- **Bài đủ chữ:** ≥ 80 nét.
- **Trạng thái sinh viên**, xét theo thứ tự:
  1. Chỉ có 1 bài (đếm cả bài ít chữ): `Chỉ có 1 bài`.
  2. Có ít nhất 2 bài nhưng chưa tới 2 bài đủ chữ: `Không đủ chữ`.
  3. Còn lại là sinh viên kiểm tra được.
- **Ghi chú theo bài:** bài bị bỏ vì ít chữ (kèm số nét); trang không căn được; file không đọc được.

### 8.7 Mạng và checkpoint

- **WriterNet:**
  - `body = timm.create_model(<backbone>, pretrained=<True khi dạy>, num_classes=0)`, cho vector đặc trưng đã gộp: 768 chiều (ConvNeXt-tiny), 2048 chiều (ResNet50).
  - `proj = Linear(<số chiều>, 512)`.
  - `embed(x) = normalize(proj(body(x)))`.
- **Đầu vào mạng:** ảnh nhị phân bw (uint8, 0/255).
  1. x = (255 − bw) / 255, tức mực đen trên nền trắng.
  2. Lặp thành 3 kênh.
  3. Chuẩn hoá ImageNet: mean (0,485; 0,456; 0,406), std (0,229; 0,224; 0,225).
  4. Trên GPU chạy autocast fp16.
- **Token:** đầu ra của `body.stages[2]` (ConvNeXt) hoặc `body.layer3` (ResNet50), lấy bằng forward hook. Kích thước B×C×14×14, đổi thành B×196×C.
- **Checkpoint `.pth`:** torch.save một dict gồm:
  - `backbone`: tên mô hình timm;
  - `body`: state_dict float32;
  - `proj`: state_dict float32;
  - `chuan_net`: False.

  File E1 có sẵn đúng định dạng này.
- **Manifest:** mỗi checkpoint kèm một file `<tên>.json` (Phụ lục B). Với E1, tự tạo manifest từ `chia_nua.csv`: `hoc_dev` đã học 22 MSSV nửa dev, `hoc_test` đã học 20 MSSV nửa test.

### 8.8 Cửa sổ, token, embedding của một bài

**Cửa sổ**, làm trên từng trang nhị phân:
1. Đệm 0 để mỗi chiều ít nhất 224.
2. Vị trí y = 0, 112, 224, … miễn ≤ H − 224; thêm H − 224 nếu chưa có. Với x làm tương tự.
3. Duyệt y trước, x sau; tính tỉ lệ mực từng cửa sổ.
4. Giữ các cửa sổ có tỉ lệ ≥ 0,02, theo thứ tự duyệt.
5. Giữ được dưới 4 cửa sổ thì lấy 4 cửa sổ nhiều mực nhất (sắp giảm dần theo bộ (tỉ lệ, y, x)).

**Trích đặc trưng:**
1. Gom cửa sổ của mọi trang theo thứ tự trang.
2. Chạy mạng theo lô 64, lấy token và embedding.
3. **Mặt nạ ô có mực**, với mỗi cửa sổ:
   - frac = resize((bw > 0) dạng float, (14,14), INTER_AREA), duỗi phẳng;
   - giữ các ô có frac × 256 ≥ 10;
   - cửa sổ có mực mà không ô nào đạt thì giữ 8 ô có frac lớn nhất.
4. Lấy token các ô được giữ, chuẩn hoá L2 (eps 1e-6). Chọn ngẫu nhiên min(n, 24) token, không lặp.
5. Nối token của mọi cửa sổ, rồi chọn ngẫu nhiên min(n, 2000), không lặp. Đây là mẫu token của bài.
6. **Embedding của bài** = trung bình embedding các cửa sổ, rồi chuẩn hoá L2.

**Ngẫu nhiên:** mỗi bài dùng một `numpy.random.default_rng(seed)`, với seed = chỉ số bài ở mục 8.1. Dùng tuần tự rng này cho cả hai lần chọn.

**Bài không có cửa sổ:** dùng 1 cửa sổ toàn 0. Bài như vậy có 0 nét nên vốn không đủ chữ.

### 8.9 VLAD (mỗi mô hình một bộ)

1. **Gom token mốc:** nối mẫu token của các bài trong tập mốc, theo thứ tự danh sách bài.
2. **Lấy mẫu:** chọn dòng bằng `default_rng(0).choice(n, min(n, 60000), replace=False)`.
3. **Học cụm:** `MiniBatchKMeans(n_clusters=32, n_init=3, random_state=0, batch_size=4096)`.
4. **Mã hoá mỗi bài:**
   1. Gán từng token vào cụm gần nhất.
   2. V[c] = Σ(token − tâm c) trên các token thuộc cụm c.
   3. Chuẩn hoá L2 từng V[c] (eps 1e-12).
   4. Duỗi thành vector 32 × C chiều (12.288 với ConvNeXt).
   5. Căn có dấu: sign(v)·√|v|.
   6. Chuẩn hoá L2 cả vector.

### 8.10 Tập mốc và cohort

- **Tập mốc:**
  - `--pool all` (mặc định): mọi bài đủ chữ trong lần chạy.
  - `--pool split`: chỉ bài đủ chữ của sinh viên có trong `chia_nua.csv`. Chế độ này dùng để tái hiện vòng 6. Có 117 bài, so với 123 bài khi dùng `all`.
- Tập mốc dùng cho cả bốn việc: học cụm VLAD, thống kê chuẩn hoá, mẫu âm của SVM, hằng số thang.
- **cohort(i, sv)** = các bài trong tập mốc có chủ khác sv và đợt khác đợt của bài i, bỏ chính bài i.

### 8.11 Điểm cặp bài: Exemplar-SVM

Làm riêng cho từng mô hình và từng loại đặc trưng F (VLAD và embedding).

1. **Chuẩn hoá:** Z = (X − mean_mốc) / (std_mốc + 1e-6), tính trên các dòng thuộc tập mốc, std với ddof = 0.
2. **Ma trận Gram:** Xn = Z / ‖Z‖ theo từng dòng; K = Xn·Xnᵀ.
3. **SVM cho bài i khi xét bộ của sv:**
   - tập dạy tr = [i] + cohort(i, sv), nhãn [1, 0, 0, …];
   - `SVC(kernel='precomputed', C=1.0, class_weight='balanced').fit(K[tr][:, tr], y)`;
   - cache theo khoá (mô hình, F, i, sv).
4. **Điểm một chiều:** f_F(i→j) = `decision_function(K[[j]][:, tr])`. Dương nghĩa là giống bài i.
5. **Điểm cặp đối xứng:** p_F(i, j | sv) = 0,5·(f_F(i→j) + f_F(j→i)).
6. **Hằng số thang:** lấy 40 bài đầu của tập mốc theo thứ tự danh sách bài. sc_F = std của p_F(a, b | chủ của a) trên mọi cặp a < b trong 40 bài đó, cộng 1e-9.
7. **Điểm cặp ghép:** S(i, j | sv) = p_VLAD / sc_VLAD + p_emb / sc_emb.

Điểm E-SVM thường âm kể cả với cặp thật, vì mỗi SVM chỉ có 1 mẫu dương giữa rất nhiều mẫu âm. Chỉ giá trị tương đối mới có nghĩa. Đó cũng là lý do ngưỡng phải theo lớp.

### 8.12 Điểm bộ bài

- **U** = các bài đủ chữ của sv (|U| ≥ 2).
- **LOO_k** = trung bình S(k, j | sv) với mọi j ∈ U, j ≠ k.
- **Điểm bộ** = min_k LOO_k. **Bài lệch nhất** = argmin_k LOO_k.
- Báo thêm **cặp thấp nhất** (argmin S) và điểm mọi cặp.
- Với 2 bài, điểm bộ chính là điểm của cặp đó.

### 8.13 Ngưỡng theo lớp (từng mô hình)

1. Lấy điểm bộ của mọi sinh viên kiểm tra được trong lần chạy, tính với mô hình đang xét.
2. Dưới 10 bạn thì không kết luận: chỉ xếp hạng và ghi "lớp quá ít người để đặt ngưỡng".
3. Tính các đại lượng:
   - med = trung vị điểm bộ;
   - MAD = 1,4826 × trung vị |điểm − med|;
   - z = (điểm − med) / MAD;
   - τ = med − 2·MAD.
4. Mô hình đó **báo** sinh viên nếu điểm < τ, tức z < −2.

Hiểu đơn giản: điểm thấp hơn phần đông lớp quá 2 MAD.

### 8.14 Chọn mô hình cho từng sinh viên (dạy chéo)

**M1** (2 phần, theo `chia_nua.csv`):
- Sinh viên thuộc nửa h: dùng mô hình đã học nửa kia.
- Sinh viên không có trong file, hoặc lớp mới: dùng `m1_hoc_dev`.

**M2** (4 phần):
- **Chia 4 phần:**
  1. Lấy 42 MSSV trong `chia_nua.csv`.
  2. Sắp theo chuỗi hex `md5(MSSV)`.
  3. Nhóm của MSSV ở vị trí i là `i mod 4`.

  Được 4 nhóm cỡ 11 / 11 / 10 / 10 (danh sách ở Phụ lục C). Ghi ra `chia_4_phan.csv` (`mssv,nhom`).
- `m2_tru_g` học CVL cộng mọi sinh viên **không** thuộc nhóm g, nên dùng để chấm sinh viên nhóm g.
- Sinh viên ngoài danh sách, hoặc lớp mới: dùng `m2_tru_0`.

**Quy định chung cho M1 và M2:**
- Mọi bài trong bộ của sv được chấm bằng đặc trưng của cùng mô hình đã chọn cho sv: kể cả bài giả khi đánh giá, và mọi bài trong cohort.
- Sau khi chọn, **assert** sv không có trong manifest của mô hình.

**M0, R0:** một mô hình dùng chung cho mọi người.

### 8.15 Dạy mô hình

**Bắt buộc có CUDA.** Không có thì dừng ngay.

**Danh sách lần dạy:**

| File ra | Dữ liệu dạy | Số người viết / số trang (đã đo) | Loss cuối (đã đo) |
|---|---|---|---|
| `m0_cvl` | CVL | 310 / 1.602 | 1,874 |
| `m1_hoc_dev` | CVL + nửa dev | 332 / 1.674 (E1, ảnh cắt của bộ test cũ) | 2,039 |
| `m1_hoc_test` | CVL + nửa test | 330 / 1.667 (E1) | 2,075 |
| `m2_tru_0` | CVL + lớp trừ nhóm 0 | 341 / 1.700 | 2,200 |
| `m2_tru_1` | CVL + lớp trừ nhóm 1 | 341 / 1.708 | 2,215 |
| `m2_tru_2` | CVL + lớp trừ nhóm 2 | 342 / 1.709 | 2,174 |
| `m2_tru_3` | CVL + lớp trừ nhóm 3 | 342 / 1.708 | 2,188 |
| `r0_cvl` (tuỳ chọn) | CVL, backbone ResNet50 | 310 / 1.602 | chưa đo |

Mỗi lần dạy mất khoảng 14 phút trên T4. M1 dùng E1 có sẵn, nên không cần dạy lại.

**Dữ liệu CVL:**
1. Tải zip (mục 2.4), thử lại tối đa 3 lần, rồi giải nén.
2. Liệt kê file bằng glob đệ quy, sắp theo đường dẫn. Lọc đuôi `.tif`, `.tiff`, `.png`, `.jpg`.
3. Tên file phải khớp `^(\d{3,4})-(\d+)` (dùng re.match). Mã người viết là nhóm 1; nhãn là `cvl_<mã>`.
4. Đọc ảnh xám; với TIFF mà OpenCV không đọc được thì dùng PIL.
5. Resize về 2/3 bằng INTER_AREA: `(int(w·2/3), int(h·2/3))`, tức từ 300 về 200 dpi.
6. Nhị phân như mục 8.5 nhưng bỏ lề trái 0.
7. Giữ trang có tỉ lệ mực > 0,005.

Kết quả phải ra 1.602 trang, 310 người viết.

**Bài của lớp (M1, M2):**
- Lấy ảnh nhị phân vùng bài làm (mục 8.5), mọi trang có ≥ 1 nét, của mọi bài thuộc các sinh viên được học. Lấy cả bài dưới 80 nét.
- Nhãn `lop_<MSSV>`.
- Thứ tự theo (MSSV, đợt); trang trong bài giữ nguyên thứ tự.

**Bộ lấy mẫu:**
1. Danh sách trang = trang CVL trước, trang lớp sau.
2. Nhóm theo nhãn. Danh sách người viết là các nhãn sắp theo chữ.
3. rng = `default_rng(0)`.
4. Mỗi lô 64: chọn ngẫu nhiên 64 người viết (đều nhau, có lặp), mỗi người một trang ngẫu nhiên.
5. **Cắt crop từ mỗi trang được chọn:**
   1. Tỉ lệ s ~ U(0,8; 1,25), cạnh crop c = int(224/s). Đệm 0 nếu trang nhỏ hơn.
   2. Thử tối đa 10 vị trí ngẫu nhiên. Lấy vị trí đầu tiên có tỉ lệ mực ≥ 0,02; không có thì lấy crop nhiều mực nhất.
   3. Resize về 224 bằng INTER_AREA, nhị phân lại với ngưỡng > 64.
   4. Tăng cường: 20% nở 2×2, 20% co 2×2, 60% giữ nguyên.

**Thứ tự gọi ngẫu nhiên** (giữ đúng để tái hiện loss):
1. Mỗi lô gọi `ys = rng.integers(0, so_nguoi, 64)`.
2. Với từng y, theo thứ tự:
   1. `rng.integers(so_trang_cua_y)`;
   2. `rng.uniform(0.8, 1.25)`;
   3. mỗi lần thử vị trí: `rng.integers(0, H − c + 1)` rồi `rng.integers(0, W − c + 1)`;
   4. `rng.random()` cho tăng cường.

**Mô hình và loss:**
1. Gọi `torch.manual_seed(0)`.
2. Khởi tạo theo thứ tự:
   1. thân timm (pretrained ImageNet);
   2. `proj` (khởi tạo mặc định của PyTorch);
   3. ma trận lớp W (số người viết × 512), khởi tạo N(0; 0,01).
3. Tính logits = cos(embed, W) − m·one_hot.
4. Loss = cross_entropy(s·logits), với s = 30 và m = 0,25 (CosFace).

**Tối ưu:**
- AdamW hai nhóm: thân lr 1e-4; proj và W lr 1e-3; weight decay 1e-4.
- OneCycleLR: max_lr [1e-4, 1e-3], tổng 2.500 bước, pct_start 0,1.
- AMP fp16 với GradScaler, batch 64.
- Thứ tự mỗi bước:
  1. forward và tính loss trong autocast;
  2. `zero_grad(set_to_none=True)`;
  3. `scaler.scale(loss).backward()`;
  4. `scaler.step(opt)`;
  5. `scaler.update()`;
  6. `sched.step()`.

**Log:** loss trung bình mũ. Bước đầu, run = loss; các bước sau, run = 0,98·run + 0,02·loss. In ở bước 0, 500, 1000, 1500, 2000, 2499.

**Lưu:** checkpoint (mục 8.7) và manifest.

## 9. Kết hợp các mô hình và kết luận cuối

**Đầu vào:** với mỗi sinh viên kiểm tra được, z_M1, z_M2, z_M0 (và z_R0 nếu có). Mỗi z tính theo mục 8.13 với phân bố lớp của chính mô hình đó.

**Kết luận** (căn cứ ở mục 3.10):

| Điều kiện | Kết luận | Mức |
|---|---|---|
| z_M1 < −2 **và** z_M2 < −2 | `CÓ THỂ THI HỘ` | Rõ |
| Đúng một trong z_M1, z_M2 nhỏ hơn −2 | `CÓ THỂ THI HỘ` | Cần xem |
| Cả hai ≥ −2 | `Không thi hộ` | |
| Dưới 2 bài đủ chữ / chỉ 1 bài | `Không đủ chữ` / `Chỉ có 1 bài` | |

**M0 và R0:** chỉ in z và hạng trong lớp để tham khảo. **Không** làm đổi kết luận. Trong đo đạc, M0 không bắt thêm bộ giả nào ngoài những bộ M1 và M2 đã bắt. Với ngưỡng z < −2 riêng của nó, M0 quá thận trọng (chỉ bắt 34,7%).

**Bài lệch nhất và cặp thấp nhất:**
- In theo từng mô hình M1 và M2.
- Nếu hai mô hình chỉ ra bài lệch khác nhau, in cả hai và ghi "hai mô hình không thống nhất bài lệch".

**Giới hạn của quy tắc "M1 hoặc M2":** ở lớp này quy tắc không làm tăng báo nhầm (vẫn 1/41). Tuy vậy, về nguyên tắc nó có thể báo nhầm nhiều hơn khi dùng từng mô hình riêng, vì gộp phần đuôi của hai phân bố. Mức "Rõ" là để người duyệt ưu tiên.

**Lớp quá ít người** (dưới 10 bạn kiểm tra được): không kết luận; chỉ in điểm và thứ hạng của từng mô hình.

## 10. Giao thức đánh giá

### 10.1 Bộ thật và bộ giả

**Tập đầy đủ** (sinh từ chính thư mục lớp):
1. Với mỗi sinh viên kiểm tra được sv, theo thứ tự MSSV, gọi mine = các bài đủ chữ của sv.
2. **Bộ thật:** mine.
3. **Bộ giả:** với mỗi bài e trong mine và mỗi bài đủ chữ j của người khác **cùng đợt** với e, theo thứ tự danh sách bài, tạo bộ (mine bỏ e) + j.
4. **Loại:** `lop` nếu chủ của j có trong `chia_nua.csv`, ngược lại là `ngoai`. Không có file chia thì mọi bộ đều là `lop`.

**Tập chuẩn** (để so với các vòng trước): đọc `bo_cham_v5.json["chuan"]`.
- Mỗi phần tử có dạng `{y, loai, sv, docs: [[MSSV, đợt], ...]}`.
- Chỉ dùng bài đủ chữ. Bộ còn dưới 2 bài thì bỏ.

**Cách chấm mọi bộ:** theo mục 8.12, với sv là chủ bộ (tên đang ghi). Mô hình chọn theo mục 8.14 với sv đó.

### 10.2 Chỉ số

Gọi g là điểm các bộ thật (sắp tăng dần), f là điểm các bộ giả.

| Chỉ số | Cách tính |
|---|---|
| Bắt khi nhầm k/41 (k = 1, 3) | Số f < g[k], chỉ số từ 0, so sánh chặt |
| z < −2 | τ = median(g) − 2·1,4826·median(\|g − median(g)\|); nhầm = số g < τ; bắt = số f < τ |
| AUROC | `roc_auc_score([0]·len(g) + [1]·len(f), −[g, f])` |
| Quy tắc kết hợp | Mỗi bộ có cờ báo của M1 và M2 (z < −2 theo phân bố bộ thật của từng mô hình). Đếm nhầm/bắt cho "hoặc", "và", và các quy tắc ở mục 3.10. |

**Bootstrap theo sinh viên:**
1. Lấy lại 41 chủ bộ có lặp, 300 lần, `default_rng(0)`.
2. Mỗi chủ bộ có trọng số bằng số lần được chọn, áp cho bộ thật và mọi bộ giả của bạn đó.
3. Báo khoảng 2,5–97,5% của chênh lệch theo cặp giữa hai cấu hình.

**Chấm chéo kiểu vòng 4** (tuỳ chọn): ngưỡng là bộ thật thứ int(0,075·n) của nửa này, áp lên nửa kia, rồi cộng kết quả hai chiều.

### 10.3 Những gì `evaluate` phải chấm

| Cấu hình | Vai trò |
|---|---|
| M1, VLAD + emb, E-SVM, LOO | ra kết luận |
| M2, VLAD + emb, E-SVM, LOO | ra kết luận |
| M0, VLAD + emb, E-SVM, LOO | tham khảo |
| M1, M0 chỉ VLAD | kiểm tra nhánh VLAD |
| M1 hoặc M2; M1 và M2; ít nhất 1 trong 3; ít nhất 2 trong 3 | quy tắc kết hợp |
| R0 (nếu có) | tham khảo |

Thêm hai chỉ số chẩn đoán:
- số bộ giả chỉ M1 bắt / chỉ M2 bắt / cả hai cùng bắt;
- tỉ lệ bắt tách theo việc người viết giả đã hay chưa được mô hình học.

### 10.4 Đọc số cho đúng

- **"Nhầm 1/41"** là 1 trong 41 bộ thật bị báo. Ở lớp này đó là bộ của SV 24020607, vì đánh giá coi mọi bộ thật là thật. Tỉ lệ báo nhầm ngoài đời chưa đo được.
- **Ngưỡng z < −2 và quy tắc kết hợp** được chọn khi đã nhìn chính dữ liệu này, nên có thiên lệch chọn.
- **Nhiễu:**
  - Với 41 bộ thật, chênh lệch khoảng 5% là nhiễu.
  - Dạy lại ở code hoặc môi trường khác có thể lệch khoảng 8/235 bộ.
  - Cùng code, cùng seed, cùng môi trường thì ra y hệt.
- **Bài giả mô phỏng** là chữ tự nhiên của bạn cùng lớp, không phải người cố bắt chước.

## 11. Kiến trúc code đề xuất

### 11.1 Cây thư mục

```
thiho/
├── pyproject.toml              # gói "thiho"; entry point: thiho = thiho.cli:main
├── README.md                   # cài đặt, 3 lệnh, cách chạy trên Kaggle
├── configs/
│   └── default.yaml            # toàn bộ tham số mục 7
├── src/thiho/
│   ├── __init__.py
│   ├── config.py               # YAML -> dataclass Config (frozen); ghi vào run.json
│   ├── cli.py                  # 3 lệnh con: train / check / evaluate
│   ├── data/
│   │   ├── class_folder.py     # quét thư mục lớp -> list[ExamRef], gom _trangN, đặt seed (8.1)
│   │   ├── render.py           # PDF/ảnh -> ảnh xám 200 dpi
│   │   └── splits.py           # đọc chia_nua.csv, sinh chia_4_phan.csv theo md5 (8.14)
│   ├── preprocess/
│   │   ├── align.py            # ô đen góc, kiểm tra hình học, warp (8.2)
│   │   ├── sheet_type.py       # Hough -> gop / tuluan / tracnghiem (8.3)
│   │   ├── crop.py             # vùng bài làm, vùng tên, trang không căn được (8.4)
│   │   ├── binarize.py         # nhị phân, xoá dòng kẻ, đếm nét (8.5)
│   │   └── exam.py             # ExamRef -> Exam (8.6)
│   ├── model/
│   │   ├── network.py          # WriterNet + đầu CosFace (8.7, 8.15)
│   │   ├── checkpoint.py       # lưu/nạp .pth + manifest; assert không rò rỉ
│   │   └── registry.py         # danh mục mô hình M0/M1/M2/R0: backbone, tầng token, cách chia, vai trò
│   ├── features/
│   │   ├── windows.py          # cửa sổ 224/112, mặt nạ ô có mực (8.8)
│   │   ├── extract.py          # token + embedding, lấy mẫu token theo seed (8.8)
│   │   ├── vlad.py             # k-means 32 trên tập mốc + mã hoá VLAD (8.9)
│   │   └── cache.py            # cache theo (hash trọng số, hash file bài, seed)
│   ├── scoring/
│   │   ├── pool.py             # tập mốc, cohort (8.10)
│   │   ├── esvm.py             # chuẩn hoá, Gram, E-SVM, điểm cặp, hằng số thang (8.11)
│   │   ├── routing.py          # chọn trọng số theo phần dạy chéo (8.14)
│   │   ├── set_score.py        # LOO, bài lệch nhất, cặp thấp nhất (8.12)
│   │   ├── decision.py         # z theo lớp cho từng mô hình (8.13)
│   │   └── consensus.py        # kết hợp M1, M2 -> kết luận + mức; M0/R0 tham khảo (9)
│   ├── pipeline.py             # MỘT luồng dùng chung cho check và evaluate
│   ├── evaluation/
│   │   ├── trial_sets.py       # tập đầy đủ, đọc tập chuẩn (10.1)
│   │   ├── metrics.py          # bắt @ nhầm k, z < -2, AUROC, quy tắc kết hợp (10.2)
│   │   └── bootstrap.py        # KTC theo sinh viên (10.2)
│   ├── training/
│   │   ├── cvl.py              # tải, giải nén, tiền xử lý CVL (8.15)
│   │   ├── class_pages.py      # trang bài làm của các sinh viên được học
│   │   ├── sampler.py          # crop + tăng cường, đúng thứ tự gọi ngẫu nhiên (8.15)
│   │   └── trainer.py          # vòng lặp CosFace, AMP, OneCycle, log loss
│   └── report/
│       ├── tables.py           # ket_qua.csv, results.csv, summary.md
│       └── html.py             # bao_cao.html (ảnh nhúng base64)
├── tests/
│   ├── unit/                   # không cần dữ liệu thật (12.1)
│   └── acceptance/             # cần dữ liệu thật + GPU, @pytest.mark.data (12.2)
├── notebooks/
│   └── kaggle_chay.ipynb       # cài gói, assert GPU, gọi lệnh
└── (không commit) data/  weights/  outputs/  .cache/
```

### 11.2 Kiểu dữ liệu và hàm chính

```python
@dataclass(frozen=True)
class ExamRef:                     # một bài trước khi xử lý
    student: str                   # tên thư mục, vd "24020607_HoangTuanPhuc"
    mssv: str                      # "24020607"
    session: str                   # "buoi8"
    files: tuple[Path, ...]
    seed: int                      # chỉ số trong danh sách bài đã sắp (8.1)

@dataclass
class Exam:                        # sau tiền xử lý
    ref: ExamRef
    pages: list[np.ndarray]        # ảnh nhị phân vùng bài làm, uint8 0/255
    strokes: int
    usable: bool                   # strokes >= 80
    preview: np.ndarray | None     # ảnh xám vùng bài làm trang đầu (hiển thị)
    header: np.ndarray | None      # ảnh xám vùng tên (chỉ hiển thị)
    sheet_types: list[str]
    notes: list[str]

@dataclass(frozen=True)
class ModelSpec:                   # một mục trong registry
    name: str                      # "M0" | "M1" | "M2" | "R0"
    backbone: str                  # "convnext_tiny.fb_in1k" | "resnet50.a1_in1k"
    token_layer: str               # "stages[2]" | "layer3"
    split: str                     # "none" | "half" | "fold4"
    role: str                      # "quyet_dinh" | "tham_khao"

def scan_class(root: Path) -> list[ExamRef]
def load_exam(ref: ExamRef, cfg: Config) -> Exam
def extract(exams, weights: LoadedWeights, cfg) -> ExamFeatures          # .tokens: list[np.ndarray], .emb: (n, 512)
def build_scorer(exams, feats_by_weight: dict[str, ExamFeatures], pool: np.ndarray,
                 router: Router, cfg) -> PairScorer                      # .score(i, j, claimed) -> float
def score_set(scorer, idx: list[int], claimed: str) -> SetResult         # score, deviant, lowest_pair, pairs
def class_z(results: dict[str, SetResult], cfg) -> dict[str, float]      # z từng sinh viên của 1 mô hình
def combine(z_by_model: dict[str, dict[str, float]], statuses, cfg) -> list[Verdict]   # mục 9
def make_trial_sets(exams, split: dict | None) -> list[TrialSet]         # y, loai, claimed, idx
def evaluate(scorers: dict[str, PairScorer], sets) -> Metrics
```

`pipeline.py` có đúng một hàm `prepare(class_dir, model_weights, pool_mode, cfg)`, trả về `(exams, scorers_by_model)`. Cả `check` và `evaluate` đều gọi hàm này; `evaluate` chỉ thêm bước sinh bộ và tính chỉ số.

### 11.3 Lệnh

```bash
# Dạy (bắt buộc GPU)
thiho train --model m0 --out weights/m0_cvl.pth
thiho train --model m2 --fold 0 --class-dir data/data_thi --split data/chia_nua.csv --out weights/m2_tru_0.pth
#   ... lặp lại với --fold 1, 2, 3
thiho train --model m1 --half dev --class-dir data/data_thi --split data/chia_nua.csv --out weights/m1_hoc_dev.pth   # tuỳ chọn, đã có E1

# Chạy thật
thiho check data/data_thi --split data/chia_nua.csv \
    --m1 weights/m1_hoc_dev.pth weights/m1_hoc_test.pth \
    --m2 weights/m2_tru_0.pth weights/m2_tru_1.pth weights/m2_tru_2.pth weights/m2_tru_3.pth \
    --m0 weights/m0_cvl.pth [--r0 weights/r0_cvl.pth] --out outputs/lop_AIT2004_2

# Tự chấm trên bộ nhãn chéo
thiho evaluate data/data_thi --split data/chia_nua.csv --m1 ... --m2 ... --m0 ... \
    [--standard-sets data/bo_cham_v5.json] [--pool all|split] [--bootstrap 300] --out outputs/danh_gia
```

- Dùng E1 trực tiếp với `--m1` được, miễn có manifest đi kèm.
- `--split` là tuỳ chọn; lớp mới không cần.
- Thiếu một mô hình ra kết luận (M1 hoặc M2) thì kết luận chỉ dựa trên mô hình còn lại, và báo cáo phải ghi rõ điều đó.

### 11.4 Đầu ra

**Lệnh `check`**

`ket_qua.csv` (UTF-8 có BOM để mở bằng Excel; số dùng dấu chấm thập phân). Các cột:

| Nhóm | Cột |
|---|---|
| Định danh | `sinh_vien`, `mssv`, `so_bai`, `so_bai_du_chu` |
| Kết luận | `ket_luan`, `muc` (Rõ / Cần xem / trống), `so_mo_hinh_bao` (0–2) |
| Điểm | `z_M1`, `z_M2`, `z_M0` (và `z_R0` nếu có); `hang_M1`, `hang_M2`, `hang_M0` |
| Bài nghi vấn | `bai_lech_nhat_M1`, `bai_lech_nhat_M2`, `cap_thap_nhat_M1`, `diem_bo_M1`, `diem_bo_M2` |
| Chi tiết | `diem_tung_cap_M1` (vd `buoi2-buoi8: -8.75; buoi2-giuaki: -4.20; buoi8-giuaki: -9.07`) |
| Khác | `trong_so_dung` (vd `m1_hoc_test; m2_tru_0`), `ghi_chu` |

`bao_cao.html` (một file, ảnh nhúng base64), gồm:
1. **Đầu trang:** lớp, thời gian, các mô hình đã chạy, ngưỡng từng mô hình (τ, trung vị, MAD), số sinh viên mỗi loại kết luận.
2. **"Cách đọc"** (2–3 câu):
   - điểm càng thấp càng khác nhau;
   - z là mức lệch so với phần đông lớp;
   - dưới −2 thì mô hình đó báo;
   - "Rõ" là cả hai mô hình cùng báo.
3. **Bảng sinh viên**, sắp theo thứ tự:
   1. `CÓ THỂ THI HỘ` (Rõ trước, rồi Cần xem);
   2. `Không đủ chữ`;
   3. `Không thi hộ`, z_M1 tăng dần;
   4. `Chỉ có 1 bài`.

   Mỗi dòng có z của từng mô hình, ô nào < −2 thì tô đỏ.
4. **"Cần xem lại":** với mỗi bạn bị báo hoặc không đủ chữ, đặt cạnh nhau ảnh vùng bài làm và vùng tên của từng bài, đánh dấu bài lệch nhất theo từng mô hình.
5. **"Giống nhau nhất":** 3 bạn có z_M1 cao nhất, để người duyệt có mốc so.

`run.json`: cấu hình, phiên bản thư viện, thiết bị, hash trọng số, trung vị/MAD/τ từng mô hình, số bạn kiểm tra được, chế độ tập mốc.

**Lệnh `evaluate`**
- `results.csv`: mỗi dòng ở mục 10.3 là một dòng; các cột như Phụ lục A, cộng số đếm thô.
- `summary.md`.
- `diem_bo_that.csv`: điểm bộ và z của 41 bộ thật cho từng mô hình.
- `bootstrap.csv` (nếu có yêu cầu).
- `run.json`.

## 12. Kiểm thử và số tham chiếu để tự kiểm chứng

### 12.1 Test đơn vị (không cần dữ liệu thật)

| Phần | Test |
|---|---|
| `align` | Trang tổng hợp có 4 ô đen đúng vị trí: căn được, 4 ô về đúng toạ độ đích (sai số ≤ 2 px). Bỏ 1 góc: vẫn căn được bằng affine. Ô đen giả sai hình học: trả về None. |
| `crop` | Ảnh dọc không có ô đen: bỏ 22% trên, có ghi chú. Ảnh ngang: resize về ngang 1387. |
| `binarize` | Dòng kẻ ngang dài bị xoá, chữ còn. k khối 6×6 rời nhau cho đúng k nét; khối 4×4 không tính là nét. |
| `windows` | Ảnh 300×500: y ∈ {0, 76}, x ∈ {0, 112, 224, 276}, tức 8 ứng viên. Cùng cỡ mà trắng trơn: vẫn trả về 4 cửa sổ. Ô có đúng 10 điểm mực được giữ; 9 điểm thì bị bỏ. |
| `extract` | Cùng seed thì cùng mẫu token. Số token ≤ 2000. Token đã chuẩn hoá L2. |
| `vlad` | Ra 32 × C chiều, chuẩn L2 = 1. |
| `esvm` | S(i, j) = S(j, i). Cohort không chứa bài của sv, bài cùng đợt với i, hay chính i. |
| `set_score` | LOO và argmin đúng với ma trận tự đặt. Bộ 2 bài: điểm bộ = điểm cặp. |
| `decision` | med, MAD, τ, z khớp tính tay. Dưới 10 bạn thì không kết luận. |
| `consensus` | (−2,5; −2,1) → Rõ; (−2,5; −1,0) → Cần xem; (−1,9; −1,9) → Không thi hộ. z_M0 rất thấp không làm đổi kết luận. Thiếu M2 thì kết luận theo M1, có ghi chú. |
| `splits` | 42 MSSV ra 4 nhóm cỡ 11/11/10/10, khớp Phụ lục C. |
| `trial_sets` | Lớp giả 5 bạn × 3 đợt: 5 bộ thật, 60 bộ giả. Bài giả luôn cùng đợt với bài bị thay. |
| `routing` | M1: nửa dev → `hoc_test`. M2: nhóm g → `m2_tru_g`. Ngoài danh sách → `m1_hoc_dev`, `m2_tru_0`. Chấm bằng mô hình đã học sinh viên đó thì assert phải báo lỗi. |
| `train` | Không có CUDA: dừng với thông báo rõ. Smoke 3 bước trên GPU: token (2, 196, 384), lưới (14, 14), embedding (2, 512). |

### 12.2 Số tham chiếu (cần dữ liệu thật)

**A. Tiền xử lý.** Phải khớp tuyệt đối nếu render bằng `pdftoppm` 200 dpi. Nếu dùng PyMuPDF, tổng số nét được lệch ±1%.
- 48 sinh viên; 131 bài (buoi2 43, buoi8 41, giuaki 47); 239 trang.
- Loại phiếu theo trang: gộp 43, trắc nghiệm 87, tự luận 107, không căn được 2 (giữa kì của SV 24021975).
- 152 trang có vùng bài làm chứa mực.
- Tổng nét 52.879 (buoi2 10.536; buoi8 10.316; giuaki 32.027).
- Đúng 8 bài ít chữ như mục 2.3.
- 41 bạn kiểm tra được; 5 không đủ chữ; 2 chỉ có 1 bài.

**B. Bộ đánh giá.**
- Tập đầy đủ: 41 bộ thật, 4.644 bộ giả (4.410 `lop`, 234 `ngoai`).
- Tập chuẩn: 42 bộ thật, 238 bộ giả (158 `lop`, 80 `ngoai`). Chấm được 41 thật / 235 giả.
- Chia 4 phần khớp Phụ lục C.

**C. M1 với trọng số E1, `--pool split`.** Vòng 5 và vòng 6 đã cho các số này giống hệt nhau.

| Chỉ số | Giá trị |
|---|---|
| Chuẩn: bắt khi nhầm 1 / nhầm 3 | 221 / 223 (trên 235); AUROC 0,9783; z < −2: nhầm 1, bắt 210 |
| Đầy đủ: bắt khi nhầm 1 / nhầm 3 | 4.440 (95,6%) / 4.565 (98,3%); AUROC 0,98724 |
| Đầy đủ: z < −2 | trung vị −5,002; MAD 1,422; τ −7,847; nhầm 1 (SV 24020607); bắt 4.245 (91,4%) |
| M1 chỉ VLAD | chuẩn 202 / 227; đầy đủ 4.165 / 4.618; AUROC 0,98898; z < −2: nhầm 0, bắt 3.017 |
| Rò rỉ (z < −2) | người viết giả đã được học 91,1% (n = 2.258); chưa được học 91,7% (n = 2.386) |
| Lớp thật | SV 24020607: −8,983, z −2,80 (bảng ở mục 4) |

Dung sai:
- đếm trên tập chuẩn ±3;
- phần trăm trên tập đầy đủ ±0,3 điểm;
- AUROC ±0,002;
- điểm ±0,05.

Lệch lớn hơn mức này thì gần như chắc chắn là có lỗi.

**D. M0 dạy lại** (công thức mục 8.15, seed 0, timm 1.0.30, T4).

Loss trung bình mũ đã lặp lại y hệt trong 3 lần chạy (vòng 4, 5, 6):

| Bước | 0 | 500 | 1000 | 1500 | 2000 | 2499 |
|---|---|---|---|---|---|---|
| Loss | 14,268 | 6,204 | 3,694 | 2,590 | 2,070 | 1,874 |

| Cấu hình | Chuẩn: nhầm 1 / nhầm 3 | Đầy đủ: nhầm 1 / nhầm 3 | AUROC đầy đủ | z < −2 |
|---|---|---|---|---|
| VLAD + emb | 211 / 223 | 4.213 (90,7%) / 4.529 (97,5%) | 0,98021 | nhầm 0, bắt 1.613 |
| VLAD | 210 / 225 | 4.259 (91,7%) / 4.557 (98,1%) | 0,99240 | nhầm 0, bắt 1.973 |

Lớp thật: SV 24020607 thấp nhất với M0 (z −1,88).

Dung sai:
- Nếu loss khớp tới 2 chữ số thập phân, các chỉ số phải khớp như mục C.
- Nếu GPU hoặc thư viện khác: loss cuối trong 1,874 ± 0,1; tập chuẩn ±8 bộ; tập đầy đủ ±3 điểm phần trăm; AUROC ±0,01.

**E. M2 dạy lại** (4 lần, cùng công thức, dữ liệu lớp cắt theo mục 8.4–8.5). M2 mới chạy một lần ở vòng 6, nhưng dùng đúng luồng tiền xử lý này nên có thể tái hiện.

Loss từng phần:

| File | 0 | 500 | 1000 | 1500 | 2000 | 2499 |
|---|---|---|---|---|---|---|
| `m2_tru_0` (341 người viết, 1.700 trang) | 14,046 | 6,530 | 3,949 | 2,855 | 2,317 | 2,200 |
| `m2_tru_1` (341, 1.708) | 14,039 | 6,479 | 3,924 | 2,936 | 2,411 | 2,215 |
| `m2_tru_2` (342, 1.709) | 14,100 | 6,506 | 4,018 | 2,910 | 2,355 | 2,174 |
| `m2_tru_3` (342, 1.708) | 14,098 | 6,444 | 3,955 | 2,904 | 2,251 | 2,188 |

| Cấu hình | Chuẩn: nhầm 1 / nhầm 3 | Đầy đủ: nhầm 1 / nhầm 3 | AUROC đầy đủ | z < −2 |
|---|---|---|---|---|
| VLAD + emb | 211 / 228 | 4.178 (90,0%) / 4.572 (98,4%) | 0,98402 | nhầm 1, bắt 4.041 (87,0%) |
| VLAD | 184 / 217 | 3.813 / 4.436 | 0,98481 | nhầm 0, bắt 3.216 |

Lớp thật (luồng đánh giá): SV 24020607 z −2,73; kế tiếp 24020426 z −1,91.

Dung sai: như mục D.

**F. (Tuỳ chọn) Dạy lại M1 từ đầu, và R0.**
- **M1:** không có số khớp tuyệt đối, vì E1 học từ ảnh cắt sẵn của bộ test cũ, còn bản dạy lại học từ ảnh cắt bằng luồng mục 8.4. Chấp nhận nếu đạt cả bốn điều kiện:
  - đầy đủ, nhầm 3: ≥ 97,0%;
  - AUROC đầy đủ ≥ 0,980;
  - z < −2: nhầm ≤ 2/41;
  - SV 24020607 thấp nhất lớp.

  Dù đạt, vẫn giữ E1 làm mặc định vì đó là trọng số đã được đo.
- **R0:** chỉ báo số đo, không có ngưỡng đạt; luôn ở vai trò tham khảo.

**G. Kết hợp** (`--pool split`; M1 = E1; M2 và M0 dạy lại đạt mục D, E). Kỳ vọng khớp mục 3.10:

| Quy tắc | Đầy đủ (nhầm · bắt) | Chuẩn (nhầm · bắt) |
|---|---|---|
| M1 hoặc M2 | 1/41 · 4.296 (92,5%) | 1/41 · 215/235 |
| M1 và M2 | 1/41 · 3.990 (85,9%) | 1/41 · 200/235 |
| Ít nhất 1 trong 3 | 1/41 · 4.296 | 1/41 · 215/235 |

- Chỉ M1 bắt 255 bộ; chỉ M2 bắt 51; M0 không bắt thêm bộ nào.
- Lớp thật: chỉ SV 24020607 bị báo, ở mức Rõ (z_M1 −2,80; z_M2 −2,73; z_M0 −1,88).

**H. Chạy thật** (`check`, `--pool all`).
- **Kết luận dự kiến:** `CÓ THỂ THI HỘ` 1 (SV 24020607, mức Rõ); `Không thi hộ` 40; `Không đủ chữ` 5; `Chỉ có 1 bài` 2.
- **SV 24020607:** bài lệch nhất buổi 8; cặp thấp nhất buổi 8 ↔ giữa kì. z_M1 trong khoảng [−2,9; −2,3]; chương trình cũ cho −2,40.
- **Bạn sát ngưỡng nhất** là 24020426 (z_M2 −1,91 ở luồng đánh giá). Nếu với `--pool all` bạn này sang mức "Cần xem" thì vẫn chấp nhận, nhưng phải ghi lại trong `TAI_HIEN.md`. Mọi bạn khác phải ở `Không thi hộ`.
- Ghi cả kết quả chạy với `--pool split` để thấy mức nhạy theo tập mốc.

### 12.3 Hoàn thành khi

- Mọi test ở mục 12.1 qua.
- A–E, G, H đạt; F nếu có làm.
- Chạy `check` hai lần cho cùng `ket_qua.csv`.
- `TAI_HIEN.md` đầy đủ.
- README đủ để người khác chạy lại trên Kaggle.

## 13. Những thứ không dựng lại

| Đã thử | Lý do bỏ |
|---|---|
| WriteViT mức từ (mục 3.2) | Phụ thuộc nội dung; không ở mức bài thi |
| Hinge / hướng nét / run-length cổ điển | Kém xa mạng nơ-ron (mục 3.4) |
| Mô hình có sẵn: ResNet, VGG, VATr, CLIP, DINOv2 | Kém mạng dạy trên CVL khoảng 10% (mục 3.5) |
| s-norm | Exemplar-SVM hơn ở mọi mô hình (mục 3.7) |
| Quy tắc cặp thấp nhất | LOO tốt hơn (Phụ lục A) |
| Ngưỡng tuyệt đối τ | Không mang sang được giữa các luồng (mục 3.9) |
| Dùng cả trang; thêm phần tên vào điểm | Nhiễu, hoặc lộ đáp án (mục 3.8) |
| Chuẩn hoá độ dày nét, giả lập máy quét, ConvNeXt-small, 5.000 bước, gộp tất cả | Không giúp (mục 3.7) |
| Ghép điểm (M0+M1, …); ghép đặc trưng hình dạng nét | Hơn trong nhiễu; tụt mạnh với z < −2 (Phụ lục A) |
| Trung bình z của nhiều mô hình | Kém quy tắc "M1 hoặc M2" (mục 3.10) |
| Bộ phân loại logistic trên đặc trưng bộ bài (PL) | Như dòng ghép điểm |
| Chuẩn hoá theo cặp đợt; lọc bài ít chữ chặt hơn | Không giúp (mục 3.8) |
| IAM | Chưa từng chạy (cần đăng ký) |
| Chấm thử bằng thư mục `bai_that/` + `bai_gia/` | Thay bằng `evaluate`, tự sinh bộ từ lớp |
| Hiển thị "% giống"; điểm phần tên để tham khảo | Gây hiểu nhầm; chưa kiểm chứng được |

## 14. Các bẫy đã gặp

1. **Dạy trên CPU.** "Save & Run All" trên Kaggle chạy trong một phiên mới. Chưa chọn Accelerator là GPU thì máy chạy CPU 12 giờ rồi bị cắt. Phải assert GPU ngay đầu.
2. **Ngưỡng tuyệt đối.** Thang điểm xê dịch khi tập mốc, seed hay hằng số thang thay đổi. Chỉ dùng z theo lớp, và chỉ một luồng.
3. **Phần tên lộ nhãn** khi đánh giá nhãn chéo, vì bài giả mang tên người khác. Không đưa phần tên vào điểm.
4. **Đếm nét trên ảnh đã phóng to** bị thổi phồng. Phải đếm ở 200 dpi, nét là thành phần ≥ 30 px.
5. **Ô đen giả trên ảnh cắt sẵn** làm căn trang sai. Cần bước kiểm tra hình học ở mục 8.2.
6. **Vùng tên của phiếu gộp** từng bị cắt thiếu. Dùng đúng toạ độ ở mục 7.
7. **Trang mất góc** do quét lệch: dùng nhánh dự phòng bỏ 22% phía trên.
8. **Bộ nhớ.** Đừng gọi `np.mean` trên danh sách ảnh trang lớn; dùng tổng cộng dồn.
9. **Máy quét buổi 8.** Cặp có buổi 8 cho điểm thấp hơn (mục 4). Báo cáo cần ghi chú điều này.
10. **Người thi hộ làm 2/3 bài.** Khi đó "bài lệch nhất" có thể chỉ vào bài THẬT. Kết luận cả bộ vẫn đúng hướng, nhưng người duyệt phải xem mọi bài.
11. **Sinh viên ngoài file chia.** Chưa mô hình nào học chữ của họ. Quyết định theo manifest, không đoán theo tên file.
12. **Chênh lệch nhỏ.** Dưới khoảng 5% (khoảng 8/235 bộ) là nhiễu. Đừng tối ưu theo chúng.
13. **Suy luận CPU khác GPU.** Cùng trọng số, SV 24020607 được −8,91 trên CPU (fp32) và −9,14 trên GPU (fp16). Chạy thật và đánh giá nên dùng cùng loại thiết bị, và ghi thiết bị vào `run.json`.
14. **Một mô hình riêng lẻ ở vùng sát ngưỡng không đáng tin.** Bạn đứng thứ hai mỗi mô hình một khác (mục 4). Vì vậy dùng nhiều mô hình và báo theo mức.
15. **Người dùng khó hiểu.** Điểm dạng "% giống" và nhiều thước đo trộn lẫn từng gây khó hiểu. Chỉ dùng điểm, z, mức, và một thước đo đếm "bắt / nhầm".

## 15. Giới hạn và hướng mở

**Giới hạn:**
- **Bài giả chưa thật.** Bài giả trong đánh giá là chữ tự nhiên của người khác; chưa thử người cố bắt chước chữ.
- **Ít bộ thật.** Chỉ có 41 bộ thật nên độ chính xác đo được có sai số khoảng ±5%, và chưa có ca thi hộ đã xác minh.
- **Giả định của ngưỡng theo lớp.** Phần đông lớp phải là bài thật, và lớp cần ít nhất 10 bạn kiểm tra được.
- **Các mô hình giống nhau.** M0, M1, M2 cùng kiến trúc nên tương quan cao (0,85–0,97). Đa dạng giữa chúng còn hạn chế. R0 (ResNet50) là cách thêm đa dạng nhưng chưa được đo.
- **Bạn không kiểm tra được.** 7/48 bạn: 5 bạn có bài gần như để trắng (12–40 nét), 2 bạn chỉ có 1 bài.
- **Lớp mới chưa thử.** Các mô hình chưa học ai ở lớp mới, nên tình huống giống cách đã đánh giá, nhưng chưa có số đo.

**Hướng mở** (không làm trong bản dựng lại này):
- **So phần họ tên, MSSV, chữ ký.** Nội dung giống nhau ở mọi bài và người thi hộ buộc phải tự viết. Đây cũng là cách duy nhất để kiểm tra các bạn có bài làm quá ít chữ.
  - Hiện chưa đánh giá được, vì bài giả trong bộ thử mang tên người khác; cần vài người viết thử tên của bạn khác.
  - Với đặc trưng hiện có, so riêng phần tên chỉ bắt 43%.
- **Bộ thử bắt chước chữ:** có người cố tình bắt chước chữ của bạn khác.
- **Ghi lại kết quả người duyệt** (đúng hay nhầm) cho mỗi ca bị báo. Đây là dữ liệu đánh giá thật, có được trong quá trình dùng.

---

## Phụ lục A. Bảng kết quả vòng 6 (19 cấu hình, chạy GPU)

Tập mốc kiểu vòng 6 (`split`).

**Ký hiệu:**
- M0 = CVL; M1 = CVL + nửa lớp; M2 = CVL + 3/4 lớp.
- HD = đặc trưng hình dạng nét.
- A+B = cộng điểm hai cấu hình.
- PL[..] = bộ phân loại logistic trên đặc trưng bộ bài.

| Cấu hình | Số người lớp khi dạy | Chuẩn: nhầm 1 | Chuẩn: nhầm 3 | Đầy đủ: nhầm 1 | Đầy đủ: nhầm 3 | Đầy đủ: z < −2 (nhầm · bắt) | AUROC |
|---|---|---|---|---|---|---|---|
| PL[M2] | – | 227 | 229 | 97,5% | 99,2% | 1/41 · 69,5% | 0,981 |
| M0+M1, VLAD+emb, E-SVM, LOO | – | 221 | 227 | 96,6% | 98,9% | 1/41 · 71,7% | 0,985 |
| M1+HD, VLAD+emb, E-SVM, LOO | – | 221 | 225 | 96,4% | 98,8% | 1/41 · 84,9% | 0,984 |
| PL[M1] | – | 221 | 224 | 96,4% | 98,4% | 1/41 · 83,6% | 0,981 |
| M2+HD, VLAD+emb, E-SVM, LOO | – | 220 | 228 | 96,1% | 98,3% | 1/41 · 85,1% | 0,982 |
| PL[M0] | – | 219 | 225 | 95,7% | 98,3% | 1/41 · 61,0% | 0,978 |
| **M1, VLAD+emb, E-SVM, LOO** | 21 | **221** | **223** | **95,6%** | **98,3%** | **1/41 · 91,4%** | **0,987** |
| M1+M2, VLAD+emb, E-SVM, LOO | – | 219 | 226 | 95,3% | 98,4% | 1/41 · 88,9% | 0,986 |
| M0+HD, VLAD+emb, E-SVM, LOO | – | 219 | 224 | 94,7% | 97,6% | 1/41 · 69,9% | 0,979 |
| M1, VLAD+emb, E-SVM, cặp thấp nhất | 21 | 218 | 223 | 94,1% | 97,0% | 1/41 · 70,4% | 0,986 |
| M0+M2, VLAD+emb, E-SVM, LOO | – | 215 | 227 | 92,8% | 98,8% | 1/41 · 74,7% | 0,984 |
| M2, VLAD+emb, E-SVM, cặp thấp nhất | 32 | 214 | 225 | 92,2% | 97,4% | 1/41 · 78,2% | 0,985 |
| M0, VLAD, E-SVM, LOO | 0 | 210 | 225 | 91,7% | 98,1% | 0/41 · 42,5% | 0,992 |
| **M0, VLAD+emb, E-SVM, LOO** | 0 | **211** | **223** | **90,7%** | **97,5%** | **0/41 · 34,7%** | **0,980** |
| **M2, VLAD+emb, E-SVM, LOO** | 32 | **211** | **228** | **90,0%** | **98,4%** | **1/41 · 87,0%** | **0,984** |
| M1, VLAD, E-SVM, LOO | 21 | 202 | 227 | 89,7% | 99,4% | 0/41 · 65,0% | 0,989 |
| M2, VLAD, E-SVM, LOO | 32 | 184 | 217 | 82,1% | 95,5% | 0/41 · 69,3% | 0,985 |
| M0, VLAD+emb, E-SVM, cặp thấp nhất | 0 | 188 | 219 | 81,9% | 93,9% | 0/41 · 21,1% | 0,971 |
| HD riêng, E-SVM, LOO | 0 | 135 | 172 | 59,8% | 78,1% | 1/41 · 41,9% | 0,935 |

Các dòng in đậm là ba mô hình được dựng lại.

## Phụ lục B. Định dạng file

**`chia_nua.csv`**
```
mssv,nua
22027538,test
23020419,dev
...   (42 dòng: 22 dev, 20 test)
```

**`chia_4_phan.csv`** (agent tự sinh theo mục 8.14, phải khớp Phụ lục C)
```
mssv,nhom
23020761,0
...
```

**`bo_cham_v5.json`**
```json
{"nua": {"22027538": "test", "...": "..."},
 "chuan": [
   {"y": 0, "loai": "that", "sv": "22027538", "docs": [["22027538","buoi2"], ["22027538","buoi8"], ["22027538","giuaki"]]},
   {"y": 1, "loai": "ngoai", "sv": "22027538", "docs": [["22027538","buoi8"], ["22027538","giuaki"], ["23020435","buoi2"]]},
   ...
 ]}
```
Gồm 280 bộ: 42 thật, 158 giả `lop`, 80 giả `ngoai`. Trong đó 245 bộ có 3 bài và 35 bộ có 2 bài.

**Manifest checkpoint** (ví dụ `m2_tru_0.json`):
```json
{"ten": "m2_tru_0", "mo_hinh": "M2", "backbone": "convnext_tiny.fb_in1k", "tang_token": "stages[2]", "emb_dim": 512,
 "du_lieu": {"cvl": {"so_nguoi": 310, "so_trang": 1602},
             "lop": {"cach_chia": "fold4", "nhom_cham": "0", "mssv_da_hoc": ["22027538", "..."]}},
 "cong_thuc": {"steps": 2500, "batch": 64, "cosface_s": 30, "cosface_m": 0.25, "seed": 0},
 "loss_cuoi": 2.200, "nguon": "dạy lại theo đặc tả", "sha256_pth": "..."}
```
- M0, R0: `"lop": null`.
- E1 (`m1_hoc_dev`): `"lop": {"cach_chia": "half", "nua_da_hoc": "dev", "mssv_da_hoc": [22 MSSV nửa dev]}`, `"nguon": "vòng 4, ảnh bài làm cắt sẵn của bộ test"`.

## Phụ lục C. Chia 4 phần cho M2

Quy tắc ở mục 8.14. Cỡ 4 nhóm: 11 / 11 / 10 / 10.

| Nhóm | MSSV |
|---|---|
| 0 | 23020761, 24020416, 24020426, 24020493, 24020546, 24020564, 24020607, 24020612, 24020672, 24020676, 24020682 |
| 1 | 22027538, 23021845, 24020385, 24020457, 24020542, 24020555, 24020559, 24020596, 24020678, 24021896, 24021941 |
| 2 | 23020896, 24020423, 24020447, 24020464, 24020483, 24020623, 24020655, 24020671, 24021828, 24021870 |
| 3 | 23020419, 24020372, 24020409, 24020489, 24020494, 24020563, 24020602, 24020604, 24021266, 24021879 |

Ví dụ: SV 24020607 thuộc nửa dev (M1 chấm bằng `m1_hoc_test`) và nhóm 0 (M2 chấm bằng `m2_tru_0`).

## Phụ lục D. Môi trường chạy và thời gian

**Môi trường đã dùng:**
- Kaggle Notebook, GPU Tesla T4, timm 1.0.30.
- Bật Internet để tải CVL và trọng số ImageNet của timm.
- Các gói khác (torch, scikit-learn, OpenCV, numpy) là bản mặc định của Kaggle tháng 11/2026. Ghi phiên bản thực tế vào `run.json`.
- Cài thêm `poppler-utils` (lệnh `pdftoppm`); PyMuPDF làm dự phòng.

**Thời gian trên T4:**

| Việc | Thời gian |
|---|---|
| Đọc và tiền xử lý 131 bài từ PDF (CPU) | khoảng 14 phút |
| Tải và giải nén CVL | khoảng 3 phút |
| Dạy một mô hình (2.500 bước) | khoảng 14 phút |
| Dạy đủ bộ mới: M0 + 4 phần M2 | khoảng 70 phút |
| Trích đặc trưng 131 bài | khoảng 1 phút mỗi trọng số |
| Chấm 4.685 bộ cho một cấu hình | dưới 1 phút |
| Chạy thật cả lớp chỉ với M1 (chương trình cũ) | khoảng 16 phút |

Đọc PDF có thể chạy song song theo sinh viên, miễn kết quả giống hệt.

**Thiết lập Kaggle:**
- Add Input: `data_thi` và output notebook vòng 4 (E1).
- Settings → Accelerator: GPU T4 x2 hoặc P100.
- Bật Internet.
- Mọi thứ để Private.

## Phụ lục E. Tài liệu tham khảo cho các thành phần

- **Exemplar-SVM cho nhận dạng người viết:** Christlein và cộng sự, "Writer identification using GMM supervectors and exemplar-SVMs", Pattern Recognition, 2017.
- **VLAD trên đặc trưng cục bộ của CNN, kèm Exemplar-SVM:** Christlein và cộng sự, "Unsupervised feature learning for writer identification and writer retrieval", ICDAR 2017.
- **VLAD với chuẩn hoá trong từng cụm:** Arandjelović & Zisserman, "All about VLAD", CVPR 2013.
- **CosFace:** Wang và cộng sự, "CosFace: Large margin cosine loss for deep face recognition", CVPR 2018.
- **ConvNeXt:** Liu và cộng sự, "A ConvNet for the 2020s", CVPR 2022.
- **Bộ CVL:** Kleber và cộng sự, "CVL-DataBase: An off-line database for writer retrieval, writer identification and word spotting", ICDAR 2013.
- **Đặc trưng hinge (chỉ thuộc lịch sử):** Bulacu & Schomaker, "Text-independent writer identification and verification using textural and allographic features", IEEE TPAMI, 2007.
