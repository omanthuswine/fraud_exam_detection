# Kịch bản Thuyết trình Kỹ thuật (Nội bộ) — Phát hiện Thi hộ qua Chữ viết tay

> Tài liệu nói trực diện theo [SLIDE_THUYET_TRINH.html](SLIDE_THUYET_TRINH.html) (~6–7 phút, không rào đón). Mở rộng các mục giải thích bên dưới nếu bị hỏi sâu về kỹ thuật ít phổ biến.

---

## Phần 1 — Tóm tắt luồng trình bày (6 Slide · ~6–7 phút)

| Slide | Nội dung | Thời lượng | Trọng tâm kỹ thuật | Khái niệm cần giải thích nếu bị hỏi |
| :---: | :--- | :---: | :--- | :--- |
| **1** | Kiến trúc tổng thể | ~1p | Pipeline 4 chặng; rẽ 2 nhánh để phủ cả tự luận lẫn trắc nghiệm | OMR, Homography, tại sao phải tách 2 nhánh riêng |
| **2** | Đầu vào & Tiền xử lý | ~1p 15s | Tách PDF → OMR `8×10` + CNN chữ số (MNIST) → Homography & xoá dòng kẻ | OMR vs OCR, Dò lưới theo hàng/cột, Homography, 2 chế độ xoá kẻ |
| **3** | Nhánh 1: Tự luận | ~1p 30s | Độc lập nội dung: `ConvNeXt-tiny (CosFace)` → `VLAD` → `Exemplar-SVM` → `LOO` | CosFace, VLAD (`K=32`) + Power/L2, Exemplar-SVM, Leave-One-Out |
| **4** | Nhánh 2: Đầu trang | ~1p | Xử lý đề trắc nghiệm qua dải `96×256`, lưới `6×16`, đàn hồi `(±1)`, `s-norm` | Tại sao bỏ VLAD ở đầu trang, đàn hồi `3×3`, `s-norm` |
| **5** | Không rò rỉ & Chấm lớp | ~1p | Train/eval `Writer-Disjoint`; chấm nội lớp `Median / MAD` (`z < -2,0`) | Writer-Disjoint vs Page-Split, công thức `0,6745`, Breakdown `50%` |
| **6** | Thực nghiệm & Giới hạn | ~55s | `98,3%` AUC tự luận, `88,2%` cùng Họ, ca thật `#1`; giới hạn 1 lớp | `41 vs 4.644`, Recall/FPR, Đối chiếu dọc vs Đối chiếu ngang |

---

## Phần 2 — Kịch bản nói thẳng kỹ thuật theo từng Slide

---

### Slide 1 — Kiến trúc tổng thể hệ thống (~1 phút)

> "Bài toán của hệ thống là nhận các tệp PDF bài thi qua nhiều đợt kiểm tra của cùng một lớp và xếp hạng những sinh viên có bài viết bất thường nghi vấn thi hộ.
>
> Luồng xử lý gồm 4 chặng:
> 1. **Phân tách PDF:** lọc trang nhiễu, gom trang từng bài và định danh MSSV bằng OMR lưới `8×10` (nhận dạng dấu quang học: xử lý ảnh đo ô tròn nào được tô đen, không dùng AI) kết hợp CNN đọc chữ số viết tay.
> 2. **Tiền xử lý phiếu:** căn phẳng phối cảnh bằng Homography (phép biến đổi tọa độ ảnh dùng 4 mốc góc để sửa méo phối cảnh dạng hình thang và ánh xạ từng pixel về đúng khung chữ nhật chuẩn — điều mà xoay ảnh bình thường không làm được), nhận diện loại mẫu phiếu, xoá dòng kẻ in và cắt vùng chữ viết.
> 3. **Hai nhánh trích đặc trưng song song:**
>    - **Nhánh 3A (Tự luận):** chạy khi bài có đủ lượng nét viết, dùng `ConvNeXt-tiny` (mạng CNN trích đặc trưng nét) + `CosFace` (hàm mất mát ép nét cùng người gom chặt theo góc) → `VLAD` (thuật toán gom nhiều ô nét thành 1 vector cố định) → `Exemplar-SVM` (bộ phân loại tuyến tính 1 bài với cả lớp để khử nhiễu buổi thi) và `Leave-One-Out` (kỹ thuật bỏ thử từng bài để tìm tờ lệch).
>    - **Nhánh 3B (Đầu trang):** chạy trên mọi loại đề (kể cả 100% trắc nghiệm), đối chiếu Họ tên, Ngày sinh, Chữ ký qua dải chuẩn hoá `96×256`, lưới vị trí `6×16`, đối sánh đàn hồi (thuật toán so khớp lưới cho phép xê dịch nhẹ ±1 ô) và `s-norm` (phép chuẩn hoá điểm đối xứng theo cả lớp).
> 4. **Chấm bất thường:** quy đổi điểm từng nhánh theo `Median / MAD` (thống kê trung vị và độ lệch tuyệt đối trung vị, `z < -2,0`) rồi hợp nhất ra bảng xếp hạng."

---

### Slide 2 — Xử lý đầu vào & Tiền xử lý phiếu (~1 phút 15 giây)

> "Đầu vào là PDF quét cả xấp hàng trăm trang lẫn lộn, nên phải xử lý sạch trước khi đưa vào AI.
>
> Ở **Giai đoạn 1 (Phân tách & MSSV)**:
> - Tự lọc bỏ trang trắng, trang đề thi và phiếu chưa làm bài dựa trên mật độ nét vùng lõi và dấu hiệu khung phiếu; tự ghép trang viết mặt sau vào bài trước đó.
> - Đọc MSSV ưu tiên bằng **OMR lưới `8×10`** — xử lý ảnh thuần đo xem trong 10 ô tròn của mỗi cột, ô nào được tô đen nhất (không dùng AI). Để tránh quét nghiêng bị lệch hàng, hệ thống khớp khung xoay tối thiểu, dò vạch kẻ lưới theo từng hàng và cột (bằng cách cộng dồn pixel đen theo hàng/cột để bám đúng khung) rồi chấm phần lõi có trừ nền để không nhầm chữ số in sẵn trong ô.
> - Khi ô tròn bị bỏ trống hoặc tô đè, hệ thống cắt 8 ô chữ số viết tay phía trên đưa qua một mạng **CNN cơ bản được huấn luyện bằng bộ MNIST** để nhận diện chữ số. Thực tế OMR đúng `224 / 225` phiếu; trên xấp `140` trang chỉ cần xác nhận tay khoảng `6` trang.
>
> Ở **Giai đoạn 2 (Chuẩn hoá & Tách nét)**:
> - Dò 4 mốc đen ở 4 góc tờ giấy để biến đổi **Homography** — phép biến đổi tọa độ ảnh giúp kéo phẳng các tờ giấy đặt nghiêng/méo phối cảnh về đúng khung chữ nhật chuẩn.
> - Đếm mật độ các ô tròn đáp án trên thân giấy để tự nhận biết phiếu Trắc nghiệm, Tự luận hay phiếu Gộp.
> - Cuối cùng là tách chữ đen–trắng và **xoá dòng kẻ in sẵn theo 2 cách**: vùng Tự luận nhiều chữ thì quét xoá thẳng các đường kẻ ngang, và kiểm tra bài phải đủ `≥ 80` nét viết mới chạy nhánh Tự luận; còn vùng Đầu trang ít chữ (tên, chữ ký) thì xoá dòng kẻ nhưng **giữ lại chỗ nét chữ cắt ngang** để chữ không bị đứt đoạn."

#### Chi tiết kỹ thuật Slide 2

<details>
<summary><strong>0. OMR khác gì OCR (CNN)? Đằng sau OMR chạy thuật toán gì?</strong></summary>

- **OMR không dùng ML/DL:** Nó là xử lý ảnh cổ điển thuần tuý bằng OpenCV (tìm contour khung → xoay thẳng → dò vạch kẻ lưới chia ô → đo độ tối pixel lõi ô trừ nền hàng → so `Top 1` với `Top 2`). Vì bài toán chỉ là *"trong 10 lỗ tròn cố định của cột này, lỗ nào tô đen nhất"*, dùng rule toán học vừa nhanh vừa không cần dữ liệu train (`224/225` phiếu).
- **OCR (CNN) mới là Deep Learning:** Chỉ chạy dự phòng trên 8 ô **chữ số viết tay** phía trên bảng OMR khi thí sinh quên tô hoặc tô nhầm 2 ô, vì chữ số tự do của từng người quá đa dạng không thể viết rule cứng.

</details>

<details>
<summary><strong>1. Dò vạch kẻ lưới theo hàng/cột &amp; Trừ nền theo hàng trong OMR</strong></summary>

- **Tại sao không chia lưới đều theo toạ độ cứng?** Vì bản scan co giãn nhẹ hoặc viền bảng dày mỏng khác nhau sẽ làm lưới `8×10` lệch nửa ô, dẫn đến đọc nhầm sang hàng kế bên. Cộng dồn pixel đen theo hàng ngang và cột dọc sẽ tạo ra các đỉnh nhọn ngay đúng vạch kẻ lưới để khoá khít tâm từng ô.
- **Trừ nền theo hàng:** Trong lòng ô tròn in sẵn số mờ `(0)..(9)`. Độ tối tự nhiên của ô chứa số `(8)` luôn đậm hơn số `(1)`. Trừ đi trung vị độ tối của 8 ô cùng nằm trên hàng đó sẽ triệt tiêu mực in sẵn — chỉ còn lại ô nào thực sự bị tô đè.

</details>

<details>
<summary><strong>2. Tại sao dùng Homography thay vì xoay ảnh thông thường?</strong></summary>

- Xoay ảnh thông thường (Affine) chỉ xử lý được xoay phẳng và giữ nguyên tính song song của các cạnh. **Homography** (8 bậc tự do) hiệu chỉnh được cả trường hợp trang giấy bị đặt xô nghiêng phối cảnh (hình chữ nhật thành hình thang), giúp vùng cắt *Họ tên / Ngày sinh / Chữ ký* luôn rơi đúng toạ độ chuẩn.

</details>

<details>
<summary><strong>3. Vì sao Tự luận và Đầu trang tách nét theo 2 cách khác nhau?</strong></summary>

- **Tự luận (quét xoá đường kẻ ngang):** dùng thanh quét ngang dài rà sạch toàn bộ vạch kẻ in sẵn. Cách này có thể làm hụt 1–2px chỗ nét chữ cắt qua dòng kẻ, nhưng bài tự luận dài hàng trăm chữ nên thống kê nét cục bộ không bị ảnh hưởng.
- **Đầu trang (bảo toàn giao điểm):** tên và chữ ký rất ngắn, nếu mất vài pixel ngay điểm giao dòng kẻ sẽ làm đứt nét chữ và biến dạng hình dáng. Thuật toán kiểm tra pixel ngay trên và dưới vạch kẻ: có nét đi xuyên qua thì giữ lại điểm giao.

</details>

<details>
<summary><strong>4. Xoá dòng kẻ cụ thể bằng cách nào? Tại sao không giữ giao điểm cho cả Tự luận?</strong></summary>

- **Cách xoá dòng kẻ:** Sau khi tách ảnh đen–trắng theo độ sáng cục bộ, dùng một **thanh quét ngang dài** rà qua ảnh; vì chữ viết tay không có đoạn nào thẳng tắp dài như vậy, thanh quét này lọc ra đúng **mặt nạ các dòng kẻ ngang** → lấy ảnh chữ trừ đi mặt nạ đó là sạch.
- **Điều kiện giữ điểm giao ở Đầu trang:** Trước khi xoá một điểm trên dòng kẻ, máy kiểm tra xem **cả ngay phía trên lẫn ngay phía dưới** điểm đó có mực chữ đi xuyên qua hay không (như đuôi chữ `g, y, p` hoặc nét chữ ký) → nếu có thì giữ lại, còn chữ chỉ chạm đáy phía trên vẫn bị xoá sạch.
- **Tại sao không dùng cách giữ giao điểm cho cả Tự luận?** Vùng Tự luận có hàng chục dòng kẻ sát nhau nên chữ dòng trên dễ chạm dòng dưới; kiểm tra 2 phía dễ để sót các mẩu gạch ngang thừa bám dưới chân chữ làm nhiễu mạng CNN.

</details>

<details>
<summary><strong>5. Phiếu bị scan ngược 180° hoặc rách mất 1 góc thì Homography xử lý sao?</strong></summary>

- **Scan lộn ngược `180°`:** Nếu ảnh bị đặt ngược đầu, hệ thống tự thử xoay `180°` và đối chiếu lại vị trí mốc góc / bảng OMR để chỉnh về đúng chiều chuẩn.
- **Rách mất 1 góc (chỉ còn 3 mốc góc):** Do Homography cần tối thiểu 4 điểm (8 bậc tự do), khi bị khuyết mất 1 góc chỉ tìm được 3 mốc, hệ thống tự dự phòng hạ cấp sang biến đổi **Affine 3 điểm** (6 bậc tự do — vẫn sửa được xoay, dịch và co giãn) để không bỏ sót tờ bài thi đó.

</details>

---

### Slide 3 — Nhánh 1: Đối chiếu bài làm tự luận (~1 phút 30 giây)

> "Vấn đề của phần tự luận là mỗi đợt kiểm tra có đề khác nhau và độ dài bài khác nhau, nên không thể so mặt chữ trực tiếp. Nhánh này giải quyết qua 4 bước:
>
> 1. **Cắt ô `224×224` + `ConvNeXt-tiny (CosFace)`:** Trước hết cắt bài viết thành các ô nhỏ `224×224` để máy chỉ nhìn vào thói quen nét (độ nghiêng, độ cong, cách nối nét) thay vì đọc nội dung chữ.
>    - **`ConvNeXt-tiny` là gì và vì sao chọn:** Đây là kiến trúc mạng CNN hiện đại chuyên trích xuất đặc trưng ảnh — chọn bản `tiny` vì vừa gọn nhẹ chạy nhanh trên máy thường, vừa dùng bộ lọc kích thước lớn `7×7` nên bắt được mảng nét cong và nhịp nối dài tốt hơn các mạng ResNet cũ mà không nặng như Vision Transformer. Mỗi ô ảnh đưa qua mạng sẽ biến thành một vector `512` con số.
>    - **`CosFace` là gì và vì sao chọn:** Đây là hàm mất mát nổi tiếng từ bài toán nhận diện khuôn mặt (*FaceID*). Thay vì chỉ kẻ vạch phân biệt mờ nhạt như cách train thường, trong không gian biểu diễn vector, `CosFace` chèn thêm khoảng cách an toàn theo góc để đạt 2 mục tiêu cùng lúc: **nén mọi ô chữ của cùng một người chụm thật sát lại** và **đẩy nét của những người khác nhau cách xa nhau hơn hẳn**. Nhờ vậy khi chạy trên lớp mới chưa từng train, bài chính chủ tự gom chặt một chỗ còn bài viết hộ bị tách lệch hẳn ra ngoài.
> 2. **Gom cụm `VLAD (K = 32)`:** Sau bước 1, bài viết dài có hàng trăm ô chữ, bài ngắn chỉ có vài chục ô nên chưa so trực tiếp với nhau được. `VLAD` đối chiếu tất cả các ô chữ trong bài lên **`32` mốc nét tham chiếu** cố định, rồi ghép lại thành **1 vector đại diện duy nhất (`12.288` chiều) cho cả bài thi** (kèm chuẩn hoá Power + $L_2$ để cân bằng bài dài và bài ngắn). Nhờ vậy, dù viết nửa trang hay 3 trang đều đưa về cùng một kích thước để đem đi so sánh.
> 3. **`Exemplar-SVM`:** Nếu so thẳng hai bài với nhau, chỉ cần một buổi máy scan đậm hơn hoặc chất giấy khác đi (ảnh hưởng cả phòng thi) là điểm giống nhau sẽ bị lệch oan. Vì vậy với từng bài, `Exemplar-SVM` **đặt riêng 1 bài đó lên nền cả lớp** để tìm ra nét đặc trưng riêng biệt nhất của nó — những thứ giống nhau ở cả phòng thi (độ đậm scan, chất giấy) không giúp phân biệt nên tự bị gạt bỏ, rồi mới đem chấm chéo 2 chiều giữa các buổi.
> 4. **`Leave-One-Out`:** với sinh viên có từ `3` bài trở lên, thử bỏ lần lượt từng bài xem bỏ tờ nào ra thì các tờ còn lại giống nhau vọt lên — từ đó chỉ đích danh tờ nghi viết hộ."

#### Chi tiết kỹ thuật Slide 3

<details>
<summary><strong>1. CosFace hoạt động bằng cách nào và tại sao thay cho Softmax thường?</strong></summary>

- **Tại sao Softmax thường không đủ?** Softmax thường chỉ cần điểm của đúng tác giả nhỉnh hơn người khác một chút ngay sát vạch chia là giảm loss về `0` — nên nét viết cùng một người vẫn đứng tản mát, dễ bị trộn khi gặp **sinh viên mới hoàn toàn** (*open-set*).
- **CosFace làm bằng cách nào? (3 bước cụ thể):**
  1. **Chỉ đo theo góc (`Cos`):** Chuẩn hoá $L_2$ cả vector đặc trưng $\mathbf{x}$ của ô chữ lẫn vector đại diện $\mathbf{w}_j$ của từng người viết trong tập train về độ dài `1`. Khi đó điểm khớp giữa ô chữ và người viết $j$ chỉ còn phụ thuộc đúng **góc lệch $\theta_j$** giữa hai vector ($\mathbf{w}_j^T \mathbf{x} = \cos\theta_j$).
  2. **Ép thêm biên phạt góc $m$ ("luật chấp điểm"):** Khi tính Softmax lúc train, riêng lớp đúng $y$ bị **trừ đi một hằng số biên $m$** (nhân thêm hệ số phóng đại $s$ để tối ưu ổn định):
     $$\mathcal{L}_{\text{CosFace}} = -\log \frac{e^{s(\cos\theta_y - m)}}{e^{s(\cos\theta_y - m)} + \sum_{j \neq y} e^{s\cos\theta_j}}$$
     *Ví dụ dễ hiểu:* Giả sử người lạ đang có $\cos\theta_{\text{khác}} = 0,4$ và biên phạt $m = 0,35$. Ở Softmax thường chỉ cần $\cos\theta_y > 0,4$ là xong; nhưng ở `CosFace`, sau khi bị trừ $0,35$ muốn thắng được $0,4$ thì **$\cos\theta_y$ buộc phải vượt lên trên `0,75`**! Muốn đạt giá trị cao như vậy, mạng nơ-ron bị ép phải **nén góc lệch $\theta_y \to 0$** (tức kéo mọi ô chữ cùng một người chụm sát vào một hướng) đồng thời **đẩy góc của người khác rộng ra xa**.
  3. **Lúc chạy thực tế:** Bỏ hoàn toàn lớp phân loại $\mathbf{w}_j$ cuối cùng, chỉ dùng thân mạng `ConvNeXt-tiny` để trích xuất vector `512` chiều — mạng đã hình thành thói quen tự gom chặt nét cùng tác giả ngay cả với sinh viên chưa từng xuất hiện lúc train.

</details>

<details>
<summary><strong>2. VLAD hoạt động thế nào, sao ra 12.288 chiều, và chuẩn hoá Power + L2 để làm gì?</strong></summary>

- **Tại sao không lấy trung bình cộng (Average Pooling) các ô `224×224`?** Vì trộn chung tất cả các ô sẽ làm các nét phổ thông (nét thẳng, nét cong tròn) nuốt mất các đặc trưng nét hiếm mang dấu ấn riêng của từng người. `VLAD` tích luỹ vector phần dư $\mathbf{v}_k = \sum_{\mathbf{x}_i \in C_k} (\mathbf{x}_i - \boldsymbol{\mu}_k)$ riêng rẽ theo từng trong `32` mốc nét tham chiếu nên giữ trọn cả sự khác biệt ở các nhóm nét ít gặp.
- **Tại sao ra `12.288` chiều?** Máy chỉ cộng dồn các ô nằm **cùng một nhóm** thành 1 vector `384` chiều (đúng bằng số kênh của tầng giữa ConvNeXt-tiny), sau đó **nối đuôi (ghép ngang) cả `32` nhóm lại** thành 1 hàng dài duy nhất ($32 \times 384 = 12.288$ chiều) — nhờ vậy không trộn lẫn 32 kiểu nét với nhau mà vẫn ra cùng kích thước cho mọi bài.
- **Chuẩn hoá `Power` ($\text{sign}(x)\sqrt{|x|}$):** Lấy căn bậc hai từng phần tử (giữ nguyên dấu). Tác dụng: kéo giảm giá trị cực đại của những nét phổ biến lặp đi lặp lại quá nhiều lần trong bài (*burstiness*), tránh việc vài nét lặp lấn át hết các nét đặc trưng hiếm.
- **Chuẩn hoá $L_2$ ($\mathbf{v} / \|\mathbf{v}\|_2$):** Chia toàn bộ vector cho độ dài Euclid của chính nó để tổng độ dài bằng `1`. Tác dụng: triệt tiêu chênh lệch biên độ giữa bài viết dài (nhiều ô, tổng cộng lớn) và bài viết ngắn, giúp bước sau chỉ so đúng hướng và tỉ lệ đặc trưng nét.

</details>

<details>
<summary><strong>3. Exemplar là gì, SVM là gì và sao Exemplar-SVM khử được lệch máy scan?</strong></summary>

- **SVM là gì?** (*Support Vector Machine* — Máy vector hỗ trợ) là thuật toán học máy cổ điển chuyên tìm một **vách ngăn phẳng** tối ưu trong không gian vector để tách hai nhóm dữ liệu: nhóm Dương (`+1`) và nhóm Âm (`-1`).
- **Exemplar là gì?** Nghĩa là *"mẫu đơn lẻ tiêu biểu"*. Bình thường SVM cần nhiều mẫu dương và nhiều mẫu âm; còn **`Exemplar-SVM`** chỉ lấy **đúng 1 bài thi duy nhất đang xét làm mẫu Dương (`+1`)** đối đầu với **toàn bộ bài thi của các sinh viên khác trong lớp làm mẫu Âm (`-1`)**.
- **Cách chấm giữa 2 bài $A_1$ và $A_2$:**
  1. Train nhanh 1 bộ SVM riêng cho bài $A_1$ (lấy $A_1 = +1$, cả lớp $= -1$), rồi đưa bài $A_2$ vào xem bộ SVM này chấm bao nhiêu điểm (có nằm cùng phía với $A_1$ không).
  2. Làm ngược lại: train bộ SVM cho bài $A_2$ rồi đem chấm cho $A_1$.
  3. Lấy trung bình cộng 2 chiều (chấm đối xứng) làm độ tương đồng cuối cùng giữa $A_1$ và $A_2$.
- **Tại sao khử được lệch máy scan theo buổi?** Vì nếu Buổi 2 máy scan đậm lên thì cả 49 bạn còn lại trong lớp cũng đậm theo — độ đậm không phải đặc điểm riêng của $A_1$, nên trọng số $\mathbf{w}$ của vách ngăn SVM tự bỏ qua nhiễu chung toàn buổi và chỉ giữ lại nét đặc trưng riêng của $A_1$.

```text
So thẳng (Cosine thô): Buổi 1 nét mảnh vs Buổi 2 scan đậm → lệch điểm dù cùng 1 người viết.
Qua Exemplar-SVM:      Chỉ giữ nét tách RIÊNG bài A khỏi cả lớp → triệt tiêu lệch đậm/nhạt buổi scan.
```

</details>

<details>
<summary><strong>4. Minh hoạ Leave-One-Out (LOO) trên 4 buổi thi</strong></summary>

- Giả sử SV có 4 bài $\{B_1, B_2, B_3, B_4\}$ trong đó **$B_3$ là bài thi hộ**:
  - Bỏ $B_1, B_2$ hoặc $B_4$: tập 3 bài còn lại vẫn dính $B_3$ → điểm đồng nhất thấp (`~0,26–0,28`).
  - **Bỏ $B_3$:** còn lại $\{B_1, B_2, B_4\}$ toàn bộ của chính chủ → điểm đồng nhất nhảy vọt (`~0,74`) → chỉ định ngay **$B_3$**.

</details>

<details>
<summary><strong>5. Tại sao chọn kích thước ô <code>224×224</code> và <code>K = 32</code> mốc cho VLAD?</strong></summary>

- **Ô vuông `224×224`:** Vừa khớp kích thước chuẩn đầu vào của `ConvNeXt-tiny`, đồng thời về mặt nét viết tay thì một ô `224×224` chứa vừa đủ một vài nét chữ/nối nét để mạng học thói quen viết mà chưa đủ dài để phụ thuộc vào ngữ nghĩa của cả câu văn.
- **Số mốc `K = 32`:** Là điểm cân bằng giữa độ phân giải đặc trưng (`32 × 384 = 12.288` chiều) và độ ổn định thống kê. Nếu tăng lên quá nhiều mốc (ví dụ `128` hoặc `256`), các bài viết ngắn chỉ có vài chục ô sẽ bị rỗng đa số các mốc, gây thưa vector và mất ổn định.

</details>

<details>
<summary><strong>6. Sinh viên chỉ có đúng 2 bài thi thì Leave-One-Out xử lý thế nào?</strong></summary>

- Khi sinh viên chỉ có **2 bài thi**, hệ thống vẫn tính được bình thường điểm tương đồng giữa 2 bài đó để phát hiện **có dấu hiệu thi hộ hay không** (`z < -2,0`).
- Tuy nhiên, vì chỉ có đúng 1 cặp đối chiếu nên về mặt toán học không thể biết tờ nào là chính chủ và tờ nào là tờ viết hộ — lúc này hệ thống chuyển sang nhờ **giảng viên nhìn trực tiếp 2 tờ đặt cạnh nhau** (hoặc đối chiếu thêm với chữ ký/họ tên ở Nhánh 2). Từ **3 bài trở lên**, `Leave-One-Out` mới tự động chỉ đích danh được tờ lệch nhất.

</details>

---

### Slide 4 — Nhánh 2: Đối chiếu thông tin đầu trang (~1 phút)

> "Nhánh 1 sẽ bó tay nếu đề thi là **100% trắc nghiệm** hoặc thí sinh bỏ trắng phần tự luận. Lúc đó hệ thống dùng Nhánh 2: đối chiếu 3 phần thông tin luôn lặp lại giống hệt nhau qua mọi buổi ở đầu tờ phiếu — **Họ tên, Ngày sinh, Chữ ký** (chỉ so Họ tên với Họ tên, Chữ ký với Chữ ký…), qua 4 bước liền mạch:
>
> 1. **Đưa vào dải `96×256` giữ tỉ lệ:** Vì tên hay chữ ký là một dòng ngang rất ngắn, nếu ép thành hình vuông thì nét chữ bị kéo méo hết. Nên ta đặt từng ảnh cắt vào một khung chữ nhật ngang `96×256` và giữ nguyên tỉ lệ gốc (phần dư để nền trắng).
> 2. **Trích thành lưới `6×16` ô vector:** Đưa dải ảnh `96×256` này qua mạng CNN `ConvNeXt-tiny`, thay vì gộp chung thành 1 vector như Tự luận, ta giữ lại lưới đặc trưng `6 hàng × 16 cột` ở đầu ra — **mỗi ô là một vector `384` số mô tả nét viết tại đúng vị trí đó** trên dòng tên/chữ ký (chỉ tính các ô có mực, bỏ qua nền trắng). Lý do: tên và chữ ký luôn giữ nguyên thứ tự trái–phải qua mọi buổi nên nhớ vị trí từng phần giúp so chính xác hơn hẳn.
> 3. **So khớp bằng đối sánh đàn hồi `(±1)`:** Khi so lưới của bài A với bài B, nếu ép ô `(i, j)` của A chỉ được so với đúng ô `(i, j)` của B thì chỉ cần thí sinh viết hơi tụt sang phải hoặc giãn chữ một chút là lệch hết. Vì vậy, với mỗi ô mực trên bài A, hệ thống cho phép **so với cả 9 ô xung quanh vị trí đó trên bài B** (dịch tối đa `±1` ô trong vùng `3×3`) rồi lấy điểm khớp cao nhất — cộng với điểm giống tổng thể cả dòng chữ để ra điểm thô.
> 4. **Chuẩn hoá đối xứng `s-norm`:** Có một bẫy ở đây: những tên quá ngắn hoặc nét viết phổ thông thường ít chi tiết riêng, nên đem so với ai cũng dễ ra điểm khá cao; ngược lại tên dài khó khớp hết nên hay điểm thấp. Để công bằng, `s-norm` đem bài A và bài B so thử với cả lớp để đo xem *"bình thường hai bài này so với người lạ được bao nhiêu điểm"*, rồi quy đổi xem cặp `(A, B)` có thực sự cao vượt trội so với mặt bằng người lạ đó hay không."

#### Chi tiết kỹ thuật Slide 4

<details>
<summary><strong>1. Tại sao dùng lưới <code>6×16</code> + đối sánh đàn hồi <code>(±1)</code>?</strong></summary>

- Với chữ ký hoặc một dòng họ tên ngắn, thứ tự trái-phải và hình khối đầu–cuối mang rất nhiều thông tin tác giả — thứ mà `VLAD` sẽ trộn mất.
- Ngược lại, nếu so khít cứng ô `(r, c)` với `(r, c)` thì chỉ cần viết thụt lề vài milimet là rớt điểm. Cho phép khớp cực đại trong cửa sổ `3×3` quanh `(r, c)` vừa giữ được trật tự không gian, vừa dung thứ được co giãn tự nhiên.

</details>

<details>
<summary><strong>2. Chuẩn hoá đối xứng s-norm dùng để làm gì?</strong></summary>

- Một số kiểu chữ viết phổ thông hoặc tên ngắn luôn có điểm $s_{\text{raw}}$ cao hơn mặt bằng chung với nhiều người; ngược lại chữ rất mảnh hoặc tên dài có $s_{\text{raw}}$ thấp. `s-norm` quy đổi $s_{\text{raw}}(A, B)$ theo z-score đối với cả lớp của $A$ ($\mu_A, \sigma_A$) lẫn lớp của $B$ ($\mu_B, \sigma_B$) rồi lấy trung bình cộng, loại bỏ độ lệch độ dài và mức "dễ giống đám đông".

</details>

<details>
<summary><strong>3. Công thức <code>s<sub>raw</sub></code> trên slide (<code>0,5</code> toàn cục + <code>0,25</code> hai chiều) hoạt động ra sao?</strong></summary>

$$s_{\text{raw}}(A, B) = 0,5 \cdot \cos(\mathbf{e}_A, \mathbf{e}_B) + 0,25 \cdot (\text{sim}_{A \to B} + \text{sim}_{B \to A})$$

- **Thành phần thứ nhất (`0,5 × cos(e_A, e_B)`):** Độ tương đồng tổng thể toàn dòng chữ (gộp trung bình các ô có mực của cả dải `96×256`).
- **Thành phần thứ hai (`0,25 × (sim_{A→B} + sim_{B→A})`):** Trung bình của đối sánh đàn hồi `3×3` theo cả hai chiều (lấy từng ô mực của $A$ tìm khớp nhất gần vị trí tương ứng trên $B$, rồi làm ngược lại từ $B$ sang $A$ để điểm không bị lệch chiều).
- **Tổng hợp 3 trường đầu trang:** Mỗi cặp bài thi tính riêng điểm cho *Họ tên*, *Ngày sinh*, *Chữ ký* rồi chuẩn hoá `s-norm` theo lớp trước khi gộp thành điểm đầu trang chung.

</details>

<details>
<summary><strong>4. Làm sao chứng minh Nhánh Đầu trang bắt nét viết thật chứ không "ăn gian" theo mặt chữ?</strong></summary>

- **Cái bẫy kiểm thử:** Nếu ghép bài của `"Nguyễn Văn An"` với `"Trần Thị Bình Minh"` làm cặp khác người, mô hình dễ đoán đúng giả tạo chỉ nhờ thấy tên dài/ngắn hoặc chữ cái khác nhau.
- **Kiểm chứng kiểm soát nội dung (`Same-Text`):** Nhóm cố tình ghép cặp hai sinh viên **khác nhau** nhưng viết **cùng một nội dung chữ giống hệt nhau** để ép mô hình chỉ được phép nhìn nét viết:
  - Hai người khác nhau viết trùng **chữ Họ** (*Nguyễn, Lê, Bùi…*): vẫn đạt **`ROC-AUC = 88,2%`** (cao hơn mô hình bài dài `+11,5%` Recall tại mức `5% FPR`).
  - Hai người khác nhau cùng viết 4 chữ số năm sinh: vẫn đạt **`ROC-AUC = 75,3%`**.

</details>

---

### Slide 5 — Huấn luyện không rò rỉ & Chấm bất thường (~1 phút)

> "Về cách huấn luyện để không bị đánh giá ảo và cách đặt ngưỡng cảnh báo:
>
> - **Bên trái — Huấn luyện 2 bước & tách người viết (`Writer-Disjoint`):**
>   - Đầu tiên cho `ConvNeXt-tiny` học nét chữ tổng quát trên bộ dữ liệu quốc tế **CVL** (`310` người viết, `1.602` trang); còn CNN đọc chữ số train riêng trên `60.000` mẫu **MNIST**.
>   - Sau đó **tinh chỉnh (fine-tune) trên chính dữ liệu bài thi thật** để mô hình quen với chất giấy, máy scan và chữ viết tiếng Việt — nhưng chia chéo cứng theo **mã sinh viên**: dùng một phần lớp để fine-tune và chấm trên những sinh viên còn lại hoàn toàn chưa từng thấy (tách cả khỏi từ điển `VLAD` lẫn tập nền đối chứng). Nhờ vậy khi đưa sang lớp mới cứ chạy thẳng, không cần train lại.
> - **Bên phải — Chấm bất thường bằng `Median / MAD`:**
>   - **Tại sao không đặt ngưỡng cứng?** Vì giấy và máy scan mỗi môn mỗi khác (lớp scan đẹp cả lớp điểm cao, lớp scan mờ cả lớp điểm thấp), nên phải so điểm của từng sinh viên với **mặt bằng của chính lớp đó**.
>   - **Tại sao dùng `Median / MAD` thay cho trung bình cộng?** `Median` là số đứng chính giữa lớp, còn `MAD` là số đứng chính giữa của các khoảng cách từ từng bạn tới `Median`. Nếu dùng trung bình cộng (`Mean / Std`), chỉ cần 1–2 ca thi hộ điểm quá thấp sẽ **kéo tụt trung bình và làm phình to độ lệch chuẩn**, khiến chính ca thi hộ đó trông đỡ bất thường hơn (*tự che giấu mình*). Ngược lại, `Median / MAD` giữ nguyên đường chuẩn của lớp miễn là chưa quá **50% lớp** thi hộ.
>   - **Tại sao nhân `0,6745`?** Chỉ để quy đổi đơn vị của `MAD` về đúng cỡ độ lệch chuẩn bình thường, giúp ngưỡng **`z < -2,0`** mang ý nghĩa trực tiếp là điểm giống nhau tụt xuống dưới 2 độ lệch chuẩn so với mặt bằng lớp — kết hợp 2 nhánh để ưu tiên các ca đáng nghi nhất."

#### Chi tiết kỹ thuật Slide 5

<details>
<summary><strong>1. Writer-Disjoint khác gì Page-Split?</strong></summary>

- Nếu chia ngẫu nhiên theo tờ bài thi (*Page-Split*), mô hình được nhìn nét chữ của sinh viên X ở buổi 1 trong tập train rồi thi ở buổi 2 → học vẹt tác giả và sụp đổ khi gặp sinh viên mới. **Writer-Disjoint** chia cứng theo người viết để mô phỏng đúng kịch bản chạy *zero-shot* trên lớp hoàn toàn mới.

</details>

<details>
<summary><strong>2. MAD là gì, tính thế nào, con số <code>0,6745</code> và "Điểm sụp đổ 50%"?</strong></summary>

- **MAD là gì & cách tính:** (*Median Absolute Deviation* — Độ lệch tuyệt đối trung vị): (1) Tìm `Median(S)` của cả lớp; (2) Tính khoảng cách tuyệt đối từng bạn tới số giữa đó: $|s_i - \text{Median}(S)|$; (3) Lấy số đứng chính giữa của dãy khoảng cách vừa tính $\Rightarrow \text{MAD}(S) = \text{Median}(|s_i - \text{Median}(S)|)$.
- **Ví dụ chứng minh tại sao không dùng `Mean / Std`:** Giả sử lớp có 5 bạn: 4 bạn viết thật điểm `80, 82, 84, 86` và 1 bạn thi hộ điểm `10`.
  - Dùng `Mean / Std`: `Mean` bị kéo tụt xuống `68,4`, `Std` phình lên `32,7` $\Rightarrow$ bạn thi hộ có $z = (10 - 68,4)/32,7 = \mathbf{-1,78}$ (**chưa chạm `-2,0`, bị lọt lưới** — gọi là *masking effect*).
  - Dùng `Median / MAD`: `Median = 82`, các khoảng cách tới `82` là `72, 2, 0, 2, 4` $\Rightarrow$ `MAD = 2` (số ở giữa). Bạn thi hộ có $z = 0,6745 \times (10 - 82)/2 = \mathbf{-24,3}$ (**bắt dính ngay**).
- **Điểm sụp đổ `50%`:** Muốn làm lệch số đứng giữa của `Median` và `MAD`, phải có hơn `50%` lớp là điểm cực đoan; còn `Mean / Std` có điểm sụp đổ `0%` (1 điểm cực đoan đủ làm méo).
- **Con số `0,6745` lấy ở đâu?** Trên phân bố chuẩn $\mathcal{N}(\mu, \sigma^2)$, nửa số mẫu gần tâm nhất nằm trong khoảng $\pm 0,6745\,\sigma$, tức $\text{MAD} \approx 0,6745\,\sigma$. Nhân `0,6745` vào công thức giúp mẫu số trở thành $\text{MAD}/0,6745 \approx \sigma$, giữ đúng thang đo độ lệch chuẩn cho ngưỡng `z < -2,0`.

</details>

<details>
<summary><strong>3. Tại sao chọn ngưỡng <code>z &lt; -2,0</code> (không phải <code>-1,0</code> hay <code>-3,0</code>) và hợp nhất 2 nhánh thế nào?</strong></summary>

- **Tại sao chỉ lấy phía âm?** Vì điểm $s_i$ đo *độ giống nhau*: $z > 0$ nghĩa là viết đều tay hơn trung vị lớp (an toàn); chỉ khi $z$ tụt sâu về phía âm mới có dấu hiệu nét chữ bị lệch giữa các buổi.
- **Tại sao là `-2,0`?** Trên phân bố chuẩn, phần đuôi `z < -2,0` chiếm khoảng **`2,3%`** (lớp ~45–50 SV lọc ra 1–2 ca lệch nhất) — thực nghiệm cho tỷ lệ báo nhầm đúng `2,4%` (`1/41`). Chọn `-1,0` sẽ báo nhầm tới ~`16%` lớp; chọn `-3,0` lại quá gắt dễ bỏ lọt ca thi hộ.
- **Hợp nhất 2 nhánh:**
  - *Nghi vấn rõ:* nhiều nhánh/mô hình cùng vượt ngưỡng `z < -2,0`.
  - *Cần xem thêm:* chỉ một nhánh vượt ngưỡng (hoặc đề `100%` trắc nghiệm chỉ có Nhánh Đầu trang).
- **Lớp quá nhỏ (`< 10` sinh viên):** Không bật cờ đỏ tự động mà chỉ xuất danh sách xếp hạng tham khảo để tránh sai số thống kê trên cỡ mẫu nhỏ.

</details>

---

### Slide 6 — Kết quả thực nghiệm & Giới hạn (~55 giây)

> "Toàn bộ đánh giá hiện thực hiện trên lớp thực tế gồm `48` sinh viên, `131` bài thi (`239` trang quét):
>
> - **Kết quả mô hình:**
>   - Nhánh Tự luận đạt **`98,3%` ROC-AUC** khi đối chứng `41` bộ bài thật với `4.644` bộ giả lập tráo người thi hộ.
>   - Khi giảng viên duyệt theo **danh sách xếp hạng `z`** và chỉ chấp nhận báo nhầm `1/41` sinh viên (`2,4%`), hệ thống phát hiện tới **`91,9%`** ca thi hộ; xem thêm **`Top 3–4`** hồ sơ đầu bảng (nhầm `3/41 = 7,3%`) thì đạt tới **`96,7%`**.
>   - Nhánh Đầu trang đạt **`88,2%` ROC-AUC** ở phép thử trùng chữ Họ và phủ trọn `46 / 46` sinh viên đề giả lập trắc nghiệm.
>   - Trên dữ liệu thực tế của lớp, ca nghi vấn thật đứng **hạng #1 ở cả 2 nhánh** và `Leave-One-Out` định vị đúng buổi bất thường.
> - **Hiệu năng vận hành:** khâu đầu vào OMR đạt `224 / 225`, xác nhận tay ~`6 / 140` trang (`0` gán sai tự động), tách PDF mất `~41 giây` (CPU), và chấm cả lớp ~50 SV mất `~1,5–2 phút` trên GPU (hoặc `~5–8 phút` trên CPU).
> - **Giới hạn & hướng mở rộng:** hiện mới kiểm chứng trên 1 lớp (chung mẫu phiếu & máy scan) nên cần mở rộng đo chéo đa lớp/đa máy quét; ngoài ra hệ thống mới đối chiếu dọc theo lịch sử từng sinh viên, hướng tới cần bổ sung **đối chiếu ngang giữa các thí sinh trong cùng một đợt thi** để bắt trường hợp 1 người viết hộ cho nhiều bài hoặc môn chỉ thi 1 lần."

#### Chi tiết kỹ thuật Slide 6

<details>
<summary><strong>1. Cách tạo <code>41 vs 4.644</code> bộ kiểm chứng &amp; Ý nghĩa Recall/FPR</strong></summary>

- Lấy `41` tập bài tự luận đủ điều kiện và xác nhận viết thật để làm tập positive; với mỗi tập đó, giữ nguyên các buổi còn lại và thay lần lượt 1 buổi bằng bài của sinh viên khác trong lớp để sinh ra `4.644` tập giả lập thi hộ.
- **Hai mốc `91,9%` và `96,7%` nghĩa là gì?**
  - **Mốc `91,9%` (`2,4% FPR`, nhầm `1/41`):** Năng lực xếp hạng của mô hình: nếu chỉ chấp nhận 1 bạn viết thật bị báo nhầm, mô hình tìm ra `91,9%` ca thi hộ.
  - **Mốc `96,7%` (`7,3% FPR`, nhầm `3/41`):** Đo trên đường cong ROC theo **thứ hạng `Top 3–4` sinh viên có điểm `z` thấp nhất lớp** (không cố định một ngưỡng `z` cứng thứ hai vì điểm cắt từng lớp biến thiên theo cỡ lớp — tương ứng mức chấp nhận xem nhầm tối đa `3/41` bạn viết thật). Thực tế giảng viên chỉ cần liếc mắt kiểm tra 3–4 hồ sơ đầu bảng là bắt gần như trọn vẹn ca thi hộ.
- **Nếu thầy hỏi "sao chế độ tự gắn cờ chỉ `84,5%`?":** Mốc `91,9%` đặt ngưỡng khi đã biết đáp án; lúc chạy thật hệ thống phải tự đặt ngưỡng theo lớp (`z < -2,0`, vẫn chỉ nhầm `1/41`) nên tự gắn cờ được `84,5%`. Nhờ danh sách xếp hạng, giảng viên vẫn đạt mức `91,9–96,7%` khi xem thêm vài bạn đầu bảng.

</details>

<details>
<summary><strong>2. Đối chiếu dọc vs Đối chiếu ngang</strong></summary>

- **Đối chiếu dọc (hiện tại):** so *cùng 1 sinh viên* qua nhiều buổi thi khác nhau.
- **Đối chiếu ngang (hướng phát triển):** so *chữ viết của sinh viên X với toàn bộ sinh viên khác trong cùng một buổi thi* để bắt trường hợp một người viết thuê nhiều bài hoặc môn học không có bài thi các đợt trước để so sánh.

</details>

<details>
<summary><strong>3. Chỉ số <code>ROC-AUC = 98,3%</code> có ý nghĩa thực tế là gì?</strong></summary>

- Hiểu trực tiếp theo xác suất: nếu lấy ngẫu nhiên **1 bộ bài thật** và **1 bộ bài thi hộ**, có tới **`98,3%` xác suất mô hình chấm bộ thi hộ có điểm nghi vấn thấp hơn hẳn bộ thật**.
- Mốc `50%` tương đương đoán mò tung đồng xu, còn `100%` là tách bạch tuyệt đối không nhầm ca nào — con số `98,3%` cho thấy hệ thống xếp hạng ca thi hộ lên đầu danh sách rất sắc nét.

</details>

---

## Phần 3 — Hỏi đáp kỹ thuật nhanh khi thảo luận (~20 giây / câu)

| # | Câu hỏi hay gặp | Trả lời thẳng trọng tâm |
| :-: | :--- | :--- |
| **1** | *Sinh viên đổi bút, viết ẩu cuối giờ thì có báo nhầm không?* | `Exemplar-SVM` chuẩn hoá theo nền lớp từng buổi nên giảm đáng kể ảnh hưởng đậm/nhạt mực; ngoài ra hệ thống chỉ xếp hạng đưa ảnh 2 bài lệch nhất cạnh nhau để người kiểm tra lại chứ không tự đánh dấu kỷ luật, và có nhánh Đầu trang làm đối chứng chéo. |
| **2** | *Sao không dùng OCR đọc text hay VLM/Siamese so trực tiếp 2 ảnh?* | OCR cố xoá đặc trưng nét riêng để ra text chuẩn, ngược mục tiêu nhận diện tác giả. Còn VLM đa dụng hoặc Siamese so từng cặp toàn trang tốn chi phí $O(N^2)$ và không có không gian metric tách vi cấu trúc nét. `ConvNeXt-tiny + CosFace` kết hợp `VLAD` giải quyết được độc lập nội dung và chạy cả lớp chỉ trong `1,5–2 phút`. |
| **3** | *Sao không dùng chung 1 kiến trúc cho cả Tự luận và Đầu trang?* | Hai miền ngược bản chất: Tự luận **khác nội dung** giữa các buổi nên phải bỏ vị trí bằng `VLAD`; Đầu trang **trùng nội dung** nhưng quá ít nét cho `VLAD`, nên dùng lưới `6×16` + đối sánh đàn hồi `(±1)` giúp vượt bài dài `+11,5%` ở mức `5% FPR`. |
| **4** | *Hệ số `0,6745` ở đâu ra và `z < -2,0` nghĩa là gì?* | Trên phân bố chuẩn, $\text{MAD} \approx 0,6745\,\sigma$, nên nhân `0,6745` đưa độ lệch MAD về đúng thang đo $\sigma$ mà vẫn giữ được điểm sụp đổ `50%`. Ngưỡng `z < -2,0` nghĩa là điểm tương đồng tụt thấp hơn trung vị lớp khoảng `2` độ lệch chuẩn. |
| **5** | *Môn chỉ thi cuối kỳ 1 lần duy nhất (1 bài/SV) thì xử lý sao?* | Mô hình hiện tại cần `≥ 2` buổi của cùng thí sinh (hoặc mượn bài thi giấy đã lưu từ kỳ trước/môn khác). Để xử lý độc lập trên 1 buổi thi duy nhất cần bổ sung thêm vòng **đối chiếu ngang cùng buổi** giữa các thí sinh với nhau. |
| **6** | *Có nguy cơ overfit vào 48 SV lớp kiểm chứng không?* | Backbone tiền huấn luyện trên bộ `CVL` (`310` người viết) tách biệt hoàn toàn; kiểm chứng trên lớp thực tế tuân thủ `Writer-Disjoint` (không rò rỉ người viết vào backbone, từ điển `VLAD` hay tập nền) và đã test chéo `Same-Text`. Dù vậy vẫn cần thêm dữ liệu nhiều lớp và nhiều máy scan khác để đánh giá độ tổng quát hoá. |
