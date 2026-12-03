# BÁO CÁO KỸ THUẬT & GIẢI PHÁP SẢN PHẨM
## Hệ thống Sàng lọc Dấu hiệu Thi hộ qua Chữ viết tay (`ThiHo`)

---

## 1. Đặt vấn đề & Định vị hệ thống

Trong các kỳ thi trên giấy quy mô đại học, việc phát hiện sinh viên nhờ người khác thi hộ ở một buổi kiểm tra (giữa kỳ, kiểm tra định kỳ hoặc cuối kỳ) gần như bất khả thi nếu giám thị phải đối chiếu thủ công hàng trăm tờ bài thi.

**`ThiHo`** được xây dựng như một **trợ lý sàng lọc thông minh** cho Giảng viên và Phòng Khảo thí:
- Hệ thống tự động đối chiếu chữ viết của **cùng một sinh viên qua các đợt thi khác nhau** trong học phần.
- Thay vì tự động kết luận kỷ luật, hệ thống xếp hạng và gom **1–3 hồ sơ có dấu hiệu bất thường rõ nhất trong lớp** lên đầu bảng kèm ảnh đối chiếu đặt cạnh nhau để con người xác minh trong vài chục giây.

---

## 2. Dữ liệu đầu vào là gì?

Hệ thống tiếp nhận trực tiếp **bản quét (scan) bài thi giấy** của một lớp học phần qua tối thiểu **2 đợt thi** (ví dụ: *Kiểm tra buổi 2*, *Giữa kỳ*, *Cuối kỳ*):
- **Định dạng hỗ trợ:** Tệp PDF quét chung cả xấp bài của lớp, tệp nén `.zip`, hoặc ảnh chụp/scan rời (`.jpg`, `.png`, `.tif`).
- **Các loại phiếu thi hỗ trợ đồng thời:**
  1. **Phiếu gộp:** Nửa trên tô trắc nghiệm, nửa dưới viết tự luận.
  2. **Phiếu trắc nghiệm thuần:** Toàn bộ mặt giấy chỉ tô đáp án, chỉ có phần Họ tên, Ngày sinh, Chữ ký viết tay ở đầu trang.
  3. **Giấy tự luận thuần:** Nhiều trang viết bài giải.
- **Các tình huống nhiễu thực tế đã tính đến:** Giấy quét bị nghiêng/lệch hoặc mất góc; sinh viên bỏ trống ngày sinh hoặc quên ký tên; viết nhầm rồi gạch xoá; ghi thừa mã sinh viên ở cuối dòng họ tên; bỏ giấy trắng/viết rất ít ở phần tự luận; hoặc chất lượng máy scan đậm/nhạt khác nhau giữa các đợt thi.

---

## 3. Quy trình tiền xử lý dữ liệu ban đầu

Trước khi đưa vào AI phân tích, mỗi trang giấy thi đi qua **4 bước làm sạch tự động** để máy chỉ học *nét chữ thật*, không bị đánh lừa bởi khổ giấy hay dòng kẻ:

1. **Tự động tách xấp PDF theo Mã sinh viên (cho khâu vận hành phòng thi):**
   - Với xấp PDF quét gộp cả lớp, hệ thống nhận diện khung bảng `8 cột × 10 hàng` của phần tô tròn MSSV, kéo phẳng chống nghiêng và đọc 8 chữ số tự động.
   - *Xử lý thông minh bài nhiều tờ:* Nếu tờ tự luận phía sau bị sinh viên bỏ trống không tô lại MSSV, máy tự ghép nối tiếp vào sinh viên tờ trước; ngược lại, nếu tờ đầu của một bài mới bị quên tô, máy tách riêng và gắn cờ để giáo vụ nhìn ảnh viết tay điền bù trong 2 giây.
2. **Căn phẳng trang giấy & Nhận diện loại phiếu:**
   - Render PDF ở độ phân giải chuẩn `200 dpi`, tìm 4 mốc đen ở 4 góc giấy để kéo phẳng hình học (*Homography*, tự động dự phòng *Affine* nếu rách 1 góc).
   - Tự phân loại từng trang là *Phiếu gộp*, *Trắc nghiệm* hay *Tự luận* dựa trên cấu trúc lưới chấm tròn, từ đó cắt đúng toạ độ **Vùng bài làm** và **Vùng thông tin thí sinh**.
3. **Xoá dòng kẻ theo 2 cơ chế riêng biệt:**
   - **Ở vùng bài làm tự luận:** Chuyển ảnh sang đen trắng thích nghi (chống loang bóng giấy) và xoá sạch dòng kẻ ngang/dọc, sau đó đếm tổng số nét chữ. Những bài viết quá ít (dưới `80` nét) được đánh dấu không đủ chữ tự luận để tránh chấm sai.
   - **Ở vùng thông tin đầu trang:** Vì chữ họ tên ngắn và hay đè lên dòng kẻ, thuật toán **giữ nguyên các điểm mà nét bút cắt xuyên qua dòng kẻ** để chữ không bị đứt đoạn.
4. **Lọc sạch thói quen điền thông tin lộn xộn của sinh viên:**
   - **Chủ động bỏ dòng Lớp** (vì thực tế sinh viên lúc ghi tên lớp hành chính, lúc ghi mã môn học, lúc gạch xoá).
   - **Tự lọc từ bị gạch xoá** và **tự cắt bỏ cụm ghi thừa cách xa** ở cuối dòng tên (như thói quen ghi kèm MSSV sau họ tên).
   - **Linh hoạt với ô bỏ trống:** Nếu một trong hai bài bị quên ký tên hoặc bỏ trống ngày sinh, hệ thống tự bỏ qua ô đó và chỉ so sánh trên các ô cả hai bài cùng điền.

---

## 4. Thuật toán xử lý cho từng trường hợp

Trên một tờ giấy thi có hai vùng chữ khác bản chất: **bài tự luận** (mỗi buổi viết nội dung khác nhau → cần đo *thói quen nét chữ*) và **thông tin đầu trang** (nội dung giống nhau → so trực tiếp *từng vị trí chữ*). Vì vậy hệ thống tách thành **2 nhánh độc lập**:

```mermaid
flowchart LR
    A["Bài thi quét PDF"] --> B["Làm sạch & Xoá dòng kẻ"]
    B --> C["Nhánh 1: Tự luận (>= 2–3 dòng)"]
    B --> D["Nhánh 2: Họ tên & Chữ ký (mọi đề)"]
    C --> E["ConvNeXt + VLAD + E-SVM + LOO"]
    D --> F["Dải 96x256 + Đối sánh cột + s-norm"]
    E --> G["So độ lệch trong lớp (Z-score theo Trung vị)"]
    F --> G
    G --> H["Xếp hạng nghi vấn & Duyệt Side-by-Side"]
```

### Trường hợp 1: Bài có Tự luận (từ ~2–3 dòng chữ trở lên)

| Bước | Cách hoạt động | Kỹ thuật sử dụng |
|---|---|---|
| **1. Soi dáng nét** | Cắt trang viết thành các ô nhỏ `224×224`; AI chỉ ghi nhận thói quen tay (độ nghiêng, độ cong, cách móc nét), không đọc nội dung câu trả lời. | Mạng **ConvNeXt-tiny** học theo góc **CosFace** (gom nét cùng người lại gần, đẩy nét người lạ ra xa). |
| **2. Lập "vân tay bài thi"** | Tổng hợp toàn bộ nét chữ trên trang theo `32` kiểu nét điển hình thành một mã cố định — bài dài 1 trang hay 4 trang đều so công bằng. | Gom cụm **VLAD** (chuẩn phổ biến trong nhận diện người viết). |
| **3. So cặp theo bối cảnh lớp** | Khi so Bài A và Bài B, máy đối chứng thêm với bài các bạn khác trong lớp để không bị đánh lừa khi một đợt thi quét mờ/đậm hơn bình thường. | Bộ phân loại tuyến tính **Exemplar-SVM**. |
| **4. Chỉ mặt tờ bài lệch** | Với sinh viên có từ 3 bài trở lên, bài nào cứ ghép với các bài còn lại đều tụt điểm mạnh nhất sẽ được chỉ đích danh là tờ nghi vấn. | So sánh loại trừ **LOO (Leave-One-Out)** kết hợp chéo 2 tổ hợp mô hình độc lập. |

### Trường hợp 2: Đề 100% Trắc nghiệm hoặc Sinh viên bỏ giấy trắng (dưới 2–3 dòng)

| Bước | Cách hoạt động | Kỹ thuật sử dụng |
|---|---|---|
| **1. Chuẩn hoá ô chữ ngắn** | Đưa từng ô sạch (*Họ tên*, *Ngày sinh*, *Chữ ký*) về cùng dải ngang `96×256` giữ nguyên tỷ lệ chữ. | Mạng **ConvNeXt-tiny** huấn luyện riêng cho dải chữ ngắn. |
| **2. So song song từ trái sang phải** | Chia dải chữ thành 16 khúc ngang và đối chiếu từng vị trí, cho phép xê dịch nhẹ `±1` khúc để chịu được độ giãn tay giữa các buổi. | **Đối sánh cột đàn hồi** theo không gian ngang. |
| **3. Cân bằng thang điểm** | Quy chiếu điểm giống với các ô cùng loại của bạn khác trong lớp để tên ngắn và tên dài có thang đo công bằng. | Chuẩn hoá đối xứng **s-norm** (dùng phổ biến trong xác thực giọng nói và chữ ký). |

### Bước cuối: Chấm mức độ bất thường theo lớp
- Thay vì đặt một ngưỡng điểm cố định (dễ sai khi đổi máy scan hay loại giấy), hệ thống xếp hạng cả lớp theo độ nhất quán nét chữ, lấy **Trung vị (Median)** làm mốc `0` và dùng **độ phân tán trung vị (MAD)** để tính chỉ số lệch **`z-score`** cho từng sinh viên. Cách này không bị kéo lệch kể cả khi trong lớp có vài ca thi hộ điểm rất thấp.
- Sinh viên có **`z < -2.0`** (lệch hơn mặt bằng chung của lớp quá 2 độ lệch chuẩn) sẽ được gắn cờ **Nghi vấn rõ** (nhiều nhánh cùng báo) hoặc **Cần xem thêm** (1 nhánh báo) để giảng viên mở ảnh đối chiếu trực tiếp.

---

## 5. Thước đo đánh giá (Metrics) & Kết quả kiểm chứng thực tế

Do tính bảo mật học đường, thế giới không có bộ dữ liệu công khai gắn nhãn sẵn các ca kỷ luật thi hộ thật. Theo chuẩn nghiên cứu quốc tế, hệ thống được kiểm chứng bằng **2 phương pháp bổ trợ chặt chẽ** trên dữ liệu thật của lớp `AIT2004_2` (`48` sinh viên, `131` bài thi, `239` trang):

### 5.1 Giải thích các chỉ số đánh giá (Metrics) cho người ngoài ngành
- **`ROC-AUC` (thang `0% – 100%`, càng gần `100%` càng tốt):** Xác suất để hệ thống chấm một ca **thi hộ thật** có điểm nghi vấn nặng hơn một **sinh viên ngay tình** bất kỳ. Mức `50%` là đoán mò; trên `95%` là phân tách rất sắc nét.
- **`Tỉ lệ phát hiện @ Báo nhầm` (`Recall @ FPR`):** Cho biết *"Nếu giảng viên chấp nhận hệ thống báo nhầm tối đa K bạn trong lớp, thì máy tóm được bao nhiêu phần trăm các ca thi hộ?"*. Đây là chỉ số thực tế nhất cho công tác khảo thí.
- **Chống rò rỉ dữ liệu tuyệt đối:** Sinh viên nào đang bị chấm thì hệ thống bắt buộc dùng phiên bản mô hình **chưa từng nhìn thấy chữ viết của sinh viên đó** lúc học, đồng thời loại bỏ hoàn toàn các bài trong bộ đang chấm khỏi tập nền đối chứng `cohort`.

### 5.2 Kết quả kiểm chứng thực chất (đã loại bỏ hoàn toàn rò rỉ)

| Hạng mục kiểm chứng | Kịch bản đánh giá | Kết quả đạt được | Ý nghĩa thực tế |
|---|---|---|---|
| **1. Nhánh Tự luận** (`41` bộ thật vs `4.644` bộ thi hộ chéo) | Phân tách tổng thể (`ROC-AUC`) | **`98,3%`** (`0.983`) | Khả năng phân biệt người thật / người viết hộ rất cao. |
| | Chế độ tự động cắt vạch (`z < -2.0`) | Bắt **`84,5%`** (nhầm `1/41`) | Máy tự gắn cờ đỏ bắt được gần 85% ca gian lận. |
| | Chấp nhận xem nhầm `1/41` SV (`~2,4%`) | Bắt **`91,9%`** | Duyệt top 1–2 đầu bảng tóm được hơn 9/10 ca thi hộ. |
| | Chấp nhận xem nhầm `3/41` SV (`~7,3%`) | Bắt **`96,7%`** | Duyệt mắt thường **top 3–4 hồ sơ đầu bảng** tóm gần **97%** ca thi hộ. |
| **2. Nhánh Đầu trang** *(Đối chứng 100% cùng mặt chữ, không lộ tên)* | Hai người khác nhau viết trùng chữ Họ (`Nguyễn`, `Bùi`, `Lê`...) | **`ROC-AUC = 88,2%`** | Cao hơn `+11,5%` (tại mức nhầm 5%) so với lấy mô hình bài dài áp vào chữ ngắn. |
| | Hai người khác nhau cùng viết năm sinh `2006` | **`ROC-AUC = 75,3%`** | Chỉ với 4 chữ số giống hệt nhau vẫn nhận diện được thói quen nét viết. |
| **3. Giả lập đề 100% Trắc nghiệm** *(che sạch phần tự luận)* | Chấm toàn lớp `48` SV chỉ bằng Họ tên & Chữ ký | Chấm đủ **`46/46`** SV có `≥ 2` bài | **Cứu trọn 5/5 SV ít chữ** trước đây bị bỏ sót; vẫn đưa đúng nghi phạm thật `24020607` lên **hạng `#1` (`z = -4.03`)**. |
| **4. Chạy thật toàn lớp `AIT2004_2`** | Kết hợp độc lập cả 2 nhánh | **1 ca `Rõ` (`24020607`)** + **1 ca `Cần xem`** | Ca `24020607` bị cả hai nhánh đồng loạt xếp **hạng `#1`**, chỉ đích danh tờ `buoi8` khác hẳn nét chữ và chữ ký khi đối chiếu mắt thường. |

---

## 6. Yêu cầu vận hành & Giới hạn cần lưu ý

- **Phần cứng gọn nhẹ:** Chạy tốt trên máy chủ hoặc laptop văn phòng **chỉ có CPU** (RAM 8–16 GB, mất ~5–8 phút cho lớp 50 SV); nếu có GPU phổ thông `≥ 4 GB VRAM`, chỉ mất **~1,5 – 2 phút / lớp**.
- **Giới hạn đã biết:**
  1. Lớp có dưới `10` sinh viên đủ điều kiện sẽ không bật cờ tự động `z < -2.0` (chỉ xếp thứ hạng để người duyệt xem) nhằm tránh thống kê sai trên mẫu nhỏ.
  2. Chất lượng máy quét giữa các đợt nên tương đồng (tránh một đợt quét quá mờ so với các đợt còn lại).
  3. Sinh viên chỉ đi thi đúng 1 buổi duy nhất thì không có bài đối chiếu nên được phân nhóm riêng.
- **Nguyên tắc sử dụng:** Mọi cảnh báo đều kèm giao diện **đặt hai bài thi cạnh nhau (Side-by-Side)** để giảng viên xác minh trực quan và tự bấm xác nhận trước khi xuất biên bản Excel/HTML.
