# Tóm tắt kết quả đánh giá (thiho evaluate)

## 1. Cấu hình đơn lẻ

| Cấu hình | Tập | Nhầm 1 | Nhầm 3 | z < -2 (nhầm · bắt) | AUROC |
|---|---|---|---|---|---|
| M1, VLAD+emb, E-SVM, LOO | day_du | 4441/4644 (95.6%) | 4549/4644 (98.0%) | 1/41 · 3448/4644 (74.2%) | 0.98910 |
| M1, chỉ VLAD, E-SVM, LOO | day_du | 4295/4644 (92.5%) | 4516/4644 (97.2%) | 0/41 · 919/4644 (19.8%) | 0.98923 |
| M2, VLAD+emb, E-SVM, LOO | day_du | 4273/4644 (92.0%) | 4593/4644 (98.9%) | 1/41 · 4061/4644 (87.4%) | 0.98132 |
| M2, chỉ VLAD, E-SVM, LOO | day_du | 3598/4644 (77.5%) | 4523/4644 (97.4%) | 1/41 · 2213/4644 (47.7%) | 0.97434 |
| M0, VLAD+emb, E-SVM, LOO | day_du | 4383/4644 (94.4%) | 4530/4644 (97.5%) | 1/41 · 1769/4644 (38.1%) | 0.97604 |
| M0, chỉ VLAD, E-SVM, LOO | day_du | 4544/4644 (97.8%) | 4577/4644 (98.6%) | 0/41 · 1687/4644 (36.3%) | 0.98298 |
| M1, VLAD+emb, E-SVM, LOO | chuan | 218/235 (92.8%) | 225/235 (95.7%) | 1/41 · 177/235 (75.3%) | 0.97935 |
| M1, chỉ VLAD, E-SVM, LOO | chuan | 210/235 (89.4%) | 220/235 (93.6%) | 0/41 · 54/235 (23.0%) | 0.97634 |
| M2, VLAD+emb, E-SVM, LOO | chuan | 216/235 (91.9%) | 229/235 (97.4%) | 1/41 · 204/235 (86.8%) | 0.97374 |
| M2, chỉ VLAD, E-SVM, LOO | chuan | 177/235 (75.3%) | 222/235 (94.5%) | 1/41 · 104/235 (44.3%) | 0.96347 |
| M0, VLAD+emb, E-SVM, LOO | chuan | 218/235 (92.8%) | 225/235 (95.7%) | 1/41 · 83/235 (35.3%) | 0.96658 |
| M0, chỉ VLAD, E-SVM, LOO | chuan | 226/235 (96.2%) | 227/235 (96.6%) | 0/41 · 81/235 (34.5%) | 0.97250 |
| M1, VLAD+emb, E-SVM, LOO | day_du_khong_ro_ri_cohort | 4270/4644 (91.9%) | 4403/4644 (94.8%) | 1/41 · 3302/4644 (71.1%) | 0.98268 |
| M2, VLAD+emb, E-SVM, LOO | day_du_khong_ro_ri_cohort | 4055/4644 (87.3%) | 4491/4644 (96.7%) | 1/41 · 3875/4644 (83.4%) | 0.97626 |
| M0, VLAD+emb, E-SVM, LOO | day_du_khong_ro_ri_cohort | 4196/4644 (90.4%) | 4400/4644 (94.7%) | 1/41 · 1728/4644 (37.2%) | 0.96879 |
| M1, VLAD+emb, E-SVM, LOO | chuan_khong_ro_ri_cohort | 215/235 (91.5%) | 219/235 (93.2%) | 1/41 · 170/235 (72.3%) | 0.97665 |
| M2, VLAD+emb, E-SVM, LOO | chuan_khong_ro_ri_cohort | 205/235 (87.2%) | 227/235 (96.6%) | 1/41 · 196/235 (83.4%) | 0.97167 |
| M0, VLAD+emb, E-SVM, LOO | chuan_khong_ro_ri_cohort | 207/235 (88.1%) | 222/235 (94.5%) | 1/41 · 83/235 (35.3%) | 0.96409 |

## 2. Quy tắc kết hợp (ngưỡng z < -2 riêng từng mô hình)

| Quy tắc | Tập | Nhầm · Bắt |
|---|---|---|
| M1 hoặc M2 | day_du | 1/41 · 4086/4644 (88.0%) |
| M1 và M2 | day_du | 1/41 · 3423/4644 (73.7%) |
| Ít nhất 1 trong 3 (M0, M1, M2) | day_du | 1/41 · 4086/4644 (88.0%) |
| Ít nhất 2 trong 3 (M0, M1, M2) | day_du | 1/41 · 3439/4644 (74.1%) |
| Cả 3 cùng báo (M0, M1, M2) | day_du | 1/41 · 1753/4644 (37.7%) |
| M1 hoặc M2 | chuan | 1/41 · 206/235 (87.7%) |
| M1 và M2 | chuan | 1/41 · 175/235 (74.5%) |
| Ít nhất 1 trong 3 (M0, M1, M2) | chuan | 1/41 · 206/235 (87.7%) |
| Ít nhất 2 trong 3 (M0, M1, M2) | chuan | 1/41 · 175/235 (74.5%) |
| Cả 3 cùng báo (M0, M1, M2) | chuan | 1/41 · 83/235 (35.3%) |
| M1 hoặc M2 | day_du_khong_ro_ri_cohort | 1/41 · 3924/4644 (84.5%) |
| M1 và M2 | day_du_khong_ro_ri_cohort | 1/41 · 3253/4644 (70.0%) |
| Ít nhất 1 trong 3 (M0, M1, M2) | day_du_khong_ro_ri_cohort | 1/41 · 3926/4644 (84.5%) |
| Ít nhất 2 trong 3 (M0, M1, M2) | day_du_khong_ro_ri_cohort | 1/41 · 3270/4644 (70.4%) |
| Cả 3 cùng báo (M0, M1, M2) | day_du_khong_ro_ri_cohort | 1/41 · 1709/4644 (36.8%) |
| M1 hoặc M2 | chuan_khong_ro_ri_cohort | 1/41 · 199/235 (84.7%) |
| M1 và M2 | chuan_khong_ro_ri_cohort | 1/41 · 167/235 (71.1%) |
| Ít nhất 1 trong 3 (M0, M1, M2) | chuan_khong_ro_ri_cohort | 1/41 · 199/235 (84.7%) |
| Ít nhất 2 trong 3 (M0, M1, M2) | chuan_khong_ro_ri_cohort | 1/41 · 167/235 (71.1%) |
| Cả 3 cùng báo (M0, M1, M2) | chuan_khong_ro_ri_cohort | 1/41 · 83/235 (35.3%) |

## 3. Phân rã số bộ giả bắt được giữa các mô hình

- **day_du**: chi_M1: 25, chi_M2: 638, ca_M1_M2: 3423, chi_M0_ngoai_M1_M2: 0
- **chuan**: chi_M1: 2, chi_M2: 29, ca_M1_M2: 175, chi_M0_ngoai_M1_M2: 0
- **day_du_khong_ro_ri_cohort**: chi_M1: 49, chi_M2: 622, ca_M1_M2: 3253, chi_M0_ngoai_M1_M2: 2
- **chuan_khong_ro_ri_cohort**: chi_M1: 3, chi_M2: 29, ca_M1_M2: 167, chi_M0_ngoai_M1_M2: 0

## 4. Kiểm tra độ lệch theo việc người viết giả đã được học

| Mô hình | Nhóm người viết giả | Số bộ giả | Bắt @ nhầm 1 | Bắt @ z < -2 |
|---|---|---|---|---|
| M1 | Đã được học | 2258 | 2154 (95.4%) | 1646 (72.9%) |
| M1 | Chưa được học | 2386 | 2287 (95.9%) | 1802 (75.5%) |
| M2 | Đã được học | 3388 | 3113 (91.9%) | 2949 (87.0%) |
| M2 | Chưa được học | 1256 | 1160 (92.4%) | 1112 (88.5%) |

## 5. Bootstrap theo sinh viên (KTC 95%)

| So sánh | Nhầm 1: chênh / KTC 95% | Nhầm 3: chênh / KTC 95% |
|---|---|---|
| M1 - M2 | +3.62% [-2.39; +34.33] | -0.95% [-2.05; +6.15] |
| M1 - M0 | +1.25% [-2.38; +48.43] | +0.41% [-2.09; +3.67] |
| M2 - M0 | -2.37% [-3.03; +15.86] | +1.36% [-2.89; +2.34] |
