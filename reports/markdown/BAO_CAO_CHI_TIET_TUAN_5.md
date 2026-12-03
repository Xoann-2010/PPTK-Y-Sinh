# BÁO CÁO CHI TIẾT TUẦN 5: GIẢI THÍCH MÔ HÌNH (XAI), AUDIT CA NGOẠI LAI, ĐỘ BẤT ĐỊNH LÂM SÀNG & HIỆU CHỈNH HẬU XỬ LÝ

**Đề tài:** Phân tích hồi quy sâu ước lượng góc Cobb cột sống cổ từ ảnh X-quang trên bộ dữ liệu CSXA (Cervical Spine X-ray Assessment)  
**Thời điểm hoàn tất chạy pipeline cuối (`task-750`):** `2026-12-01 16:53:21` → `2026-12-01 16:56:33` (**Tổng thời gian thực: `192.32 giây`** trên GPU NVIDIA GeForce RTX 4050 Laptop; lần chạy gốc trước khi tinh chỉnh nhãn Hình 14–15 hoàn tất trong `209.76 giây`)  
**Dữ liệu đánh giá độc lập:** Test `N = 748` phim X-quang (đối chiếu 100% với **23 điểm mốc giải phẫu chuẩn vàng C2–C7** từ `datasets-JSON`, `0` ca thiếu khóa C2/C7); Hiệu chỉnh hậu xử lý khớp tham số hoàn toàn trên Validation (`N = 743`, zero-leakage).

---

## 1. Tóm tắt mục tiêu và thành phần triển khai Tuần 5

Sau khi Tuần 4 chứng minh `5-Arch Weighted Opt + TTA-3` đạt `Test MAE = 2.5949°`, `Within ±5° = 87.97%`, `ICC(2,1) = 0.9597` nhưng vẫn tồn tại hai vấn đề mở:
1. Liệu mạng CNN/ConvNeXt có thực sự tập trung vào hai bản đáy giải phẫu **C2 và C7** thay vì ăn gian theo nền cổ, cổ áo hoặc xương đòn (học tắt)?
2. Vì sao vẫn còn 12.03% ca vượt ngưỡng ±5° (`90/748` ca), đâu là cơ chế sai số ở các ca ngoại lai nặng nhất, có thể phát hiện trước bằng **độ bất định dự đoán (Predictive Uncertainty)** không, và **Bland-Altman Proportional Bias (`slope = -0.0604`)** có thể triệt tiêu hoàn toàn không gây rò rỉ dữ liệu hay không?

Tuần 5 đã xây dựng và chạy thông suốt hệ thống 4 mô-đun phân tích chuyên sâu tại [run_week5.py](file:///C:/HUST/PPTK/run_week5.py), [xai_week5.py](file:///C:/HUST/PPTK/src/xai_week5.py) và [visualize_week5.py](file:///C:/HUST/PPTK/src/visualize_week5.py):

| Bước | Thời gian (`task-750`) | Nhiệm vụ kỹ thuật | Sản phẩm đầu ra |
| :--- | :---: | :--- | :--- |
| **Bước 1** | `117.84s` | Định lượng định vị giải phẫu XAI (**Multi-Scale LayerCAM Stage 3+4** & **Eigen-CAM Stage 4**) trên toàn bộ **748 ca Test** | [table9_week5_xai_localization.csv](file:///C:/HUST/PPTK/outputs/tables/table9_week5_xai_localization.csv) |
| **Bước 2** | `9.33s` | Audit định tính & định lượng **Top 5 ca chuẩn nhất** vs **Top 10 ca ngoại lai**, tính chỉ số che khuất vai `C7 Visibility Ratio`, xuất Hình 13–14 | [table10_week5_outlier_audit.csv](file:///C:/HUST/PPTK/outputs/tables/table10_week5_outlier_audit.csv), Hình 13–14 |
| **Bước 3** | `64.04s` | Lượng hóa độ bất định tổng hợp (`σ_arch` + `σ_tta` → `σ_total` & `Composite Triage`), chạy **Risk-Coverage Selective Referral** (`0% → 25%`) | [table11_week5_uncertainty_referral.csv](file:///C:/HUST/PPTK/outputs/tables/table11_week5_uncertainty_referral.csv), Hình 15 |
| **Bước 4** | `1.05s` | Khớp **OLS**, **Deming Inverse**, **Passing-Bablok Inverse** trên Validation (`N=743`) và kiểm định trên Test (`N=748`) | [table12_week5_posthoc_calibration.csv](file:///C:/HUST/PPTK/outputs/tables/table12_week5_posthoc_calibration.csv), [test_preds_ensemble_pb_calibrated.csv](file:///C:/HUST/PPTK/outputs/logs/test_preds_ensemble_pb_calibrated.csv), Hình 16 |

---

## 2. Phân tích định lượng XAI: Khả năng khóa vùng giải phẫu C2–C7 (Bảng 9, Hình 13)

Để đo chính xác mức độ "nhìn đúng chỗ" trên cột sống cổ, chúng tôi dựng đa giác vùng giải phẫu chuẩn vàng từ **23 mốc JSON** (bao quanh thân đốt C2–C7, nới biên giải phẫu đồng nhất), chiếm trung bình **`14.17%`** diện tích khung ảnh hợp lệ (`valid_box`). Hai thước đo chính:
- **Pointing Game (%):** Tỉ lệ ca mà điểm sáng cực đại của bản đồ nhiệt CAM rơi trúng vào bên trong đa giác C2–C7.
- **C2–C7 Attention Share (%) & ROI Enrichment (×):** Phần trăm năng lượng bản đồ nhiệt tập trung trong vùng C2–C7 và hệ số làm giàu so với phân bố đều (`Attention Share / ROI Area`).

| Phương pháp XAI | Nhóm ảnh | N | Pointing Game (%) | C2–C7 Attention Share (%) | C2–C7 ROI Area (%) | ROI Enrichment (×) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `ResNet-34 (Multi-Scale LayerCAM)` | All Test | 748 | 88.64 | 37.55 | 14.17 | 2.68 |
| `ResNet-34 (Multi-Scale LayerCAM)` | Straight | 258 | 84.50 | 34.74 | 13.95 | 2.52 |
| `ResNet-34 (Multi-Scale LayerCAM)` | Lordosis | 264 | 98.48 | 41.97 | 14.41 | 2.95 |
| `ResNet-34 (Multi-Scale LayerCAM)` | S-shaped | 149 | 92.62 | 38.11 | 14.28 | 2.69 |
| `ResNet-34 (Multi-Scale LayerCAM)` | **Kyphosis** | **77** | **61.04** | **30.76** | 13.86 | **2.24** |
| `ConvNeXt-Tiny (Eigen-CAM Stage 4)` | All Test | 748 | **100.00** | 40.95 | 14.17 | 2.91 |
| `ConvNeXt-Tiny (Multi-Scale LayerCAM)` | **All Test** | **748** | **99.60** | **49.47** | **14.17** | **3.53** |
| `ConvNeXt-Tiny (Multi-Scale LayerCAM)` | Straight | 258 | 100.00 | 49.53 | 13.95 | 3.59 |
| `ConvNeXt-Tiny (Multi-Scale LayerCAM)` | Lordosis | 264 | 99.62 | 49.22 | 14.41 | 3.45 |
| `ConvNeXt-Tiny (Multi-Scale LayerCAM)` | S-shaped | 149 | 99.33 | 49.96 | 14.28 | 3.54 |
| `ConvNeXt-Tiny (Multi-Scale LayerCAM)` | **Kyphosis** | **77** | **98.70** | **49.16** | 13.86 | **3.57** |
| `Fused Dual-Backbone CAM` | All Test | 748 | 98.66 | 45.95 | 14.17 | 3.28 |

> **Phát hiện khoa học trọng tâm:** Bảng 9 lý giải trực tiếp ưu thế hồi quy của `ConvNeXt-Tiny` đã ghi nhận ở Tuần 3–4. Trong khi `ResNet-34` bị trượt tâm chú ý trên nhóm khó **Kyphosis** (`Pointing Game` tụt còn **`61.04%`**, `Attention Share = 30.76%`), thì **`ConvNeXt-Tiny Multi-Scale LayerCAM`** duy trì khả năng khóa cột sống C2–C7 gần như tuyệt đối (**`99.60%` toàn tập Test**, **`98.70%` trên Kyphosis**) và gom **`49.47%`** tổng năng lượng chú ý vào chỉ **`14.17%`** diện tích giải phẫu (**làm giàu `3.53×`**). Kết hợp hai kiến trúc qua `Fused Dual-Backbone CAM` đạt **`98.66%`** Pointing Game và **`3.28×`** Enrichment.

![Hình 13: Lưới giải phẫu Multi-Scale LayerCAM & Eigen-CAM trên 4 hình thái cột sống cổ](outputs/figures/fig13_week5_gradcam_anatomical_grid.png)

---

## 3. Audit định tính & định lượng ca chuẩn xác nhất vs. ca ngoại lai nặng nhất (Bảng 10, Hình 14)

Đối chiếu toàn bộ **748 ca Test** (trung bình chỉ số độ rõ vùng C7 `C7 Vis` = `0.5436`), Bảng 10 trình bày 5 ca ước lượng chính xác nhất và 10 ca có sai số tuyệt đối lớn nhất (xếp hạng theo `|Error|` của `Ens Weighted TTA-3`):

| Nhóm | Patient ID | Ảnh | Hình thái | Tuổi/Giới | GT (°) | Opt (°) | TTA-3 (°) | \|Error\| (°) | Arch SD (°) | C7 Vis | Cơ chế sai số / Đồng thuận xác định |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Top 5 Best | `P_3286` | `3286139.png` | Straight | 39/F | +3.47 | +3.40 | +3.46 | **0.01** | 0.84 | 0.4846 | Exact Anatomical Consensus |
| Top 5 Best | `P_2720` | `2720132.png` | Kyphosis | 32/F | +1.86 | +1.97 | +1.87 | **0.01** | 1.15 | 0.9784 | Exact Anatomical Consensus |
| Top 5 Best | `P_3695` | `3695146.png` | Lordosis | 46/F | +7.02 | +7.59 | +7.03 | **0.01** | 2.61 | 0.5533 | Exact Anatomical Consensus |
| Top 5 Best | `P_3151` | `3151137.png` | Straight | 37/F | +4.68 | +4.18 | +4.67 | **0.01** | 2.34 | 0.2184 | Exact Anatomical Consensus |
| Top 5 Best | `P_0723` | `0723153.png` | S-shaped | 53/F | +13.46 | +13.76 | +13.44 | **0.02** | 0.47 | 0.8248 | Exact Anatomical Consensus |
| **Outlier #1** | `P_0562` | `0562139.png` | **Kyphosis** | 39/F | **-32.39** | -13.36 | -13.92 | **18.47** | **2.97** | 0.7442 | Extreme Negative Tail + C7 Shoulder Occlusion |
| **Outlier #2** | `P_3833` | `3833150.png` | **Kyphosis** | 50/F | **+21.94** | +5.12 | +4.13 | **17.81** | 1.46 | **0.4491** | Focal-vs-Global Kyphosis Paradox + Occluded C7 |
| Outlier #3 | `P_3113` | `3113136.png` | Straight | 36/F | +21.20 | +11.61 | +11.66 | 9.54 | 1.54 | 0.3764 | Low-Contrast C7 Endplate (Shoulder Overlap) |
| Outlier #4 | `P_2708` | `2708132.png` | Lordosis | 32/F | +23.65 | +14.40 | +14.15 | 9.50 | 1.77 | 0.4978 | Subtle Endplate Boundary / Morphological Ambiguity |
| Outlier #5 | `P_2483` | `2483129.png` | Lordosis | 29/F | +31.25 | +22.19 | +21.88 | 9.37 | 0.60 | **0.1907** | High-Lordosis Tail Shrinkage (Regression Dilution) |
| Outlier #6 | `P_3447` | `3447140.png` | Lordosis | 40/F | **+44.38** | +35.31 | +35.04 | 9.34 | **3.53** | 0.4525 | High-Lordosis Tail Shrinkage (Regression Dilution) |
| Outlier #7 | `P_2514` | `2514129.png` | Lordosis | 29/F | +8.32 | +17.71 | +17.48 | 9.16 | 0.83 | 0.3892 | Subtle Endplate Boundary / Morphological Ambiguity |
| Outlier #8 | `P_3321` | `3321139.png` | Straight | 39/F | +6.23 | -2.05 | -2.52 | 8.75 | 1.66 | 0.4263 | Subtle Endplate Boundary / Morphological Ambiguity |
| Outlier #9 | `P_1261` | `1261034.png` | Straight | 34/M | +14.42 | +5.42 | +5.68 | 8.74 | 1.22 | 0.3320 | Low-Contrast C7 Endplate (Shoulder Overlap) |
| Outlier #10 | `P_4529` | `4529027.png` | Lordosis | 27/M | +10.34 | +18.55 | +18.95 | 8.61 | 2.91 | **0.1906** | Low-Contrast C7 Endplate (Shoulder Overlap) |

### Phân tích nguyên nhân gốc trên 2 ca ngoại lai nặng nhất (Kiểm chứng trực tiếp từ X-quang + JSON):
1. **Outlier #1 (`P_0562`, `0562139.png`, Kyphosis, `GT = -32.39°`, `TTA-3 = -13.92°`, `|Error| = 18.47°`):** Thuộc đuôi âm cực đại hiếm gặp trong dữ liệu. Quan sát trực tiếp phim X-quang cho thấy khối mô mềm vùng vai trắng đặc che lấp bản đáy dưới C7 cùng hai kẹp/dấu kim loại nhỏ phía dưới trái. Dù cả 5 kiến trúc đều đồng thuận gù nặng (từ `-9.7°` đến `-16.2°`, `Arch SD = 2.97°`), cơ chế hồi quy co về trung bình (*Regression Dilution*) khiến đầu ra không vươn tới `-32.39°`.
2. **Outlier #2 (`P_3833`, `3833150.png`, Kyphosis, `GT = +21.94°`, `TTA-3 = +4.13°`, `|Error| = 17.81°`):** Đây là nghịch lý **Gù cục bộ – Toàn phần (*Focal-vs-Global Kyphosis Paradox*)**: bệnh nhân được gắn nhãn lâm sàng `Kyphosis` do gập góc cục bộ ở đoạn giữa cổ (C3–C5) và có cầu răng giả kim loại dày ở góc trên trái, nhưng cặp bản đáy toàn phần C2–C7 lại tạo thành góc **dương `+21.94°`** trong khi C7 bị bóng vai chéo che mờ (`C7 Vis = 0.4491`). Vì vậy cả 5 mạng bị kéo xuống vùng thẳng/gù nhẹ (`+3.4°` đến `+7.3°`).
3. **Nhóm Outlier #3–#10 (`8.61°–9.54°`):** Tập trung vào **2 cơ chế lặp lại**: (i) che khuất bản đáy C7 do bóng vai thấp độ tương phản (`P_2483: C7 Vis = 0.1907`, `P_4529: 0.1906`, `P_1261: 0.3320`, `P_3113: 0.3764`); và (ii) co đuôi vùng Lordosis biên lớn (`P_3447: GT = +44.38° → +35.04°`, `P_2483: +31.25° → +21.88°`).

![Hình 14: So sánh trực quan & phân rã dự đoán 5 kiến trúc trên các ca ngoại lai vs ca chuẩn](outputs/figures/fig14_week5_outlier_audit_cases.png)

---

## 4. Lượng hóa độ bất định & Phác đồ Sàng lọc Chuyển tuyến Lâm sàng (Bảng 11, Hình 15)

Chúng tôi kết hợp hai nguồn bất định không cần thêm tham số huấn luyện: độ lệch chuẩn giữa 5 kiến trúc thành viên (`σ_arch`, trung bình `1.4902°`) và độ dao động giữa 3 góc TTA `{0°, -3°, +3°}` (`σ_tta`, trung bình `0.4908°`), tạo thành:
- **Độ bất định toàn phần:** `σ_total = sqrt(σ_arch² + σ_tta²)` (trung bình `1.5999°`; nhóm vượt ngưỡng `>5°` có `Mean = 1.85°` cao hơn có ý nghĩa thống kê so với nhóm `≤5°` là `1.57°`, **Mann-Whitney `p = 0.00065`**, Spearman `r = +0.1288`, `p = 0.00041`).
- **Điểm Sàng lọc Hỗn hợp (Composite Triage Score, zero-leakage):** Kết hợp `σ_total` với khoảng cách tới trung bình tập Train (`train_mean_cobb = 9.0393°`), nâng tương quan với sai số lên **Spearman `r = +0.1484` (`p < 0.0001`), Pearson `r = +0.1934` (`p < 0.0001`), Mann-Whitney `p < 0.0001`**.

| Tỉ lệ chuyển bác sĩ (%) | Số ca chuyển | Ca giữ lại (`N`) | Pure-SD MAE (°) | Triage MAE (°) | Triage RMSE (°) | Triage MedAE (°) | Giữ lại ≤ 3° (%) | Giữ lại ≤ 5° (%) | Retained ICC(2,1) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0%** (Auto 100%) | 0 | 748 | 2.5949 | 2.5949 | 3.3788 | 2.0749 | 64.44 | **87.97** | 0.9597 |
| **5%** | 37 | 711 | 2.4972 | 2.5189 | 3.2451 | 1.9897 | 65.26 | **89.17** | 0.9573 |
| **10%** | 75 | 673 | 2.4860 | 2.4702 | 3.1974 | 1.9487 | 66.57 | **89.30** | 0.9551 |
| **15%** | 112 | 636 | 2.4674 | **2.4208** | 3.1474 | 1.8601 | 67.92 | **89.78** | 0.9498 |
| **20%** | 150 | 598 | 2.4349 | 2.4280 | 3.1543 | 1.8622 | 67.73 | **89.97** | 0.9459 |
| **25%** | 187 | 561 | 2.4333 | **2.3894** | **3.1174** | **1.8518** | **69.16** | **90.37** | 0.9437 |

> **Ý nghĩa vận hành thực tế:** Chỉ cần **chuyển 15% ca bất định nhất (`112/748` ca)** sang bác sĩ chẩn đoán hình ảnh đọc lại (vẫn tự động hóa **85%** quy trình), `MAE` trên phần ca tự động giảm từ **`2.5949°` xuống `2.4208°`**, `MedAE` giảm xuống **`1.8601°`** và tỉ lệ đạt chuẩn `≤ 5°` tiến sát ngưỡng **`90%` (`89.78%`)**; ở ngưỡng chuyển `25%`, tỉ lệ `≤ 5°` vượt **`90.37%`** và `MAE = 2.3894°`.

![Hình 15: Phân bố độ bất định theo tầng sai số lâm sàng & Đường cong Risk-Coverage chuyển tuyến](outputs/figures/fig15_week5_uncertainty_and_referral.png)

---

## 5. Hiệu chỉnh hậu xử lý khử Proportional Bias không rò rỉ dữ liệu (Bảng 12, Hình 16)

Để giải quyết hiện tượng co đuôi (**Proportional Bias slope = `-0.06042`, `p < 0.0001`**) đã phát hiện trên biểu đồ Bland-Altman Tuần 4 mà không đụng tới tập Test, chúng tôi khớp 3 mô hình nghịch đảo tuyến tính hoàn toàn trên tập **Validation (`N = 743`)** rồi áp dụng cố định lên **Test (`N = 748`)**:

| Phương pháp hiệu chỉnh | Công thức khớp trên Validation (`N=743`) | Test MAE (°) | Test RMSE (°) | MedAE (°) | ≤ 5° (%) | ICC(2,1) | Lin CCC | Bias (°) | Prop Bias Slope (`p`) | PB Slope [95% CI] | PB Intercept [95% CI] | Đạt `Slope=1 & Int=0` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Uncalibrated (Weighted Opt)` | `y_cal = y` | **2.5966** | 3.3626 | **2.0763** | **87.97** | 0.9600 | 0.9600 | **-0.1809** | `-0.06042` (`0.0000`) | 0.944 [0.924, 0.965] | +0.41 [+0.21, +0.62] | No |
| `OLS Calibration (Val-fitted)` | `y_cal = 1.0309y - 0.3114` | 2.5977 | **3.3589** | 2.1559 | 87.97 | 0.9613 | 0.9612 | -0.2226 | `-0.02944` (`0.0041`) | 0.974 [0.954, 0.995] | +0.10 [-0.10, +0.32] | Int=0 only |
| `Deming Inverse Cal` | `y_cal = (y - 0.6278) / 0.9340` | 2.6387 | 3.4071 | 2.1590 | 87.70 | 0.9616 | **0.9616** | -0.2356 | `+0.00918` (`0.3697`) | 1.012 [0.991, 1.034] | -0.25 [-0.46, -0.03] | Slope=1 only |
| **`Passing-Bablok Inverse Cal`** | **`y_cal = (y - 0.5669) / 0.9399`** | 2.6286 | 3.3941 | 2.1378 | 87.43 | **0.9617** | **0.9616** | -0.2253 | **`+0.00276` (`0.7876`)** | **1.006 [0.985, 1.027]** | **-0.18 [-0.39, +0.04]** | **Yes** |

> **Đánh giá Trade-off Bias–Variance:** `OLS` chưa khử hết thiên lệch tỉ lệ (`p = 0.0041`), `Deming` còn lệch nhẹ ở intercept (`-0.25°`). Duy nhất **`Passing-Bablok Inverse Calibration`** loại bỏ **100% Proportional Bias (`slope = +0.00276`, `p = 0.7876`)**, đưa cả hệ số góc (`1.0` nằm trong `[0.985, 1.027]`) và tung độ gốc (`0.0` nằm trong `[-0.39, +0.04]`) về chuẩn **đương lượng phương pháp đo lâm sàng hoàn hảo**, đồng thời nâng **`ICC(2,1)` lên `0.9617`** và **`Lin CCC = 0.9616`** (chỉ đánh đổi +0.032° trên MAE toàn cục). Toàn bộ dự đoán Test sau hiệu chỉnh được lưu tại [test_preds_ensemble_pb_calibrated.csv](file:///C:/HUST/PPTK/outputs/logs/test_preds_ensemble_pb_calibrated.csv).

![Hình 16: So sánh Trước vs. Sau Passing-Bablok Inverse Calibration trên Tập Test](outputs/figures/fig16_week5_posthoc_calibration.png)

---

## 6. Kế hoạch định hướng Tuần 6 (Đề xuất tiếp nối trực tiếp từ phát hiện Tuần 5)

Từ 3 nút thắt đã chứng minh bằng số liệu trong Tuần 5 (`Kyphosis` khó ở `ResNet-34`, che khuất `C7` do vai, và hiện tượng *Regression Dilution* ở hai đuôi phân bố), Tuần 6 nên tập trung vào các hướng nâng cấp mô hình & lượng hóa sai số sau:

1. **Khử co đuôi từ hàm mất mát (Distribution-Aware / Tail-Weighted Loss):** Thử nghiệm **LDS (Label Distribution Smoothing) Weighted Smooth-L1** hoặc tăng trọng số cho vùng đuôi góc cực đại (`|Cobb| > 25°` và nhóm thiểu số `Kyphosis` chỉ chiếm ~10% mẫu) nhằm cải thiện các ca như `P_0562 (-32.39°)` và `P_3447 (+44.38°)` ngay từ trong quá trình học đặc trưng, thay vì chỉ kéo dãn hậu xử lý.
2. **Học đa nhiệm dẫn hướng bởi mốc giải phẫu (Auxiliary C2–C7 Endplate Angle / Keypoint Supervision):** Tận dụng **23 điểm mốc JSON** hiện có trên **Train & Validation** để gắn thêm đầu phụ trợ dự đoán **độ nghiêng riêng lẻ bản đáy C2 (`a2`) và bản đáy C7 (`a7`)** song song với nhánh góc Cobb tổng (`a2 - a7`). Tại thời điểm suy luận Test vẫn chỉ cần ảnh X-quang đầu vào (zero landmark dependency), nhưng mạng học được ranh giới bản đáy C7 tốt hơn khi bị vai che lấp hoặc gặp ca nghịch lý gù cục bộ (`P_3833`).
3. **Khoảng tin cậy Split-Conformal Prediction (Validation → Test):** Xây dựng khoảng dự đoán có bảo đảm phủ xác suất hữu hạn (90% / 95% Prediction Interval) hiệu chuẩn trên Validation dựa theo `σ_total` (Conformalized Quantile / Normalized Residual), cung cấp cho bác sĩ biên độ sai số cá thể hóa cho từng phim X-quang.

---

## 7. Danh mục mã nguồn & tệp dữ liệu Tuần 5

- Mã nguồn lõi: [src/xai_week5.py](file:///C:/HUST/PPTK/src/xai_week5.py), [src/visualize_week5.py](file:///C:/HUST/PPTK/src/visualize_week5.py), [run_week5.py](file:///C:/HUST/PPTK/run_week5.py)
- Bảng số liệu (`CSV/MD/TEX`):
  - [table9_week5_xai_localization.csv](file:///C:/HUST/PPTK/outputs/tables/table9_week5_xai_localization.csv)
  - [table10_week5_outlier_audit.csv](file:///C:/HUST/PPTK/outputs/tables/table10_week5_outlier_audit.csv)
  - [table11_week5_uncertainty_referral.csv](file:///C:/HUST/PPTK/outputs/tables/table11_week5_uncertainty_referral.csv)
  - [table12_week5_posthoc_calibration.csv](file:///C:/HUST/PPTK/outputs/tables/table12_week5_posthoc_calibration.csv)
- Nhật ký & Đầu ra hiệu chuẩn: [week5_xai_summary.json](file:///C:/HUST/PPTK/outputs/logs/week5_xai_summary.json), [test_preds_ensemble_pb_calibrated.csv](file:///C:/HUST/PPTK/outputs/logs/test_preds_ensemble_pb_calibrated.csv)
- Biểu đồ 300 DPI: [fig13](file:///C:/HUST/PPTK/outputs/figures/fig13_week5_gradcam_anatomical_grid.png), [fig14](file:///C:/HUST/PPTK/outputs/figures/fig14_week5_outlier_audit_cases.png), [fig15](file:///C:/HUST/PPTK/outputs/figures/fig15_week5_uncertainty_and_referral.png), [fig16](file:///C:/HUST/PPTK/outputs/figures/fig16_week5_posthoc_calibration.png)
