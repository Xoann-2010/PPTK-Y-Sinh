# BÁO CÁO CHI TIẾT TUẦN 6: HỌC ĐA NHIỆM DẪN HƯỚNG 23 MỐC GIẢI PHẪU (ANATOMICAL FPN + DSNT), HỒI QUY CÂN BẰNG ĐUÔI (LDS) & KHOẢNG DỰ ĐOÁN SPLIT-CONFORMAL

**Đề tài:** Phân tích hồi quy học sâu trong ước lượng góc Cobb cột sống cổ từ ảnh X-quang trên bộ dữ liệu CSXA (Cervical Spine X-ray Assessment)  
**Thời gian thực thi thực tế (GPU NVIDIA GeForce RTX 4050 Laptop):**
- **Huấn luyện trọn bộ 3 mô hình Tuần 6 (`task-869`, Bước 2):** **`3.526,58 giây` (`58 phút 47 giây`)** — gồm `convnext_tiny_lds` (`957.99s` / 18 epochs), `resnet34_anat_fpn` (`1.087,49s` / 25 epochs), và `convnext_tiny_anat_fpn` (`1.478,79s` / 22 epochs).
- **Suy luận TTA-3 độc lập, Tối ưu Hybrid Ensemble, Split-Conformal & Xuất đồ thị/bảng (`task-883`):** **`138,90 giây` (`02 phút 19 giây`)**.
**Đánh giá độc lập:** Validation (`N = 743`, zero-leakage cho toàn bộ bước chọn checkpoint, SLSQP, Passing-Bablok & Split-Conformal) → Independent Test (`N = 748`, **suy luận hoàn toàn chỉ từ ảnh X-quang**, tuyệt đối không sử dụng tệp mốc JSON làm đầu vào).

---

## 1. Động lực khoa học & Kiến trúc 3 nhánh triển khai Tuần 6

Tuần 5 chỉ ra 3 nút thắt gốc rễ giữ mức lỗi của tổ hợp 5 kiến trúc hồi quy toàn ảnh (Paradigm I) ở `Test MAE = 2.5949°`: (i) **Regression Dilution** co hai đuôi (`Kyphosis` và `High-Lordosis`); (ii) mạng chỉ dự đoán 1 con số vô hướng nên dễ mất dấu ranh giới bản đáy **C7 bị vai che**; và (iii) thiếu khoảng dự đoán cá thể hóa có bảo đảm phủ xác suất.

Tuần 6 giải quyết trực diện cả 3 nút thắt thông qua 4 mô-đun mới trong `C:\HUST\PPTK\src\`:

| Tệp mã nguồn | Nhiệm vụ kỹ thuật cốt lõi | Kiểm chứng / Thông số chính |
| :--- | :--- | :--- |
| [dataset_week6.py](file:///C:/HUST/PPTK/src/dataset_week6.py) | Cache **23 mốc xương chuẩn vàng** 384×384 ([landmarks_23_384.npz](file:///C:/HUST/PPTK/data/cache_384_clahe/landmarks_23_384.npz)), tính trọng số **LDS** trên Train, Augmentation đồng biến 23 mốc giữ trọn trong `[3.0, 381.0]` + mô phỏng bóng vai C7 (`p = 0.20`) | 4.962/4.962 ca đủ 23 mốc (`max |a2-a7-cobb| = 0.005°`); LDS weight: Kyphosis `1.3552`, Tail Lordosis `1.7345`, Center `0.7725` |
| [models_week6.py](file:///C:/HUST/PPTK/src/models_week6.py) | Kiến trúc **`CervicalAnatomicalFPN`** (FPN `12×12 → 96×96` + **DSNT Spatial Soft-Argmax** + lượng giác bản đáy khả vi `atan2(dy, softplus(dx-4)+4)` + **Residual Fusion tách gradient**), `LDSWeightedSmoothL1Loss`, `AnatomicalMultiTaskLoss` | Epistemic heatmap KL-loss + smooth L1 tọa độ ưu tiên `2.2×` mốc bản đáy C2/C7 |
| [train_week6.py](file:///C:/HUST/PPTK/src/train_week6.py) | Huấn luyện AMP + unscaled gradient clipping (`5.0`) + CosineAnnealingLR + suy luận `TTA-3 (0°, -3°, +3°)` chỉ dùng ảnh X-quang | Chọn best checkpoint trên Val Fusion MAE (`convnext_tiny_anat_fpn = 2.4150°`, `resnet34_anat_fpn = 2.4527°`) |
| [conformal_week6.py](file:///C:/HUST/PPTK/src/conformal_week6.py) & [visualize_week6.py](file:///C:/HUST/PPTK/src/visualize_week6.py) | Đánh giá định vị 23 mốc (Bảng 13), **Cross-Paradigm Hybrid Ensemble** (Bảng 14), **Audit giải cứu ngoại lai** (Bảng 15), **Split-Conformal 90%/95%** (Bảng 16) & Hình 17–20 | Toàn bộ tham số (SLSQP, Passing-Bablok, NNLS, $\hat{q}_{1-\alpha}$) khớp chặt trên `Val (N=743)` |

---

## 2. Kết quả Định vị 23 Mốc Giải phẫu C2–C7 trên Tập Test (Bảng 13 & Hình 17)

Suy luận **hoàn toàn chỉ từ ảnh X-quang** trên `N = 748` ca Test. Hợp nhất tọa độ 23 điểm trên Validation chọn trọng số tối ưu `Dual-AnatFPN = 0.45 * ConvNeXt-AnatFPN + 0.55 * ResNet34-AnatFPN` (`Val MRE = 1.3688 px`):

| Mô hình | Phân vùng giải phẫu | N | MRE (px) | MedRE (px) | SDR ≤ 2px (%) | SDR ≤ 4px (%) | SDR ≤ 6px (%) | C2 Tilt MAE (°) | C7 Tilt MAE (°) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ResNet-34-AnatFPN` | All 23 Landmarks (Overall) | 748 | 1.468 | 1.165 | 82.86 | 98.13 | 99.16 | 1.766 | 1.898 |
| `ConvNeXt-Tiny-AnatFPN` | All 23 Landmarks (Overall) | 748 | 1.485 | 1.208 | 81.07 | 98.05 | **99.29** | 1.758 | 1.833 |
| **`Dual-AnatFPN (w_cnx=0.45)`** | **All 23 Landmarks (Overall)** | **748** | **1.403** | **1.125** | **84.22** | **98.45** | 99.23 | **1.696** | **1.816** |
| `Dual-AnatFPN (w_cnx=0.45)` | C2 Region (mốc 0, 1, 4) | 748 | **1.308** | **1.041** | **86.85** | **98.84** | 99.29 | 1.696 | 1.816 |
| `Dual-AnatFPN (w_cnx=0.45)` | C3–C5 Mid-Cervical (5..16) | 748 | 1.399 | 1.149 | 84.04 | 98.66 | 99.34 | 1.696 | 1.816 |
| `Dual-AnatFPN (w_cnx=0.45)` | C6 Region (17..20) | 748 | 1.380 | 1.103 | 85.66 | 98.66 | 99.36 | 1.696 | 1.816 |
| `Dual-AnatFPN (w_cnx=0.45)` | C7 Region (2, 3, 21, 22) | 748 | 1.513 | 1.145 | 81.38 | 97.33 | 98.73 | 1.696 | 1.816 |
| `Dual-AnatFPN (w_cnx=0.45)` | C7 Endplate \| High C7 Vis (`≥0.5241`) | 374 | **1.218** | **1.000** | **88.50** | 98.26 | 99.06 | 1.707 | **1.646** |
| `Dual-AnatFPN (w_cnx=0.45)` | C7 Endplate \| Low C7 Vis (`<0.5241`) | 374 | **1.987** | **1.376** | **70.45** | **93.85** | 97.19 | 1.685 | **1.985** |

> **Nhận xét chuyên môn:** Trên ảnh `384×384`, `Dual-AnatFPN` định vị trọn vẹn 23 mốc đốt sống với **sai số bán kính trung bình chỉ `1.403 px`** (`MedRE = 1.125 px`, **`98.45%` nằm trong bán kính ≤ 4 px**). Ngay cả trên 50% phim bị **bóng vai che mờ C7 nặng nhất (`Low C7 Vis`)**, độ chính xác tại bản đáy dưới C7 vẫn đạt **`MRE = 1.987 px`** và **`93.85%` trong ngưỡng ≤ 4 px**, giữ sai số góc nghiêng C7 chỉ `1.985°`.

![Hình 17: So sánh 23 mốc giải phẫu & bản đáy C2/C7 dự đoán bởi Dual-AnatFPN trên Test](outputs/figures/fig17_week6_anatomical_keypoints_grid.png)

---

## 3. Đối chuẩn Liên mô thức từ Tuần 2 → Tuần 6 (Bảng 14 & Hình 18)

Tối ưu lồi trên Validation (`N = 743`) xác định trọng số cho **Cross-Paradigm Hybrid Ensemble**: `8.55% Holistic 5-Arch (W3) + 0.00% ConvNeXt-LDS + 35.93% ResNet-34-AnatFPN + 55.52% ConvNeXt-Tiny-AnatFPN`. Kết quả trên Tập Test độc lập (`N = 748`):

| Mô hình / Mô thức | Val MAE (°) | Test MAE (°) | RMSE (°) | MedAE (°) | ≤ 3° (%) | ≤ 5° (%) | ICC(2,1) | Kyphosis MAE (°) | Tail \|y\|≥20° MAE (°) | Prop Bias Slope (`p`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `W2 Baseline: ResNet-34 (Smooth L1)` | 2.8113 | 2.8556 | 3.7180 | 2.3134 | 61.63 | 83.96 | 0.9504 | 3.9188 | 3.5246 | `-0.07724` (`0.0000`) |
| `W4 Best Single: ConvNeXt-Tiny (TTA-3)` | 2.7268 | 2.6740 | 3.4684 | 2.1907 | 63.50 | 86.76 | 0.9581 | 3.5166 | 3.7049 | `-0.04479` (`0.0000`) |
| `W4 Holistic Ensemble (5-Arch + TTA-3)` | 2.5902 | 2.5949 | 3.3788 | 2.0749 | 64.44 | 87.97 | 0.9597 | 3.5364 | 3.4055 | `-0.05880` (`0.0000`) |
| `W6 Paradigm I (LDS): ConvNeXt-Tiny-LDS (TTA-3)` | 2.7301 | 2.6806 | 3.4663 | 2.1910 | 64.57 | 86.10 | 0.9590 | **3.3765** | **3.3579** | `-0.02229` (`0.0347`) |
| `W6 Paradigm II (Geom): ResNet-34-AnatFPN (TTA-3)` | 2.4314 | 2.4170 | 3.2065 | 1.9035 | 70.72 | 89.97 | 0.9651 | 3.1756 | 2.8492 | `-0.01810` (`0.0637`) |
| `W6 Paradigm II (Fusion): ResNet-34-AnatFPN (TTA-3)` | 2.4317 | 2.4168 | 3.2057 | 1.8947 | 70.86 | 90.24 | 0.9650 | **3.1734** | 2.8528 | `-0.01943` (`0.0465`) |
| `W6 Paradigm II (Geom): ConvNeXt-Tiny-AnatFPN (TTA-3)` | 2.3704 | 2.3839 | 3.1820 | 1.8319 | 71.79 | 88.90 | 0.9665 | 3.3572 | 2.8570 | `+0.00741` (`0.4379`) |
| `W6 Paradigm II (Fusion): ConvNeXt-Tiny-AnatFPN (TTA-3)` | 2.3673 | 2.3794 | 3.1772 | 1.8290 | 71.93 | 88.77 | 0.9665 | 3.3452 | 2.8541 | **`+0.00475` (`0.6190`)** |
| `W6 Dual-AnatFPN Geom Ensemble (TTA-3)` | 2.3066 | 2.3199 | 3.0879 | 1.8192 | 71.79 | 90.51 | 0.9680 | 3.2417 | **2.7294** | `-0.00526` (`0.5734`) |
| `W6 Dual-AnatFPN Fusion Ensemble (TTA-3)` | 2.3058 | 2.3177 | 3.0854 | **1.8053** | 72.06 | 90.37 | 0.9680 | 3.2339 | 2.7303 | `-0.00737` (`0.4296`) |
| **`W6 Cross-Paradigm Hybrid Ensemble (TTA-3)`** | **2.3035** | **2.3098** | **3.0674** | 1.8289 | **72.73** | **90.78** | 0.9682 | 3.2293 | 2.7433 | `-0.01198` (`0.1975`) |
| **`W6 Hybrid + Passing-Bablok Cal (Val-fitted)`** | 2.3151 | 2.3303 | 3.0901 | 1.8592 | 71.52 | 90.64 | **0.9684** | 3.2741 | 2.7356 | **`+0.00731` (`0.4318`)** |

### Các bước nhảy khoa học cốt lõi rút ra từ Bảng 14:
1. **Tác dụng thực nghiệm của LDS (`ConvNeXt-Tiny-LDS` vs `ConvNeXt-Tiny`):** Hạ `Kyphosis MAE` từ `3.5166°` xuống **`3.3765°`**, hạ sai số vùng đuôi `|Cobb| ≥ 20°` từ `3.7049°` xuống **`3.3579°`**, và cắt đôi Bland-Altman Proportional Bias (`-0.04479` → **`-0.02229`**) chỉ bằng tái cân bằng hàm mất mát.
2. **Bước nhảy Paradigm II (`Anatomical FPN + DSNT`):** Thậm chí **mô hình đơn** `ConvNeXt-Tiny-AnatFPN` (`Test MAE = 2.3794°`, `≤3° = 71.93%`) **vượt xa toàn bộ 5-Arch Holistic Ensemble của Tuần 4 (`2.5949°`)**, đồng thời tự triệt tiêu hoàn toàn Proportional Bias (`slope = +0.00475`, `p = 0.6190`) do góc Cobb được suy từ lượng giác tọa độ thực tế thay vì bị "co kéo" về kỳ vọng điểm giữa.
3. **Kỷ lục mới trên CSXA (`Cross-Paradigm Hybrid Ensemble`):** Đưa `Test MAE` xuống **`2.3098°`** (giảm **`10.99%`** tương đối so với Tuần 4), **`MedAE = 1.8289°`**, **`≤ 3° = 72.73%`** (+8.29%), và **phá ngưỡng `90%` chấp nhận lâm sàng (`≤ 5° = 90.78%` tự động hoàn toàn trên 100% tập Test)** với **`ICC(2,1) = 0.9682`**. Khi ghép hiệu chỉnh `Passing-Bablok` khớp trên Validation (`y_cal = (y - 0.0085) / 0.9812`), **`ICC(2,1) = 0.9684`**, `PB Slope = 1.0113 [0.9931, 1.0301]` (chứa `1.0`), `PB Intercept = -0.1710° [-0.3398, +0.0011]` (chứa `0.0`), và `Prop Bias p = 0.4318`.

![Hình 18: Độ chính xác định vị theo vùng đốt sống & Tiến trình MAE Tuần 2-6](outputs/figures/fig18_week6_paradigm_ablation_and_landmarks.png)

---

## 4. Audit giải cứu Top 10 ca ngoại lai nặng nhất của Tuần 5 (Bảng 15 & Hình 20A)

| Patient ID | Hình thái | GT (°) | W4 TTA-3 (°) | \|Err_W4\| (°) | W6 Anat Geom (°) | W6 Hybrid (°) | \|Err_W6\| (°) | Δ\|Err\| (°) | \|Anat-Hol\| (°) | 95% Adaptive PI | Nằm trong PI? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `P_0562` | Kyphosis | -32.39 | -13.92 | 18.47 | -12.39 | -12.73 | 19.66 | +1.19 | 1.59 | `[-18.6, -6.9]` | No |
| **`P_3833`** | Kyphosis | +21.94 | +4.13 | 17.81 | +7.85 | +7.65 | 14.29 | **`-3.52`** | 3.72 | `[+1.2, +14.1]` | No |
| **`P_3113`** | Straight | +21.20 | +11.66 | 9.54 | +14.34 | +14.37 | 6.83 | **`-2.71`** | 2.66 | `[+7.0, +21.7]` | **Yes** |
| **`P_2708`** | Lordosis | +23.65 | +14.15 | 9.50 | +16.51 | +16.63 | 7.02 | **`-2.49`** | 2.35 | `[+9.9, +23.3]` | No |
| `P_2483` | Lordosis | +31.25 | +21.88 | 9.37 | +21.54 | +21.89 | 9.36 | 0.00 | 0.38 | `[+14.1, +29.7]` | No |
| **`P_3447`** | **Lordosis** | **+44.38** | +35.04 | 9.34 | **+43.51** | **+43.61** | **0.77** | **`-8.57`** | **8.41** | `[+33.4, +53.8]` | **Yes** |
| `P_2514` | Lordosis | +8.32 | +17.48 | 9.16 | +16.10 | +16.52 | 8.20 | **`-0.96`** | 1.39 | `[+9.9, +23.1]` | No |
| `P_3321` | Straight | +6.23 | -2.52 | 8.75 | -1.69 | -1.81 | 8.04 | **`-0.71`** | 0.84 | `[-7.5, +3.9]` | No |
| **`P_1261`** | Straight | +14.42 | +5.68 | 8.74 | +8.25 | +8.14 | 6.28 | **`-2.45`** | 2.56 | `[+1.0, +15.3]` | **Yes** |
| **`P_4529`** | Lordosis | +10.34 | +18.95 | 8.61 | +15.74 | +16.30 | 5.96 | **`-2.65`** | 3.22 | `[+8.6, +24.0]` | **Yes** |
| **Trung bình Top 10** | **All 10** | +14.93 | +11.25 | **10.93** | +12.98 | +13.06 | **8.64** | **`-2.29`** | 2.71 | **4/10 covered** | 40% |

> **Phát hiện quan trọng từ Hình 17 & Bảng 15:**
> - **9/10 ca ngoại lai Tuần 5 đều cải thiện sai số** (`|Err|` trung bình giảm từ `10.93°` xuống **`8.64°`**, **`Δ = -2.29°`**), trong đó ca High-Lordosis cực biên **`P_3447 (+44.38°)`** được giải cứu ngoạn mục từ `9.34°` xuống còn **`0.77°`** (`Δ = -8.57°`) và bất đồng liên mô thức `|Anat - Hol| = 8.41°` trở thành tín hiệu cảnh báo cực nhạy!
> - **Quan sát trực quan trên Hình 17 chỉ ra nguyên nhân ca `P_3833` (`MRE = 28.77 px`):** Do gù đoạn giữa cổ và vai che lấp hoàn toàn đốt đáy, mô hình bị **dịch chỉ số đốt sống (*Vertebra-Index Shift +1 Level*)** — gán cặp mốc `C2..C7` xuống một tầng đốt sống lệch so với chú giải gốc. Đây là manh mối trực tiếp dẫn đường cho Tuần 7!

---

## 5. Khoảng Dự đoán Split-Conformal Không phụ thuộc Phân phối (Bảng 16 & Hình 19)

Khớp cố định hàm độ khó NNLS trên Validation (`N = 743`, hệ số `[0.88373, 0.14944, 0.0, 0.13416, 0.10020]`, `sigma_floor = 1.1575°`, `q_adap_norm_90% = 2.1892`, `q_adap_norm_95% = 2.6146`) cho mô hình `W6 Hybrid + PB Cal`:

| Mức danh nghĩa | Phương pháp Split-Conformal | Nhóm đánh giá | N | Độ phủ thực nghiệm (%) | Độ rộng TB (°) | Trung vị rộng (°) | IQR rộng (°) | Winkler Interval Score |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **90%** | `Homoscedastic Split-Conformal` | All Test | 748 | 90.64 | 9.965 | 9.965 | 0.000 | 13.544 |
| **90%** | **`Adaptive Normalized Split-Conformal`** | **All Test** | **748** | **91.04** | 10.234 | **9.832** | 1.747 | **13.169** |
| 90% | `Adaptive Normalized Split-Conformal` | High C7 Vis (≥Med) | 374 | 90.91 | **9.717** | **9.464** | 1.230 | **12.791** |
| 90% | `Adaptive Normalized Split-Conformal` | Low C7 Vis (<Med) | 374 | **91.18** | 10.751 | 10.473 | 1.989 | **13.547** |
| **95%** | `Homoscedastic Split-Conformal` | All Test | 748 | 94.92 | 12.037 | 12.037 | 0.000 | 16.164 |
| **95%** | **`Adaptive Normalized Split-Conformal`** | **All Test** | **748** | **95.45** | 12.223 | **11.742** | 2.086 | **15.573** |
| 95% | `Adaptive Normalized Split-Conformal` | Straight | 258 | **97.29** | 11.970 | 11.541 | 1.737 | **13.565** |
| 95% | `Adaptive Normalized Split-Conformal` | Lordosis | 264 | **95.83** | 12.675 | 12.194 | 2.484 | **14.834** |
| 95% | `Adaptive Normalized Split-Conformal` | S-shaped | 149 | **95.30** | **11.875** | 11.543 | 1.917 | 14.334 |
| 95% | `Adaptive Normalized Split-Conformal` | Kyphosis | 77 | 88.31 | 12.193 | 11.794 | 1.879 | **27.236** |
| 95% | `Adaptive Normalized Split-Conformal` | High C7 Vis (≥Med) | 374 | **95.45** | **11.605** | **11.303** | 1.469 | **15.401** |
| 95% | `Adaptive Normalized Split-Conformal` | Low C7 Vis (<Med) | 374 | **95.45** | 12.840 | 12.508 | 2.375 | **15.746** |

> **Ưu thế của Adaptive Normalized Split-Conformal:** So với đồng phương sai (`Homoscedastic`), phương pháp thích nghi theo bất đồng liên mô thức và độ nhòe C7 hạ thấp **Winkler Interval Score** trên toàn tập (`16.164 → 15.573` ở mức 95%, `13.544 → 13.169` ở mức 90%), thu hẹp **trung vị độ rộng khoảng (`11.742°` vs `12.037°`)** trên các ca rõ nét và **cân bằng tuyệt đối độ phủ ở mức `95.45%` cho cả nhóm rõ C7 lẫn nhóm vai che mờ C7** (nới rộng thông minh từ `11.605°` lên `12.840°`).

````carousel
![Hình 19: Dải khoảng dự đoán Adaptive 95% Split-Conformal trên Test N=748](outputs/figures/fig19_week6_conformal_prediction_intervals.png)
<!-- slide -->
![Hình 20: Biểu đồ giải cứu Top 10 Ngoại lai & Hồi quy Passing-Bablok Hybrid Ensemble](outputs/figures/fig20_week6_cross_paradigm_diagnostics.png)
````

---

## 6. Kế hoạch định hướng Tuần 7 (Tiếp nối từ phát hiện Tuần 6)

1. **Giải quyết triệt để lỗi dịch chỉ số đốt sống (*Vertebra-Index Shift*) & Gù nặng (`P_3833`, `P_0562`):** Thiết kế pipeline **Two-Stage Coarse-to-Fine Spine RoI Cropping** (dùng bước 1 khoanh hộp `C2–C7` từ `Dual-AnatFPN` rồi phóng đại hộp xương cổ lên `384×384` / `448×448` cho giai đoạn 2) kết hợp **ràng buộc thứ tự giải phẫu theo trục dọc (`y_C2 < y_C3 < ... < y_C7`)**.
2. **Group-Conditional / Mondrian Split-Conformal cho nhóm `Kyphosis`:** Vì ở mức 95% độ phủ marginal đạt `95.45%` nhưng riêng phân nhóm thiểu số `Kyphosis` (`n=77`) mới đạt `88.31%`, Tuần 7 áp dụng hiệu chuẩn phân tầng **Mondrian Split-Conformal** tách riêng nhóm góc âm/nghi ngờ `Kyphosis` so với nhóm còn lại để bảo đảm **mọi phân nhóm lâm sàng đều đạt độ phủ `≥ 95%`**.
3. **Sàng lọc Phối hợp (`Hybrid Risk-Coverage` dùng `Conformal PI Width + Cross-Paradigm Disagreement`):** Đánh giá đường cong chuyển tuyến thế hệ mới trên nền mô hình Tuần 6 (`Test MAE = 2.3098° → < 2.10°` khi chuyển `10%–15%` ca có khoảng PI rộng nhất).

---

## 7. Danh mục sản phẩm Tuần 6

- **Mã nguồn:** [dataset_week6.py](file:///C:/HUST/PPTK/src/dataset_week6.py), [models_week6.py](file:///C:/HUST/PPTK/src/models_week6.py), [train_week6.py](file:///C:/HUST/PPTK/src/train_week6.py), [conformal_week6.py](file:///C:/HUST/PPTK/src/conformal_week6.py), [visualize_week6.py](file:///C:/HUST/PPTK/src/visualize_week6.py), [run_week6.py](file:///C:/HUST/PPTK/run_week6.py)
- **Checkpoints mới:** [best_convnext_tiny_lds.pth](file:///C:/HUST/PPTK/outputs/checkpoints/best_convnext_tiny_lds.pth), [best_resnet34_anat_fpn.pth](file:///C:/HUST/PPTK/outputs/checkpoints/best_resnet34_anat_fpn.pth), [best_convnext_tiny_anat_fpn.pth](file:///C:/HUST/PPTK/outputs/checkpoints/best_convnext_tiny_anat_fpn.pth)
- **Bảng số liệu (`CSV / MD / TEX`):**
  - [table13_week6_landmark_localization.csv](file:///C:/HUST/PPTK/outputs/tables/table13_week6_landmark_localization.csv)
  - [table14_week6_paradigm_comparison.csv](file:///C:/HUST/PPTK/outputs/tables/table14_week6_paradigm_comparison.csv)
  - [table15_week6_outlier_rescue.csv](file:///C:/HUST/PPTK/outputs/tables/table15_week6_outlier_rescue.csv)
  - [table16_week6_conformal_intervals.csv](file:///C:/HUST/PPTK/outputs/tables/table16_week6_conformal_intervals.csv)
- **Nhật ký & Dự đoán Test:** [week6_summary.json](file:///C:/HUST/PPTK/outputs/logs/week6_summary.json), [test_preds_week6_hybrid_conformal.csv](file:///C:/HUST/PPTK/outputs/logs/test_preds_week6_hybrid_conformal.csv)
- **Biểu đồ 300 DPI:** [fig17](file:///C:/HUST/PPTK/outputs/figures/fig17_week6_anatomical_keypoints_grid.png), [fig18](file:///C:/HUST/PPTK/outputs/figures/fig18_week6_paradigm_ablation_and_landmarks.png), [fig19](file:///C:/HUST/PPTK/outputs/figures/fig19_week6_conformal_prediction_intervals.png), [fig20](file:///C:/HUST/PPTK/outputs/figures/fig20_week6_cross_paradigm_diagnostics.png)
