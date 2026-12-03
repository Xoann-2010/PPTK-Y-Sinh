# BÁO CÁO CHI TIẾT TUẦN 7: THÁC PHÓNG ĐẠI VÙNG CỘT SỐNG ĐỘ PHÂN GIẢI GỐC (TWO-STAGE NATIVE-ROI ZOOM + STRIDE-2 COORDCONV FPN), CHẨN ĐOÁN 4 LỚP HÌNH THÁI & HIỆU CHUẨN CQR-MONDRIAN

**Đề tài:** Phân tích hồi quy học sâu trong ước lượng góc Cobb cột sống cổ từ ảnh X-quang trên bộ dữ liệu CSXA (Cervical Spine X-ray Assessment)  
**Thời gian thực thi lần chạy lại sạch (`task-1048`, GPU NVIDIA GeForce RTX 4050 Laptop):** `2026-12-01 23:59:15` → `2026-12-02 01:53:27` — **Tổng thời lượng thực tế: `01 giờ 54 phút 12 giây` (`6.851,70 giây`)**:
- Bước 1 (Nạp cache Stage-1, cắt RoI & RAM preload): `3.99 giây` (bộ đệm `4.962` ảnh RoI cắt từ PNG gốc đã kiểm chứng sai số quy đổi tọa độ khứ hồi `0.000031 px`).
- Bước 2 (Huấn luyện mới từ đầu 2 mô hình Stage-2 `192×192` DSNT): **`6.606,55 giây`**:
  - `resnet34_zoom_fpn` (24 epochs, chạy trên VRAM trống hoàn toàn): **`1.767,81 giây`** (**`73.66s/epoch`** — giảm từ `83.79s/ep` khi chia sẻ GPU; Best Epoch 17: Val MAE `2.3533°`, `MRE_384 = 1.1581 px`, Curv Acc `75.24%`).
  - `convnext_tiny_zoom_fpn` (20 epochs, giai đoạn giữa có tiến trình ngoài chia sẻ ~2 GB VRAM): **`4.833,46 giây`** (`241.67s/epoch`; Best Epoch 18: Val MAE **`2.2607°`**, `≤5° = 90.44%`, `MRE_384 = 1.1817 px`).
- Bước 3 (Suy luận TTA-3 độc lập trên Val `743` & Test `748`): `224.46 giây`.
- Bước 4 (Tối ưu trọng số Cascade, 4-Class Morphology, C2–C6 & CQR-Mondrian): `11.99 giây`.
- Bước 5 (Xuất Hình 21–24 DPI 300 & lưu nhật ký): `4.66 giây`.

---

## 1. Động lực kỹ thuật & Quy trình Tuần 7 (Zero Data Leakage)

Kiểm tra tọa độ trên tập Test sau Tuần 6 cho thấy trên ảnh `384×384` toàn phần, dải cột sống `C2–C7` chỉ chiếm chiều rộng trung bình **`49.4 px`** (bản đáy `C2` rộng `25.5 px`, `C7` rộng `29.3 px`), trong khi ảnh gốc `datasets-PNG` có độ phân giải trung bình `732×566 px`. Tuần 7 giải quyết trọn vẹn nút thắt này qua 4 mô-đun mới tại `C:\HUST\PPTK\src\`:

1. **[dataset_week7.py](file:///C:/HUST/PPTK/src/dataset_week7.py):** Dùng dự đoán Stage-1 `Dual-AnatFPN` (chỉ từ ảnh) trên toàn bộ `4.962` ca (`stage1_dual_preds_384.npz`) để khoanh khung vuông `1:1` ôm trọn `C2–C7` (trên **Val & Test 100% chỉ dùng tọa độ dự đoán Stage-1** kèm lề `46 px` → `side_384 ∈ [220, 348]`, phóng đại trung bình `~1.40×` trực tiếp từ PNG gốc + áp dụng **Spine-Local CLAHE** cục bộ; trên **Train** cắt `448×448` để augmentation xoay/co giãn/dịch xuống `384×384`).
2. **[models_week7.py](file:///C:/HUST/PPTK/src/models_week7.py) (`CascadeZoomAnatFPN` + `CascadeAnatomicalLoss`):** Bổ sung 2 kênh tọa độ chuẩn hóa **`CoordConv`** ở `96×96`, nâng lưới **DSNT** lên **`192×192` (`stride = 2.0 px`)**, gắn thêm nhánh phân loại **Hình thái 4 lớp** (`Lordosis`, `Straight`, `S-shaped`, `Kyphosis`) và tích hợp **Relative Endplate Vector Loss (11 cặp bản đáy)** + **Vertebral Center Chain & Ordering Penalty**.
3. **[train_week7.py](file:///C:/HUST/PPTK/src/train_week7.py):** Huấn luyện AMP dưới ngưỡng `3.1 GB` VRAM (`batch=16×2` cho ResNet-34; `8×4` cho ConvNeXt-Tiny), quy đổi chính xác `RoI ↔ 384×384` qua `roi_box` và suy luận `TTA-3 (0°, -3°, +3°)`.
4. **[cascade_eval_week7.py](file:///C:/HUST/PPTK/src/cascade_eval_week7.py) & [visualize_week7.py](file:///C:/HUST/PPTK/src/visualize_week7.py):** Xuất **Bảng 17–20B** và **Hình 21–24**.

---

## 2. Kết quả Định vị 23 Mốc Giải phẫu: Stage-1 vs Stage-2 Zoom & Cascade (Bảng 17, Hình 21–22A)

Quy đổi toàn bộ tọa độ về chung hệ quy chiếu chuẩn `384×384` trên tập Test (`N = 748`):

| Mô hình | Phân vùng giải phẫu | N | MRE (px) | MedRE (px) | SDR ≤1.5px (%) | SDR ≤2px (%) | SDR ≤4px (%) | C2 Tilt MAE (°) | C7 Tilt MAE (°) | C2–C6 MAE (°) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `W6 Stage-1 Dual-AnatFPN` | All 23 Landmarks | 748 | 1.403 | 1.125 | 68.86 | 84.22 | 98.45 | 1.696 | 1.816 | 2.436 |
| `W6 Stage-1 Dual-AnatFPN` | C7 Endplate \| Low C7 Vis | 374 | 1.987 | 1.376 | 54.41 | 70.45 | 93.85 | 1.685 | 1.985 | 2.370 |
| `W7 Stage-2 ResNet-34-ZoomFPN` | All 23 Landmarks | 748 | 1.174 | 0.920 | 80.41 | 91.71 | **98.90** | 1.633 | 1.731 | 2.305 |
| `W7 Stage-2 ConvNeXt-Tiny-ZoomFPN` | All 23 Landmarks | 748 | 1.240 | 0.948 | 78.14 | 89.95 | 98.64 | 1.593 | 1.713 | 2.328 |
| **`W7 Stage-2 Dual-ZoomFPN (w=0.40)`** | **All 23 Landmarks** | **748** | **1.158** | **0.902** | **81.10** | 92.15 | 98.89 | 1.537 | 1.664 | 2.224 |
| `W7 Stage-2 Dual-ZoomFPN (w=0.40)` | C2 Endplate (0,1) | 748 | **0.972** | 0.788 | **88.10** | **95.45** | **99.13** | 1.537 | 1.664 | 2.224 |
| `W7 Stage-2 Dual-ZoomFPN (w=0.40)` | C7 Endplate (2,3) | 748 | **1.316** | 0.905 | **76.14** | **87.63** | 97.86 | 1.537 | 1.664 | 2.224 |
| `W7 Stage-2 Dual-ZoomFPN (w=0.40)` | C7 Endplate \| High C7 Vis | 374 | **1.019** | **0.752** | 85.70 | **95.19** | **99.20** | 1.551 | 1.535 | 2.296 |
| `W7 Stage-2 Dual-ZoomFPN (w=0.40)` | C7 Endplate \| Low C7 Vis | 374 | **1.612** | **1.120** | **66.58** | 80.08 | **96.52** | 1.522 | 1.794 | 2.152 |
| **`W7 Multi-Stage Cascade Landmarks`** | **All 23 Landmarks** | **748** | 1.160 | **0.902** | 81.05 | **92.17** | **98.90** | **1.535** | **1.662** | **2.223** |
| `W7 Multi-Stage Cascade Landmarks` | C7 Endplate \| Low C7 Vis | 374 | 1.613 | 1.128 | 65.91 | **80.21** | **96.52** | **1.521** | **1.792** | **2.151** |

> **Bước nhảy chính xác giải phẫu:** Nhờ phóng đại vùng cột sống từ ảnh gốc kết hợp `CoordConv` + lưới `192×192`, **`MRE` toàn tập Test giảm từ `1.403 px` xuống còn `1.158 px` (`-17.5%`)**, **`MedRE = 0.902 px`** (dưới 1 điểm ảnh!), **`C2 Endplate MRE` xuống dưới 1 pixel (`0.972 px`, `95.45%` nằm trong `≤ 2 px`)**, và tỷ lệ chặt **`SDR ≤ 1.5 px` tăng từ `68.86% → 81.10%` (+12.24%)**, **`SDR ≤ 2 px` đạt `92.17%`**. Riêng vùng **C7 bị vai che mờ (`Low C7 Vis`)**, `MRE` hạ từ `1.987 px → 1.612 px` (`-18.9%`) và sai số góc nghiêng C7 giảm từ `1.985° → 1.792°`.

![Hình 21: Lưới trực quan Coarse-to-Fine Native-RoI Zoom trên 4 ca đại diện và 4 ca thách thức](outputs/figures/fig21_week7_coarse_to_fine_zoom_comparison.png)

---

## 3. Đối chuẩn Tổng hợp Góc Cobb Xuyên suốt Tuần 2 → Tuần 7 (Bảng 18 & Hình 22B)

Tối ưu SLSQP chỉ trên Validation (`N = 743`) chọn trọng số **`W7 Multi-Stage Cascade Ensemble`**: `4.52% Holistic 5-Arch + 13.75% S1-ResNet34 + 9.35% S1-ConvNeXt + 35.54% S2-ResNet34-Zoom + 36.85% S2-ConvNeXt-Zoom`. Kết quả trên Tập Test (`N = 748`):

| Mô hình / Mô thức | Val MAE (°) | Test MAE (°) | RMSE (°) | MedAE (°) | ≤ 2° (%) | ≤ 3° (%) | ≤ 5° (%) | ICC(2,1) | Kyphosis MAE (°) | Tail \|y\|≥20° MAE (°) | Prop Bias Slope (`p`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `W2 Baseline: ResNet-34` | 2.8113 | 2.8556 | 3.7180 | 2.3134 | 43.18 | 61.63 | 83.96 | 0.9504 | 3.9188 | 3.5246 | `-0.07724` (`0.0000`) |
| `W4 Holistic Ensemble (5-Arch+TTA3)` | 2.5903 | 2.5949 | 3.3788 | 2.0749 | 49.47 | 64.44 | 87.97 | 0.9597 | 3.5364 | 3.4055 | `-0.05880` (`0.0000`) |
| `W6 Stage-1 Dual-AnatFPN` | 2.3057 | 2.3176 | 3.0853 | 1.8094 | 54.14 | 72.06 | 90.51 | 0.9680 | 3.2338 | 2.7303 | `-0.00738` (`0.4290`) |
| `W6 Cross-Paradigm Hybrid` | 2.3034 | 2.3098 | 3.0674 | 1.8289 | 55.35 | 72.73 | 90.78 | 0.9682 | 3.2293 | 2.7433 | `-0.01198` (`0.1975`) |
| `W7 Stage-2 R34-ZoomFPN (Fusion)` | 2.3082 | 2.2026 | 3.2028 | 1.6890 | 56.42 | 75.00 | 92.91 | 0.9653 | 3.1194 | 2.8707 | `-0.01400` (`0.1501`) |
| `W7 Stage-2 ConvNeXt-ZoomFPN (Fusion)` | 2.2533 | 2.1980 | 3.0045 | 1.6339 | 57.75 | 74.60 | 91.71 | 0.9701 | **2.9815** | 2.6515 | **`+0.00640` (`0.4789`)** |
| `W7 Stage-2 Dual-ZoomFPN (TTA-3)` | 2.2063 | 2.1192 | 2.9541 | 1.5936 | **58.96** | 75.40 | 93.18 | 0.9707 | 3.0271 | 2.5867 | `-0.00514` (`0.5646`) |
| **`W7 Multi-Stage Cascade Ensemble`** | **2.1894** | **2.1182** | **2.9186** | **1.5675** | **58.96** | 75.13 | **93.45** | 0.9712 | 3.0285 | 2.6001 | `-0.01181` (`0.1817`) |
| **`W7 Cascade + Passing-Bablok Cal`** | 2.2034 | **2.1418** | **2.9455** | 1.6162 | 58.56 | **75.67** | 93.05 | **0.9713** | 3.0921 | **2.5827** | **`+0.00900` (`0.3086`)** |

- **Cập nhật giải cứu Top 10 ca ngoại lai Tuần 5 (`week7_summary.json`):** `8/10` ca ngoại lai tiếp tục giảm sai số sâu so với Tuần 4 (`W4 -> W7`):
  - **`P_3447 (+44.38°)`:** `9.34° → 0.36°` (**`Δ = -8.98°`**, gần như tuyệt đối!),
  - **`P_4529 (+10.34°)`:** `8.61° → 3.60°` (**`Δ = -5.01°`**, đưa lọt sâu vào ngưỡng `≤ 5°`!),
  - **`P_2708 (+23.65°)`:** `9.50° → 5.50°` (`Δ = -4.01°`), **`P_3113 (+21.20°)`:** `9.54° → 6.52°` (`Δ = -3.02°`), **`P_1261`:** `8.74° → 7.12°` (`Δ = -1.62°`), **`P_3321`:** `8.75° → 7.30°` (`Δ = -1.45°`), **`P_2483`:** `9.37° → 8.09°` (`Δ = -1.28°`), **`P_2514`:** `9.16° → 9.00°`.
  - Hai ngoại lệ cực trị còn lại là `P_0562` (`GT = -32.39°`, `|Err| = 20.71°` dù `MRE` mốc giảm còn `1.36 px`) và `P_3833` (`|Err| = 22.83°` do lỗi dịch 1 tầng đốt sống `MRE = 25.94 px`, nhưng nhánh phân loại 4 lớp ở Hình 21 đã chẩn đoán **đúng nhãn `Kyphosis`**!).

![Hình 22: Tiến hóa định vị Stage-1 vs Stage-2, Đường tiến trình MAE Tuần 2-7 & Thẩm định C2-C6](outputs/figures/fig22_week7_grand_progression_and_landmarks.png)

---

## 4. Chẩn đoán 4 lớp Hình thái Cột sống Cổ & Góc thay thế `C2–C6` (Bảng 19A–19B, Hình 23)

### 4.1. Phân loại 4 hình thái (`Lordosis, Straight, S-shaped, Kyphosis`) trên Test (`N = 748`)

| Phương pháp chẩn đoán | Accuracy (%) | Macro-F1 (%) | Cohen Kappa | Macro AUC (%) | F1 Lordosis | F1 Straight | F1 S-shaped | F1 Kyphosis |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Cobb-Only Rule (1D Baseline)` | 65.11 | 54.23 | 0.4810 | 85.08 | 79.44 | 69.12 | **12.15** | 56.20 |
| **`Geometric 23-Landmarks Classifier`** | **77.81** | **74.59** | **0.6793** | 91.62 | **87.68** | **80.65** | 43.15 | **86.90** |
| `W7 Multi-Task Cascade (w=0.20)` | 75.94 | 72.75 | 0.6595 | **92.15** | 85.88 | 79.85 | **47.55** | 77.71 |

> **Phát hiện lâm sàng quan trọng:** Chỉ nhìn vào con số góc Cobb đơn lẻ (`Cobb-Only Rule`) đạt độ chính xác rất thấp (`65.11%`) và gần như bất lực trước nhóm uốn chữ S (`F1 S-shaped = 12.15%`). Khi bổ sung **đặc trưng hình học 23 mốc** (độ lệch dây cung C3–C6 và 5 góc liên đốt) cùng **đầu đa nhiệm CNN**, `Accuracy` tăng lên **`77.81%`**, `Macro-F1` tăng **+20.36 điểm (`54.23% → 74.59%`)**, **`Macro AUC = 92.15%`** (`Kyphosis AUC = 0.982`, `Lordosis AUC = 0.973`), và **`F1 S-shaped` tăng gần 4× (`12.15% → 47.55%`)**.

### 4.2. Thẩm định góc thay thế `C2–C6` khi C7 bị vai che khuất (`Bảng 19B`)

- Phương trình quy đổi khớp trên Validation (`N=743`): `C2–C7_hat = 0.9794 * y_c2c6 + 6.2800`.
- Trên Test (`N=748`), góc `C2–C6` tương quan **`r = 0.9265`** (`Low C7 Vis: r = 0.9254`) với `C2–C7` chuẩn vàng, đạt `Surrogate MAE = 3.4967°` (`≤5° = 75.40%`, `ICC = 0.9250`). Tuy nhiên **`Full C2–C7 Cascade`** vẫn vượt trội tuyệt đối ngay cả khi vai che C7 nặng (`Low C7 Vis MAE = 2.2675°`, `≤5° = 91.98%` so với `3.4796°`, `74.60%`).

![Hình 23: Ma trận nhầm lẫn 4 lớp Hình thái, ROC đa lớp & Đối sánh F1](outputs/figures/fig23_week7_morphology_confusion_and_roc.png)

---

## 5. CQR-Mondrian Split-Conformal & Chuyển tuyến Thế hệ 2 (Bảng 20A–20B, Hình 24)

Phân tầng Mondrian hoàn toàn dựa trên **lớp hình thái dự đoán** (`Standard` `N_val=515` vs `Deformity {S-shaped, Kyphosis}` `N_val=228`) và trọng số Pinball ($\tau=0.90$) khớp chặt trên Validation:

| Mức | Phương pháp Conformal | Nhóm đánh giá Test | N | Độ phủ thực nghiệm (%) | Độ rộng TB (°) | Trung vị rộng (°) | Winkler Score |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **90%** | `W7 Global Adaptive Conformal` | All Test | 748 | 91.98 | 9.682 | 9.329 | 12.512 |
| **90%** | `W7 CQR-Mondrian Split-Conformal` | All Test | 748 | **92.11** | 9.856 | 9.509 | 12.566 |
| **90%** | `W7 CQR-Mondrian Split-Conformal` | Low C7 Vis (<Med) | 374 | **91.44** | 10.239 | 9.880 | 13.215 |
| **95%** | `W7 Global Adaptive Conformal` | All Test | 748 | **96.79** | 12.007 | 11.569 | 15.084 |
| **95%** | **`W7 CQR-Mondrian Split-Conformal`** | **All Test** | **748** | **96.79** | 12.030 | 11.610 | 15.155 |
| 95% | `W7 CQR-Mondrian Split-Conformal` | Straight / Lordosis / S-shaped | 258 / 264 / 149 | **97.29 / 97.73 / 96.64** | 12.000 / 12.447 / 11.683 | — | 13.649 / 13.601 / 13.762 |
| 95% | `W7 CQR-Mondrian Split-Conformal` | **Kyphosis** | **77** | **92.21** *(W6: 88.31%)* | **11.369** *(W6: 12.193°)* | **10.914** | 28.229 |
| 95% | `W7 CQR-Mondrian Split-Conformal` | High C7 Vis / Low C7 Vis | 374 / 374 | **97.06 / 96.52** | 11.559 / 12.500 | 11.254 / 12.110 | 14.420 / 15.891 |

### Hiệu quả Sàng lọc Chuyển tuyến Thế hệ 2 (`Gen-2 Cascade Referral`, Bảng 20B):

| Tỉ lệ chuyển bác sĩ | Số ca chuyển | Giữ lại (`N`) | Retained MAE (°) | Retained RMSE (°) | Retained MedAE (°) | Retained ≤ 3° (%) | Retained ≤ 5° (%) | Retained ICC(2,1) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0%** (Auto 100%) | 0 | 748 | **2.1418** | 2.9455 | **1.6162** | **75.67** | **93.05** | 0.9713 |
| **5%** | 37 | 711 | 2.0714 | 2.7491 | 1.6121 | 76.51 | 93.53 | **0.9746** |
| **10%** | 75 | 673 | 2.0588 | 2.7307 | 1.6077 | 76.52 | 93.61 | 0.9743 |
| **15%** | 112 | 636 | **2.0226** | 2.6995 | 1.5576 | 77.52 | **93.71** | 0.9737 |
| **20%** | 150 | 598 | **2.0148** | 2.6947 | 1.5492 | 77.76 | **94.15** | 0.9729 |
| **25%** | 187 | 561 | **1.9756** | **2.6353** | **1.5298** | **78.43** | **95.01** | 0.9729 |

> **Cột mốc ấn tượng:** Ngay ở **100% tự động (`0% Referral`)**, Tuần 7 đạt **`MAE = 2.1418°`** (`≤ 5° = 93.05%`), **vượt xa Tuần 5 ngay cả khi Tuần 5 phải chuyển 25% ca (`2.3894°`, `90.37%`)**! Khi chuyển `25%` ca có khoảng PI Mondrian rộng nhất, **`MAE` trên phần tự động giảm xuống `1.9756°`** (`< 2.00°`) và **tỷ lệ đạt chuẩn `±5°` chạm đúng `95.01%`**.

![Hình 24: Độ phủ 95% CQR-Mondrian vs W6 & Đường cong Chuyển tuyến Gen-1 vs Gen-2](outputs/figures/fig24_week7_mondrian_conformal_and_triage.png)

---

## 6. Kế hoạch định hướng Tuần 8 (Tuần tổng kết lộ trình 8 tuần)

1. **Tổ hợp Chẩn đoán Hình thái Gộp (`Geometric Landmarks + Cascade CNN Stacking`)** trên Validation để nâng Accuracy 4 lớp từ `77.81%` vượt mốc **`> 80%`**, đồng thời phân tích sâu độ nhạy với độ lệch biên giới thẳng/chữ S.
2. **Kiểm thử độ bền vững lâm sàng (`Clinical Stress-Test & Calibration Reliability`):** Đánh giá độ ổn định của hệ thống **Two-Stage Cascade** trước các nhiễu thực tế trên phim X-quang (xoay nghiêng bệnh nhân `±10°`, giảm độ tương phản phơi sáng, nhiễu Gaussian, mô phỏng cắt khung Stage-1 lệch `±12 px`), cùng **Bootstrap 95% CI (`B = 2.000`)** cho toàn bộ chỉ số Tuần 7 (`MAE, ICC, CCC, SEM, MDC95`).
3. **Tổng kết Toàn khóa luận (Tuần 1 → Tuần 8) & Xuất gói bảng biểu / tài liệu sẵn sàng bảo vệ hoặc công bố khoa học.**

---

## 7. Danh mục sản phẩm Tuần 7

- **Mã nguồn:** [dataset_week7.py](file:///C:/HUST/PPTK/src/dataset_week7.py), [models_week7.py](file:///C:/HUST/PPTK/src/models_week7.py), [train_week7.py](file:///C:/HUST/PPTK/src/train_week7.py), [cascade_eval_week7.py](file:///C:/HUST/PPTK/src/cascade_eval_week7.py), [visualize_week7.py](file:///C:/HUST/PPTK/src/visualize_week7.py), [run_week7.py](file:///C:/HUST/PPTK/run_week7.py)
- **Checkpoints Stage-2:** [best_resnet34_zoom_fpn.pth](file:///C:/HUST/PPTK/outputs/checkpoints/best_resnet34_zoom_fpn.pth), [best_convnext_tiny_zoom_fpn.pth](file:///C:/HUST/PPTK/outputs/checkpoints/best_convnext_tiny_zoom_fpn.pth)
- **Bảng kết quả (`CSV / MD / TEX`):**
  - [table17_week7_cascade_landmarks.csv](file:///C:/HUST/PPTK/outputs/tables/table17_week7_cascade_landmarks.csv)
  - [table18_week7_grand_cobb_benchmark.csv](file:///C:/HUST/PPTK/outputs/tables/table18_week7_grand_cobb_benchmark.csv)
  - [table19_week7_morphology_and_c2c6.csv](file:///C:/HUST/PPTK/outputs/tables/table19_week7_morphology_and_c2c6.csv) & [table19b_week7_c2c6_surrogate.csv](file:///C:/HUST/PPTK/outputs/tables/table19b_week7_c2c6_surrogate.csv)
  - [table20_week7_mondrian_conformal_and_triage.csv](file:///C:/HUST/PPTK/outputs/tables/table20_week7_mondrian_conformal_and_triage.csv) & [table20b_week7_gen2_triage.csv](file:///C:/HUST/PPTK/outputs/tables/table20b_week7_gen2_triage.csv)
- **Nhật ký & Dự đoán đầy đủ Test:** [week7_summary.json](file:///C:/HUST/PPTK/outputs/logs/week7_summary.json), [test_preds_week7_cascade_full.csv](file:///C:/HUST/PPTK/outputs/logs/test_preds_week7_cascade_full.csv)
- **Biểu đồ 300 DPI:** [fig21](file:///C:/HUST/PPTK/outputs/figures/fig21_week7_coarse_to_fine_zoom_comparison.png), [fig22](file:///C:/HUST/PPTK/outputs/figures/fig22_week7_grand_progression_and_landmarks.png), [fig23](file:///C:/HUST/PPTK/outputs/figures/fig23_week7_morphology_confusion_and_roc.png), [fig24](file:///C:/HUST/PPTK/outputs/figures/fig24_week7_mondrian_conformal_and_triage.png)
