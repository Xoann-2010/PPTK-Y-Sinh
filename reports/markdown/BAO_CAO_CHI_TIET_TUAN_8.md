# BÁO CÁO KỸ THUẬT & THỐNG KÊ Y SINH CHI TIẾT — TUẦN 8 (CAPSTONE)

**Đề tài:** Nghiên cứu Phân tích Hồi quy Sâu Định lượng Góc Cobb & Chẩn đoán Hình thái Cột sống Cổ C2–C7 trên Bộ Dữ liệu CSXA ($N = 4.962$: Train `3.471` / Validation `743` / Independent Test `748`)  
**Giai đoạn:** Tuần 8 — Tổ hợp Đa luồng Hình thái Thần kinh–Cơ sinh học, Kiểm thử Chịu lỗi Lâm sàng End-to-End, và Chứng nhận Thống kê Y sinh Toàn diện ($B = 2.000$ Bootstrap)  
**Ngày hoàn thành:** 2026-12-03 | **Thời gian thực thi thực tế:** `09m 30s` (`569,98 giây`) trên GPU NVIDIA GeForce RTX 4050 Laptop GPU (`512/6141 MiB`, không huấn luyện lại backbone)

---

## 1. Kiến trúc Thực thi & Tuân thủ Chặt chẽ Nguyên tắc Zero Test Leakage

Trong Tuần 8, toàn bộ 13 checkpoint đã huấn luyện từ Tuần 2 đến Tuần 7 được giữ nguyên (không huấn luyện lại từ đầu, không sửa mã nguồn các tuần trước). Quy trình Tuần 8 ([`scripts/run_week8.py`](../../scripts/run_week8.py)) triển khai qua 5 bước trong [`src/stress_and_master_week8.py`](../../src/stress_and_master_week8.py) và [`src/visualize_week8.py`](../../src/visualize_week8.py):

1. **Trích xuất xác định đặc trưng Stage-2 trên Train ($N = 3.471$) và TTA-3 trên Val/Test (`743 / 748`):**
   - Cắt tâm xác định (`448×448 -> 384×384` tại offset `[32:416, 32:416]`) trên toàn bộ `3.471` ảnh RoI tập Train để suy luận Stage-2 Dual-ZoomFPN không có tăng cường ngẫu nhiên, quy đổi tọa độ 23 mốc về không gian chuẩn `384×384` đạt **MRE = `0,9992 px`** (vượt xa ngưỡng kiểm tra an toàn `< 2,5 px`, trong `83,51s`).
   - Toàn bộ siêu tham số chuẩn hóa, chọn lọc mô hình, trọng số SLSQP và hiệu chuẩn xác suất đều chỉ khớp trên `Train (3.471)` và `Validation 5-Fold OOF (743)`, sau đó khóa cứng đánh giá mù 1 lần duy nhất trên `Test (748)`.

---

## 2. Kết quả Chẩn đoán 4 Lớp Hình thái: Đột phá Vượt ngưỡng 83% (Bảng 21)

Từ bộ 23 mốc giải phẫu Stage-2, Tuần 8 xây dựng không gian **26 đặc trưng cơ sinh học bất biến tịnh tiến và tỷ lệ** (`extract_rich_biomech_features`), bổ sung 3 cơ chế cốt lõi giải quyết điểm nghẽn đường cong chữ S (`S-shaped`) của Tuần 7:
- **Góc nghiêng 6 bản đáy chuẩn hóa trung bình** (`a2..a7 - mean`) & **5 góc liên đốt sống kề nhau** (`C2–C3` đến `C6–C7`).
- **Phân rã cung vùng & chỉ số đảo chiều uốn cong:** Cung trên (`C2–C4`), cung giữa (`C3–C5`), cung dưới (`C4–C7`), tích đối nghịch vùng `-(a2-a4)(a4-a7)/100` và độ đối nghịch liên đốt cực đại.
- **Độ lệch dây cung trực giao C2–C7 (%) & Sigmoid Inflection Product:** Độ lệch trực giao có dấu `d3..d6` của tâm các thân đốt `C3..C6` so với dây cung `C2–C7`, tổng độ cong Ishihara `sum(d3..d6)`, và tích giao cắt hai phía dây cung `max(0, max(d)) * max(0, -min(d))`.

Huấn luyện 3 bộ phân loại đa mô thức (`HistGradientBoosting`, `MLP`, `RBF-SVC`) trên `Train (3.471)` kèm tăng cường nhiễu tọa độ $\sigma = 0,50\,\text{px}$, kết hợp với `Val 5-Fold OOF Meta-LR` (`[train_hgb: 0.1968, train_mlp: 0.6206, val_oof_meta_lr: 0.1826]`) và nhân hậu nghiệm tinh chỉnh trên `Val OOF` (`Lordosis=1.0000, Straight=1.0609, S-shaped=1.0484, Kyphosis=1.0527`):

| Phương pháp Phân loại Hình thái (Test $N = 748$) | Test Acc (%) | 95% Boot CI (%) | Macro-F1 (%) | Cohen $\kappa$ | Macro AUC (%) | F1 Lordosis | F1 Straight | F1 S-shaped | F1 Kyphosis |
|:---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Cobb-Only 1D Rule (Baseline) | 65,11 | [61,63; 68,58] | 54,23 | 0,4810 | 85,08 | 79,44 | 69,12 | 12,15 | 56,20 |
| 2. W7 Stage-2 Dual-ZoomFPN CNN (TTA-3) | 75,94 | [72,99; 78,74] | 72,75 | 0,6595 | 92,15 | 85,88 | 79,85 | 47,55 | 77,71 |
| 3. W7 Geometric-12 Classifier (Val-only) | 77,81 | [74,87; 80,62] | 74,59 | 0,6793 | 91,61 | 87,68 | 80,65 | 43,15 | 86,90 |
| 4. W8 Rich Biomech-26 Ensemble (Train $3.471$) | 82,62 | [80,08; 85,16] | 81,03 | 0,7511 | 96,06 | 89,30 | 84,92 | 61,48 | 88,44 |
| 5. W8 Neuro-Biomechanical Meta-Stacking (Raw) | 82,75 | [80,08; 85,43] | 81,34 | 0,7532 | **96,13** | 89,09 | 85,07 | 61,99 | **89,19** |
| **6. W8 Calibrated Meta-Stacking (Final)** | **83,02** | **[80,35; 85,70]** | **81,58** | **0,7572** | **96,13** | **89,59** | **85,29** | **62,27** | **89,19** |

- **Kiểm định McNemar chính xác:** Cải thiện của `W8 Calibrated Meta-Stacking (83,02%)` có ý nghĩa thống kê rất cao so với cả `Cobb-Only Rule` ($p = 2,78 \times 10^{-23}$) và `W7 Multi-Task CNN` ($p = 2,87 \times 10^{-6}$).
- **Giải cứu lớp `S-shaped`:** `F1 S-shaped` tăng vọt từ **`12,15%`** (Quy tắc góc Cobb) và **`47,55%`** (CNN Tuần 7) lên **`62,27%`** (`+50,12 điểm %` so với quy tắc Cobb); `Macro AUC` đạt **`96,13%`** (`Hình 25`).

---

## 3. Kiểm thử Chịu lỗi Lâm sàng End-to-End qua 10 Điều kiện Nhiễu (Bảng 22)

Thay vì đánh giá chỉ trên ảnh chuẩn hóa lý tưởng, toàn bộ `748` ca Test được đưa qua **10 điều kiện nhiễu thu nhận X-quang lâm sàng** (chế độ suy luận đơn luồng `0°`):

| Điều kiện Nhiễu Lâm sàng (Test $N = 748$) | Holistic MAE (°) | Holistic $\le 5^\circ$ (%) | Stage-2 Zoom MAE (°) | Stage-2 $\le 5^\circ$ (%) | Cascade MAE (°) | $\Delta$MAE vs Clean (°) | Cascade $\le 5^\circ$ (%) | Gain vs Holistic (°) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Clean Standard ($0^\circ$ Reference) | 2,6864 | 86,36 | 2,1277 | 93,18 | **2,1196** | 0,0000 | **93,58** | **+0,5668** |
| 2. Mild Positioning Tilt ($\pm 5^\circ$ Avg) | 2,8156 | 84,29 | 2,1634 | 92,71 | **2,1480** | +0,0284 | **93,05** | **+0,6676** |
| 3. Severe Positioning Tilt ($\pm 10^\circ$ OOD Avg) | 2,9690 | 83,29 | 2,2277 | 91,98 | **2,2075** | +0,0879 | **91,98** | **+0,7615** |
| 4. Low-Dose Quantum Noise ($\sigma = 8$) | 2,9878 | 83,02 | 2,3551 | 90,37 | **2,2999** | +0,1803 | **90,91** | **+0,6879** |
| 5. Severe Quantum Noise ($\sigma = 15$) | 3,4406 | 75,13 | 2,8857 | 83,96 | **2,7630** | +0,6434 | **84,22** | **+0,6776** |
| 6. Over-Exposure Gamma ($\gamma = 0,70$) | 2,7443 | 85,43 | 2,1419 | 93,18 | **2,1364** | +0,0168 | **93,32** | **+0,6079** |
| 7. Under-Exposure Gamma ($\gamma = 1,40$) | 2,6778 | 86,36 | 2,1425 | 93,05 | **2,1315** | +0,0119 | **93,18** | **+0,5463** |
| 8. Low Radiographic Contrast ($0,70\times$) | 2,7340 | 86,10 | 2,1575 | 92,51 | **2,1407** | +0,0211 | **93,05** | **+0,5933** |
| 9. Heavy C7 Shoulder Soft-Tissue Veil ($+40$) | 2,7153 | 86,23 | 2,1556 | 92,51 | **2,1462** | +0,0266 | **93,18** | **+0,5692** |
| 10. Stage-1 RoI Crop Jitter ($\pm 16\text{px}, \pm 10\%$) | 2,6864 | 86,36 | 2,1241 | 92,78 | **2,1213** | +0,0017 | **93,32** | **+0,5651** |

- **Trung bình toàn bộ 10 điều kiện:** `Multi-Stage Cascade` đạt MAE trung bình **`2,2214°`** (`91,98% <= 5°`) so với **`2,8457°`** (`84,26% <= 5°`) của Holistic CNN.
- **Tính bất biến xoay ngoài phân phối ($\pm 10^\circ$ OOD):** Khi bệnh nhân nghiêng đầu $\pm 10^\circ$ (vượt quá vùng tăng cường $\pm 6^\circ$ khi huấn luyện), mô hình Holistic mất $+0,283^\circ$ MAE (riêng góc $-10^\circ$ tăng vọt lên `3,1376°`, `81,28% <= 5°`), trong khi `Multi-Stage Cascade` chỉ dịch **`+0,0879°`** (`2,2075°`, giữ vững **`91,98% <= 5°`**) nhờ góc lượng giác $\alpha_2 - \alpha_7$ có tính đẳng biến xoay nội tại (`Hình 26`).
- **Bền vững trước sai số hộp Stage-1 & sương mù vai C7:** Nhiễu khung cắt $\pm 16\,\text{px}$ và tỷ lệ $\pm 10\%$ chỉ làm sai số tăng **`+0,0017°`**, chứng minh mạng Stage-2 hoàn toàn không bị phụ thuộc cứng vào vị trí hộp khung Stage-1.

---

## 4. Chứng nhận Thống kê Y sinh Toàn diện & Kiểm định Bắt cặp (Bảng 23)

Sử dụng **Bootstrap phi tham số $B = 2.000$ lần** trên tập Test độc lập ($N = 748$), paired **Wilcoxon signed-rank test**, và **McNemar binomial test** cho tỷ lệ đạt chuẩn lâm sàng $\le 5^\circ$ (chi tiết tại [`table23_week8_final_biostats_ci.md`](../../outputs/tables/table23_week8_final_biostats_ci.md)):

- **Hồi quy đối chiếu chuẩn vàng:** `W7/W8 Final Multi-Stage Cascade (TTA-3)` đạt **MAE = `2,118°` `[1,975°; 2,265°]`**, **RMSE = `2,919°` `[2,591°; 3,257°]`**, **MedAE = `1,567°` `[1,471°; 1,704°]`**, **`58,96% <= 2°`**, **`75,13% <= 3°`**, và **`93,45% <= 5°` `[91,71%; 95,19%]`**.
- **Độ tin cậy lâm sàng cấp độ chuyên gia:** **`ICC(2,1) = 0,9712` `[0,9669; 0,9750]`**, **`Lin's CCC = 0,9712` ($C_b = 0,9999$)**, **`SEM = 2,06°`**, **`MDC95 = 5,72°`**.
- **Đạt chuẩn tương đương phương pháp đo toàn phần (Method Equivalence):**
  - **Bland-Altman:** Bias = **`-0,119°`** (t-test $p = 0,2648$; Wilcoxon $p = 0,2961$), `95% LoA = [-5,84°; +5,60°]` (thu hẹp `3,92°` so với `ResNet-18 MSE` `[-7,95°; +7,41°]`), **không còn sai số hệ thống tỷ lệ** (`Proportional Bias Slope = -0,01181`, $p = 0,1817$).
  - **Passing-Bablok:** `Slope = 0,9939 [0,9775; 1,0105]` (**chứa `1,0`**), `Intercept = -0,0537 [-0,1926; +0,0953]` (**chứa `0,0`**) — đây là thế hệ mô hình đầu tiên đạt đồng thời cả hai tiêu chuẩn tương đương `slope = 1` và `intercept = 0` mà không cần nắn hậu kỳ (`Hình 27`).
- **Kiểm định ý nghĩa cải thiện bắt cặp:** Vượt trội có ý nghĩa thống kê ($p < 10^{-4}$ theo cả Wilcoxon lẫn McNemar $\le 5^\circ$) so với `W2 ResNet-18` ($\Delta\text{MAE} = +0,957^\circ$), `W2 ResNet-34` ($\Delta\text{MAE} = +0,737^\circ$), `W3 ConvNeXt-Tiny` ($\Delta\text{MAE} = +0,568^\circ$), `W4 Holistic 5-Arch` ($\Delta\text{MAE} = +0,477^\circ$), và vượt `W6 Cross-Paradigm Hybrid` ($\Delta\text{MAE} = +0,192^\circ$, Wilcoxon $p < 10^{-4}$, McNemar $p = 0,0022$).

---

## 5. Kiểm định Công bằng 15 Phân nhóm Lâm sàng & Nhân khẩu học (Bảng 24)

So sánh trực tiếp **`W8 Final Cascade`** với **`W4 Holistic Ensemble`** trên 15 phân nhóm ([`table24_week8_subgroup_fairness.md`](../../outputs/tables/table24_week8_subgroup_fairness.md)):
- **Giảm sai số ở 15/15 phân nhóm (100%):** $\Delta\text{MAE}$ dao động từ **`-0,361°`** (`S-shaped`: `2,266° -> 1,905°`) đến **`-0,741°`** (`Asymptomatic`: `2,783° -> 2,042°`) và **`-0,735°`** (`≥60 yrs`: `2,731° -> 1,997°`, nhóm bệnh nhân cao tuổi thường bị thoái hóa xương khớp cổ nặng).
- **Tính bất biến nhân khẩu học (Demographic Fairness):** Không có sự khác biệt sai số có ý nghĩa thống kê theo **Giới tính** (`Female 2,107°` vs `Male 2,142°`, Mann-Whitney $p = 0,8649$), **Tình trạng triệu chứng** ($p = 0,9211$), và **Nhóm tuổi** (`<30: 2,206°` đến `≥60: 1,997°`, Kruskal-Wallis $p = 0,6285$, Spearman $r = -0,0271, p = 0,4596$).
- **Khoảng cách che khuất vai C7 thu hẹp mạnh:** Nhóm `Low C7 Vis` đạt **`2,236°`** (`92,51% <= 5°`, `96,52%` bao phủ Conformal 95%) và tiệm cận nhóm `High C7 Vis` (`2,000°`, Mann-Whitney $p = 0,0838$, không còn khác biệt ý nghĩa ở mức $\alpha = 0,05$).

---

## 6. Danh mục Sản phẩm Tuần 8

- **Mã nguồn:** [`src/stress_and_master_week8.py`](../../src/stress_and_master_week8.py), [`src/visualize_week8.py`](../../src/visualize_week8.py), [`scripts/run_week8.py`](../../scripts/run_week8.py)
- **Bảng biểu (21–24):** [`table21_week8_morphology_stacking.md`](../../outputs/tables/table21_week8_morphology_stacking.md), [`table22_week8_clinical_stress_test.md`](../../outputs/tables/table22_week8_clinical_stress_test.md), [`table23_week8_final_biostats_ci.md`](../../outputs/tables/table23_week8_final_biostats_ci.md), [`table24_week8_subgroup_fairness.md`](../../outputs/tables/table24_week8_subgroup_fairness.md)
- **Đồ thị (Hình 25–28, 300 DPI):** [`fig25_week8_morphology_stacking_and_inflection.png`](../../outputs/figures/fig25_week8_morphology_stacking_and_inflection.png), [`fig26_week8_clinical_stress_test.png`](../../outputs/figures/fig26_week8_clinical_stress_test.png), [`fig27_week8_final_bland_altman_and_ced.png`](../../outputs/figures/fig27_week8_final_bland_altman_and_ced.png), [`fig28_week8_master_8week_synthesis.png`](../../outputs/figures/fig28_week8_master_8week_synthesis.png)
- **Nhật ký & Dự đoán Master Test:** [`week8_summary.json`](../../outputs/logs/week8_summary.json), [`test_preds_week8_final_master.csv`](../../outputs/logs/test_preds_week8_final_master.csv)
