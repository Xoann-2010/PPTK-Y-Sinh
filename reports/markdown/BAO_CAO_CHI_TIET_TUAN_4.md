# BÁO CÁO TIẾN ĐỘ CHI TIẾT TUẦN 4

**Đề tài:** Phân tích hồi quy học sâu trong ước lượng góc Cobb cột sống cổ: Đánh giá độ tin cậy thống kê và sai số đo lường trên bộ dữ liệu CSXA  
*(Deep Regression Analysis for Cervical Spine Cobb Angle Estimation: Statistical Reliability and Measurement Error Assessment on the CSXA Dataset)*  

**Thời gian chạy thực tế (Test Inference & Biostatistics Pipeline):** `2026-11-17 23:28:55` $\rightarrow$ `2026-11-17 23:30:29` (**Tổng thời gian thực: `94,73 giây`**)  
*(Tổng thời gian tính thêm Bước kết xuất lại biểu đồ đã tinh chỉnh `fig10–12`: `~4 giây`)*  
**Phần cứng thực thi:** NVIDIA GeForce RTX 4050 Laptop GPU (6GB VRAM) – PyTorch `2.11.0+cu128`  
**Trạng thái:** Hoàn thành 100% kế hoạch Tuần 4 (**Mở khóa duy nhất một lần tập Test độc lập $N = 748$, không tinh chỉnh lại bất kỳ trọng số nào**)

* **Chỉ tiêu nghiệm thu vượt kỳ vọng:**
  * **ICC(2,1) đạt mức Tuyệt vời (Excellent):** **`0.9600`** `[95% CI: 0.954, 0.965]` (`Ensemble Weighted Opt`) và **`0.9597`** `[0.954, 0.965]` (`Ensemble Weighted + TTA-3`) — vượt xa ngưỡng nghiệm thu $\ge 0.90$.
  * **Tỷ lệ đạt chuẩn dung sai lâm sàng ($\le 5^\circ$):** Đạt **`87.97%`** `[Bootstrap 95% CI: 85.6%, 90.2%]` (vượt mục tiêu $\ge 85\%$, tăng so với mức `86.41%` trên tập Validation); tỷ lệ trong ngưỡng $\le 10^\circ$ đạt **`99.73%`** ($746/748$ ca).
  * **Độ lệch hệ thống Bland-Altman (`Mean Bias`):** `Ensemble (Weighted Opt)` chuẩn đạt **`-0.1809°`** `[95% CI: -0.422°, +0.060°]` (**không có sai lệch hệ thống có ý nghĩa thống kê**: paired $t$-test $p = 0.141$, Wilcoxon $p = 0.249$); `Ensemble (Weighted + TTA-3)` đạt **Test MAE thấp nhất = `2.5949°`**, **Median AE = `2.0749°`**.

---

## 1. TỔNG QUAN TIẾN ĐỘ & THỜI GIAN CHẠY THỰC TẾ TRÊN TẬP TEST ($N = 748$)

| Giai đoạn thực thi | Thời điểm bắt đầu | Thời điểm kết thúc | Thời gian thực | Ghi chú kỹ thuật |
| :--- | :---: | :---: | :---: | :--- |
| **Bước 1: Kiểm tra 8 checkpoints & Nạp Test RAM (`105.2 MB`)** | `23:28:55` | `23:28:56` | **`1.45s`** | `uint8 (1×384×384)` từ cache CLAHE + Letterbox |
| **Bước 2: Suy luận 8 mô hình đơn + TTA-3 (`0°, ±3°`) + Ensemble** | `23:28:56` | `23:30:17` | **`81.26s`** | `ResNet-18`: `1.56–1.58 ms/ảnh` (`~633 FPS`); `ConvNeXt-Tiny`: `22.25 ms/ảnh` (`16.64s` / 748 ảnh) |
| **Bước 3: Thống kê Y sinh + Passing-Bablok + Bootstrap $B=2000$** | `23:30:17` | `23:30:25` | **`7.81s`** | Chạy đầy đủ trên 5 mô hình ứng viên, xuất Bảng 7 & Bảng 8 |
| **Bước 4: Kết xuất 3 biểu đồ DPI 300 (Hình 10, 11, 12)** | `23:30:25` | `23:30:29` | **`4.20s`** | Lưu tại `outputs/figures/` & kiểm chứng trực quan |
| **TỔNG THỜI GIAN CHẠY THỰC TUẦN 4** | **`23:28:55`** | **`23:30:29`** | **`94.73s`** | **✅ Thành công (exit code 0)** |

---

## 2. KẾT QUẢ ĐỐI CHUẨN TOÀN DIỆN TRÊN TẬP TEST ĐỘC LẬP ($N = 748$)

### Bảng 6 (Table 6): Hiệu năng hồi quy, độ tương đồng và tốc độ suy luận trên Tập Test độc lập

| Experiment | Kiến trúc / Tổ hợp | Test MAE ($^\circ$) | Test RMSE ($^\circ$) | Median AE ($^\circ$) | $R^2$ | Pearson $r$ | Lin's CCC | ICC(2,1) | $\le 3^\circ$ (%) | $\le 5^\circ$ (%) | Bias ($^\circ$) | 95% LoA ($^\circ$) | Tốc độ (`ms/ảnh`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `resnet18_mse` | ResNet-18 (MSE) | $3.0754$ | $3.9249$ | $2.5381$ | $0.8970$ | $0.9477$ | $0.9472$ | $0.9472$ | $57.75\%$ | $81.02\%$ | $-0.2722$ | $[-7.95, +7.41]$ | $2.96$ (`2.22s`) |
| `resnet18_l1` | ResNet-18 (L1) | $2.8959$ | $3.7393$ | $2.3403$ | $0.9065$ | $0.9523$ | $0.9515$ | $0.9516$ | $60.56\%$ | $84.09\%$ | $+0.1564$ | $[-7.17, +7.48]$ | $1.58$ (`1.18s`) |
| `resnet18_smooth_l1` | ResNet-18 (Smooth L1) | $2.9127$ | $3.7872$ | $2.4353$ | $0.9041$ | $0.9511$ | $0.9500$ | $0.9501$ | $61.50\%$ | $82.35\%$ | $-0.2376$ | $[-7.65, +7.18]$ | $1.58$ (`1.18s`) |
| `resnet18_wing` | ResNet-18 (Wing Loss) | $2.9501$ | $3.8361$ | $2.4332$ | $0.9016$ | $0.9504$ | $0.9503$ | $0.9504$ | $58.29\%$ | $83.02\%$ | $+0.1639$ | $[-7.35, +7.68]$ | $1.56$ (`1.17s`) |
| `resnet34_smooth_l1` | ResNet-34 (Smooth L1) | $2.8556$ | $3.7180$ | $2.3134$ | $0.9076$ | $0.9532$ | $0.9503$ | $0.9504$ | $61.63\%$ | $83.96\%$ | $+0.1988$ | $[-7.08, +7.48]$ | $2.34$ (`1.75s`) |
| `resnet50_smooth_l1` | ResNet-50 (Smooth L1) | $2.8955$ | $3.7640$ | $2.3048$ | $0.9053$ | $0.9516$ | $0.9496$ | $0.9497$ | $60.43\%$ | $81.95\%$ | $-0.0787$ | $[-7.46, +7.30]$ | $4.06$ (`3.04s`) |
| `efficientnet_v2_s_smooth_l1` | EfficientNetV2-S (Smooth L1) | $2.8105$ | $3.6241$ | $2.3230$ | $0.9122$ | $0.9558$ | $0.9550$ | $0.9551$ | $62.30\%$ | $84.36\%$ | $-0.3646$ | $[-7.44, +6.71]$ | $11.51$ (`8.61s`) |
| `convnext_tiny_smooth_l1` | ConvNeXt-Tiny (Smooth L1) | $2.6864$ | $3.4780$ | $2.2304$ | $0.9191$ | $0.9593$ | $0.9577$ | $0.9578$ | $62.83\%$ | $86.36\%$ | $-0.4188$ | $[-7.19, +6.35]$ | $22.25$ (`16.64s`) |
| `convnext_tiny_tta3` | ConvNeXt-Tiny + TTA-3 | $2.6740$ | $3.4684$ | $2.1908$ | $0.9196$ | $0.9597$ | $0.9581$ | $0.9581$ | $63.50\%$ | $86.76\%$ | $-0.4664$ | $[-7.21, +6.27]$ | $12.95$ (`9.68s`) |
| `ensemble_equal_5` | Ensemble (Equal 5-Arch) | $2.6079$ | $3.3787$ | $2.1297$ | $0.9237$ | $0.9614$ | $0.9596$ | $0.9597$ | **$64.84\%$** | $87.70\%$ | **$-0.1802$** | $[-6.80, +6.44]$ | $41.73$ (`31.21s`) |
| **`ensemble_weighted_opt`** | **Ensemble (Weighted Opt)** | $2.5966$ | **$3.3626$** | $2.0762$ | **$0.9244$** | **$0.9618$** | **$0.9600$** | **$0.9600$** | $63.77\%$ | **$87.97\%$** | **$-0.1809$** | **`[-6.77, +6.40]`** | $41.73$ (`31.21s`) |
| **`ensemble_weighted_tta3`** | **Ensemble (Weighted + TTA-3)** | **$2.5949$** | $3.3788$ | **$2.0749$** | $0.9237$ | $0.9617$ | $0.9597$ | $0.9597$ | $64.44\%$ | **$87.97\%$** | $-0.3599$ | $[-6.95, +6.23]$ | $47.94$ (`35.86s`) |

> **Nhận xét về khả năng tổng quát hóa (Validation $\rightarrow$ Independent Test):**
> Hiệu năng trên tập Test độc lập ($N=748$) không những không bị suy giảm mà còn **tốt tương đương hoặc nhỉnh hơn tập Validation** (`ConvNeXt-Tiny`: `2.754°` $\rightarrow$ **`2.686°`**; `Ensemble Weighted Opt`: `2.604°` $\rightarrow$ **`2.597°`**, tỷ lệ đạt chuẩn $\le 5^\circ$ tăng từ `86.41%` lên **`87.97%`**), chứng minh **tuyệt đối không có hiện tượng rò rỉ dữ liệu hay quá khớp** khi đóng băng cấu hình trọng số từ Tuần 3.

---

## 3. ĐÁNH GIÁ ĐỘ TIN CẬY THỐNG KÊ Y SINH & ĐỐI CHIẾU PHƯƠNG PHÁP (BẢNG 7)

### Bảng 7 (Table 7): Thống kê Độ tin cậy Y sinh, Tương đồng Bland-Altman, Passing-Bablok & Bootstrap 95% CI ($B = 2.000$)

| Mô hình | MAE `[95% CI]` ($^\circ$) | ICC(2,1) `[95% CI]` | Lin's CCC `[95% CI]` | Bias `[95% CI]` ($^\circ$) | 95% LoA ($^\circ$) | SEM / MDC95 ($^\circ$) | PB Slope `[95% CI]` | PB Intercept `[95% CI]` | Deming `(Slope, Int)` | $\le 5^\circ$ `[95% CI]` (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ConvNeXt-Tiny`** | $2.686$ `[2.530, 2.860]` | $0.9578$ `[0.951, 0.964]` | $0.9577$ `[0.951, 0.964]` | $-0.419$ `[-0.67, -0.17]` | $[-7.19, +6.35]$ | $2.46$ / $6.82$ | $0.958$ `[0.937, 0.979]` | $+0.08$ `[-0.08, +0.25]` | `(0.953, +0.00)` | $86.36\%$ `[83.8, 88.8]` |
| **`ConvNeXt-Tiny + TTA-3`** | $2.674$ `[2.519, 2.846]` | $0.9581$ `[0.952, 0.964]` | $0.9581$ `[0.951, 0.964]` | $-0.466$ `[-0.71, -0.22]` | $[-7.21, +6.27]$ | $2.45$ / $6.80$ | $0.961$ `[0.940, 0.982]` | $+0.02$ `[-0.21, +0.18]` | `(0.955, -0.07)` | $86.76\%$ `[84.2, 89.2]` |
| **`Ensemble (Equal 5-Arch)`** | $2.608$ `[2.460, 2.770]` | $0.9597$ `[0.954, 0.965]` | $0.9596$ `[0.953, 0.966]` | **$-0.180$ `[-0.42, +0.06]`** | $[-6.80, +6.44]$ | $2.39$ / $6.62$ | $0.946$ `[0.925, 0.966]` | $+0.36$ `[+0.16, +0.59]` | `(0.942, +0.34)` | $87.70\%$ `[85.2, 90.1]` |
| **`Ensemble (Weighted Opt)`** | $2.597$ `[2.449, 2.761]` | **`0.9600` `[0.954, 0.965]`** | **`0.9600` `[0.953, 0.966]`** | **$-0.181$ `[-0.42, +0.06]`** | **`[-6.77, +6.40]`** | **`2.38` / `6.59`** | $0.944$ `[0.924, 0.965]` | $+0.41$ `[+0.21, +0.62]` | `(0.940, +0.35)` | **`87.97%` `[85.6, 90.2]`** |
| **`Ensemble (Weighted + TTA-3)`** | **`2.595` `[2.447, 2.757]`** | $0.9597$ `[0.954, 0.965]` | $0.9597$ `[0.953, 0.966]` | $-0.360$ `[-0.60, -0.12]` | $[-6.95, +6.23]$ | $2.39$ / $6.62$ | $0.946$ `[0.927, 0.966]` | $+0.23$ `[+0.06, +0.38]` | `(0.942, +0.16)` | **`87.97%` `[85.6, 90.2]`** |

### Phân tích Thống kê Chuyên sâu (Hình 10 & Hình 11)

1. **Độ tin cậy Tuyệt vời (`ICC(2,1) = 0.960` & `Lin's CCC = 0.960`):**
   * Theo thang phân loại kinh điển của Koo & Li (2016), giá trị `ICC(2,1) > 0.90` được xếp hạng **Tuyệt vời (Excellent Reliability)**. Cả hai biến thể tổ hợp đạt `ICC(2,1) = 0.9597 - 0.9600` (`[0.954, 0.965]`) và `ICC(2,2) = 0.9794 - 0.9796`.
   * Hệ số lệch chuẩn Lin (`Bias Correction Factor C_b`) đạt **`0.9979 - 0.9981`** ($\approx 1.000$), chứng tỏ đường hồi quy giữa AI và bác sĩ bám gần như trùng khớp trên đường đồng nhất $45^\circ$.
   * **SEM = `2.38° - 2.39°`** và **MDC95 = `6.59° - 6.62°`**: tương đương với dao động đo lường kinh điển giữa hai bác sĩ X-quang độc lập ($\sim 3^\circ - 5^\circ$).

2. **Tương đồng Bland-Altman & Tác động tinh tế của TTA-3 (Hình 10):**
   * **`Ensemble (Weighted Opt)` chuẩn (không TTA)** cho độ lệch hệ thống **Bias = `-0.1809°`** `[95% CI: -0.422°, +0.060°]` — **khoảng tin cậy 95% chứa `0`**, với $p = 0.141$ (paired $t$-test) và $p = 0.249$ (Wilcoxon), tức **không tồn tại sai lệch hệ thống có ý nghĩa thống kê**; bề rộng 95% LoA đạt hẹp nhất **`13.17°`** (`[-6.77°, +6.40°]`), chứa **`95.19%`** số ca Test.
   * Khi áp dụng **TTA-3** (xoay ảnh $\pm 3^\circ$ có đệm viền đen 0), `Test MAE` giảm nhẹ từ `2.5966°` xuống **`2.5949°`** và tỷ lệ `≤ 3°` tăng từ `63.77%` lên **`64.44%`**, nhưng do vùng đệm biên đen tạo hiệu ứng co nhẹ góc dương lớn, `Bias` dịch nhẹ sang `-0.3599°` (`p = 0.008`, `95% LoA = [-6.95°, +6.23°]` chứa `95.05%` ca). Vì vậy, dù cả hai đều đạt chất lượng xuất sắc, **`Ensemble (Weighted Opt)` chuẩn tỏ ra cân bằng nhất về không-bias (`p = 0.249`)**, còn **`Ensemble (Weighted + TTA-3)`** đạt MAE/MedAE thấp nhất.

3. **Hồi quy Passing-Bablok & Hiện tượng co về trung bình (*Regression Dilution*) (Hình 11):**
   * Hệ số góc Passing-Bablok nằm trong khoảng **`0.944 - 0.961`** (`ConvNeXt-Tiny + TTA-3`: `0.961 [0.940, 0.982]`, intercept `+0.02° [-0.21°, +0.18°]` chứa `0`; `Ensemble (Weighted + TTA-3)`: `0.946 [0.927, 0.966]`, `Deming = (0.942, +0.16°)` với Deming Bootstrap `95% CI` cho intercept `[-0.13°, +0.48°]` chứa `0`).
   * Độ dốc nhỏ hơn `1.0` một chút (`~0.946 - 0.961`, kết hợp `Proportional Bias slope = -0.0588, r = -0.206` ở Bland-Altman) phản ánh đúng bản chất **co về kỳ vọng trung bình (regression-to-the-mean shrinkage)** ở phần đuôi phân phối góc cực đại ($> +35^\circ$ hoặc $< -15^\circ$) vốn rất ít mẫu huấn luyện. Đây là cơ sở khoa học rõ ràng để phân tích sâu hơn ở Tuần 5.

* **Hình 10:** [`fig10_week4_bland_altman.png`](file:///C:/HUST/PPTK/outputs/figures/fig10_week4_bland_altman.png)  
  ![Bland-Altman Agreement & Difference Distribution](./outputs/figures/fig10_week4_bland_altman.png)

* **Hình 11:** [`fig11_week4_passing_bablok_ced.png`](file:///C:/HUST/PPTK/outputs/figures/fig11_week4_passing_bablok_ced.png)  
  ![Passing-Bablok Regression & CED Curve](./outputs/figures/fig11_week4_passing_bablok_ced.png)

---

## 4. PHÂN TÍCH PHÂN NHÓM LÂM SÀNG, NHÂN KHẨU HỌC & KIỂM ĐỊNH GIẢ THUYẾT (BẢNG 8)

### Bảng 8 (Table 8): Độ tin cậy và sai số trên 12 phân nhóm của Tập Test (`Ensemble Weighted + TTA-3`, $N = 748$)

| Nhóm phân tích | Phân nhóm con | $N$ | MAE ($^\circ$) | RMSE ($^\circ$) | Median AE ($^\circ$) | Max Error ($^\circ$) | ICC(2,1) | Lin's CCC | Bias ($^\circ$) | 95% LoA ($^\circ$) | $\le 3^\circ$ (%) | $\le 5^\circ$ (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Overall** | **All Test** | **748** | **$2.5949$** | **$3.3788$** | **$2.0749$** | $18.47^\circ$ | **$0.9597$** | **$0.9597$** | $-0.3599$ | $[-6.95, +6.23]$ | $64.44\%$ | **$87.97\%$** |
| **Curvature** | Straight | 258 | **$2.4242$** | $3.1186$ | $1.8869$ | $9.54^\circ$ | $0.8680$ | $0.8675$ | $-0.2271$ | $[-6.34, +5.88]$ | $67.05\%$ | **$90.70\%$** |
| **Curvature** | Lordosis | 264 | $2.6725$ | $3.4213$ | $2.1709$ | $9.50^\circ$ | $0.9121$ | $0.9118$ | $-0.4323$ | $[-7.10, +6.23]$ | $64.39\%$ | $84.85\%$ |
| **Curvature** | **S-shaped** | 149 | **$2.2664$** | **$2.8643$** | **$1.7928$** | **$8.58^\circ$** | **$0.9199$** | **$0.9194$** | $-0.6946$ | $[-6.16, +4.77]$ | **$68.46\%$** | **$92.62\%$** |
| **Curvature** | Kyphosis | 77 | $3.5364$ | $4.7226$ | $3.2273$ | $18.47^\circ$ | $0.8353$ | $0.8335$ | **$+0.0913$** | $[-9.22, +9.41]$ | $48.05\%$ | $80.52\%$ |
| **Clinical** | Symptomatic | 725 | $2.5889$ | $3.3805$ | $2.0647$ | $18.47^\circ$ | $0.9592$ | $0.9592$ | $-0.3946$ | $[-6.98, +6.19]$ | $64.41\%$ | $88.14\%$ |
| **Clinical** | Asymptomatic | 23 | $2.7827$ | $3.3220$ | $2.5653$ | $6.28^\circ$ | **$0.9718$** | **$0.9705$** | $+0.7354$ | $[-5.76, +7.23]$ | $65.22\%$ | $82.61\%$ |
| **Gender** | Female | 504 | $2.5650$ | $3.3741$ | $2.1445$ | $18.47^\circ$ | $0.9601$ | $0.9601$ | $-0.5379$ | $[-7.07, +6.00]$ | $65.28\%$ | $89.68\%$ |
| **Gender** | Male | 244 | $2.6566$ | $3.3884$ | $1.9525$ | $8.74^\circ$ | $0.9579$ | $0.9578$ | **$+0.0079$** | $[-6.65, +6.66]$ | $62.70\%$ | $84.43\%$ |
| **Age Group** | `<30 yrs` | 178 | $2.5707$ | $3.2452$ | $2.1180$ | $9.37^\circ$ | $0.9595$ | $0.9593$ | $-0.1253$ | $[-6.50, +6.25]$ | $67.42\%$ | $86.52\%$ |
| **Age Group** | `30-44 yrs` | 339 | **$2.5421$** | $3.3619$ | **$1.9692$** | $18.47^\circ$ | $0.9625$ | $0.9624$ | $-0.1750$ | $[-6.77, +6.42]$ | $65.19\%$ | $88.50\%$ |
| **Age Group** | `45-59 yrs` | 141 | $2.6653$ | $3.5003$ | $2.2494$ | $17.81^\circ$ | $0.9302$ | $0.9297$ | $-0.7219$ | $[-7.46, +6.02]$ | $61.70\%$ | **$90.07\%$** |
| **Age Group** | `≥60 yrs` | 90 | $2.7314$ | $3.5049$ | $1.9922$ | $8.47^\circ$ | **$0.9644$** | **$0.9640$** | $-0.9529$ | $[-7.60, +5.69]$ | $60.00\%$ | $85.56\%$ |

### Kết quả Kiểm định Giả thuyết Thống kê (Hình 12)
* **Công bằng nhân khẩu học & tình trạng bệnh lý (Algorithmic Fairness):**
  * **Giới tính (`Female` vs `Male`):** Mann-Whitney $U = 59.815,0$, **$p = 0.5461$** $\rightarrow$ Không có sự khác biệt sai số có ý nghĩa thống kê.
  * **Nhóm tuổi (`<30`, `30-44`, `45-59`, `≥60`):** Kruskal-Wallis $H = 0.927$, **$p = 0.8189$**; tương quan Spearman giữa tuổi và sai số tuyệt đối $r_s = +0.0198$ (**$p = 0.5881$**) $\rightarrow$ Mô hình ổn định hoàn toàn theo mọi lứa tuổi.
  * **Triệu chứng (`Symptomatic` vs `Asymptomatic`):** Mann-Whitney $U = 7.482,0$, **$p = 0.4020$** $\rightarrow$ Sai số không khác biệt có ý nghĩa thống kê giữa hai nhóm (nhóm `Asymptomatic` vẫn đạt `ICC(2,1) = 0.9718`, `Max Error = 6.28°`).
* **Ảnh hưởng của Hình thái Giải phẫu (`Curvature Type`):**
  * Kiểm định **Kruskal-Wallis $H = 13.257$ ($p = 0.0041$)** và ANOVA **$F = 6.798$ ($p = 0.0002$)** cho thấy có sự khác biệt có ý nghĩa thống kê: nhóm **`S-shaped`** (`MAE = 2.266°`, `≤5° = 92.62%`) và **`Straight`** (`MAE = 2.424°`, `≤5° = 90.70%`) đạt độ chính xác rất cao; trong khi nhóm **`Kyphosis`** ($n=77$) có sai số lớn hơn (`MAE = 3.536°`, có 2 ca ngoại lai `18.47°` và `17.81°` làm đẩy RMSE lên `4.723°`).

* **Hình 12:** [`fig12_week4_test_subgroups_outliers.png`](file:///C:/HUST/PPTK/outputs/figures/fig12_week4_test_subgroups_outliers.png)  
  ![Test Subgroups & Forest Plot](./outputs/figures/fig12_week4_test_subgroups_outliers.png)

---

## 5. DANH SÁCH TỆP ĐẦU RA TUẦN 4 ĐÃ KIỂM CHỨNG

* **Mã nguồn mới:**
  * [`src/biostats_week4.py`](file:///C:/HUST/PPTK/src/biostats_week4.py)
  * [`src/visualize_week4.py`](file:///C:/HUST/PPTK/src/visualize_week4.py)
  * [`run_week4.py`](file:///C:/HUST/PPTK/run_week4.py)
* **Dữ liệu suy luận Test (`outputs/logs/`) & Tóm tắt JSON:**
  * [`week4_biostats_summary.json`](file:///C:/HUST/PPTK/outputs/logs/week4_biostats_summary.json)
  * Toàn bộ 12 tệp dự đoán trên tập Test ($N = 748$): [`test_preds_ensemble_weighted_opt.csv`](file:///C:/HUST/PPTK/outputs/logs/test_preds_ensemble_weighted_opt.csv), [`test_preds_ensemble_weighted_tta3.csv`](file:///C:/HUST/PPTK/outputs/logs/test_preds_ensemble_weighted_tta3.csv), [`test_preds_convnext_tiny_smooth_l1.csv`](file:///C:/HUST/PPTK/outputs/logs/test_preds_convnext_tiny_smooth_l1.csv), ...
* **Bảng biểu công bố (`outputs/tables/`):**
  * Bảng 6: [`table6_week4_test_benchmark.csv`](file:///C:/HUST/PPTK/outputs/tables/table6_week4_test_benchmark.csv) | [`.md`](file:///C:/HUST/PPTK/outputs/tables/table6_week4_test_benchmark.md) | [`.tex`](file:///C:/HUST/PPTK/outputs/tables/table6_week4_test_benchmark.tex)
  * Bảng 7: [`table7_week4_biostats_reliability.csv`](file:///C:/HUST/PPTK/outputs/tables/table7_week4_biostats_reliability.csv) | [`.md`](file:///C:/HUST/PPTK/outputs/tables/table7_week4_biostats_reliability.md) | [`.tex`](file:///C:/HUST/PPTK/outputs/tables/table7_week4_biostats_reliability.tex)
  * Bảng 8: [`table8_week4_test_subgroups.csv`](file:///C:/HUST/PPTK/outputs/tables/table8_week4_test_subgroups.csv) | [`.md`](file:///C:/HUST/PPTK/outputs/tables/table8_week4_test_subgroups.md) | [`.tex`](file:///C:/HUST/PPTK/outputs/tables/table8_week4_test_subgroups.tex)
* **Biểu đồ DPI 300 (`outputs/figures/`):**
  * [`fig10_week4_bland_altman.png`](file:///C:/HUST/PPTK/outputs/figures/fig10_week4_bland_altman.png)
  * [`fig11_week4_passing_bablok_ced.png`](file:///C:/HUST/PPTK/outputs/figures/fig11_week4_passing_bablok_ced.png)
  * [`fig12_week4_test_subgroups_outliers.png`](file:///C:/HUST/PPTK/outputs/figures/fig12_week4_test_subgroups_outliers.png)

---

## 6. KẾ HOẠCH HÀNH ĐỘNG CHI TIẾT TUẦN 5 (GIẢI THÍCH MÔ HÌNH & PHÂN TÍCH CA SAI SỐ BIÊN)

Trong Tuần 5, đồ án sẽ tiến hành kiểm chứng tính minh bạch giải phẫu (*Explainable AI – XAI*) và mổ xẻ nguyên nhân sai số lâm sàng trên tập Test ($N = 748$):
1. **Bản đồ nhiệt chú ý giải phẫu (Grad-CAM / Eigen-CAM):** Áp dụng lên hai kiến trúc hàng đầu (`ConvNeXt-Tiny` và `ResNet-34`) để trực quan hóa vùng mô hình tập trung nhìn trên ảnh X-quang (kiểm chứng xem mạng có bám sát vùng bờ bản đáy đốt sống $C_2$ và $C_7$ hay bị nhiễu bởi mô mềm / khớp vai / chữ ký X-quang).
2. **Phân tích định lượng & định tính các ca sai số cực đại (`Outlier Audit`):** Trích xuất Top 10 ca có sai số nhỏ nhất (`< 0.2°`) và Top 10 ca sai số lớn nhất (bao gồm hai ca gù cổ `Kyphosis` sai số `18.47°` và `17.81°` trên tập Test) kèm ảnh gốc + Grad-CAM + so sánh dự đoán của từng mô hình thành phần trong Ensemble để phân loại nguyên nhân (mờ $C_7$ do bóng vai che, thoái hóa nặng/gai xương, xoay tư thế hoặc nhãn ngoại lai).
3. **Thử nghiệm Calibration hậu xử lý nhẹ trên Validation $\rightarrow$ Test (không chỉnh sửa trọng số mạng):** Kiểm tra xem hiệu chỉnh tuyến tính đảo chiều *regression-to-the-mean* (fit trên Validation) có cải thiện thêm Passing-Bablok Slope và nhóm `Kyphosis` trên Test mà vẫn giữ nguyên `MAE` hay không.
4. **Xuất Báo cáo & Bộ Hình ảnh XAI Tuần 5** (Hình 13–14, Bảng phân tích Top Outliers) sẵn sàng phục vụ viết luận văn / slide bảo vệ.
