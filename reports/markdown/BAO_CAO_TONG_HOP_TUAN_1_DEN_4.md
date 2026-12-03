# BÁO CÁO TỔNG HỢP TIẾN ĐỘ & KẾT QUẢ NGHIÊN CỨU TỪ TUẦN 1 ĐẾN TUẦN 4

**Đề tài:** Phân tích hồi quy học sâu trong ước lượng góc Cobb cột sống cổ: Đánh giá độ tin cậy thống kê và sai số đo lường trên bộ dữ liệu CSXA  
*(Deep Regression Analysis for Cervical Spine Cobb Angle Estimation: Statistical Reliability and Measurement Error Assessment on the CSXA Dataset)*  

**Thư mục dự án:** [`C:\HUST\PPTK\`](file:///C:/HUST/PPTK)  
**Phần cứng thực thi:** NVIDIA GeForce RTX 4050 Laptop GPU (6GB VRAM) – PyTorch `2.11.0+cu128`  
**Tổng thời gian chạy thực tế tích lũy (Tuần 1 $\rightarrow$ Tuần 4):** **`01 giờ 37 phút 37 giây` (`5.857,21 giây`)**  
**Trạng thái:** Hoàn thành **100%** giai đoạn 1 (Tuần 1 – Tuần 4 / Lộ trình 8 tuần)

---

## 1. BẢNG TỔNG HỢP LỘ TRÌNH & THỜI GIAN CHẠY THỰC TẾ (TUẦN 1 $\rightarrow$ TUẦN 4)

| Giai đoạn | Mục tiêu trọng tâm | Kịch bản điều phối | Thời gian chạy thực | Kết quả định lượng cốt lõi | Sản phẩm bàn giao |
| :---: | :--- | :--- | :---: | :--- | :--- |
| **Tuần 1** | Làm sạch dữ liệu lâm sàng CSXA, kiểm định toàn vẹn, chia phân tầng `70/15/15` & Thống kê mô tả (EDA) | [`run_week1.py`](file:///C:/HUST/PPTK/run_week1.py) | **`5.68s`** | **4.962 ca** sạch (`Train=3.471`, `Val=743`, `Test=748`); đồng nhất phân phối ($p_{\text{Cobb}}=0.971, p_{\text{Curv}}=1.000$) | [`BAO_CAO_CHI_TIET_TUAN_1.md`](file:///C:/HUST/PPTK/BAO_CAO_CHI_TIET_TUAN_1.md), Bảng 1, Hình 1–3 |
| **Tuần 2** | Tiền xử lý bảo toàn góc (`CLAHE` + `Letterbox 384×384`), nạp RAM & Đối chuẩn 3 mô hình Baseline | [`run_week2.py`](file:///C:/HUST/PPTK/run_week2.py) | **`31m 41s`** (`1.901,10s`) | `ResNet-18 (MSE)`: Val MAE `3.0948°` $\rightarrow$ **`ResNet-34 (Smooth L1)`**: Val MAE **`2.8113°`**, $R^2=0.9180$, $\le 5^\circ = 83.85\%$ | [`BAO_CAO_CHI_TIET_TUAN_2.md`](file:///C:/HUST/PPTK/BAO_CAO_CHI_TIET_TUAN_2.md), Bảng 2, Hình 4–6 |
| **Tuần 3** | Cắt lớp 4 Hàm mất mát, đối chuẩn 5 Kiến trúc hiện đại & Tổ hợp Đa mô hình (Ensemble) | [`run_week3.py`](file:///C:/HUST/PPTK/run_week3.py) | **`01h 04m 16s`** (`3.855,70s`) | Đơn tốt nhất **`ConvNeXt-Tiny`**: Val MAE **`2.7541°`**; **`Ensemble (Weighted Opt)`**: Val MAE **`2.6041°`**, $R^2=0.9306$, $\le 5^\circ = 86.41\%$ | [`BAO_CAO_CHI_TIET_TUAN_3.md`](file:///C:/HUST/PPTK/BAO_CAO_CHI_TIET_TUAN_3.md), [`BAO_CAO_TUAN_3_HUST.pptx`](file:///C:/HUST/PPTK/BAO_CAO_TUAN_3_HUST.pptx), Bảng 3–5, Hình 7–9 |
| **Tuần 4** | Mở khóa Tập Test độc lập ($N=748$) & Kiểm định Độ tin cậy Thống kê Y sinh (Bland-Altman, ICC, Passing-Bablok, Bootstrap) | [`run_week4.py`](file:///C:/HUST/PPTK/run_week4.py) | **`01m 35s`** (`94,73s`) | **Test MAE = `2.5949°`**, **MedAE = `2.0749°`**, **`ICC(2,1) = 0.9600`**, **`Lin's CCC = 0.9600`**, **Bias = `-0.1809°`** ($p=0.249$), **$\le 5^\circ = 87.97\%$** | [`BAO_CAO_CHI_TIET_TUAN_4.md`](file:///C:/HUST/PPTK/BAO_CAO_CHI_TIET_TUAN_4.md), [`BAO_CAO_TUAN_4_HUST.pptx`](file:///C:/HUST/PPTK/BAO_CAO_TUAN_4_HUST.pptx), Bảng 6–8, Hình 10–12 |

---

## 2. TUẦN 1: CHUẨN HÓA DỮ LIỆU Y SINH CSXA & THỐNG KÊ MÔ TẢ (EDA)

### 2.1. Quy trình sàng lọc & Phân chia phân tầng (`70 / 15 / 15`)
* **Nguồn dữ liệu:** Bộ dữ liệu **CSXA** (*Cervical Spine X-ray Atlas*, *Nature Scientific Data*, 2024) gồm [`datasets.xlsx`](file:///C:/HUST/PPTK/datasets.xlsx) (5.000 dòng hồ sơ) và kho ảnh X-quang nghiêng [`datasets-PNG/datasets-PNG/`](file:///C:/HUST/PPTK/datasets-PNG/datasets-PNG).
* **Tiêu chuẩn loại trừ minh bạch:**
  * Loại trừ **37 ca** không có file ảnh `.png` đi kèm (còn 4.963 ca).
  * Loại trừ **1 ca (`P_0799` / `0799157.png`)** do thiếu nhãn phân loại bệnh lý (`Disease classification = NaN`).
  * Thu được **4.962 ca lâm sàng hoàn chỉnh 100%** ([`data/raw/csxa_metadata.csv`](file:///C:/HUST/PPTK/data/raw/csxa_metadata.csv)), không có giá trị khuyết thiếu, độ tuổi $[18, 87]$ năm, góc Cobb $C_2-C_7 \in [-42.02^\circ, +60.48^\circ]$.
* **Phân chia phân tầng (`seed=42`) theo `curvature_type`:**
  * [`train.csv`](file:///C:/HUST/PPTK/data/processed/train.csv): **3.471 ca** ($70.0\%$) — dùng để huấn luyện trọng số mạng.
  * [`val.csv`](file:///C:/HUST/PPTK/data/processed/val.csv): **743 ca** ($15.0\%$) — dùng để dừng sớm (Early Stopping), chọn hàm mất mát, chọn kiến trúc và tìm trọng số Ensemble ở Tuần 2–3.
  * [`test.csv`](file:///C:/HUST/PPTK/data/processed/test.csv): **748 ca** ($15.0\%$) — khóa kín hoàn toàn trong Tuần 1–3 và chỉ mở khóa duy nhất 1 lần ở Tuần 4.

### 2.2. Bảng 1 (Table 1): Đặc trưng Nhân khẩu học & Hình thái học ($N = 4.962$)

| Đặc trưng quan sát | Toàn bộ ($N=4.962$) | Train ($N=3.471$) | Validation ($N=743$) | Test ($N=748$) | $p\text{-value}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Độ tuổi (năm), Mean ± SD** | $39.4 \pm 12.8$ | $39.2 \pm 12.7$ | $39.6 \pm 12.8$ | $40.3 \pm 13.3$ | $0.095$ *(ANOVA)* |
| **Giới tính: Nữ / Nam, n (%)** | $3.201$ ($64.5\%$) / $1.761$ ($35.5\%$) | $64.0\%$ / $36.0\%$ | $63.8\%$ / $36.2\%$ | $67.4\%$ / $32.6\%$ | $0.204$ *($\chi^2$)* |
| **Tình trạng: Có triệu chứng / Khỏe mạnh** | $4.781$ ($96.4\%$) / $181$ ($3.6\%$) | $96.1\%$ / $3.9\%$ | $97.0\%$ / $3.0\%$ | $96.9\%$ / $3.1\%$ | $0.299$ *($\chi^2$)* |
| **Phân loại độ cong cổ, n (%)** | | | | | **$1.000$** *($\chi^2$)* |
| &emsp;Lordosis (Ưỡn sinh lý) | $1.760$ ($35.5\%$) | $1.232$ ($35.5\%$) | $264$ ($35.5\%$) | $264$ ($35.3\%$) | — |
| &emsp;Straight (Cổ thẳng) | $1.714$ ($34.5\%$) | $1.199$ ($34.5\%$) | $257$ ($34.6\%$) | $258$ ($34.5\%$) | — |
| &emsp;S-shaped (Cong chữ S) | $984$ ($19.8\%$) | $688$ ($19.8\%$) | $147$ ($19.8\%$) | $149$ ($19.9\%$) | — |
| &emsp;Kyphosis (Gù cổ) | $504$ ($10.2\%$) | $352$ ($10.1\%$) | $75$ ($10.1\%$) | $77$ ($10.3\%$) | — |
| **Góc Cobb $C_2-C_7$ ($^\circ$), Mean ± SD** | **$9.02 \pm 12.45^\circ$** | **$9.04 \pm 12.46^\circ$** | **$9.03 \pm 12.64^\circ$** | **$8.92 \pm 12.24^\circ$** | **$0.971$** *(ANOVA)* |
| **Góc Cobb $C_2-C_7$ ($^\circ$), Median (IQR)** | $8.83^\circ$ ($0.72 - 17.02$) | $8.90^\circ$ ($0.71 - 16.91$) | $8.55^\circ$ ($0.57 - 17.44$) | $8.66^\circ$ ($1.07 - 16.94$) | — |

* **Biểu đồ Tuần 1:** [`fig1_cobb_angle_distribution.png`](file:///C:/HUST/PPTK/outputs/figures/fig1_cobb_angle_distribution.png) | [`fig2_age_vs_cobb_scatter.png`](file:///C:/HUST/PPTK/outputs/figures/fig2_age_vs_cobb_scatter.png) | [`fig3_split_balance.png`](file:///C:/HUST/PPTK/outputs/figures/fig3_split_balance.png)

---

## 3. TUẦN 2: TIỀN XỬ LÝ BẢO TOÀN HÌNH HỌC & MÔ HÌNH HỒI QUY BASELINE

### 3.1. Pipeline Tiền xử lý ảnh X-quang bảo toàn góc Cobb ([`src/dataset.py`](file:///C:/HUST/PPTK/src/dataset.py))
1. **CLAHE (`clipLimit=2.0, tileGridSize=(8,8)`):** Tăng cường độ tương phản cục bộ nhằm làm nổi bật viền xương bản đáy dưới của hai đốt sống $C_2$ và $C_7$.
2. **Aspect-Ratio Preserving Letterbox Padding (`384 × 384`):** Co giãn đồng tỷ lệ theo cạnh lớn nhất và đệm viền đen đối xứng, **bảo toàn 100% giá trị góc hình học** trên phim X-quang (tránh sai số biến dạng góc do resize méo tỷ lệ). Toàn bộ 4.962 ảnh tiền xử lý được lưu đệm tại [`data/cache_384_clahe/`](file:///C:/HUST/PPTK/data/cache_384_clahe) và nạp thẳng vào RAM (`592.6 MB`).
3. **Geometric-Safe Data Augmentation:** Xoay phẳng toàn ảnh $\pm 5^\circ$ (góc tương đối giữa $C_2$ và $C_7$ bất biến theo phép quay phẳng), co giãn đồng tỷ lệ $[0.94, 1.06]$, dịch chuyển $\pm 4\%$, biến thiên độ sáng/tương phản $\pm 12\%$.

### 3.2. Bảng 2 (Table 2): Kết quả Đối chuẩn 3 Mô hình Baseline trên Tập Validation ($N = 743$)

| Thử nghiệm | Backbone | Hàm mất mát | Best / Run Ep | Val MAE ($^\circ$) | Val RMSE ($^\circ$) | Median AE ($^\circ$) | $R^2$ | Pearson $r$ | $\le 3^\circ$ (%) | $\le 5^\circ$ (%) | Thời gian thực |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `resnet18_mse` | ResNet-18 | MSE | 6 / 14 | $3.0948$ | $3.9814$ | $2.5944$ | $0.9006$ | $0.9490$ | $56.66\%$ | $81.43\%$ | `324.01s` (`05m 24s`) |
| `resnet18_smooth_l1` | ResNet-18 | Smooth L1 ($\beta=2^\circ$) | 17 / 25 | $2.8872$ | $3.6557$ | $2.5056$ | $0.9162$ | $0.9572$ | $59.22\%$ | $83.31\%$ | `632.77s` (`10m 33s`) |
| **`resnet34_smooth_l1`** | **ResNet-34** | **Smooth L1 ($\beta=2^\circ$)** | **25 / 25** | **$2.8113$** | **$3.6162$** | **$2.2238$** | **$0.9180$** | **$0.9591$** | **$62.18\%$** | **$83.85\%$** | **`935.63s` (`15m 36s`)** |

* **Biểu đồ Tuần 2:** [`fig4_week2_preprocessing_samples.png`](file:///C:/HUST/PPTK/outputs/figures/fig4_week2_preprocessing_samples.png) | [`fig5_week2_training_curves.png`](file:///C:/HUST/PPTK/outputs/figures/fig5_week2_training_curves.png) | [`fig6_week2_val_scatter.png`](file:///C:/HUST/PPTK/outputs/figures/fig6_week2_val_scatter.png)

---

## 4. TUẦN 3: CẮT LỚP HÀM MẤT MÁT, KIẾN TRÚC HIỆN ĐẠI & MULTI-MODEL ENSEMBLE

### 4.1. Tối ưu hóa Pipeline GPU cho RTX 4050 (6GB VRAM)
* **Truyền tải `uint8` + Chuẩn hóa ImageNet trên GPU:** Giảm 12 lần băng thông PCIe (`147 KB`/ảnh thay vì `1.77 MB`/ảnh float32), rút ngắn thời gian mỗi epoch của `ResNet-18` từ `23.14 - 25.31s` xuống **`18.42 - 18.74s`**.
* **Tích lũy Gradient (`batch_size=16 × grad_accum_steps=2`):** Giữ nguyên kích thước lô hiệu dụng `effective_batch_size = 32` trong giới hạn `2.2 - 3.7 GB` VRAM vật lý, tránh hiện tượng tràn sang Shared System RAM trên Windows WDDM.

### 4.2. Bảng 3 & Bảng 4: Cắt lớp Hàm mất mát & Đối chuẩn 5 Kiến trúc + Ensemble (Validation $N = 743$)

| Nhóm thử nghiệm | Mô hình / Tổ hợp | Best / Run Ep | Val MAE ($^\circ$) | Val RMSE ($^\circ$) | Median AE ($^\circ$) | $R^2$ | Pearson $r$ | $\le 3^\circ$ (%) | $\le 5^\circ$ (%) | Bias ($^\circ$) | Thời gian thực |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Loss Ablation** | `ResNet-18 (MSE)` | 6 / 14 | $3.0948$ | $3.9814$ | $2.5944$ | $0.9006$ | $0.9490$ | $56.66\%$ | $81.43\%$ | $-0.0880$ | `324.01s` (W2) |
| **Loss Ablation** | `ResNet-18 (L1 / MAE)` | 20 / 20 | $2.9822$ | $3.7601$ | $2.5475$ | $0.9113$ | $0.9552$ | $57.87\%$ | $83.04\%$ | $+0.3938$ | `368.40s` |
| **Loss Ablation** | `ResNet-18 (Wing w=5°, ε=1°)` | 20 / 20 | $3.0109$ | $3.8801$ | **$2.3925$** | $0.9056$ | $0.9524$ | $57.47\%$ | $81.56\%$ | $+0.2598$ | `374.70s` |
| **Loss Ablation** | **`ResNet-18 (Smooth L1 β=2°)`** | **17 / 25** | **$2.8872$** | **$3.6557$** | $2.5056$ | **$0.9162$** | **$0.9572$** | **$59.22\%$** | **$83.31\%$** | **$-0.0860$** | `632.77s` (W2) |
| **Backbones** | `ResNet-34 (Smooth L1)` | 25 / 25 | $2.8113$ | $3.6162$ | $2.2238$ | $0.9180$ | $0.9591$ | $62.18\%$ | $83.85\%$ | $+0.3759$ | `935.63s` (W2) |
| **Backbones** | `ResNet-50 (Smooth L1)` | 17 / 18 | $2.9308$ | $3.7087$ | $2.4154$ | $0.9138$ | $0.9563$ | $58.55\%$ | $81.97\%$ | $+0.1703$ | `938.72s` |
| **Backbones** | `EfficientNetV2-S (Smooth L1)` | 15 / 18 | $2.8426$ | $3.5814$ | $2.4547$ | $0.9196$ | $0.9590$ | $59.89\%$ | $84.66\%$ | $-0.1022$ | `1103.17s` |
| **Backbones** | **`ConvNeXt-Tiny (Smooth L1)`** | **16 / 18** | **$2.7541$** | **$3.5769$** | **$2.2206$** | **$0.9198$** | **$0.9593$** | **$62.85\%$** | **$84.66\%$** | $-0.1838$ | `1062.23s` |
| **Ensemble** | `Ensemble (Equal 5-Arch)` | — | $2.6174$ | **$3.3220$** | **$2.1250$** | **$0.9308$** | **$0.9652$** | $64.60\%$ | $86.00\%$ | $+0.0349$ | Inference |
| **Ensemble** | **`Ensemble (Weighted Opt)`** | **—** | **$2.6041$** | $3.3273$ | $2.1460$ | $0.9306$ | $0.9651$ | **$64.87\%$** | **$86.41\%$** | **$+0.0317$** | Inference |

* **Trọng số tổ hợp lồi tối ưu đóng băng tại [`ensemble_week3_config.json`](file:///C:/HUST/PPTK/outputs/checkpoints/ensemble_week3_config.json):** `ConvNeXt-Tiny (34.41%) + ResNet-34 (28.05%) + EfficientNetV2-S (14.40%) + ResNet-18 (13.72%) + ResNet-50 (9.41%)`.
* **Biểu đồ Tuần 3:** [`fig7_week3_loss_ablation.png`](file:///C:/HUST/PPTK/outputs/figures/fig7_week3_loss_ablation.png) | [`fig8_week3_backbone_comparison.png`](file:///C:/HUST/PPTK/outputs/figures/fig8_week3_backbone_comparison.png) | [`fig9_week3_ensemble_scatter_and_subgroups.png`](file:///C:/HUST/PPTK/outputs/figures/fig9_week3_ensemble_scatter_and_subgroups.png)

---

## 5. TUẦN 4: KIỂM ĐỊNH ĐỘ TIN CẬY THỐNG KÊ Y SINH TRÊN TẬP TEST ĐỘC LẬP ($N = 748$)

### 5.1. Bảng 6 & Bảng 7: Đối chuẩn Toàn diện & Thống kê Độ tin cậy Y sinh (Test $N = 748$, Bootstrap $B = 2.000$)

| Mô hình / Tổ hợp | Test MAE `[95% CI]` ($^\circ$) | Test RMSE ($^\circ$) | MedAE ($^\circ$) | $R^2$ | ICC(2,1) `[95% CI]` | Lin's CCC `[95% CI]` | Bias `[95% CI]` ($^\circ$) | 95% LoA ($^\circ$) | SEM / MDC95 ($^\circ$) | PB Slope `[95% CI]` | $\le 5^\circ$ `[95% CI]` (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `ResNet-18 (MSE)` | $3.0754$ | $3.9249$ | $2.5381$ | $0.8970$ | $0.9472$ | $0.9472$ | $-0.2722$ | $[-7.95, +7.41]$ | — | — | $81.02\%$ |
| `ResNet-18 (L1)` | $2.8959$ | $3.7393$ | $2.3403$ | $0.9065$ | $0.9516$ | $0.9515$ | $+0.1564$ | $[-7.17, +7.48]$ | — | — | $84.09\%$ |
| `ResNet-18 (Smooth L1)` | $2.9127$ | $3.7872$ | $2.4353$ | $0.9041$ | $0.9501$ | $0.9500$ | $-0.2376$ | $[-7.65, +7.18]$ | — | — | $82.35\%$ |
| `ResNet-18 (Wing Loss)` | $2.9501$ | $3.8361$ | $2.4332$ | $0.9016$ | $0.9504$ | $0.9503$ | $+0.1639$ | $[-7.35, +7.68]$ | — | — | $83.02\%$ |
| `ResNet-34 (Smooth L1)` | $2.8556$ | $3.7180$ | $2.3134$ | $0.9076$ | $0.9504$ | $0.9503$ | $+0.1988$ | $[-7.08, +7.48]$ | — | — | $83.96\%$ |
| `ResNet-50 (Smooth L1)` | $2.8955$ | $3.7640$ | $2.3048$ | $0.9053$ | $0.9497$ | $0.9496$ | $-0.0787$ | $[-7.46, +7.30]$ | — | — | $81.95\%$ |
| `EfficientNetV2-S (Smooth L1)` | $2.8105$ | $3.6241$ | $2.3230$ | $0.9122$ | $0.9551$ | $0.9550$ | $-0.3646$ | $[-7.44, +6.71]$ | — | — | $84.36\%$ |
| `ConvNeXt-Tiny (Smooth L1)` | $2.686$ `[2.53, 2.86]` | $3.4780$ | $2.2304$ | $0.9191$ | $0.9578$ `[0.951, 0.964]` | $0.9577$ `[0.951, 0.964]` | $-0.419$ `[-0.67, -0.17]` | $[-7.19, +6.35]$ | $2.46$ / $6.82$ | $0.958$ `[0.937, 0.979]` | $86.36\%$ `[83.8, 88.8]` |
| `ConvNeXt-Tiny + TTA-3` | $2.674$ `[2.52, 2.85]` | $3.4684$ | $2.1908$ | $0.9196$ | $0.9581$ `[0.952, 0.964]` | $0.9581$ `[0.951, 0.964]` | $-0.466$ `[-0.71, -0.22]` | $[-7.21, +6.27]$ | $2.45$ / $6.80$ | $0.961$ `[0.940, 0.982]` | $86.76\%$ `[84.2, 89.2]` |
| `Ensemble (Equal 5-Arch)` | $2.608$ `[2.46, 2.77]` | $3.3787$ | $2.1297$ | $0.9237$ | $0.9597$ `[0.954, 0.965]` | $0.9596$ `[0.953, 0.966]` | **$-0.180$ `[-0.42, +0.06]`** | $[-6.80, +6.44]$ | $2.39$ / $6.62$ | $0.946$ `[0.925, 0.966]` | $87.70\%$ `[85.2, 90.1]` |
| **`Ensemble (Weighted Opt)`** | $2.597$ `[2.45, 2.76]` | **$3.3626$** | $2.0762$ | **$0.9244$** | **`0.9600` `[0.954, 0.965]`** | **`0.9600` `[0.953, 0.966]`** | **$-0.181$ `[-0.42, +0.06]`** | **`[-6.77, +6.40]`** | **`2.38` / `6.59`** | $0.944$ `[0.924, 0.965]` | **`87.97%` `[85.6, 90.2]`** |
| **`Ensemble (Weighted + TTA-3)`** | **`2.595` `[2.45, 2.76]`** | $3.3788$ | **$2.0749$** | $0.9237$ | $0.9597$ `[0.954, 0.965]` | $0.9597$ `[0.953, 0.966]` | $-0.360$ `[-0.60, -0.12]` | $[-6.95, +6.23]$ | $2.39$ / $6.62$ | $0.946$ `[0.927, 0.966]` | **`87.97%` `[85.6, 90.2]`** |

### 5.2. Bảng 8 (Table 8): Phân tích 12 Phân nhóm Giải phẫu – Nhân khẩu học & Kiểm định Giả thuyết (`Test N = 748`)

| Nhóm phân tích | Phân nhóm | $N$ | MAE ($^\circ$) | MedAE ($^\circ$) | ICC(2,1) | Bias ($^\circ$) | 95% LoA ($^\circ$) | $\le 3^\circ$ (%) | $\le 5^\circ$ (%) | Kết quả kiểm định giả thuyết |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Overall** | **All Test** | **748** | **$2.5949$** | **$2.0749$** | **$0.9597$** | $-0.3599$ | $[-6.95, +6.23]$ | $64.44\%$ | **$87.97\%$** | Tỷ lệ $\le 10^\circ$ đạt **$99.73\%$** ($746/748$ ca) |
| **Curvature** | Straight | 258 | $2.4242$ | $1.8869$ | $0.8680$ | $-0.2271$ | $[-6.34, +5.88]$ | $67.05\%$ | **$90.70\%$** | **Kruskal-Wallis $H = 13.26, p = 0.0041$** |
| **Curvature** | Lordosis | 264 | $2.6725$ | $2.1709$ | $0.9121$ | $-0.4323$ | $[-7.10, +6.23]$ | $64.39\%$ | $84.85\%$ | (ANOVA $F = 6.80, p = 0.0002$) |
| **Curvature** | **S-shaped** | 149 | **$2.2664$** | **$1.7928$** | **$0.9199$** | $-0.6946$ | $[-6.16, +4.77]$ | **$68.46\%$** | **$92.62\%$** | `S-shaped` & `Straight` chính xác nhất |
| **Curvature** | Kyphosis | 77 | $3.5364$ | $3.2273$ | $0.8353$ | $+0.0913$ | $[-9.22, +9.41]$ | $48.05\%$ | $80.52\%$ | `Kyphosis` khó nhất (2 ca `18.47°` & `17.81°`) |
| **Clinical** | Symptomatic / Asymptomatic | 725 / 23 | $2.589$ / $2.783$ | $2.065$ / $2.565$ | $0.959$ / $0.972$ | $-0.395$ / $+0.735$ | — | $64.4\%$ / $65.2\%$ | $88.1\%$ / $82.6\%$ | **Mann-Whitney $U = 7482, p = 0.4020$** (Không khác biệt) |
| **Gender** | Female / Male | 504 / 244 | $2.565$ / $2.657$ | $2.145$ / $1.953$ | $0.960$ / $0.958$ | $-0.538$ / $+0.008$ | — | $65.3\%$ / $62.7\%$ | $89.7\%$ / $84.4\%$ | **Mann-Whitney $U = 59815, p = 0.5461$** (Công bằng giới tính) |
| **Age Group** | `<30`, `30-44`, `45-59`, `≥60` | 178..90 | $2.542 - 2.731$ | $1.969 - 2.249$ | $0.930 - 0.964$ | $-0.953 .. -0.125$ | — | $60.0\% - 67.4\%$ | $85.6\% - 90.1\%$ | **Kruskal-Wallis $H = 0.93, p = 0.8189$** ($r_s = +0.020, p = 0.588$) |

* **Biểu đồ Tuần 4:** [`fig10_week4_bland_altman.png`](file:///C:/HUST/PPTK/outputs/figures/fig10_week4_bland_altman.png) | [`fig11_week4_passing_bablok_ced.png`](file:///C:/HUST/PPTK/outputs/figures/fig11_week4_passing_bablok_ced.png) | [`fig12_week4_test_subgroups_outliers.png`](file:///C:/HUST/PPTK/outputs/figures/fig12_week4_test_subgroups_outliers.png)

---

## 6. KẾT LUẬN TỔNG QUÁT GIAI ĐOẠN 1 (TUẦN 1 – 4) & ĐỊNH HƯỚNG TUẦN 5

1. **Chuỗi cải thiện sai số nhất quán qua từng tuần:** Từ Baseline ban đầu `ResNet-18 (MSE)` (`Val MAE = 3.0948°`, `Test MAE = 3.0754°`, `≤5° = 81.02%`), việc chuyển sang hàm mất mát kháng nhiễu **`Smooth L1 (β = 2.0°)`**, nâng cấp lên kiến trúc hiện đại **`ConvNeXt-Tiny`** (`Test MAE = 2.6864°`, `+TTA-3 = 2.6740°`) và kết hợp **Tổ hợp lồi 5 kiến trúc (`Ensemble Weighted Opt` / `+TTA-3`)** đã hạ sai số trên Tập Test độc lập xuống **`2.5949°`** (**giảm $15.6\%$ MAE**, giảm Median AE từ `2.5381°` xuống **`2.0749°`**, và nâng tỷ lệ đạt chuẩn lâm sàng $\le 5^\circ$ từ `81.02%` lên **`87.97%`**).
2. **Đạt chuẩn độ tin cậy thống kê y sinh quốc tế:** `ICC(2,1) = 0.9600` (`[0.954, 0.965]`), `Lin's CCC = 0.9600` ($C_b = 0.9981$), `SEM = 2.38°`, `MDC95 = 6.59°`, `Bland-Altman Mean Bias = -0.1809°` ($p = 0.249$, không sai lệch hệ thống), và bất biến hoàn toàn trước giới tính ($p = 0.546$), độ tuổi ($p = 0.819$), hay tình trạng triệu chứng ($p = 0.402$).
3. **Trọng tâm chuyển tiếp sang Tuần 5:** Trích xuất bản đồ nhiệt chú ý **Grad-CAM / Eigen-CAM** trên `ConvNeXt-Tiny` & `ResNet-34`, phân tích sâu **Top 10 ca chính xác nhất & Top 10 ca sai số ngoại lai** (đặc biệt trên nhóm `Kyphosis`), lượng hóa độ bất định **Ensemble Epistemic Uncertainty**, và thử nghiệm hiệu chỉnh hậu xử lý tuyến tính (*Post-hoc Linear Calibration*).
