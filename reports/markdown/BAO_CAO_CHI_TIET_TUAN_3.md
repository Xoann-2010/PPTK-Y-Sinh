# BÁO CÁO TIẾN ĐỘ CHI TIẾT TUẦN 3

**Đề tài:** Phân tích hồi quy học sâu trong ước lượng góc Cobb cột sống cổ: Đánh giá độ tin cậy thống kê và sai số đo lường trên bộ dữ liệu CSXA  
*(Deep Regression Analysis for Cervical Spine Cobb Angle Estimation: Statistical Reliability and Measurement Error Assessment on the CSXA Dataset)*  

**Thời gian chạy thực tế (GPU Training Pipeline):** `2026-11-16 00:56:16` $\rightarrow$ `2026-11-16 02:00:32` (**Tổng thời gian thực: `01h 04m 16s` / `3.855,70 giây`**)  
**Phần cứng thực thi:** NVIDIA GeForce RTX 4050 Laptop GPU (6GB VRAM) – PyTorch `2.11.0+cu128`  
**Trạng thái:** Hoàn thành 100% kế hoạch Tuần 3  
* **Mô hình đơn kiến trúc hiện đại tốt nhất:** `ConvNeXt-Tiny (Smooth L1)` đạt **Val MAE = $2.7541^\circ$**, Median AE = $2.2206^\circ$, $R^2 = 0.9198$, $\le 5^\circ = 84.66\%$.  
* **Tổ hợp Đa mô hình (5-Arch Weighted Ensemble):** Đạt **Val MAE = $2.6041^\circ$**, Median AE = **$2.1460^\circ$**, RMSE = $3.3273^\circ$, $R^2 = 0.9306$, Pearson $r = 0.9651$, độ lệch hệ thống **Bias = $+0.0317^\circ$**, và tỷ lệ đạt chuẩn lâm sàng **$\le 5^\circ = 86.41\%$** ($\le 3^\circ = 64.87\%$).  
* Trên nhóm giải phẫu **Straight ($n = 257$)**, Ensemble vượt mốc mục tiêu $2.50^\circ$ với **MAE = $2.4791^\circ$** ($\le 3^\circ = 68.87\%$).

---

## 1. TỔNG QUAN TIẾN ĐỘ & NHẬT KÝ THỜI GIAN CHẠY THỰC TẾ

### 1.1. Tối ưu hóa kỹ thuật GPU cho RTX 4050 (6GB VRAM)
Trong quá trình đo đạc phần cứng trước khi chạy Tuần 3, pipeline đã giải quyết hai nút thắt hiệu năng quan trọng trên GPU laptop 6GB VRAM (~4.96 GB VRAM khả dụng thực tế trên Windows WDDM):
1. **Truyền tải `uint8` & Chuẩn hóa ImageNet trên GPU (`src/dataset.py`, `src/train_baseline.py`):** Thay vì chuyển đổi `float32` 3 kênh (`1.77 MB`/ảnh) trên CPU, Dataset trả về tensor `uint8 (1, 384, 384)` (`147 KB`/ảnh, giảm **12 lần** băng thông PCIe) kết hợp `cv2.convertScaleAbs`. Phép mở rộng 3 kênh và chuẩn hóa ImageNet được thực thi trực tiếp trên GPU. Nhờ đó, tốc độ huấn luyện `ResNet-18` giảm từ **`23.14s - 25.31s/epoch`** (Tuần 2) xuống còn **`18.42s - 18.74s/epoch`** (tính cả Epoch 1 khởi tạo; các epoch ổn định chỉ **`16.4s - 18.0s/epoch`**).
2. **Kiểm soát VRAM bằng `batch_size=16` × `grad_accum_steps=2`:** Đo đạc thực tế cho thấy ở `batch_size=32`, `EfficientNetV2-S` (`7.204 MB`) và `ConvNeXt-Tiny` (`5.770 MB`) bị tràn VRAM sang RAM hệ thống, làm chậm tốc độ 4–5 lần (`186s - 297s/epoch`). Cấu hình `batch_size=16` kết hợp tích lũy gradient `grad_accum_steps=2` giữ nguyên kích thước lô hiệu dụng `effective_batch_size = 32` trong giới hạn `2.2 - 3.7 GB` VRAM vật lý, đạt tốc độ ổn định `48s - 58s/epoch`.

### 1.2. Nhật ký thời gian chạy thực tế (Wall-Clock Timeline)

| Giai đoạn / Thử nghiệm | Epochs (Best/Run) | Thời điểm bắt đầu | Thời điểm kết thúc | Thời gian chạy thực | Trung bình / Epoch | Nguồn / Trạng thái |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Bước 1: Nạp RAM 4.214 ảnh `uint8` (592.6 MB)** | — | `00:56:16` | `00:56:18` | **`2.02s`** | — | ✅ Hoàn tất |
| **`resnet18_mse`** (Kế thừa Tuần 2) | `6 / 14` (ES) | `01:04:55 (W2)` | `01:10:20 (W2)` | `324.01s` (`05m 24s`) | `23.14s` | ✅ Kế thừa W2 |
| **`resnet18_l1`** *(Mới - Tuần 3)* | `20 / 20` | `00:56:18` | `01:02:27` | **`368.40s` (`06m 08s`)** | **`18.42s`** | ✅ Hoàn tất |
| **`resnet18_smooth_l1`** (Kế thừa Tuần 2) | `17 / 25` | `01:10:20 (W2)` | `01:20:53 (W2)` | `632.77s` (`10m 33s`) | `25.31s` | ✅ Kế thừa W2 |
| **`resnet18_wing`** *(Mới - Tuần 3)* | `20 / 20` | `01:02:27` | `01:08:42` | **`374.70s` (`06m 15s`)** | **`18.74s`** | ✅ Hoàn tất |
| **`resnet34_smooth_l1`** (Kế thừa Tuần 2) | `25 / 25` | `01:20:53 (W2)` | `01:36:29 (W2)` | `935.63s` (`15m 36s`) | `37.43s` | ✅ Kế thừa W2 |
| **`resnet50_smooth_l1`** *(Mới - Tuần 3)* | `17 / 18` | `01:08:44` | `01:24:23` | **`938.72s` (`15m 39s`)** | **`52.15s`** | ✅ Hoàn tất |
| **`efficientnet_v2_s_smooth_l1`** *(Mới - Tuần 3)* | `15 / 18` | `01:24:23` | `01:42:47` | **`1103.17s` (`18m 23s`)** | **`61.29s`** | ✅ Hoàn tất |
| **`convnext_tiny_smooth_l1`** *(Mới - Tuần 3)* | `16 / 18` | `01:42:47` | `02:00:30` | **`1062.23s` (`17m 42s`)** | **`59.01s`** | ✅ Hoàn tất |
| **Bước 4: Ensemble, Bảng 3–5 & Biểu đồ 7–9** | — | `02:00:30` | `02:00:32` | **`1.50s`** | — | ✅ Hoàn tất |
| **TỔNG THỜI GIAN CHẠY THỰC TUẦN 3** | — | **`00:56:16`** | **`02:00:32`** | **`01h 04m 16s` (`3855.70s`)** | — | **✅ Thành công** |

*(Ghi chú: Sau khi kiểm tra trực quan, bố cục chú thích trên các Hình 7, 8, 9 được tinh chỉnh và kết xuất lại từ dữ liệu cache trong `4.02s` tại `02:01:32 -> 02:01:36`.)*

---

## 2. NGHIÊN CỨU CẮT LỚP HÀM MẤT MÁT (LOSS FUNCTION ABLATION)

Mục tiêu của Bước 2 là khảo sát định lượng 4 hàm mất mát hồi quy trên cùng một kiến trúc cố định `ResNet-18` (`src/losses.py`, toàn bộ phép tính loss được ép sang độ chính xác `float32` ngoài vùng `autocast`):
* **MSE Loss:** $\mathcal{L}_{\text{MSE}}(e) = e^2$ — trừng phạt bậc hai với sai số lớn.
* **L1 Loss (MAE):** $\mathcal{L}_{\text{L1}}(e) = |e|$ — tối ưu trực tiếp kỳ vọng sai số tuyệt đối, gradient không đổi $\pm 1$.
* **Smooth L1 Loss ($\beta = 2.0^\circ$):** bậc hai trong khoảng $|e| < 2.0^\circ$ để gradient hội tụ êm quanh cực tiểu, và tuyến tính khi $|e| \ge 2.0^\circ$ để kháng nhiễu ngoại lai.
* **Wing Loss ($w = 5.0^\circ, \varepsilon = 1.0^\circ$):** $\text{Wing}(e) = w \ln(1 + |e|/\varepsilon)$ khi $|e| < w$ và $|e| - C$ khi $|e| \ge w$, khuếch đại gradient trên vùng sai số nhỏ–trung bình.

### Bảng 3 (Table 3): Kết quả cắt lớp Hàm mất mát trên `ResNet-18` (Tập Validation, $N = 743$)

| Thử nghiệm | Hàm mất mát | Best / Run Epoch | Val MAE ($^\circ$) | Val RMSE ($^\circ$) | Median AE ($^\circ$) | $R^2$ | Pearson $r$ | $\le 3^\circ$ (%) | $\le 5^\circ$ (%) | Bias ($^\circ$) | SD Diff ($^\circ$) | Thời gian thực |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `resnet18_mse` | MSE | 6 / 14 | $3.0948$ | $3.9814$ | $2.5944$ | $0.9006$ | $0.9490$ | $56.66\%$ | $81.43\%$ | $-0.0880$ | $3.9831$ | `324.01s` (W2) |
| `resnet18_l1` | L1 (MAE) | 20 / 20 | $2.9822$ | $3.7601$ | $2.5475$ | $0.9113$ | $0.9552$ | $57.87\%$ | $83.04\%$ | $+0.3938$ | $3.7420$ | `368.40s` |
| **`resnet18_smooth_l1`** | **Smooth L1 ($\beta=2^\circ$)** | **17 / 25** | **$2.8872$** | **$3.6557$** | $2.5056$ | **$0.9162$** | **$0.9572$** | **$59.22\%$** | **$83.31\%$** | **$-0.0860$** | **$3.6571$** | `632.77s` (W2) |
| `resnet18_wing` | Wing ($w=5^\circ, \varepsilon=1^\circ$) | 20 / 20 | $3.0109$ | $3.8801$ | **$2.3925$** | $0.9056$ | $0.9524$ | $57.47\%$ | $81.56\%$ | $+0.2598$ | $3.8740$ | `374.70s` |

> **Phân tích chuyên môn từ Bảng 3 & Hình 7:**
> 1. **Smooth L1 ($\beta = 2.0^\circ$) đạt hiệu năng tổng thể tối ưu nhất:** Đạt **Val MAE thấp nhất ($2.8872^\circ$)**, **Val RMSE thấp nhất ($3.6557^\circ$)**, **$R^2$ cao nhất ($0.9162$)**, độ lệch hệ thống gần bằng không (**Bias = $-0.0860^\circ$**), và **83.31%** ca nằm trong dung sai lâm sàng $\le 5^\circ$.
> 2. **Cơ chế hội tụ của Wing Loss và L1 Loss:** `Wing Loss` thu được **Median AE thấp nhất ($2.3925^\circ$)** nhờ khuếch đại gradient với sai số nhỏ, nhưng chính độ dốc lớn gần 0 và chuyển tiếp log tại vùng $\le 5^\circ$ làm tăng nhẹ phương sai trên các ca khó (`RMSE = 3.8801°`). Trong khi đó, `L1` đạt MAE = `2.9822°` nhưng bị lệch bias dương (`+0.3938°`) và dao động Val MAE mạnh ở đầu quá trình học (Epochs 7–9). `MSE` dừng sớm tại Epoch 14 do nhạy cảm với các ca sai số ngoại lai.
> 3. **Quyết định chọn hàm mất mát cho Bước 3:** Dựa trên kết quả đối chuẩn khách quan (`Smooth L1 = 2.8872°` tốt hơn `Wing = 3.0109°`), **Smooth L1 ($\beta = 2.0^\circ$)** được chọn làm hàm mất mát chuẩn để huấn luyện các kiến trúc hiện đại ở Bước 3.

* **Hình 7:** [`fig7_week3_loss_ablation.png`](file:///C:/HUST/PPTK/outputs/figures/fig7_week3_loss_ablation.png)  
  ![Loss Function Ablation Study](./outputs/figures/fig7_week3_loss_ablation.png)

---

## 3. ĐỐI CHUẨN KIẾN TRÚC HIỆN ĐẠI & TỔ HỢP ĐA MÔ HÌNH (ENSEMBLE)

Bước 3 và Bước 4 đối chuẩn toàn diện 5 kiến trúc khác biệt về cấu trúc đặc trưng (`ResNet-18`, `ResNet-34`, `ResNet-50`, `EfficientNetV2-S`, `ConvNeXt-Tiny`) cùng hai chiến lược tổ hợp đa mô hình trên tập Validation ($N = 743$).

### Bảng 4 (Table 4): Hiệu năng 5 Kiến trúc Đơn & Multi-Model Ensemble (Validation Set $N = 743$)

| Thử nghiệm | Kiến trúc / Tổ hợp | Best Ep | Val MAE ($^\circ$) | Val RMSE ($^\circ$) | Median AE ($^\circ$) | $R^2$ | Pearson $r$ | $\le 3^\circ$ (%) | $\le 5^\circ$ (%) | Bias ($^\circ$) | SD Diff ($^\circ$) | Thời gian thực |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `resnet18_smooth_l1` | ResNet-18 (Smooth L1) | 17 | $2.8872$ | $3.6557$ | $2.5056$ | $0.9162$ | $0.9572$ | $59.22\%$ | $83.31\%$ | $-0.0860$ | $3.6571$ | `632.77s` (W2) |
| `resnet34_smooth_l1` | ResNet-34 (Smooth L1) | 25 | $2.8113$ | $3.6162$ | $2.2238$ | $0.9180$ | $0.9591$ | $62.18\%$ | $83.85\%$ | $+0.3759$ | $3.5991$ | `935.63s` (W2) |
| `resnet50_smooth_l1` | ResNet-50 (Smooth L1) | 17 | $2.9308$ | $3.7087$ | $2.4154$ | $0.9138$ | $0.9563$ | $58.55\%$ | $81.97\%$ | $+0.1703$ | $3.7073$ | `938.72s` |
| `efficientnet_v2_s_smooth_l1` | EfficientNetV2-S (Smooth L1) | 15 | $2.8426$ | $3.5814$ | $2.4547$ | $0.9196$ | $0.9590$ | $59.89\%$ | $84.66\%$ | $-0.1022$ | $3.5824$ | `1103.17s` |
| **`convnext_tiny_smooth_l1`** | **ConvNeXt-Tiny (Smooth L1)** | **16** | **$2.7541$** | **$3.5769$** | **$2.2206$** | **$0.9198$** | **$0.9593$** | **$62.85\%$** | **$84.66\%$** | $-0.1838$ | **$3.5746$** | `1062.23s` |
| `ensemble_equal_5` | Ensemble (Equal 5-Arch) | — | $2.6174$ | **$3.3220$** | **$2.1250$** | **$0.9308$** | **$0.9652$** | $64.60\%$ | $86.00\%$ | $+0.0349$ | **$3.3240$** | Inference |
| **`ensemble_weighted_opt`** | **Ensemble (Weighted Opt)** | **—** | **$2.6041$** | $3.3273$ | $2.1460$ | $0.9306$ | $0.9651$ | **$64.87\%$** | **$86.41\%$** | **$+0.0317$** | $3.3294$ | Inference |

**Trọng số tổ hợp lồi tối ưu (`outputs/checkpoints/ensemble_week3_config.json`):**
* `convnext_tiny_smooth_l1`: **`34.41%`** (`0.344122`)
* `resnet34_smooth_l1`: **`28.05%`** (`0.280535`)
* `efficientnet_v2_s_smooth_l1`: **`14.40%`** (`0.144027`)
* `resnet18_smooth_l1`: **`13.72%`** (`0.137244`)
* `resnet50_smooth_l1`: **`9.41%`** (`0.094072`)

> **Nhận xét nổi bật từ Bảng 4 & Hình 8:**
> 1. **`ConvNeXt-Tiny` là kiến trúc đơn mạnh nhất:** Nhân tích chập kích thước lớn ($7\times 7$ depthwise convolutions) kết hợp LayerNorm giúp nắm bắt ngữ cảnh hình học khoảng cách xa giữa hai bản đáy đốt sống $C_2$ và $C_7$ tốt hơn các khối bottleneck truyền thống, hạ Val MAE xuống **`2.7541°`** và nâng tỷ lệ đạt chuẩn $\le 5^\circ$ lên **`84.66%`**.
> 2. **Hiện tượng quá khớp nhẹ ở `ResNet-50`:** `ResNet-50` giảm Train MAE xuống $1.55^\circ$ nhưng Val MAE chỉ đạt $2.9308^\circ$, cho thấy mạng Bottleneck 25.6M tham số dễ ghi nhớ nhiễu nhãn trên tập X-quang kích thước trung bình ($N_{\text{train}} = 3.471$) hơn `ResNet-34` ($2.8113^\circ$) và `ConvNeXt-Tiny` ($2.7541^\circ$).
> 3. **Hiệu quả đột phá của Đa dạng Kiến trúc (Ensemble Diversity):** Kết hợp cả 5 kiến trúc (trong đó 2 mô hình có xu hướng bias dương nhẹ là `ResNet-34` $+0.376^\circ$ và `ResNet-50` $+0.170^\circ$, bù trừ với 3 mô hình bias âm nhẹ là `ConvNeXt-Tiny` $-0.184^\circ$, `EfficientNetV2-S` $-0.102^\circ$, `ResNet-18` $-0.086^\circ$) đã **triệt tiêu hoàn toàn độ lệch hệ thống về $+0.0317^\circ$**, giảm Val MAE xuống **`2.6041°`** (**giảm $15.9\%$** so với baseline `ResNet-18 MSE` $3.0948^\circ$ và giảm $0.150^\circ$ so với mô hình đơn tốt nhất), đồng thời đẩy $R^2$ vượt mốc **`0.9306`** và **86.41%** ca đạt chuẩn lâm sàng $\le 5^\circ$. Đáng chú ý, ngay cả **Ensemble đồng trọng số (0 tham số tinh chỉnh)** cũng đạt **`2.6174°`**, khẳng định độ cải thiện đến từ bản chất giảm phương sai chứ không phải overfit trọng số.

* **Hình 8:** [`fig8_week3_backbone_comparison.png`](file:///C:/HUST/PPTK/outputs/figures/fig8_week3_backbone_comparison.png)  
  ![Benchmarking Modern Deep Backbones & Multi-Model Ensemble](./outputs/figures/fig8_week3_backbone_comparison.png)

---

## 4. PHÂN TÍCH SAI SỐ PHÂN NHÓM GIẢI PHẪU & LÂM SÀNG (BẢNG 5)

### Bảng 5 (Table 5): So sánh sai số theo hình thái độ cong và tình trạng triệu chứng (Val $N = 743$)

| Mô hình | Nhóm phân tích | Phân nhóm con | $N$ | MAE ($^\circ$) | RMSE ($^\circ$) | Median AE ($^\circ$) | Max Error ($^\circ$) | Bias ($^\circ$) | $\le 3^\circ$ (%) | $\le 5^\circ$ (%) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ConvNeXt-Tiny`** | Overall | All Validation | 743 | $2.7541$ | $3.5769$ | $2.2206$ | $17.39^\circ$ | $-0.1838$ | $62.85\%$ | $84.66\%$ |
| `ConvNeXt-Tiny` | Curvature | **Straight** | 257 | $2.6864$ | $3.4398$ | $2.1525$ | $10.15^\circ$ | $+0.1372$ | $64.98\%$ | $85.99\%$ |
| `ConvNeXt-Tiny` | Curvature | **Lordosis** | 264 | $2.8547$ | $3.6903$ | $2.3600$ | $17.39^\circ$ | $-0.4988$ | $60.98\%$ | $84.09\%$ |
| `ConvNeXt-Tiny` | Curvature | **S-shaped** | 147 | $2.6393$ | $3.6378$ | $2.0078$ | $12.16^\circ$ | $-0.4716$ | $66.67\%$ | $84.35\%$ |
| `ConvNeXt-Tiny` | Curvature | **Kyphosis** | 75 | $2.8575$ | $3.5116$ | $2.4709$ | $8.68^\circ$ | $+0.3893$ | $54.67\%$ | $82.67\%$ |
| `ConvNeXt-Tiny` | Clinical | Symptomatic | 721 | $2.7368$ | $3.5574$ | $2.2206$ | $17.39^\circ$ | $-0.1850$ | $63.11\%$ | $85.16\%$ |
| `ConvNeXt-Tiny` | Clinical | Asymptomatic | 22 | $3.3205$ | $4.1677$ | $2.4549$ | $9.20^\circ$ | $-0.1433$ | $54.55\%$ | $68.18\%$ |
| **`Ensemble (Weighted Opt)`** | **Overall** | **All Validation** | **743** | **$2.6041$** | **$3.3273$** | **$2.1460$** | **$11.79^\circ$** | **$+0.0317$** | **$64.87\%$** | **$86.41\%$** |
| **`Ensemble (Weighted Opt)`** | Curvature | **Straight** | 257 | **$2.4791$** | **$3.1960$** | **$1.9717$** | $9.89^\circ$ | $+0.2806$ | **$68.87\%$** | $85.60\%$ |
| **`Ensemble (Weighted Opt)`** | Curvature | **Lordosis** | 264 | $2.7053$ | $3.4180$ | $2.2525$ | $10.09^\circ$ | $-0.3733$ | $61.74\%$ | $86.36\%$ |
| **`Ensemble (Weighted Opt)`** | Curvature | **S-shaped** | 147 | $2.5983$ | $3.3805$ | $2.0739$ | $11.79^\circ$ | $-0.1958$ | $66.67\%$ | $87.07\%$ |
| **`Ensemble (Weighted Opt)`** | Curvature | **Kyphosis** | 75 | $2.6876$ | $3.3397$ | $2.5673$ | **$8.61^\circ$** | $+1.0507$ | $58.67\%$ | **$88.00\%$** |
| **`Ensemble (Weighted Opt)`** | Clinical | Symptomatic | 721 | **$2.5769$** | **$3.2919$** | **$2.1384$** | $11.79^\circ$ | $+0.0395$ | $65.33\%$ | $86.82\%$ |
| **`Ensemble (Weighted Opt)`** | Clinical | Asymptomatic | 22 | $3.4971$ | $4.3300$ | $3.0896$ | $9.89^\circ$ | $-0.2220$ | $50.00\%$ | $72.73\%$ |

* **Hình 9:** [`fig9_week3_ensemble_scatter_and_subgroups.png`](file:///C:/HUST/PPTK/outputs/figures/fig9_week3_ensemble_scatter_and_subgroups.png)  
  ![Parity Plot & Subgroup Error Analysis](./outputs/figures/fig9_week3_ensemble_scatter_and_subgroups.png)

> **Đánh giá khách quan so với ngưỡng mục tiêu $2.50^\circ$:**
> * Sai số cực đại (`Max Error`) trên toàn bộ 743 ca Validation giảm mạnh **`32.2%`** (từ $17.39^\circ$ ở `ConvNeXt-Tiny` xuống còn $11.79^\circ$ ở `Ensemble`). Tỷ lệ đạt chuẩn $\le 5^\circ$ trên nhóm **Kyphosis** đạt tới **`88.00%`**, nhóm **S-shaped** đạt **`87.07%`**, và nhóm **Straight** đạt **`MAE = 2.4791°`** ($< 2.50^\circ$).
> * Trên tổng thể $N=743$, hồi quy trực tiếp một giai đoạn (`single-stage direct angle regression`) hội tụ tại **`Val MAE = 2.6041°`** (`Median AE = 2.1460°`), chạm sát ngưỡng kỳ vọng $2.50^\circ$. Nguyên nhân giới hạn tiệm cận (error floor) nằm ở phương sai nội tại khi bác sĩ gán nhãn góc Cobb thủ công trên phim X-quang nghiêng ($\sim 2^\circ - 3^\circ$ inter-observer variability) và đặc biệt ở nhóm thiểu số `Asymptomatic` ($n=22$ trong Val, chỉ chiếm $3.6\%$ tập dữ liệu). Ở góc độ thống kê y sinh, sai số **`2.60°` MAE / `2.15°` MedAE** đã nằm thấp hơn rõ rệt ngưỡng dao động cho phép lâm sàng ($\pm 5^\circ$).

---

## 5. DANH SÁCH TỆP ĐẦU RA TUẦN 3 ĐÃ KIỂM CHỨNG

* **Mã nguồn cập nhật / tạo mới:**
  * [`src/dataset.py`](file:///C:/HUST/PPTK/src/dataset.py) (thêm chế độ `return_uint8` và `cv2.convertScaleAbs`)
  * [`src/losses.py`](file:///C:/HUST/PPTK/src/losses.py) (`MSE`, `L1`, `Smooth L1`, `WingLoss`, ép tính `float32`)
  * [`src/metrics.py`](file:///C:/HUST/PPTK/src/metrics.py) (bổ sung `bias` và `sd_diff`)
  * [`src/train_baseline.py`](file:///C:/HUST/PPTK/src/train_baseline.py) (chuẩn hóa GPU + `grad_accum_steps` + giải phóng VRAM + xuất `meta_*.json`)
  * [`src/visualize_week3.py`](file:///C:/HUST/PPTK/src/visualize_week3.py) & [`run_week3.py`](file:///C:/HUST/PPTK/run_week3.py)
* **Checkpoints & Cấu hình Ensemble (`outputs/checkpoints/`):**
  * [`best_resnet18_l1.pth`](file:///C:/HUST/PPTK/outputs/checkpoints/best_resnet18_l1.pth), [`best_resnet18_wing.pth`](file:///C:/HUST/PPTK/outputs/checkpoints/best_resnet18_wing.pth)
  * [`best_resnet50_smooth_l1.pth`](file:///C:/HUST/PPTK/outputs/checkpoints/best_resnet50_smooth_l1.pth), [`best_efficientnet_v2_s_smooth_l1.pth`](file:///C:/HUST/PPTK/outputs/checkpoints/best_efficientnet_v2_s_smooth_l1.pth), [`best_convnext_tiny_smooth_l1.pth`](file:///C:/HUST/PPTK/outputs/checkpoints/best_convnext_tiny_smooth_l1.pth)
  * [`ensemble_week3_config.json`](file:///C:/HUST/PPTK/outputs/checkpoints/ensemble_week3_config.json)
* **Bảng biểu công bố (`outputs/tables/`):**
  * Bảng 3: [`table3_week3_loss_ablation.csv`](file:///C:/HUST/PPTK/outputs/tables/table3_week3_loss_ablation.csv) | [`.md`](file:///C:/HUST/PPTK/outputs/tables/table3_week3_loss_ablation.md) | [`.tex`](file:///C:/HUST/PPTK/outputs/tables/table3_week3_loss_ablation.tex)
  * Bảng 4: [`table4_week3_backbones_ensemble.csv`](file:///C:/HUST/PPTK/outputs/tables/table4_week3_backbones_ensemble.csv) | [`.md`](file:///C:/HUST/PPTK/outputs/tables/table4_week3_backbones_ensemble.md) | [`.tex`](file:///C:/HUST/PPTK/outputs/tables/table4_week3_backbones_ensemble.tex)
  * Bảng 5: [`table5_week3_subgroup_error.csv`](file:///C:/HUST/PPTK/outputs/tables/table5_week3_subgroup_error.csv) | [`.md`](file:///C:/HUST/PPTK/outputs/tables/table5_week3_subgroup_error.md) | [`.tex`](file:///C:/HUST/PPTK/outputs/tables/table5_week3_subgroup_error.tex)
* **Biểu đồ DPI 300 (`outputs/figures/`):**
  * [`fig7_week3_loss_ablation.png`](file:///C:/HUST/PPTK/outputs/figures/fig7_week3_loss_ablation.png)
  * [`fig8_week3_backbone_comparison.png`](file:///C:/HUST/PPTK/outputs/figures/fig8_week3_backbone_comparison.png)
  * [`fig9_week3_ensemble_scatter_and_subgroups.png`](file:///C:/HUST/PPTK/outputs/figures/fig9_week3_ensemble_scatter_and_subgroups.png)

---

## 6. KẾ HOẠCH HÀNH ĐỘNG CHI TIẾT TUẦN 4 (KẾ HOẠCH TUẦN SAU — ĐÁNH GIÁ ĐỘ TIN CẬY THỐNG KÊ Y SINH)

**Mục tiêu trọng tâm Tuần 4:** *Mở khóa duy nhất một lần tập kiểm thử độc lập **`test.csv` ($N = 748$, chưa từng sử dụng trong suốt quá trình huấn luyện và tối ưu ở Tuần 2–3)** để kiểm định độ tin cậy thống kê y sinh, tính tương đồng đo lường và giá trị ứng dụng lâm sàng giữa mô hình học sâu và chẩn đoán của bác sĩ.*

### 6.1. Lộ trình công việc & Phương pháp thống kê y sinh

| Giai đoạn | Hạng mục triển khai | Chi tiết kỹ thuật & Phương pháp thống kê | Đầu ra dự kiến |
| :---: | :--- | :--- | :--- |
| **Bước 1** | **Suy luận độc lập trên Tập Test ($N = 748$)** | Đánh giá `test.csv` (384×384 CLAHE + Letterbox) cho mô hình đơn tốt nhất (`ConvNeXt-Tiny`), các thành viên đơn lẻ, `Ensemble (Equal 5-Arch)` và `Ensemble (Weighted Opt)` sử dụng nguyên trọng số đóng băng từ Tuần 3 ([`ensemble_week3_config.json`](file:///C:/HUST/PPTK/outputs/checkpoints/ensemble_week3_config.json)). | `outputs/logs/test_preds_*.csv`, `table6_week4_test_benchmark.{csv,md,tex}` |
| **Bước 2** | **Phân tích tương đồng Bland-Altman** | Tính **Mean Bias** ($\bar{d} = \text{AI} - \text{GT}$), độ lệch chuẩn hiệu số ($SD_d$), **Giới hạn tương đồng 95% (95% LoA: $\bar{d} \pm 1.96\,SD_d$)** kèm khoảng tin cậy 95% CI cho hai biên LoA, và kiểm định **Proportional Bias**. | `table7_week4_biostats_reliability.{csv,md,tex}`, **Hình 10** (`fig10_week4_bland_altman.png`) |
| **Bước 3** | **Hệ số tương quan nội lớp (ICC) & Bootstrap 95% CI** | Tính **ICC(2,1)** (Two-way random effects, absolute agreement, single rater) và **ICC(3,1)** kèm khoảng tin cậy **95% CI** bằng **Bootstrap 2.000 mẫu lặp** cho toàn bộ các chỉ số (MAE, RMSE, $R^2$, $r$, ICC, $\le 5^\circ$) trên tập Test và từng phân nhóm. | **Bảng 7** (`ICC(2,1)` & 95% CI), Bootstrap logs |
| **Bước 4** | **Hồi quy Passing-Bablok / Deming & Đường cong CED** | Kiểm định phương pháp đo tương đương (độ dốc $a$ so với $1.0$, hệ số chặn $b$ so với $0.0$) để xác nhận không có sai lệch tỷ lệ hay hằng số. Vẽ đường cong tích lũy sai số (**CED Curve**) từ $1^\circ$ đến $10^\circ$. | **Hình 11** (`fig11_week4_passing_bablok_ced.png`) |
| **Bước 5** | **Kiểm định sai biệt phân nhóm & Ca sai số lớn** | Thực hiện kiểm định phi tham số **Kruskal-Wallis H** (4 hình thái độ cong) và **Mann-Whitney U** (`Symptomatic` vs `Asymptomatic`, giới tính) cùng phân tích trực quan các ca sai số cao nhất trên tập Test. | **Hình 12** (`fig12_week4_test_subgroups_outliers.png`), [`BAO_CAO_CHI_TIET_TUAN_4.md`] |

### 6.2. Chỉ tiêu nghiệm thu Tuần 4
1. **Bảo toàn tính độc lập:** Khớp đúng $N = 748$ ca của `test.csv`, tuyệt đối không tinh chỉnh lại trọng số hay siêu tham số sau khi xem kết quả Test.
2. **Đạt chuẩn tin cậy lâm sàng & thống kê:** `ICC(2,1) >= 0.90` (mục tiêu $\approx 0.94 - 0.96$), Bland-Altman `|Bias| < 0.50°`, tỷ lệ `≤ 5°` duy trì `≥ 85%`, xuất đầy đủ Bảng 6–7 (`.csv/.md/.tex`), Biểu đồ Hình 10–12 (DPI 300) và báo cáo tổng kết Tuần 4.
