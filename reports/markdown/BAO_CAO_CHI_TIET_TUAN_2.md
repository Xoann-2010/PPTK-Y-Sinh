# BÁO CÁO TIẾN ĐỘ CHI TIẾT TUẦN 2

**Đề tài:** Phân tích hồi quy học sâu trong ước lượng góc Cobb cột sống cổ: Đánh giá độ tin cậy thống kê và sai số đo lường trên bộ dữ liệu CSXA  
*(Deep Regression Analysis for Cervical Spine Cobb Angle Estimation: Statistical Reliability and Measurement Error Assessment on the CSXA Dataset)*  

**Thời gian thực hiện thực tế:** `2026-11-12 01:04:50` $\rightarrow$ `2026-11-12 01:36:31` (**Tổng thời gian: 31 phút 41 giây / 1.901,10 giây**)  
**Phần cứng thực thi:** NVIDIA GeForce RTX 4050 Laptop GPU (6GB VRAM) – PyTorch `2.11.0+cu128`  
**Trạng thái:** Hoàn thành 100% kế hoạch Tuần 2 (Baseline tốt nhất đạt **Val MAE = $2.81^\circ$**, vượt mục tiêu $\le 3.5^\circ - 4.5^\circ$)

---

## 1. TỔNG QUAN TIẾN ĐỘ & THỜI GIAN CHẠY THỰC TẾ

| Giai đoạn / Thử nghiệm | Thời điểm bắt đầu | Thời điểm kết thúc | Thời gian chạy thực | Trung bình / Epoch | Trạng thái |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Bước 1: Nạp cache 384×384 vào RAM (592.6 MB)** | `01:04:50` | `01:04:55` | **5.19s** | — | ✅ Hoàn tất |
| **Thử nghiệm 1: `ResNet-18 (MSE Loss)`** (14 epochs, Early Stop) | `01:04:55` | `01:10:20` | **05m 24s** (`324.01s`) | `23.14s` | ✅ Hoàn tất |
| **Thử nghiệm 2: `ResNet-18 (Smooth L1 Loss)`** (25 epochs) | `01:10:20` | `01:20:53` | **10m 33s** (`632.77s`) | `25.31s` | ✅ Hoàn tất |
| **Thử nghiệm 3: `ResNet-34 (Smooth L1 Loss)`** (25 epochs) | `01:20:53` | `01:36:29` | **15m 36s** (`935.63s`) | `37.43s` | ✅ Hoàn tất |
| **Bước 3: Xuất Bảng 2 & 3 biểu đồ DPI 300** | `01:36:29` | `01:36:31` | **2.03s** | — | ✅ Hoàn tất |
| **TỔNG THỜI GIAN TOÀN CHƯƠNG TRÌNH** | **`01:04:50`** | **`01:36:31`** | **`31m 41s` (`1901.10s`)** | — | **✅ Thành công** |

---

## 2. KỸ THUẬT TIỀN XỬ LÝ & KIẾN TRÚC BASELINE ĐÃ ÁP DỤNG

### 2.1. Tiền xử lý ảnh X-quang bảo toàn góc hình học (`src/dataset.py`)
Ảnh X-quang gốc trong CSXA có kích thước đa dạng (Chiều cao $674 - 1063\text{ px}$, Chiều rộng $378 - 1028\text{ px}$). Pipeline áp dụng 3 kỹ thuật bảo toàn giải phẫu:
1. **CLAHE (`clipLimit=2.0, tileGridSize=(8,8)`):** Tăng cường độ tương phản cục bộ nhằm làm sắc nét đường viền bản đáy của hai đốt sống $C_2$ và $C_7$.
2. **Letterbox Padding (`384 × 384`):** Phóng đại/thu nhỏ đồng tỷ lệ theo cạnh dài nhất rồi đệm viền đen đối xứng, **bảo toàn 100% góc hình học**. Toàn bộ 4.962 ảnh tiền xử lý được lưu đệm và nạp trực tiếp vào RAM (**488.1 MB** cho Train và **104.5 MB** cho Validation chỉ trong **2.26 giây**).
3. **Geometric-Safe Data Augmentation:** Xoay phẳng nhẹ $\pm 5^\circ$, co giãn đồng tỷ lệ $[0.94, 1.06]$, dịch chuyển $\pm 4\%$, biến thiên độ sáng/tương phản $\pm 12\%$ trên ảnh xám 1 kênh.

### 2.2. Thiết kế Huấn luyện (`src/train_baseline.py`)
* **Kiến trúc:** Backbone Pretrained ImageNet (`ResNet-18`, `ResNet-34`) nối với Regression Head (`Dropout(0.2) -> Linear(in, 128) -> ReLU -> Dropout(0.1) -> Linear(128, 1)`).
* **Tối ưu hóa:** `AdamW` (`lr = 3e-4`, `weight_decay = 1e-4`), `CosineAnnealingLR`, tăng tốc **Automatic Mixed Precision (AMP)** trên GPU RTX 4050, Early Stopping (`patience = 8`).

---

## 3. KẾT QUẢ THỰC NGHIỆM BASELINE TRÊN TẬP VALIDATION (N = 743)

### 3.1. Bảng 2 (Table 2): So sánh hiệu năng 3 mô hình Baseline

| Thử nghiệm | Backbone | Hàm mất mát | Best Epoch | Val MAE ($^\circ$) | Val RMSE ($^\circ$) | Median AE ($^\circ$) | $R^2$ | Pearson $r$ | $\le 3^\circ$ (%) | $\le 5^\circ$ (%) | Thời gian thực |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `resnet18_mse` | ResNet-18 | MSE | 6 | $3.0948$ | $3.9814$ | $2.5944$ | $0.9006$ | $0.9490$ | $56.66\%$ | $81.43\%$ | `324.01s` (`5m 24s`) |
| `resnet18_smooth_l1` | ResNet-18 | Smooth L1 | 17 | $2.8872$ | $3.6557$ | $2.5056$ | $0.9162$ | $0.9572$ | $59.22\%$ | $83.31\%$ | `632.77s` (`10m 33s`) |
| **`resnet34_smooth_l1`** | **ResNet-34** | **Smooth L1** | **25** | **$2.8113$** | **$3.6162$** | **$2.2238$** | **$0.9180$** | **$0.9591$** | **$62.18\%$** | **$83.85\%$** | **`935.63s` (`15m 36s`)** |

### 3.2. Phân tích sai số chi tiết trên 4 nhóm độ cong (`ResNet-34 Smooth L1`)

| Phân loại độ cong | Số mẫu Val ($N$) | MAE ($^\circ$) | Độ lệch chuẩn sai số | Median AE ($^\circ$) | Max Error ($^\circ$) | Tỷ lệ đạt chuẩn $\le 5^\circ$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Straight (Cổ thẳng)** | 257 | **$2.64^\circ$** | $2.16^\circ$ | $2.19^\circ$ | $12.02^\circ$ | $84.05\%$ |
| **Lordosis (Ưỡn cổ)** | 264 | $2.85^\circ$ | $2.35^\circ$ | **$2.18^\circ$** | $11.86^\circ$ | $82.95\%$ |
| **S-shaped (Cong chữ S)** | 147 | $2.87^\circ$ | $2.29^\circ$ | $2.36^\circ$ | $13.25^\circ$ | **$85.03\%$** |
| **Kyphosis (Gù cổ)** | 75 | $3.14^\circ$ | $2.35^\circ$ | $2.42^\circ$ | **$10.15^\circ$** | $84.00\%$ |

> **Nhận xét chuyên môn then chốt:**
> 1. **Smooth L1 vượt trội rõ rệt so với MSE:** Cùng sử dụng backbone `ResNet-18`, hàm **MSE** nhanh chóng dừng sớm tại Epoch 14 (tốt nhất ở Epoch 6 với MAE = $3.09^\circ$) do nhạy cảm với các góc ngoại lai, trong khi **Smooth L1 ($\beta = 2.0^\circ$)** duy trì hội tụ ổn định đến Epoch 17 và giảm MAE xuống **$2.89^\circ$** (tăng tỷ lệ đạt chuẩn $\le 5^\circ$ từ **81.43%** lên **83.31%**).
> 2. **`ResNet-34 (Smooth L1)` đạt hiệu năng Baseline xuất sắc:** Đạt **MAE = $2.8113^\circ$**, **Median AE = $2.2238^\circ$**, **$R^2 = 0.9180$**, **Pearson $r = 0.9591$**, với **83.85%** ca dự đoán nằm trong ngưỡng dung sai lâm sàng $\pm 5^\circ$.
> 3. **Độ ổn định đồng đều trên mọi phân nhóm:** Tỷ lệ dự đoán $\le 5^\circ$ duy trì rất ổn định ở mức **$82.95\% - 85.03\%$** trên cả 4 hình thái giải phẫu (kể cả nhóm hiếm Gù cổ đạt **84.00%** và Cong chữ S đạt **85.03%**).

### 3.3. Biểu đồ Kết quả Tuần 2 (DPI 300)

* **Hình 4:** [`fig4_week2_preprocessing_samples.png`](file:///C:/HUST/PPTK/outputs/figures/fig4_week2_preprocessing_samples.png)  
  ![Minh họa tiền xử lý X-quang](./outputs/figures/fig4_week2_preprocessing_samples.png)

* **Hình 5:** [`fig5_week2_training_curves.png`](file:///C:/HUST/PPTK/outputs/figures/fig5_week2_training_curves.png)  
  ![Đường cong huấn luyện Baseline](./outputs/figures/fig5_week2_training_curves.png)

* **Hình 6:** [`fig6_week2_val_scatter.png`](file:///C:/HUST/PPTK/outputs/figures/fig6_week2_val_scatter.png)  
  ![Biểu đồ tương quan dự đoán và thực tế](./outputs/figures/fig6_week2_val_scatter.png)

---

## 4. KẾ HOẠCH HÀNH ĐỘNG CHI TIẾT TUẦN 3

**Mục tiêu Tuần 3:** *Tối ưu hóa mô hình hồi quy với các kiến trúc hiện đại (Modern Backbones) và tinh chỉnh hàm mất mát / cơ chế chú ý để đẩy Validation MAE xuống dưới ngưỡng $2.50^\circ$.*

1. **Nâng cấp Kiến trúc mạng (Modern Backbones Benchmarking):**
   * Huấn luyện và đối chuẩn **ResNet-50**, **EfficientNetV2-S**, và **ConvNeXt-Tiny**.
2. **Nghiên cứu cắt lớp Hàm mất mát (Ablation Study on Loss Functions):**
   * Đối chuẩn giữa **MSE**, **L1 Loss**, **Smooth L1 Loss**, và **Wing Loss** (tăng trọng số gradient cho sai số nhỏ–trung bình).
3. **Tổ hợp mô hình (Ensemble) & Sàng lọc trước Tuần 4:**
   * Chọn mô hình tốt nhất đưa sang đánh giá Thống kê Y sinh chuyên sâu (Bland-Altman, ICC, Passing-Bablok) ở Tuần 4 trên tập Test độc lập ($N = 748$).
