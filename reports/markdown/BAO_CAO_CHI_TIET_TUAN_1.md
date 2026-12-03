# BÁO CÁO TIẾN ĐỘ CHI TIẾT TUẦN 1

**Đề tài:** Phân tích hồi quy học sâu trong ước lượng góc Cobb cột sống cổ: Đánh giá độ tin cậy thống kê và sai số đo lường trên bộ dữ liệu CSXA  
*(Deep Regression Analysis for Cervical Spine Cobb Angle Estimation: Statistical Reliability and Measurement Error Assessment on the CSXA Dataset)*  

**Thời gian thực hiện:** Tuần 1 / Lộ trình 8 tuần  
**Thư mục làm việc:** `C:\HUST\PPTK\`  
**Trạng thái:** Hoàn thành 100% mục tiêu Tuần 1 (Dữ liệu lâm sàng thực tế)

---

## 1. TỔNG QUAN TIẾN ĐỘ & MỨC ĐỘ HOÀN THÀNH

Trong Tuần 1, toàn bộ quy trình chuẩn bị dữ liệu y sinh và thống kê mô tả (Exploratory Data Analysis - EDA) đã được triển khai trên **dữ liệu lâm sàng thực tế** của bộ dữ liệu **CSXA** (*Cervical Spine X-ray Atlas*, công bố trên *Nature Scientific Data*, 2024).

### 1.1. Bảng theo dõi hoàn thành công việc Tuần 1

| STT | Hạng mục công việc | Trạng thái | Tệp tin / Sản phẩm đầu ra | Ghi chú kỹ thuật |
| :---: | :--- | :---: | :--- | :--- |
| **1** | Thiết lập cấu trúc dự án chuẩn | ✅ Hoàn thành | `C:\HUST\PPTK\` (`data/`, `src/`, `outputs/`) | Tách biệt rõ dữ liệu thô, xử lý, mã nguồn và xuất bản |
| **2** | Trích xuất & giải mã dữ liệu CSXA gốc | ✅ Hoàn thành | `src/parse_real_csxa.py`, `data/raw/csxa_metadata.csv` | Khớp thành công **4.962 ca** từ `datasets.xlsx` & `datasets-PNG` |
| **3** | Kiểm định tính toàn vẹn dữ liệu | ✅ Hoàn thành | `src/validate_data.py` | 0 giá trị NaN, 100% ID duy nhất, hợp lệ giải phẫu |
| **4** | Phân chia phân tầng (70 / 15 / 15) | ✅ Hoàn thành | `src/split_dataset.py`, `data/processed/*.csv` | Train (3.471), Val (743), Test (748) — chống rò rỉ |
| **5** | Thống kê mô tả & Tạo Bảng 1 chuẩn quốc tế | ✅ Hoàn thành | `outputs/tables/table1_demographics.{csv,md,tex}` | Kiểm định ANOVA & $\chi^2$ toàn bộ $p > 0.05$ |
| **6** | Xuất biểu đồ xuất bản (DPI 300) | ✅ Hoàn thành | `outputs/figures/fig1..3_*.png` | 3 biểu đồ KDE, Regression, Stratified Balance |

### 1.2. Tài nguyên dữ liệu & học thuật hiện có trong dự án

* **Dữ liệu bảng lâm sàng:** [`datasets.xlsx`](file:///C:/HUST/PPTK/datasets.xlsx) (5.000 dòng hồ sơ, 126 cột thông số hình thái và lâm sàng).
* **Kho ảnh X-quang:** [`datasets-PNG/datasets-PNG/`](file:///C:/HUST/PPTK/datasets-PNG/datasets-PNG) (4.963 ảnh chụp X-quang cột sống cổ góc nghiêng định dạng `.png`).
* **Kho nhãn mốc giải phẫu:** [`datasets-JSON/datasets-JSON/`](file:///C:/HUST/PPTK/datasets-JSON/datasets-JSON) (4.963 file `.json`, mỗi file chứa 23 điểm/đa giác mốc giải phẫu như `C2 bottom left/right`, `C7 bottom left/right`, tọa độ các đốt `C3–C6`).
* **Kho tài liệu tham khảo:** [`Tài liệu tham khảo/`](file:///C:/HUST/PPTK/Tài liệu tham khảo) (gồm hơn 30 bài báo khoa học chuyên ngành về đo góc Cobb, phân đoạn đốt sống cổ và đánh giá độ tin cậy thống kê).

---

## 2. QUY TRÌNH KỸ THUẬT & XỬ LÝ DỮ LIỆU ĐÃ TRIỂN KHAI

Toàn bộ quy trình được tự động hóa thông qua script điều phối trung tâm [`run_week1.py`](file:///C:/HUST/PPTK/run_week1.py) với thời gian thực thi toàn trình là **5.68 giây**.

### 2.1. Giải mã & Làm sạch dữ liệu gốc (`src/parse_real_csxa.py`)
* **Giải mã cấu trúc Excel:** Đọc từ dòng tiêu đề thực của `datasets.xlsx`, trích xuất đúng các trường trọng tâm:
  * `Number` (cột 0): Mã định danh bệnh nhân ($1 \rightarrow 5000$).
  * `Gender` (cột 1): `0 = Male`, `1 = Female`.
  * `Age` (cột 2): Độ tuổi bệnh nhân.
  * `Disease classification` (cột 3): `1 = Cervical spondylosis (Symptomatic)`, `2 = Healthy (Asymptomatic)`.
  * `Curvature` (cột 4): `1 = Lordosis`, `2 = Straight`, `3 & 4 = S-shaped (Sigmoid1/Sigmoid2)`, `5 = Kyphosis`.
  * `C2-7Cobb` (cột 106): Giá trị góc Cobb $C_2-C_7$ (đơn vị: độ $^\circ$) đóng vai trò biến mục tiêu liên tục ($Y$).
* **Giải mã quy tắc đặt tên ảnh:** Tên file ảnh tuân theo quy chuẩn `<Order 4 số><Gender 1 số><Age 2 số>.png` (ví dụ `0001035.png`). Tuy nhiên, quá trình kiểm tra phát hiện 2 ca có tuổi trên tên file lệch 1 đơn vị so với bảng Excel (`0873166.png` có tuổi Excel là 65; `3556142.png` có tuổi Excel là 43). Thuật toán đã thực hiện **ánh xạ theo 4 chữ số đầu (`Order`)**, giúp khớp thành công toàn bộ ảnh hiện có mà không làm mất mẫu dữ liệu nào.
* **Tiêu chuẩn loại trừ minh bạch (Data Exclusion Log):**
  * Tổng hồ sơ trong `datasets.xlsx`: **5.000 ca**.
  * Loại trừ **37 ca** do không có ảnh X-quang `.png` đi kèm trong `datasets-PNG` (còn **4.963 ca**).
  * Loại trừ **1 ca (`P_0799` / `0799157.png`)** do thiếu nhãn phân loại bệnh lý (`Disease classification = NaN`).
  * **Tập dữ liệu sạch cuối cùng:** **4.962 ca hoàn chỉnh 100%**, lưu tại [`data/raw/csxa_metadata.csv`](file:///C:/HUST/PPTK/data/raw/csxa_metadata.csv).

### 2.2. Kiểm định tính toàn vẹn dữ liệu (`src/validate_data.py`)
Thực hiện kiểm tra tự động 4 tiêu chí chất lượng trước khi đưa vào phân chia:
1. **Kiểm tra dữ liệu khuyết thiếu:** `0` giá trị Null/NaN trên toàn bộ các cột bắt buộc.
2. **Kiểm tra tính duy nhất:** Toàn bộ `4.962` mã `patient_id` và tên file `image_file` là duy nhất, không trùng lặp.
3. **Kiểm tra miền giá trị sinh lý:**
   * Độ tuổi nằm trong khoảng hợp lý: $[18, 87]$ tuổi.
   * Góc Cobb $C_2-C_7$ nằm trong biên độ giải phẫu hợp lý: $[-42.02^\circ, +60.48^\circ]$.
4. **Kiểm tra danh mục nhãn:** Chỉ chứa 4 nhãn độ cong chuẩn: `['Kyphosis', 'Lordosis', 'S-shaped', 'Straight']`.

### 2.3. Chiến lược phân chia phân tầng 70 / 15 / 15 (`src/split_dataset.py`)
* Do nhóm bệnh nhân **Gù cổ (Kyphosis)** chỉ chiếm **10.2%** và **Cong chữ S (S-shaped)** chiếm **19.8%**, việc chia ngẫu nhiên thuần túy có nguy cơ gây mất cân bằng tỷ lệ ở tập kiểm thử.
* Đề tài áp dụng **Phân chia phân tầng (Stratified Splitting)** theo biến `curvature_type` kết hợp cố định hạt giống ngẫu nhiên (`seed=42`) và tách biệt tuyệt đối ở cấp độ bệnh nhân:
  * **Tập Huấn luyện (`train.csv`):** **3.471 ca** ($70.0\%$).
  * **Tập Kiểm định (`val.csv`):** **743 ca** ($15.0\%$).
  * **Tập Kiểm thử độc lập (`test.csv`):** **748 ca** ($15.0\%$).

---

## 3. KẾT QUẢ THỰC NGHIỆM & PHÂN TÍCH THỐNG KÊ Y SINH

### 3.1. Bảng 1 (Table 1): Đặc tính Nhân khẩu học & Hình thái học (N = 4.962)

Bảng 1 được sinh tự động từ [`src/eda_table1.py`](file:///C:/HUST/PPTK/src/eda_table1.py) với các phép kiểm định giả thuyết so sánh sự đồng nhất giữa 3 tập Train, Validation và Test:

| Đặc trưng quan sát (Characteristic) | Toàn bộ ($N=4.962$) | Train ($N=3.471$) | Validation ($N=743$) | Test ($N=748$) | $p\text{-value}$ |
| :--- | :--- | :--- | :--- | :--- | :---: |
| **Độ tuổi (năm), Mean ± SD** | $39.4 \pm 12.8$ | $39.2 \pm 12.7$ | $39.6 \pm 12.8$ | $40.3 \pm 13.3$ | **0.095** *(ANOVA)* |
| Độ tuổi, Median (IQR) [Min–Max] | 36 (30–46) [18–87] | 36 (30–46) [18–87] | 36 (30–46) [20–82] | 37 (30–49) [18–87] | — |
| **Nhóm tuổi, n (%)** | | | | | **0.378** *($\chi^2$)* |
| &emsp;$< 30$ tuổi | 1.399 (28.2%) | 997 (28.7%) | 205 (27.6%) | 197 (26.3%) | — |
| &emsp;$30 - 49$ tuổi | 2.596 (52.3%) | 1.817 (52.3%) | 394 (53.0%) | 385 (51.5%) | — |
| &emsp;$50 - 69$ tuổi | 873 (17.6%) | 597 (17.2%) | 126 (17.0%) | 150 (20.1%) | — |
| &emsp;$\ge 70$ tuổi | 94 (1.9%) | 60 (1.7%) | 18 (2.4%) | 16 (2.1%) | — |
| **Giới tính, n (%)** | | | | | **0.204** *($\chi^2$)* |
| &emsp;Nam (Male) | 1.761 (35.5%) | 1.248 (36.0%) | 269 (36.2%) | 244 (32.6%) | — |
| &emsp;Nữ (Female) | 3.201 (64.5%) | 2.223 (64.0%) | 474 (63.8%) | 504 (67.4%) | — |
| **Tình trạng bệnh lý, n (%)** | | | | | **0.299** *($\chi^2$)* |
| &emsp;Có triệu chứng (Symptomatic) | 4.781 (96.4%) | 3.335 (96.1%) | 721 (97.0%) | 725 (96.9%) | — |
| &emsp;Khỏe mạnh (Asymptomatic) | 181 (3.6%) | 136 (3.9%) | 22 (3.0%) | 23 (3.1%) | — |
| **Phân loại độ cong cổ, n (%)** | | | | | **1.000** *($\chi^2$)* |
| &emsp;Ưỡn sinh lý (Lordosis) | 1.760 (35.5%) | 1.232 (35.5%) | 264 (35.5%) | 264 (35.3%) | — |
| &emsp;Cổ thẳng (Straight) | 1.714 (34.5%) | 1.199 (34.5%) | 257 (34.6%) | 258 (34.5%) | — |
| &emsp;Gù cổ (Kyphosis) | 504 (10.2%) | 352 (10.1%) | 75 (10.1%) | 77 (10.3%) | — |
| &emsp;Cong chữ S (S-shaped) | 984 (19.8%) | 688 (19.8%) | 147 (19.8%) | 149 (19.9%) | — |
| **Góc Cobb $C_2-C_7$ ($^\circ$), Mean ± SD** | **9.02 ± 12.45** | **9.04 ± 12.46** | **9.03 ± 12.64** | **8.92 ± 12.24** | **0.971** *(ANOVA)* |
| Góc Cobb $C_2-C_7$ ($^\circ$), Median (IQR) | 8.83 (0.72–17.02) | 8.90 (0.71–16.91) | 8.55 (0.57–17.44) | 8.66 (1.07–16.94) | — |
| &emsp;Biên độ [Min – Max] | [-42.0° – 60.5°] | [-42.0° – 55.9°] | [-21.2° – 60.5°] | [-32.4° – 47.3°] | — |

> **Nhận định kiểm định giả thuyết:** Toàn bộ các giá trị $p\text{-value}$ đều lớn hơn ngưỡng ý nghĩa $0.05$ (trong đó phân loại độ cong $p = 1.000$, góc Cobb $p = 0.971$, tuổi $p = 0.095$, giới tính $p = 0.204$, bệnh lý $p = 0.299$). Kết quả khẳng định ba tập Train, Validation và Test **đồng nhất hoàn toàn về phân phối dịch tễ và hình thái học**, loại trừ sai lệch chọn mẫu (*selection bias*).

---

### 3.2. Các phát hiện Thống kê Y sinh Chuyên sâu (EDA Insights)

Ngoài Bảng 1, quá trình phân tích khám phá trên 4.962 ca chụp thực tế đã chỉ ra **4 quy luật y sinh quan trọng** làm cơ sở cho phần Bàn luận (*Discussion*) và thiết kế mô hình hồi quy:

1. **Phân tách rõ rệt góc Cobb theo 4 hình thái cột sống:**
   * **Lordosis ($N=1.760$):** Mean $= +20.40^\circ \pm 8.97^\circ$ (Median $19.54^\circ$, Range $[-6.89^\circ, +60.48^\circ]$).
   * **Straight ($N=1.714$):** Mean $= +2.55^\circ \pm 6.68^\circ$ (Median $2.60^\circ$, Range $[-19.83^\circ, +27.13^\circ]$).
   * **S-shaped ($N=984$):** Mean $= +9.02^\circ \pm 7.70^\circ$ (Median $9.78^\circ$, Range $[-21.04^\circ, +30.20^\circ]$).
   * **Kyphosis ($N=504$):** Mean $= -8.72^\circ \pm 8.28^\circ$ (Median $-8.54^\circ$, Range $[-42.02^\circ, +21.94^\circ]$).
   * *Ý nghĩa đối với mô hình AI:* Độ lệch chuẩn lớn ($6.68^\circ - 8.97^\circ$) và sự chồng lấn giá trị góc giữa nhóm *Straight* và *S-shaped* cho thấy việc chỉ phân loại 4 lớp không thể thay thế cho **hồi quy định lượng giá trị góc Cobb liên tục**.

2. **Sự khác biệt có ý nghĩa thống kê theo Giới tính ($p < 0.0001$):**
   * Nữ giới ($N=3.201$): Góc Cobb trung bình là **$8.03^\circ \pm 12.51^\circ$** (Median $7.67^\circ$).
   * Nam giới ($N=1.761$): Góc Cobb trung bình là **$10.81^\circ \pm 12.15^\circ$** (Median $10.67^\circ$).
   * Kiểm định Independent Samples $t$-test cho kết quả $t = 7.561, p < 0.0001$: Trong quần thể khảo sát, nữ giới có góc ưỡn cổ trung bình thấp hơn nam giới $2.78^\circ$ (xu hướng cổ thẳng cao hơn).

3. **Tương quan dương giữa Độ tuổi và Góc Cobb ($r = 0.1844, p = 3.35 \times 10^{-39}$):**
   * Nhóm $< 30$ tuổi ($N=1.399$): Mean $= 6.90^\circ \pm 12.32^\circ$
   * Nhóm $30 - 49$ tuổi ($N=2.596$): Mean $= 8.70^\circ \pm 12.35^\circ$
   * Nhóm $50 - 69$ tuổi ($N=873$): Mean $= 12.44^\circ \pm 11.87^\circ$
   * Nhóm $\ge 70$ tuổi ($N=94$): Mean $= 17.62^\circ \pm 12.42^\circ$
   * *Giải thích cơ sinh học:* Dữ liệu phản ánh chính xác thực trạng lâm sàng hiện đại — người trẻ tuổi ($<30$) đi khám thường bị mất đường cong sinh lý cổ ("Text Neck" do cúi nhìn màn hình) khiến góc Cobb thấp ($6.90^\circ$), trong khi người cao tuổi ($\ge 70$) thường xuất hiện hiện tượng tăng ưỡn cổ bù trừ ($17.62^\circ$) để giữ cân bằng nhìn ngang khi cột sống ngực bị gù theo tuổi tác.

4. **Sự khác biệt hình thái giữa nhóm Có triệu chứng và Khỏe mạnh:**
   * Góc Cobb trung bình giữa hai nhóm không khác biệt tuyến tính ($9.03^\circ$ vs $8.74^\circ$, $t = 0.304, p = 0.7614$) do hiệu ứng triệt tiêu giữa nhóm tăng ưỡn và nhóm gù. Tuy nhiên, tỷ lệ biến dạng phức tạp **Cong chữ S (S-shaped)** ở nhóm bệnh lý thoái hóa (`Symptomatic`) lên tới **20.2%**, cao gần gấp đôi so với nhóm khỏe mạnh (`Asymptomatic`: **11.0%**).

---

### 3.3. Biểu đồ Trực quan hóa Chuẩn Xuất bản (DPI 300)

* **Hình 1:** [`fig1_cobb_angle_distribution.png`](file:///C:/HUST/PPTK/outputs/figures/fig1_cobb_angle_distribution.png)  
  ![Phân phối Góc Cobb theo 4 loại độ cong](./outputs/figures/fig1_cobb_angle_distribution.png)

* **Hình 2:** [`fig2_age_vs_cobb_scatter.png`](file:///C:/HUST/PPTK/outputs/figures/fig2_age_vs_cobb_scatter.png)  
  ![Biến thiên Góc Cobb theo Độ tuổi](./outputs/figures/fig2_age_vs_cobb_scatter.png)

* **Hình 3:** [`fig3_split_balance.png`](file:///C:/HUST/PPTK/outputs/figures/fig3_split_balance.png)  
  ![Cân bằng phân tầng Train Val Test](./outputs/figures/fig3_split_balance.png)

---

## 4. CÁC VẤN ĐỀ KỸ THUẬT LƯU Ý & CÁCH XỬ LÝ

1. **Hiệu chỉnh ánh xạ nhãn bệnh lý trong mã nguồn:** Trong phiên bản đầu, code tạm mặc định giá trị `4` là khỏe mạnh; sau khi rà soát lại tiêu đề cột gốc của `datasets.xlsx` (`1. Cervical spondylosis; 2. Healthy`), script [`parse_real_csxa.py`](file:///C:/HUST/PPTK/src/parse_real_csxa.py) đã được cập nhật chính xác sang `disease_val == 2` cho nhóm khỏe mạnh (`181` ca - `3.6%`) và `1` cho nhóm bệnh lý (`4.781` ca - `96.4%`).
2. **Mất cân bằng nhóm phân loại & ngoại lai góc âm:** Tỷ lệ nhóm `Kyphosis` ($10.2\%$) thấp hơn nhóm `Lordosis` ($35.5\%$), đồng thời góc Cobb phân bố rộng từ $-42.0^\circ$ đến $+60.5^\circ$. Do đó trong giai đoạn huấn luyện Tuần 2–3, cần sử dụng hàm mất mát **Smooth L1 Loss (Huber Loss)** thay vì MSE thuần túy để tránh bị chi phối bởi các điểm ngoại lai cực đoan.
3. **Đa dạng kích thước ảnh X-quang:** Các ảnh X-quang có độ phân giải và tỷ lệ khung hình khác nhau (ví dụ `802 x 1014 px`). Khi đưa vào mạng nơ-ron, **không được resize bóp méo tỷ lệ (aspect ratio)** vì sẽ làm biến dạng góc hình học giữa $C_2$ và $C_7$; bắt buộc phải dùng kỹ thuật **Letterbox Padding (đệm viền đen giữ nguyên tỷ lệ góc)** trước khi chuẩn hóa về kích thước vuông (e.g., $384 \times 384$ hoặc $512 \times 512$).

---

## 5. KẾ HOẠCH HÀNH ĐỘNG CHI TIẾT TUẦN 2

**Mục tiêu tổng thể Tuần 2:** *Thiết lập Pipeline DataLoader PyTorch cho ảnh X-quang và Huấn luyện thành công các mô hình Hồi quy Baseline (ResNet-18 / ResNet-34) để xác lập mốc sai số cơ sở.*

| Giai đoạn | Nhiệm vụ cụ thể | Đầu ra & Tiêu chí nghiệm thu |
| :--- | :--- | :--- |
| **Ngày 1–2**<br>*(Môi trường & Dataset)* | • Kiểm tra và cấu hình môi trường PyTorch + CUDA (tương thích Python hoặc venv riêng nếu cần cho PyTorch GPU).<br>• Viết class `CSXADataset` đọc trực tiếp từ `train.csv`, `val.csv`, `test.csv` và thư mục ảnh `datasets-PNG`. | Load batch ảnh thành công, tốc độ đọc ổn định, kiểm tra trực quan ảnh sau tiền xử lý. |
| **Ngày 3**<br>*(Tiền xử lý X-quang)* | • Cài đặt **Aspect-Ratio Preserving Padding** (bảo toàn góc hình học tuyệt đối).<br>• Áp dụng thuật toán tăng cường tương phản cục bộ **CLAHE** làm rõ bờ xương đốt sống $C_2, C_7$.<br>• Thiết lập Augmentation an toàn: Xoay nhẹ $\pm 5^\circ$ (cân nhắc giữ nguyên góc hoặc không làm biến đổi góc C2-C7), đổi sáng/tương phản nhẹ. | Không làm sai lệch góc Cobb thực tế của nhãn Ground Truth. |
| **Ngày 4–5**<br>*(Huấn luyện Baseline)* | • Xây dựng mô hình Baseline **ResNet-18** và **ResNet-34** (Pretrained ImageNet, Regression Head xuất 1 giá trị góc liên tục).<br>• Cài đặt training pipeline: Optimizer `AdamW`, Scheduler `CosineAnnealingLR`, Early Stopping theo Validation MAE.<br>• Thử nghiệm hàm loss cơ bản: **MSE Loss** và **Smooth L1 Loss**. | Lưu thành công file weights tốt nhất (`best_resnet18.pth`, `best_resnet34.pth`) và biểu đồ Training/Validation Loss curve. |
| **Ngày 6–7**<br>*(Đánh giá & Đối chuẩn)* | • Đánh giá định lượng sơ bộ trên tập Validation: Tính **MAE**, **RMSE**, **$R^2$**, và hệ số tương quan Pearson $r$.<br>• So sánh tốc độ hội tụ giữa MSE và Smooth L1 Loss.<br>• Tổng hợp báo cáo tiến độ Tuần 2. | Kỳ vọng Baseline đạt ngưỡng **Validation MAE $\le 3.5^\circ - 4.5^\circ$**, sẵn sàng để nâng cấp sang ConvNeXt/EfficientNetV2 ở Tuần 3. |
