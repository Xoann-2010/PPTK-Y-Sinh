# BÁO CÁO ĐẦY ĐỦ TOÀN KHÓA (TUẦN 8–15)
# Phân tích hồi quy học sâu, đánh giá độ đồng thuận thống kê trong ước lượng góc Cobb C2–C7 và phân loại hình thái cột sống cổ trên bộ dữ liệu CSXA

**Học phần:** Phương pháp thống kê dữ liệu y sinh — Đại học Bách khoa Hà Nội (HUST)  
**Sinh viên thực hiện:** Phạm Tuấn Dũng (MSSV 202414489) · Bài tập lớn cá nhân, Tuần 8–15 · Đóng góp 100%  
**Giảng viên hướng dẫn:** TS. Trần Anh Vũ  
**Môi trường thực nghiệm:** Python 3.14 · PyTorch `2.11.0+cu128` · GPU NVIDIA GeForce RTX 4050 Laptop (`6 GB VRAM`)  
**Kho mã nguồn & tài liệu:** [Xoann-2010/PPTK-Y-Sinh](https://github.com/Xoann-2010/PPTK-Y-Sinh) · [`C:/HUST/PPTK`](file:///C:/HUST/PPTK)

---

## TÓM TẮT TỔNG QUAN

Đề tài nghiên cứu bài toán **tự động ước lượng liên tục góc Cobb C2–C7**, **định vị 23 mốc giải phẫu**, **chẩn đoán 4 lớp hình thái cột sống cổ** và **định lượng độ bất định cá thể hóa** trên bộ ảnh X-quang cột sống cổ **CSXA** (*N* = 4.962 ảnh sau sàng lọc sạch: **Tập huấn luyện `3.471`** · **Tập thẩm định `743`** · **Tập kiểm thử nội bộ `748`**).

Trên cùng `748` phim kiểm thử nội bộ, mô hình thác Tuần 14–15 và đường cơ sở toàn ảnh `ResNet-18 MSE` Tuần 9 cho các kết quả sau:
- **Độ giảm sai số ghép cặp (`ΔMAE`):** **`0,957°`** (`KTC 95% Bootstrap B = 2.000, seed 42: [0,796°; 1,116°]`), tương đương giảm tương đối **`−31,1%`** từ **`3,075°`** xuống **`2,118°` `[1,975°; 2,265°]`** (`Wilcoxon p < 0,0001`).
- **Tỷ lệ đạt ngưỡng sai số `≤ 5°` do đồ án lựa chọn:** Tăng từ **`606/748 (81,02%)`** lên **`699/748 (93,45%)`** (`KTC 95%: [91,71%; 95,19%]`). Trên bảng `2×2` ghép cặp, có **`112` phim** chuyển từ vượt ngưỡng sang đạt và **`19` phim** theo chiều ngược lại, tăng ròng **`+93/748 = +12,43 điểm %`** (`kiểm định McNemar hai phía chính xác: p = 3,11 × 10⁻¹⁷`).
- **Độ tin cậy & đồng thuận đo lường:** `ICC(2,1)` tăng từ `0,9472` lên **`0,9712 [0,9669; 0,9750]`**, hệ số đồng thuận `Lin CCC = 0,9712`, độ chệch trung bình Bland–Altman `= −0,119°` (`95% LoA: [−5,84°; +5,60°]`, thu hẹp `3,92°` so với `[−7,95°; +7,41°]` của `ResNet-18 MSE`), và kiểm định xu hướng Bland–Altman **chưa phát hiện sai lệch tỷ lệ** (`p = 0,1809`).
- **Các năng lực mở rộng:** Định vị 23 mốc xương bằng `Dual-ZoomFPN` đạt **`MRE = 1,158 px`** (`MedRE = 0,902 px`, `SDR ≤ 2 px = 92,15%`; tổ hợp tọa độ thác đạt `MRE = 1,160 px`, `SDR ≤ 2 px = 92,16%`); chẩn đoán 4 lớp hình thái đạt **độ chính xác `83,02%` (`621/748`)** (`AUC vĩ mô = 96,13%`, `F1 Cong chữ S = 62,27%`); khoảng dự đoán `CQR-Mondrian 95%` đạt độ phủ thực nghiệm **`96,52%` (`722/748`)** (`Gù cổ = 90,91%`, `70/77`); bền vững qua **`1` ảnh gốc và `9` biến đổi mô phỏng (`10` điều kiện)**; phân tích `SHAP` và thực nghiệm loại bỏ biến (gồm cả thử nghiệm bổ sung **`8` biến `G1 + G6` đạt `83,29%`, `F1 chữ S = 63,80%`**).

---

## CHƯƠNG 1. ĐẶT VẤN ĐỀ, TỔNG QUAN TÀI LIỆU THAM KHẢO & LÝ DO CHỌN CÁCH TIẾP CẬN

### 1.1. Bối cảnh lâm sàng & Bài toán đo góc Cobb C2–C7
Góc Cobb C2–C7 đo chênh lệch độ nghiêng giữa hai bờ dưới C2 và C7. Hai đoạn cong ngược chiều có thể bù trừ, khiến cổ thẳng và đường cong chữ S có góc tổng thể gần nhau. Vì thế, ngoài sai số đo góc, nghiên cứu đánh giá khả năng phân biệt bốn hình thái. Ngoài ra, bóng vai có thể che bờ dưới C7, làm khó việc định vị mốc (*Zhang et al., Spine, 2019*: trong `57` phim X-quang của mẫu Zhang, chỉ `29/57 = 50,9%` nhìn rõ hoàn toàn bờ dưới C7 và `28/57 = 49,1%` không nhìn rõ hoàn toàn). Ngưỡng **`5°`** trong đồ án là **tiêu chí so sánh nội bộ**; trong nghiên cứu độ lặp lại cùng một người đo, *Marques et al. (Asian Spine Journal, 2020)* báo cáo mức thay đổi nhỏ nhất có thể phát hiện (`MDC`) là **`5,0°` khi gộp nhiều loại góc Cobb** và **`6,2°` riêng cho C2–C7**.

### 1.2. Tổng hợp 7 công trình cột trụ dẫn dắt thiết kế đề tài
Thư mục [`docs/Tài liệu tham khảo/`](file:///C:/HUST/PPTK/docs/T%C3%A0i%20li%E1%BB%87u%20tham%20kh%E1%BA%A3o) lưu trữ `33` tệp PDF (gồm các bài báo nghiên cứu, bài tổng quan và một số tài liệu phụ lục của tạp chí). Trong đó có **7 công trình cột trụ** định hình trực tiếp thiết kế đề tài của em:

| Công trình cốt lõi | Đã làm được gì | Khoảng trống còn thiếu → Đề tài phát triển tiếp |
|:---|:---|:---|
| **1. Ran et al. (*Nature Scientific Data*, 2024)** | Công bố bộ dữ liệu mở **CSXA** (`4.963` ảnh X-quang + tệp tọa độ JSON `23` mốc + `118` thông số lâm sàng + nhãn hình thái). | Mới cung cấp dữ liệu và công thức hình học cơ bản từ mốc gán tay; chưa xây dựng bộ đối chuẩn học sâu hoàn chỉnh, chưa đánh giá thống kê độ tin cậy y sinh hay phát hiện mốc tự động trên ảnh X-quang. |
| **2. Marques et al. (*Asian Spine J.*, 2020)** | Nghiên cứu độ lặp lại phép đo của cùng một người đo: báo cáo `MDC = 5,0°` khi gộp nhiều loại góc Cobb và `6,2°` riêng cho C2–C7. | Độ lặp lại của phép đo và sai số dự đoán của mô hình AI là hai khái niệm khác nhau. Đồ án dùng `5°` làm ngưỡng so sánh nội bộ, không xem là tiêu chuẩn thay thế bác sĩ. |
| **3. Fujimori et al. (*Sci. Rep.*, 2022)** | Huấn luyện CNN định vị 4 mốc C2/C7 trên `4.546` ảnh của `1.674` bệnh nhân (kiểm định chéo 5 phần): `MAE = 3,3°`, `MedAE = 2,2°`. | Dữ liệu không công khai; chỉ lấy 4 mốc C2/C7 (bỏ qua chuỗi C3–C6 nên không phát hiện được cột sống cong chữ S); thiếu phân tích **Bland–Altman**, **Passing–Bablok** và khoảng dự đoán cá thể hóa. |
| **4. Yeh et al. (*Sci. Rep.*, 2021) & Zhang et al. (2024)** | Đề xuất mạng **2 giai đoạn từ thô đến tinh + lớp DSNT** định vị 45 mốc toàn cột sống (*Yeh 2021*) và `CoordConv` + nội suy chuỗi đốt sống (*Zhang 2024*). | Chưa tích hợp khoanh vùng phóng đại từ ảnh gốc độ phân giải cao riêng cho cột sống cổ hẹp (`C2–C7`) và chưa kèm đầu phân loại hình thái + khoảng dự đoán bảo chứng độ phủ (Conformal). |
| **5. Zhu et al. (*Spine Deformity*, phân tích gộp 2025)** | Tổng hợp `17` nghiên cứu học sâu đo góc Cobb (bối cảnh chủ yếu vẹo cột sống): **`CMAE gộp = 2,99°`** (`[2,61°; 3,38°]`, **`I² = 94%`**). | `CMAE` (sai số góc tròn) khác `MAE` có dấu của `C2–C7`, độ không đồng nhất giữa các nghiên cứu rất cao; bài báo cảnh báo nhiều nghiên cứu AI thiếu kiểm định thống kê chuẩn. |
| **6. Radimský et al. (*CDBME*, 2026)** | Áp dụng `2D U-Net` đa lớp (MONAI `512×512`) trên Atlas `4.963` phim, đạt **`C2–C7 Cobb MAE = 2,447°`** (`ĐLC = 3,554°`). | Chưa xác nhận tập kiểm thử trùng khớp với đồ án; chưa làm phân loại 4 hình thái, khoảng dự đoán Conformal, kiểm thử chịu biến đổi ảnh hay phân tích `SHAP`. |
| **7. Zhang et al. (*Spine*, 2019) & Li et al. (*Clin. Orthop. Surg.*, 2025)** | Trên `57` phim X-quang của mẫu Zhang, bản đáy C7 chỉ rõ hoàn toàn ở `29/57` (`50,9%`, còn `28/57 = 49,1%` không rõ hoàn toàn), đề xuất dùng góc thay thế `C2–C6` (`R² = 0,696`). | Chưa kiểm định trực tiếp hiệu năng **AI dự đoán `C2–C6` thay thế so với `C2–C7` đầy đủ** trên tập dữ liệu lớn chia tầng theo độ rõ tương đối của C7. |

### 1.3. Lý do chọn chiến lược tiến hóa 8 tuần (Tuần 8–15)
Em đi theo quy trình thực chứng: mỗi bước nâng cấp đều xuất phát từ bằng chứng lỗi của bước trước:
1. **Tuần 8–11 (Khảo sát & Hồi quy Toàn ảnh):** Thiết lập tập dữ liệu sạch, kiểm định 4 hàm mất mát trên `ResNet-18` và 5 mạng khung xương (`ResNet-18/34/50`, `EfficientNetV2-S`, `ConvNeXt-Tiny`). Tổ hợp 5 kiến trúc (`TTA-3`) đạt `MAE = 2,595°`. Tuy nhiên kiểm định **Bland–Altman** phát hiện sai lệch tỷ lệ (`hệ số góc = −0,0588, p < 0,0001`): các góc lớn về độ tuyệt đối thường bị dự đoán gần trung bình hơn.
2. **Tuần 12 (Giải thích trực quan & Kiểm tra ca ngoại lai):** Trên `748` phim kiểm thử, điểm cực đại của `LayerCAM` trên `ConvNeXt-Tiny` nằm trong vùng `C2–C7` ở **`99,60%`** số phim (`49,47%` tổng cường độ bản đồ); tuy nhiên vẫn chưa loại trừ được ảnh hưởng của nền ảnh. Hiệu chỉnh hậu kỳ tuyến tính (`Passing–Bablok`) chỉnh được độ dốc trung bình nhưng không khắc phục được lỗi xác định sai bờ xương từng ca.
3. **Tuần 13 (`AnatFPN` + `DSNT 96×96` + `LDS`):** Chuyển từ đoán thẳng 1 con số sang định vị **23 mốc xương** bằng bản đồ nhiệt khả vi `DSNT` trên lưới `96×96`, tính góc từ hai bờ dưới `α₂ − α₇` cộng phần dư nhỏ và `LDS` tăng trọng số cho góc ít gặp. Cặp `Dual-AnatFPN` đạt `2,318°`, tổ hợp lai đạt **`2,310°`** (`90,78% ≤ 5°`), chưa phát hiện sai lệch tỷ lệ (`p = 0,1975`).
4. **Tuần 14 (Mô hình thác Phóng đại từ ảnh gốc — `Dual-ZoomFPN 192×192` & `CQR-Mondrian`):** Trên ảnh `384×384` toàn khung, cột sống `C2–C7` chỉ rộng trung bình **`49,4 px`**. Em dùng dự đoán Giai đoạn 1 cắt vuông vùng cổ từ **ảnh gốc** + `CLAHE` cục bộ + `CoordConv` + bản đồ nhiệt `192×192` (bước trượt `2 px`) + ràng buộc `11` cặp bản đáy → `Dual-ZoomFPN` đạt **`2,119°` (`93,18% ≤ 5°`)**, tổ hợp thác cuối đạt **`2,118°` (`93,45% ≤ 5°`)**; `MRE` mốc giảm xuống **`1,158 px`**; độ phủ `CQR-Mondrian 95%` đạt **`96,52%`** (`Gù cổ = 90,91%`).
5. **Tuần 15 (Xếp chồng cơ sinh học, Kiểm thử biến đổi, `SHAP` & Loại biến):** Kết hợp `26` đặc trưng hình học với xác suất ảnh qua 5 phần của tập thẩm định đạt **`83,02%`** (`621/748`); đối chiếu 14 phân nhóm, thử 10 điều kiện ảnh (`1` gốc + `9` biến đổi), tính `SHAP` và huấn luyện lại khi bỏ từng nhóm biến (bao gồm cấu hình 8 biến `G1 + G6`).

---

## CHƯƠNG 2. NGUỒN DỮ LIỆU & CẤU TRÚC DỮ LIỆU CSXA

### 2.1. Nguồn gốc & Giấy phép
- **Nguồn chính thức:** Bộ dữ liệu **CSXA (*Cervical Spine X-ray Atlas*)** do nhóm tác giả *Yu Ran, Jiang Chen, Dongran Han et al.* công bố trên tạp chí ***Nature Scientific Data* (2024, tập 11, bài 625, DOI: `10.1038/s41597-024-03383-0`)**. Nơi thu thập ảnh là **Bệnh viện Dongzhimen (Đông Trực Môn), Bắc Kinh**.

### 2.2. Cấu trúc kỹ thuật chi tiết của kho dữ liệu cục bộ (`C:/HUST/PPTK`)
Bộ dữ liệu thô gồm 3 thành phần đồng bộ tại [`data/archives/datasets.xlsx`](file:///C:/HUST/PPTK/data/archives/datasets.xlsx), [`datasets-PNG/`](file:///C:/HUST/PPTK/datasets-PNG/datasets-PNG), và [`datasets-JSON/`](file:///C:/HUST/PPTK/datasets-JSON/datasets-JSON):

1. **Bảng lâm sàng ([`datasets.xlsx`](file:///C:/HUST/PPTK/data/archives/datasets.xlsx)):**
   - Gồm **126 cột** và **5.000 dòng** sau 2 hàng tiêu đề, trong đó có **`37` dòng trống** (hàng `1959–1995`) và **`4.963` hồ sơ** có dữ liệu.
   - Quy ước đặt tên tệp ảnh `<Số thứ tự 4 chữ số><Giới tính 1 chữ số><Tuổi 2 chữ số>.png` (ví dụ `0001035.png`). Khi kiểm tra tính nhất quán (`src/parse_real_csxa.py`), phát hiện 2 ca có tuổi trên tên tệp lệch 1 đơn vị so với bảng Excel (`0873166.png` so với `65`; `3556142.png` so với `43`), nên mã đọc ánh xạ theo **4 chữ số đầu** làm khóa định danh `patient_id = P_XXXX`.
   - Các trường trích xuất chính: `Number` (cột 0), `Gender` (`0=Nam, 1=Nữ`, cột 1), `Age` (Tuổi, cột 2), `Disease classification` (`1=Có triệu chứng thoái hóa cổ [Symptomatic], 2=Khỏe mạnh không triệu chứng [Healthy]`, cột 3), `Curvature` (`1=Ưỡn cổ [Lordosis], 2=Thẳng cổ [Straight], 3 & 4=Cong chữ S [Sigmoid1/Sigmoid2], 5=Gù cổ [Kyphosis]`, cột 4), và biến mục tiêu liên tục **`C2-7Cobb`** (cột 106, đơn vị độ `°`).
   - **Quy ước dấu góc Cobb:** Giá trị **dương (`> 0°`)** là ưỡn cổ; giá trị **âm (`< 0°`)** là gù cổ. Khi tra theo tên bốn mốc bờ dưới C2 và C7 trên cả `4.962` ca, công thức `Cobb C2–C7 = α₂ − α₇` khớp với Excel gốc tới sai số máy (`6,4 × 10⁻¹⁴°`); chênh lệch tối đa **`0,005°`** xuất hiện khi so với bảng CSV đã làm tròn tới hai chữ số thập phân.
2. **Kho ảnh X-quang cổ nghiêng (`datasets-PNG`):** **`4.963` tệp đuôi `.png`**, thực tế gồm **`4.959` ảnh PNG (RGBA)** và **`4` ảnh JPEG (RGB)**. Chiều rộng từ `378` đến `1.028 px`, chiều cao từ `674` đến `1.063 px`; kích thước trung bình **`571 × 739 px`** theo thứ tự **rộng × cao** (`570,76 × 738,72 px`). Khi đưa vào mô hình, ảnh được chuyển về mức xám.
3. **Kho nhãn giải phẫu (`datasets-JSON`):** **`4.963` tệp `.json`**, mỗi tệp gắn **`23` điểm mốc giải phẫu** từ C2 đến C7. Vì thứ tự lưu mốc trong JSON có thể khác nhau giữa các tệp, mã đọc tra theo **tên mốc** để sắp về quy ước chuẩn `0..22`:
   - Mốc `0, 1`: hai góc bờ dưới thân đốt **C2** (`C2 bottom left/right`, tạo góc `α₂`); mốc `4`: trọng tâm thân đốt C2 (**`C2 centroid`**).
   - Mốc `5..20`: 4 góc thân đốt của các đốt giữa **C3 (`5–8`), C4 (`9–12`), C5 (`13–16`), C6 (`17–20`)**.
   - Mốc `21, 22`: 2 góc trên thân đốt **C7**; mốc `2, 3`: 2 góc dưới thân đốt **C7** (`C7 bottom left/right`, tạo góc `α₇`).
4. **Đơn vị quan sát:** Toàn bộ `4.962` mã định danh `patient_id` và `4.962` tên tệp ảnh sau lọc đều là duy nhất. Vì mã được tạo từ số thứ tự `1..5000`, chỉ riêng thông tin này chưa loại trừ hoàn toàn khả năng một người bệnh có nhiều phim mang mã khác nhau.

---

## CHƯƠNG 3. TIỀN XỬ LÝ, TRÍCH XUẤT / LỰA CHỌN ĐẶC TRƯNG & PHÂN BỐ DỮ LIỆU

### 3.1. Sàng lọc dữ liệu & Kiểm định toàn vẹn (`src/parse_real_csxa.py`, `src/validate_data.py`)
- Trong `5.000` dòng sau hai hàng tiêu đề của `datasets.xlsx`, các hàng **`1959–1995` là `37` dòng trống hoàn toàn**. Toàn bộ **`4.963` hồ sơ có mã** đều có đủ tệp ảnh và tệp JSON tương ứng (không có ca thiếu ảnh).
- Trong `4.963` hồ sơ, mã **`P_0799` (`0799157.png`)** có góc Cobb và ảnh nhưng thiếu nhãn phân loại bệnh lý (`Disease classification`). Sau khi loại hồ sơ này, mẫu phân tích còn **`4.962` ca** (Excel ghi `4.781` có triệu chứng và `181` khỏe mạnh; hai mã hình thái `3` và `4` được gộp thành `984` ca cong chữ S).
- **Kiểm định 4 tiêu chí:** `0` giá trị khuyết; `4.962` mã định danh & tên ảnh duy nhất; tuổi từ `18` đến `87`; góc Cobb từ **`−42,02°` đến `+60,48°`**; đúng `4` nhãn hình thái (`Ưỡn cổ 1.760`, `Thẳng cổ 1.714`, `Cong chữ S 984`, `Gù cổ 504`).

### 3.2. Phân chia phân tầng & Phân bố dữ liệu trước khi đưa vào mô hình (`Bảng 1`)
Do nhóm **`Gù cổ` chỉ chiếm `10,2%`** và **`Cong chữ S` chiếm `19,8%`**, đề tài áp dụng **phân chia phân tầng (`seed = 42`) chỉ theo biến `4` hình thái** (`src/split_dataset.py`): **Tập huấn luyện `3.471` (70%) · Tập thẩm định `743` (15%) · Tập kiểm thử nội bộ `748` (15%)**.

**Bảng 1: Đặc tính Nhân khẩu học & Hình thái học trước khi đưa vào mô hình (`N = 4.962`)**

| Đặc trưng quan sát | Toàn bộ (`N = 4.962`) | Huấn luyện (`N = 3.471`) | Thẩm định (`N = 743`) | Kiểm thử (`N = 748`) | Kiểm định `p` |
|:---|:---|:---|:---|:---|:---:|
| **Độ tuổi (năm), TB ± ĐLC** | `39,4 ± 12,8` | `39,2 ± 12,7` | `39,6 ± 12,8` | `40,3 ± 13,3` | `0,095` *(ANOVA)* |
| **Giới tính Nam / Nữ, n (%)** | `1.761 (35,5%)` / `3.201 (64,5%)` | `1.248 (36,0%)` / `2.223` | `269 (36,2%)` / `474` | `244 (32,6%)` / `504` | `0,204` *(χ²)* |
| **Có triệu chứng / Khỏe mạnh** | `4.781 (96,4%)` / `181 (3,6%)` | `3.335 (96,1%)` / `136` | `721 (97,0%)` / `22` | `725 (96,9%)` / `23` | `0,299` *(χ²)* |
| **4 Hình thái (`Ưỡn / Thẳng / Chữ S / Gù`)** | `35,5% / 34,5% / 19,8% / 10,2%` | `1.232 / 1.199 / 688 / 352` | `264 / 257 / 147 / 75` | `264 / 258 / 149 / 77` | `1,000` *(theo thiết kế)* |
| **Góc Cobb C2–C7 (°), TB ± ĐLC** | **`9,02 ± 12,45`** | `9,04 ± 12,46` | `9,03 ± 12,64` | `8,92 ± 12,24` | `0,971` *(ANOVA)* |
| **Trung vị (IQR) [Min–Max]** | `8,83 (0,72–17,02) [−42,0; +60,5]` | `8,90 [−42,0; +55,9]` | `8,55 [−21,2; +60,5]` | `8,66 [−32,4; +47,3]` | — |

> **Diễn giải thống kê thận trọng:** Toàn bộ `p > 0,05` chỉ cho thấy **chưa phát hiện khác biệt có ý nghĩa thống kê trên các biến đã xét** giữa ba tập (tỷ lệ 4 hình thái cân bằng là do chia phân tầng theo thiết kế; `p > 0,05` không loại trừ sai lệch chọn mẫu ngoài bộ biến đã đo).  
> **4 quy luật từ phân tích khám phá (`Hình 1`):** (1) 4 hình thái có độ chồng lấn góc rất lớn (*Ưỡn cổ* `+20,40° ± 8,97°`, *Thẳng cổ* `+2,55° ± 6,68°`, *Cong chữ S* `+9,02° ± 7,70°`, *Gù cổ* `−8,72° ± 8,28°`), nhất là trong khoảng `0°–15°`; (2) Nữ giới có góc ưỡn thấp hơn nam `2,78°` (`8,03°` so với `10,81°`, `t = 7,561, p < 0,0001`); (3) Tuổi tăng tương quan dương với góc Cobb (`r = 0,1844, p = 3,35 × 10⁻³⁹`, từ `6,90°` ở `< 30` lên `17,62°` ở `≥ 70` tuổi); (4) Tỷ lệ cong chữ S ở nhóm có triệu chứng (`20,2%`) gần gấp đôi nhóm không triệu chứng (`11,0%`).

![Hình 1: Phân phối góc Cobb C2–C7 theo 4 hình thái cột sống cổ trên CSXA (N = 4.962)](../../outputs/figures/fig1_cobb_angle_distribution.png)

### 3.3. Tiền xử lý ảnh X-quang & Tách biệt vai trò mốc tham chiếu
1. **Bảo toàn góc hình học (`Đệm viền đồng tỷ lệ 384×384`):** Không co giãn ép vuông để tránh làm sai lệch góc C2–C7; ảnh được thu phóng đồng đều theo cạnh dài nhất rồi đệm viền đen đối xứng (`src/dataset.py`), biến đổi tọa độ mốc đồng bộ với ảnh.
2. **Tăng cường tương phản cục bộ (`CLAHE`):** Dùng bộ cân bằng biểu đồ tương phản thích nghi (`ngưỡng cắt = 2,0, lưới 8×8`) giúp làm rõ ranh giới bờ xương C2 và C7.
3. **Phóng đại vùng cột sống từ ảnh gốc (`Tuần 14`):** Khi thẩm định và kiểm thử, giai đoạn 2 dùng **tọa độ do giai đoạn 1 (`Dual-AnatFPN`) dự đoán** để cắt khung vuông `1:1` ôm trọn `C2–C7` (lề `46 px`, cạnh khung `∈ [220, 348]`) từ ảnh gốc (`~1,40×` chi tiết hơn), sau đó áp dụng `CLAHE` cục bộ trên vùng cột sống (sai số đổi hệ tọa độ khứ hồi `= 0,000031 px`). Các **mốc tham chiếu JSON** chỉ được dùng để tính sai số định vị (`MRE`/`MedRE`/`SDR`) và phân tầng độ rõ C7 khi đánh giá.
4. **Tăng cường dữ liệu khi huấn luyện:** Xoay `±5°` (Tuần 9–11) hoặc xoay đồng biến `23` mốc **`±6°`** (Tuần 14), co giãn `[0,93; 1,07]`, mô phỏng bóng mờ vai che C7 với xác suất `20%` (`src/dataset_week6.py`, `src/dataset_week7.py`). Phép xoay `±10°` chỉ dùng khi kiểm thử độ bền ở Tuần 15.
5. **Làm mượt phân phối nhãn (`LDS`, Tuần 13–14):** Với phân phối góc lệch đuôi (nhóm gù và ưỡn nặng ít mẫu), dùng nhân Gauss (`σ = 3,0°`, `α = 0,5`, cắt ngưỡng `[0,60; 3,50]`) giúp trọng số mẫu gù đạt `1,355` và ưỡn nặng đạt `1,735` so với `0,773` ở vùng trung tâm (`0°–15°`).

### 3.4. Trích xuất 26 đặc trưng cơ sinh học (`23 mốc → 6 nhóm G1–G6`)
Từ tọa độ 23 mốc dự đoán ở Giai đoạn 2 (`extract_rich_biomech_features`), em trích xuất **26 đặc trưng** chia thành **6 nhóm**:
- **`G1` Góc toàn cục C2–C7 (`2` biến):** Góc Cobb dự đoán (`y_cobb_pred`) và góc hình học tính từ tọa độ mốc (`α₂ − α₇`, `geom_c2_c7`).
- **`G2` Góc thay thế C2–C6 (`2` biến):** Góc C2–C6 dự đoán (`y_c2c6_pred`) và góc hình học C2–C6 (`α₂ − α₆`, `geom_c2_c6`).
- **`G3` Độ nghiêng 6 bản đáy chuẩn hóa trung bình (`6` biến):** Độ nghiêng bờ dưới từ C2 đến C7, mỗi giá trị trừ đi trung bình của sáu đốt (`αᵢ − ᾱ`).
- **`G4` Góc liên đốt sống kề nhau (`5` biến):** `C2–C3`, `C3–C4`, `C4–C5`, `C5–C6`, `C6–C7`.
- **`G5` Cung vùng & độ đối nghịch hướng cong (`5` biến):** Cung trên (`C2–C4`), cung giữa (`C3–C5`), cung dưới (`C4–C7`), tích đối nghịch vùng `−(α₂ − α₄)(α₄ − α₇)/100`, và đối nghịch cực đại liên đốt.
- **`G6` Độ lệch dây cung trực giao C2–C7 & chỉ số uốn chữ S (`6` biến):** Khoảng cách trực giao có dấu `d3, d4, d5, d6` (`%` theo chiều dài dây cung) của tâm thân đốt C3–C6 tới đường nối C2–C7, **chỉ số Ishihara** (`Σ dᵢ`) và **chỉ số giao cắt chữ S** (`max(0, max dᵢ) · max(0, −min dᵢ)`).

---

## CHƯƠNG 4. HỆ THỐNG CÁC MÔ HÌNH SỬ DỤNG & CƠ SỞ LỰA CHỌN QUA TUẦN 8–15

| Tuần | Mô hình / Phương pháp sử dụng | Lý do lựa chọn & Vai trò trong hệ thống |
|:---:|:---|:---|
| **8** | **Sàng lọc dữ liệu, chia phân tầng (`70/15/15`) & kiểm định EDA (`ANOVA / χ²`)** | Từ `4.963` hồ sơ có ảnh, loại `P_0799` thiếu nhãn bệnh lý; chia `4.962` ca phân tầng theo `4` hình thái thành `3.471 / 743 / 748`. |
| **9–10** | **`ResNet-18/34/50`, `EfficientNetV2-S`, `ConvNeXt-Tiny`** + hàm mất mát **`Smooth L1 (β = 2,0°)`** | Giữ cố định `ResNet-18` để so sánh `MSE` (`3,095°`), `L1` (`2,982°`), `Wing` (`3,011°`) và `Smooth L1` (`2,887°`) trên tập thẩm định. Sau khi chọn `Smooth L1`, so sánh 5 kiến trúc; `ConvNeXt-Tiny` tốt nhất (`Val MAE = 2,754°`, `Test MAE = 2,686°`) nên được chọn làm đối chứng đơn trong phép thử độ bền. Tổ hợp 5 mạng (`TTA-3`) đạt `Test MAE = 2,595°`. |
| **11–12** | **`Bland–Altman`, `ICC(2,1)`, `Lin CCC`, `Passing–Bablok`, `LayerCAM / Eigen-CAM`** | `Bland–Altman` phát hiện xu hướng sai lệch thay đổi theo độ lớn góc (`−0,0588, p < 0,0001`). `ICC` và `Passing–Bablok` bổ sung đánh giá độ đồng thuận. `LayerCAM` kiểm tra vị trí tập trung của mạng (`99,60%` cực đại trong vùng `C2–C7`, nhưng chưa loại trừ ảnh hưởng nền). |
| **13** | **`CervicalAnatomicalFPN` (`ResNet-34` & `ConvNeXt-Tiny` + `DSNT 96×96` + phần dư + `LDS`)** | Định vị 23 mốc bằng bản đồ nhiệt `96×96`, tính góc từ hai bờ dưới `α₂ − α₇` rồi cộng phần dư nhỏ được tách gradient. Cặp `Dual-AnatFPN` đạt `2,318°`, tổ hợp lai đạt `2,310°`; chưa phát hiện sai lệch tỷ lệ (`p = 0,1975`). |
| **14** | **Giai đoạn 2 `CascadeZoomAnatFPN` (`ResNet-34` & `ConvNeXt-Tiny` + `CoordConv` + `DSNT 192×192` + 11 cặp bản đáy)** & **`CQR-Mondrian`** | Quay lại ảnh gốc để cắt vùng cổ theo tọa độ dự đoán giai đoạn 1, tăng độ phân giải bản đồ nhiệt lên `192×192` (lưu ý `192×192` là kích thước lưới bản đồ nhiệt, khác kích thước ảnh) giúp rõ hơn bờ dưới C7. `CQR-Mondrian` hiệu chuẩn khoảng dự đoán riêng cho nhóm thường (`Ưỡn / Thẳng`) và nhóm biến dạng (`Chữ S / Gù`). |
| **15** | **Xếp chồng thần kinh – cơ sinh học (`HGB + MLP + SVC` + `Meta-LR` 5 phần tập thẩm định)** | `HGB` học ngưỡng chia phi tuyến, `MLP` kết hợp thông tin nhiều đốt, `SVC` dùng nhân RBF. `Meta-LR` kết hợp `26` đặc trưng hình học với xác suất từ mạng ảnh qua 5 phần (`OOF`) trên `743` ca thẩm định để giảm quá khớp; đạt `83,02%` trên `748` phim kiểm thử. |

---

## CHƯƠNG 5. KẾT QUẢ LỘ TRÌNH 8 TUẦN (TUẦN 8–15) & ĐỐI SÁNH VỚI CÁC BÀI BÁO

### 5.1. Tiến trình hồi quy góc Cobb trên `748` phim kiểm thử nội bộ (`Bảng 23`, Bootstrap `B = 2.000`)

| Mốc hệ thống (Tuần 9 → Tuần 15) | MAE (°) `[KTC 95%]` | RMSE (°) | MedAE (°) | `≤2°` (%) | `≤3°` (%) | `≤5°` (%) `[KTC 95%]` | `ICC(2,1)` `[KTC 95%]` | `95% LoA` (°) | Hệ số góc PB `[KTC 95%]` | `ΔMAE` so với bản cuối (Wilcoxon `p`) |
|:---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Tuần 9: `ResNet-18 (MSE)` | `3,075 [2,904; 3,254]` | `3,925` | `2,538` | `40,0` | `57,75` | `81,02 [78,21; 83,69]` | `0,9472 [0,9393; 0,9541]` | `[−7,95; +7,41]` | `0,974 [0,951; 0,999]` | `+0,957° (< 10⁻⁴)` |
| 2. Tuần 9: `ResNet-34 (Smooth L1)` | `2,856 [2,690; 3,032]` | `3,718` | `2,313` | `43,2` | `61,63` | `83,96 [81,15; 86,50]` | `0,9504 [0,9429; 0,9569]` | `[−7,08; +7,48]` | `0,925 [0,904; 0,946]` | `+0,737° (< 10⁻⁴)` |
| 3. Tuần 10: `ConvNeXt-Tiny (Smooth L1)` | `2,686 [2,530; 2,860]` | `3,478` | `2,230` | `44,7` | `62,83` | `86,36 [83,82; 88,77]` | `0,9578 [0,9512; 0,9635]` | `[−7,19; +6,35]` | `0,958 [0,937; 0,979]` | `+0,568° (< 10⁻⁴)` |
| 4. Tuần 11: Tổ hợp 5 mạng toàn ảnh (`TTA-3`) | `2,595 [2,447; 2,757]` | `3,379` | `2,075` | `49,5` | `64,44` | `87,97 [85,56; 90,24]` | `0,9597 [0,9535; 0,9651]` | `[−6,95; +6,23]` | `0,946 [0,927; 0,966]` | `+0,477° (< 10⁻⁴)` |
| 5. Tuần 13: `Dual-AnatFPN` (`TTA-3`) | `2,318 [2,172; 2,465]` | `3,085` | `1,805` | `54,0` | `72,06` | `90,37 [88,24; 92,38]` | `0,9680 [0,9631; 0,9722]` | `[−6,19; +5,90]` | `0,997 [0,979; 1,015]` | `+0,199° (< 10⁻⁴)` |
| 6. Tuần 13: Tổ hợp lai toàn ảnh–mốc (`TTA-3`) | `2,310 [2,166; 2,458]` | `3,067` | `1,829` | `55,3` | `72,73` | `90,78 [88,64; 92,78]` | `0,9682 [0,9634; 0,9724]` | `[−6,17; +5,84]` | `0,992 [0,974; 1,010]` | `+0,192° (< 10⁻⁴)` |
| 7. Tuần 14: `Dual-ZoomFPN` (`TTA-3`) | `2,119 [1,975; 2,271]` | `2,954` | `1,594` | `59,0` | `75,40` | `93,18 [91,31; 94,92]` | `0,9707 [0,9663; 0,9746]` | `[−5,89; +5,69]` | `1,001 [0,985; 1,018]` | `+0,001° (0,9936)` |
| **8. Tuần 14–15: Mô hình thác cuối (`TTA-3`)** | **`2,118 [1,975; 2,265]`** | **`2,919`** | **`1,568`** | **`59,0`** | `75,13` | **`93,45 [91,71; 95,19]`** | **`0,9712 [0,9669; 0,9750]`** | **`[−5,84; +5,60]`** | **`0,994 [0,978; 1,010]`** | **Chuẩn tham chiếu** |
| 9. Tuần 14–15: Thác sau hiệu chỉnh PB | `2,142 [1,997; 2,292]` | `2,945` | `1,615` | `58,6` | **`75,67`** | `93,18 [91,31; 94,92]` | `0,9713 [0,9669; 0,9751]` | `[−5,84; +5,71]` | `1,015 [0,998; 1,032]` | `+0,024° (0,0131)` |

*(Ghi chú: `TTA-3` = tăng cường lúc suy luận với 3 phép biến đổi. Giá trị `p` kiểm tra xu hướng Bland–Altman: `ResNet-18 MSE` là `0,0229`, tổ hợp 5 mạng toàn ảnh `< 0,0001`, tổ hợp lai T13 `0,1975`, `Dual-ZoomFPN` `0,5646`, mô hình thác cuối `0,1809` — khác với `p` của kiểm định Wilcoxon ghép cặp trong cột cuối).*

**Hai phép so sánh chính trên cùng `748` phim kiểm thử:**
1. **So với `ResNet-18 MSE` (bảng `2×2` McNemar):** `587` phim cùng đạt `≤ 5°`, `30` phim cùng vượt `5°`, **`112` phim** chuyển từ vượt ngưỡng sang đạt và **`19` phim** đi ngược lại → tăng ròng **`+93/748 (+12,43 điểm %)`**, `McNemar p = 3,11 × 10⁻¹⁷`. Vẫn còn **`49/748`** phim vượt `5°`.
2. **So với riêng `Dual-ZoomFPN` (`2,119°`):** Mức giảm MAE của mô hình thác cuối (`2,118°`) chỉ là **`0,001°`** (`KTC 95%: [−0,026°; +0,030°]`, **`Wilcoxon p = 0,9936`**, `McNemar p = 0,6875`). Chưa có bằng chứng cho thấy bước kết hợp cuối cải thiện rõ rệt MAE; lợi ích chính đến từ cơ chế phóng đại vùng cổ ở giai đoạn 2.

![Hình 2: Biểu đồ Bland–Altman, hồi quy Passing–Bablok và đường cong sai số tích lũy CED trên 748 phim kiểm thử nội bộ](../../outputs/figures/fig27_week8_final_bland_altman_and_ced.png)

### 5.2. Định vị 23 mốc xương, chẩn đoán 4 hình thái, bất định, độ bền & phân nhóm

| Hạng mục chuyên sâu | Kết quả định lượng then chốt (`N = 748` phim kiểm thử nội bộ) |
|:---|:---|
| **Định vị 23 mốc xương (`Bảng 17`)** | Trên hệ tọa độ `384 × 384 px`, `Dual-ZoomFPN` giảm `MRE` từ `1,403 px` (T13) xuống **`1,158 px` (`−17,5%`)**, `MedRE = 0,902 px`, `SDR ≤ 1,5 px = 81,11%`, **`SDR ≤ 2 px = 92,15%`**. Khi kết hợp tọa độ nhiều giai đoạn (thác), `MRE = 1,160 px`, `MedRE = 0,902 px`, `SDR ≤ 2 px = 92,16%`. |
| **Chẩn đoán 4 lớp hình thái (`Bảng 21`)** | Hồi quy logistic dùng góc Cobb tham chiếu: **`65,11%`** (`F1 vĩ mô = 54,23%`, `F1 chữ S = 12,15%`) → `12` biến hình học Tuần 14: **`77,81%`** (`74,59%`, `43,15%`) → `26` biến hình học (`HGB + MLP`): **`82,62%`** (`81,03%`, `61,48%`) → **Xếp chồng sau hiệu chỉnh: `83,02%` (`621/748`)**, `F1 vĩ mô = 81,58%`, `Kappa = 0,7572`, **`AUC vĩ mô = 96,13%`**. F1 từng lớp: **Ưỡn `89,59%`, Thẳng `85,29%`, Chữ S `62,27%`, Gù `89,19%`**. |
| **Thẩm định góc thay thế `C2–C6` (`Bảng 19B`)** | Trên toàn mẫu `748` phim, góc thay thế `C2–C6` có `MAE = 3,4967°` (`ICC = 0,9250`, `r = 0,9265`). Trên cùng **`374` phim có độ rõ C7 thấp (dưới trung vị)**, `C2–C6` thay thế đạt **`3,4796°` (`3,48°`)**, `74,60% ≤ 5°`; trong khi `C2–C7` sau hiệu chỉnh đạt **`2,2674°` (`2,27°`)**, `92,25% ≤ 5°`. |
| **Khoảng dự đoán `CQR-Mondrian 95%` & đọc lại (`Bảng 20A–B`)** | Mức mục tiêu `95%`: toàn mẫu bao phủ **`722/748 = 96,52%`** (nhóm độ rõ C7 cao `96,79%`, nhóm độ rõ C7 thấp `96,26%`); riêng nhóm **`Gù cổ` đạt `70/77 = 90,91%`** (độ rộng TB `11,42°`, thấp hơn mục tiêu `95%`). Mô phỏng chọn đọc lại trên bản **sau hiệu chỉnh Passing–Bablok (`MAE = 2,142°`, `93,18% ≤ 5°`)**: khi tách `187` phim (`25%`) có khoảng rộng nhất, **`561` phim giữ lại đạt `MAE = 1,980°` (`MedAE = 1,542°`, `94,83% ≤ 5°`)**; chưa có kết quả bác sĩ đọc cho `187` phim tách ra. |
| **Độ bền qua 10 điều kiện ảnh (`Bảng 22`)** | Gồm **`1` ảnh gốc và `9` biến đổi mô phỏng** (chế độ suy luận `0°`, dùng vùng cắt đã lưu). `MAE` trung bình qua 10 điều kiện: mô hình thác **`2,221°`** so với `ConvNeXt-Tiny` **`2,846°`** (thấp hơn ở cả 10 điều kiện). So với ảnh gốc (`2,1196°`), xoay `±10°` tăng **`+0,088°`**, lệch khung cắt `±16 px, ±10%` tăng **`+0,002°`**, nhiễu Gaussian mạnh (`σ = 15`) tăng **`+0,643°`**. |
| **14 phân nhóm (`Bảng 24`)** | `Bảng 24` gồm `14` phân nhóm và `1` dòng toàn mẫu. So với Tuần 11, `MAE` giảm từ `0,361°` đến `0,741°` trên cả `14` phân nhóm. Tuy nhiên **sai số giữa 4 hình thái vẫn khác nhau (`Kruskal–Wallis p = 0,0069`)**, nhóm Gù cổ cao nhất (`3,029°`, `n = 77`). Với tuổi, giới, tình trạng triệu chứng và độ rõ C7, chưa phát hiện khác biệt (`p = 0,629 / 0,867 / 0,921 / 0,084`; lưu ý nhóm không triệu chứng chỉ có `n = 23`). |

![Hình 3: So sánh định vị 23 mốc giải phẫu giữa giai đoạn toàn ảnh và giai đoạn phóng đại ZoomFPN trên tập kiểm thử](../../outputs/figures/fig21_week7_coarse_to_fine_zoom_comparison.png)

![Hình 4: Phân loại 4 hình thái cột sống cổ với 26 đặc trưng cơ sinh học và không gian cung vùng C2–C4 / C4–C7](../../outputs/figures/fig25_week8_morphology_stacking_and_inflection.png)

![Hình 5: Kiểm thử độ bền qua ảnh gốc và 9 biến đổi mô phỏng trên 748 phim kiểm thử](../../outputs/figures/fig26_week8_clinical_stress_test.png)

![Hình 6: Tổng hợp lộ trình MAE Tuần 8–15, 14 phân nhóm và mô phỏng chọn phim đọc lại](../../outputs/figures/fig28_week8_master_8week_synthesis.png)

### 5.3. Đối chiếu với các công trình đã công bố

| Nghiên cứu đối chiếu | Dữ liệu & Phương pháp | Kết quả bài báo | Kết quả đề tài (`N = 748` nội bộ) | Giới hạn khi so sánh |
|:---|:---|:---|:---|:---|
| **Radimský et al. (2026)** | Atlas `4.963` phim · `2D U-Net` phân đoạn C2–C7 | `C2–C7 MAE = 2,447°` (`ĐLC = 3,554°`) | **`MAE = 2,118°`** (`ĐLC = 2,918°`) | Thấp hơn **`0,329°` (`13,4%`)** về số học. Chưa xác nhận hai nghiên cứu dùng cùng tập kiểm thử nên chưa thể quy chênh lệch cho bước phóng đại. |
| **Fujimori et al. (*Sci. Rep.*, 2022)** | `4.546` X-quang cổ của `1.674` người · CNN 4 mốc C2/C7, CV 5 phần | `MAE = 3,3°` (`MedAE = 2,2°`) | **`MAE = 2,118°`, `MedAE = 1,568°`** | Chênh lệch `1,182°`. Nguồn phim và cách chia mẫu khác nhau nên chưa thể quy chênh lệch cho số lượng mốc. |
| **Zhu et al. (*Spine Deform.*, 2025)** | Phân tích gộp `17` nghiên cứu học sâu đo góc Cobb (chủ yếu vẹo cột sống) | **`CMAE = 2,99°`** `[2,61°; 3,38°]`, `I² = 94%` | **`MAE = 2,118°`** | `CMAE` (góc tròn) khác định nghĩa `MAE` có dấu của `C2–C7`; độ không đồng nhất rất cao nên không xếp hạng trực tiếp. |
| **Nakarai et al. (*Glob. Spine J.*, 2025)** | `1.498` ảnh phát triển + **`79` ảnh ngoại viện** | Ngoại viện: **`MedAE = 2,46°`** | Nội bộ: **`MedAE = 1,568°`** | Cùng báo cáo trung vị (`MedAE`), nhưng đồ án mới kiểm tra nội bộ, chưa có kiểm định ở cơ sở khác. |
| **Kannan et al. (`CervNet`, 2025)** | **`181` ảnh đối chứng từ CSXA + `77` ảnh bệnh từ F1000** | Chính xác 2 lớp thoái hóa: `99,09%` | Chính xác 4 hình thái: **`83,02%`** | Hai bài toán khác nhau (phân biệt có/không thoái hóa vs phân loại 4 hình thái), không thể xếp hạng trực tiếp. |

---

## CHƯƠNG 6 (PHẦN MỞ RỘNG). GIẢI THÍCH MÔ HÌNH (`LayerCAM`), GIÁ TRỊ `SHAP` & THỰC NGHIỆM LOẠI BỎ BIẾN

### 6.1. Giải thích trực quan (`LayerCAM` & `Eigen-CAM` đa tỷ lệ, `Bảng 9`)
- Trên `748` phim kiểm thử, vùng đa giác giải phẫu `C2–C7` chiếm trung bình **`14,17%`** diện tích ảnh.
- Với `ConvNeXt-Tiny LayerCAM`, điểm cực đại nằm trong vùng `C2–C7` ở **`99,60%`** số phim (`98,70%` ở nhóm Gù cổ). Vùng này chiếm **`49,47%`** tổng cường độ bản đồ (hệ số làm giàu `3,53×`). Một chỉ số xét điểm cao nhất, chỉ số kia xét toàn bộ bản đồ; do vẫn còn khoảng nửa cường độ nằm ngoài vùng cột sống, kết quả này **chưa loại trừ hoàn toàn ảnh hưởng của nền ảnh**.

![Hình 7: Bản đồ LayerCAM và Eigen-CAM trên phim cột sống cổ (tập kiểm thử N = 748)](../../outputs/figures/fig13_week5_gradcam_anatomical_grid.png)

### 6.2. Giá trị `SHAP` tuyến tính & loại bỏ từng nhánh trong tổ hợp hồi quy Cobb (`Bảng 25B`)
Với tổ hợp tuyến tính, giá trị `SHAP` của nhánh *j* bằng trọng số của nhánh nhân với chênh lệch giữa đầu ra trên phim đang xét và đầu ra trung bình trên `743` phim thẩm định. Khi loại bỏ một nhánh hoặc nhóm nhánh, nghiên cứu tối ưu lại trọng số của các nhánh còn lại (lưu ý `Bảng 25C` cho tổ hợp 5 mạng toàn ảnh dùng phép khớp OLS riêng, với `ConvNeXt-Tiny` có `|SHAP|` TB lớn nhất `2,3401°`, bỏ đi làm `MAE` tăng `0,0451°`).

| Thành phần bị loại (`SLSQP thẩm định → kiểm thử N = 748`) | Trọng số / Nhóm loại | SHAP tuyệt đối TB (°) | `MAE` kiểm thử (°) | `ΔMAE` so với đầy đủ (°) | `≤ 5°` (%) |
|:---|:---:|---:|---:|---:|---:|
| **0. Đủ 5 nhánh (Mô hình thác cuối)** | Tổng = `1,0000` | `9,6166` | **`2,1182`** | `0,0000` | **`93,45`** |
| Bỏ toàn ảnh (Tuần 11, 5 mạng) | `w = 0,0455` | `0,4187` | `2,1210` | `+0,0028` | `93,45` |
| Bỏ `AnatFPN ResNet-34` (GĐ1) | `w = 0,1375` | `1,3039` | `2,1143` | `−0,0039` | `93,45` |
| Bỏ `AnatFPN ConvNeXt` (GĐ1) | `w = 0,0933` | `0,9084` | `2,1116` | `−0,0066` | `93,45` |
| Bỏ `ZoomFPN ResNet-34` (GĐ2) | `w = 0,3554` | **`3,3853`** | `2,1706` | **`+0,0524`** | `91,84` |
| Bỏ `ZoomFPN ConvNeXt` (GĐ2) | `w = 0,3683` | **`3,6003`** | `2,1644` | **`+0,0462`** | `93,45` |
| **Bỏ cả hai nhánh `ZoomFPN` (GĐ2)** | Tổng bỏ `w = 0,7237` | **`6,9856` (`72,6%`)** | **`2,3082`** | **`+0,1900`** | **`90,78`** |
| Bỏ cả hai đầu ra `AnatFPN` (GĐ1) | Tổng bỏ `w = 0,2308` | `2,2123` | `2,1035` | `−0,0147` | `93,32` |
| Chỉ dùng hai nhánh `ZoomFPN` (bỏ toàn ảnh & GĐ1) | Tổng bỏ `w = 0,2763` | `2,6310` | `2,1198` | `+0,0016` | `93,05` |

> **Diễn giải đúng:** Hai nhánh phóng đại `ZoomFPN` chiếm **`72,6%`** tổng giá trị `|SHAP|` trung bình (`6,9856° / 9,6166°`). Tỷ lệ này mô tả mức đóng góp vào dự đoán của mô hình cố định, **không phải phần trăm sai số làm giảm**. Khi loại bỏ cả hai nhánh và tối ưu lại trọng số, `MAE` kiểm thử tăng **`+0,190°`** (`2,118° → 2,308°`) và tỷ lệ `≤ 5°` giảm từ `93,45%` xuống `90,78%`. Giai đoạn đầu vẫn cần thiết để tạo khung cắt đầu vào cho giai đoạn 2.

### 6.3. Giá trị `SHAP` đa lớp & huấn luyện lại `HGB + MLP` khi bỏ nhóm biến (`Bảng 25A`, `25D` & bổ sung `G1 + G6`)
Phân biệt rõ ba mô hình khác nhau trong phân tích hình thái: **hồi quy logistic xếp hạng `SHAP`** (`80,88%`), **tổ hợp `0,225 HGB + 0,775 MLP`** huấn luyện lại trên `3.471` ca × `3` (kèm 2 bản nhiễu tọa độ) cho thí nghiệm loại biến (`82,62%` khi đủ 26 biến), và **mô hình xếp chồng cuối** (`83,02%`).

1. **Xếp hạng `SHAP` đa lớp trên hồi quy logistic (`80,88%`, `Bảng 25D`):** Cả **5 biến đứng đầu** đều thuộc nhóm **`G6`**:
   - (1) Độ lệch dây cung C5 (`chord_dev_C5_pct`): **`1,9438`** (đứng đầu toàn bộ 4 lớp);
   - (2) Độ lệch dây cung C4 (`chord_dev_C4_pct`): **`1,5783`** (đứng đầu riêng lớp **Cong chữ S: `1,2839`**);
   - (3) Độ lệch dây cung C6 (`chord_dev_C6_pct`): **`0,9565`**;
   - (4) Chỉ số Ishihara (`ishihara_idx_pct`): **`0,8572`**;
   - (5) Độ lệch dây cung C3 (`chord_dev_C3_pct`): **`0,5436`**.
2. **Huấn luyện lại `0,225 HGB + 0,775 MLP` trên `3.471` ca và đánh giá trên `748` phim kiểm thử (`Bảng 25A` + chạy bổ sung `Doi_chieu_G1_G6.csv`):**

| Cấu hình tập biến đầu vào | Số biến | Độ chính xác (%) | `Δ` chính xác (điểm %) | `F1 vĩ mô` (%) | `Δ F1 vĩ mô` (điểm %) | `F1 chữ S` (%) | `Δ F1 chữ S` (điểm %) | `AUC vĩ mô` (%) |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| **0. Đủ 6 nhóm biến `G1–G6` (Mốc chuẩn)** | **26** | **82,62** | `0,00` | **81,03** | `0,00` | **61,48** | `0,00` | **96,06** |
| **Bỏ `G6` (Độ lệch dây cung, Ishihara, giao cắt)** | `20` | **`74,20`** | **`−8,42`** | **`70,06`** | **`−10,97`** | **`44,26`** | **`−17,23`** | `92,91` |
| Bỏ `G5 + G6` | `15` | `74,47` | `−8,16` | `71,27` | `−9,76` | `45,16` | `−16,32` | `92,94` |
| Bỏ `G4` (5 góc liên đốt) | `21` | `82,49` | `−0,13` | `80,86` | `−0,17` | `61,76` | `+0,28` | `95,97` |
| Bỏ `G3` (6 độ nghiêng chuẩn hóa) | `20` | `82,75` | `+0,13` | `80,95` | `−0,08` | `60,61` | `−0,88` | `96,00` |
| Bỏ `G1` (2 biến góc `C2–C7`) | `24` | `82,75` | `+0,13` | `81,28` | `+0,25` | `61,82` | `+0,34` | `96,08` |
| Bỏ `G2` (2 biến góc `C2–C6`) | `24` | `83,02` | `+0,40` | `81,65` | `+0,61` | `63,12` | `+1,64` | `96,04` |
| Bỏ `G5` (5 biến cung vùng & hướng cong đối nhau) | `21` | `83,29` | `+0,67` | `81,72` | `+0,69` | `63,00` | `+1,52` | `96,02` |
| **Chỉ giữ `G1` (2 biến góc `C2–C7`)** | `2` | **`66,58`** | **`−16,04`** | **`57,64`** | **`−23,40`** | **`17,82`** | **`−43,66`** | `85,87` |
| **Chỉ giữ `G1 + G6` (chạy bổ sung, `Doi_chieu_G1_G6.csv`)** | **`8`** | **`83,29`** | **`+0,67`** | **`82,08`** | **`+1,04`** | **`63,80`** | **`+2,32`** | **`96,20`** |

> **Nhận xét:** Khi bỏ `G6`, độ chính xác giảm từ `82,62%` xuống `74,20%` (`−8,42 điểm %`) và `F1 chữ S` giảm từ `61,48%` xuống `44,26%` (`−17,23 điểm %`). Khi chỉ giữ `G1`, `F1 chữ S` còn `17,82%`. Trong lần chạy bổ sung (`audit_csxa_results.py --refit`), cấu hình **8 biến `G1 + G6`** nhận đúng `623/748` phim (**`83,29%`**, cao hơn `5` phim so với `618/748` khi đủ 26 biến, `F1 chữ S = 63,80%`), tương đương độ chính xác với khi bỏ riêng `G5` (`83,29%`, `F1 chữ S = 63,00%`). Tuy nhiên cần kiểm chứng trên tập dữ liệu mới trước khi quyết định chọn bộ 8 biến hoặc loại bỏ `G5`.

![Hình 8: Giá trị SHAP can thiệp (Bảng 25B/25D) và thực nghiệm loại bỏ thành phần/nhóm biến (Bảng 25A)](../../outputs/figures/fig29_bonus_shap_and_feature_ablation.png)

---

## CHƯƠNG 7. HẠN CHẾ NGHIÊN CỨU & HƯỚNG PHÁT TRIỂN

1. **Tập kiểm thử nội bộ & khả năng ngoại suy:** Dù không rò rỉ tham số huấn luyện, kết quả trên cùng `748` phim kiểm thử nội bộ đã được xem lại nhiều lần qua các tuần để phân tích lỗi và điều chỉnh thiết kế. Bước tiếp theo cần cố định mô hình và đánh giá trên phim mới từ cơ sở y tế khác, bao gồm ảnh tư thế gập–duỗi hoặc có nẹp vít kim loại.
2. **Diễn giải đúng chuẩn thống kê:** Độ chệch trung bình `−0,119°` nhỏ do sai lệch dương và âm bù trừ nhau; `95% LoA = [−5,84°; +5,60°]` vẫn vượt nhẹ `±5°`, và **`KTC 95%` hệ số góc Passing–Bablok `[0,978; 1,010]` chứa `1` chưa đủ để kết luận hai cách đo tương đương**. Vẫn còn **`49/748`** phim vượt `5°`.
3. **Hai ca có sai số trên `20°` ở mô hình thác cuối (trước hiệu chỉnh):**
   - **`P_0562`:** tham chiếu `−32,39°`, dự đoán `−11,32°`, sai lệch **`+21,07°`**.
   - **`P_3833`:** tham chiếu `+21,94°`, dự đoán `−0,74°`, sai lệch **`−22,68°`**.
4. **Mô phỏng đọc lại & nhóm gù cổ:** Tỷ lệ `94,83%` (`MAE = 1,980°`) chỉ áp dụng cho `561` phim giữ lại trên bản sau hiệu chỉnh (`2,142°`); chưa có kết quả bác sĩ đọc cho `187` phim tách ra. Ở khoảng `CQR-Mondrian 95%`, nhóm gù cổ đạt độ phủ **`70/77` (`90,91%`)**, thấp hơn mục tiêu `95%`.
5. **Nhầm lẫn ở lớp chữ S:** Trong `149` phim chữ S, mô hình cuối nhận đúng `85` phim, nhầm **`34` phim với cổ thẳng**, **`28` phim với ưỡn cổ** và **`2` phim với gù cổ**.
6. **Hướng phát triển:** (i) Đánh giá ngoại viện đa trung tâm đối chiếu với ≥ 2 bác sĩ độc lập; (ii) Cố định cấu hình kiểm tra bộ 8 biến `G1 + G6` trên tập mới; (iii) Bổ sung siêu dữ liệu DICOM (`mm/px`) và thử nghiệm phát hiện nẹp kim loại trước khi tích hợp PACS.

---

## CHƯƠNG 8. LỜI THUYẾT TRÌNH 20 SLIDE & 6 CÂU HỎI DỰ PHÒNG

Khớp 100% với bản thuyết trình 20 slide [`Bao_cao_thuyet_trinh_CSXA_HUST.pptx`](file:///C:/HUST/PPTK/reports/TongKet/Bao_cao_thuyet_trinh_CSXA_HUST.pptx) và [`Loi_thuyet_trinh_CSXA_HUST.md`](file:///C:/HUST/PPTK/reports/TongKet/Loi_thuyet_trinh_CSXA_HUST.md).

### 8.1. Lời dẫn từng trang chiếu (Slide 1 → Slide 20)

- **Slide 1 · Lời chào:** Em kính chào thầy và các bạn. Em là Phạm Tuấn Dũng. Hôm nay em xin trình bày kết quả bài tập lớn trong tám tuần, từ tuần 8 đến tuần 15.
- **Slide 2 · Giới thiệu đề tài:** Đề tài xuất phát từ một câu hỏi. Nếu hai phim có góc Cobb gần nhau thì hình thái cột sống cổ có giống nhau không? Em dùng CSXA để ước lượng góc C2–C7, kiểm tra độ đồng thuận với nhãn tham chiếu và phân loại bốn hình thái.
- **Slide 3 · Nội dung báo cáo:** Trước hết, em sẽ minh họa vì sao một góc chưa đủ để mô tả hình dạng đường cong. Sau đó, em trình bày cách chia dữ liệu và lý do chuyển từ hồi quy toàn ảnh sang định vị mốc. Phần cuối tập trung vào sai số trên từng phim và kết quả khi chỉ giữ tám biến.
- **Slide 4 · VÌ SAO GÓC COBB CHƯA ĐỦ ĐỂ MÔ TẢ HÌNH THÁI?:** Ở hình trái, em tính góc Cobb bằng cách lấy độ nghiêng bờ dưới C2 trừ độ nghiêng bờ dưới C7. Bóng vai có thể che bờ dưới C7. Trong nghiên cứu của Zhang năm 2019, chỉ 29 trên 57 phim nhìn rõ hoàn toàn bờ này. Tỷ lệ đó thuộc mẫu của Zhang. Ở hình phải, đường đứt nét nối C2 và C7. Với phim chữ S, các đốt ở giữa nằm về hai phía của đường nối. Đây là thông tin góc tổng thể có thể bỏ sót.
- **Slide 5 · 1. NGHIÊN CỨU TRƯỚC VÀ CÂU HỎI CỦA ĐỒ ÁN:** Ran cung cấp dữ liệu cùng các mốc giải phẫu. Fujimori đo góc từ bốn mốc, còn Radimský phân đoạn đốt sống. Em muốn biết việc đo lại trên vùng cổ phóng đại có giúp giảm sai số không. Em cũng kiểm tra liệu vị trí các đốt giữa có giúp nhận diện chữ S. Marques báo cáo mức thay đổi tối thiểu có thể phát hiện là 5° khi gộp các góc Cobb và 6,2° riêng cho C2–C7. Em dùng 5° làm ngưỡng so sánh nội bộ, không xem đó là tiêu chuẩn thay bác sĩ.
- **Slide 6 · 2. NGUỒN VÀ CẤU TRÚC DỮ LIỆU CSXA:** Bộ CSXA do Ran và cộng sự công bố năm 2024 trên Scientific Data, tập 11, bài 625. Bệnh viện Dongzhimen tại Bắc Kinh là nơi thu thập ảnh. Em ghép từng ảnh với một dòng Excel và một tệp JSON. Trong JSON, thứ tự mốc có thể thay đổi nên em tra theo tên. Hai góc bờ dưới và tâm đốt tạo thành ba mốc C2. Tính lại góc trên 4.962 ca cho kết quả khớp Excel đến sai số máy. Mức lệch khoảng 0,005° là do làm tròn trong CSV.
- **Slide 7 · 3A. CHỌN MẪU VÀ PHÂN BỐ GÓC COBB:** Bảng có 5.000 dòng sau phần tiêu đề. Các hàng 1959 đến 1995 trống. Trong 4.963 hồ sơ có ảnh, em loại P_0799 vì thiếu nhãn bệnh lý. Hai mã chữ S được gộp thành một lớp. Mẫu còn 1.760 ca ưỡn, 1.714 ca thẳng, 984 ca chữ S và 504 ca gù. Em phân tầng theo hình thái. Ba tập không trùng mã hoặc tên ảnh, nhưng chỉ riêng thông tin này chưa loại trừ một người có nhiều mã. Biểu đồ cho thấy nhiều góc giống nhau ở các hình thái khác nhau.
- **Slide 8 · 3B. XỬ LÝ ẢNH VÀ CHỌN ĐẶC TRƯNG HÌNH HỌC:** Em giữ tỷ lệ ảnh khi thu phóng để tránh làm biến dạng góc. CLAHE làm rõ tương phản cục bộ. Khi huấn luyện ở tuần 14, em xoay ảnh và tọa độ trong khoảng ±6°. Phép xoay ±10° dành cho kiểm tra độ bền. LDS giúp tăng trọng số cho các góc ít gặp. G1 và G2 mỗi nhóm gồm một góc dự đoán trực tiếp và một góc tính từ mốc. G6 gồm bốn độ lệch có dấu từ C3 đến C6, chỉ số Ishihara và chỉ số giao cắt. Các biến này cho biết đường cong đổi phía ở đâu.
- **Slide 9 · 4A. HỒI QUY TRÊN TOÀN ẢNH:** Để chọn hàm mất mát, em giữ cố định ResNet-18 rồi thử MSE, L1, Smooth L1 và Wing. Smooth L1 cho sai số thẩm định thấp nhất. Sau đó em so sánh năm kiến trúc và kết hợp các dự đoán. Sai số trung bình giảm, nhưng đường xu hướng ở biểu đồ trái vẫn dốc xuống. Ở hai đầu phân bố, dự đoán thường gần trung bình hơn góc tham chiếu. Bản đồ LayerCAM cũng chưa loại trừ ảnh hưởng của nền. Vì vậy em chuyển sang xác định từng mốc để kiểm tra sai số tại từng đốt.
- **Slide 10 · 4B. ĐỊNH VỊ 23 MỐC VÀ PHÓNG ĐẠI VÙNG CỔ:** Ở giai đoạn đầu, em dùng ResNet-34 và ConvNeXt-Tiny với tháp đặc trưng đa tỷ lệ. DSNT chuyển bản đồ nhiệt thành tọa độ. MAE của riêng cặp AnatFPN là 2,318°, còn 2,310° thuộc tổ hợp lai. Ở giai đoạn sau, em dùng vị trí dự đoán để quay lại ảnh gốc và cắt vùng cổ. Lưới 192 × 192 là kích thước bản đồ nhiệt. Sai số định vị trung bình trên cùng hệ tọa độ giảm từ 1,403 xuống 1,158 pixel. Với Dual-ZoomFPN, 92,15% mốc lệch không quá hai pixel.
- **Slide 11 · 4C. PHÂN LOẠI HÌNH THÁI VÀ ƯỚC LƯỢNG ĐỘ BẤT ĐỊNH:** Hồi quy logistic chỉ nhận một góc tham chiếu nên khó phân biệt hai đường cong có cùng góc. Em dùng 26 biến mô tả vị trí đốt và hướng cong, rồi kết hợp với xác suất từ mạng ảnh. Để tạo dự đoán ngoài từng phần, em chia 743 ca thẩm định thành năm phần. Với bài toán đo góc, em hiệu chuẩn khoảng dự đoán theo nhóm hình thái dự đoán. Nếu tách một phần tư số phim có khoảng rộng nhất, 561 phim còn lại đạt MAE 1,980°. Đây là mô phỏng chọn phim để đọc lại. Em chưa có kết quả đọc của bác sĩ cho 187 phim được tách ra.
- **Slide 12 · 5A. SAI SỐ ĐO GÓC TRÊN 748 PHIM KIỂM THỬ:** Các hàng cùng dùng 748 phim, nên em so sánh sai số theo cặp. MAE là trung bình sai số tuyệt đối và MedAE là trung vị. So với ResNet-18, mô hình thác giảm MAE 0,957°, với khoảng tin cậy 95% từ 0,796° đến 1,116° qua 2.000 lần lấy mẫu lại. Số phim đạt ngưỡng tăng từ 606 lên 699. Từ hai mạng ZoomFPN đến tổ hợp cuối chỉ thêm hai phim. Wilcoxon cho p bằng 0,9936, chưa cho thấy cải thiện rõ về sai số tuyệt đối. Cột p trong bảng trả lời câu hỏi khác, liệu sai lệch có thay đổi theo độ lớn của góc hay không.
- **Slide 13 · 5B. ĐỘ ĐỒNG THUẬN VỚI GÓC THAM CHIẾU:** Ở biểu đồ trái, sai lệch được tính bằng dự đoán trừ tham chiếu. Sai lệch dương và âm có thể bù nhau nên độ chệch gần 0 chưa đủ để kết luận hai cách đo tương đương. Hai giới hạn đồng thuận vẫn vượt ±5°. Hệ số góc Passing–Bablok có khoảng tin cậy chứa 1. Em cũng thử dùng C6 khi C7 khó quan sát. Trên cùng 374 phim dưới trung vị độ rõ C7, cách này có MAE 3,48°, cao hơn 2,27° của C2–C7 sau hiệu chỉnh. Độ rõ thấp không đồng nghĩa tất cả các phim đều bị vai che.
- **Slide 14 · 5C. PHÂN LOẠI HÌNH THÁI VÀ ĐỘ BỀN KHI ẢNH THAY ĐỔI:** Mô hình cuối nhận đúng 621 phim. Trong 149 phim chữ S, có 85 phim đúng, 34 phim bị xếp thành cổ thẳng, 28 phim thành ưỡn và 2 phim thành gù. Phép thử bên phải gồm một điều kiện gốc và chín biến đổi. Khi xoay ±10°, MAE tăng 0,088°. Nhiễu Gaussian mạnh gây mức tăng lớn nhất. Mô hình cải thiện ở cả 14 phân nhóm so với tuần 11, nhưng sai số giữa bốn hình thái vẫn khác nhau theo kiểm định Kruskal–Wallis. Nhóm gù có MAE cao nhất, 3,029°.
- **Slide 15 · 5D. ĐỐI CHIẾU VỚI CÁC NGHIÊN CỨU ĐÃ CÔNG BỐ:** Radimský báo cáo MAE 2,447° trên Atlas. Kết quả của em thấp hơn 0,329° về số học. Phóng đại có thể giúp định vị bờ C7, nhưng chưa xác nhận hai nghiên cứu dùng cùng tập kiểm thử. Fujimori dùng kiểm định chéo năm phần. Zhu gộp sai số theo góc tròn. Nakarai có 79 phim từ cơ sở khác, còn em mới kiểm tra nội bộ. Kannan dùng nhóm đối chứng CSXA và nhóm bệnh F1000 để nhận diện thoái hóa. Vì vậy không thể xếp hạng trực tiếp độ chính xác giữa hai bài toán.
- **Slide 16 · 6A. SHAP CHO BIẾT MÔ HÌNH DỰA VÀO THÔNG TIN NÀO?:** Ở biểu đồ trái, hai nhánh phóng đại chiếm 6,9856° trong tổng 9,6166° giá trị SHAP tuyệt đối trung bình. Tỷ lệ 72,6% mô tả mức đóng góp vào dự đoán, không phải phần trăm sai số giảm. Khi bỏ hai nhánh và tối ưu lại trọng số, MAE tăng 0,190°. Ở biểu đồ giữa, em dùng hồi quy logistic đạt độ chính xác 80,88% để xếp hạng biến. C5 đứng đầu toàn bộ bốn lớp, còn C4 đứng đầu riêng cho chữ S. Em kiểm tra tiếp kết quả này bằng việc huấn luyện lại.
- **Slide 17 · 6B. PHÂN LOẠI KHI CHỈ GIỮ 8 TRONG 26 ĐẶC TRƯNG:** Em dùng cùng 3.471 ca huấn luyện, hai bản tăng cường cho mỗi ca và 748 phim kiểm thử. Trọng số của HGB là 0,225, của MLP là 0,775. Khi bỏ G6, F1 chữ S giảm còn 44,26%. Khi chỉ giữ G1 và G6, mô hình nhận đúng 623 phim thay vì 618 phim với đủ 26 biến. Độ chính xác đạt 83,29% và F1 chữ S đạt 63,80%. Bỏ riêng G5 cũng đạt 83,29% nhưng F1 chữ S là 63,00%. Kết quả này gợi ý có thể giảm số biến. Em cần kiểm tra trên dữ liệu mới trước khi quyết định.
- **Slide 18 · KẾT LUẬN VÀ GIỚI HẠN NGHIÊN CỨU:** Có hai kết quả em muốn nhấn mạnh. Thứ nhất, mô hình đo góc giảm MAE gần một độ so với ban đầu nhưng vẫn còn 49 phim lệch trên 5°. Thứ hai, thông tin về vị trí C3 đến C6 giúp nhận ra hình thái chữ S. Bộ tám biến là thử nghiệm bổ sung riêng cho nhánh hình học. Mức 83,02% vẫn là kết quả của mô hình xếp chồng đã đánh giá. Em đã xem kết quả trên cùng 748 phim nhiều lần nên bước tiếp theo là cố định cấu hình, thử trên phim từ cơ sở khác và đối chiếu với người đọc độc lập.
- **Slide 19 · TỶ LỆ ĐÓNG GÓP CÁ NHÂN:** Đây là bài tập lớn cá nhân. Em là Phạm Tuấn Dũng, mã số sinh viên 202414489, thực hiện 100% công việc từ xử lý dữ liệu, huấn luyện mô hình và kiểm tra kết quả đến viết báo cáo.
- **Slide 20 · Lời cảm ơn và hỏi đáp:** Em xin cảm ơn thầy và các bạn đã lắng nghe. Em xin nhận góp ý để hoàn thiện báo cáo.

### 8.2. Sáu câu hỏi dự phòng

1. **Khi kiểm thử, khung cắt có lấy từ tệp JSON không?**  
   Mô hình định vị trên toàn ảnh trước rồi dùng mốc dự đoán để xác định khung cắt. Em dùng mốc tham chiếu để đánh giá độ chính xác và phân tích lỗi.
2. **Vì sao có hai mức F1 chữ S khi chỉ xét góc Cobb?**  
   Mức `12,15%` thuộc hồi quy logistic với một góc tham chiếu. Mức `17,82%` thuộc `HGB` và `MLP` với hai biến `G1`, gồm góc dự đoán và góc tính từ mốc dự đoán.
3. **Bỏ `G5` có chứng minh nhóm này gây nhiễu không?**  
   Chưa. `G5` gồm năm biến về cung vùng và hướng cong. Khi bỏ `G5`, còn `21` biến và độ chính xác tăng `0,67 điểm phần trăm`. Cấu hình tám biến `G1 + G6` cũng đạt `83,29%`, nhưng có `F1 chữ S` `63,80%` so với `63,00%` khi bỏ `G5`. Cần đánh giá lại trên tập mới.
4. **Vì sao không chỉ hiệu chỉnh tuyến tính dự đoán toàn ảnh?**  
   Trong phép thử riêng ở tuần 12, `MAE` của tổ hợp có trọng số là `2,5966°` trước hiệu chỉnh và `2,5977°` sau hồi quy bình phương tối thiểu. Hiệu chỉnh toàn cục không giải quyết được việc xác định sai bờ xương trên từng phim.
5. **Tổ hợp cuối có tốt hơn `Dual-ZoomFPN` không?**  
   Chênh lệch `MAE` là `0,001°`, `KTC 95%` từ `−0,026°` đến `0,030°`, `Wilcoxon p = 0,9936`. Chưa thấy lợi ích rõ về `MAE`. Dù chỉ dùng đầu ra `ZoomFPN` để tính góc, vẫn cần giai đoạn đầu để cắt ảnh.
6. **Hệ số góc `0,994` có đủ chứng minh hai cách đo tương đương không?**  
   Chưa đủ. `KTC 95%` từ `0,978` đến `1,010` chứa `1`. Hai giới hạn đồng thuận vẫn vượt `±5°`. Cần quy định trước ngưỡng tương đương và đánh giá trên dữ liệu độc lập.

---

## PHỤ LỤC: CHỈ MỤC TOÀN BỘ BẢNG BIỂU & ĐỒ THỊ (`C:/HUST/PPTK/outputs/`)

- **Bảng 1–5 (Tuần 8–10):** `table1_demographics`, `table2_week2_baseline`, `table3_week3_loss_ablation`, `table4_week3_backbones_ensemble`, `table5_week3_subgroup_error` (`fig1`–`fig9`).
- **Bảng 6–8 (Tuần 11):** `table6_week4_test_benchmark`, `table7_week4_biostats_reliability`, `table8_week4_test_subgroups` (`fig10`–`fig12`).
- **Bảng 9–12 (Tuần 12):** `table9_week5_xai_localization`, `table10_week5_outlier_audit`, `table11_week5_uncertainty_referral`, `table12_week5_posthoc_calibration` (`fig13`–`fig16`).
- **Bảng 13–16 (Tuần 13):** `table13_week6_landmark_localization`, `table14_week6_paradigm_comparison`, `table15_week6_outlier_rescue`, `table16_week6_conformal_intervals` (`fig17`–`fig20`).
- **Bảng 17–20B (Tuần 14):** `table17_week7_cascade_landmarks`, `table18_week7_grand_cobb_benchmark`, `table19/19b_week7_morphology_and_c2c6`, `table20/20b_week7_mondrian_conformal_and_triage` (`fig21`–`fig24`).
- **Bảng 21–24 (Tuần 15):** `table21_week8_morphology_stacking`, `table22_week8_clinical_stress_test`, `table23_week8_final_biostats_ci`, `table24_week8_subgroup_fairness` (`fig25`–`fig28`).
- **Bảng 25A–25D & bổ sung (`SHAP` & loại biến):** [`table25_bonus_shap_feature_ablation.csv`](../../outputs/tables/table25_bonus_shap_feature_ablation.csv) · [`table25b_bonus_cascade_shap_loo.csv`](../../outputs/tables/table25b_bonus_cascade_shap_loo.csv) · [`table25c_bonus_holistic_shap_loo.csv`](../../outputs/tables/table25c_bonus_holistic_shap_loo.csv) · [`table25d_bonus_26biomech_shap_ranks.csv`](../../outputs/tables/table25d_bonus_26biomech_shap_ranks.csv) · [`Doi_chieu_G1_G6.csv`](../TongKet/Doi_chieu_G1_G6.csv) · [`fig29_bonus_shap_and_feature_ablation.png`](../../outputs/figures/fig29_bonus_shap_and_feature_ablation.png).
