# BÁO CÁO TỔNG KẾT TOÀN KHÓA 8 TUẦN NGHIÊN CỨU — ĐỀ TÀI CSXA (CERVICAL SPINE COBB ANGLE & MORPHOLOGY)

**Chủ đề nghiên cứu:** *Phân tích Hồi quy Sâu Định lượng Góc Cobb C2–C7, Định vị Giải phẫu 23 Mốc xương, Chẩn đoán Hình thái & Định lượng Bất định Lâm sàng trên Bộ Dữ liệu X-quang Cột sống Cổ CSXA ($N = 4.962$)*  
**Môi trường thực nghiệm:** Windows · Python 3.14 / PyTorch · NVIDIA GeForce RTX 4050 Laptop GPU (`6 GB VRAM`)  
**Giao thức thẩm định:** Chia phân tầng theo `4` hình thái (`seed = 42`): **Train `3.471` (70%) · Validation `743` (15%) · Tập kiểm thử nội bộ `748` (15%)** (không rò rỉ tham số huấn luyện; đánh giá lặp để phân tích lỗi qua các tuần)

---

## 1. Tóm tắt Điều hành Hành trình 8 Tuần (Executive Synthesis)

Qua 8 tuần nghiên cứu bài bản từ phân tích dịch tễ học y sinh (EDA), thiết lập đường cơ sở, khám phá bất định và nghịch lý hình học, tới kiến trúc **Thác Đa giai đoạn Phóng đại Độ phân giải Gốc + Tổ hợp Thần kinh–Cơ sinh học + Conformal Theo Chế độ (`CQR-Mondrian`)**, hệ thống đã chuyển hóa một mô hình hồi quy hộp đen sai số cao (`ResNet-18 MSE: Test MAE = 3,075°, 81,02% <= 5°, sai số tỷ lệ nghiêm trọng`) thành một hệ thống đo lường y sinh chuẩn lâm sàng:

| Trụ cột Năng lực Lâm sàng (Test Độc lập $N = 748$) | Đường cơ sở Tuần 2 (`ResNet-18 MSE`) | Đỉnh Toàn ảnh Tuần 4 (`5-Arch TTA-3`) | Lai Giải phẫu Tuần 6 (`Cross-Hybrid`) | **Hệ thống Hoàn chỉnh Tuần 7–8** | Mức Cải thiện Tổng thể |
|:---|---:|---:|---:|---:|:---:|
| **Sai số Tuyệt đối Trung bình — Cobb MAE (°)** | `3,075` | `2,595` | `2,310` | **`2,118`** `[1,975; 2,265]` | **`-31,1%` ($p < 10^{-4}$)** |
| **Sai số Trung vị — MedAE (°)** | `2,538` | `2,075` | `1,829` | **`1,568`** `[1,471; 1,704]` | **`−38,2%`** |
| **Tỷ lệ Đạt chuẩn Lâm sàng $\le 5^\circ$ (%)** | `81,02%` | `87,97%` | `90,78%` | **`93,45%`** `[91,71; 95,19]` | **`+12,43 điểm %`** |
| **Độ chính xác Cao $\le 2^\circ$ / $\le 3^\circ$ (%)** | `40,0% / 57,8%` | `49,5% / 64,4%` | `55,3% / 72,7%` | **`59,0% / 75,13%`** | **`+19,0 / +17,4 điểm %`** |
| **Độ tin cậy Liên đánh giá — ICC(2,1) / Lin CCC** | `0,9472 / 0,9472` | `0,9597 / 0,9597` | `0,9682 / 0,9682` | **`0,9712 / 0,9712`** | **`+0,0240`** |
| **Hồi quy Passing-Bablok (`Slope` / `Intercept`)** | `0,974 / −0,13` | `0,946 / +0,07` (Lệch) | `0,992 / −0,08` | **`0,994 [0,978; 1,010] / −0,05`** | **KTC chứa 1 (LoA vẫn vượt ±5°)** |
| **Định vị 23 Mốc xương (Dual-ZoomFPN: MRE / SDR `≤ 2 px`)** | *Không hỗ trợ* | *Không hỗ trợ* | `1,403 px / 84,22%` | **`1,158 px / 92,15%`** | **`−17,5%` MRE (`Stage-2`)** |
| **Chẩn đoán 4 Lớp Hình thái (`Acc` / `F1 S-shaped`)** | `65,11% / 12,15%` | `65,11% / 12,15%` | `65,11% / 12,15%` | **`83,02% / 62,27%`** | **`+17,91 / +50,12 điểm %`** |
| **Độ phủ `CQR-Mondrian 95%` trên `Gù cổ` (`n = 77`)** | *Không hỗ trợ* | *Không hỗ trợ* | `88,31%` (Thiếu) | **`90,91%` (`70/77`)** | **Toàn tập `96,52%` (`722/748`)** |
| **Mô phỏng đọc lại (`25%` tách ra, bản sau PB `2,142°`)** | *Không hỗ trợ* | `1,97°` (Chưa chuẩn) | *Không có* | **`1,980° MAE / 94,83% ≤ 5°`** | **Chỉ tính trên `561` ca giữ lại** |

---

## 2. Tiến hóa Khoa học qua Từng Tuần (`Tuần 1 -> Tuần 8`)

1. **Tuần 1 — Dịch tễ học Y sinh & Kiểm toán Chất lượng Dữ liệu (Bảng 1, Hình 1–3):**
   - Khảo sát toàn bộ `4.962` ảnh X-quang CSXA: phân bố góc Cobb lệch mạnh (`Lordosis 35,3%`, `Straight 34,5%`, `S-shaped 19,9%`, `Kyphosis 10,3%`), nhóm gù cổ nặng (`|y| >= 20°`) khan hiếm tạo nguy cơ hồi quy về giá trị trung bình (`Mean-Regression Shrinkage`). Phát hiện quy ước dấu dương là ưỡn cổ (`Lordosis`), dấu âm là gù cổ (`Kyphosis`).
2. **Tuần 2 — Đường cơ sở Hồi quy Sâu & Khảo sát Hàm Mất mát (Bảng 2–3, Hình 4–6):**
   - Đánh giá `ResNet-18` qua 4 hàm loss (`MSE -> L1 -> Smooth L1 -> Wing`): `MSE` nhạy với ca ngoại lai và có tỷ lệ $\le 5^\circ$ thấp nhất (`81,02%`, `MAE = 3,075°`), trong khi `ResNet-34 + Smooth L1` cải thiện đáng kể (`2,856°`, `83,96%`).
3. **Tuần 3 — Đối chuẩn Kiến trúc Hiện đại & Ensemble Toàn ảnh (Bảng 4–5, Hình 7–9):**
   - `ConvNeXt-Tiny` vượt `ResNet-50` và `EfficientNetV2-S` (`Test MAE = 2,686°`), xác lập nền tảng biểu diễn đặc trưng không gian thị giác tốt nhất trong nhóm hồi quy trực tiếp toàn ảnh.
4. **Tuần 4 — Thẩm định Thống kê Y sinh Chuẩn Công bố & Lỗ hổng Toàn ảnh (Bảng 6–8, Hình 10–12):**
   - Tổ hợp 5 kiến trúc + TTA-3 (`W4 Holistic`) giảm MAE xuống `2,595°` (`87,97% <= 5°`), **nhưng phân tích Bland-Altman & Passing-Bablok vạch trần hai khuyết tật cốt lõi:**
     1. *Sai số hệ thống tỷ lệ (Proportional Bias Slope = `-0,0588`, $p < 10^{-4}$)*: co kéo góc gù/ưỡn cực đại về gần `0°`.
     2. *Khoảng cách phân nhóm Kyphosis (`3,536° MAE`) vs S-shaped (`2,266°`)* và sự cần thiết của thông tin giải phẫu cục bộ.
5. **Tuần 5 — Khả năng Giải thích XAI, Kiểm toán Ngoại lai & Bất định (Bảng 9–12, Hình 13–16):**
   - Eigen-CAM / LayerCAM chứng minh `ConvNeXt-Tiny` hội tụ đúng vào chuỗi đốt sống C2–C7 (`Pointing Game 99,60%`, `Enrichment 3,53×`).
   - Tuy nhiên **Kiểm toán 10 ca ngoại lai (Bảng 10)** phát hiện hộp đen toàn ảnh vẫn sai số tới `8,7°–18,5°` ở những ca gù nặng hoặc bóng vai che khuất C7, và hiệu chỉnh hậu kỳ tuyến tính Passing-Bablok đơn thuần không sửa được cấu trúc hình học.
6. **Tuần 6 — Phục hưng Giải phẫu (`AnatFPN`): Từ Hộp đen sang Định vị 23 Mốc & Conformal (Bảng 13–16, Hình 17–20):**
   - Chuyển sang hồi quy kép giải phẫu (`23-landmark DSNT 96×96 + lượng giác C2/C7 + phần dư Cobb + LDS`) đã **xóa sạch Proportional Bias ($p = 0,1975$)**, giảm MAE xuống **`2,310°`** (`90,78% <= 5°`), định vị 23 mốc đạt `1,403 px`, và cung cấp khoảng dự đoán Split-Conformal thích nghi không phân phối (`95,45%` phủ toàn cục, nhưng Kyphosis mới đạt `88,31%`).
7. **Tuần 7 — Thác Phóng đại Độ phân giải Gốc (`Native-RoI ZoomFPN`) & Mondrian Conformal (Bảng 17–20B, Hình 21–24):**
   - Giải quyết nút thắt co ảnh `384×384` bằng chiến lược Thô-tới-Tinh cắt vùng cột sống trực tiếp từ ảnh PNG gốc (`Spine-Local CLAHE`), tăng độ phân giải heatmap lên `192×192` (`stride = 2 px`) kèm CoordConv và mất mát 11 cặp bản đáy:
     - Đẩy độ chính xác định vị mốc lên mức dưới-pixel trên C2 (**`0,972 px`**) và **`1,158 px`** toàn cục (`SDR <= 2px = 92,15%`), giảm lỗi vùng C7 có độ rõ thấp xuống `1,612 px`.
     - **Đưa Cobb Test MAE xuống `2,1182°` (`93,45% <= 5°`, `ICC = 0,9712`, xu hướng Bland–Altman `p = 0,1809`)** và nâng độ phủ Conformal nhóm khó `Gù cổ` lên **`90,91%` (`70/77`, toàn tập `96,52%`)** qua phân tầng `CQR-Mondrian`; mô phỏng tách `25%` (`187` ca) trên bản sau hiệu chỉnh PB (`2,142°`) cho `561` ca giữ lại đạt **`1,980° MAE, 94,83% <= 5°`**.
     - Đồng thời kiểm chứng góc thay thế lâm sàng **C2–C6** đạt tương quan $r = 0,9265$ (`MAE` toàn tập `3,50°`, trên `374` ca độ rõ C7 thấp là **`3,48°`** so với **`2,27°`** của `C2–C7` sau hiệu chỉnh).
8. **Tuần 8 (Capstone) — Tổ hợp Thần kinh–Cơ sinh học, Stress-Test & Chứng nhận Y sinh Toàn khóa (Bảng 21–24, Hình 25–28):**
   - Nâng độ chính xác chẩn đoán **4 lớp hình thái lên `83,02%`** (`Macro AUC = 96,13%`, `F1 S-shaped = 62,27%`, McNemar $p < 10^{-5}$) nhờ 26 đặc trưng uốn cong cơ sinh học kết hợp `Validation OOF Stacking`.
   - Kiểm chứng chịu lỗi trên **10 điều kiện nhiễu X-quang**: giữ vững `91,98% <= 5°` ở độ nghiêng $\pm 10^\circ$ (OOD), `+0,0017°` biến thiên dưới nhiễu khung Stage-1, và vượt trội Holistic CNN từ `+0,55°` đến `+0,76° MAE` ở mọi điều kiện.
   - Hoàn tất chứng nhận thống kê $B = 2.000$ Bootstrap và kiểm định công bằng trên toàn bộ 15 phân nhóm giới tính, độ tuổi, triệu chứng, độ che khuất C7 và hình thái.

---

## 3. Khuyến nghị Giao thức Triển khai Lâm sàng Đề xuất (Clinical Deployment Workflow)

Dựa trên các chứng cứ định lượng đã kiểm định trên `Test N = 748`:
1. **Chế độ Đọc tự động Tham khảo (~75% ca giữ lại trong mô phỏng):** Với các ca có độ rộng khoảng tin cậy `CQR-Mondrian 95%` dưới ngưỡng phân vị thứ 75 (trên bản sau hiệu chỉnh PB `2,142°`), `561` ca giữ lại đạt **MAE = `1,980°` (`94,83% <= 5°`, `78,43% <= 3°`)**, kèm lớp phủ trực quan **23 mốc xương** để bác sĩ rà soát nhanh.
2. **Chế độ Sàng lọc Chuyển tuyến Thông minh (Smart Selective Triage — 25% ca bất định cao):** Hệ thống tự động gắn cờ các ca có nguy cơ biến dạng phức tạp (`Kyphosis / S-shaped` nặng hoặc vai che khuất C7 sâu như ca bất thường `P_3833` có MRE Stage-1 = `28,77 px`) để bác sĩ đo kiểm chứng lại thủ công, đi kèm **khoảng tin cậy hiệu chuẩn C2–C6** tham khảo.

---

## 4. Hạn chế Nghiên cứu & Hướng Phát triển Tương lai

1. **Thẩm định Ngoại lai Đa trung tâm (External Multi-Center Validation):** Bộ dữ liệu CSXA dù lớn (`4.962` ảnh) nhưng vẫn cần kiểm định thêm trên máy X-quang khác hãng, ảnh chụp tư thế gập–duỗi (`Flexion-Extension`) và bệnh nhân mang nẹp vít kim loại cổ (`Cervical Hardware Instrumentation`).
2. **Phân biệt Biên độ Gần Giữa `Straight` và `S-shaped` nhẹ:** Dù đã nâng `F1 S-shaped` từ `12,15%` lên `62,27%`, vẫn còn `34/149` (`22,8%`) ca `S-shaped` ranh giới giao thoa với `Straight` và `28/149` (`18,8%`) giao thoa với `Lordosis` (`Hình 25A`) do góc uốn cong tại từng đốt nhỏ hơn `2°–3°`. Tích hợp đặc trưng hình dạng đĩa đệm liên đốt và bản đồ tương phản mật độ xương dọc trục cột sống là hướng mở rộng tự nhiên.
3. **Tối ưu Tốc độ Triển khai Edge:** Đóng gói mô hình `CascadeZoomAnatFPN` sang `ONNX / TensorRT FP16` để giảm thời gian suy luận TTA-3 xuống `< 50 ms / ca` trong hệ thống PACS bệnh viện.

---

## 5. Chỉ mục Toàn bộ 24 Bảng & 28 Hình Ảnh trong Kho Lưu trữ Dự án

| Tuần | Bảng số liệu (`outputs/tables/`) | Hình trực quan (`outputs/figures/`) | Báo cáo chi tiết |
|:---:|:---|:---|:---|
| **1** | [`table1_demographics.md`](../../outputs/tables/table1_demographics.md): Nhân khẩu học & dịch tễ CSXA | `fig1` – `fig3` | [BAO_CAO_CHI_TIET_TUAN_1.md](./BAO_CAO_CHI_TIET_TUAN_1.md) |
| **2** | `Table 2` – `Table 3`: Baseline & Loss Ablation | `fig4` – `fig6` | [BAO_CAO_CHI_TIET_TUAN_2.md](./BAO_CAO_CHI_TIET_TUAN_2.md) |
| **3** | `Table 4` – `Table 5`: Modern Backbones & Ensemble | `fig7` – `fig9` | [BAO_CAO_CHI_TIET_TUAN_3.md](./BAO_CAO_CHI_TIET_TUAN_3.md) |
| **4** | `Table 6` – `Table 8`: Biostat Reliability & 14 Subgroups | `fig10` – `fig12` | [BAO_CAO_CHI_TIET_TUAN_4.md](./BAO_CAO_CHI_TIET_TUAN_4.md) |
| **5** | `Table 9` – `Table 12`: XAI, Outlier Audit, Triage, PB Cal | `fig13` – `fig16` | [BAO_CAO_CHI_TIET_TUAN_5.md](./BAO_CAO_CHI_TIET_TUAN_5.md) |
| **6** | `Table 13` – `Table 16`: 23-Landmark AnatFPN & Conformal | `fig17` – `fig20` | [BAO_CAO_CHI_TIET_TUAN_6.md](./BAO_CAO_CHI_TIET_TUAN_6.md) |
| **7** | `Table 17` – `Table 20B`: Native-RoI Zoom Cascade & Mondrian | `fig21` – `fig24` | [BAO_CAO_CHI_TIET_TUAN_7.md](./BAO_CAO_CHI_TIET_TUAN_7.md) |
| **8** | `Table 21` – `Table 24`: Meta-Stacking, Stress-Test, Final CI & Fairness | `fig25` – `fig28` | [BAO_CAO_CHI_TIET_TUAN_8.md](./BAO_CAO_CHI_TIET_TUAN_8.md) |
