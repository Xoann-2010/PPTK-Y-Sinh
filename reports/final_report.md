# Báo cáo cuối

**Đề tài:** Đánh giá sai số và mức độ đồng thuận giữa góc Cobb C2–C7 ước lượng tự động và giá trị tham chiếu trên ảnh X-quang cột sống cổ.

## Tóm tắt

Nghiên cứu đánh giá sai số đo và mức độ đồng thuận của hệ thống thác đa giai đoạn định vị giải phẫu (**Cascade**, dự đoán trước hiệu chỉnh tuyến tính) so với mô hình hồi quy trực tiếp toàn ảnh (**ResNet-18 MSE**) và giá trị góc Cobb C2–C7 tham chiếu trên bộ dữ liệu mở **Cervical Spine X-ray Atlas (CSXA)**. Từ `5.000` hồ sơ gốc, giữ lại `4.962` hồ sơ hợp lệ (phân chia phân tầng 70/15/15 với `seed = 42`: Train `3.471`, Validation `743`, tập kiểm thử nội bộ `748`). Trên cùng `748` ca kiểm thử nội bộ, **Cascade** đạt `MAE = 2,118°` (KTC 95% `[1,980°; 2,267°]`) và `MedAE = 1,568°` (`[1,472°; 1,707°]`), giảm trung bình **`0,957°`** (KTC 95% bootstrap `[0,797°; 1,113°]`, Wilcoxon `p ≈ 1,97 × 10⁻²⁷`) so với **ResNet-18 MSE** (`MAE = 3,075°`). Tỷ lệ ca `|sai số| ≤ 5°` tăng từ `606/748 (81,02%)` lên `699/748 (93,45%)` (`+12,43` điểm %, McNemar chính xác `p ≈ 3,11 × 10⁻¹⁷`). Mặc dù độ lệch trung bình Bland–Altman gần 0 (`−0,119°`) và `ICC(2,1) = 0,9712`, giới hạn đồng thuận 95% (`[−5,84°; +5,60°]`) vẫn vượt nhẹ ngưỡng tham khảo `±5°` và còn `49` ca sai số vượt `5°`. Do đó, hệ thống phù hợp ở vai trò công cụ hỗ trợ sàng lọc dưới giám sát của bác sĩ và cần thẩm định ngoài mẫu đa trung tâm trước khi triển khai lâm sàng.

## Đặt vấn đề

Góc Cobb C2–C7 trên ảnh X-quang nghiêng cột sống cổ là tham số cốt lõi để định lượng độ cong và đánh giá biến dạng cột sống cổ. Đo thủ công phụ thuộc kinh nghiệm người đọc, đặc biệt khi bản đáy dưới C7 bị bóng vai che khuất hoặc bệnh nhân gù cổ nặng (Marques et al., 2020; Zhang et al., 2019). Các mô hình học sâu hồi quy trực tiếp toàn ảnh dù tự động hóa được phép đo nhưng thường bị co kéo về trung bình ở các góc cực trị và thiếu khả năng truy vết giải phẫu (Jin et al., 2022; Zhu et al., 2025).

**Câu hỏi nghiên cứu chính** (tính chất thăm dò sau chuỗi thực nghiệm đa tuần): Trên cùng `748` ảnh X-quang cột sống cổ trong tập kiểm thử nội bộ CSXA, hệ thống **Cascade** giảm sai số tuyệt đối trung bình góc Cobb C2–C7 bao nhiêu độ so với đường cơ sở **ResNet-18 MSE**? **Câu hỏi phụ:** Mức độ đồng thuận và sai khác từng ca giữa **Cascade** và giá trị tham chiếu lớn đến đâu?

## Phương pháp

### Dữ liệu và thiết kế

Sử dụng bộ dữ liệu mở **CSXA** (Ran et al., 2024; DOI: `10.1038/s41597-024-03383-0`, ScienceDB: `10.57760/sciencedb.15391`, giấy phép CC BY 4.0). Quy trình làm sạch (`src/parse_real_csxa.py`) loại `37` hồ sơ thiếu tệp ảnh PNG và `1` hồ sơ thuộc nhóm hình thái ngoài phạm vi/thiếu nhãn, thu được `4.962` hồ sơ không thiếu dữ liệu (`Lordosis`, `Straight`, `S-shaped`, `Kyphosis`). Dữ liệu được chia phân tầng theo hình thái (`seed = 42`, `src/split_dataset.py`) thành `Train = 3.471`, `Val = 743`, và tập kiểm thử nội bộ `Test = 748`. Mã `patient_id` được sinh theo số thứ tự hồ sơ; cả `4.962` mã và tên tệp ảnh đều không trùng lặp.

### Hai phép đo so sánh và phân tích thống kê

Trên cùng `748` ca kiểm thử nội bộ (`data/processed/test_paired_predictions.csv`), đối chiếu:
- **ResNet-18 MSE:** đường cơ sở hồi quy trực tiếp toàn ảnh.
- **Cascade (trước hiệu chỉnh Passing–Bablok):** hệ thống thác đa giai đoạn định vị 23 mốc giải phẫu kết hợp hồi quy góc Cobb C2–C7.

Quy ước `sai số = dự đoán − giá trị tham chiếu`, chênh lệch ghép cặp `d = |e_ResNet18| − |e_Cascade|`. Phân tích thống kê tái lập hoàn toàn trong `notebooks/03_inference.ipynb` (`np.random.default_rng(42)`, `B = 10.000` bootstrap phi tham số theo cặp):
- Ước lượng điểm và KTC 95% phân vị cho trung bình `d`, `MAE` và `MedAE` của `Cascade`; kiểm định bổ trợ Wilcoxon signed-rank hai phía trên cặp sai số tuyệt đối.
- Bảng chéo 2 × 2 và kiểm định McNemar chính xác hai phía cho ngưỡng lâm sàng `|sai số| ≤ 5°`.
- Phân tích đồng thuận Bland–Altman (bias, 95% LoA = `bias ± 1,96 SD`), kiểm tra độ dốc sai số tỷ lệ, hệ số tương quan nội lớp `ICC(2,1)` (Koo & Li, 2016) và `Lin's CCC` (Bland & Altman, 1986).
- Đánh giá phân nhóm thăm dò trên `Kyphosis` (`n = 77`) và độ phủ khoảng dự đoán CQR-Mondrian (mục tiêu 95%).

## Kết quả

### 1. So sánh ghép cặp `Cascade` so với `ResNet-18 MSE` (`N = 748`)

| Chỉ số | ResNet-18 MSE | Cascade | Ghi chú / KTC 95% |
|---|---:|---:|---|
| **MAE (°)** | `3,075` | **`2,118`** | KTC 95% Cascade: `[1,980°; 2,267°]` |
| **MedAE (°)** | `2,538` | **`1,568`** | KTC 95% Cascade: `[1,472°; 1,707°]` |
| **Đạt ngưỡng `|e| ≤ 5°`** | `606/748 (81,02%)` | **`699/748 (93,45%)`** | Tăng ròng `+12,43 điểm %` (`93/748`) |
| **Độ lệch trung bình (Bias, °)** | `−0,272` | **`−0,119`** | Gần 0 |
| **95% LoA Bland–Altman (°)** | `[−7,95; +7,41]` | **`[−5,84; +5,60]`** | Thu hẹp nhưng vẫn vượt `±5°` |

Chênh lệch sai số tuyệt đối ghép cặp trung bình là **`0,957°`**, KTC 95% bootstrap **`[0,797°; 1,113°]`** (kiểm định Wilcoxon signed-rank hai phía `p ≈ 1,97 × 10⁻²⁷`). Với ngưỡng `±5°`, bảng 2 × 2 ghi nhận `587` ca cùng đạt ngưỡng, **`112` ca cải thiện** (từ `> 5°` xuống `≤ 5°`), **`19` ca xấu đi** (từ `≤ 5°` lên `> 5°`), và `30` ca cùng vượt ngưỡng (McNemar chính xác hai phía trên `131` cặp bất đồng: **`p ≈ 3,11 × 10⁻¹⁷`**).

![So sánh ghép cặp và biểu đồ Bland–Altman](figures/bsds_bland_altman_paired_comparison.png)

### 2. Mức độ đồng thuận và phân tích phân nhóm

Biểu đồ Bland–Altman cho thấy độ lệch trung bình của `Cascade` là `−0,119°` (`SD = 2,92°`), không phát hiện xu hướng sai số tỷ lệ có ý nghĩa thống kê (`slope = −0,01183`, `p = 0,1809`). Các chỉ số tương hợp bổ trợ đạt `ICC(2,1) = 0,9712` và `Lin's CCC = 0,9712`. Tuy vậy, vẫn có `49/748` ca (`6,55%`) có sai số tuyệt đối vượt `5°` và giới hạn đồng thuận 95% là **`[−5,84°; +5,60°]`**, nằm ngoài ngưỡng tham khảo `±5°`.

Trên phân nhóm khó **`Kyphosis` (`n = 77`)**, `MAE` của `Cascade` là **`3,029°`** (cao hơn mặt bằng chung `2,118°`). Với khoảng dự đoán CQR-Mondrian mục tiêu `95%`, độ phủ thực tế toàn mẫu đạt **`722/748 (96,52%)`**, nhưng riêng nhóm `Kyphosis` chỉ đạt **`70/77 (90,91%)`**. Ngoài ra, khi so riêng `Cascade` cuối với nhánh đơn lẻ `Dual-ZoomFPN`, mức giảm `MAE` chỉ là `0,001°` (KTC 95% `[−0,026°; +0,030°]`; xem `outputs/tables/table23_week8_final_biostats_ci.md`).

## Bàn luận

Kết quả cho thấy việc chuyển từ hồi quy trực tiếp toàn ảnh sang kiến trúc định vị 23 mốc giải phẫu giúp giảm rõ rệt sai số trung bình (`−0,957°`) và thu hẹp phân tán sai khác trên tập kiểm thử nội bộ CSXA, phù hợp với xu hướng y văn về mô hình mốc xương (Yeh et al., 2021; Fujimori et al., 2022; Zhang et al., 2024).

Tuy nhiên, nghiên cứu cần nhấn mạnh bốn hạn chế then chốt theo tinh thần báo cáo minh bạch TRIPOD+AI (Collins et al., 2024) và thẩm định ngoại lai (Nakarai et al., 2025):

1. **Giới hạn thiết kế tập kiểm thử:** Tập `N = 748` được đánh giá lặp lại qua nhiều tuần phát triển mô hình, và câu hỏi chính được chốt sau khi xem kết quả (tính thăm dò). Do đó KTC 95% bootstrap chưa phản ánh bất định chọn mô hình và cần kiểm định trên tập dữ liệu đa trung tâm độc lập.
2. **Không đồng nghĩa tương đương lâm sàng hoàn toàn:** `95% LoA = [−5,84°; +5,60°]` vẫn vượt nhẹ `±5°` và `19` ca từng đạt chuẩn với `ResNet-18 MSE` lại trượt ngưỡng với `Cascade`. Hơn nữa, dữ liệu chỉ có một nhãn tham chiếu duy nhất nên không suy ra được độ lặp lại giữa hai bác sĩ.
3. **Đóng góp thành phần & phân nhóm nhỏ:** Chưa có bằng chứng rõ về lợi ích tăng thêm của bước tổ hợp cuối so với nhánh `Dual-ZoomFPN` đơn lẻ (`ΔMAE = 0,001°`). Nhóm `Kyphosis` (`n = 77`) có độ phủ thấp hơn `95%` và nhóm `Asymptomatic` (`n = 23`) quá nhỏ để kết luận công bằng chắc chắn.
4. **Đạo đức và an toàn:** Dữ liệu mở CSXA đã ẩn danh (CC BY 4.0); ảnh thô được giữ ngoài GitHub. Khi ứng dụng thực tế, công cụ chỉ nên hỗ trợ sàng lọc tham khảo dưới sự kiểm chứng của bác sĩ chuyên khoa.

## Tài liệu tham khảo

1. Ran Y, et al. A high-quality dataset featuring classified and annotated cervical spine X-ray atlas. *Scientific Data*. 2024;11:625. DOI: https://doi.org/10.1038/s41597-024-03383-0
2. Ran Y, et al. CSXA dataset repository. *Science Data Bank*. 2024. DOI: https://doi.org/10.57760/sciencedb.15391
3. Bland JM, Altman DG. Statistical methods for assessing agreement between two methods of clinical measurement. *The Lancet*. 1986;327(8476):307–310. DOI: https://doi.org/10.1016/S0140-6736(86)90837-8
4. Koo TK, Li MY. A guideline of selecting and reporting intraclass correlation coefficients for reliability research. *Journal of Chiropractic Medicine*. 2016;15(2):155–163. DOI: https://doi.org/10.1016/j.jcm.2016.02.012
5. Marques C, et al. Accuracy and reliability of X-ray measurements in the cervical spine. *Asian Spine Journal*. 2020;14(2):169–176. DOI: https://doi.org/10.31616/asj.2019.0069
6. Zhang Y, et al. Can C2–6 Cobb angle replace C2–7 Cobb angle? *Spine*. 2019;44(4):240–245. DOI: https://doi.org/10.1097/BRS.0000000000002795
7. Jin C, et al. A review of the methods on Cobb angle measurements for spinal curvature. *Sensors*. 2022;22(9):3258. DOI: https://doi.org/10.3390/s22093258
8. Fujimori T, et al. Development of artificial intelligence for automated measurement of cervical lordosis on lateral radiographs. *Scientific Reports*. 2022;12:15715. DOI: https://doi.org/10.1038/s41598-022-19914-x
9. Yeh YC, et al. Deep learning approach for automatic landmark detection and alignment analysis in whole-spine lateral radiographs. *Scientific Reports*. 2021;11:7618. DOI: https://doi.org/10.1038/s41598-021-87141-x
10. Nakarai H, et al. Automatic calculation of cervical spine parameters using deep learning: Development and validation on an external dataset. *Global Spine Journal*. 2025;15. DOI: https://doi.org/10.1177/21925682231205352
11. Zhu H, et al. Deep learning in Cobb angle automated measurement on X-rays: A systematic review and meta-analysis. *Spine Deformity*. 2025. DOI: https://doi.org/10.1007/s43390-024-00954-4
12. Zhang K, et al. A dual coordinate system vertebra landmark detection network with sparse-to-dense vertebral line interpolation. *Bioengineering*. 2024;11(1):101. DOI: https://doi.org/10.3390/bioengineering11010101
13. Collins GS, et al. TRIPOD+AI statement: Updated guidance for reporting clinical prediction models. *BMJ*. 2024;385:e078378. DOI: https://doi.org/10.1136/bmj-2023-078378
