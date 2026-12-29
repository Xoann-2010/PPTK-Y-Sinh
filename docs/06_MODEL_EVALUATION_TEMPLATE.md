# 06. Đánh giá kết quả và mô hình

> Ví dụ đã điền: [06_MODEL_EVALUATION_TEMPLATE.md](https://github.com/fossbk-spec/bsds-project-template/blob/example/docs/06_MODEL_EVALUATION_TEMPLATE.md)

| Mục đích | Đánh giá hiệu năng, bất định và rủi ro lâm sàng. Phạm vi: đồng thuận phép đo, xét nghiệm chẩn đoán, hồi quy tuyến tính, logistic, sống còn; **không gồm học máy** *(dự án áp dụng khung thống kê đồng thuận & độ bất định để thẩm định đầu ra đã huấn luyện của hai phương pháp đo tự động)* |
|---|---|
| Chuẩn đầu ra | CLO4, CLO5 |
| Hạn | Nháp M3 (tuần 12); hoàn thiện M4 |

## Hiệu năng

**Chỉ số phù hợp** (ví dụ độ chệch và giới hạn đồng thuận; Se, Sp, PPV, NPV, AUC; RMSE, R²; tỷ số nguy cơ)

Trên tập kiểm thử nội bộ ghép cặp (`N = 748`, quy ước `sai số = dự đoán − tham chiếu`, sử dụng đầu ra `Cascade` trước hiệu chỉnh tuyến tính):
- **Đường cơ sở `ResNet-18 MSE`:** `MAE = 3,075°`, `MedAE = 2,538°`, tỷ lệ `|e| ≤ 5°` là `606/748 (81,02%)`, độ lệch trung bình `−0,272°`, `95% LoA = [−7,95°; +7,41°]`.
- **Hệ thống `Cascade`:** `MAE = 2,118°`, `MedAE = 1,568°`, tỷ lệ `|e| ≤ 5°` là `699/748 (93,45%)`, độ lệch trung bình `−0,119°`, `95% LoA = [−5,84°; +5,60°]`, `ICC(2,1) = 0,9712`, `Lin's CCC = 0,9712`.
- **So sánh ghép cặp (`|e_ResNet18| − |e_Cascade|`):** giảm trung bình `0,957°`; bảng 2 × 2 ngưỡng `±5°` có `587` ca cùng đạt, `112` ca cải thiện từ `> 5°` xuống `≤ 5°`, `19` ca xấu đi từ `≤ 5°` lên `> 5°`, và `30` ca cùng vượt `5°` (tăng ròng `93/748 = +12,43 điểm %`).
- **So sánh bổ trợ với nhánh đơn lẻ `Dual-ZoomFPN`:** mức giảm `MAE` của bước tổ hợp cuối chỉ là `0,001°` (xem `outputs/tables/table23_week8_final_biostats_ci.md`), chưa chứng minh rõ lợi ích tăng thêm so với `Dual-ZoomFPN`.

**Bất định** (khoảng tin cậy 95% cho mỗi chỉ số, cách tính)

Tính bằng bootstrap phi tham số theo cặp (`B = 10.000`, `default_rng(42)`, phân vị 2,5%–97,5%) trong `notebooks/03_inference.ipynb` và `reports/results.json`:
- Mức giảm `MAE` ghép cặp: **`0,957°`**, KTC 95% **`[0,797°; 1,113°]`** (Wilcoxon signed-rank hai phía `p ≈ 1,97 × 10⁻²⁷`).
- `MAE` của `Cascade`: **`2,118°`**, KTC 95% **`[1,980°; 2,267°]`**.
- `MedAE` của `Cascade`: **`1,568°`**, KTC 95% **`[1,472°; 1,707°]`**.
- Tỷ lệ `|e| ≤ 5°` của `Cascade`: **`93,45%`**, KTC 95% **`[91,71%; 95,19%]`** (theo `table23_week8_final_biostats_ci.md`).
- Chênh lệch ghép cặp ngưỡng `±5°`: McNemar chính xác hai phía **`p ≈ 3,11 × 10⁻¹⁷`** (`131` cặp bất đồng).
- Mức giảm so với `Dual-ZoomFPN`: `0,001°`, KTC 95% `[−0,026°; +0,030°]`.

**Chẩn đoán giả định** (đồ thị, kiểm tra và kết luận)

Biểu đồ Bland–Altman (`reports/figures/bsds_bland_altman_paired_comparison.png`) cho thấy sai khác phân bố quanh `−0,119°`, không còn xu hướng sai số tỷ lệ có ý nghĩa (`slope = −0,01183`, `p = 0,1809`). Tuy nhiên, phân bố sai khác vẫn có đuôi dày với `49/748` ca (`6,55%`) vượt `±5°` và `95% LoA = [−5,84°; +5,60°]` vượt nhẹ ngưỡng `±5°`. Do đó **không kết luận tương đương hoàn toàn** chỉ dựa vào việc KTC 95% hệ số góc Passing–Bablok chứa `1`.

## Rủi ro

**Hiệu chuẩn** (với mô hình dự báo xác suất; nếu không có, ghi Không áp dụng và lý do)

Với khoảng dự đoán không phân phối `CQR-Mondrian` (mục tiêu `95%`), độ phủ thực tế toàn mẫu đạt **`722/748 (96,52%)`**, nhưng trên phân nhóm khó `Kyphosis` (`n = 77`) mới đạt **`70/77 (90,91%)`** (`MAE = 3,029°`). Vì vậy không được cam kết bảo đảm độ phủ 95% cho từng phân nhóm riêng lẻ.

**Hệ quả của sai lầm** (âm tính giả, dương tính giả hoặc sai số đo trong bối cảnh lâm sàng)

Sai số góc Cobb `> 5°` (đặc biệt ở nhóm gù cổ nặng hoặc che khuất bản đáy C7) có thể làm thay đổi phân loại mức độ biến dạng và kế hoạch theo dõi/điều trị nếu người đọc tin tưởng tuyệt đối vào con số tự động. Ngoài ra, việc `19` ca từng đạt ngưỡng `≤ 5°` với `ResNet-18 MSE` bị trượt ngưỡng ở `Cascade` nhắc nhở rằng cải thiện trung bình không đảm bảo cải thiện ở mọi cá thể.

**Giới hạn** (phạm vi không được suy rộng)

- Kết quả thu được trên tập kiểm thử nội bộ `N = 748` được đánh giá lặp qua nhiều tuần thực nghiệm; chưa có xác nhận ngoài mẫu đa trung tâm.
- Không suy ra độ lặp lại giữa hai bác sĩ từ phép so sánh một đầu ra mô hình với một nhãn tham chiếu duy nhất.
- Không áp dụng cho ảnh tư thế gập–duỗi cực đại hoặc bệnh nhân có dụng cụ cố định kim loại cổ (chưa có trong dữ liệu CSXA đã đánh giá).

## Tiêu chí đạt

- Mọi chỉ số chính có khoảng tin cậy hoặc nêu lý do không có.

## Lỗi thường gặp

- Chỉ báo p-value.
- Đánh giá mô hình trên chính dữ liệu khớp mà không nói rõ.
