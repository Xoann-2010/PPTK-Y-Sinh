# 05. Kế hoạch phân tích thống kê (SAP)

> Ví dụ đã điền: [05_STATISTICAL_ANALYSIS_PLAN.md](https://github.com/fossbk-spec/bsds-project-template/blob/example/docs/05_STATISTICAL_ANALYSIS_PLAN.md)

| Mục đích | Định trước phân tích để tránh p-hacking |
|---|---|
| Chuẩn đầu ra | CLO3, CLO4, CLO5 |
| Hạn | M2 (tuần 8), **trước** phân tích chính thức; thay đổi ghi ở M3 |

## Biến và phương pháp

**Biến kết cục** (tên cột, kiểu, đơn vị)

- Biến gốc: `cobb_angle` (float, độ `°`, dương = ưỡn cổ, âm = gù cổ).
- Hai biến dự đoán trên cùng ảnh: `pred_resnet18_mse` và `pred_cascade` (float, độ `°`).
- Quy ước sai số: `e = dự đoán − cobb_angle`; sai số tuyệt đối `ae = |e|`.
- Biến kết cục chính ghép cặp: `d = |e_ResNet18| − |e_Cascade|` (float, độ `°`; giá trị dương nghĩa là Cascade giảm sai số).
- Biến kết cục phụ nhị phân: `đạt chuẩn ±5°` (`1` nếu `|e| ≤ 5°`, `0` nếu `|e| > 5°`).

**Biến giải thích và gây nhiễu** (lý do chọn)

- `curvature_type` (`Lordosis`, `Straight`, `S-shaped`, `Kyphosis`): biến phân tầng và yếu tố lâm sàng quan trọng nhất do nhóm `Kyphosis` hiếm (`~10,3%`) và dễ bị co kéo về trung bình.
- `age` (năm), `gender` (`Male`/`Female`), `symptom` (`Symptomatic`/`Asymptomatic`): dùng để kiểm tra độ ổn định/công bằng theo phân nhóm nhân khẩu học.

**Phương pháp chính** (kiểm định hoặc mô hình, cỡ hiệu ứng, khoảng tin cậy)

1. **So sánh sai số ghép cặp chính:** Báo cáo trung bình `d` kèm **KTC 95% bootstrap phi tham số theo cặp** (`B = 10.000`, `default_rng(42)`, phân vị 2,5%–97,5%). Kiểm định bổ sung hai phía bằng **Wilcoxon signed-rank** trên cặp `(|e_ResNet18|, |e_Cascade|)` (không gán `p` của Wilcoxon cho kiểm định trung bình).
2. **So sánh tỷ lệ đạt ngưỡng lâm sàng `|e| ≤ 5°`:** Lập bảng chéo 2 × 2 ghép cặp và thực hiện **kiểm định McNemar chính xác hai phía** dựa trên số cặp bất đồng.
3. **Đánh giá đồng thuận phương pháp đo của Cascade:** Biểu đồ **Bland–Altman** báo cáo độ lệch trung bình (bias), SD sai khác và **giới hạn đồng thuận 95% (`bias ± 1,96 SD`)**, kiểm tra xu hướng sai số tỷ lệ (hồi quy sai khác theo trung bình hai phép đo), kèm chỉ số bổ trợ `ICC(2,1)` và `Lin's CCC`.

**Giả định và cách kiểm tra** (độc lập, phân phối, phương sai, tỷ lệ nguy cơ)

- **Độc lập giữa các ca:** Giả định mỗi dòng trong `N = 748` là một bệnh nhân độc lập (cần ghi nhận giới hạn vì mã `patient_id` sinh từ thứ tự hồ sơ).
- **Không giả định chuẩn cho phân bố sai số tuyệt đối:** Do phân bố `|e|` lệch phải và có ngoại lai, ưu tiên bootstrap phi tham số và Wilcoxon signed-rank.
- **Giả định Bland–Altman:** Kiểm tra trực quan độ phân tán sai khác theo độ lớn góc và độ dốc hồi quy tuyến tính; kiểm tra ngoại lai vượt `±5°`.

## Cỡ mẫu và dự phòng

**Cỡ mẫu và lực kiểm định** (alpha, lực, cỡ hiệu ứng và nguồn; hoặc độ rộng khoảng tin cậy mục tiêu)

Tập kiểm thử nội bộ có sẵn cỡ mẫu **`N = 748` ca** (15% của `4.962`). Với độ lệch chuẩn của `d = |e_ResNet18| − |e_Cascade|` vào khoảng `~2,2°`, nửa độ rộng KTC 95% cho trung bình chênh lệch xấp xỉ `1,96 × 2,2 / √748 ≈ 0,16°`, đủ độ chính xác cao để ước lượng mức cải thiện lâm sàng (không tính lực kiểm định hậu nghiệm từ kết quả).

**Phân tích thay thế và độ nhạy** (phương án khi vi phạm giả định)

- Báo cáo song song `MedAE` (sai số trung vị) để chống ảnh hưởng ngoại lai.
- Kiểm tra độ phủ khoảng dự đoán CQR-Mondrian trên toàn mẫu và riêng nhóm `Kyphosis` (`n = 77`).
- Đối chiếu độ ổn định qua bảng phân nhóm nhân khẩu học và so sánh trung thực với nhánh đơn lẻ `Dual-ZoomFPN` (`outputs/tables/table23_week8_final_biostats_ci.md`).

**Đa so sánh** (cách kiểm soát)

Chỉ đặt **một câu hỏi chính duy nhất** (mức giảm `MAE` ghép cặp giữa `Cascade` và `ResNet-18 MSE`) ở mức `α = 0,05` để tránh lạm phát sai lầm loại I. Các so sánh phụ (McNemar `±5°`, phân nhóm `Kyphosis`, so sánh với `Dual-ZoomFPN` hay các mô hình trung gian) được trình bày rõ là **phân tích phụ/thăm dò**; nếu suy diễn đồng thời nhiều mô hình, cần hiệu chỉnh Holm–Bonferroni.

## Thay đổi so với kế hoạch

**Thay đổi và lý do** (ngày, nội dung, lý do; không sửa đè kế hoạch cũ)

- **2026-12-29 (tổng hợp chuyển sang chuẩn BSDS M4):** Tập trung hóa báo cáo thống kê vào phép so sánh ghép cặp trọng tâm giữa `Cascade` (trước hiệu chỉnh PB) và `ResNet-18 MSE` trên `N = 748`, đồng thời minh bạch hóa tính chất **thăm dò** do trọng tâm này được chốt sau khi nhóm đã xem kết quả thực nghiệm Tuần 1–8. Bổ sung lưu ý rằng `KTC 95%` bootstrap chưa bao gồm bất định từ bước chọn/huấn luyện mô hình.

## Tiêu chí đạt

- Phương pháp khớp thiết kế và kiểu dữ liệu.
- Thay đổi sau M2 được ghi riêng.

## Lỗi thường gặp

- Chọn kiểm định sau khi xem p-value.
- Tính lực kiểm định hậu nghiệm từ chính kết quả.
