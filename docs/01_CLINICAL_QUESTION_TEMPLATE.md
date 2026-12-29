# 01. Câu hỏi lâm sàng

> Ví dụ đã điền: [01_CLINICAL_QUESTION_TEMPLATE.md](https://github.com/fossbk-spec/bsds-project-template/blob/example/docs/01_CLINICAL_QUESTION_TEMPLATE.md)

| Mục đích | Chuyển vấn đề y sinh thành câu hỏi trả lời được |
|---|---|
| Chuẩn đầu ra | CLO1 |
| Hạn | Ý tưởng M1 (tuần 4); hoàn thiện M2 (tuần 8) |

## Bối cảnh

**Bối cảnh** (thực trạng y tế hoặc kỹ thuật và khoảng trống tri thức)

Góc Cobb C2–C7 trên ảnh X-quang nghiêng cột sống cổ là chỉ số chuẩn thường quy để đánh giá độ cong và theo dõi biến dạng cột sống cổ. Đo thủ công tốn thời gian và chịu ảnh hưởng của độ biến thiên giữa/trong người đọc, đặc biệt khi bản đáy dưới C7 bị bóng vai che khuất hoặc bệnh nhân gù cổ nặng. Các mô hình hồi quy hộp đen toàn ảnh (như ResNet-18 MSE) thường gặp sai số lớn ở các góc cực trị và thiếu thông tin định vị giải phẫu để bác sĩ kiểm chứng.

**Các bên liên quan** (ai hưởng lợi hoặc chịu tác động)

Bác sĩ chẩn đoán hình ảnh và ngoại thần kinh/chấn thương chỉnh hình cột sống (người đọc phim và ra quyết định lâm sàng), bệnh nhân chụp X-quang cột sống cổ (người chịu tác động trực tiếp nếu sai số đo vượt ngưỡng lâm sàng), và nhóm nghiên cứu khoa học dữ liệu y sinh.

## Câu hỏi

**Quần thể** (đối tượng và tiêu chí chọn, loại)

Ảnh X-quang nghiêng cột sống cổ thuộc bộ dữ liệu mở CSXA (Ran et al., *Scientific Data* 2024). Từ `5.000` hồ sơ gốc, chọn `4.962` hồ sơ có đủ ảnh PNG và nhãn hình thái hợp lệ thuộc 4 nhóm (`Lordosis`, `Straight`, `S-shaped`, `Kyphosis`); loại `37` hồ sơ thiếu tệp ảnh và `1` hồ sơ thiếu nhãn/nhóm `Others`. Phân tích suy diễn chính thực hiện trên tập kiểm thử nội bộ phân tầng `N = 748`.

**Can thiệp hoặc phơi nhiễm** (PICO hoặc PECO; phép đo mới nếu là nghiên cứu đo lường)

Phép đo mới: hệ thống thác đa giai đoạn định vị giải phẫu 23 mốc xương kết hợp hồi quy góc Cobb C2–C7 (**Cascade**, dự đoán trước hiệu chỉnh tuyến tính).

**So sánh** (nhóm hoặc phương pháp tham chiếu)

(1) Mô hình hồi quy trực tiếp toàn ảnh đường cơ sở (**ResNet-18 MSE**) để lượng hóa mức cải thiện sai số ghép cặp; và (2) **giá trị góc Cobb C2–C7 tham chiếu** do bác sĩ đo trong bộ dữ liệu CSXA để đánh giá mức độ đồng thuận phương pháp đo.

**Kết cục** (biến đo, đơn vị, thời điểm)

- Kết cục chính: chênh lệch sai số tuyệt đối ghép cặp `|e_ResNet18| − |e_Cascade|` (độ, `°`) trên cùng một ảnh X-quang (sai số = dự đoán − tham chiếu).
- Kết cục phụ: chênh lệch tỷ lệ ca đạt ngưỡng lâm sàng `|sai số| ≤ 5°` (%), độ lệch trung bình và giới hạn đồng thuận 95% (Bland–Altman, `°`), chỉ số `ICC(2,1)`, `Lin's CCC`, và độ phủ khoảng dự đoán CQR-Mondrian (mục tiêu 95%).

**Câu hỏi nghiên cứu** (một câu hỏi chính)

Trên cùng `748` ảnh X-quang cột sống cổ trong tập kiểm thử nội bộ của bộ dữ liệu CSXA, hệ thống Cascade giảm sai số tuyệt đối trung bình của góc Cobb C2–C7 bao nhiêu độ so với đường cơ sở ResNet-18 MSE, và sai khác từng ca so với giá trị tham chiếu lớn đến đâu?

## Giả thuyết và tác động

**Giả thuyết H0 và Ha** (nếu câu hỏi là ước lượng, nêu đại lượng cần ước lượng và ngưỡng chấp nhận)

- Với so sánh chính về sai số tuyệt đối ghép cặp: `H₀: E[|e_ResNet18| − |e_Cascade|] = 0°` so với `Hₐ: E[|e_ResNet18| − |e_Cascade|] ≠ 0°` (`α = 0,05`, hai phía). Trọng tâm chính là ước lượng điểm và KTC 95% bootstrap phi tham số (`B = 10.000`).
- Với tỷ lệ đạt ngưỡng lâm sàng `|sai số| ≤ 5°`: `H₀: P(ResNet đạt, Cascade không đạt) = P(ResNet không đạt, Cascade đạt)` (kiểm định McNemar chính xác hai phía).
- Với đánh giá đồng thuận lâm sàng: ngưỡng tham khảo `±5°` được dùng để đối chiếu giới hạn đồng thuận 95% Bland–Altman (lưu ý đây là ngưỡng thực hành thường trích dẫn, không thay thế phân tích độ phân tán từng ca).

**Tác động kỳ vọng** (kết quả giúp cải thiện điều gì, trong giới hạn nào)

Cung cấp bằng chứng định lượng trung thực về mức cải thiện sai số và các ca sai số lớn còn tồn tại của hệ thống đo góc Cobb tự động dựa trên mốc giải phẫu, giúp định hướng vai trò **hỗ trợ sàng lọc có giám sát của bác sĩ** (không thay thế phép đo thủ công cho tới khi có thẩm định ngoài mẫu đa trung tâm).

## Tiêu chí đạt

- Câu hỏi có đủ quần thể, phép đo, so sánh, kết cục.
- Giả thuyết hoặc đại lượng ước lượng kiểm tra được.

## Lỗi thường gặp

- Câu hỏi quá rộng.
- Dùng ngôn ngữ nhân quả cho thiết kế quan sát.
