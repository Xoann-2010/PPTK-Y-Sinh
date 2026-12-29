# Rà soát đề tài CSXA cho môn Phương pháp thống kê dữ liệu y sinh

**Tên đề xuất — Đánh giá sai số và mức độ đồng thuận giữa góc Cobb C2–C7 ước lượng tự động và giá trị tham chiếu trên ảnh X-quang cột sống cổ.**

Giữ đề tài. Dùng báo cáo tổng kết làm nguồn số liệu và chọn một câu hỏi chính để thuyết trình. Trên cùng một ảnh, hệ thống Cascade giảm sai số tuyệt đối trung bình bao nhiêu so với ResNet-18 MSE? Câu hỏi phụ là sai khác giữa Cascade và giá trị tham chiếu lớn đến đâu ở từng ca. Đây là cách chọn trọng tâm sau khi đã xem kết quả, cần ghi rõ tính thăm dò.

## 1. Kết quả kiểm tra độc lập từ CSV

Theo báo cáo tuần 1, từ 5.000 hồ sơ loại 37 hồ sơ thiếu ảnh và 1 hồ sơ thiếu nhãn bệnh. Ba tệp train, val, test có 3.471, 743 và 748 dòng. Tổng cộng có 4.962 mã và 4.962 tên ảnh khác nhau. Mã trong src/parse_real_csxa.py được tạo từ số thứ tự. Cần dẫn tài liệu xác nhận mỗi người chỉ có một mã nếu muốn khẳng định tách theo người bệnh. Giải thích vì sao cần loại ca thiếu nhãn bệnh khi biến đích là góc Cobb.

Ghép outputs/logs/test_preds_resnet18_mse.csv và test_preds_week8_final_master.csv theo patient_id. Cả 748 mã và góc tham chiếu đều khớp data/processed/test.csv. Dùng y_w8_cascade trước hiệu chỉnh. Quy ước sai số bằng dự đoán trừ tham chiếu.

| Chỉ số | ResNet-18 MSE | Cascade |
|---|---:|---:|
| MAE | 3,075° | 2,118° |
| Độ lệch trung bình | −0,272° | −0,119° |
| Giới hạn đồng thuận 95% theo trung bình ± 1,96 SD | −7,95° đến 7,41° | −5,84° đến 5,60° |
| Số ca có sai số tuyệt đối ≤ 5° | 606/748 | 699/748 |

Với mỗi ca, lấy sai số tuyệt đối của ResNet trừ sai số tuyệt đối của Cascade. Trung bình chênh lệch là **0,957°**, KTC 95% **0,796–1,116°** khi lấy mẫu lại 748 cặp có hoàn lại 10.000 lần, NumPy default_rng(42), phân vị 2,5% và 97,5%. Bảng 23 cho 0,797–1,116°, gần trùng. KTC này giả định các ca độc lập và chưa tính bất định do chọn mô hình. Nếu kiểm định trung bình, đặt H₀ là trung bình chênh lệch bằng 0. Không gán p của Wilcoxon cho kiểm định trung bình.

| ResNet theo sai số tuyệt đối | Cascade ≤ 5° | Cascade > 5° |
|---|---:|---:|
| ≤ 5° | 587 | 19 |
| > 5° | 112 | 30 |

Tăng ròng 93/748, tức **12,43 điểm phần trăm**. McNemar chính xác hai phía dùng 131 cặp bất đồng, H₀ là xác suất chuyển theo hai chiều bằng nhau, p ≈ 3,11 × 10⁻¹⁷. Đây là kết quả phụ. Có 49 ca Cascade vẫn vượt 5°, trong đó 19 ca trước đó đạt ngưỡng.

## 2. Những chỗ cần sửa trước khi trình bày

| Vị trí | Cách sửa |
|---|---|
| Markdown tuần 1, dòng 103 và slide tuần 9 | Thay “đồng nhất hoàn toàn” bằng “chưa phát hiện khác biệt có ý nghĩa trên các biến đã xét”. Phân tầng theo hình thái khiến tỷ lệ các nhóm gần nhau theo thiết kế. p > 0,05 không loại trừ sai lệch chọn mẫu. |
| Báo cáo tổng kết, phần giao thức | Gọi là tập kiểm tra nội bộ được dùng nhiều lần từ tuần 4. Nêu rõ quyết định nào dựa trên validation và quyết định nào chịu ảnh hưởng từ việc xem lỗi test. Chưa có xác nhận ngoài mẫu độc lập mới. |
| Slide tuần 12, trang 6–7 và README | Bỏ phát biểu tương đương hai bác sĩ và đạt chuẩn chuyên gia. Nêu nguồn nhãn, số người đọc, cách tổng hợp và quy ước dấu góc. Không suy ra độ lặp lại giữa bác sĩ từ một dự đoán và một nhãn. |
| Bảng 23, Passing–Bablok và Bland–Altman | Khoảng tin cậy hệ số góc chứa 1 không chứng minh tương đương. Nếu chọn ±5° làm mức chấp nhận, cả hai giới hạn đồng thuận đều vượt mức đó. Giải thích cơ sở chọn 5°, kiểm tra phân bố sai khác, ngoại lệ và độ phân tán theo độ lớn góc. [Hướng dẫn Bland–Altman](https://pmc.ncbi.nlm.nih.gov/articles/PMC4470095/) |
| Bảng 23, dòng 7–8 | So với riêng Dual-ZoomFPN, mức giảm MAE chỉ 0,001° với KTC 95% từ −0,026° đến 0,030°. Chưa có bằng chứng rõ về lợi ích tăng thêm của bước kết hợp cuối. Trình bày cả so sánh này để người nghe đánh giá đóng góp của từng bước. |
| Slide tuần 14, trang 11 và bảng 20b | Phân tích chuyển đọc dùng mô hình đã hiệu chỉnh, MAE ban đầu 2,1418°. Sau khi chuyển 187 ca, 95,01% chỉ áp dụng cho 561 ca giữ lại. Chưa đánh giá kết cục của 187 ca chuyển. Bỏ cụm “tự động 75% ca an toàn”. |
| Bảng 24 và README | 95% là mức phủ mục tiêu. Thực tế toàn mẫu 724/748 (96,79%), nhóm Kyphosis 71/77 (92,21%). MAE nhóm này 3,029°. Tránh cam kết độ phủ 95% từng nhóm. Nhóm không triệu chứng chỉ có 23 ca. Kiểm tra lại cách quy đổi nhãn bệnh thành tình trạng triệu chứng trong mã đọc dữ liệu. |
| Bảng 23 và 24 | KTC của cùng MAE toàn mẫu lần lượt là 1,975–2,265° và 1,986–2,268°. MedAE cũng lệch 0,001°. Dùng bảng 23 xuyên suốt cho kết quả chung, ghi rõ số lần bootstrap và quy tắc làm tròn. |

## 3. Bố cục gợi ý cho 9 slide

1. Câu hỏi nghiên cứu và hình minh họa góc C2–C7 từ phần mở đầu tuần 8.
2. Sơ đồ chọn mẫu từ tuần 9, đơn vị quan sát, nguồn nhãn và ba tập dữ liệu.
3. Bảng đặc điểm mẫu rút gọn từ bảng 1, kèm phân bố góc và số ca từng hình thái.
4. Hai mô hình trên cùng 748 ca, định nghĩa sai số có dấu, sai số tuyệt đối và chênh lệch ghép cặp.
5. Biểu đồ phân bố chênh lệch ghép cặp, mức giảm MAE và KTC bootstrap. Nêu lý do lấy mẫu lại theo cặp.
6. Bảng 2 × 2 ở trên và McNemar. Giải thích 112 ca cải thiện và 19 ca xấu đi theo ngưỡng.
7. Bland–Altman của mô hình cuối từ hình 27. Phân biệt KTC của trung bình với giới hạn đồng thuận từng ca. Dùng ICC làm chỉ số bổ trợ.
8. Phân nhóm Kyphosis và so sánh với Dual-ZoomFPN. Ghi rõ đây là phân tích thăm dò. Nếu kiểm định đồng thời nhiều mô hình, xác định nhóm kiểm định và cân nhắc hiệu chỉnh Holm.
9. Kết luận và hạn chế. Đưa kiến trúc tuần 10–11, XAI tuần 13, mốc xương, phân loại và conformal tuần 14 vào phụ lục.

**Kết luận có thể dùng khi bảo vệ.** Trên 748 ca kiểm tra nội bộ, Cascade giảm MAE trung bình 0,957° so với ResNet-18 MSE. Mặc dù độ lệch trung bình gần 0, vẫn có 49 ca sai số vượt 5°. Cần đánh giá trên dữ liệu độc lập mới và đối chiếu với nhiều người đọc trước khi kết luận về khả năng thay thế phép đo thủ công.

Phạm vi rà soát gồm nội dung Markdown, các slide liên quan, mã đọc dữ liệu, bảng và dự đoán đã lưu. Các PDF không trích xuất được văn bản ở trang đầu bằng pypdf nên chưa đối chiếu từng trang. Chưa huấn luyện lại mô hình hoặc xác minh nhãn gốc từng ảnh. Đề xuất bố cục dựa trên mục tiêu môn học, chưa có thang điểm cụ thể của giảng viên.
