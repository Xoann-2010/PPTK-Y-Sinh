# 07. Đánh giá đạo đức

> Ví dụ đã điền: [07_ETHICAL_REVIEW_TEMPLATE.md](https://github.com/fossbk-spec/bsds-project-template/blob/example/docs/07_ETHICAL_REVIEW_TEMPLATE.md)

| Mục đích | Sàng lọc sớm quyền dùng dữ liệu, rồi đánh giá đầy đủ |
|---|---|
| Chuẩn đầu ra | CLO7 |
| Hạn | Phần A: M2; phần B: M4 |

## Phần A. Sàng lọc

**Có dữ liệu về người không** (loại dữ liệu)

**Có.** Bộ dữ liệu CSXA bao gồm ảnh X-quang nghiêng cột sống cổ, tọa độ mốc giải phẫu và các biến lâm sàng cơ bản (tuổi, giới tính, phân loại độ cong, góc Cobb, trạng thái bệnh) của người bệnh.

**Quyền sử dụng và chấp thuận** (giấy phép, hội đồng đạo đức, chấp thuận tham gia)

Sử dụng bộ dữ liệu mở đã được công bố và phê duyệt đạo đức gốc trên *Scientific Data* (Ran et al., 2024, DOI: `10.1038/s41597-024-03383-0`), lưu trữ công khai tại ScienceDB (`10.57760/sciencedb.15391`) theo giấy phép **CC BY 4.0**. Dự án không thu thập dữ liệu bệnh nhân mới và tuân thủ ghi công nguồn gốc.

**Nguy cơ định danh** (biến có thể tái định danh và cách xử lý)

Tệp dữ liệu gốc đã được tác giả CSXA ẩn danh trước khi công bố. Trong kho mã này, chỉ sử dụng mã thứ tự nhân tạo `P_0001..P_5000` (không có họ tên, ngày sinh, số định danh, bệnh viện hay thông tin liên hệ). Ảnh X-quang thô, JSON, tệp Excel gốc và PDF không được đưa lên GitHub (lưu cục bộ trong `data/raw/` và chặn bằng `.gitignore`).

## Phần B. Đánh giá đầy đủ

**Riêng tư và bảo mật** (biện pháp đã thực hiện theo quy định áp dụng)

- Áp dụng nghiêm ngặt quy tắc vệ sinh kho mã (`scripts/check_hygiene.py`): chặn mọi tệp dữ liệu thô, tệp nén, PDF và tệp khóa/biến môi trường.
- Không lưu thông tin cá nhân của thành viên nhóm (họ tên, MSSV, email) hay bất kỳ dữ liệu nhận diện bệnh nhân nào trong mã nguồn, biểu mẫu hoặc Git index hiện hành.
- Các bản thảo chứa email học thuật cũ đã được cô lập hoàn toàn trong `data/raw/local_archive/` và không đưa vào nhánh theo dõi.

**Công bằng và sai lệch** (kết quả theo phân nhóm, giới hạn cỡ mẫu phân nhóm)

Theo `outputs/tables/table24_week8_subgroup_fairness.md`, sai số `MAE` của `Cascade` tương đối đồng đều theo giới tính (`Female 2,107°` vs `Male 2,142°`, Mann–Whitney `p = 0,8649`) và nhóm tuổi (Kruskal–Wallis `p = 0,6285`). Tuy nhiên, tồn tại hai giới hạn công bằng quan trọng:
1. Nhóm **`Kyphosis` (`n = 77`)** vẫn có sai số cao hơn rõ rệt (`MAE = 3,029°`) và độ phủ khoảng dự đoán CQR-Mondrian (`90,91%`) thấp hơn mức mục tiêu `95%`.
2. Nhóm **`Asymptomatic` chỉ có `23` ca** trên tập kiểm thử nội bộ nên **không đủ lực thống kê** để kết luận bình đẳng hiệu năng chắc chắn giữa người có triệu chứng và không triệu chứng.

**An toàn khi triển khai** (vai trò hỗ trợ, giám sát của người chuyên môn)

Hệ thống chỉ có vai trò **công cụ hỗ trợ đo lường tham khảo** dưới sự giám sát trực tiếp của bác sĩ chuyên khoa; mọi ca có khoảng dự đoán rộng, nghi gù cổ nặng, hoặc bản đáy C7 mờ cần được bác sĩ đo và kiểm chứng lại thủ công. Không được sử dụng kết quả của đề tài để tự động chẩn đoán hoặc thay thế quyết định lâm sàng khi chưa qua thẩm định đa trung tâm độc lập.

## Tiêu chí đạt

- Phần A hoàn thành trước khi phân tích dữ liệu về người.

## Lỗi thường gặp

- Cho rằng bỏ tên là đã ẩn danh.
- Kết luận công bằng từ phân nhóm quá nhỏ.
