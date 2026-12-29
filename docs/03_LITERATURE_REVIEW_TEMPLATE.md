# 03. Tổng quan y văn

> Ví dụ đã điền: [03_LITERATURE_REVIEW_TEMPLATE.md](https://github.com/fossbk-spec/bsds-project-template/blob/example/docs/03_LITERATURE_REVIEW_TEMPLATE.md)

| Mục đích | Tổng hợp bằng chứng với trích dẫn đã kiểm chứng |
|---|---|
| Chuẩn đầu ra | CLO1, CLO7 |
| Hạn | M2 (tuần 8) |

## Tìm kiếm

**Chiến lược tìm kiếm** (từ khoá, toán tử Boolean, cơ sở dữ liệu, ngày tìm)

Tìm kiếm trên PubMed, Crossref, Google Scholar và kho tạp chí *Scientific Data* / *The Spine Journal* / *Spine* trong giai đoạn thực hiện đề tài (cập nhật lần cuối tháng 12/2026) với các cụm từ khóa: `("cervical spine" OR "C2-C7") AND ("Cobb angle" OR "cervical lordosis") AND ("deep learning" OR "landmark detection" OR "automated measurement")`, kết hợp tìm kiếm các chuẩn thống kê đồng thuận và báo cáo mô hình lâm sàng (`"Bland-Altman"`, `"intraclass correlation"`, `"TRIPOD+AI"`).

**Công cụ AI đã dùng** (công cụ, mục đích; ghi vào prompts/)

Chỉ sử dụng trợ lý AI để hỗ trợ sắp xếp bảng tổng hợp và định dạng trích dẫn BibTeX/Markdown từ danh sách tài liệu do nhóm thu thập cục bộ (ghi nhận tại `docs/AI_USAGE_DECLARATION.md` và `prompts/PROMPT_LOG.md`). Không chấp nhận bất kỳ DOI hay số liệu nào chưa được kiểm tra trực tuyến.

**Cách kiểm chứng trích dẫn** (đối chiếu thủ công tác giả, năm, DOI, số liệu gốc)

Toàn bộ `13` DOI liệt kê dưới đây đều đã được kiểm chứng tồn tại trực tuyến thông qua Crossref API (`https://api.crossref.org/works/<DOI>`) và DOI Handle API (`https://doi.org/api/handles/<DOI>`) và đối chiếu với danh mục BibTeX của dự án.

## Bằng chứng

**Ma trận bằng chứng** (bảng: Tác giả/Năm, Thiết kế, Cỡ mẫu, Phương pháp, Kết quả chính, Hạn chế, DOI)

| Tác giả / Năm | Thiết kế / Chủ đề | Cỡ mẫu / Phạm vi | Phương pháp chính | Đóng góp / Kết quả chính | Hạn chế chính | DOI |
|---|---|---|---|---|---|---|
| Ran et al., 2024 | Bộ dữ liệu chuẩn hóa | `4.963` ảnh CSXA | Gán nhãn 23 mốc, hình thái & góc Cobb | Cung cấp atlas X-quang cổ chất lượng cao phục vụ nghiên cứu công khai | Cần thẩm định ngoại lai đa trung tâm | 10.1038/s41597-024-03383-0 |
| Ran et al., 2024 (Data) | Kho dữ liệu mở | CSXA ScienceDB | Lưu trữ PNG, JSON & Excel | Phân phối công khai theo giấy phép CC BY 4.0 | Không có sẵn mã theo dõi đa lần chụp cùng bệnh nhân | 10.57760/sciencedb.15391 |
| Bland & Altman, 1986 | Phương pháp luận thống kê | Lý thuyết phép đo | Biểu đồ sai khác & 95% LoA | Chuẩn vàng đánh giá đồng thuận giữa hai phương pháp đo lâm sàng | Cần xác định trước ngưỡng chấp nhận lâm sàng | 10.1016/S0140-6736(86)90837-8 |
| Koo & Li, 2016 | Hướng dẫn thống kê | Tổng quan ICC | Phân loại mô hình ICC(1,1)–(3,k) | Hướng dẫn chọn đúng ICC(2,1) cho độ tin cậy thỏa thuận tuyệt đối | Không thay thế giới hạn đồng thuận từng ca | 10.1016/j.jcm.2016.02.012 |
| Marques et al., 2020 | Nghiên cứu độ tin cậy | X-quang cột sống cổ | Đánh giá độ lặp lại đo thủ công | Định lượng sai số giữa/trong người đọc trên tham số cột sống cổ | Phụ thuộc chất lượng phim và kinh nghiệm người đọc | 10.31616/asj.2019.0069 |
| Zhang et al., 2019 | Đối chiếu lâm sàng | X-quang & MRI động | So sánh góc Cobb C2–6 và C2–7 | Phân tích tính thay thế của C2–6 khi bản đáy C7 bị che khuất | Thay thế C2–6 vẫn còn chênh lệch so với C2–7 | 10.1097/BRS.0000000000002795 |
| Jin et al., 2022 | Tổng quan phương pháp | Các kỹ thuật đo Cobb | Phân loại hồi quy & phát hiện mốc | Tổng hợp ưu/nhược điểm giữa hồi quy trực tiếp và phát hiện mốc xương | Chủ yếu tổng quan vẹo cột sống toàn thân | 10.3390/s22093258 |
| Fujimori et al., 2022 | Phát triển mô hình AI | X-quang cổ nghiêng | Định vị tự động góc ưỡn cổ | Chứng minh khả năng tự động hóa đo góc ưỡn cổ trên phim nghiêng | Giới hạn đánh giá trên một nguồn bệnh viện | 10.1038/s41598-022-19914-x |
| Yeh et al., 2021 | Phát triển mô hình AI | X-quang toàn cột sống | Mạng phát hiện mốc & tính góc | Xác nhận hướng tiếp cận phát hiện mốc giải phẫu dễ diễn giải hơn | Ít tối ưu riêng cho vùng C2–C7 bị che bóng vai | 10.1038/s41598-021-87141-x |
| Nakarai et al., 2025 | Thẩm định ngoại lai | Tập kiểm định độc lập | Đánh giá mô hình tự động tham số cổ | Nhấn mạnh tầm quan trọng của external validation trước triển khai | Hiệu năng có thể suy giảm khi đổi máy chụp | 10.1177/21925682231205352 |
| Zhu et al., 2025 | Tổng quan hệ thống & meta | Nhiều nghiên cứu X-quang | Meta-analysis sai số đo Cobb bằng AI | Tổng hợp mức sai số thường gặp và rủi ro sai lệch nghiên cứu | Không đồng nhất thiết kế nghiên cứu và cách báo cáo LoA | 10.1007/s43390-024-00954-4 |
| Zhang et al., 2024 | Phát triển mô hình mốc | X-quang cột sống | Hai hệ tọa độ mốc & nội suy đường | Cải thiện độ chính xác định vị đốt sống bằng ràng buộc hình học | Chưa báo cáo đầy đủ khoảng bất định theo phân nhóm | 10.3390/bioengineering11010101 |
| Collins et al., 2024 | Chuẩn báo cáo | Mô hình dự báo lâm sàng | Khung hướng dẫn TRIPOD+AI | Chuẩn hóa minh bạch dữ liệu, hiệu chuẩn, công bằng và kiểm thử | Yêu cầu ghi rõ mọi bước lặp trên tập kiểm thử | 10.1136/bmj-2023-078378 |

**Khoảng trống** (điều y văn chưa trả lời)

Nhiều công trình đo góc Cobb tự động chỉ báo cáo `MAE` hoặc hệ số tương quan `r`/`ICC` trung bình toàn mẫu mà thiếu (1) đánh giá ghép cặp có KTC 95% giữa mô hình giải phẫu và đường cơ sở hộp đen, (2) đối chiếu chặt chẽ **giới hạn đồng thuận 95% từng ca** với ngưỡng chấp nhận lâm sàng, và (3) phân tích công bằng độ phủ khoảng dự đoán trên các phân nhóm biến dạng khó như `Kyphosis`.

## Tiêu chí đạt

- 100% trích dẫn đã mở nguồn gốc để kiểm tra.
- Có DOI khi tài liệu có DOI.

## Lỗi thường gặp

- Chép trích dẫn do AI sinh ra.
- Trích số liệu từ tóm tắt mà không đọc bài.
