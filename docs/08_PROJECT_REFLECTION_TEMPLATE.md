# 08. Tổng kết và bài học

> Ví dụ đã điền: [08_PROJECT_REFLECTION_TEMPLATE.md](https://github.com/fossbk-spec/bsds-project-template/blob/example/docs/08_PROJECT_REFLECTION_TEMPLATE.md)

| Mục đích | Nhìn lại quá trình |
|---|---|
| Chuẩn đầu ra | CLO6, CLO7 |
| Hạn | M4 (tuần 15) |

## Phản tư

**Khó khăn và cách vượt qua** (ví dụ cụ thể)

- **Sai lầm thật khi diễn giải ban đầu:** Trong các bản nháp báo cáo trước khi rà soát (`reports/Ra_soat_PPTK_CSXA.md`), nhóm từng diễn đạt quá mạnh ở một số điểm: (1) dùng cụm *"đồng nhất hoàn toàn"* khi `p > 0,05` trên bảng đặc điểm mẫu, (2) coi *"KTC 95% hệ số góc Passing–Bablok chứa 1"* là bằng chứng tương đương hoàn toàn dù `95% LoA` Bland–Altman (`[−5,84°; +5,60°]`) vẫn vượt nhẹ `±5°`, và (3) mô tả *"tự động 75% ca an toàn"* trong mô phỏng chuyển đọc mà chưa đánh giá kết cục của `187` ca bị chuyển.
- **Cách sửa:** Đối chiếu độc lập từ tệp CSV dự đoán gốc trên cùng `748` ca, bổ sung bảng 2 × 2 McNemar (ghi nhận trung thực cả `19` ca bị xấu đi), tách rõ phân tích chính và thăm dò, và hạ giọng văn kết luận tương xứng với bằng chứng thống kê thực tế.

**Quyết định sẽ làm khác** (và lý do)

- Chốt trước `docs/05_STATISTICAL_ANALYSIS_PLAN.md` và tách riêng một **tập kiểm thử khóa cứng chỉ mở duy nhất 1 lần cuối cùng** (thay vì dùng lặp tập `N = 748` qua nhiều tuần để quan sát lỗi và tinh chỉnh kiến trúc).
- Chuẩn hóa ngay từ đầu cấu trúc `data/raw/` (cô lập tệp nặng/PDF) và `src/paths.py` để tránh phát sinh đường dẫn cứng cục bộ và rủi ro lộ tệp không nên commit lên GitHub.

**Hướng phát triển** (dữ liệu, phân tích, ứng dụng)

- Thẩm định ngoài mẫu trên dữ liệu X-quang cột sống cổ đa trung tâm (khác hãng máy chụp, có bệnh nhân nẹp vít hoặc tư thế gập–duỗi).
- Thu thập nhãn độc lập từ nhiều bác sĩ để đo trực tiếp độ tin cậy liên người đọc (inter-rater reliability) làm chuẩn so sánh thực tế cho `95% LoA`.
- Cải thiện độ phủ khoảng dự đoán phân nhóm cho `Kyphosis` và kiểm tra lại cơ chế quy đổi biến `symptom` từ nhãn bệnh gốc.

## Tiêu chí đạt

- Nêu ít nhất một sai lầm thật và cách sửa.

## Lỗi thường gặp

- Viết chung chung.
