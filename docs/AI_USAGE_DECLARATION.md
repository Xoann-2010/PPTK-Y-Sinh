# Khai báo sử dụng AI

> Mức được phép và nghĩa vụ kiểm chứng: [AI_POLICY.md](AI_POLICY.md). Ví dụ đã điền: [AI_USAGE_DECLARATION.md](https://github.com/fossbk-spec/bsds-project-template/blob/example/docs/AI_USAGE_DECLARATION.md)

| Công cụ và phiên bản | Ngày | Mục đích | Phần bị ảnh hưởng | Cách kiểm chứng | Sai sót đã phát hiện |
|---|---|---|---|---|---|
| Trợ lý lập trình AI (Antigravity / Gemini) | 2026-12-29 | Tổ chức lại cấu trúc thư mục theo `bsds-project-template`, tạo tệp ghép cặp CSV, 3 notebook kiểm chứng BSDS, và chuyển hóa nội dung báo cáo gốc sang các biểu mẫu M1–M4 | Cây thư mục, `README.md`, `data/data_dictionary.csv`, `data/manifest.yml`, `notebooks/01`–`03`, `docs/01`–`07`, `claims/claim_register.csv`, `reports/final_report.md`, `reports/progress/M1`–`M4.md` | Chạy `python run.py hygiene`, `python run.py data`, `python run.py analysis`, `python run.py test`, `python run.py check M4 --strict`; đối chiếu trực tiếp toàn bộ số liệu từ `data/processed/test_paired_predictions.csv` và kiểm tra trực tuyến 13 DOI qua Crossref/DOI Handle API | Phát hiện chênh lệch 0,001°–0,003° ở cận trên KTC 95% bootstrap khi thay đổi cách lấy mẫu ma trận RNG; giữ nguyên bản số thực tính ra từ `notebooks/03_inference.ipynb`. `docs/08_PROJECT_REFLECTION_TEMPLATE.md` được biên tập từ nhật ký rà soát gốc và cần sinh viên đọc duyệt lại phần diễn giải cá nhân. |

Chúng tôi chịu trách nhiệm hoàn toàn về bài nộp. Không đưa dữ liệu nhận diện được hoặc dữ liệu hạn chế truy cập vào công cụ AI.
