# Nhật ký prompt

Ghi prompt quan trọng và lý do dùng. Nếu không dùng AI, ghi dòng: "Không sử dụng công cụ AI tạo sinh."

| Ngày | Công cụ | Prompt | Mục đích | Đầu ra đã dùng | Cách kiểm chứng |
|---|---|---|---|---|---|
| 2026-12-29 | Trợ lý lập trình AI (Antigravity / Gemini) | "Hãy đọc link git fossbk-spec/bsds-project-template và sắp xếp thư mục như git cho tôi" | Tái cấu trúc kho mã theo chuẩn BSDS mốc M4, giữ nguyên dữ liệu cục bộ trong `data/raw/`, điền biểu mẫu từ báo cáo CSXA đã có và tạo notebook kiểm chứng | Khung thư mục chuẩn, các tệp kiểm tra nguyên văn từ template, `data/processed/test_paired_predictions.csv`, `data/data_dictionary.csv`, `data/manifest.yml`, 3 notebook `01`–`03`, `docs/01`–`08`, `claims/claim_register.csv`, `reports/final_report.md`, `reports/progress/M1`–`M4.md` | Xác nhận bằng `python run.py hygiene`, `python run.py test`, `python run.py check M4 --strict` và đối chiếu số liệu CSV gốc với `reports/Ra_soat_PPTK_CSXA.md` |
