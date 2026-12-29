# Quyết định thiết kế của mẫu

Đề cương học phần được ưu tiên khi khác sổ tay dự án.

| Điểm | Quyết định |
|---|---|
| Rubric | Dùng rubric của đề cương; đối chiếu trong `RUBRIC.md` |
| Phạm vi phân tích | Không gồm học máy, học sâu |
| Dữ liệu hạn chế truy cập hoặc nhận diện được | Chỉ commit script và manifest |
| Chế độ repo | Repo mẫu công khai; repo nhóm mặc định private |
| Mục không áp dụng | Ghi `Không áp dụng — <lý do>` |
| Thư mục `releases/` | Chỉ chứa ghi chú; gói chính thức có thể dùng thêm GitHub Releases |
| Mốc | M1–M4 ở tuần 4, 8, 12, 15 |
| Đạo đức | Sàng lọc ở M2, đầy đủ ở M4 |
| Sổ tuyên bố | Bắt buộc cỡ hiệu ứng, khoảng tin cậy hoặc mức bằng chứng; p-value chỉ bổ sung |
| Phiên bản phát hành (không bắt buộc) | `v0.5.0` giữa kỳ, `v1.0.0` cuối kỳ |

## Quyết định của nhóm

| Ngày | Quyết định | Lý do |
|---|---|---|
| 2026-12-29 | Chuẩn hóa cấu trúc kho mã theo `bsds-project-template` trực tiếp tại repo dự án, cô lập dữ liệu thô/PDF/ZIP/checkpoint `.pth`/tệp > 5 MiB vào `data/raw/` | Bảo toàn 100% tài nguyên cục bộ nhưng vẫn vượt qua kiểm tra `hygiene`, `test` và `check M4` |
| 2026-12-29 | Trọng tâm suy diễn dùng đầu ra `Cascade` trước hiệu chỉnh Passing–Bablok (`pred_cascade`) ghép cặp với `ResNet-18 MSE` trên `N = 748` | Nhất quán với bản rà soát độc lập `reports/Ra_soat_PPTK_CSXA.md`, tránh nhiễu do hiệu chỉnh hậu kỳ |
| 2026-12-29 | Giữ song song thư mục `outputs/` và đồng bộ bộ hình chuẩn vào `reports/figures/` | Không làm gãy đường dẫn của các script thực nghiệm gốc `scripts/run_week1.py`..`run_week8.py` |
| 2026-12-29 | Báo cáo rõ tính chất thăm dò của câu hỏi chính, giới hạn dùng lặp tập test nội bộ `N = 748`, và 95% LoA Bland–Altman vượt `±5°` | Đảm bảo kết luận tương xứng bằng chứng theo tinh thần `docs/AI_POLICY.md` và `RUBRIC.md` |
