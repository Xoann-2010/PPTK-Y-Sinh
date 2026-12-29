# Đánh giá sai số và mức độ đồng thuận giữa góc Cobb C2–C7 ước lượng tự động và giá trị tham chiếu trên ảnh X-quang cột sống cổ

Dự án học phần **Cơ sở Thống kê Y sinh và Khoa học Dữ liệu (BSDS)**, tổ chức theo chuẩn [bsds-project-template](https://github.com/fossbk-spec/bsds-project-template) trên bộ dữ liệu mở **Cervical Spine X-ray Atlas (CSXA)**.

> **Lưu ý dữ liệu & vệ sinh kho mã:** Dữ liệu ảnh X-quang thô (`datasets-PNG/`, `datasets-JSON/`), tệp Excel/ZIP nguồn, bộ nhớ đệm tiền xử lý, trọng số mô hình (`.pth`), tài liệu PDF và bản thảo nặng được lưu cục bộ trong `data/raw/` (bị `.gitignore` chặn) để tuân thủ nghiêm ngặt chính sách không đưa dữ liệu thô/PDF/tệp nén lên GitHub.

## 1. Mục tiêu dự án

Trên cùng một ảnh X-quang nghiêng cột sống cổ trong tập kiểm thử nội bộ (`N = 748`), dự án đánh giá hai câu hỏi trọng tâm (theo hướng thẩm định sai số và mức độ đồng thuận phép đo; tính chất thăm dò sau chuỗi thực nghiệm đa tuần):

1. **Câu hỏi chính:** Hệ thống thác đa giai đoạn định vị giải phẫu (**Cascade**) giảm sai số tuyệt đối trung bình (`MAE`) góc Cobb C2–C7 bao nhiêu độ so với đường cơ sở hồi quy trực tiếp toàn ảnh (**ResNet-18 MSE**)?
2. **Câu hỏi phụ:** Mức độ đồng thuận và sai khác từng ca giữa **Cascade** và giá trị tham chiếu của bác sĩ lớn đến đâu (độ lệch trung bình, giới hạn đồng thuận 95% Bland–Altman, tỷ lệ ca `|sai số| ≤ 5°`, độ tin cậy `ICC(2,1)`, độ phủ khoảng dự đoán Mondrian mục tiêu 95%, và hiệu năng trên nhóm khó `Kyphosis`)?

### Tóm tắt kết quả chính (Tập kiểm thử nội bộ, `N = 748`, `seed = 42`)

| Chỉ số (sai số = dự đoán − tham chiếu) | ResNet-18 MSE | Cascade (trước hiệu chỉnh PB) | Chênh lệch / Nhận định |
|---|---:|---:|---|
| **MAE (°)** | `3,075` | **`2,118`** `[1,980; 2,267]` | Giảm trung bình **`0,957°`** (`KTC 95% [0,797; 1,113]°`, Wilcoxon `p ≈ 1,97 × 10⁻²⁷`) |
| **MedAE (°)** | `2,538` | **`1,568`** `[1,472; 1,707]` | Giảm `0,970°` |
| **Số ca `|sai số| ≤ 5°`** | `606/748 (81,02%)` | **`699/748 (93,45%)`** | Tăng ròng `93/748 (+12,43 điểm %)`, McNemar chính xác `p ≈ 3,11 × 10⁻¹⁷` |
| **Độ lệch TB (Bias, °)** | `−0,272` | **`−0,119`** | Gần 0; độ dốc sai số tỷ lệ `p = 0,1809` |
| **95% LoA Bland–Altman (°)** | `[−7,95; +7,41]` | **`[−5,84; +5,60]`** | Thu hẹp đáng kể nhưng **vẫn vượt ngưỡng ±5°** |
| **ICC(2,1) / Lin's CCC** | `0,9472 / 0,9472` | **`0,9712 / 0,9712`** | Chỉ số đồng thuận bổ trợ |
| **Độ phủ CQR-Mondrian (mục tiêu 95%)** | — | **`722/748 (96,52%)`** | Riêng `Kyphosis` (`n = 77`): `70/77 (90,91%)`, `MAE = 3,029°` |

![So sánh ghép cặp và Bland–Altman](reports/figures/bsds_bland_altman_paired_comparison.png)

## 2. Mô tả dữ liệu

- **Nguồn dữ liệu:** *Cervical Spine X-ray Atlas (CSXA)* — Ran et al., *Scientific Data* 11, 625 (2024), DOI: [`10.1038/s41597-024-03383-0`](https://doi.org/10.1038/s41597-024-03383-0), lưu trữ ScienceDB: [`10.57760/sciencedb.15391`](https://doi.org/10.57760/sciencedb.15391). Giấy phép: **CC BY 4.0**.
- **Quy mô:** Từ `5.000` hồ sơ gốc, loại `37` hồ sơ thiếu ảnh PNG và `1` hồ sơ thuộc nhóm hình thái ngoài phạm vi/thiếu nhãn → còn **`4.962` hồ sơ** (`Train: 3.471` · `Validation: 743` · `Test nội bộ: 748`, phân tầng theo 4 nhóm hình thái: `Lordosis`, `Straight`, `S-shaped`, `Kyphosis`, `seed = 42`).
- **Tệp dữ liệu sạch trong kho mã (`data/processed/`):** `full_dataset.csv`, `train.csv`, `val.csv`, `test.csv`, và `test_paired_predictions.csv` (mô tả đầy đủ tại [`data/data_dictionary.csv`](data/data_dictionary.csv) và [`data/manifest.yml`](data/manifest.yml)).
- **Biến chính:** `age` (tuổi), `gender` (`Male`/`Female`), `curvature_type` (4 lớp hình thái), `cobb_angle` (góc Cobb C2–C7, độ; dương = ưỡn cổ, âm = gù cổ), `symptom` (`Symptomatic`/`Asymptomatic`), cùng dự đoán ghép cặp `pred_resnet18_mse`, `pred_cascade` và khoảng dự đoán CQR-Mondrian trên `N = 748` ca.

## 3. Quy trình làm việc

```text
data/raw/ (chỉ lưu cục bộ, bị .gitignore chặn)
  ├── datasets-PNG/, datasets-JSON/, archives/datasets.xlsx
  ├── cache_384_clahe/, cache_roi_week7/, checkpoints/*.pth
  └── local_archive/ (tài liệu PDF, ZIP, DOCX/PPTX nặng, bản nháp cũ)
        ↓
data/scripts/01_prepare_csxa_processed.py  →  data/processed/*.csv
        ↓
notebooks/01_cleaning.ipynb  →  02_eda.ipynb  →  03_inference.ipynb
        ↓
reports/final_report.md, reports/results.json, reports/figures/*.png, claims/claim_register.csv
```

- Tài liệu theo chuẩn BSDS: [`docs/01`](docs/01_CLINICAL_QUESTION_TEMPLATE.md) – [`docs/08`](docs/08_PROJECT_REFLECTION_TEMPLATE.md), [`docs/CONTRIBUTIONS.md`](docs/CONTRIBUTIONS.md), [`docs/DECISIONS.md`](docs/DECISIONS.md), [`docs/AI_USAGE_DECLARATION.md`](docs/AI_USAGE_DECLARATION.md), [`prompts/PROMPT_LOG.md`](prompts/PROMPT_LOG.md).
- Báo cáo cuối: [`reports/final_report.md`](reports/final_report.md) · Ghi chú tiến độ: [`M1`](reports/progress/M1.md), [`M2`](reports/progress/M2.md), [`M3`](reports/progress/M3.md), [`M4`](reports/progress/M4.md).
- Mã nguồn và kết quả thực nghiệm học sâu gốc (`scripts/run_week1.py`..`run_week8.py`, `outputs/tables/`, `outputs/logs/`, `outputs/figures/`) được giữ nguyên để phục vụ đối chiếu và tái lập chuyên sâu.

## 4. Cài đặt và thực thi

Cần Python 3.12 trở lên và Git (hoặc dùng GitHub Codespaces). Chạy được trên Windows, macOS, Linux.

```bash
python run.py setup            # tạo .venv và cài requirements.txt (chạy một lần)
python run.py hygiene          # kiểm tra vệ sinh kho mã: PDF, dữ liệu thô, khoá, lời giải
python run.py data             # xác minh hoặc tái tạo các CSV trong data/processed/
python run.py analysis         # chạy tuần tự notebooks/01 -> 02 -> 03
python run.py check M4         # kiểm tra toàn bộ 8 tiêu chí mốc M4
python run.py report           # sinh reports/progress/STATUS.md
python run.py test             # chạy bộ kiểm thử pytest của bộ công cụ
```

Ghi chú tái lập nhánh học sâu gốc (yêu cầu GPU & dữ liệu đầy đủ trong `data/raw/` cùng `torch`/`torchvision` đã cài trong môi trường hệ thống):

```bash
python -B scripts/run_week1.py   # EDA & phân chia dữ liệu CSXA
python -B scripts/run_week8.py   # Đánh giá tổng hợp Cascade, Stress-Test & Bảng 21–24
```

## 5. Giới hạn của nghiên cứu

1. **Tập kiểm thử nội bộ được dùng lặp lại:** Tập `N = 748` đã được đánh giá qua nhiều tuần phát triển mô hình (Tuần 4–8). Cần thẩm định ngoài mẫu trên bộ dữ liệu đa trung tâm độc lập trước khi khẳng định khả năng khái quát hóa.
2. **Đơn vị quan sát & nhãn tham chiếu:** Mã `P_0001..P_5000` được tạo theo số thứ tự hồ sơ trong `src/parse_real_csxa.py`; kết quả đồng thuận so sánh một dự đoán với một nhãn tham chiếu duy nhất nên không thay thế đánh giá độ lặp lại giữa nhiều bác sĩ chuyên khoa.
3. **Giới hạn đồng thuận từng ca:** Dù độ lệch trung bình gần 0 (`−0,119°`) và KTC 95% hệ số góc Passing–Bablok chứa `1`, **95% LoA (`[−5,84°; +5,60°]`) vẫn vượt nhẹ ngưỡng tham khảo `±5°`**; vẫn còn `49/748` ca Cascade vượt `5°` (trong đó `19` ca từng đạt ngưỡng với `ResNet-18 MSE`).
4. **Phân nhóm nhỏ và chênh lệch hiệu năng:** Nhóm `Kyphosis` (`n = 77`) có `MAE = 3,029°` và độ phủ khoảng dự đoán CQR-Mondrian là `90,91%` (thấp hơn mục tiêu `95%`); nhóm `Asymptomatic` chỉ có `23` ca ở tập kiểm thử nội bộ nên độ bất định lớn.
5. **Đóng góp của bước kết hợp cuối:** So riêng với nhánh `Dual-ZoomFPN`, mức giảm `MAE` của bước tổ hợp cuối chỉ là `0,001°` (KTC 95% `[−0,026°; 0,030°]`), chưa có bằng chứng rõ về lợi ích tăng thêm so với `Dual-ZoomFPN` đơn lẻ.

---

Xem [CONTRIBUTING.md](CONTRIBUTING.md), [rubric](docs/RUBRIC.md), [checklist nộp bài](docs/SUBMISSION_CHECKLIST.md) và [chính sách sử dụng AI](docs/AI_POLICY.md). Quy tắc cho công cụ AI theo [AGENTS.md](AGENTS.md).

## Giấy phép
Mã nguồn của mẫu: MIT (`LICENSE`). Biểu mẫu và tài liệu của mẫu: CC BY 4.0 (`LICENSE-docs`). Dữ liệu CSXA: CC BY 4.0 (xem `data/manifest.yml`). Chi tiết: [LICENSE_NOTES.md](LICENSE_NOTES.md).
