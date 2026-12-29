# 02. Kiểm toán dữ liệu

> Ví dụ đã điền: [02_DATA_AUDIT_TEMPLATE.md](https://github.com/fossbk-spec/bsds-project-template/blob/example/docs/02_DATA_AUDIT_TEMPLATE.md)

| Mục đích | Đánh giá nguồn gốc, quyền sử dụng và chất lượng trước khi phân tích |
|---|---|
| Chuẩn đầu ra | CLO2 |
| Hạn | M2 (tuần 8) |

## Danh mục và nguồn gốc

**Danh mục dữ liệu** (tệp, định dạng, dung lượng, số bản ghi, số biến)

- Dữ liệu thô (chỉ lưu cục bộ trong `data/raw/`, không đưa lên Git):
  - `data/raw/archives/datasets.xlsx` (~8,2 MiB, bảng siêu dữ liệu gốc `5.000` hồ sơ).
  - `data/raw/datasets-PNG/` (`4.963` ảnh X-quang PNG, ~1,53 GiB).
  - `data/raw/datasets-JSON/` (`4.963` tệp JSON tọa độ mốc đốt sống, ~1,84 GiB).
- Dữ liệu sạch đã chia sẻ trong kho mã (`data/processed/`, định dạng CSV UTF-8):
  - `full_dataset.csv`: `4.962` dòng, `8` cột (~305 KB).
  - `train.csv`: `3.471` dòng, `8` cột (~215 KB).
  - `val.csv`: `743` dòng, `8` cột (~45 KB).
  - `test.csv`: `748` dòng, `8` cột (~46 KB).
  - `test_paired_predictions.csv`: `748` dòng, `12` cột (dự đoán ghép cặp từ `ResNet-18 MSE` và `Cascade` trên tập kiểm thử nội bộ).

**Nguồn gốc** (nơi thu thập, thời gian, cách lấy)

Bộ dữ liệu mở **Cervical Spine X-ray Atlas (CSXA)** do Ran et al. công bố trên *Scientific Data* (2024), DOI: `10.1038/s41597-024-03383-0`. Các tệp ảnh, nhãn JSON và bảng Excel được tải từ kho lưu trữ công khai **Science Data Bank (ScienceDB)**, DOI: `10.57760/sciencedb.15391`.

**Giấy phép và quyền phân phối lại** (giấy phép, DUA; khai cả trong data/manifest.yml)

Công bố theo giấy phép mở **CC BY 4.0** (ghi công tác giả gốc). Kho mã chỉ phân phối lại các bảng CSV siêu dữ liệu sạch và bảng dự đoán suy ra (`data/processed/`), không phân phối lại ảnh X-quang thô hay tệp nén dung lượng lớn (xem `data/manifest.yml`).

**Tình trạng ẩn danh** (đã loại định danh nào, ai xác nhận)

Dữ liệu CSXA đã được nhóm tác giả gốc loại bỏ thông tin định danh cá nhân (họ tên, ngày sinh đầy đủ, mã bệnh án, thông tin bệnh viện trong header ảnh) khi công bố trên *Scientific Data*. Trong kho mã này, mỗi bản ghi chỉ mang mã thứ tự nhân tạo `P_0001..P_5000` được sinh bởi `src/parse_real_csxa.py`, kèm tuổi nguyên năm, giới tính và nhãn hình thái/góc Cobb. **Lưu ý:** Cần tham chiếu tài liệu gốc để xác nhận mỗi mã thứ tự tương ứng duy nhất một người bệnh.

## FAIR

**Findable** (định danh, DOI, mô tả)

Bộ dữ liệu gốc có DOI bài báo (`10.1038/s41597-024-03383-0`) và DOI kho dữ liệu (`10.57760/sciencedb.15391`); các bảng sạch có mô tả chi tiết trong `data/README.md` và `data/manifest.yml`.

**Accessible** (cách truy cập, điều kiện)

Truy cập mở qua ScienceDB; hướng dẫn tải và bố trí thư mục cục bộ trong `data/raw/` nằm ở `docs/download_csxa_guide.md`.

**Interoperable** (định dạng mở, đơn vị, từ điển biến)

Tất cả bảng dữ liệu sạch ở định dạng CSV UTF-8; đơn vị (năm, độ `°`) và miền giá trị hợp lệ của từng cột được định nghĩa đầy đủ trong `data/data_dictionary.csv`.

**Reusable** (siêu dữ liệu, điều kiện tái sử dụng)

Có giấy phép CC BY 4.0 khai rõ trong `data/manifest.yml`, mã tạo/kiểm tra dữ liệu sạch nằm tại `data/scripts/01_prepare_csxa_processed.py`, và quy trình phân tầng `seed = 42` lưu trong `src/split_dataset.py`.

## Chất lượng

**Dữ liệu thiếu** (tỷ lệ theo biến, cơ chế MCAR, MAR, MNAR và căn cứ)

- Sau bước lọc từ `5.000` hồ sơ gốc, cả `4.962` dòng trong `data/processed/full_dataset.csv` và `748` dòng trong `data/processed/test_paired_predictions.csv` đều có **0% giá trị thiếu** trên mọi cột (được kiểm tra tự động trong `notebooks/01_cleaning.ipynb`).
- Trong `38` hồ sơ bị loại từ gốc: `37` hồ sơ thiếu tệp ảnh PNG tương ứng (`0,74%`) và `1` hồ sơ thuộc nhóm hình thái ngoài 4 lớp chuẩn hoặc thiếu nhãn bệnh (`0,02%`). Không có cơ sở giả định MCAR tuyệt đối cho `37` ảnh thiếu nhưng tỷ lệ nhỏ (`< 1%`).

**Ngoại lai và lỗi thiết bị** (cách phát hiện và quyết định xử lý)

Không xóa bất kỳ ca góc Cobb cực trị nào khỏi tập huấn luyện, kiểm định hay kiểm thử nhằm phản ánh trung thực phổ biến dạng lâm sàng (từ gù cổ nặng đến ưỡn cổ nặng). Các ca sai số lớn trên tập kiểm thử nội bộ (như `49` ca `|e_Cascade| > 5°`, hay các ca mờ C7 do bóng vai che khuất) được giữ nguyên khi báo cáo toàn bộ chỉ số và được kiểm toán riêng trong `outputs/tables/table10_week5_outlier_audit.md`.

**Nhật ký làm sạch** (mỗi quy tắc, số bản ghi bị ảnh hưởng)

1. Đọc `data/raw/archives/datasets.xlsx` (`skiprows=1`) qua `src/parse_real_csxa.py`: từ `5.000` hồ sơ gốc, giữ các hồ sơ có ảnh PNG khớp tiền tố 4 chữ số (`-37` hồ sơ thiếu ảnh → còn `4.963`).
2. Ánh xạ mã hình thái `1 → Lordosis`, `2 → Straight`, `3/4 → S-shaped`, `5 → Kyphosis`; loại mã khác (`6. Others`) hoặc dòng thiếu giá trị góc Cobb/nhãn bệnh (`-1` hồ sơ → còn `4.962`).
3. Quy đổi cột `disease_val`: `2 → Asymptomatic`, khác `2 → Symptomatic` (lưu ý cần kiểm chứng cách quy đổi nếu mở rộng phân tích triệu chứng).
4. Chia phân tầng 70/15/15 theo `curvature_type` với `seed = 42` qua `src/split_dataset.py`: `Train = 3.471`, `Val = 743`, `Test = 748`. Xác nhận `4.962` mã `patient_id` và `4.962` tên tệp ảnh hoàn toàn không trùng lặp.
5. Ghép cặp dự đoán trên `N = 748` ca theo `patient_id` từ `test.csv`, `outputs/logs/test_preds_resnet18_mse.csv` và `outputs/logs/test_preds_week8_final_master.csv` thành `data/processed/test_paired_predictions.csv` (kiểm tra khớp `cobb_angle == y_true` trên cả `748/748` ca).

## Tiêu chí đạt

- Mọi quyết định làm sạch truy vết được tới mã.
- Từ điển dữ liệu khớp tên cột.

## Lỗi thường gặp

- Xoá ngoại lai không ghi lý do.
- Coi dữ liệu tải được là dữ liệu được phép phân phối lại.
