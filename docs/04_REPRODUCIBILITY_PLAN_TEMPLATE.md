# 04. Kế hoạch tái lập

> Ví dụ đã điền: [04_REPRODUCIBILITY_PLAN_TEMPLATE.md](https://github.com/fossbk-spec/bsds-project-template/blob/example/docs/04_REPRODUCIBILITY_PLAN_TEMPLATE.md)

| Mục đích | Bảo đảm người khác chạy lại được từ dữ liệu thô |
|---|---|
| Chuẩn đầu ra | CLO6 |
| Hạn | Kế hoạch M2; cập nhật M3 |

## Quản lý

**Quy ước nhánh và commit** (theo CONTRIBUTING hoặc quy ước riêng)

Nhóm 1 thành viên (`TV1`) làm việc theo `CONTRIBUTING.md`, commit rõ thông điệp mô tả thay đổi, không commit dữ liệu thô, PDF, tệp nén hay khóa bí mật. Luôn chạy `python run.py hygiene` và `python run.py check M4` trước khi chốt trên nhánh `main`.

**Môi trường** (phiên bản Python, tệp khoá phiên bản)

- **Kiểm chứng thống kê & bộ công cụ BSDS:** Python `3.12+` (đã chạy thực tế trên Python `3.14.4`, Windows), cài đặt tự động vào `.venv` thông qua `python run.py setup` dựa trên `requirements.txt` (`pandas`, `numpy`, `scipy`, `statsmodels`, `matplotlib`, `seaborn`, `scikit-learn`, `openpyxl`, `tabulate`, `pyyaml`, `nbformat`, `nbclient`, `ipykernel`, `pytest`).
- **Tái lập nhánh huấn luyện học sâu (tùy chọn):** Python + `torch >= 2.5` / `torchvision >= 0.20` (CUDA GPU, thực nghiệm gốc chạy trên RTX 4050 Laptop GPU 6 GB VRAM) cùng ảnh/JSON gốc đặt trong `data/raw/`.

**Từ điển dữ liệu** (vị trí và người cập nhật; xem data/data_dictionary.csv)

Quản lý tập trung tại `data/data_dictionary.csv` (mô tả đầy đủ 5 tệp CSV trong `data/processed/`) và `data/manifest.yml`. Người cập nhật: `TV1`. Mọi đường dẫn đầu ra hình ảnh và báo cáo trong notebook đều lấy qua `src/paths.py` (`ROOT`, `FIGURES`, `REPORT`).

## Thực thi

**Trình tự chạy** (lệnh và notebook theo thứ tự)

1. `python run.py setup` — tạo `.venv` và cài phụ thuộc từ `requirements.txt`.
2. `python run.py hygiene` — kiểm tra vệ sinh repo (PDF, dữ liệu thô, khoá, lời giải, `.gitignore`).
3. `python run.py data` — chạy `data/scripts/01_prepare_csxa_processed.py` để xác minh (hoặc tái chia phân tầng nếu có `data/raw/csxa_metadata.csv`) toàn bộ 5 tệp CSV trong `data/processed/`.
4. `python run.py analysis` — thực thi tuần tự từ kernel sạch 3 notebook: `notebooks/01_cleaning.ipynb` → `notebooks/02_eda.ipynb` → `notebooks/03_inference.ipynb`, sinh hình vào `reports/figures/` và `reports/results.json`.
5. `python run.py check M4` — chạy tự động 8 hạng mục kiểm chứng (bao gồm chạy lại notebook trên bản sao thư mục tạm).
6. `python run.py test` — chạy toàn bộ kiểm thử pytest của bộ công cụ mẫu.

**Hạt giống ngẫu nhiên** (mặc định 42)

Cố định `SEED = 42` (`random.seed(42)` và `np.random.default_rng(42)`) xuyên suốt bước chia dữ liệu phân tầng (`src/split_dataset.py`) và lấy mẫu lại bootstrap `B = 10.000` (`notebooks/03_inference.ipynb`).

**Kết quả chạy lại trên máy sạch** (ai chạy, ngày, kết quả, khác biệt)

`TV1` đã chạy kiểm chứng toàn bộ quy trình `python run.py setup` → `data` → `analysis` → `test` → `check M4 --strict` vào ngày `2026-12-29` trên bản sao thư mục tạm do `check_project.py` khởi tạo từ kernel Python sạch (trong `.venv`). Các chỉ số đầu ra khớp với kết quả rà soát độc lập trong `reports/Ra_soat_PPTK_CSXA.md` (`MAE` ResNet-18 = `3,075°`, Cascade = `2,118°`, chênh lệch ghép cặp = `0,957°`, McNemar `p ≈ 3,11 × 10⁻¹⁷`). Chênh lệch `0,001°` ở cận trên KTC 95% bootstrap (`1,113°` với `B=10.000` lấy mẫu chỉ số ma trận so với `1,116°` trong bản nháp cũ) xuất phát từ thứ tự sinh số ngẫu nhiên khác nhau và nằm trong sai số Monte Carlo bình thường.

## Tiêu chí đạt

- Chạy lại được trên môi trường mới; nhóm từ 2 người thì do người không viết mã thực hiện.

## Lỗi thường gặp

- Sửa dữ liệu bằng tay ngoài mã.
- Đường dẫn tuyệt đối trên máy cá nhân.
