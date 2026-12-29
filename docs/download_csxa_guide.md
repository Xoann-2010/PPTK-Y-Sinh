# Hướng dẫn Tải và Cấu hình Dữ liệu CSXA (Cervical Spine X-ray Atlas)

Bộ dữ liệu CSXA được công bố chính thức trên **Nature Scientific Data (2024)** và lưu trữ trên **Science Data Bank (ScienceDB)**.

- **DOI:** [10.57760/sciencedb.15391](https://doi.org/10.57760/sciencedb.15391)
- **GitHub:** [https://github.com/yran888/CSXA-dataset.git](https://github.com/yran888/CSXA-dataset.git)

---

## 1. Các thành phần chính của dữ liệu CSXA

1. **Bảng siêu dữ liệu (Metadata / Excel file):**
   - Chứa thông tin 4.963 ca chụp X-quang cột sống cổ:
     - `patient_id` / `image_id`: Định danh bệnh nhân / ảnh (VD: `CSXA_0001.png`)
     - `age`: Độ tuổi bệnh nhân (từ 10 đến 85 tuổi)
     - `gender`: Giới tính (`Male` / `Female`)
     - `cobb_angle`: Góc Cobb $C_2-C_7$ (đơn vị: độ $^\circ$, do bác sĩ chuyên khoa đo làm Ground Truth)
     - `curvature_type`: Phân loại độ cong cổ theo Toyama sửa đổi (`Lordosis`, `Straight`, `Kyphosis`, `S-shaped`)
     - `symptom`: Triệu chứng (`Symptomatic` / `Asymptomatic`)
2. **Thư mục ảnh (`datasets-PNG`):**
   - Chứa 4.963 ảnh X-quang góc nghiêng cột sống cổ định dạng `.png`.
3. **Thư mục nhãn mốc giải phẫu (`datasets-JSON`):**
   - Chứa 4.963 file `.json` tọa độ góc của từng thân đốt sống $C_1 - C_7$.

---

## 2. Vị trí lưu trữ trong dự án

Hãy đặt các file sau khi tải về vào đúng thư mục:

```
PPTK/
└── data/
    └── raw/
        ├── csxa_metadata.csv (hoặc csxa_metadata.xlsx)
        ├── datasets-PNG/datasets-PNG/  (Chứa 4.963 file .png, không đưa lên Git)
        └── datasets-JSON/datasets-JSON/ (Chứa 4.963 file .json, không đưa lên Git)
```

> **Lưu ý:** Nếu bạn chưa kịp tải gói dữ liệu ảnh dung lượng lớn từ ScienceDB, hệ thống đã trang bị script tự động sinh tập dữ liệu mô phỏng chuẩn phân phối khoa học để bạn kiểm thử toàn bộ pipeline Thống kê Y sinh & Bảng 1 ngay lập tức.
