# Phân tích Hồi quy Học sâu Định lượng Góc Cobb & Chẩn đoán Hình thái Cột sống Cổ (CSXA)

> **Dự án Nghiên cứu Phân tích Thống kê & Học sâu Y sinh (Tuần 1 → Tuần 8 Capstone) — Đại học Bách khoa Hà Nội (HUST)**  
> Thực nghiệm trên bộ dữ liệu X-quang cột sống cổ chuẩn hóa lâm sàng **CSXA** ($N = 4.962$ bệnh nhân: **Train `3.471`** · **Validation `743`** · **Independent Test `748`**, tuân thủ tuyệt đối *Patient-Level Zero Test Leakage*).

---

## 1. Tổng quan Kết quả Đạt được (Test Độc lập, $N = 748$)

| Hạng mục / Chỉ số Y sinh | Đường cơ sở Tuần 2 (`ResNet-18 MSE`) | Đỉnh Toàn ảnh Tuần 4 (`5-Arch TTA-3`) | Lai Giải phẫu Tuần 6 (`Cross-Hybrid`) | **Hệ thống Hoàn chỉnh Tuần 7–8** | Mức Cải thiện |
|:---|---:|---:|---:|---:|:---:|
| **Cobb MAE (°)** | `3,075` | `2,595` | `2,310` | **`2,118`** `[1,975; 2,265]` | **`-31,1%` ($p < 10^{-4}$)** |
| **MedAE (°)** | `2,538` | `2,075` | `1,829` | **`1,567`** `[1,471; 1,704]` | **`-38,3%`** |
| **Tỷ lệ Đạt chuẩn Lâm sàng $\le 5^\circ$** | `81,02%` | `87,97%` | `90,78%` | **`93,45%`** `[91,71; 95,19]` | **`+12,43 điểm %`** |
| **Độ chính xác Cao ($\le 2^\circ / \le 3^\circ$)** | `40,0% / 57,8%` | `49,5% / 64,4%` | `55,3% / 72,7%` | **`59,0% / 75,13%`** | **`+19,0 / +17,4 điểm %`** |
| **ICC(2,1) / Lin's CCC** | `0,9472 / 0,9472` | `0,9597 / 0,9597` | `0,9682 / 0,9682` | **`0,9712 / 0,9712`** | **Cấp độ Chuyên gia** |
| **Tương đương Passing-Bablok** | Lệch tỷ lệ | Lệch tỷ lệ | Tiệm cận | **`Slope = 0,994`, `Int = -0,054`** | **Đạt chuẩn kép 100%** |
| **Định vị 23 Mốc xương (MRE / SDR $\le 2\text{px}$)** | — | — | `1,403 px / 84,22%` | **`1,158 px / 92,17%`** | **`0,972 px` trên C2** |
| **Chẩn đoán 4 Lớp Hình thái (`Acc / S-F1`)** | `65,11% / 12,15%` | `65,11% / 12,15%` | `65,11% / 12,15%` | **`83,02% / 62,27%`** | **`Macro AUC = 96,13%`** |
| **Phủ Conformal 95% trên `Kyphosis`** | — | — | `88,31%` | **`92,21%`** (`CQR-Mondrian`) | **Bảo chứng Phân nhóm** |
| **Stress-Test 10 Nhiễu (`MAE` trung bình)** | — | `2,8457°` (`84,26%`) | — | **`2,2214°` (`91,98%`)** | **`+0,55° .. +0,76°` Gain** |

![Tổng kết Quỹ đạo Nghiên cứu 8 Tuần CSXA](outputs/figures/fig28_week8_master_8week_synthesis.png)

<details>
<summary><b>Xem thêm 3 Biểu đồ Capstone Tuần 8 (Hình 25–27, 300 DPI)</b></summary>

1. **Chẩn đoán 4 Lớp Hình thái & Pha Uốn cong Cơ sinh học (`83,02% Acc`):**  
   ![Meta-Stacking Morphology](outputs/figures/fig25_week8_morphology_stacking_and_inflection.png)
2. **Kiểm thử Chịu lỗi Lâm sàng qua 10 Điều kiện Nhiễu X-quang:**  
   ![Clinical Stress-Test](outputs/figures/fig26_week8_clinical_stress_test.png)
3. **Bland-Altman, Passing-Bablok & Đường cong Sai số Tích lũy CED (`W2 -> W8`):**  
   ![Bland-Altman and CED](outputs/figures/fig27_week8_final_bland_altman_and_ced.png)

</details>

---

## 2. Cấu trúc Thư mục Dự án

```text
PPTK/
├── src/                         # 29 module cốt lõi (Dataset, FPN/Zoom-FPN, XAI, Biostats, Conformal, Stress-Test, Visualize)
├── scripts/                     # Kịch bản thực thi Tuần 1–8 (run_week1.py .. run_week8.py) & tạo slide
├── data/
│   ├── raw/                     # Siêu dữ liệu gốc csxa_metadata.csv (4.962 ca)
│   ├── processed/               # Phân chia phân tầng 70/15/15: full_dataset.csv, train.csv, val.csv, test.csv
│   └── archives/                # Bảng Excel nguồn datasets.xlsx (*file .zip ảnh/JSON giữ cục bộ, loại khỏi Git*)
├── outputs/
│   ├── tables/                  # Toàn bộ 26 bảng thống kê (Bảng 1–24) dưới 3 định dạng .csv / .md / .tex
│   ├── figures/                 # Toàn bộ 28 biểu đồ khoa học 300 DPI (fig1 .. fig28)
│   ├── logs/                    # Lịch sử huấn luyện, dự đoán Val/Test, tổng kết JSON (week4..8)
│   └── checkpoints/             # Cấu hình ensemble (*trọng số .pth giữ cục bộ do vượt giới hạn 100 MiB của GitHub*)
├── reports/
│   ├── markdown/                # Báo cáo chi tiết Tuần 1–8 & Báo cáo Tổng kết Master 8 Tuần
│   ├── pdf/                     # Bản PDF báo cáo từng tuần (Tuần 1–8)
│   └── slides/                  # 12 bài trình chiếu PowerPoint (.pptx) qua các tuần
├── docs/                        # 33 bài báo khoa học tham khảo (The Spine Journal, v.v.), tài liệu XSTK & hướng dẫn CSXA
├── requirements.txt             # Thư viện Python cần thiết
└── README.md                    # Tài liệu hướng dẫn chính
```

> **Lưu ý về dữ liệu ảnh nặng & checkpoints:** Do GitHub giới hạn kích thước tệp đơn `< 100 MiB` và dung lượng lưu trữ lớn, thư mục ảnh X-quang gốc (`datasets-PNG/`, `datasets-JSON/`), bộ nhớ đệm tiền xử lý (`data/cache_384_clahe/`, `data/cache_roi_week7/`), tệp nén (`data/archives/*.zip`) và trọng số `.pth` (`outputs/checkpoints/*.pth`, `43–109 MiB/file`) được loại trừ qua [`.gitignore`](.gitignore) nhưng vẫn được bảo toàn nguyên vẹn trên máy cục bộ.

---

## 3. Tài liệu & Báo cáo Trọng tâm

- **Báo cáo Tổng kết Toàn khóa 8 Tuần:** [`reports/markdown/BAO_CAO_TONG_KET_8_TUAN_CSXA.md`](reports/markdown/BAO_CAO_TONG_KET_8_TUAN_CSXA.md)
- **Báo cáo Chi tiết Tuần 8 (Capstone):** [`reports/markdown/BAO_CAO_CHI_TIET_TUAN_8.md`](reports/markdown/BAO_CAO_CHI_TIET_TUAN_8.md)
- **Báo cáo Chi tiết Các Tuần 1–7:** [`reports/markdown/`](reports/markdown/) · **Bản PDF:** [`reports/pdf/`](reports/pdf/) · **Slides:** [`reports/slides/`](reports/slides/)
- **Bảng Tổng hợp Số liệu Tuần 8:** [`table21`](outputs/tables/table21_week8_morphology_stacking.md) · [`table22`](outputs/tables/table22_week8_clinical_stress_test.md) · [`table23`](outputs/tables/table23_week8_final_biostats_ci.md) · [`table24`](outputs/tables/table24_week8_subgroup_fairness.md)

---

## 4. Hướng dẫn Tái lập Thực nghiệm

```bash
# Cài đặt môi trường
pip install -r requirements.txt

# Chạy từ thư mục gốc PPTK (sử dụng -B để tránh phát sinh __pycache__)
python -B scripts/run_week1.py   # Chuẩn hóa dữ liệu & EDA (Bảng 1, Hình 1-3)
python -B scripts/run_week4.py   # Đánh giá Thống kê Y sinh Toàn diện Tuần 4 (Bảng 6-8)
python -B scripts/run_week7.py   # Thác Native-RoI ZoomFPN & Mondrian Conformal (Bảng 17-20B)
python -B scripts/run_week8.py   # Meta-Stacking 4 lớp, Stress-Test & Chứng nhận Y sinh (Bảng 21-24)
```
