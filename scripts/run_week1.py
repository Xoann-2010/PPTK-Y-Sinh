"""
================================================================================
KỊCH BẢN ĐIỀU PHỐI TRIỂN KHAI TUẦN 1 (WEEK 1 MASTER ORCHESTRATOR)
Đề tài: Phân tích hồi quy học sâu trong ước lượng góc Cobb cột sống cổ:
        Đánh giá độ tin cậy thống kê và sai số đo lường trên bộ dữ liệu CSXA
================================================================================
"""

import os
import sys
import time

# Đảm bảo UTF-8 cho Windows Console
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

# Thêm thư mục src vào path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(BASE_DIR, "src")
sys.path.append(SRC_DIR)

from parse_real_csxa import parse_real_csxa
from generate_mock_csxa import generate_csxa_metadata
from validate_data import validate_dataset
from split_dataset import stratified_split
from eda_table1 import compute_table1, generate_visualizations

def main():
    start_time = time.time()
    print("=" * 80)
    print("[BAT DAU] TRIEN KHAI TUAN 1: CHUAN BI DU LIEU & THONG KE MO TA (EDA)")
    print("=" * 80)

    excel_arch = os.path.join(BASE_DIR, "data", "raw", "archives", "datasets.xlsx")
    excel_root = os.path.join(BASE_DIR, "datasets.xlsx")
    excel_file = excel_arch if os.path.exists(excel_arch) else excel_root
    raw_csv = os.path.join(BASE_DIR, "data", "raw", "csxa_metadata.csv")
    processed_dir = os.path.join(BASE_DIR, "data", "processed")
    full_dataset_csv = os.path.join(processed_dir, "full_dataset.csv")
    tables_dir = os.path.join(BASE_DIR, "outputs", "tables")
    figures_dir = os.path.join(BASE_DIR, "outputs", "figures")

    # BƯỚC 1: Kiểm tra / Khởi tạo dữ liệu
    print("\n[BUOC 1/4] KIEM TRA TAP DU LIEU CSXA...")
    if os.path.exists(excel_file):
        print(f"-> Phat hien file CSXA goc ({excel_file}). Dang trich xuat du lieu lam sang...")
        parse_real_csxa(BASE_DIR)
    elif not os.path.exists(raw_csv):
        print("-> Chua co file Excel goc, tien hanh tao du lieu mo phong CSXA...")
        generate_csxa_metadata(raw_csv, n_samples=4963)
    else:
        print(f"-> Su dung file du lieu hien co tai: {raw_csv}")

    # BƯỚC 2: Kiểm định tính toàn vẹn và chuẩn hóa dữ liệu
    print("\n[BUOC 2/4] KIEM DINH TINH TOAN VEN VA CHAT LUONG DU LIEU...")
    is_valid, _ = validate_dataset(raw_csv)
    if not is_valid:
        print("[LOI] Du lieu co van de nghiem trong, dung tien trinh!")
        return

    # BƯỚC 3: Phân chia phân tầng Train/Val/Test
    print("\n[BUOC 3/4] PHAN CHIA PHAN TANG (STRATIFIED SPLIT 70% - 15% - 15%)...")
    stratified_split(raw_csv, processed_dir, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15)

    # BƯỚC 4: Thống kê mô tả (EDA), Tạo Bảng 1 & Xuất biểu đồ
    print("\n[BUOC 4/4] THONG KE MO TA (EDA), TAO BANG 1 & XUAT DO THI CHUAN XUAT BAN...")
    table1 = compute_table1(full_dataset_csv, tables_dir)
    generate_visualizations(full_dataset_csv, figures_dir)

    elapsed = time.time() - start_time
    print("\n" + "=" * 80)
    print(f"[HOAN THANH] TOAN BO MUC TIEU TUAN 1 TRONG {elapsed:.2f} GIAY!")
    print("=" * 80)
    print("CAC KET QUA DAU RA SAN SANG DE DUA VAO BAI BAO / BAO CAO:")
    print(f"  1. Bang 1 (Table 1 CSV):      {os.path.join(tables_dir, 'table1_demographics.csv')}")
    print(f"  2. Bang 1 (Table 1 Markdown): {os.path.join(tables_dir, 'table1_demographics.md')}")
    print(f"  3. Bang 1 (Table 1 LaTeX):    {os.path.join(tables_dir, 'table1_demographics.tex')}")
    print(f"  4. Bieu do 1 (Cobb Dist):     {os.path.join(figures_dir, 'fig1_cobb_angle_distribution.png')}")
    print(f"  5. Bieu do 2 (Age vs Cobb):   {os.path.join(figures_dir, 'fig2_age_vs_cobb_scatter.png')}")
    print(f"  6. Bieu do 3 (Split Balance): {os.path.join(figures_dir, 'fig3_split_balance.png')}")
    print("=" * 80)

if __name__ == "__main__":
    main()
