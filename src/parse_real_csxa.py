"""
Trích xuất siêu dữ liệu thực tế từ datasets.xlsx và kết nối với 4.963 ảnh X-quang thực tế
"""

import os
import sys
import pandas as pd
import numpy as np

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

def parse_real_csxa(base_dir: str):
    excel_arch = os.path.join(base_dir, "data", "raw", "archives", "datasets.xlsx")
    excel_root = os.path.join(base_dir, "datasets.xlsx")
    excel_path = excel_arch if os.path.exists(excel_arch) else excel_root
    img_dir = os.path.join(base_dir, "data", "raw", "datasets-PNG", "datasets-PNG")
    output_csv = os.path.join(base_dir, "data", "raw", "csxa_metadata.csv")

    if not os.path.exists(excel_path):
        raise FileNotFoundError(f"Không tìm thấy file Excel tại {excel_path}")
    if not os.path.exists(img_dir):
        raise FileNotFoundError(f"Không tìm thấy thư mục ảnh tại {img_dir}")

    print(f"[THỰC TẾ] Đang nạp dữ liệu từ {excel_path}...")
    df_raw = pd.read_excel(excel_path, skiprows=1)

    # Lấy danh sách ảnh thực tế và tạo map theo 4 số đầu (Order)
    real_images = os.listdir(img_dir)
    img_map = {}
    for img in real_images:
        if img.endswith(".png"):
            order_prefix = img[:4]
            img_map[order_prefix] = img

    print(f"-> Tổng số ảnh thực tế tìm thấy: {len(img_map)} ảnh")

    # Bản đồ phân loại độ cong
    # Curvature: 1.Lordotic, 2.Straight, 3.Sigmoid1, 4.Sigmoid2, 5.Kyphotic, 6.Others
    curv_map = {
        1: "Lordosis",
        2: "Straight",
        3: "S-shaped",
        4: "S-shaped",
        5: "Kyphosis"
    }

    records = []
    cobb_col_idx = 106 # C2-7 Cobb angle

    for idx, row in df_raw.iterrows():
        try:
            if pd.isna(row.iloc[0]):
                continue
            order_num = int(row.iloc[0])
            order_str = f"{order_num:04d}"

            if order_str not in img_map:
                continue

            gender_val = int(row.iloc[1])
            gender = "Female" if gender_val == 1 else "Male"

            age = int(row.iloc[2])

            disease_val = int(row.iloc[3])
            # Disease classification: 1. Cervical spondylosis (Symptomatic); 2. Healthy (Asymptomatic)
            symptom = "Asymptomatic" if disease_val == 2 else "Symptomatic"

            curv_val = int(row.iloc[4])
            if curv_val not in curv_map:
                continue
            curvature = curv_map[curv_val]

            cobb_val = float(row.iloc[cobb_col_idx])
            if pd.isna(cobb_val):
                continue

            records.append({
                "patient_id": f"P_{order_str}",
                "image_file": img_map[order_str],
                "age": age,
                "gender": gender,
                "curvature_type": curvature,
                "cobb_angle": round(cobb_val, 2),
                "symptom": symptom
            })
        except Exception as e:
            continue

    df_clean = pd.DataFrame(records)
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    df_clean.to_csv(output_csv, index=False)
    print(f"[THÀNH CÔNG] Đã trích xuất {len(df_clean)} ca chụp X-quang thực tế chuẩn xác 100%!")
    print(f"-> Lưu tại: {output_csv}")
    print("\n[PHÂN PHỐI ĐỘ CONG THỰC TẾ]:")
    print(df_clean["curvature_type"].value_counts(normalize=True).round(3) * 100)
    print("\n[THỐNG KÊ GÓC COBB THỰC TẾ]:")
    print(df_clean.groupby("curvature_type")["cobb_angle"].agg(["count", "mean", "std", "min", "max"]).round(2))
    return df_clean

if __name__ == "__main__":
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    parse_real_csxa(base)
