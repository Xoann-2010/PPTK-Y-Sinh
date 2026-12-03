"""
Script kiểm tra tính toàn vẹn và chất lượng dữ liệu (Data Integrity & Quality Check)
"""

import os
import pandas as pd
import numpy as np

def validate_dataset(csv_path: str):
    print("=" * 60)
    print(f"[KIỂM TRA DỮ LIỆU] Đường dẫn: {csv_path}")
    print("=" * 60)

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Không tìm thấy file tại: {csv_path}")

    df = pd.read_csv(csv_path)
    total_rows = len(df)
    print(f"-> Tổng số dòng quan sát: {total_rows}")

    issues = []

    # 1. Kiểm tra các cột bắt buộc
    required_cols = ["patient_id", "image_file", "age", "gender", "curvature_type", "cobb_angle"]
    for col in required_cols:
        if col not in df.columns:
            issues.append(f"[LỖI] Thiếu cột bắt buộc: '{col}'")

    if issues:
        for err in issues:
            print(err)
        return False, df

    # 2. Kiểm tra giá trị Null / Missing
    null_counts = df[required_cols].isnull().sum()
    has_null = False
    for col, count in null_counts.items():
        if count > 0:
            issues.append(f"[CẢNH BÁO] Cột '{col}' có {count} giá trị rỗng/NaN!")
            has_null = True
    if not has_null:
        print("[OK] Không có giá trị thiếu (No missing values).")

    # 3. Kiểm tra tính duy nhất (Duplicates)
    dup_patients = df["patient_id"].duplicated().sum()
    dup_images = df["image_file"].duplicated().sum()
    if dup_patients > 0:
        issues.append(f"[CẢNH BÁO] Phát hiện {dup_patients} mã bệnh nhân bị trùng lặp!")
    else:
        print("[OK] Toàn bộ mã bệnh nhân (patient_id) là duy nhất.")

    if dup_images > 0:
        issues.append(f"[CẢNH BÁO] Phát hiện {dup_images} tên file ảnh bị trùng lặp!")
    else:
        print("[OK] Toàn bộ tên file ảnh (image_file) là duy nhất.")

    # 4. Kiểm tra miền giá trị sinh lý y khoa
    # Tuổi
    invalid_age = df[(df["age"] < 5) | (df["age"] > 105)]
    if len(invalid_age) > 0:
        issues.append(f"[CẢNH BÁO] Có {len(invalid_age)} bản ghi có độ tuổi bất thường (<5 hoặc >105).")
    else:
        print(f"[OK] Phân phối độ tuổi hợp lý: [{df['age'].min()} - {df['age'].max()} tuổi].")

    # Góc Cobb C2-C7
    invalid_cobb = df[(df["cobb_angle"] < -50) | (df["cobb_angle"] > 80)]
    if len(invalid_cobb) > 0:
        issues.append(f"[CẢNH BÁO] Có {len(invalid_cobb)} bản ghi có góc Cobb ngoài phạm vi giải phẫu (-50° đến +80°).")
    else:
        print(f"[OK] Phân phối góc Cobb C2-C7 hợp lý: [{df['cobb_angle'].min():.1f}° đến {df['cobb_angle'].max():.1f}°].")

    # Phân loại độ cong
    valid_curvatures = {"Lordosis", "Straight", "Kyphosis", "S-shaped"}
    curr_curvatures = set(df["curvature_type"].unique())
    unknown_curvatures = curr_curvatures - valid_curvatures
    if unknown_curvatures:
        issues.append(f"[LỖI] Xuất hiện phân loại độ cong không hợp lệ: {unknown_curvatures}")
    else:
        print(f"[OK] Các phân loại độ cong chuẩn: {sorted(list(curr_curvatures))}")

    # Kết luận
    print("-" * 60)
    if not issues:
        print("[KẾT LUẬN] TẬP DỮ LIỆU ĐẠT CHUẨN 100% ĐỂ ĐƯA VÀO PHÂN TÍCH!")
        return True, df
    else:
        print(f"[KẾT LUẬN] Phát hiện {len(issues)} điểm cần lưu ý:")
        for iss in issues:
            print("  ", iss)
        return False, df

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    target_csv = os.path.join(base_dir, "data", "raw", "csxa_metadata.csv")
    validate_dataset(target_csv)
