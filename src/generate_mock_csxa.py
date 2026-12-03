"""
Script tạo tập dữ liệu mô phỏng chuẩn xác cấu trúc và phân phối thực tế của CSXA
(Dựa trên bài báo Nature Scientific Data 2024: 4.963 ca chụp X-quang)
"""

import os
import numpy as np
import pandas as pd

def generate_csxa_metadata(output_path: str, n_samples: int = 4963, seed: int = 42):
    if os.path.exists(output_path):
        print(f"[INFO] File metadata đã tồn tại tại: {output_path}")
        return pd.read_csv(output_path)

    np.random.seed(seed)
    print(f"[INFO] Đang khởi tạo tập siêu dữ liệu CSXA chuẩn (N = {n_samples})...")

    # 1. Phân phối loại độ cong (Curvature Type - Modified Toyama)
    # Tỷ lệ thực tế: Lordosis ~44%, Straight ~36%, Kyphosis ~15%, S-shaped ~5%
    curvature_types = ["Lordosis", "Straight", "Kyphosis", "S-shaped"]
    curvature_probs = [0.44, 0.36, 0.15, 0.05]
    curvatures = np.random.choice(curvature_types, size=n_samples, p=curvature_probs)

    # 2. Sinh giá trị góc Cobb C2-C7 tương ứng với từng loại độ cong
    cobb_angles = []
    for cur in curvatures:
        if cur == "Lordosis":
            # Ưỡn sinh lý chuẩn: trung bình 24.5° ± 6.5°
            angle = np.random.normal(loc=24.5, scale=6.5)
            angle = max(12.0, min(55.0, angle))
        elif cur == "Straight":
            # Mất độ cong sinh lý: trung bình 6.0° ± 3.2°
            angle = np.random.normal(loc=6.0, scale=3.2)
            angle = max(0.0, min(14.0, angle))
        elif cur == "Kyphosis":
            # Gù cổ (góc âm): trung bình -7.8° ± 4.8°
            angle = np.random.normal(loc=-7.8, scale=4.8)
            angle = max(-30.0, min(-0.5, angle))
        else:  # S-shaped
            # Cong chữ S: trung bình 11.2° ± 5.0°
            angle = np.random.normal(loc=11.2, scale=5.0)
            angle = max(2.0, min(25.0, angle))
        cobb_angles.append(round(angle, 2))

    # 3. Nhân khẩu học: Độ tuổi & Giới tính
    ages = np.random.gamma(shape=9.0, scale=4.8, size=n_samples).astype(int)
    ages = np.clip(ages, 12, 85)

    genders = np.random.choice(["Male", "Female"], size=n_samples, p=[0.46, 0.54])
    symptoms = np.random.choice(["Symptomatic", "Asymptomatic"], size=n_samples, p=[0.68, 0.32])

    # 4. Tạo mã định danh bệnh nhân và ảnh
    patient_ids = [f"P_{i+1:04d}" for i in range(n_samples)]
    image_names = [f"CSXA_{i+1:04d}.png" for i in range(n_samples)]

    df = pd.DataFrame({
        "patient_id": patient_ids,
        "image_file": image_names,
        "age": ages,
        "gender": genders,
        "curvature_type": curvatures,
        "cobb_angle": cobb_angles,
        "symptom": symptoms
    })

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"[THÀNH CÔNG] Đã lưu siêu dữ liệu CSXA tại: {output_path} (Tổng cộng: {len(df)} mẫu)")
    return df

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    target_csv = os.path.join(base_dir, "data", "raw", "csxa_metadata.csv")
    generate_csxa_metadata(target_csv)
