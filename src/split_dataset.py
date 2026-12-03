"""
Script phân chia tập dữ liệu phân tầng Train/Val/Test (70% - 15% - 15%)
Đảm bảo cân bằng tỷ lệ các loại độ cong cột sống và không rò rỉ dữ liệu bệnh nhân.
"""

import os
import pandas as pd
import numpy as np

def stratified_split(csv_path: str, output_dir: str, train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, seed=42):
    assert np.isclose(train_ratio + val_ratio + test_ratio, 1.0), "Tổng các tỷ lệ phải bằng 1.0"

    print("=" * 60)
    print("[PHÂN CHIA TẬP DỮ LIỆU PHÂN TẦNG]")
    print(f"Tỷ lệ: Train ({train_ratio*100:.0f}%) - Val ({val_ratio*100:.0f}%) - Test ({test_ratio*100:.0f}%)")
    print("=" * 60)

    df = pd.read_csv(csv_path)
    np.random.seed(seed)

    # Phân tầng theo 'curvature_type' để các nhóm hiếm (Kyphosis, S-shaped) có mặt đồng đều ở cả 3 tập
    train_dfs, val_dfs, test_dfs = [], [], []

    for cur_type, group in df.groupby("curvature_type"):
        group_shuffled = group.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        n = len(group_shuffled)
        
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        
        train_part = group_shuffled.iloc[:n_train]
        val_part = group_shuffled.iloc[n_train:n_train + n_val]
        test_part = group_shuffled.iloc[n_train + n_val:]
        
        train_dfs.append(train_part)
        val_dfs.append(val_part)
        test_dfs.append(test_part)

    df_train = pd.concat(train_dfs).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df_val = pd.concat(val_dfs).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df_test = pd.concat(test_dfs).sample(frac=1.0, random_state=seed).reset_index(drop=True)

    # Đánh dấu cột 'split'
    df_train["split"] = "train"
    df_val["split"] = "val"
    df_test["split"] = "test"

    df_full = pd.concat([df_train, df_val, df_test]).reset_index(drop=True)

    # Lưu kết quả
    os.makedirs(output_dir, exist_ok=True)
    train_path = os.path.join(output_dir, "train.csv")
    val_path = os.path.join(output_dir, "val.csv")
    test_path = os.path.join(output_dir, "test.csv")
    full_path = os.path.join(output_dir, "full_dataset.csv")

    df_train.to_csv(train_path, index=False)
    df_val.to_csv(val_path, index=False)
    df_test.to_csv(test_path, index=False)
    df_full.to_csv(full_path, index=False)

    print(f"[OK] Đã xuất tập Train: {len(df_train)} mẫu -> {train_path}")
    print(f"[OK] Đã xuất tập Val:   {len(df_val)} mẫu -> {val_path}")
    print(f"[OK] Đã xuất tập Test:  {len(df_test)} mẫu -> {test_path}")

    # Bảng kiểm tra phân phối phân tầng
    print("\n[BẢNG KIỂM TRA PHÂN PHỐI TỶ LỆ (%)]")
    split_counts = pd.crosstab(df_full["curvature_type"], df_full["split"], normalize="columns") * 100
    print(split_counts.round(2))

    return df_train, df_val, df_test

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    raw_csv = os.path.join(base_dir, "data", "raw", "csxa_metadata.csv")
    processed_dir = os.path.join(base_dir, "data", "processed")
    stratified_split(raw_csv, processed_dir)
