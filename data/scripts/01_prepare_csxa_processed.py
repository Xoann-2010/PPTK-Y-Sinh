#!/usr/bin/env python3
"""Kiểm tra hoặc tái tạo các tệp CSV sạch trong data/processed/ từ data/raw/csxa_metadata.csv."""
from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_META = ROOT / "data" / "raw" / "csxa_metadata.csv"
PROCESSED = ROOT / "data" / "processed"
REQUIRED = [
    "full_dataset.csv",
    "train.csv",
    "val.csv",
    "test.csv",
    "test_paired_predictions.csv",
]


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8", errors="replace")

    PROCESSED.mkdir(parents=True, exist_ok=True)
    missing = [name for name in REQUIRED if not (PROCESSED / name).is_file()]

    if missing and RAW_META.is_file():
        sys.path.insert(0, str(ROOT / "src"))
        from split_dataset import stratified_split

        stratified_split(str(RAW_META), str(PROCESSED), seed=42)
        missing = [name for name in REQUIRED if not (PROCESSED / name).is_file()]

    if missing:
        print(f"Thiếu tệp dữ liệu đã xử lý: {', '.join(missing)}", file=sys.stderr)
        return 1

    df_full = pd.read_csv(PROCESSED / "full_dataset.csv")
    df_train = pd.read_csv(PROCESSED / "train.csv")
    df_val = pd.read_csv(PROCESSED / "val.csv")
    df_test = pd.read_csv(PROCESSED / "test.csv")
    df_paired = pd.read_csv(PROCESSED / "test_paired_predictions.csv")

    assert len(df_full) == len(df_train) + len(df_val) + len(df_test) == 4962
    assert set(df_train["patient_id"]).isdisjoint(df_val["patient_id"])
    assert set(df_train["patient_id"]).isdisjoint(df_test["patient_id"])
    assert set(df_val["patient_id"]).isdisjoint(df_test["patient_id"])
    assert len(df_paired) == len(df_test) == 748
    assert df_paired.isna().sum().sum() == 0

    print(
        f"[OK] Đã xác minh data/processed/: full={len(df_full)}, "
        f"train={len(df_train)}, val={len(df_val)}, test={len(df_test)}, "
        f"test_paired_predictions={len(df_paired)} (không trùng mã, không thiếu dữ liệu)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
