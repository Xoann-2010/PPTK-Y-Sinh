"""
Module Tính toán Các Chỉ số Đánh giá Hồi quy và Lâm sàng
"""

import numpy as np
import scipy.stats as stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Tính toàn bộ các chỉ số đánh giá định lượng hồi quy và ngưỡng lâm sàng."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)

    diff = y_pred - y_true
    abs_err = np.abs(diff)
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    medae = float(np.median(abs_err))
    r2 = float(r2_score(y_true, y_pred))

    if np.std(y_pred) > 1e-8 and np.std(y_true) > 1e-8:
        pearson_r, pearson_p = stats.pearsonr(y_true, y_pred)
    else:
        pearson_r, pearson_p = 0.0, 1.0

    within_3deg = float(np.mean(abs_err <= 3.0) * 100.0)
    within_5deg = float(np.mean(abs_err <= 5.0) * 100.0)

    # Độ lệch hệ thống (Bias = trung bình (Dự đoán - Thực tế)) và độ lệch chuẩn của hiệu số
    bias = float(np.mean(diff))
    sd_diff = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0

    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "medae": round(medae, 4),
        "r2": round(r2, 4),
        "pearson_r": round(float(pearson_r), 4),
        "pearson_p": float(pearson_p),
        "within_3deg_pct": round(within_3deg, 2),
        "within_5deg_pct": round(within_5deg, 2),
        "bias": round(bias, 4),
        "sd_diff": round(sd_diff, 4),
    }
