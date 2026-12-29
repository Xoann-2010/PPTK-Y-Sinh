"""
================================================================================
KỊCH BẢN ĐIỀU PHỐI TRIỂN KHAI TUẦN 2 (WEEK 2 MASTER ORCHESTRATOR)
- Nạp sẵn toàn bộ ảnh cache 384x384 vào RAM (loại bỏ độ trễ I/O Windows)
- Hiển thị đầy đủ thời gian thực (Real-time timestamps & elapsed wall-clock)
- Huấn luyện đối chuẩn 3 cấu hình Baseline:
  1. ResNet-18 + MSE Loss
  2. ResNet-18 + Smooth L1 Loss
  3. ResNet-34 + Smooth L1 Loss
================================================================================
"""

import os
import sys
import time
from datetime import datetime
import pandas as pd

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(BASE_DIR, "src")
sys.path.append(SRC_DIR)

from dataset import prepare_preprocessed_cache, CSXADataset
from metrics import compute_regression_metrics
from train_baseline import train_experiment, format_duration
from visualize_week2 import plot_preprocessing_samples, plot_training_curves, plot_val_scatter


def load_existing_week2_experiment(base_dir: str, backbone: str, loss_name: str):
    """Nạp lại checkpoint & kết quả baseline Tuần 2 (Tuần 9 học kỳ) nếu đã có sẵn."""
    exp_name = f"{backbone}_{loss_name}"
    log_dir = os.path.join(base_dir, "outputs", "logs")
    table2_csv = os.path.join(base_dir, "outputs", "tables", "table2_week2_baseline.csv")
    _raw_ckpt = os.path.join(base_dir, "data", "raw", "checkpoints", f"best_{exp_name}.pth")
    ckpt_path = _raw_ckpt if os.path.exists(_raw_ckpt) else os.path.join(base_dir, "outputs", "checkpoints", f"best_{exp_name}.pth")
    hist_path = os.path.join(log_dir, f"history_{exp_name}.csv")
    preds_path = os.path.join(log_dir, f"val_preds_{exp_name}.csv")

    if not all(os.path.exists(p) for p in [ckpt_path, hist_path, preds_path, table2_csv]):
        return None
    t2_df = pd.read_csv(table2_csv)
    t2_row = t2_df[t2_df["Experiment"] == exp_name]
    if len(t2_row) == 0:
        return None
    r0 = t2_row.iloc[0]
    hist_df = pd.read_csv(hist_path)
    pred_df = pd.read_csv(preds_path)
    if "error" not in pred_df.columns:
        pred_df["error"] = pred_df["y_pred"] - pred_df["y_true"]

    metrics = compute_regression_metrics(pred_df["y_true"].values, pred_df["y_pred"].values)
    metrics.update({
        "experiment": exp_name,
        "backbone": backbone,
        "loss_fn": loss_name,
        "best_epoch": int(r0["Best Epoch"]),
        "start_time": str(r0["Start Time"]),
        "end_time": str(r0["End Time"]),
        "avg_epoch_s": float(r0["Avg s/Epoch"]),
        "train_time_s": float(r0["Real Time (s)"]),
    })
    print(f"[REUSE W2] {exp_name:22s} | Best Ep {metrics['best_epoch']:02d} | Val MAE: {metrics['mae']:.4f}°", flush=True)
    return metrics, hist_df, pred_df


def export_table2(results_list: list, tables_dir: str):
    os.makedirs(tables_dir, exist_ok=True)
    df_res = pd.DataFrame(results_list)

    cols_order = [
        "experiment", "backbone", "loss_fn", "best_epoch",
        "mae", "rmse", "medae", "r2", "pearson_r",
        "within_3deg_pct", "within_5deg_pct",
        "start_time", "end_time", "avg_epoch_s", "train_time_s"
    ]
    df_res = df_res[cols_order]
    df_display = df_res.rename(columns={
        "experiment": "Experiment",
        "backbone": "Backbone",
        "loss_fn": "Loss Function",
        "best_epoch": "Best Epoch",
        "mae": "Val MAE (°)",
        "rmse": "Val RMSE (°)",
        "medae": "Median AE (°)",
        "r2": "R²",
        "pearson_r": "Pearson r",
        "within_3deg_pct": "≤ 3° (%)",
        "within_5deg_pct": "≤ 5° (%)",
        "start_time": "Start Time",
        "end_time": "End Time",
        "avg_epoch_s": "Avg s/Epoch",
        "train_time_s": "Real Time (s)",
    })

    csv_path = os.path.join(tables_dir, "table2_week2_baseline.csv")
    md_path = os.path.join(tables_dir, "table2_week2_baseline.md")
    tex_path = os.path.join(tables_dir, "table2_week2_baseline.tex")

    df_display.to_csv(csv_path, index=False)

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Table 2: Week 2 Baseline Regression Performance on Validation Set (N=743)\n\n")
        f.write(df_display.to_markdown(index=False))
        f.write("\n")

    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(df_display.to_latex(index=False, caption="Baseline Deep Regression Comparison on Validation Set", label="tab:week2_baseline"))

    print(f"\n[OK] Đã xuất Bảng 2 (Table 2) tại:\n  - {csv_path}\n  - {md_path}\n  - {tex_path}", flush=True)
    return df_display


def main():
    t0 = time.time()
    start_dt = datetime.now()
    print("=" * 86, flush=True)
    print(f"[{start_dt.strftime('%Y-%m-%d %H:%M:%S')}] [BẮT ĐẦU] CHẠY LẠI TUẦN 2 (CHẾ ĐỘ RAM-CACHED + HIỂN THỊ THỜI GIAN THỰC)", flush=True)
    print("=" * 86, flush=True)

    figures_dir = os.path.join(BASE_DIR, "outputs", "figures")
    tables_dir = os.path.join(BASE_DIR, "outputs", "tables")
    os.makedirs(figures_dir, exist_ok=True)
    os.makedirs(tables_dir, exist_ok=True)

    # Bước 1: Kiểm tra bộ đệm ảnh & nạp trực tiếp vào RAM
    t_step1 = time.time()
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] [BƯỚC 1/3] KIỂM TRA CACHE & NẠP TOÀN BỘ ẢNH VÀO RAM...", flush=True)
    full_csv = os.path.join(BASE_DIR, "data", "processed", "full_dataset.csv")
    train_csv = os.path.join(BASE_DIR, "data", "processed", "train.csv")
    val_csv = os.path.join(BASE_DIR, "data", "processed", "val.csv")
    img_dir = os.path.join(BASE_DIR, "data", "raw", "datasets-PNG", "datasets-PNG")
    cache_dir = os.path.join(BASE_DIR, "data", "raw", "cache_384_clahe")

    prepare_preprocessed_cache(full_csv, img_dir, cache_dir, img_size=384, use_clahe=True)
    plot_preprocessing_samples(BASE_DIR, figures_dir, img_size=384)

    train_ds = CSXADataset(train_csv, img_dir, img_size=384, is_train=True, use_clahe=True, cache_dir=cache_dir, preload_ram=True)
    val_ds = CSXADataset(val_csv, img_dir, img_size=384, is_train=False, use_clahe=True, cache_dir=cache_dir, preload_ram=True)
    print(f"[{datetime.now().strftime('%H:%M:%S')}] -> Hoàn tất Bước 1 trong {time.time() - t_step1:.2f}s", flush=True)

    # Bước 2: Chạy thực nghiệm Baseline (ResNet-18 MSE, ResNet-18 SmoothL1, ResNet-34 SmoothL1)
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] [BƯỚC 2/3] HUẤN LUYỆN VÀ ĐỐI CHUẨN 3 CẤU HÌNH BASELINE...", flush=True)
    configs = [
        {"backbone": "resnet18", "loss_name": "mse", "label": "ResNet-18 (MSE)"},
        {"backbone": "resnet18", "loss_name": "smooth_l1", "label": "ResNet-18 (Smooth L1)"},
        {"backbone": "resnet34", "loss_name": "smooth_l1", "label": "ResNet-34 (Smooth L1)"},
    ]

    results = []
    histories = {}
    best_overall_mae = float("inf")
    best_pred_df = None
    best_label = ""
    best_metrics_dict = None

    for cfg in configs:
        reused = load_existing_week2_experiment(BASE_DIR, cfg["backbone"], cfg["loss_name"])
        if reused is not None:
            metrics, hist_df, pred_df = reused
        else:
            metrics, hist_df, pred_df = train_experiment(
                base_dir=BASE_DIR,
                backbone=cfg["backbone"],
                loss_name=cfg["loss_name"],
                epochs=25,
                batch_size=32,
                lr=3e-4,
                img_size=384,
                patience=8,
                num_workers=0,
                seed=42,
                train_ds=train_ds,
                val_ds=val_ds,
            )
        results.append(metrics)
        histories[cfg["label"]] = hist_df

        if metrics["mae"] < best_overall_mae:
            best_overall_mae = metrics["mae"]
            best_pred_df = pred_df
            best_label = cfg["label"]
            best_metrics_dict = metrics

    # Bước 3: Xuất Bảng 2 và Biểu đồ đánh giá Baseline
    t_step3 = time.time()
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] [BƯỚC 3/3] TỔNG HỢP BẢNG SỐ LIỆU & BIỂU ĐỒ TUẦN 2...", flush=True)
    table2 = export_table2(results, tables_dir)
    print("\n[BẢNG 2: KẾT QUẢ BASELINE & THỜI GIAN CHẠY THỰC TUẦN 2]", flush=True)
    print(table2.to_string(index=False), flush=True)

    plot_training_curves(histories, figures_dir)
    plot_val_scatter(best_pred_df, best_label, best_metrics_dict, figures_dir)
    print(f"[{datetime.now().strftime('%H:%M:%S')}] -> Hoàn tất Bước 3 trong {time.time() - t_step3:.2f}s", flush=True)

    elapsed = time.time() - t0
    end_dt = datetime.now()
    print("\n" + "=" * 86, flush=True)
    print(f"[{end_dt.strftime('%Y-%m-%d %H:%M:%S')}] [HOÀN THÀNH] TOÀN BỘ KẾ HOẠCH TUẦN 2!", flush=True)
    print(f"  - Bắt đầu:        {start_dt.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    print(f"  - Kết thúc:       {end_dt.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    print(f"  - Tổng thời gian: {format_duration(elapsed)} ({elapsed:.2f} giây)", flush=True)
    print("=" * 86, flush=True)


if __name__ == "__main__":
    main()
