"""
================================================================================
KỊCH BẢN ĐIỀU PHỐI TRIỂN KHAI TUẦN 3 (WEEK 3 MASTER ORCHESTRATOR)
- Tối ưu hóa GPU RTX 4050 (6GB VRAM): truyền tải uint8 + chuẩn hóa ImageNet trên GPU,
  kết hợp batch_size=16 & grad_accum_steps=2 cho các kiến trúc lớn (effective batch=32).
- Bước 1: Nạp sẵn 4.962 ảnh 384x384 (CLAHE + Letterbox) vào RAM dưới dạng uint8.
- Bước 2: Nghiên cứu cắt lớp Hàm mất mát (Ablation Study: MSE, L1, Smooth L1, Wing)
  trên ResNet-18 (kế thừa resnet18_mse & resnet18_smooth_l1 từ Tuần 2).
- Bước 3: Đối chuẩn các Kiến trúc Hiện đại (ResNet-50, EfficientNetV2-S, ConvNeXt-Tiny)
  so sánh với Baseline Tuần 2 (ResNet-18, ResNet-34).
- Bước 4: Tổ hợp Đa mô hình (Equal-Weight & Optimal Convex-Weight Ensemble),
  phân tích phân nhóm giải phẫu & lâm sàng, xuất Bảng 3-5 và Hình 7-9 (DPI 300).
================================================================================
"""

import json
import os
import sys
import time
from datetime import datetime
import numpy as np
import pandas as pd
from scipy.optimize import minimize

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(BASE_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.append(SRC_DIR)

from dataset import prepare_preprocessed_cache, CSXADataset
from metrics import compute_regression_metrics
from losses import LOSS_DISPLAY_NAMES
from train_baseline import train_experiment, format_duration
from visualize_week3 import (
    plot_loss_ablation,
    plot_backbone_comparison,
    plot_ensemble_scatter_and_subgroups,
)


BACKBONE_DISPLAY_NAMES = {
    "resnet18": "ResNet-18",
    "resnet34": "ResNet-34",
    "resnet50": "ResNet-50",
    "efficientnet_v2_s": "EfficientNetV2-S",
    "convnext_tiny": "ConvNeXt-Tiny",
}


def load_week2_experiment(base_dir: str, exp_name: str, backbone: str, loss_fn: str):
    """Nạp lại kết quả chuẩn đã chạy trong Tuần 2 (checkpoint, history, val_preds, real-time)."""
    log_dir = os.path.join(base_dir, "outputs", "logs")
    table2_csv = os.path.join(base_dir, "outputs", "tables", "table2_week2_baseline.csv")
    _raw_ckpt = os.path.join(base_dir, "data", "raw", "checkpoints", f"best_{exp_name}.pth")
    ckpt_path = _raw_ckpt if os.path.exists(_raw_ckpt) else os.path.join(base_dir, "outputs", "checkpoints", f"best_{exp_name}.pth")
    hist_path = os.path.join(log_dir, f"history_{exp_name}.csv")
    preds_path = os.path.join(log_dir, f"val_preds_{exp_name}.csv")

    for p in [ckpt_path, hist_path, preds_path, table2_csv]:
        if not os.path.exists(p):
            raise FileNotFoundError(f"Thiếu file Tuần 2 để kế thừa: {p}")

    hist_df = pd.read_csv(hist_path)
    pred_df = pd.read_csv(preds_path)
    if "error" not in pred_df.columns:
        pred_df["error"] = np.round(pred_df["y_pred"] - pred_df["y_true"], 4)

    t2_df = pd.read_csv(table2_csv)
    t2_row = t2_df[t2_df["Experiment"] == exp_name]
    if len(t2_row) == 0:
        raise ValueError(f"Không tìm thấy '{exp_name}' trong {table2_csv}")
    t2_row = t2_row.iloc[0]

    metrics = compute_regression_metrics(pred_df["y_true"].values, pred_df["y_pred"].values)
    metrics.update({
        "experiment": exp_name,
        "backbone": backbone,
        "loss_fn": loss_fn,
        "best_epoch": int(t2_row["Best Epoch"]),
        "epochs_run": int(len(hist_df)),
        "start_time": f"{t2_row['Start Time']} (W2)",
        "end_time": f"{t2_row['End Time']} (W2)",
        "avg_epoch_s": float(t2_row["Avg s/Epoch"]),
        "train_time_s": float(t2_row["Real Time (s)"]),
        "reused_from": "Week 2",
    })
    print(
        f"[REUSE W2] {exp_name:22s} | Best Ep {metrics['best_epoch']:02d}/{metrics['epochs_run']:02d} | "
        f"Val MAE: {metrics['mae']:.4f}° | <=5°: {metrics['within_5deg_pct']:.2f}% | "
        f"Real Time: {metrics['train_time_s']:.2f}s",
        flush=True,
    )
    return metrics, hist_df, pred_df


def load_or_run_experiment(
    base_dir: str,
    backbone: str,
    loss_name: str,
    epochs: int,
    batch_size: int,
    grad_accum_steps: int,
    lr: float,
    patience: int,
    seed: int,
    train_ds: CSXADataset,
    val_ds: CSXADataset,
):
    """Nạp cache Tuần 3 nếu đã hoàn tất trước đó, hoặc chạy huấn luyện mới trên GPU."""
    exp_name = f"{backbone}_{loss_name}"
    log_dir = os.path.join(base_dir, "outputs", "logs")
    _raw_ckpt = os.path.join(base_dir, "data", "raw", "checkpoints", f"best_{exp_name}.pth")
    ckpt_path = _raw_ckpt if os.path.exists(_raw_ckpt) else os.path.join(base_dir, "outputs", "checkpoints", f"best_{exp_name}.pth")
    hist_path = os.path.join(log_dir, f"history_{exp_name}.csv")
    preds_path = os.path.join(log_dir, f"val_preds_{exp_name}.csv")
    meta_path = os.path.join(log_dir, f"meta_{exp_name}.json")

    if all(os.path.exists(p) for p in [ckpt_path, hist_path, preds_path, meta_path]):
        with open(meta_path, "r", encoding="utf-8") as f:
            metrics = json.load(f)
        hist_df = pd.read_csv(hist_path)
        pred_df = pd.read_csv(preds_path)
        print(
            f"[CACHE HIT] {exp_name:22s} | Best Ep {metrics['best_epoch']:02d}/{metrics['epochs_run']:02d} | "
            f"Val MAE: {metrics['mae']:.4f}° | <=5°: {metrics['within_5deg_pct']:.2f}% | "
            f"Real Time: {metrics['train_time_s']:.2f}s",
            flush=True,
        )
        return metrics, hist_df, pred_df

    return train_experiment(
        base_dir=base_dir,
        backbone=backbone,
        loss_name=loss_name,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        img_size=384,
        patience=patience,
        num_workers=0,
        seed=seed,
        train_ds=train_ds,
        val_ds=val_ds,
        grad_accum_steps=grad_accum_steps,
    )


def optimize_ensemble_weights(preds_matrix: np.ndarray, y_true: np.ndarray) -> np.ndarray:
    """
    Tìm tổ hợp lồi w (w_k >= 0, sum(w) = 1) tối thiểu hóa Validation MAE.
    Kết hợp SLSQP trên hàm mục tiêu Charbonnier trơn + tìm kiếm đa điểm khởi tạo trên simplex.
    """
    n_models = preds_matrix.shape[1]

    def smooth_mae_obj(w):
        pred = preds_matrix @ w
        return float(np.mean(np.sqrt((pred - y_true) ** 2 + 1e-4)))

    def exact_mae_obj(w):
        pred = preds_matrix @ w
        return float(np.mean(np.abs(pred - y_true)))

    bounds = [(0.0, 1.0)] * n_models
    constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}

    candidates = [np.ones(n_models) / n_models]
    for i in range(n_models):
        w_one = np.zeros(n_models)
        w_one[i] = 1.0
        candidates.append(w_one)

    rng = np.random.default_rng(42)
    for _ in range(12):
        candidates.append(rng.dirichlet(np.ones(n_models)))

    best_w = candidates[0]
    best_mae = exact_mae_obj(best_w)

    for w0 in candidates:
        res = minimize(
            smooth_mae_obj,
            w0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 400, "ftol": 1e-9},
        )
        if res.success:
            w_cand = np.clip(res.x, 0.0, 1.0)
            w_cand /= w_cand.sum()
            mae_cand = exact_mae_obj(w_cand)
            if mae_cand < best_mae:
                best_mae = mae_cand
                best_w = w_cand

    # Tinh chỉnh tọa độ nhẹ trên simplex để tối thiểu hóa chính xác MAE
    improved = True
    step = 0.02
    while step >= 0.002:
        improved = False
        for i in range(n_models):
            for j in range(n_models):
                if i == j or best_w[j] < step:
                    continue
                w_try = best_w.copy()
                w_try[i] += step
                w_try[j] -= step
                m_try = exact_mae_obj(w_try)
                if m_try < best_mae - 1e-7:
                    best_mae = m_try
                    best_w = w_try
                    improved = True
        if not improved:
            step *= 0.5

    best_w = np.clip(best_w, 0.0, 1.0)
    best_w /= best_w.sum()
    return best_w


def export_table(df_display: pd.DataFrame, out_dir: str, stem: str, title: str, latex_caption: str, latex_label: str):
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, f"{stem}.csv")
    md_path = os.path.join(out_dir, f"{stem}.md")
    tex_path = os.path.join(out_dir, f"{stem}.tex")

    df_display.to_csv(csv_path, index=False)
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(f"# {title}\n\n")
        f.write(df_display.to_markdown(index=False))
        f.write("\n")
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(df_display.to_latex(index=False, caption=latex_caption, label=latex_label))

    print(f"[OK] Đã xuất {stem}.{{csv,md,tex}} tại {out_dir}", flush=True)


def compute_subgroup_table(val_meta_df: pd.DataFrame, best_single_df: pd.DataFrame, single_label: str, ens_df: pd.DataFrame, ens_label: str):
    """Phân tích sai số theo 4 nhóm độ cong và nhóm triệu chứng lâm sàng trên tập Validation."""
    rows = []

    def _eval_subset(pred_df: pd.DataFrame, model_name: str, group_type: str, group_val: str):
        m = compute_regression_metrics(pred_df["y_true"].values, pred_df["y_pred"].values)
        max_err = float(pred_df["abs_error"].max())
        rows.append({
            "Model": model_name,
            "Subgroup Category": group_type,
            "Subgroup": group_val,
            "N": len(pred_df),
            "MAE (°)": m["mae"],
            "RMSE (°)": m["rmse"],
            "Median AE (°)": m["medae"],
            "Max Error (°)": round(max_err, 2),
            "Bias (°)": m["bias"],
            "≤ 3° (%)": m["within_3deg_pct"],
            "≤ 5° (%)": m["within_5deg_pct"],
        })

    for m_label, p_df in [(single_label, best_single_df), (ens_label, ens_df)]:
        merged = p_df.merge(val_meta_df[["patient_id", "symptom"]], on="patient_id", how="left")
        _eval_subset(merged, m_label, "Overall", "All Validation")
        for cur in ["Straight", "Lordosis", "S-shaped", "Kyphosis"]:
            sub = merged[merged["curvature_type"] == cur]
            if len(sub) > 0:
                _eval_subset(sub, m_label, "Curvature Type", cur)
        for sym in ["Symptomatic", "Asymptomatic"]:
            sub = merged[merged["symptom"] == sym]
            if len(sub) > 0:
                _eval_subset(sub, m_label, "Clinical Status", sym)

    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    start_dt = datetime.now()
    print("=" * 88, flush=True)
    print(f"[{start_dt.strftime('%Y-%m-%d %H:%M:%S')}] [BẮT ĐẦU] KẾ HOẠCH TUẦN 3 (LOSS ABLATION + MODERN BACKBONES + ENSEMBLE)", flush=True)
    print("=" * 88, flush=True)

    figures_dir = os.path.join(BASE_DIR, "outputs", "figures")
    tables_dir = os.path.join(BASE_DIR, "outputs", "tables")
    ckpt_dir = os.path.join(BASE_DIR, "outputs", "checkpoints")
    log_dir = os.path.join(BASE_DIR, "outputs", "logs")
    for d in [figures_dir, tables_dir, ckpt_dir, log_dir]:
        os.makedirs(d, exist_ok=True)

    # =========================================================================
    # BƯỚC 1: KIỂM TRA CACHE & NẠP TOÀN BỘ ẢNH VÀO RAM DẠNG UINT8
    # =========================================================================
    t_s1 = time.time()
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] [BƯỚC 1/4] KIỂM TRA CACHE & NẠP RAM (UINT8 GPU-NORMALIZED MODE)...", flush=True)
    full_csv = os.path.join(BASE_DIR, "data", "processed", "full_dataset.csv")
    train_csv = os.path.join(BASE_DIR, "data", "processed", "train.csv")
    val_csv = os.path.join(BASE_DIR, "data", "processed", "val.csv")
    img_dir = os.path.join(BASE_DIR, "data", "raw", "datasets-PNG", "datasets-PNG")
    cache_dir = os.path.join(BASE_DIR, "data", "raw", "cache_384_clahe")

    prepare_preprocessed_cache(full_csv, img_dir, cache_dir, img_size=384, use_clahe=True)
    train_ds = CSXADataset(train_csv, img_dir, img_size=384, is_train=True, use_clahe=True, cache_dir=cache_dir, preload_ram=True, return_uint8=True)
    val_ds = CSXADataset(val_csv, img_dir, img_size=384, is_train=False, use_clahe=True, cache_dir=cache_dir, preload_ram=True, return_uint8=True)
    print(f"[{datetime.now().strftime('%H:%M:%S')}] -> Hoàn tất Bước 1 trong {time.time() - t_s1:.2f}s", flush=True)

    # =========================================================================
    # BƯỚC 2: NGHIÊN CỨU CẮT LỚP HÀM MẤT MÁT TRÊN RESNET-18 (LOSS ABLATION)
    # =========================================================================
    t_s2 = time.time()
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] [BƯỚC 2/4] NGHIÊN CỨU CẮT LỚP HÀM MẤT MÁT (RESNET-18)...", flush=True)

    m_r18_mse, h_r18_mse, p_r18_mse = load_week2_experiment(BASE_DIR, "resnet18_mse", "resnet18", "mse")
    m_r18_l1, h_r18_l1, p_r18_l1 = load_or_run_experiment(
        BASE_DIR, "resnet18", "l1", epochs=20, batch_size=32, grad_accum_steps=1, lr=3e-4, patience=7, seed=42, train_ds=train_ds, val_ds=val_ds
    )
    m_r18_sl1, h_r18_sl1, p_r18_sl1 = load_week2_experiment(BASE_DIR, "resnet18_smooth_l1", "resnet18", "smooth_l1")
    m_r18_wing, h_r18_wing, p_r18_wing = load_or_run_experiment(
        BASE_DIR, "resnet18", "wing", epochs=20, batch_size=32, grad_accum_steps=1, lr=3e-4, patience=7, seed=42, train_ds=train_ds, val_ds=val_ds
    )

    ablation_records = [m_r18_mse, m_r18_l1, m_r18_sl1, m_r18_wing]
    ablation_histories = {
        "MSE Loss": h_r18_mse,
        "L1 Loss (MAE)": h_r18_l1,
        "Smooth L1 (β=2.0°)": h_r18_sl1,
        "Wing Loss (w=5°, ε=1°)": h_r18_wing,
    }
    ablation_preds = {
        "mse": p_r18_mse,
        "l1": p_r18_l1,
        "smooth_l1": p_r18_sl1,
        "wing": p_r18_wing,
    }

    df_ablation_raw = pd.DataFrame(ablation_records)
    df_ablation_raw["display_label"] = df_ablation_raw["loss_fn"].map(LOSS_DISPLAY_NAMES)

    table3_df = df_ablation_raw[[
        "experiment", "display_label", "best_epoch", "epochs_run",
        "mae", "rmse", "medae", "r2", "pearson_r",
        "within_3deg_pct", "within_5deg_pct", "bias", "sd_diff",
        "start_time", "end_time", "avg_epoch_s", "train_time_s",
    ]].rename(columns={
        "experiment": "Experiment",
        "display_label": "Loss Function",
        "best_epoch": "Best Epoch",
        "epochs_run": "Epochs Run",
        "mae": "Val MAE (°)",
        "rmse": "Val RMSE (°)",
        "medae": "Median AE (°)",
        "r2": "R²",
        "pearson_r": "Pearson r",
        "within_3deg_pct": "≤ 3° (%)",
        "within_5deg_pct": "≤ 5° (%)",
        "bias": "Bias (°)",
        "sd_diff": "SD Diff (°)",
        "start_time": "Start Time",
        "end_time": "End Time",
        "avg_epoch_s": "Avg s/Epoch",
        "train_time_s": "Real Time (s)",
    })
    export_table(
        table3_df,
        tables_dir,
        "table3_week3_loss_ablation",
        "Table 3: Loss Function Ablation Study on ResNet-18 (Validation Set N=743)",
        "Loss Function Ablation Study on ResNet-18 (Validation N=743)",
        "tab:week3_loss_ablation",
    )
    print("\n[BẢNG 3: KẾT QUẢ CẮT LỚP HÀM MẤT MÁT TRÊN RESNET-18]", flush=True)
    print(table3_df.to_string(index=False), flush=True)

    plot_loss_ablation(df_ablation_raw, ablation_histories, figures_dir)

    # Chọn hàm mất mát tối ưu giữa Smooth L1 và Wing Loss để huấn luyện các Modern Backbones
    best_r18_loss = "wing" if m_r18_wing["mae"] <= m_r18_sl1["mae"] else "smooth_l1"
    best_r18_overall = min(ablation_records, key=lambda d: d["mae"])
    best_r18_pred_df = ablation_preds[best_r18_overall["loss_fn"]]
    print(
        f"[{datetime.now().strftime('%H:%M:%S')}] -> Hàm mất mát tối ưu cho Modern Backbones: {best_r18_loss.upper()} "
        f"(Wing={m_r18_wing['mae']:.4f}° vs SmoothL1={m_r18_sl1['mae']:.4f}°). Hoàn tất Bước 2 trong {time.time() - t_s2:.2f}s",
        flush=True,
    )

    # =========================================================================
    # BƯỚC 3: ĐỐI CHUẨN CÁC KIẾN TRÚC HIỆN ĐẠI (MODERN BACKBONES BENCHMARKING)
    # =========================================================================
    t_s3 = time.time()
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] [BƯỚC 3/4] ĐỐI CHUẨN CÁC KIẾN TRÚC HIỆN ĐẠI (BATCH=16 x ACCUM=2)...", flush=True)

    m_r34_sl1, h_r34_sl1, p_r34_sl1 = load_week2_experiment(BASE_DIR, "resnet34_smooth_l1", "resnet34", "smooth_l1")

    m_r50, h_r50, p_r50 = load_or_run_experiment(
        BASE_DIR, "resnet50", best_r18_loss, epochs=18, batch_size=16, grad_accum_steps=2, lr=2.5e-4, patience=6, seed=42, train_ds=train_ds, val_ds=val_ds
    )
    m_eff, h_eff, p_eff = load_or_run_experiment(
        BASE_DIR, "efficientnet_v2_s", best_r18_loss, epochs=18, batch_size=16, grad_accum_steps=2, lr=2.5e-4, patience=6, seed=42, train_ds=train_ds, val_ds=val_ds
    )
    m_cnx, h_cnx, p_cnx = load_or_run_experiment(
        BASE_DIR, "convnext_tiny", best_r18_loss, epochs=18, batch_size=16, grad_accum_steps=2, lr=2.0e-4, patience=6, seed=42, train_ds=train_ds, val_ds=val_ds
    )

    print(f"[{datetime.now().strftime('%H:%M:%S')}] -> Hoàn tất Bước 3 trong {time.time() - t_s3:.2f}s", flush=True)

    # =========================================================================
    # BƯỚC 4: TỔ HỢP ĐA MÔ HÌNH (MULTI-MODEL ENSEMBLE) & PHÂN TÍCH PHÂN NHÓM
    # =========================================================================
    t_s4 = time.time()
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] [BƯỚC 4/4] TỔ HỢP ĐA MÔ HÌNH & PHÂN TÍCH PHÂN NHÓM...", flush=True)

    single_models = [
        (best_r18_overall, best_r18_pred_df, f"ResNet-18 ({LOSS_DISPLAY_NAMES[best_r18_overall['loss_fn']]})"),
        (m_r34_sl1, p_r34_sl1, "ResNet-34 (Smooth L1)"),
        (m_r50, p_r50, f"ResNet-50 ({LOSS_DISPLAY_NAMES[best_r18_loss]})"),
        (m_eff, p_eff, f"EfficientNetV2-S ({LOSS_DISPLAY_NAMES[best_r18_loss]})"),
        (m_cnx, p_cnx, f"ConvNeXt-Tiny ({LOSS_DISPLAY_NAMES[best_r18_loss]})"),
    ]

    # Khớp chính xác thứ tự patient_id giữa toàn bộ 5 mô hình
    ref_df = single_models[0][1][["patient_id", "curvature_type", "y_true"]].sort_values("patient_id").reset_index(drop=True)
    y_true_ref = ref_df["y_true"].values
    pred_cols = []
    model_names_ordered = []

    for m_dict, p_df, disp_name in single_models:
        m_dict["display_name"] = disp_name
        p_sorted = p_df.sort_values("patient_id").reset_index(drop=True)
        if not (p_sorted["patient_id"].values == ref_df["patient_id"].values).all():
            raise ValueError(f"Lệch patient_id khi ghép Ensemble cho mô hình {m_dict['experiment']}")
        if not np.allclose(p_sorted["y_true"].values, y_true_ref, atol=1e-3):
            raise ValueError(f"Lệch y_true khi ghép Ensemble cho mô hình {m_dict['experiment']}")
        pred_cols.append(p_sorted["y_pred"].values)
        model_names_ordered.append(m_dict["experiment"])

    preds_matrix = np.column_stack(pred_cols)

    # 4A. Equal-Weight Ensemble (5 kiến trúc đa dạng)
    w_equal = np.ones(len(single_models)) / len(single_models)
    y_pred_eq = preds_matrix @ w_equal
    m_eq = compute_regression_metrics(y_true_ref, y_pred_eq)
    m_eq.update({
        "experiment": "ensemble_equal_5",
        "backbone": "5-Arch Equal Ensemble",
        "loss_fn": "mixed",
        "display_name": "Ensemble (Equal 5-Arch)",
        "best_epoch": 0,
        "epochs_run": 0,
        "start_time": "Ensemble",
        "end_time": "Inference",
        "avg_epoch_s": 0.0,
        "train_time_s": 0.0,
    })

    # 4B. Optimal Convex-Weight Ensemble (SLSQP + Coordinate Polish trên simplex)
    w_opt = optimize_ensemble_weights(preds_matrix, y_true_ref)
    y_pred_opt = preds_matrix @ w_opt
    m_opt = compute_regression_metrics(y_true_ref, y_pred_opt)
    m_opt.update({
        "experiment": "ensemble_weighted_opt",
        "backbone": "Optimal Weighted Ensemble",
        "loss_fn": "mixed",
        "display_name": "Ensemble (Weighted Opt)",
        "best_epoch": 0,
        "epochs_run": 0,
        "start_time": "Ensemble",
        "end_time": "Inference",
        "avg_epoch_s": 0.0,
        "train_time_s": 0.0,
    })

    print("\n[ENSEMBLE WEIGHTS] Trọng số tối ưu cho 5 kiến trúc:", flush=True)
    for exp_n, w_val in zip(model_names_ordered, w_opt):
        print(f"  - {exp_n:28s}: {w_val:.4f} ({w_val * 100:.1f}%)", flush=True)

    # Lưu dự đoán của mô hình Ensemble tốt nhất (Weighted Opt) và cấu hình cho Tuần 4
    best_ens_pred = y_pred_opt if m_opt["mae"] <= m_eq["mae"] else y_pred_eq
    best_ens_metrics = m_opt if m_opt["mae"] <= m_eq["mae"] else m_eq
    best_ens_label = best_ens_metrics["display_name"]

    err_ens = best_ens_pred - y_true_ref
    ens_pred_df = pd.DataFrame({
        "patient_id": ref_df["patient_id"],
        "curvature_type": ref_df["curvature_type"],
        "y_true": np.round(y_true_ref, 4),
        "y_pred": np.round(best_ens_pred, 4),
        "error": np.round(err_ens, 4),
        "abs_error": np.round(np.abs(err_ens), 4),
    })
    ens_pred_df.to_csv(os.path.join(log_dir, "val_preds_ensemble_week3.csv"), index=False)

    ensemble_config = {
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "best_modern_loss": best_r18_loss,
        "members": [
            {
                "experiment": m_dict["experiment"],
                "backbone": m_dict["backbone"],
                "loss_fn": m_dict["loss_fn"],
                "checkpoint": f"best_{m_dict['experiment']}.pth",
                "val_mae": m_dict["mae"],
                "equal_weight": round(float(w_eq_i), 6),
                "optimal_weight": round(float(w_opt_i), 6),
            }
            for (m_dict, _, _), w_eq_i, w_opt_i in zip(single_models, w_equal, w_opt)
        ],
        "ensemble_equal_metrics": m_eq,
        "ensemble_weighted_metrics": m_opt,
        "recommended_for_week4": best_ens_metrics["experiment"],
    }
    ens_cfg_path = os.path.join(ckpt_dir, "ensemble_week3_config.json")
    with open(ens_cfg_path, "w", encoding="utf-8") as f:
        json.dump(ensemble_config, f, ensure_ascii=False, indent=2)
    print(f"[OK] Đã lưu cấu hình Ensemble Tuần 3 cho Tuần 4: {ens_cfg_path}", flush=True)

    # Tạo Bảng 4: So sánh 5 Backbones & Ensemble
    all_arch_records = [m for m, _, _ in single_models] + [m_eq, m_opt]
    df_arch_raw = pd.DataFrame(all_arch_records)
    table4_df = df_arch_raw[[
        "experiment", "display_name", "best_epoch",
        "mae", "rmse", "medae", "r2", "pearson_r",
        "within_3deg_pct", "within_5deg_pct", "bias", "sd_diff",
        "start_time", "end_time", "avg_epoch_s", "train_time_s",
    ]].rename(columns={
        "experiment": "Experiment",
        "display_name": "Architecture / Ensemble",
        "best_epoch": "Best Ep",
        "mae": "Val MAE (°)",
        "rmse": "Val RMSE (°)",
        "medae": "Median AE (°)",
        "r2": "R²",
        "pearson_r": "Pearson r",
        "within_3deg_pct": "≤ 3° (%)",
        "within_5deg_pct": "≤ 5° (%)",
        "bias": "Bias (°)",
        "sd_diff": "SD Diff (°)",
        "start_time": "Start Time",
        "end_time": "End Time",
        "avg_epoch_s": "Avg s/Ep",
        "train_time_s": "Real Time (s)",
    })
    export_table(
        table4_df,
        tables_dir,
        "table4_week3_backbones_ensemble",
        "Table 4: Modern Backbones Benchmarking & Multi-Model Ensemble (Validation Set N=743)",
        "Modern Backbones Benchmarking and Multi-Model Ensemble on Validation Set (N=743)",
        "tab:week3_backbones_ensemble",
    )
    print("\n[BẢNG 4: ĐỐI CHUẨN 5 KIẾN TRÚC & TỔ HỢP ĐA MÔ HÌNH]", flush=True)
    print(table4_df.to_string(index=False), flush=True)

    # Tạo Bảng 5: Phân tích phân nhóm cho mô hình đơn tốt nhất & Ensemble tốt nhất
    best_single_tuple = min(single_models, key=lambda t: t[0]["mae"])
    best_single_metrics, best_single_pred_df, best_single_label = best_single_tuple
    val_meta_df = pd.read_csv(val_csv)
    table5_df = compute_subgroup_table(
        val_meta_df,
        best_single_pred_df,
        best_single_label,
        ens_pred_df,
        best_ens_label,
    )
    export_table(
        table5_df,
        tables_dir,
        "table5_week3_subgroup_error",
        "Table 5: Subgroup Error Analysis on Validation Set (N=743)",
        "Validation Subgroup Error Analysis by Curvature Morphology and Clinical Status",
        "tab:week3_subgroup_error",
    )
    print("\n[BẢNG 5: PHÂN TÍCH SAI SỐ THEO PHÂN NHÓM GIẢI PHẪU & LÂM SÀNG]", flush=True)
    print(table5_df.to_string(index=False), flush=True)

    # Vẽ Hình 8 và Hình 9
    plot_backbone_comparison(df_arch_raw, figures_dir)
    plot_ensemble_scatter_and_subgroups(ens_pred_df, best_ens_metrics, best_ens_label, figures_dir)

    print(f"[{datetime.now().strftime('%H:%M:%S')}] -> Hoàn tất Bước 4 trong {time.time() - t_s4:.2f}s", flush=True)

    elapsed = time.time() - t0
    end_dt = datetime.now()
    print("\n" + "=" * 88, flush=True)
    print(f"[{end_dt.strftime('%Y-%m-%d %H:%M:%S')}] [HOÀN THÀNH] TOÀN BỘ KẾ HOẠCH TUẦN 3!", flush=True)
    print(f"  - Bắt đầu:             {start_dt.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    print(f"  - Kết thúc:            {end_dt.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    print(f"  - Tổng thời gian chạy: {format_duration(elapsed)} ({elapsed:.2f} giây)", flush=True)
    print(f"  - Mô hình đơn tốt nhất:{best_single_label} (Val MAE = {best_single_metrics['mae']:.4f}°)", flush=True)
    print(f"  - Tổ hợp tốt nhất:     {best_ens_label} (Val MAE = {best_ens_metrics['mae']:.4f}° | <=5°: {best_ens_metrics['within_5deg_pct']:.2f}%)", flush=True)
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()
