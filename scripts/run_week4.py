"""
================================================================================
KỊCH BẢN ĐIỀU PHỐI TRIỂN KHAI TUẦN 4 (WEEK 4 MASTER ORCHESTRATOR)
- Mở khóa duy nhất một lần Tập Kiểm thử Độc lập (test.csv, N = 748).
- Đánh giá suy luận toàn bộ 8 checkpoints từ Tuần 2-3 + TTA-3 (0°, -3°, +3°)
  + Ensemble (Equal 5-Arch), Ensemble (Weighted Opt), Ensemble (Weighted + TTA-3)
  theo đúng trọng số đóng băng trong ensemble_week3_config.json.
- Thực thi bộ kiểm định thống kê y sinh chuẩn quốc tế:
  Bland-Altman 95% LoA, ICC(2,1)/ICC(3,1)/ICC(2,2), Lin's CCC, SEM, MDC95,
  Passing-Bablok Regression, Deming Regression, Bootstrap 95% CI (B = 2.000),
  và Kiểm định giả thuyết phân nhóm (Kruskal-Wallis, ANOVA, Mann-Whitney U).
- Xuất Bảng 6-8 (.csv, .md, .tex), Hình 10-12 (DPI 300), và week4_biostats_summary.json.
================================================================================
"""

import gc
import json
import os
import sys
import time
from datetime import datetime
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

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

from dataset import CSXADataset, prepare_preprocessed_cache
from models import CervicalCobbRegressor
from metrics import compute_regression_metrics
from biostats_week4 import (
    add_age_group,
    compute_bland_altman,
    compute_full_biostats,
    compute_icc_anova,
    compute_lins_ccc,
    run_subgroup_hypothesis_tests,
)
from visualize_week4 import (
    plot_bland_altman_week4,
    plot_passing_bablok_and_ced,
    plot_test_subgroups_and_forest,
)


ALL_CHECKPOINTS = [
    ("resnet18_mse", "resnet18", "ResNet-18 (MSE)"),
    ("resnet18_l1", "resnet18", "ResNet-18 (L1)"),
    ("resnet18_smooth_l1", "resnet18", "ResNet-18 (Smooth L1)"),
    ("resnet18_wing", "resnet18", "ResNet-18 (Wing Loss)"),
    ("resnet34_smooth_l1", "resnet34", "ResNet-34 (Smooth L1)"),
    ("resnet50_smooth_l1", "resnet50", "ResNet-50 (Smooth L1)"),
    ("efficientnet_v2_s_smooth_l1", "efficientnet_v2_s", "EfficientNetV2-S (Smooth L1)"),
    ("convnext_tiny_smooth_l1", "convnext_tiny", "ConvNeXt-Tiny (Smooth L1)"),
]


def rotate_tensor_batch(x_gray: torch.Tensor, angle_deg: float) -> torch.Tensor:
    """Xoay batch ảnh xám [B, 1, H, W] trực tiếp trên GPU quanh tâm (bảo toàn góc Cobb)."""
    if abs(angle_deg) < 1e-6:
        return x_gray
    rad = np.deg2rad(-angle_deg)
    cos_a = float(np.cos(rad))
    sin_a = float(np.sin(rad))
    theta = torch.tensor([[cos_a, -sin_a, 0.0], [sin_a, cos_a, 0.0]], device=x_gray.device, dtype=x_gray.dtype)
    theta = theta.unsqueeze(0).expand(x_gray.size(0), -1, -1)
    grid = F.affine_grid(theta, x_gray.size(), align_corners=False)
    return F.grid_sample(x_gray, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def predict_on_test(
    ckpt_path: str,
    backbone: str,
    test_loader: DataLoader,
    device: torch.device,
    mean_gpu: torch.Tensor,
    std_gpu: torch.Tensor,
    tta_angles=(0.0,),
):
    """Chạy suy luận chuẩn (hoặc kèm TTA xoay phẳng) trên tập Test và đo thời gian thực."""
    model = CervicalCobbRegressor(backbone_name=backbone, pretrained=False, dropout_rate=0.2).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    preds_all = []
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_start = time.time()

    with torch.no_grad():
        for images, _, _ in test_loader:
            # Đầu vào uint8 [B, 1, 384, 384] -> [0, 1] trên GPU trước khi xoay TTA để viền đen đúng = 0
            x01 = images.to(device, non_blocking=True, dtype=torch.float32).div_(255.0)
            batch_preds_list = []
            for ang in tta_angles:
                x_rot = rotate_tensor_batch(x01, ang)
                x_norm = x_rot.expand(-1, 3, -1, -1).sub(mean_gpu).div_(std_gpu)
                with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                    p = model(x_norm)
                batch_preds_list.append(p.float())
            avg_p = torch.stack(batch_preds_list, dim=0).mean(dim=0)
            preds_all.extend(avg_p.cpu().numpy().tolist())

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.time() - t_start

    del model, ckpt
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return np.array(preds_all, dtype=np.float64), elapsed


def build_pred_df(test_meta_df: pd.DataFrame, y_pred: np.ndarray) -> pd.DataFrame:
    y_true = test_meta_df["cobb_angle"].values.astype(np.float64)
    err = y_pred - y_true
    return pd.DataFrame({
        "patient_id": test_meta_df["patient_id"].astype(str),
        "curvature_type": test_meta_df["curvature_type"].astype(str),
        "gender": test_meta_df["gender"].astype(str),
        "age": test_meta_df["age"].astype(int),
        "symptom": test_meta_df["symptom"].astype(str),
        "y_true": np.round(y_true, 4),
        "y_pred": np.round(y_pred, 4),
        "error": np.round(err, 4),
        "abs_error": np.round(np.abs(err), 4),
    })


def summarize_benchmark_row(exp_name: str, display_name: str, y_true: np.ndarray, y_pred: np.ndarray, infer_s: float) -> dict:
    reg = compute_regression_metrics(y_true, y_pred)
    icc = compute_icc_anova(y_true, y_pred)
    ccc = compute_lins_ccc(y_true, y_pred)
    ba = compute_bland_altman(y_true, y_pred)
    n = len(y_true)
    return {
        "Experiment": exp_name,
        "Architecture / Ensemble": display_name,
        "Test MAE (°)": reg["mae"],
        "Test RMSE (°)": reg["rmse"],
        "Median AE (°)": reg["medae"],
        "R²": reg["r2"],
        "Pearson r": reg["pearson_r"],
        "Lin CCC": ccc["ccc"],
        "ICC(2,1)": icc["icc2_1"],
        "≤ 3° (%)": reg["within_3deg_pct"],
        "≤ 5° (%)": reg["within_5deg_pct"],
        "Bias (°)": ba["bias"],
        "95% LoA (°)": f"[{ba['loa_low']:+.2f}, {ba['loa_high']:+.2f}]",
        "Infer Time (s)": round(infer_s, 2),
        "ms/img": round((infer_s * 1000.0) / n, 2),
    }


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


def build_biostats_table(finalist_stats: list) -> pd.DataFrame:
    """Tạo Bảng 7: Tổng hợp các chỉ số độ tin cậy y sinh kèm 95% CI cho các mô hình hàng đầu."""
    rows = []
    for name, st in finalist_stats:
        b = st["bootstrap_ci95"]
        icc = st["icc"]
        ccc = st["ccc"]
        ba = st["bland_altman"]
        pb = st["passing_bablok"]
        dem = st["deming"]
        rows.append({
            "Model": name,
            "MAE [95% CI] (°)": f"{st['mae']:.3f} [{b['mae']['ci_low']:.3f}, {b['mae']['ci_high']:.3f}]",
            "RMSE [95% CI] (°)": f"{st['rmse']:.3f} [{b['rmse']['ci_low']:.3f}, {b['rmse']['ci_high']:.3f}]",
            "MedAE [95% CI] (°)": f"{st['medae']:.3f} [{b['medae']['ci_low']:.3f}, {b['medae']['ci_high']:.3f}]",
            "R² [95% CI]": f"{st['r2']:.4f} [{b['r2']['ci_low']:.3f}, {b['r2']['ci_high']:.3f}]",
            "ICC(2,1) [95% CI]": f"{icc['icc2_1']:.4f} [{icc['icc2_1_ci_low']:.3f}, {icc['icc2_1_ci_high']:.3f}]",
            "ICC(3,1) [95% CI]": f"{icc['icc3_1']:.4f} [{icc['icc3_1_ci_low']:.3f}, {icc['icc3_1_ci_high']:.3f}]",
            "Lin CCC [95% CI]": f"{ccc['ccc']:.4f} [{b['ccc']['ci_low']:.3f}, {b['ccc']['ci_high']:.3f}]",
            "Bias [95% CI] (°)": f"{ba['bias']:+.3f} [{ba['bias_ci_low']:+.2f}, {ba['bias_ci_high']:+.2f}]",
            "95% LoA (°)": f"[{ba['loa_low']:+.2f}, {ba['loa_high']:+.2f}]",
            "SEM / MDC95 (°)": f"{icc['sem']:.2f} / {icc['mdc95']:.2f}",
            "PB Slope [95% CI]": f"{pb['slope']:.3f} [{pb['slope_ci_low']:.3f}, {pb['slope_ci_high']:.3f}]",
            "PB Intercept [95% CI]": f"{pb['intercept']:+.2f} [{pb['intercept_ci_low']:+.2f}, {pb['intercept_ci_high']:+.2f}]",
            "Deming (Slope, Int)": f"({dem['slope']:.3f}, {dem['intercept']:+.2f})",
            "≤ 5° [95% CI] (%)": f"{st['within_5deg_pct']:.2f}% [{b['within_5deg_pct']['ci_low']:.1f}, {b['within_5deg_pct']['ci_high']:.1f}]",
        })
    return pd.DataFrame(rows)


def compute_test_subgroup_table(pred_df: pd.DataFrame) -> pd.DataFrame:
    """Tính Bảng 8 trên toàn bộ tập Test + 12 phân nhóm (Curvature, Clinical, Gender, Age)."""
    df = add_age_group(pred_df)
    groups_spec = [
        ("Overall", "All Test", df),
        ("Curvature", "Straight", df[df["curvature_type"] == "Straight"]),
        ("Curvature", "Lordosis", df[df["curvature_type"] == "Lordosis"]),
        ("Curvature", "S-shaped", df[df["curvature_type"] == "S-shaped"]),
        ("Curvature", "Kyphosis", df[df["curvature_type"] == "Kyphosis"]),
        ("Clinical", "Symptomatic", df[df["symptom"] == "Symptomatic"]),
        ("Clinical", "Asymptomatic", df[df["symptom"] == "Asymptomatic"]),
        ("Gender", "Female", df[df["gender"] == "Female"]),
        ("Gender", "Male", df[df["gender"] == "Male"]),
        ("Age Group", "<30 yrs", df[df["age_group"] == "<30 yrs"]),
        ("Age Group", "30-44 yrs", df[df["age_group"] == "30-44 yrs"]),
        ("Age Group", "45-59 yrs", df[df["age_group"] == "45-59 yrs"]),
        ("Age Group", "≥60 yrs", df[df["age_group"] == "≥60 yrs"]),
    ]

    rows = []
    for cat, sub_name, sub in groups_spec:
        if len(sub) == 0:
            continue
        yt = sub["y_true"].values
        yp = sub["y_pred"].values
        reg = compute_regression_metrics(yt, yp)
        icc = compute_icc_anova(yt, yp)
        ccc = compute_lins_ccc(yt, yp)
        ba = compute_bland_altman(yt, yp)
        rows.append({
            "Category": cat,
            "Subgroup": sub_name,
            "N": len(sub),
            "MAE (°)": reg["mae"],
            "RMSE (°)": reg["rmse"],
            "Median AE (°)": reg["medae"],
            "Max Error (°)": round(float(sub["abs_error"].max()), 2),
            "ICC(2,1)": icc["icc2_1"],
            "Lin CCC": ccc["ccc"],
            "Bias (°)": ba["bias"],
            "SD Diff (°)": ba["sd_diff"],
            "LoA Lower (°)": ba["loa_low"],
            "LoA Upper (°)": ba["loa_high"],
            "≤ 3° (%)": reg["within_3deg_pct"],
            "≤ 5° (%)": reg["within_5deg_pct"],
        })
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    start_dt = datetime.now()
    print("=" * 88, flush=True)
    print(f"[{start_dt.strftime('%Y-%m-%d %H:%M:%S')}] [BẮT ĐẦU] KẾ HOẠCH TUẦN 4: ĐÁNH GIÁ ĐỘ TIN CẬY THỐNG KÊ Y SINH (TEST N=748)", flush=True)
    print("=" * 88, flush=True)

    ckpt_dir = os.path.join(BASE_DIR, "data", "raw", "checkpoints") if os.path.isdir(os.path.join(BASE_DIR, "data", "raw", "checkpoints")) else os.path.join(BASE_DIR, "outputs", "checkpoints")
    log_dir = os.path.join(BASE_DIR, "outputs", "logs")
    tables_dir = os.path.join(BASE_DIR, "outputs", "tables")
    figures_dir = os.path.join(BASE_DIR, "outputs", "figures")
    for d in [log_dir, tables_dir, figures_dir]:
        os.makedirs(d, exist_ok=True)

    test_csv = os.path.join(BASE_DIR, "data", "processed", "test.csv")
    img_dir = os.path.join(BASE_DIR, "data", "raw", "datasets-PNG", "datasets-PNG")
    cache_dir = os.path.join(BASE_DIR, "data", "raw", "cache_384_clahe")
    ens_cfg_path = os.path.join(ckpt_dir, "ensemble_week3_config.json")

    if not os.path.exists(ens_cfg_path):
        raise FileNotFoundError(f"Thiếu cấu hình Ensemble Tuần 3: {ens_cfg_path}")
    with open(ens_cfg_path, "r", encoding="utf-8") as f:
        ens_cfg = json.load(f)

    # =========================================================================
    # BƯỚC 1: KIỂM TRA CHECKPOINTS & NẠP TẬP TEST ĐỘC LẬP (N = 748) VÀO RAM
    # =========================================================================
    t_s1 = time.time()
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] [BƯỚC 1/4] KIỂM TRA 8 CHECKPOINTS & NẠP TẬP TEST (N=748) VÀO RAM...", flush=True)

    for exp_name, _, _ in ALL_CHECKPOINTS:
        cp = os.path.join(ckpt_dir, f"best_{exp_name}.pth")
        if not os.path.exists(cp):
            raise FileNotFoundError(f"Thiếu checkpoint bắt buộc: {cp}")

    prepare_preprocessed_cache(test_csv, img_dir, cache_dir, img_size=384, use_clahe=True)
    test_ds = CSXADataset(
        test_csv, img_dir, img_size=384, is_train=False, use_clahe=True, cache_dir=cache_dir, preload_ram=True, return_uint8=True
    )
    if len(test_ds) != 748:
        raise ValueError(f"Số lượng mẫu tập Test không đúng 748: {len(test_ds)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_loader = DataLoader(
        test_ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda")
    )
    mean_gpu = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_gpu = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    print(f"[{datetime.now().strftime('%H:%M:%S')}] -> Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)
    print(f"[{datetime.now().strftime('%H:%M:%S')}] -> Hoàn tất Bước 1 trong {time.time() - t_s1:.2f}s", flush=True)

    # =========================================================================
    # BƯỚC 2: SUY LUẬN TOÀN BỘ 8 MÔ HÌNH + TTA-3 + ENSEMBLE TRÊN TEST N=748
    # =========================================================================
    t_s2 = time.time()
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] [BƯỚC 2/4] SUY LUẬN ĐỘC LẬP TRÊN TẬP TEST (N=748)...", flush=True)

    test_meta_df = test_ds.df
    y_true_test = test_meta_df["cobb_angle"].values.astype(np.float64)
    preds_single = {}
    times_single = {}
    benchmark_rows = []

    for exp_name, backbone, disp_name in ALL_CHECKPOINTS:
        cp = os.path.join(ckpt_dir, f"best_{exp_name}.pth")
        y_pred, inf_s = predict_on_test(cp, backbone, test_loader, device, mean_gpu, std_gpu, tta_angles=(0.0,))
        preds_single[exp_name] = y_pred
        times_single[exp_name] = inf_s

        pred_df = build_pred_df(test_meta_df, y_pred)
        pred_df.to_csv(os.path.join(log_dir, f"test_preds_{exp_name}.csv"), index=False)

        row = summarize_benchmark_row(exp_name, disp_name, y_true_test, y_pred, inf_s)
        benchmark_rows.append(row)
        print(
            f"[{datetime.now().strftime('%H:%M:%S')}]   - {exp_name:28s} | MAE: {row['Test MAE (°)']:.4f}° | "
            f"ICC(2,1): {row['ICC(2,1)']:.4f} | <=5°: {row['≤ 5° (%)']:.2f}% | {inf_s:.2f}s ({row['ms/img']:.2f} ms/img)",
            flush=True,
        )

    # Chạy thêm TTA-3 (0°, -3°, +3°) cho 5 thành viên Ensemble từ Tuần 3
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] [TTA-3] Đang chạy Test-Time Augmentation (0°, -3°, +3°) cho 5 thành viên Ensemble...", flush=True)
    member_names = [m["experiment"] for m in ens_cfg["members"]]
    w_equal = np.array([m["equal_weight"] for m in ens_cfg["members"]], dtype=np.float64)
    w_opt = np.array([m["optimal_weight"] for m in ens_cfg["members"]], dtype=np.float64)
    w_equal /= w_equal.sum()
    w_opt /= w_opt.sum()

    preds_tta = {}
    times_tta = {}
    for m_info in ens_cfg["members"]:
        m_exp = m_info["experiment"]
        m_bb = m_info["backbone"]
        cp = os.path.join(ckpt_dir, f"best_{m_exp}.pth")
        y_p_tta, inf_tta_s = predict_on_test(cp, m_bb, test_loader, device, mean_gpu, std_gpu, tta_angles=(0.0, -3.0, 3.0))
        preds_tta[m_exp] = y_p_tta
        times_tta[m_exp] = inf_tta_s
        if m_exp == "convnext_tiny_smooth_l1":
            build_pred_df(test_meta_df, y_p_tta).to_csv(os.path.join(log_dir, "test_preds_convnext_tiny_tta3.csv"), index=False)
            row_cnx_tta = summarize_benchmark_row(
                "convnext_tiny_tta3", "ConvNeXt-Tiny + TTA-3", y_true_test, y_p_tta, inf_tta_s
            )
            benchmark_rows.append(row_cnx_tta)
            print(
                f"[{datetime.now().strftime('%H:%M:%S')}]   - {'convnext_tiny_tta3':28s} | MAE: {row_cnx_tta['Test MAE (°)']:.4f}° | "
                f"ICC(2,1): {row_cnx_tta['ICC(2,1)']:.4f} | <=5°: {row_cnx_tta['≤ 5° (%)']:.2f}% | {inf_tta_s:.2f}s",
                flush=True,
            )

    # Tổ hợp Ensemble trên Tập Test
    mat_std = np.column_stack([preds_single[n] for n in member_names])
    mat_tta = np.column_stack([preds_tta[n] for n in member_names])

    y_pred_ens_eq = mat_std @ w_equal
    y_pred_ens_opt = mat_std @ w_opt
    y_pred_ens_tta = mat_tta @ w_opt

    t_ens_std = sum(times_single[n] for n in member_names)
    t_ens_tta = sum(times_tta[n] for n in member_names)

    build_pred_df(test_meta_df, y_pred_ens_eq).to_csv(os.path.join(log_dir, "test_preds_ensemble_equal_5.csv"), index=False)
    build_pred_df(test_meta_df, y_pred_ens_opt).to_csv(os.path.join(log_dir, "test_preds_ensemble_weighted_opt.csv"), index=False)
    build_pred_df(test_meta_df, y_pred_ens_tta).to_csv(os.path.join(log_dir, "test_preds_ensemble_weighted_tta3.csv"), index=False)

    benchmark_rows.append(summarize_benchmark_row("ensemble_equal_5", "Ensemble (Equal 5-Arch)", y_true_test, y_pred_ens_eq, t_ens_std))
    benchmark_rows.append(summarize_benchmark_row("ensemble_weighted_opt", "Ensemble (Weighted Opt)", y_true_test, y_pred_ens_opt, t_ens_std))
    benchmark_rows.append(summarize_benchmark_row("ensemble_weighted_tta3", "Ensemble (Weighted + TTA-3)", y_true_test, y_pred_ens_tta, t_ens_tta))

    table6_df = pd.DataFrame(benchmark_rows)
    export_table(
        table6_df,
        tables_dir,
        "table6_week4_test_benchmark",
        "Table 6: Independent Test Set Performance Across All Models and Ensembles (N=748)",
        "Independent Test Set Benchmark Across All Models and Ensembles (N=748)",
        "tab:week4_test_benchmark",
    )
    print("\n[BẢNG 6: KẾT QUẢ ĐỐI CHUẨN TRÊN TẬP TEST ĐỘC LẬP (N=748)]", flush=True)
    print(table6_df.to_string(index=False), flush=True)
    print(f"[{datetime.now().strftime('%H:%M:%S')}] -> Hoàn tất Bước 2 trong {time.time() - t_s2:.2f}s", flush=True)

    # =========================================================================
    # BƯỚC 3: PHÂN TÍCH THỐNG KÊ Y SINH & BOOTSTRAP 95% CI (B = 2.000)
    # =========================================================================
    t_s3 = time.time()
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] [BƯỚC 3/4] PHÂN TÍCH THỐNG KÊ Y SINH & BOOTSTRAP 95% CI (B=2000)...", flush=True)

    finalists = [
        ("ConvNeXt-Tiny (Smooth L1)", preds_single["convnext_tiny_smooth_l1"]),
        ("ConvNeXt-Tiny + TTA-3", preds_tta["convnext_tiny_smooth_l1"]),
        ("Ensemble (Equal 5-Arch)", y_pred_ens_eq),
        ("Ensemble (Weighted Opt)", y_pred_ens_opt),
        ("Ensemble (Weighted + TTA-3)", y_pred_ens_tta),
    ]

    finalist_stats = []
    biostats_summary = {
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "test_n": int(len(y_true_test)),
        "bootstrap_iterations": 2000,
        "models": {},
    }

    for f_name, f_pred in finalists:
        st = compute_full_biostats(y_true_test, f_pred, n_boot=2000, seed=42)
        finalist_stats.append((f_name, st))
        biostats_summary["models"][f_name] = st
        print(
            f"  * {f_name:28s} | MAE={st['mae']:.4f}° [{st['bootstrap_ci95']['mae']['ci_low']:.3f},{st['bootstrap_ci95']['mae']['ci_high']:.3f}] | "
            f"ICC(2,1)={st['icc']['icc2_1']:.4f} [{st['icc']['icc2_1_ci_low']:.3f},{st['icc']['icc2_1_ci_high']:.3f}] | "
            f"CCC={st['ccc']['ccc']:.4f} | Bias={st['bland_altman']['bias']:+.3f}° | "
            f"LoA=[{st['bland_altman']['loa_low']:+.2f}°, {st['bland_altman']['loa_high']:+.2f}°] | "
            f"PB slope={st['passing_bablok']['slope']:.3f} [{st['passing_bablok']['slope_ci_low']:.3f},{st['passing_bablok']['slope_ci_high']:.3f}]",
            flush=True,
        )

    table7_df = build_biostats_table(finalist_stats)
    export_table(
        table7_df,
        tables_dir,
        "table7_week4_biostats_reliability",
        "Table 7: Biomedical Reliability & Method-Comparison Statistics with 95% CI on Independent Test Set (N=748)",
        "Biomedical Statistical Reliability Analysis on Independent Test Set (N=748)",
        "tab:week4_biostats",
    )

    # Chọn mô hình tổ hợp chính để phân tích phân nhóm (ưu tiên Ensemble tốt nhất giữa Weighted Opt và Weighted + TTA-3)
    mae_opt = biostats_summary["models"]["Ensemble (Weighted Opt)"]["mae"]
    mae_tta = biostats_summary["models"]["Ensemble (Weighted + TTA-3)"]["mae"]
    if mae_tta < mae_opt:
        primary_name = "Ensemble (Weighted + TTA-3)"
        primary_pred = y_pred_ens_tta
    else:
        primary_name = "Ensemble (Weighted Opt)"
        primary_pred = y_pred_ens_opt

    primary_stats = biostats_summary["models"][primary_name]
    primary_df = build_pred_df(test_meta_df, primary_pred)

    table8_df = compute_test_subgroup_table(primary_df)
    export_table(
        table8_df,
        tables_dir,
        "table8_week4_test_subgroups",
        f"Table 8: Subgroup Reliability & Measurement Error on Test Set ({primary_name}, N=748)",
        "Subgroup Reliability and Measurement Error Analysis on Independent Test Set",
        "tab:week4_test_subgroups",
    )
    print(f"\n[BẢNG 8: PHÂN TÍCH 12 PHÂN NHÓM LÂM SÀNG & NHÂN KHẨU HỌC ({primary_name})]", flush=True)
    print(table8_df.to_string(index=False), flush=True)

    hyp_tests = run_subgroup_hypothesis_tests(primary_df)
    biostats_summary["primary_model"] = primary_name
    biostats_summary["subgroup_hypothesis_tests"] = hyp_tests

    print("\n[KIỂM ĐỊNH GIẢ THUYẾT PHÂN NHÓM]", flush=True)
    print(
        f"  - Curvature Type (4 nhóm): Kruskal-Wallis H={hyp_tests['curvature_kruskal_H']:.3f} (p={hyp_tests['curvature_kruskal_p']:.4f}) | "
        f"ANOVA F={hyp_tests['curvature_anova_F']:.3f} (p={hyp_tests['curvature_anova_p']:.4f})",
        flush=True,
    )
    print(f"  - Clinical Status (Symptomatic vs Asymptomatic): Mann-Whitney U={hyp_tests['symptom_mannwhitney_U']:.1f} (p={hyp_tests['symptom_mannwhitney_p']:.4f})", flush=True)
    print(f"  - Gender (Female vs Male): Mann-Whitney U={hyp_tests['gender_mannwhitney_U']:.1f} (p={hyp_tests['gender_mannwhitney_p']:.4f})", flush=True)
    print(
        f"  - Age Groups (<30, 30-44, 45-59, >=60): Kruskal-Wallis H={hyp_tests['age_group_kruskal_H']:.3f} (p={hyp_tests['age_group_kruskal_p']:.4f}) | "
        f"Spearman r(age, |err|)={hyp_tests['age_abs_err_spearman_r']:+.4f} (p={hyp_tests['age_abs_err_spearman_p']:.4f})",
        flush=True,
    )

    summary_json_path = os.path.join(log_dir, "week4_biostats_summary.json")
    with open(summary_json_path, "w", encoding="utf-8") as f:
        json.dump(biostats_summary, f, ensure_ascii=False, indent=2)
    print(f"[OK] Đã lưu toàn bộ thống kê Tuần 4 tại: {summary_json_path}", flush=True)
    print(f"[{datetime.now().strftime('%H:%M:%S')}] -> Hoàn tất Bước 3 trong {time.time() - t_s3:.2f}s", flush=True)

    # =========================================================================
    # BƯỚC 4: KẾT XUẤT 3 BIỂU ĐỒ THỐNG KÊ Y SINH (DPI 300)
    # =========================================================================
    t_s4 = time.time()
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] [BƯỚC 4/4] KẾT XUẤT BIỂU ĐỒ HÌNH 10–12 (DPI 300)...", flush=True)

    plot_bland_altman_week4(
        primary_df,
        primary_stats["bland_altman"],
        primary_stats["icc"],
        primary_name,
        figures_dir,
    )

    ced_models = {
        "ResNet-18 (Smooth L1)": np.abs(preds_single["resnet18_smooth_l1"] - y_true_test),
        "ResNet-50 (Smooth L1)": np.abs(preds_single["resnet50_smooth_l1"] - y_true_test),
        "ResNet-34 (Smooth L1)": np.abs(preds_single["resnet34_smooth_l1"] - y_true_test),
        "EfficientNetV2-S (Smooth L1)": np.abs(preds_single["efficientnet_v2_s_smooth_l1"] - y_true_test),
        "ConvNeXt-Tiny (Smooth L1)": np.abs(preds_single["convnext_tiny_smooth_l1"] - y_true_test),
        "Ensemble (Weighted Opt)": np.abs(y_pred_ens_opt - y_true_test),
    }
    if primary_name == "Ensemble (Weighted + TTA-3)":
        ced_models["Ensemble (Weighted + TTA-3)"] = np.abs(y_pred_ens_tta - y_true_test)

    plot_passing_bablok_and_ced(
        primary_df,
        primary_stats["passing_bablok"],
        primary_stats["deming"],
        primary_stats["icc"],
        primary_stats["ccc"],
        ced_models,
        primary_name,
        figures_dir,
    )

    plot_test_subgroups_and_forest(
        primary_df,
        table8_df,
        hyp_tests,
        primary_name,
        figures_dir,
    )

    print(f"[{datetime.now().strftime('%H:%M:%S')}] -> Hoàn tất Bước 4 trong {time.time() - t_s4:.2f}s", flush=True)

    elapsed = time.time() - t0
    end_dt = datetime.now()
    print("\n" + "=" * 88, flush=True)
    print(f"[{end_dt.strftime('%Y-%m-%d %H:%M:%S')}] [HOÀN THÀNH] TOÀN BỘ KẾ HOẠCH TUẦN 4!", flush=True)
    print(f"  - Bắt đầu:              {start_dt.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    print(f"  - Kết thúc:             {end_dt.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    print(f"  - Tổng thời gian thực:  {elapsed:.2f} giây", flush=True)
    print(f"  - Mô hình đại diện:     {primary_name}", flush=True)
    print(
        f"  - Test MAE: {primary_stats['mae']:.4f}° | ICC(2,1): {primary_stats['icc']['icc2_1']:.4f} | "
        f"CCC: {primary_stats['ccc']['ccc']:.4f} | Bias: {primary_stats['bland_altman']['bias']:+.4f}° | "
        f"<=5°: {primary_stats['within_5deg_pct']:.2f}%",
        flush=True,
    )
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()
