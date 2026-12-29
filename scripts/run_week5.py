"""
================================================================================
KỊCH BẢN ĐIỀU PHỐI TRIỂN KHAI TUẦN 5 (WEEK 5 MASTER ORCHESTRATOR)
- Bước 1: Định lượng & trực quan hóa Bản đồ nhiệt Chú ý (XAI: Multi-Scale LayerCAM
  & Eigen-CAM trên ConvNeXt-Tiny và ResNet-34) đối chiếu 23 mốc xương C2-C7 (N = 748).
- Bước 2: Audit Top 5 ca chuẩn nhất & Top 10 ca ngoại lai cực đại (gồm P_0562 & P_3833)
  kèm chỉ số che mờ vai C7 (C7 Visibility Ratio) và so sánh 5 mô hình thành viên.
- Bước 3: Lượng hóa Độ bất định Dự đoán (Arch SD + TTA-3 SD) & Phác đồ Chuyển tuyến
  Lâm sàng Chọn lọc (Risk-Coverage Curve 0% -> 25%).
- Bước 4: Hiệu chỉnh Hậu xử lý Không Rò rỉ (Validation -> Test): OLS, Deming Inverse,
  Passing-Bablok Inverse nhằm khử triệt để Bland-Altman Proportional Bias.
- Xuất Bảng 9–12 (.csv, .md, .tex), Hình 13–16 (DPI 300), và week5_xai_summary.json.
================================================================================
"""

import gc
import json
import os
import sys
import time
from datetime import datetime
import cv2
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

from dataset import CSXADataset
from models import CervicalCobbRegressor
from xai_week5 import (
    analyze_uncertainty_and_referral,
    build_outlier_audit_table,
    compute_c7_visibility_ratio,
    evaluate_posthoc_calibration,
    evaluate_xai_localization_on_test,
    extract_multiscale_cam_and_eigencam,
    load_landmarks_384,
)
from visualize_week5 import (
    plot_gradcam_anatomical_grid,
    plot_outlier_case_studies,
    plot_posthoc_calibration,
    plot_uncertainty_and_referral,
)


def rotate_tensor_batch(x_gray: torch.Tensor, angle_deg: float) -> torch.Tensor:
    if abs(angle_deg) < 1e-6:
        return x_gray
    rad = np.deg2rad(-angle_deg)
    cos_a = float(np.cos(rad))
    sin_a = float(np.sin(rad))
    theta = torch.tensor([[cos_a, -sin_a, 0.0], [sin_a, cos_a, 0.0]], device=x_gray.device, dtype=x_gray.dtype)
    theta = theta.unsqueeze(0).expand(x_gray.size(0), -1, -1)
    grid = F.affine_grid(theta, x_gray.size(), align_corners=False)
    return F.grid_sample(x_gray, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def compute_tta_angle_matrix(
    ckpt_dir: str,
    ens_cfg: dict,
    test_loader: DataLoader,
    device: torch.device,
    angles=(0.0, -3.0, 3.0),
) -> np.ndarray:
    """Tính dự đoán của Weighted Ensemble trên từng góc TTA riêng lẻ để đo sigma_tta."""
    mean_gpu = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_gpu = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1)

    n_test = len(test_loader.dataset)
    weighted_per_angle = np.zeros((n_test, len(angles)), dtype=np.float64)

    for m_info in ens_cfg["members"]:
        m_exp = m_info["experiment"]
        m_bb = m_info["backbone"]
        w_m = float(m_info["optimal_weight"])
        cp = os.path.join(ckpt_dir, f"best_{m_exp}.pth")

        model = CervicalCobbRegressor(backbone_name=m_bb, pretrained=False, dropout_rate=0.2).to(device)
        model.load_state_dict(torch.load(cp, map_location=device, weights_only=False)["model_state_dict"])
        model.eval()

        per_ang_preds = [[] for _ in angles]
        with torch.no_grad():
            for images, _, _ in test_loader:
                x01 = images.to(device, non_blocking=True, dtype=torch.float32).div_(255.0)
                for a_idx, ang in enumerate(angles):
                    x_rot = rotate_tensor_batch(x01, ang)
                    x_norm = x_rot.expand(-1, 3, -1, -1).sub(mean_gpu).div_(std_gpu)
                    with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                        p = model(x_norm)
                    per_ang_preds[a_idx].extend(p.float().cpu().numpy().tolist())

        for a_idx in range(len(angles)):
            weighted_per_angle[:, a_idx] += w_m * np.array(per_ang_preds[a_idx], dtype=np.float64)

        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return weighted_per_angle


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


def extract_visual_cams_for_cases(
    base_dir: str,
    selected_rows: list,
    device: torch.device,
) -> list:
    """Trích xuất ảnh CLAHE, mốc JSON và bản đồ nhiệt CAM cho danh sách các ca cần vẽ Hình 13–14."""
    cache_dir = os.path.join(base_dir, "data", "raw", "cache_384_clahe")
    json_dir = os.path.join(base_dir, "data", "raw", "datasets-JSON", "datasets-JSON")
    ckpt_dir = os.path.join(base_dir, "data", "raw", "checkpoints") if os.path.isdir(os.path.join(base_dir, "data", "raw", "checkpoints")) else os.path.join(base_dir, "outputs", "checkpoints")

    mean_gpu = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_gpu = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1)

    m_r34 = CervicalCobbRegressor("resnet34", pretrained=False, dropout_rate=0.2).to(device)
    m_r34.load_state_dict(torch.load(os.path.join(ckpt_dir, "best_resnet34_smooth_l1.pth"), map_location=device, weights_only=False)["model_state_dict"])
    m_r34.eval()

    m_cnx = CervicalCobbRegressor("convnext_tiny", pretrained=False, dropout_rate=0.2).to(device)
    m_cnx.load_state_dict(torch.load(os.path.join(ckpt_dir, "best_convnext_tiny_smooth_l1.pth"), map_location=device, weights_only=False)["model_state_dict"])
    m_cnx.eval()

    out_items = []
    for info in selected_rows:
        fname = info["image_file"]
        gray = cv2.imread(os.path.join(cache_dir, fname), cv2.IMREAD_GRAYSCALE)
        lm = load_landmarks_384(os.path.join(json_dir, fname.replace(".png", ".json")), target_size=384)
        x = torch.from_numpy(gray).to(device, dtype=torch.float32).div_(255.0).view(1, 1, 384, 384).expand(1, 3, 384, 384).sub(mean_gpu).div_(std_gpu)

        res_r34 = extract_multiscale_cam_and_eigencam(m_r34, x, "resnet34", lm["valid_box"])
        res_cnx = extract_multiscale_cam_and_eigencam(m_cnx, x, "convnext_tiny", lm["valid_box"])

        item = dict(info)
        item.update({
            "gray": gray,
            "lm": lm,
            "r34_cam": res_r34["cam_ms"],
            "cnx_cam": res_cnx["cam_ms"],
            "eig_cam": res_cnx["eig_s4"],
        })
        out_items.append(item)

    del m_r34, m_cnx
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return out_items


def main():
    t0 = time.time()
    start_dt = datetime.now()
    print("=" * 88, flush=True)
    print(f"[{start_dt.strftime('%Y-%m-%d %H:%M:%S')}] [BẮT ĐẦU] KẾ HOẠCH TUẦN 5: XAI (GRAD-CAM), OUTLIER AUDIT, UNCERTAINTY & CALIBRATION", flush=True)
    print("=" * 88, flush=True)

    ckpt_dir = os.path.join(BASE_DIR, "data", "raw", "checkpoints") if os.path.isdir(os.path.join(BASE_DIR, "data", "raw", "checkpoints")) else os.path.join(BASE_DIR, "outputs", "checkpoints")
    log_dir = os.path.join(BASE_DIR, "outputs", "logs")
    tables_dir = os.path.join(BASE_DIR, "outputs", "tables")
    figures_dir = os.path.join(BASE_DIR, "outputs", "figures")
    for d in [log_dir, tables_dir, figures_dir]:
        os.makedirs(d, exist_ok=True)

    train_csv = os.path.join(BASE_DIR, "data", "processed", "train.csv")
    val_csv = os.path.join(BASE_DIR, "data", "processed", "val.csv")
    test_csv = os.path.join(BASE_DIR, "data", "processed", "test.csv")
    img_dir = os.path.join(BASE_DIR, "data", "raw", "datasets-PNG", "datasets-PNG")
    cache_dir = os.path.join(BASE_DIR, "data", "raw", "cache_384_clahe")

    train_mean_cobb = float(pd.read_csv(train_csv)["cobb_angle"].mean())
    test_meta_df = pd.read_csv(test_csv).reset_index(drop=True)
    with open(os.path.join(ckpt_dir, "ensemble_week3_config.json"), "r", encoding="utf-8") as f:
        ens_cfg = json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[DEVICE] {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)

    # Nạp dự đoán từ Tuần 3 & Tuần 4 (kiểm tra khớp patient_id)
    val_ens_df = pd.read_csv(os.path.join(log_dir, "val_preds_ensemble_week3.csv"))
    ens_opt_df = pd.read_csv(os.path.join(log_dir, "test_preds_ensemble_weighted_opt.csv"))
    ens_tta_df = pd.read_csv(os.path.join(log_dir, "test_preds_ensemble_weighted_tta3.csv"))
    assert (test_meta_df["patient_id"].values == ens_opt_df["patient_id"].values).all()
    assert (test_meta_df["patient_id"].values == ens_tta_df["patient_id"].values).all()

    member_names = [m["experiment"] for m in ens_cfg["members"]]
    member_preds_dict = {}
    for m_name in member_names:
        m_df = pd.read_csv(os.path.join(log_dir, f"test_preds_{m_name}.csv"))
        assert (test_meta_df["patient_id"].values == m_df["patient_id"].values).all()
        member_preds_dict[m_name] = m_df["y_pred"].values
    member_preds_mat = np.column_stack([member_preds_dict[m] for m in member_names])

    # =========================================================================
    # BƯỚC 1: ĐỊNH LƯỢNG ĐỊNH VỊ GIẢI PHẪU XAI TRÊN TOÀN BỘ TẬP TEST (N = 748)
    # =========================================================================
    t_s1 = time.time()
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] [BƯỚC 1/4] CHẠY ĐỊNH LƯỢNG XAI (LAYER-CAM & EIGEN-CAM) TRÊN 748 PHIM TEST...", flush=True)
    table9_df, per_img_xai_df, _ = evaluate_xai_localization_on_test(BASE_DIR, test_meta_df, device)
    export_table(
        table9_df,
        tables_dir,
        "table9_week5_xai_localization",
        "Table 9: Quantitative XAI Anatomical Localization Against 23 C2-C7 Landmarks (Test N=748)",
        "Quantitative Anatomical Attention Localization on Independent Test Set (N=748)",
        "tab:week5_xai_localization",
    )
    print("\n[BẢNG 9: ĐỊNH VỊ GIẢI PHẪU BẢN ĐỒ NHIỆT XAI TRÊN CỘT SỐNG CỔ C2-C7]", flush=True)
    print(table9_df.to_string(index=False), flush=True)
    t_b1 = time.time() - t_s1
    print(f"[{datetime.now().strftime('%H:%M:%S')}] -> Hoàn tất Bước 1 trong {t_b1:.2f}s", flush=True)

    # =========================================================================
    # BƯỚC 2: AUDIT CA NGOẠI LAI & TRỰC QUAN HÓA HÌNH 13–14
    # =========================================================================
    t_s2 = time.time()
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] [BƯỚC 2/4] AUDIT TOP 5 CA CHUẨN NHẤT & TOP 10 CA NGOẠI LAI + XUẤT HÌNH 13–14...", flush=True)
    table10_df, audit_full_df, all_test_audit_df = build_outlier_audit_table(
        per_img_xai_df,
        test_meta_df,
        member_preds_dict,
        ens_opt_df["y_pred"].values,
        ens_tta_df["y_pred"].values,
    )
    export_table(
        table10_df,
        tables_dir,
        "table10_week5_outlier_audit",
        "Table 10: Qualitative & Quantitative Audit of Top 5 Best Cases and Top 10 Worst Test Outliers",
        "Audit of Top 5 Accurate Cases and Top 10 Worst Outliers on Independent Test Set",
        "tab:week5_outlier_audit",
    )
    print("\n[BẢNG 10: AUDIT TOP 5 CA CHUẨN NHẤT & TOP 10 CA SAI SỐ LỚN NHẤT]", flush=True)
    print(table10_df.to_string(index=False), flush=True)

    # Chọn 4 ca đại diện cho 4 hình thái (dự đoán chuẩn xác <= 1.2°, góc gần trung vị nhóm) để vẽ Hình 13
    rep_rows = []
    for cur, target_med in [("Lordosis", 19.5), ("Straight", 2.5), ("S-shaped", 9.8), ("Kyphosis", -8.5)]:
        sub = all_test_audit_df[(all_test_audit_df["curvature_type"] == cur) & (all_test_audit_df["abs_error"] <= 1.2)].copy()
        sub["dist_med"] = np.abs(sub["y_true"] - target_med)
        chosen = sub.sort_values("dist_med").iloc[0]
        rep_rows.append({
            "patient_id": chosen["patient_id"],
            "image_file": chosen["image_file"],
            "curvature": cur,
            "y_true": float(chosen["y_true"]),
            "y_pred": float(chosen["y_pred_tta"]),
            "r34_hit": float(per_img_xai_df.loc[per_img_xai_df["patient_id"] == chosen["patient_id"], "r34_hit"].iloc[0]),
            "r34_share": float(per_img_xai_df.loc[per_img_xai_df["patient_id"] == chosen["patient_id"], "r34_roi_share"].iloc[0]),
            "cnx_hit": float(chosen["cnx_hit"]),
            "cnx_share": float(chosen["cnx_roi_share"]),
            "eig_hit": float(per_img_xai_df.loc[per_img_xai_df["patient_id"] == chosen["patient_id"], "eig_hit"].iloc[0]),
            "eig_share": float(per_img_xai_df.loc[per_img_xai_df["patient_id"] == chosen["patient_id"], "eig_roi_share"].iloc[0]),
        })
    rep_cam_items = extract_visual_cams_for_cases(BASE_DIR, rep_rows, device)
    plot_gradcam_anatomical_grid(rep_cam_items, figures_dir)

    # Chọn 4 ca cho Hình 14: P_0562 (Outlier #1), P_3833 (Outlier #2), Accurate Kyphosis, Accurate High-Lordosis
    case1 = all_test_audit_df[all_test_audit_df["patient_id"] == "P_0562"].iloc[0]
    case2 = all_test_audit_df[all_test_audit_df["patient_id"] == "P_3833"].iloc[0]
    case3 = all_test_audit_df[(all_test_audit_df["curvature_type"] == "Kyphosis") & (all_test_audit_df["y_true"] < -5.0)].sort_values("abs_error").iloc[0]
    case4 = all_test_audit_df[(all_test_audit_df["curvature_type"] == "Lordosis") & (all_test_audit_df["y_true"] > 30.0)].sort_values("abs_error").iloc[0]

    case_specs = [
        (case1, True, f"Outlier #1: {case1['patient_id']} (Kyphosis)"),
        (case2, True, f"Outlier #2: {case2['patient_id']} (Kyphosis)"),
        (case3, False, f"Accurate Kyphosis: {case3['patient_id']}"),
        (case4, False, f"Accurate High-Lordosis: {case4['patient_id']}"),
    ]
    outlier_rows = []
    for r, is_out, ttl in case_specs:
        outlier_rows.append({
            "patient_id": r["patient_id"],
            "image_file": r["image_file"],
            "title": ttl,
            "is_outlier": is_out,
            "y_true": float(r["y_true"]),
            "y_pred_opt": float(r["y_pred_opt"]),
            "y_pred_tta": float(r["y_pred_tta"]),
            "abs_error": float(r["abs_error"]),
            "c7_vis": float(r["c7_visibility_ratio"]),
            "arch_sd": float(r["ens_arch_std"]),
            "mechanism": r["mechanism"],
            "member_preds": [float(r[m]) for m in member_names],
        })
    outlier_cam_items = extract_visual_cams_for_cases(BASE_DIR, outlier_rows, device)
    plot_outlier_case_studies(outlier_cam_items, figures_dir)
    t_b2 = time.time() - t_s2
    print(f"[{datetime.now().strftime('%H:%M:%S')}] -> Hoàn tất Bước 2 trong {t_b2:.2f}s", flush=True)

    # =========================================================================
    # BƯỚC 3: LƯỢNG HÓA ĐỘ BẤT ĐỊNH & PHÁC ĐỒ CHUYỂN TUYẾN (BẢNG 11, HÌNH 15)
    # =========================================================================
    t_s3 = time.time()
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] [BƯỚC 3/4] TÍNH ĐỘ BẤT ĐỊNH TTA-3 & PHÁC ĐỒ CHUYỂN TUYẾN LÂM SÀNG...", flush=True)
    test_ds = CSXADataset(test_csv, img_dir, img_size=384, is_train=False, use_clahe=True, cache_dir=cache_dir, preload_ram=True, return_uint8=True)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
    tta_angle_mat = compute_tta_angle_matrix(ckpt_dir, ens_cfg, test_loader, device, angles=(0.0, -3.0, 3.0))

    unc_stats, table11_df, sigma_arch, sigma_tta, sigma_total, triage_score = analyze_uncertainty_and_referral(
        ens_tta_df["y_true"].values,
        ens_tta_df["y_pred"].values,
        member_preds_mat,
        tta_angle_mat,
        train_mean_cobb,
    )
    export_table(
        table11_df,
        tables_dir,
        "table11_week5_uncertainty_referral",
        "Table 11: Predictive Uncertainty & Selective Clinical Referral Protocol (Test N=748)",
        "Predictive Uncertainty and Selective Radiologist Referral Trade-off on Test Set (N=748)",
        "tab:week5_uncertainty_referral",
    )
    print("\n[BẢNG 11: PHÁC ĐỒ CHUYỂN TUYẾN CHỌN LỌC THEO ĐỘ BẤT ĐỊNH DỰ ĐOÁN]", flush=True)
    print(table11_df.to_string(index=False), flush=True)
    plot_uncertainty_and_referral(ens_tta_df, sigma_total, triage_score, unc_stats, table11_df, figures_dir)
    t_b3 = time.time() - t_s3
    print(f"[{datetime.now().strftime('%H:%M:%S')}] -> Hoàn tất Bước 3 trong {t_b3:.2f}s", flush=True)

    # =========================================================================
    # BƯỚC 4: HIỆU CHỈNH HẬU XỬ LÝ KHÔNG RÒ RỈ (VALIDATION -> TEST, BẢNG 12, HÌNH 16)
    # =========================================================================
    t_s4 = time.time()
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] [BƯỚC 4/4] HIỆU CHỈNH HẬU XỬ LÝ KHỬ CO ĐUÔI (VALIDATION -> TEST)...", flush=True)
    cal_summary, table12_df, y_cal_pb = evaluate_posthoc_calibration(
        val_ens_df["y_true"].values,
        val_ens_df["y_pred"].values,
        ens_opt_df["y_true"].values,
        ens_opt_df["y_pred"].values,
    )
    export_table(
        table12_df,
        tables_dir,
        "table12_week5_posthoc_calibration",
        "Table 12: Zero-Leakage Post-hoc Calibration Results (Fitted on Val N=743, Evaluated on Test N=748)",
        "Post-hoc Linear Calibration Results on Independent Test Set (N=748)",
        "tab:week5_posthoc_calibration",
    )
    print("\n[BẢNG 12: KẾT QUẢ HIỆU CHỈNH HẬU XỬ LÝ KHỬ PROPORTIONAL BIAS]", flush=True)
    print(table12_df.to_string(index=False), flush=True)

    cal_df = ens_opt_df.copy()
    cal_df["y_pred_raw"] = cal_df["y_pred"]
    cal_df["y_pred"] = np.round(y_cal_pb, 4)
    cal_df["error"] = np.round(y_cal_pb - cal_df["y_true"].values, 4)
    cal_df["abs_error"] = np.round(np.abs(cal_df["error"].values), 4)
    cal_df.to_csv(os.path.join(log_dir, "test_preds_ensemble_pb_calibrated.csv"), index=False)

    plot_posthoc_calibration(
        ens_opt_df["y_true"].values,
        ens_opt_df["y_pred"].values,
        y_cal_pb,
        cal_summary,
        table12_df,
        figures_dir,
    )
    t_b4 = time.time() - t_s4
    print(f"[{datetime.now().strftime('%H:%M:%S')}] -> Hoàn tất Bước 4 trong {t_b4:.2f}s", flush=True)

    # Lưu tổng hợp JSON Tuần 5
    total_elapsed = time.time() - t0
    end_dt = datetime.now()
    summary_w5 = {
        "created_at": end_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "start_time": start_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "end_time": end_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "total_time_s": round(total_elapsed, 2),
        "step_timings_s": {
            "step1_xai_748": round(t_b1, 2),
            "step2_outlier_and_figs": round(t_b2, 2),
            "step3_uncertainty_referral": round(t_b3, 2),
            "step4_calibration": round(t_b4, 2),
        },
        "train_mean_cobb": round(train_mean_cobb, 4),
        "xai_overall_table9": table9_df[table9_df["Subgroup"] == "All Test"].to_dict(orient="records"),
        "c7_visibility_stats": {
            "overall_mean": round(float(per_img_xai_df["c7_visibility_ratio"].mean()), 4),
            "p0562_vis": float(per_img_xai_df.loc[per_img_xai_df["patient_id"] == "P_0562", "c7_visibility_ratio"].iloc[0]),
            "p3833_vis": float(per_img_xai_df.loc[per_img_xai_df["patient_id"] == "P_3833", "c7_visibility_ratio"].iloc[0]),
        },
        "uncertainty_stats": unc_stats,
        "calibration_summary": cal_summary,
    }
    w5_json = os.path.join(log_dir, "week5_xai_summary.json")
    with open(w5_json, "w", encoding="utf-8") as f:
        json.dump(summary_w5, f, ensure_ascii=False, indent=2)
    print(f"[OK] Đã lưu tổng hợp Tuần 5 tại: {w5_json}", flush=True)

    print("\n" + "=" * 88, flush=True)
    print(f"[{end_dt.strftime('%Y-%m-%d %H:%M:%S')}] [HOÀN THÀNH] TOÀN BỘ KẾ HOẠCH TUẦN 5!", flush=True)
    print(f"  - Bắt đầu:             {start_dt.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    print(f"  - Kết thúc:            {end_dt.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)
    print(f"  - Tổng thời gian thực: {total_elapsed:.2f} giây", flush=True)
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()
