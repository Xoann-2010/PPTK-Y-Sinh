"""
================================================================================
KỊCH BẢN ĐIỀU PHỐI TRIỂN KHAI TUẦN 6 (WEEK 6 MASTER ORCHESTRATOR)
1. Chuẩn hóa cache 23 mốc giải phẫu (384x384) & trọng số LDS trên tập Train (N=3.471).
2. Huấn luyện & Tái sử dụng 3 mô hình lõi Tuần 6:
   - Paradigm I (LDS): ConvNeXt-Tiny-LDS (cân bằng đuôi phân bố góc Cobb).
   - Paradigm II (Anatomical FPN + DSNT): ResNet-34-AnatFPN & ConvNeXt-Tiny-AnatFPN.
3. Suy luận chỉ từ ảnh X-quang + TTA-3 (0°, -3°, +3°) trên Validation (743) & Test (748).
4. Khớp Tổ hợp Liên mô thức (SLSQP), Passing-Bablok Calibration & Split-Conformal
   (90% / 95%) hoàn toàn trên Validation -> Xuất Bảng 13–16 & Hình 17–20 (DPI 300).
================================================================================
"""

import json
import os
import sys
import time
from datetime import datetime
import cv2
import numpy as np
import pandas as pd
import torch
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

from dataset import prepare_preprocessed_cache
from dataset_week6 import CSXAWeek6Dataset, compute_lds_weights, prepare_landmarks_cache
from train_baseline import format_duration
from train_week6 import (
    predict_anatomical_fpn_with_tta,
    predict_holistic_with_tta,
    train_anatomical_fpn_experiment,
    train_lds_holistic_experiment,
)
from conformal_week6 import (
    build_outlier_rescue_table,
    evaluate_landmark_localization,
    evaluate_split_conformal,
    fit_and_evaluate_cross_paradigm_ensemble,
)
from visualize_week6 import (
    plot_anatomical_keypoints_grid,
    plot_conformal_prediction_intervals,
    plot_cross_paradigm_diagnostics,
    plot_paradigm_ablation_and_landmarks,
)
from xai_week5 import compute_c7_visibility_ratio, load_landmarks_384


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


def _align_preds_by_pid(csv_path: str, ref_pids: np.ndarray) -> np.ndarray:
    df = pd.read_csv(csv_path)
    df_idx = df.set_index("patient_id").loc[ref_pids]
    return df_idx["y_pred"].values.astype(np.float64)


def main():
    t0 = time.time()
    start_dt = datetime.now()
    print("=" * 88, flush=True)
    print(f"[{start_dt.strftime('%Y-%m-%d %H:%M:%S')}] [BẮT ĐẦU] KẾ HOẠCH TUẦN 6: ANATOMICAL 23-LANDMARK FPN + LDS + SPLIT-CONFORMAL", flush=True)
    print("=" * 88, flush=True)

    ckpt_dir = os.path.join(BASE_DIR, "data", "raw", "checkpoints") if os.path.isdir(os.path.join(BASE_DIR, "data", "raw", "checkpoints")) else os.path.join(BASE_DIR, "outputs", "checkpoints")
    log_dir = os.path.join(BASE_DIR, "outputs", "logs")
    tables_dir = os.path.join(BASE_DIR, "outputs", "tables")
    figures_dir = os.path.join(BASE_DIR, "outputs", "figures")
    for d in [ckpt_dir, log_dir, tables_dir, figures_dir]:
        os.makedirs(d, exist_ok=True)

    full_csv = os.path.join(BASE_DIR, "data", "processed", "full_dataset.csv")
    train_csv = os.path.join(BASE_DIR, "data", "processed", "train.csv")
    val_csv = os.path.join(BASE_DIR, "data", "processed", "val.csv")
    test_csv = os.path.join(BASE_DIR, "data", "processed", "test.csv")
    img_dir = os.path.join(BASE_DIR, "data", "raw", "datasets-PNG", "datasets-PNG")
    cache_dir = os.path.join(BASE_DIR, "data", "raw", "cache_384_clahe")
    json_dir = os.path.join(BASE_DIR, "data", "raw", "datasets-JSON", "datasets-JSON")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[DEVICE] {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)

    # =========================================================================
    # BƯỚC 1: CACHE ẢNH, CACHE 23 MỐC & TÍNH TRỌNG SỐ LDS TRÊN TRAIN
    # =========================================================================
    t_s1 = time.time()
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] [BƯỚC 1/5] CHUẨN BỊ CACHE 23 MỐC, TRỌNG SỐ LDS & NẠP DATASET VÀO RAM...", flush=True)
    prepare_preprocessed_cache(full_csv, img_dir, cache_dir, img_size=384, use_clahe=True)
    lm_map = prepare_landmarks_cache(BASE_DIR, img_size=384)

    train_df = pd.read_csv(train_csv).reset_index(drop=True)
    val_df = pd.read_csv(val_csv).reset_index(drop=True)
    test_df = pd.read_csv(test_csv).reset_index(drop=True)

    lds_info = compute_lds_weights(train_df["cobb_angle"].values, bin_width=1.0, kernel_sigma=3.0, alpha=0.5, clip_bounds=(0.60, 3.50))
    print(
        f"[LDS WEIGHTS] min={lds_info['min_w']}, max={lds_info['max_w']} | "
        f"Mean Weight Kyphosis={lds_info['mean_kyphosis_w']}, Tail Lordosis={lds_info['mean_tail_lordosis_w']}, Center={lds_info['mean_center_w']}",
        flush=True,
    )

    train_ds = CSXAWeek6Dataset(
        train_csv, img_dir, lm_map, img_size=384, is_train=True, use_clahe=True, cache_dir=cache_dir,
        preload_ram=True, return_uint8=True, sample_weights=lds_info["weights"],
    )
    val_ds = CSXAWeek6Dataset(
        val_csv, img_dir, lm_map, img_size=384, is_train=False, use_clahe=True, cache_dir=cache_dir,
        preload_ram=True, return_uint8=True,
    )
    test_ds = CSXAWeek6Dataset(
        test_csv, img_dir, lm_map, img_size=384, is_train=False, use_clahe=True, cache_dir=cache_dir,
        preload_ram=True, return_uint8=True,
    )
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
    t_b1 = time.time() - t_s1
    print(f"[{datetime.now().strftime('%H:%M:%S')}] -> Hoàn tất Bước 1 trong {t_b1:.2f}s", flush=True)

    # =========================================================================
    # BƯỚC 2: HUẤN LUYỆN CÁC MÔ HÌNH TUẦN 6 (LDS + ANATOMICAL FPN)
    # =========================================================================
    t_s2 = time.time()
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] [BƯỚC 2/5] HUẤN LUYỆN / TÁI SỬ DỤNG MÔ HÌNH TUẦN 6...", flush=True)
    m_lds, _, _ = train_lds_holistic_experiment(
        BASE_DIR, train_ds, val_ds, backbone="convnext_tiny", epochs=18, batch_size=16, grad_accum_steps=2, lr=2.0e-4, patience=6, seed=42,
    )
    m_r34_anat, _, _ = train_anatomical_fpn_experiment(
        BASE_DIR, train_ds, val_ds, backbone="resnet34", epochs=25, batch_size=32, grad_accum_steps=1, lr_backbone=2.5e-4, lr_head=7.5e-4, patience=8, seed=42,
    )
    m_cnx_anat, _, _ = train_anatomical_fpn_experiment(
        BASE_DIR, train_ds, val_ds, backbone="convnext_tiny", epochs=22, batch_size=16, grad_accum_steps=2, lr_backbone=2.0e-4, lr_head=6.0e-4, patience=7, seed=42,
    )
    t_b2 = time.time() - t_s2
    print(f"[{datetime.now().strftime('%H:%M:%S')}] -> Hoàn tất Bước 2 trong {format_duration(t_b2)} ({t_b2:.2f}s)", flush=True)

    # =========================================================================
    # BƯỚC 3: SUY LUẬN ĐỘC LẬP TTA-3 TRÊN VALIDATION & TEST (CHỈ DÙNG ẢNH)
    # =========================================================================
    t_s3 = time.time()
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] [BƯỚC 3/5] SUY LUẬN TTA-3 ĐỘC LẬP TRÊN VAL (743) & TEST (748)...", flush=True)

    # 3A. Suy luận mô hình Tuần 6 (LDS + 2 AnatFPN)
    lds_val = predict_holistic_with_tta(os.path.join(ckpt_dir, "best_convnext_tiny_lds.pth"), "convnext_tiny", val_loader, device)
    lds_test = predict_holistic_with_tta(os.path.join(ckpt_dir, "best_convnext_tiny_lds.pth"), "convnext_tiny", test_loader, device)

    r34_anat_val = predict_anatomical_fpn_with_tta(os.path.join(ckpt_dir, "best_resnet34_anat_fpn.pth"), "resnet34", val_loader, device)
    r34_anat_test = predict_anatomical_fpn_with_tta(os.path.join(ckpt_dir, "best_resnet34_anat_fpn.pth"), "resnet34", test_loader, device)

    cnx_anat_val = predict_anatomical_fpn_with_tta(os.path.join(ckpt_dir, "best_convnext_tiny_anat_fpn.pth"), "convnext_tiny", val_loader, device)
    cnx_anat_test = predict_anatomical_fpn_with_tta(os.path.join(ckpt_dir, "best_convnext_tiny_anat_fpn.pth"), "convnext_tiny", test_loader, device)

    # 3B. Nạp 5 kiến trúc Tuần 3/4 & tính TTA-3 đối xứng trên Validation (Test dùng đúng test_preds_ensemble_weighted_tta3.csv)
    with open(os.path.join(ckpt_dir, "ensemble_week3_config.json"), "r", encoding="utf-8") as f:
        ens_cfg = json.load(f)

    val_pids = val_df["patient_id"].values
    test_pids = test_df["patient_id"].values

    val_5_tta_mat, val_5_raw_mat, test_5_raw_mat = [], [], []
    cnx_w4_val_tta, cnx_w4_test_tta = None, None
    for mem in ens_cfg["members"]:
        m_exp = mem["experiment"]
        m_bb = mem["backbone"]
        cp = os.path.join(ckpt_dir, f"best_{m_exp}.pth")
        v_tta_res = predict_holistic_with_tta(cp, m_bb, val_loader, device)
        val_5_tta_mat.append(v_tta_res["y_tta"])
        val_5_raw_mat.append(_align_preds_by_pid(os.path.join(log_dir, f"val_preds_{m_exp}.csv"), val_pids))
        test_5_raw_mat.append(_align_preds_by_pid(os.path.join(log_dir, f"test_preds_{m_exp}.csv"), test_pids))
        if m_bb == "convnext_tiny":
            cnx_w4_val_tta = v_tta_res["y_tta"]
            cnx_w4_test_tta = _align_preds_by_pid(os.path.join(log_dir, "test_preds_convnext_tiny_tta3.csv"), test_pids)

    weights_w3 = np.array([float(m["optimal_weight"]) for m in ens_cfg["members"]], dtype=np.float64)
    val_5_tta_mat = np.column_stack(val_5_tta_mat)
    val_5_raw_mat = np.column_stack(val_5_raw_mat)
    test_5_raw_mat = np.column_stack(test_5_raw_mat)

    hol_5_val_tta = val_5_tta_mat @ weights_w3
    hol_5_test_tta = _align_preds_by_pid(os.path.join(log_dir, "test_preds_ensemble_weighted_tta3.csv"), test_pids)

    r34_w2_val = _align_preds_by_pid(os.path.join(log_dir, "val_preds_resnet34_smooth_l1.csv"), val_pids)
    r34_w2_test = _align_preds_by_pid(os.path.join(log_dir, "test_preds_resnet34_smooth_l1.csv"), test_pids)

    t_b3 = time.time() - t_s3
    print(f"[{datetime.now().strftime('%H:%M:%S')}] -> Hoàn tất Bước 3 trong {t_b3:.2f}s", flush=True)

    # =========================================================================
    # BƯỚC 4: ĐÁNH GIÁ ĐỊNH VỊ 23 MỐC, HYBRID ENSEMBLE & SPLIT-CONFORMAL (BẢNG 13–16)
    # =========================================================================
    t_s4 = time.time()
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] [BƯỚC 4/5] ĐÁNH GIÁ MỐC XƯƠNG, HYBRID ENSEMBLE & SPLIT-CONFORMAL...", flush=True)

    val_gt_coords = np.stack([lm_map[str(p)]["coords"] for p in val_pids], axis=0)
    test_gt_coords = np.stack([lm_map[str(p)]["coords"] for p in test_pids], axis=0)

    test_c7_vis = np.zeros(len(test_df), dtype=np.float64)
    for i, fn in enumerate(test_df["image_file"]):
        gray = cv2.imread(os.path.join(cache_dir, str(fn)), cv2.IMREAD_GRAYSCALE)
        lm_w5 = load_landmarks_384(os.path.join(json_dir, str(fn).replace(".png", ".json")), target_size=384)
        test_c7_vis[i] = compute_c7_visibility_ratio(gray, lm_w5)

    # Bảng 13: Định vị 23 mốc xương trên Test (N=748)
    table13_df, dual_val_coords, dual_test_coords, per_img_lm, lm_meta = evaluate_landmark_localization(
        val_gt_coords,
        r34_anat_val["coords_384"],
        cnx_anat_val["coords_384"],
        test_gt_coords,
        r34_anat_test["coords_384"],
        cnx_anat_test["coords_384"],
        test_c7_vis,
    )
    export_table(
        table13_df,
        tables_dir,
        "table13_week6_landmark_localization",
        "Table 13: 23-Landmark Anatomical Localization Evaluation on Independent Test Set (N=748)",
        "23-Landmark Anatomical Localization on Independent Test Set (N=748)",
        "tab:week6_landmarks",
    )
    print("\n[BẢNG 13: ĐÁNH GIÁ ĐỊNH VỊ 23 MỐC XƯƠNG TRÊN TẬP TEST (N=748)]", flush=True)
    print(table13_df.to_string(index=False), flush=True)

    # Bảng 14: Đối chuẩn Liên mô thức Tuần 2 -> Tuần 6
    preds_bundle = {
        "r34_w2": {"val_tta": r34_w2_val, "test_tta": r34_w2_test},
        "cnx_w4": {"val_tta": cnx_w4_val_tta, "test_tta": cnx_w4_test_tta},
        "holistic_5arch": {"val_tta": hol_5_val_tta, "test_tta": hol_5_test_tta},
        "cnx_lds": {"val_tta": lds_val["y_tta"], "test_tta": lds_test["y_tta"]},
        "r34_anat_geom": {"val_tta": r34_anat_val["y_geom_tta"], "test_tta": r34_anat_test["y_geom_tta"]},
        "r34_anat_fus": {"val_tta": r34_anat_val["y_fusion_tta"], "test_tta": r34_anat_test["y_fusion_tta"]},
        "cnx_anat_geom": {"val_tta": cnx_anat_val["y_geom_tta"], "test_tta": cnx_anat_test["y_geom_tta"]},
        "cnx_anat_fus": {"val_tta": cnx_anat_val["y_fusion_tta"], "test_tta": cnx_anat_test["y_fusion_tta"]},
    }
    table14_df, hyb_out = fit_and_evaluate_cross_paradigm_ensemble(val_df, test_df, preds_bundle)
    export_table(
        table14_df,
        tables_dir,
        "table14_week6_paradigm_comparison",
        "Table 14: Cross-Paradigm Benchmarking & Hybrid Ensemble Evaluation (Val -> Test N=748)",
        "Cross-Paradigm Benchmarking from Week 2 Baseline to Week 6 Hybrid Ensemble (Test N=748)",
        "tab:week6_paradigm_comparison",
    )
    print("\n[BẢNG 14: ĐỐI CHUẨN LIÊN MÔ THỨC TỪ TUẦN 2 ĐẾN TUẦN 6]", flush=True)
    print(table14_df.to_string(index=False), flush=True)

    # Bảng 16: Split-Conformal Prediction Intervals (90% & 95%, khớp NNLS trên Validation)
    hol_arch_sd_val = np.std(val_5_raw_mat, axis=1, ddof=0)
    hol_arch_sd_test = np.std(test_5_raw_mat, axis=1, ddof=0)
    anat_arch_sd_val = np.abs(r34_anat_val["y_fusion_tta"] - cnx_anat_val["y_fusion_tta"]) * 0.5
    anat_arch_sd_test = np.abs(r34_anat_test["y_fusion_tta"] - cnx_anat_test["y_fusion_tta"]) * 0.5

    c7_sp_val = 0.5 * (r34_anat_val["kp_spread_px"][:, [2, 3]].mean(axis=1) + cnx_anat_val["kp_spread_px"][:, [2, 3]].mean(axis=1))
    c7_sp_test = 0.5 * (r34_anat_test["kp_spread_px"][:, [2, 3]].mean(axis=1) + cnx_anat_test["kp_spread_px"][:, [2, 3]].mean(axis=1))

    val_diff_feats = np.column_stack([
        np.ones(len(val_df)),
        np.abs(hyb_out["dual_anat_val"] - hol_5_val_tta),
        hol_arch_sd_val,
        anat_arch_sd_val,
        c7_sp_val,
    ])
    test_diff_feats = np.column_stack([
        np.ones(len(test_df)),
        np.abs(hyb_out["dual_anat_test"] - hol_5_test_tta),
        hol_arch_sd_test,
        anat_arch_sd_test,
        c7_sp_test,
    ])

    table16_df, conf_intervals, conf_meta = evaluate_split_conformal(
        val_df,
        test_df,
        hyb_out["hybrid_cal_val"],
        hyb_out["hybrid_cal_test"],
        val_diff_feats,
        test_diff_feats,
        test_c7_vis,
    )
    export_table(
        table16_df,
        tables_dir,
        "table16_week6_conformal_intervals",
        "Table 16: Distribution-Free Split-Conformal Prediction Intervals (Val N=743 -> Test N=748)",
        "Split-Conformal Prediction Intervals Coverage and Width on Test Set (N=748)",
        "tab:week6_conformal",
    )
    print("\n[BẢNG 16: KHOẢNG DỰ ĐOÁN SPLIT-CONFORMAL (90% & 95%) TRÊN TẬP TEST (N=748)]", flush=True)
    print(table16_df.to_string(index=False), flush=True)

    # Bảng 15: Đối chứng giải cứu Top 10 ca ngoại lai Tuần 5
    table15_df = build_outlier_rescue_table(
        test_df,
        hol_5_test_tta,
        hyb_out["dual_geom_test"],
        hyb_out["hybrid_cal_test"],
        hol_5_test_tta,
        hyb_out["dual_anat_test"],
        conf_intervals["adap_95_low"],
        conf_intervals["adap_95_high"],
    )
    export_table(
        table15_df,
        tables_dir,
        "table15_week6_outlier_rescue",
        "Table 15: Outlier Rescue & Cross-Paradigm Disagreement Audit on Top-10 Week-5 Outliers",
        "Outlier Rescue Performance of Week-6 Cross-Paradigm Hybrid Ensemble on Top-10 Week-5 Outliers",
        "tab:week6_outlier_rescue",
    )
    print("\n[BẢNG 15: ĐỐI CHỨNG GIẢI CỨU TOP 10 CA NGOẠI LAI NẶNG NHẤT CỦA TUẦN 5]", flush=True)
    print(table15_df.to_string(index=False), flush=True)

    t_b4 = time.time() - t_s4
    print(f"[{datetime.now().strftime('%H:%M:%S')}] -> Hoàn tất Bước 4 trong {t_b4:.2f}s", flush=True)

    # =========================================================================
    # BƯỚC 5: XUẤT HÌNH 17–20 (DPI 300), CACHE ĐỒ THỊ & NHẬT KÝ TUẦN 6
    # =========================================================================
    t_s5 = time.time()
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] [BƯỚC 5/5] XUẤT BIỂU ĐỒ HÌNH 17–20 (DPI 300) & LƯU KẾT QUẢ...", flush=True)

    # Chọn 8 ca vẽ Hình 17: Hàng 0 (4 ca chuẩn theo hình thái), Hàng 1 (4 ca ngoại lai/biên)
    y_test = test_df["cobb_angle"].values.astype(np.float64)
    y_w6 = hyb_out["hybrid_cal_test"]
    abs_err_w4 = np.abs(hol_5_test_tta - y_test)
    abs_err_w6 = np.abs(y_w6 - y_test)
    pid_to_i = {str(p): idx for idx, p in enumerate(test_pids)}

    fig17_items = []
    for cur, med_target in [("Lordosis", 19.5), ("Straight", 2.5), ("S-shaped", 9.8), ("Kyphosis", -8.5)]:
        mask = (test_df["curvature_type"].values == cur) & (abs_err_w6 <= 1.2)
        idxs = np.where(mask)[0]
        if len(idxs) == 0:
            idxs = np.where(test_df["curvature_type"].values == cur)[0]
        best_i = idxs[int(np.argmin(np.abs(y_test[idxs] - med_target) + 0.5 * abs_err_w6[idxs]))]
        fig17_items.append({
            "patient_id": str(test_pids[best_i]),
            "title": f"Rep {cur}: {test_pids[best_i]}",
            "is_outlier": False,
            "gray": cv2.imread(os.path.join(cache_dir, str(test_df["image_file"].iloc[best_i])), cv2.IMREAD_GRAYSCALE),
            "gt_coords": test_gt_coords[best_i],
            "pred_coords": dual_test_coords[best_i],
            "y_true": float(y_test[best_i]),
            "y_w4": float(hol_5_test_tta[best_i]),
            "y_w6": float(y_w6[best_i]),
            "err_w4": float(abs_err_w4[best_i]),
            "err_w6": float(abs_err_w6[best_i]),
            "mre_px": float(per_img_lm["dual_mre_px"].iloc[best_i]),
        })

    for pid in ["P_0562", "P_3833", "P_2483", "P_3447"]:
        i = pid_to_i[pid]
        curv = str(test_df["curvature_type"].iloc[i])
        fig17_items.append({
            "patient_id": pid,
            "title": f"Hard Case: {pid} ({curv})",
            "is_outlier": True,
            "gray": cv2.imread(os.path.join(cache_dir, str(test_df["image_file"].iloc[i])), cv2.IMREAD_GRAYSCALE),
            "gt_coords": test_gt_coords[i],
            "pred_coords": dual_test_coords[i],
            "y_true": float(y_test[i]),
            "y_w4": float(hol_5_test_tta[i]),
            "y_w6": float(y_w6[i]),
            "err_w4": float(abs_err_w4[i]),
            "err_w6": float(abs_err_w6[i]),
            "mre_px": float(per_img_lm["dual_mre_px"].iloc[i]),
        })

    plot_anatomical_keypoints_grid(fig17_items, figures_dir)
    plot_paradigm_ablation_and_landmarks(table13_df, table14_df, figures_dir)
    plot_conformal_prediction_intervals(y_test, y_w6, conf_intervals, table16_df, figures_dir)
    plot_cross_paradigm_diagnostics(table15_df, y_test, y_w6, table14_df, hyb_out["pb_test_cal"], figures_dir)

    # Lưu CSV dự đoán hợp nhất & Conformal cho 748 ca Test
    out_pred_df = pd.DataFrame({
        "patient_id": test_pids,
        "image_file": test_df["image_file"].values,
        "curvature_type": test_df["curvature_type"].values,
        "c7_visibility_ratio": np.round(test_c7_vis, 4),
        "y_true": np.round(y_test, 4),
        "y_w4_holistic_tta3": np.round(hol_5_test_tta, 4),
        "y_convnext_lds_tta3": np.round(lds_test["y_tta"], 4),
        "y_r34_anat_fusion_tta3": np.round(r34_anat_test["y_fusion_tta"], 4),
        "y_cnx_anat_fusion_tta3": np.round(cnx_anat_test["y_fusion_tta"], 4),
        "y_dual_anat_geom_tta3": np.round(hyb_out["dual_geom_test"], 4),
        "y_dual_anat_fusion_tta3": np.round(hyb_out["dual_anat_test"], 4),
        "y_hybrid_raw": np.round(hyb_out["hybrid_test"], 4),
        "y_hybrid_pb_cal": np.round(y_w6, 4),
        "abs_err_hybrid_cal": np.round(abs_err_w6, 4),
        "dual_mre_px": per_img_lm["dual_mre_px"].values,
        "dual_c7_err_px": per_img_lm["dual_c7_err_px"].values,
        "pi95_adap_low": np.round(conf_intervals["adap_95_low"], 4),
        "pi95_adap_high": np.round(conf_intervals["adap_95_high"], 4),
        "pi95_adap_width": np.round(2.0 * conf_intervals["adap_95_hw"], 4),
        "pi95_covered": conf_intervals["adap_95_cov"].astype(int),
    })
    out_pred_csv = os.path.join(log_dir, "test_preds_week6_hybrid_conformal.csv")
    out_pred_df.to_csv(out_pred_csv, index=False)

    # Lưu cache nhẹ cho phép vẽ lại nhanh Hình 17-20
    np.savez_compressed(
        os.path.join(log_dir, "week6_plot_cache.npz"),
        y_test=y_test,
        y_w6=y_w6,
        hol_5_test_tta=hol_5_test_tta,
        dual_test_coords=dual_test_coords,
        test_gt_coords=test_gt_coords,
        adap_95_low=conf_intervals["adap_95_low"],
        adap_95_high=conf_intervals["adap_95_high"],
        adap_95_hw=conf_intervals["adap_95_hw"],
        adap_95_cov=conf_intervals["adap_95_cov"],
    )

    t_b5 = time.time() - t_s5
    total_s = time.time() - t0
    end_dt = datetime.now()

    summary = {
        "start_time": start_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "end_time": end_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "total_time_s": round(total_s, 2),
        "step_timings_s": {
            "step1_cache_lds_ram": round(t_b1, 2),
            "step2_train_models": round(t_b2, 2),
            "step3_tta3_inference": round(t_b3, 2),
            "step4_tables_conformal": round(t_b4, 2),
            "step5_plots_export": round(t_b5, 2),
        },
        "lds_summary": {k: v for k, v in lds_info.items() if k not in ("weights", "bin_edges")},
        "model_train_metrics": {
            "convnext_tiny_lds": m_lds,
            "resnet34_anat_fpn": m_r34_anat,
            "convnext_tiny_anat_fpn": m_cnx_anat,
        },
        "landmark_meta": lm_meta,
        "ensemble_meta": {
            "weights_dual_anat": hyb_out["weights_dual_anat"],
            "weights_hybrid": hyb_out["weights_hybrid"],
            "pb_val_fit": hyb_out["pb_val_fit"],
            "pb_test_cal": hyb_out["pb_test_cal"],
        },
        "conformal_meta": conf_meta,
    }
    summary_path = os.path.join(log_dir, "week6_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[OK] Đã xuất dự đoán Test Tuần 6: {out_pred_csv}", flush=True)
    print(f"[OK] Đã lưu tổng hợp Tuần 6: {summary_path}", flush=True)
    print("\n" + "=" * 88, flush=True)
    print(f"[{end_dt.strftime('%Y-%m-%d %H:%M:%S')}] [HOÀN THÀNH] TOÀN BỘ KẾ HOẠCH TUẦN 6!", flush=True)
    print(f"  - Thời gian thực: {format_duration(total_s)} ({total_s:.2f} giây)", flush=True)
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()
