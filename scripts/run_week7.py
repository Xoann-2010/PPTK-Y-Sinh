"""
================================================================================
KỊCH BẢN ĐIỀU PHỐI TRIỂN KHAI TUẦN 7 (WEEK 7 MASTER ORCHESTRATOR)
1. Trích xuất Stage-1 Dual-AnatFPN (chỉ từ ảnh) & dựng Cache Stage-2 Native-RoI
   trực tiếp từ ảnh X-quang gốc PNG (448 Train / 384 Val-Test) + Spine-Local CLAHE.
2. Huấn luyện / Tái sử dụng 2 mô hình Stage-2 (Stride-2 192x192 DSNT + CoordConv +
   11-Pair Endplate Vector Loss + Vertebral Chain + 4-Class Morphology Head):
   - resnet34_zoom_fpn & convnext_tiny_zoom_fpn.
3. Suy luận TTA-3 (0°, -3°, +3°) chỉ từ ảnh trên Validation (743) & Test (748).
4. Đánh giá Multi-Stage Cascade Landmarks (Bảng 17), Grand Benchmark Tuần 2->7 (Bảng 18),
   Chẩn đoán 4 lớp Hình thái & C2-C6 Surrogate (Bảng 19), CQR-Mondrian Split-Conformal &
   Chuyển tuyến Thế hệ 2 (Bảng 20), và xuất Hình 21–24 (DPI 300).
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

from cascade_eval_week7 import (
    evaluate_cascade_landmarks,
    evaluate_grand_cobb_benchmark,
    evaluate_mondrian_conformal_and_triage,
    evaluate_morphology_and_c2c6,
)
from dataset import prepare_preprocessed_cache
from dataset_week6 import CSXAWeek6Dataset, compute_lds_weights, prepare_landmarks_cache
from dataset_week7 import (
    CURVATURE_CLASSES,
    CURV_TO_IDX,
    CSXAWeek7ZoomDataset,
    extract_stage1_dual_preds,
    prepare_stage2_zoom_cache,
)
from train_baseline import format_duration
from train_week6 import predict_anatomical_fpn_with_tta, predict_holistic_with_tta
from train_week7 import predict_zoom_fpn_with_tta, train_zoom_fpn_experiment
from visualize_week7 import (
    plot_coarse_to_fine_zoom_comparison,
    plot_grand_progression_and_landmarks,
    plot_mondrian_conformal_and_triage,
    plot_morphology_confusion_and_roc,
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


def _align_preds(csv_path: str, ref_pids: np.ndarray) -> np.ndarray:
    df = pd.read_csv(csv_path)
    return df.set_index("patient_id").loc[ref_pids, "y_pred"].values.astype(np.float64)


def main():
    t0 = time.time()
    start_dt = datetime.now()
    print("=" * 88, flush=True)
    print(f"[{start_dt.strftime('%Y-%m-%d %H:%M:%S')}] [BẮT ĐẦU] KẾ HOẠCH TUẦN 7: NATIVE-ROI ZOOM CASCADE + 4-CLASS MORPHOLOGY + MONDRIAN CONFORMAL", flush=True)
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
    cache_384_dir = os.path.join(BASE_DIR, "data", "raw", "cache_384_clahe")
    roi_cache_dir = os.path.join(BASE_DIR, "data", "raw", "cache_roi_week7")
    json_dir = os.path.join(BASE_DIR, "data", "raw", "datasets-JSON", "datasets-JSON")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[DEVICE] {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)

    # =========================================================================
    # BƯỚC 1: STAGE-1 DUAL PREDS + NATIVE-ROI ZOOM CACHE + LDS + RAM PRELOAD
    # =========================================================================
    t_s1 = time.time()
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] [BƯỚC 1/5] DỰNG CACHE STAGE-2 NATIVE-ROI TỪ ẢNH GỐC & NẠP RAM...", flush=True)
    prepare_preprocessed_cache(full_csv, img_dir, cache_384_dir, img_size=384, use_clahe=True)
    lm_map = prepare_landmarks_cache(BASE_DIR, img_size=384)
    stage1_map = extract_stage1_dual_preds(BASE_DIR, device)
    roi_meta_map = prepare_stage2_zoom_cache(BASE_DIR, stage1_map, lm_map, margin_eval_384=46.0, margin_train_384=54.0)

    train_df = pd.read_csv(train_csv).reset_index(drop=True)
    val_df = pd.read_csv(val_csv).reset_index(drop=True)
    test_df = pd.read_csv(test_csv).reset_index(drop=True)

    lds_info = compute_lds_weights(train_df["cobb_angle"].values, bin_width=1.0, kernel_sigma=3.0, alpha=0.5, clip_bounds=(0.60, 3.50))

    train_zoom_ds = CSXAWeek7ZoomDataset(train_csv, roi_cache_dir, lm_map, roi_meta_map, is_train=True, preload_ram=True, sample_weights=lds_info["weights"])
    val_zoom_ds = CSXAWeek7ZoomDataset(val_csv, roi_cache_dir, lm_map, roi_meta_map, is_train=False, preload_ram=True)
    test_zoom_ds = CSXAWeek7ZoomDataset(test_csv, roi_cache_dir, lm_map, roi_meta_map, is_train=False, preload_ram=True)

    val_zoom_loader = DataLoader(val_zoom_ds, batch_size=16, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
    test_zoom_loader = DataLoader(test_zoom_ds, batch_size=16, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
    t_b1 = time.time() - t_s1
    print(f"[{datetime.now().strftime('%H:%M:%S')}] -> Hoàn tất Bước 1 trong {t_b1:.2f}s", flush=True)

    # =========================================================================
    # BƯỚC 2: HUẤN LUYỆN STAGE-2 ZOOM-FPN (RESNET-34 & CONVNEXT-TINY)
    # =========================================================================
    t_s2 = time.time()
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] [BƯỚC 2/5] HUẤN LUYỆN / TÁI SỬ DỤNG STAGE-2 ZOOM-FPN...", flush=True)
    m_s2_r34, _, _ = train_zoom_fpn_experiment(
        BASE_DIR, train_zoom_ds, val_zoom_ds, backbone="resnet34", epochs=24, batch_size=16, grad_accum_steps=2, lr_backbone=2.5e-4, lr_head=7.5e-4, patience=8, seed=42,
    )
    m_s2_cnx, _, _ = train_zoom_fpn_experiment(
        BASE_DIR, train_zoom_ds, val_zoom_ds, backbone="convnext_tiny", epochs=20, batch_size=8, grad_accum_steps=4, lr_backbone=2.0e-4, lr_head=6.0e-4, patience=7, seed=42,
    )
    t_b2 = time.time() - t_s2
    print(f"[{datetime.now().strftime('%H:%M:%S')}] -> Hoàn tất Bước 2 trong {format_duration(t_b2)} ({t_b2:.2f}s)", flush=True)

    # =========================================================================
    # BƯỚC 3: SUY LUẬN ĐỘC LẬP TTA-3 TRÊN VALIDATION (743) & TEST (748)
    # =========================================================================
    t_s3 = time.time()
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] [BƯỚC 3/5] SUY LUẬN ĐỘC LẬP TTA-3 STAGE-2 & ĐỒNG BỘ STAGE-1 / HOLISTIC...", flush=True)

    s2_r34_val = predict_zoom_fpn_with_tta(os.path.join(ckpt_dir, "best_resnet34_zoom_fpn.pth"), "resnet34", val_zoom_loader, device)
    s2_r34_test = predict_zoom_fpn_with_tta(os.path.join(ckpt_dir, "best_resnet34_zoom_fpn.pth"), "resnet34", test_zoom_loader, device)
    s2_cnx_val = predict_zoom_fpn_with_tta(os.path.join(ckpt_dir, "best_convnext_tiny_zoom_fpn.pth"), "convnext_tiny", val_zoom_loader, device)
    s2_cnx_test = predict_zoom_fpn_with_tta(os.path.join(ckpt_dir, "best_convnext_tiny_zoom_fpn.pth"), "convnext_tiny", test_zoom_loader, device)

    # Suy luận Stage-1 W6 trên ảnh 384x384 để lấy đầy đủ tọa độ & góc TTA-3 cho Val & Test
    val_ds_384 = CSXAWeek6Dataset(val_csv, img_dir, lm_map, img_size=384, is_train=False, use_clahe=True, cache_dir=cache_384_dir, preload_ram=True, return_uint8=True)
    test_ds_384 = CSXAWeek6Dataset(test_csv, img_dir, lm_map, img_size=384, is_train=False, use_clahe=True, cache_dir=cache_384_dir, preload_ram=True, return_uint8=True)
    val_loader_384 = DataLoader(val_ds_384, batch_size=32, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
    test_loader_384 = DataLoader(test_ds_384, batch_size=32, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    s1_r34_val = predict_anatomical_fpn_with_tta(os.path.join(ckpt_dir, "best_resnet34_anat_fpn.pth"), "resnet34", val_loader_384, device)
    s1_r34_test = predict_anatomical_fpn_with_tta(os.path.join(ckpt_dir, "best_resnet34_anat_fpn.pth"), "resnet34", test_loader_384, device)
    s1_cnx_val = predict_anatomical_fpn_with_tta(os.path.join(ckpt_dir, "best_convnext_tiny_anat_fpn.pth"), "convnext_tiny", val_loader_384, device)
    s1_cnx_test = predict_anatomical_fpn_with_tta(os.path.join(ckpt_dir, "best_convnext_tiny_anat_fpn.pth"), "convnext_tiny", test_loader_384, device)

    # Nạp 5-Arch Holistic TTA-3 đối xứng trên Val & Test
    with open(os.path.join(ckpt_dir, "ensemble_week3_config.json"), "r", encoding="utf-8") as f:
        ens_cfg = json.load(f)
    val_pids = val_df["patient_id"].values
    test_pids = test_df["patient_id"].values
    weights_w3 = np.array([float(m["optimal_weight"]) for m in ens_cfg["members"]], dtype=np.float64)

    val_5_tta_cols = []
    for mem in ens_cfg["members"]:
        v_res = predict_holistic_with_tta(os.path.join(ckpt_dir, f"best_{mem['experiment']}.pth"), mem["backbone"], val_loader_384, device)
        val_5_tta_cols.append(v_res["y_tta"])
    hol_w4_val = np.column_stack(val_5_tta_cols) @ weights_w3
    hol_w4_test = _align_preds(os.path.join(log_dir, "test_preds_ensemble_weighted_tta3.csv"), test_pids)

    r34_w2_val = _align_preds(os.path.join(log_dir, "val_preds_resnet34_smooth_l1.csv"), val_pids)
    r34_w2_test = _align_preds(os.path.join(log_dir, "test_preds_resnet34_smooth_l1.csv"), test_pids)

    with open(os.path.join(log_dir, "week6_summary.json"), "r", encoding="utf-8") as f:
        w6_sum = json.load(f)
    w_hyb6 = w6_sum["ensemble_meta"]["weights_hybrid"]
    w6_hybrid_val = (
        w_hyb6["holistic_5arch_w3"] * hol_w4_val
        + w_hyb6["resnet34_anat_fpn"] * s1_r34_val["y_fusion_tta"]
        + w_hyb6["convnext_tiny_anat_fpn"] * s1_cnx_val["y_fusion_tta"]
    )
    w6_test_df = pd.read_csv(os.path.join(log_dir, "test_preds_week6_hybrid_conformal.csv")).set_index("patient_id").loc[test_pids]
    w6_hybrid_test = w6_test_df["y_hybrid_raw"].values.astype(np.float64)

    w_s1_dual = w6_sum["ensemble_meta"]["weights_dual_anat"]
    w6_s1_dual_val = w_s1_dual["resnet34_anat_fpn"] * s1_r34_val["y_fusion_tta"] + w_s1_dual["convnext_tiny_anat_fpn"] * s1_cnx_val["y_fusion_tta"]
    w6_s1_dual_test = w_s1_dual["resnet34_anat_fpn"] * s1_r34_test["y_fusion_tta"] + w_s1_dual["convnext_tiny_anat_fpn"] * s1_cnx_test["y_fusion_tta"]

    t_b3 = time.time() - t_s3
    print(f"[{datetime.now().strftime('%H:%M:%S')}] -> Hoàn tất Bước 3 trong {t_b3:.2f}s", flush=True)

    # =========================================================================
    # BƯỚC 4: ĐÁNH GIÁ TOÀN DIỆN (BẢNG 17–20)
    # =========================================================================
    t_s4 = time.time()
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] [BƯỚC 4/5] ĐÁNH GIÁ CASCADE, HÌNH THÁI 4 LỚP & MONDRIAN CONFORMAL...", flush=True)

    val_gt_coords = np.stack([lm_map[str(p)]["coords"] for p in val_pids], axis=0)
    test_gt_coords = np.stack([lm_map[str(p)]["coords"] for p in test_pids], axis=0)
    s1_val_dual_coords = np.stack([stage1_map[str(p)]["s1_coords_384"] for p in val_pids], axis=0)
    s1_test_dual_coords = np.stack([stage1_map[str(p)]["s1_coords_384"] for p in test_pids], axis=0)

    test_c7_vis = np.zeros(len(test_df), dtype=np.float64)
    for i, fn in enumerate(test_df["image_file"]):
        gray = cv2.imread(os.path.join(cache_384_dir, str(fn)), cv2.IMREAD_GRAYSCALE)
        lm_w5 = load_landmarks_384(os.path.join(json_dir, str(fn).replace(".png", ".json")), target_size=384)
        test_c7_vis[i] = compute_c7_visibility_ratio(gray, lm_w5)

    # Bảng 17: Định vị 23 mốc Stage-1 vs Stage-2 vs Multi-Stage Cascade
    val_c_dict = {"s1_r34": s1_r34_val["coords_384"], "s1_cnx": s1_cnx_val["coords_384"], "s1_dual": s1_val_dual_coords, "s2_r34": s2_r34_val["coords_384"], "s2_cnx": s2_cnx_val["coords_384"]}
    test_c_dict = {"s1_r34": s1_r34_test["coords_384"], "s1_cnx": s1_cnx_test["coords_384"], "s1_dual": s1_test_dual_coords, "s2_r34": s2_r34_test["coords_384"], "s2_cnx": s2_cnx_test["coords_384"]}
    table17_df, val_s2_dual_coords, test_s2_dual_coords, val_cas_coords, test_cas_coords, lm_meta_w7 = evaluate_cascade_landmarks(
        val_gt_coords, val_c_dict, test_gt_coords, test_c_dict, test_c7_vis,
    )
    export_table(table17_df, tables_dir, "table17_week7_cascade_landmarks", "Table 17: Stage-1 vs. Stage-2 Native-RoI Zoom & Multi-Stage Cascade 23-Landmark Localization (Test N=748)", "Cascade 23-Landmark Localization on Test Set (N=748)", "tab:week7_landmarks")
    print("\n[BẢNG 17: ĐỊNH VỊ 23 MỐC XƯƠNG STAGE-1 VS STAGE-2 ZOOM & CASCADE]", flush=True)
    print(table17_df.to_string(index=False), flush=True)

    # Bảng 18: Grand Cobb Benchmark Tuần 2 -> Tuần 7
    cobb_bundle = {
        "w2_r34": {"val": r34_w2_val, "test": r34_w2_test},
        "w4_holistic": {"val": hol_w4_val, "test": hol_w4_test},
        "w6_s1_dual": {"val": w6_s1_dual_val, "test": w6_s1_dual_test},
        "w6_hybrid": {"val": w6_hybrid_val, "test": w6_hybrid_test},
        "s1_r34": {"val": s1_r34_val["y_fusion_tta"], "test": s1_r34_test["y_fusion_tta"]},
        "s1_cnx": {"val": s1_cnx_val["y_fusion_tta"], "test": s1_cnx_test["y_fusion_tta"]},
        "s2_r34_geom": {"val": s2_r34_val["y_geom_tta"], "test": s2_r34_test["y_geom_tta"]},
        "s2_r34_fus": {"val": s2_r34_val["y_fusion_tta"], "test": s2_r34_test["y_fusion_tta"]},
        "s2_cnx_geom": {"val": s2_cnx_val["y_geom_tta"], "test": s2_cnx_test["y_geom_tta"]},
        "s2_cnx_fus": {"val": s2_cnx_val["y_fusion_tta"], "test": s2_cnx_test["y_fusion_tta"]},
    }
    table18_df, grand_out = evaluate_grand_cobb_benchmark(val_df, test_df, cobb_bundle)
    export_table(table18_df, tables_dir, "table18_week7_grand_cobb_benchmark", "Table 18: Grand Cross-Week Cobb Angle Regression Benchmark (Weeks 2 -> 7, Test N=748)", "Grand Cross-Week Cobb Regression Benchmark (Weeks 2 to 7)", "tab:week7_grand_benchmark")
    print("\n[BẢNG 18: ĐỐI CHUẨN TỔNG HỢP GÓC COBB TUẦN 2 -> TUẦN 7]", flush=True)
    print(table18_df.to_string(index=False), flush=True)

    # Bảng 19: Chẩn đoán 4 lớp Hình thái & C2-C6 Surrogate
    w_s2d = grand_out["weights_s2_dual"]
    val_y_c2c6 = w_s2d["resnet34_zoom_fpn"] * s2_r34_val["y_c2c6_tta"] + w_s2d["convnext_tiny_zoom_fpn"] * s2_cnx_val["y_c2c6_tta"]
    test_y_c2c6 = w_s2d["resnet34_zoom_fpn"] * s2_r34_test["y_c2c6_tta"] + w_s2d["convnext_tiny_zoom_fpn"] * s2_cnx_test["y_c2c6_tta"]

    cls_df, c26_df, probs_cobb_test, val_curv_probs, test_curv_probs, morph_meta = evaluate_morphology_and_c2c6(
        train_df, val_df, test_df,
        s2_r34_val["curv_probs_tta"], s2_cnx_val["curv_probs_tta"],
        s2_r34_test["curv_probs_tta"], s2_cnx_test["curv_probs_tta"],
        val_cas_coords, test_cas_coords,
        val_y_c2c6, test_y_c2c6,
        grand_out["cascade_cal_val"], grand_out["cascade_cal_test"],
        test_c7_vis,
    )
    export_table(cls_df, tables_dir, "table19_week7_morphology_and_c2c6", "Table 19A: Automated 4-Class Cervical Spine Curvature Diagnosis (Test N=748)", "Automated 4-Class Curvature Diagnosis on Independent Test Set", "tab:week7_morphology")
    export_table(c26_df, tables_dir, "table19b_week7_c2c6_surrogate", "Table 19B: Clinical C2-C6 to C2-C7 Surrogate Validation Under C7 Shoulder Occlusion (Test N=748)", "C2-C6 Surrogate Evaluation Under C7 Occlusion", "tab:week7_c2c6")
    print("\n[BẢNG 19A: CHẨN ĐOÁN 4 LỚP HÌNH THÁI CỘT SỐNG CỔ]", flush=True)
    print(cls_df.to_string(index=False), flush=True)
    print("\n[BẢNG 19B: THẨM ĐỊNH GÓC THAY THẾ C2-C6 -> C2-C7]", flush=True)
    print(c26_df.to_string(index=False), flush=True)

    # Bảng 20: CQR-Mondrian Split-Conformal & Gen-2 Referral
    val_5_mat = np.column_stack([hol_w4_val, s1_r34_val["y_fusion_tta"], s1_cnx_val["y_fusion_tta"], s2_r34_val["y_fusion_tta"], s2_cnx_val["y_fusion_tta"]])
    test_5_mat = np.column_stack([hol_w4_test, s1_r34_test["y_fusion_tta"], s1_cnx_test["y_fusion_tta"], s2_r34_test["y_fusion_tta"], s2_cnx_test["y_fusion_tta"]])

    val_shift = np.linalg.norm(val_s2_dual_coords - s1_val_dual_coords, axis=-1).mean(axis=1)
    test_shift = np.linalg.norm(test_s2_dual_coords - s1_test_dual_coords, axis=-1).mean(axis=1)
    val_sp = 0.5 * (s2_r34_val["kp_spread_384_px"][:, :4].mean(axis=1) + s2_cnx_val["kp_spread_384_px"][:, :4].mean(axis=1))
    test_sp = 0.5 * (s2_r34_test["kp_spread_384_px"][:, :4].mean(axis=1) + s2_cnx_test["kp_spread_384_px"][:, :4].mean(axis=1))

    p_def_val = val_curv_probs[:, 2] + val_curv_probs[:, 3]
    p_def_test = test_curv_probs[:, 2] + test_curv_probs[:, 3]
    paradox_val = (val_curv_probs[:, 3] * np.maximum(0.0, grand_out["cascade_cal_val"]) / 15.0) + np.abs(val_y_c2c6 - grand_out["cascade_cal_val"]) / 10.0
    paradox_test = (test_curv_probs[:, 3] * np.maximum(0.0, grand_out["cascade_cal_test"]) / 15.0) + np.abs(test_y_c2c6 - grand_out["cascade_cal_test"]) / 10.0

    val_cqr_feats = np.column_stack([np.ones(len(val_df)), np.std(val_5_mat, axis=1), val_shift, val_sp, p_def_val, paradox_val])
    test_cqr_feats = np.column_stack([np.ones(len(test_df)), np.std(test_5_mat, axis=1), test_shift, test_sp, p_def_test, paradox_test])

    conf20_df, triage20_df, conf20_intervals, conf20_meta = evaluate_mondrian_conformal_and_triage(
        val_df, test_df,
        grand_out["cascade_cal_val"], grand_out["cascade_cal_test"],
        val_curv_probs, test_curv_probs,
        val_cqr_feats, test_cqr_feats,
        test_c7_vis,
    )
    export_table(conf20_df, tables_dir, "table20_week7_mondrian_conformal_and_triage", "Table 20A: CQR-Mondrian Regime-Conditional Split-Conformal Intervals (Test N=748)", "CQR-Mondrian Split-Conformal Coverage and Width on Test Set", "tab:week7_mondrian")
    export_table(triage20_df, tables_dir, "table20b_week7_gen2_triage", "Table 20B: Gen-2 Cascade Selective Referral Protocol (0% -> 25%, Test N=748)", "Gen-2 Cascade Selective Referral Curve on Test Set", "tab:week7_gen2_triage")
    print("\n[BẢNG 20A: CQR-MONDRIAN SPLIT-CONFORMAL (90% & 95%)]", flush=True)
    print(conf20_df.to_string(index=False), flush=True)
    print("\n[BẢNG 20B: SÀNG LỌC CHUYỂN TUYẾN THẾ HỆ 2 (0% -> 25%)]", flush=True)
    print(triage20_df.to_string(index=False), flush=True)

    t_b4 = time.time() - t_s4
    print(f"[{datetime.now().strftime('%H:%M:%S')}] -> Hoàn tất Bước 4 trong {t_b4:.2f}s", flush=True)

    # =========================================================================
    # BƯỚC 5: XUẤT HÌNH 21–24 (DPI 300), CACHE ĐỒ THỊ & NHẬT KÝ TUẦN 7
    # =========================================================================
    t_s5 = time.time()
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] [BƯỚC 5/5] XUẤT BIỂU ĐỒ HÌNH 21–24 (DPI 300) & LƯU TỔNG HỢP TUẦN 7...", flush=True)

    y_test = test_df["cobb_angle"].values.astype(np.float64)
    y_w7 = grand_out["cascade_cal_test"]
    abs_err_w7 = np.abs(y_w7 - y_test)
    mre_s1_arr = np.linalg.norm(s1_test_dual_coords - test_gt_coords, axis=-1).mean(axis=1)
    mre_s2_arr = np.linalg.norm(test_cas_coords - test_gt_coords, axis=-1).mean(axis=1)
    pred_curv_names = [CURVATURE_CLASSES[int(c)] for c in np.argmax(test_curv_probs, axis=1)]
    pid_to_i = {str(p): idx for idx, p in enumerate(test_pids)}

    fig21_items = []
    chosen_specs = []
    for cur, med_t in [("Lordosis", 19.5), ("Straight", 2.5), ("S-shaped", 9.8), ("Kyphosis", -8.5)]:
        idxs = np.where((test_df["curvature_type"].values == cur) & (abs_err_w7 <= 1.2))[0]
        if len(idxs) == 0:
            idxs = np.where(test_df["curvature_type"].values == cur)[0]
        bi = int(idxs[int(np.argmin(np.abs(y_test[idxs] - med_t) + 0.5 * abs_err_w7[idxs]))])
        chosen_specs.append((bi, False, f"Rep {cur}: {test_pids[bi]}"))

    for pid in ["P_0562", "P_3833", "P_2483", "P_3447"]:
        bi = pid_to_i[pid]
        chosen_specs.append((bi, True, f"Hard Case: {pid} ({test_df['curvature_type'].iloc[bi]})"))

    for i_idx, is_out, ttl in chosen_specs:
        pid = str(test_pids[i_idx])
        fn = str(test_df["image_file"].iloc[i_idx])
        rbox = roi_meta_map[pid]["roi_box"]
        gt_r = (test_gt_coords[i_idx] - rbox[:2]) * (384.0 / float(rbox[2]))
        s1_r = (s1_test_dual_coords[i_idx] - rbox[:2]) * (384.0 / float(rbox[2]))
        s2_r = (test_cas_coords[i_idx] - rbox[:2]) * (384.0 / float(rbox[2]))
        fig21_items.append({
            "patient_id": pid,
            "title": ttl,
            "is_outlier": is_out,
            "roi_gray": cv2.imread(os.path.join(roi_cache_dir, fn), cv2.IMREAD_GRAYSCALE),
            "full_gray": cv2.imread(os.path.join(cache_384_dir, fn), cv2.IMREAD_GRAYSCALE),
            "roi_box": rbox,
            "gt_coords_roi": gt_r,
            "s1_coords_roi": s1_r,
            "s2_coords_roi": s2_r,
            "y_true": float(y_test[i_idx]),
            "y_w7": float(y_w7[i_idx]),
            "err_w7": float(abs_err_w7[i_idx]),
            "mre_s1": float(mre_s1_arr[i_idx]),
            "mre_s2": float(mre_s2_arr[i_idx]),
            "pred_curv": pred_curv_names[i_idx],
        })

    table16_w6_df = pd.read_csv(os.path.join(tables_dir, "table16_week6_conformal_intervals.csv"))
    triage_w5_df = pd.read_csv(os.path.join(tables_dir, "table11_week5_uncertainty_referral.csv"))
    y_curv_test_idx = np.array([CURV_TO_IDX[str(c)] for c in test_df["curvature_type"]], dtype=np.int64)
    cm_arr = np.array(morph_meta["confusion_matrix"], dtype=np.int64)

    plot_coarse_to_fine_zoom_comparison(fig21_items, figures_dir)
    plot_grand_progression_and_landmarks(table17_df, table18_df, c26_df, figures_dir)
    plot_morphology_confusion_and_roc(y_curv_test_idx, test_curv_probs, cm_arr, cls_df, figures_dir)
    plot_mondrian_conformal_and_triage(table16_w6_df, conf20_df, triage_w5_df, triage20_df, figures_dir)

    # Đối chiếu Top 10 ca ngoại lai Tuần 5 -> Tuần 7
    out_pids = ["P_0562", "P_3833", "P_3113", "P_2708", "P_2483", "P_3447", "P_2514", "P_3321", "P_1261", "P_4529"]
    rescue_w7 = []
    for p in out_pids:
        ii = pid_to_i[p]
        e4 = abs(float(hol_w4_test[ii]) - float(y_test[ii]))
        e6 = abs(float(w6_test_df["y_hybrid_pb_cal"].iloc[ii]) - float(y_test[ii]))
        e7 = float(abs_err_w7[ii])
        rescue_w7.append({
            "patient_id": p,
            "gt": round(float(y_test[ii]), 2),
            "err_w4": round(e4, 2),
            "err_w6": round(e6, 2),
            "err_w7": round(e7, 2),
            "delta_w7_vs_w4": round(e7 - e4, 2),
            "mre_s1_px": round(float(mre_s1_arr[ii]), 2),
            "mre_s2_px": round(float(mre_s2_arr[ii]), 2),
        })

    out_df = pd.DataFrame({
        "patient_id": test_pids,
        "image_file": test_df["image_file"].values,
        "curvature_gt": test_df["curvature_type"].values,
        "curvature_pred": pred_curv_names,
        "prob_lordosis": np.round(test_curv_probs[:, 0], 4),
        "prob_straight": np.round(test_curv_probs[:, 1], 4),
        "prob_sshaped": np.round(test_curv_probs[:, 2], 4),
        "prob_kyphosis": np.round(test_curv_probs[:, 3], 4),
        "y_true": np.round(y_test, 4),
        "y_w7_stage2_dual": np.round(grand_out["s2_dual_test"], 4),
        "y_w7_cascade_raw": np.round(grand_out["cascade_test"], 4),
        "y_w7_cascade_pb_cal": np.round(y_w7, 4),
        "y_w7_c2c6": np.round(test_y_c2c6, 4),
        "abs_err_w7": np.round(abs_err_w7, 4),
        "mre_s1_384_px": np.round(mre_s1_arr, 4),
        "mre_cascade_384_px": np.round(mre_s2_arr, 4),
        "pi95_mondrian_low": np.round(conf20_intervals["mon_95_low"], 4),
        "pi95_mondrian_high": np.round(conf20_intervals["mon_95_high"], 4),
        "pi95_mondrian_width": np.round(2.0 * conf20_intervals["mon_95_hw"], 4),
        "pi95_mondrian_covered": conf20_intervals["mon_95_cov"].astype(int),
    })
    out_csv = os.path.join(log_dir, "test_preds_week7_cascade_full.csv")
    out_df.to_csv(out_csv, index=False)

    np.savez_compressed(
        os.path.join(log_dir, "week7_plot_cache.npz"),
        y_test=y_test,
        y_w7=y_w7,
        y_curv_test_idx=y_curv_test_idx,
        test_curv_probs=test_curv_probs,
        cm_arr=cm_arr,
        s1_test_dual_coords=s1_test_dual_coords,
        test_cas_coords=test_cas_coords,
        test_gt_coords=test_gt_coords,
    )

    t_b5 = time.time() - t_s5
    total_s = time.time() - t0
    end_dt = datetime.now()

    summary = {
        "start_time": start_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "end_time": end_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "total_time_s": round(total_s, 2),
        "step_timings_s": {
            "step1_stage1_roi_cache_ram": round(t_b1, 2),
            "step2_train_zoom_models": round(t_b2, 2),
            "step3_tta3_inference": round(t_b3, 2),
            "step4_tables_conformal": round(t_b4, 2),
            "step5_plots_export": round(t_b5, 2),
        },
        "model_train_metrics": {
            "resnet34_zoom_fpn": m_s2_r34,
            "convnext_tiny_zoom_fpn": m_s2_cnx,
        },
        "landmark_meta": lm_meta_w7,
        "cascade_meta": {
            "weights_s2_dual": grand_out["weights_s2_dual"],
            "weights_cascade": grand_out["weights_cascade"],
            "pb_val_fit": grand_out["pb_val_fit"],
            "pb_test_cal": grand_out["pb_test_cal"],
        },
        "morphology_meta": morph_meta,
        "conformal_meta": conf20_meta,
        "top10_outlier_rescue": rescue_w7,
    }
    sum_path = os.path.join(log_dir, "week7_summary.json")
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[OK] Đã xuất dự đoán Test Tuần 7: {out_csv}", flush=True)
    print(f"[OK] Đã lưu tổng hợp Tuần 7: {sum_path}", flush=True)
    print("\n" + "=" * 88, flush=True)
    print(f"[{end_dt.strftime('%Y-%m-%d %H:%M:%S')}] [HOÀN THÀNH] TOÀN BỘ KẾ HOẠCH TUẦN 7!", flush=True)
    print(f"  - Thời gian thực: {format_duration(total_s)} ({total_s:.2f} giây)", flush=True)
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()
