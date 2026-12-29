"""
================================================================================
KỊCH BẢN ĐIỀU PHỐI TRIỂN KHAI TUẦN 8 (WEEK 8 CAPSTONE ORCHESTRATOR)
1. Trích xuất / nạp xác định đặc trưng Stage-2 (Train 448->384 center-crop N=3.471
   + Val N=743 / Test N=748 TTA-3).
2. Bảng 21: Tổ hợp Đa luồng Thần kinh - Cơ sinh học (Neuro-Biomechanical Meta-Stacking)
   chẩn đoán 4 lớp hình thái cột sống cổ (Zero Test Leakage).
3. Bảng 22: Kiểm thử Chịu lỗi Lâm sàng (10 điều kiện nhiễu ảnh X-quang trên Test N=748).
4. Bảng 23 & Bảng 24: Chứng nhận Thống kê Y sinh Toàn diện (Bootstrap B=2.000, Wilcoxon,
   McNemar) & Kiểm định Công bằng 15 Phân nhóm Lâm sàng/Nhân khẩu học.
5. Xuất Hình 25–28 (DPI 300), week8_summary.json & test_preds_week8_final_master.csv.
================================================================================
"""

import json
import os
import sys
import time
from datetime import datetime
import numpy as np
import pandas as pd
import torch

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except AttributeError:
        pass

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)
SRC_DIR = os.path.join(BASE_DIR, "src")
for p in (SCRIPT_DIR, SRC_DIR):
    if p not in sys.path:
        sys.path.append(p)

from dataset_week7 import CURVATURE_CLASSES, CURV_TO_IDX
from run_week7 import export_table
from stress_and_master_week8 import (
    evaluate_final_biostats_and_fairness,
    evaluate_morphology_meta_stacking,
    extract_stage2_train_val_test_bundle,
    run_clinical_stress_test,
)
from train_baseline import format_duration
from visualize_week8 import (
    plot_clinical_stress_test,
    plot_final_bland_altman_and_ced,
    plot_master_8week_synthesis,
    plot_morphology_stacking_and_inflection,
)


def main():
    t0 = time.time()
    start_dt = datetime.now()
    print("=" * 88, flush=True)
    print(f"[{start_dt.strftime('%Y-%m-%d %H:%M:%S')}] [BẮT ĐẦU] TUẦN 8 CAPSTONE: META-STACKING, STRESS-TEST & CHỨNG NHẬN Y SINH", flush=True)
    print("=" * 88, flush=True)

    log_dir = os.path.join(BASE_DIR, "outputs", "logs")
    tables_dir = os.path.join(BASE_DIR, "outputs", "tables")
    figures_dir = os.path.join(BASE_DIR, "outputs", "figures")
    for d in [log_dir, tables_dir, figures_dir]:
        os.makedirs(d, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[DEVICE] {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)

    # =========================================================================
    # BƯỚC 1: NẠP / TRÍCH XUẤT BUNDLE STAGE-2 (TRAIN + VAL + TEST)
    # =========================================================================
    t_s1 = time.time()
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] [BƯỚC 1/5] NẠP / TRÍCH XUẤT ĐẶC TRƯNG STAGE-2 (TRAIN 3.471 + VAL 743 + TEST 748)...", flush=True)
    bundle = extract_stage2_train_val_test_bundle(BASE_DIR, device)
    t_b1 = time.time() - t_s1
    print(f"[{datetime.now().strftime('%H:%M:%S')}] -> Hoàn tất Bước 1 trong {t_b1:.2f}s", flush=True)

    # =========================================================================
    # BƯỚC 2: BẢNG 21 - NEURO-BIOMECHANICAL MORPHOLOGY META-STACKING (4 LỚP)
    # =========================================================================
    t_s2 = time.time()
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] [BƯỚC 2/5] TỔ HỢP ĐA LUỒNG 4 LỚP HÌNH THÁI (ZERO TEST LEAKAGE)...", flush=True)
    t21_df, p_cal_test, pred_curv_idx, test_aux, morph_meta = evaluate_morphology_meta_stacking(bundle)
    export_table(
        t21_df, tables_dir, "table21_week8_morphology_stacking",
        "Table 21: Neuro-Biomechanical Meta-Stacking for 4-Class Cervical Morphology (Test N=748)",
        "Neuro-Biomechanical Meta-Stacking for 4-Class Morphology on Test Set", "tab:week8_morphology",
    )
    print("\n[BẢNG 21: CHẨN ĐOÁN 4 LỚP HÌNH THÁI THẦN KINH - CƠ SINH HỌC]", flush=True)
    print(t21_df.to_string(index=False), flush=True)
    t_b2 = time.time() - t_s2
    print(f"[{datetime.now().strftime('%H:%M:%S')}] -> Hoàn tất Bước 2 trong {t_b2:.2f}s", flush=True)

    # =========================================================================
    # BƯỚC 3: BẢNG 22 - KIỂM THỬ CHỊU LỖI LÂM SÀNG (10 ĐIỀU KIỆN TEST N=748)
    # =========================================================================
    t_s3 = time.time()
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] [BƯỚC 3/5] KIỂM THỬ CHỊU LỖI LÂM SÀNG (10 ĐIỀU KIỆN X-QUANG TRÊN TEST N=748)...", flush=True)
    with open(os.path.join(log_dir, "week7_summary.json"), "r", encoding="utf-8") as f:
        w7_sum = json.load(f)
    w_cas = w7_sum["cascade_meta"]["weights_cascade"]

    t22_df, rot_curve, sample_visuals = run_clinical_stress_test(BASE_DIR, bundle, device, w_cas)
    export_table(
        t22_df, tables_dir, "table22_week8_clinical_stress_test",
        "Table 22: End-to-End Clinical Acquisition & RoI Stress-Test (Test N=748, Single-Pass 0°)",
        "Clinical Radiograph Perturbation Stress-Test on Independent Test Set", "tab:week8_stress_test",
    )
    print("\n[BẢNG 22: KIỂM THỬ CHỊU LỖI LÂM SÀNG 10 ĐIỀU KIỆN]", flush=True)
    print(t22_df.to_string(index=False), flush=True)
    t_b3 = time.time() - t_s3
    print(f"[{datetime.now().strftime('%H:%M:%S')}] -> Hoàn tất Bước 3 trong {t_b3:.2f}s", flush=True)

    # =========================================================================
    # BƯỚC 4: BẢNG 23 & BẢNG 24 - CHỨNG NHẬN Y SINH & CÔNG BẰNG 15 PHÂN NHÓM
    # =========================================================================
    t_s4 = time.time()
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] [BƯỚC 4/5] CHỨNG NHẬN THỐNG KÊ Y SINH (B=2.000) & KIỂM ĐỊNH 15 PHÂN NHÓM...", flush=True)
    t23_df, t24_df, bio_meta = evaluate_final_biostats_and_fairness(BASE_DIR, bundle, pred_curv_idx)
    export_table(
        t23_df, tables_dir, "table23_week8_final_biostats_ci",
        "Table 23: Definitive Biostatistical Certification & Paired Significance Tests Across Weeks 2 -> 8 (Test N=748, B=2,000 Bootstrap)",
        "Definitive Biostatistical Reliability Certification Across Weeks 2 to 8", "tab:week8_biostats_ci",
    )
    export_table(
        t24_df, tables_dir, "table24_week8_subgroup_fairness",
        "Table 24: 15-Subgroup Clinical Fairness & Demographic Invariance Audit (W8 Final Cascade vs W4 Holistic, Test N=748)",
        "Subgroup Clinical Fairness and Demographic Invariance Audit on Test Set", "tab:week8_fairness",
    )
    print("\n[BẢNG 23: CHỨNG NHẬN THỐNG KÊ Y SINH TUẦN 2 -> TUẦN 8]", flush=True)
    print(t23_df.to_string(index=False), flush=True)
    print("\n[BẢNG 24: KIỂM ĐỊNH CÔNG BẰNG 15 PHÂN NHÓM LÂM SÀNG & NHÂN KHẨU HỌC]", flush=True)
    print(t24_df.to_string(index=False), flush=True)
    t_b4 = time.time() - t_s4
    print(f"[{datetime.now().strftime('%H:%M:%S')}] -> Hoàn tất Bước 4 trong {t_b4:.2f}s", flush=True)

    # =========================================================================
    # BƯỚC 5: TRỰC QUAN HÓA HÌNH 25–28 (300 DPI) & XUẤT FILE TỔNG KẾT
    # =========================================================================
    t_s5 = time.time()
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] [BƯỚC 5/5] VẼ HÌNH 25–28 (DPI 300) & LƯU TỔNG KẾT TUẦN 8...", flush=True)

    test_df = bundle["test_df"]
    test_pids = test_df["patient_id"].astype(str).values
    y_test_idx = np.array([CURV_TO_IDX[str(c)] for c in test_df["curvature_type"]], dtype=np.int64)
    cm_final = np.array(morph_meta["confusion_matrix_final"], dtype=np.int64)

    # Tải dữ liệu CSV đối chứng chính xác cho Hình 27 & Hình 28
    w7_full_df = pd.read_csv(os.path.join(log_dir, "test_preds_week7_cascade_full.csv")).set_index("patient_id").loc[test_pids]
    # Lọc 85% ca giữ lại (loại 15% ca có Mondrian width lớn nhất - 112 ca) cho đường cong CED Hình 27C
    widths = w7_full_df["pi95_mondrian_width"].values
    n_ref15 = int(round(0.15 * len(widths)))
    keep_idx = np.argsort(widths)[: len(widths) - n_ref15]
    preds_dict = bio_meta["preds_dict"]
    preds_dict["y_test_idx"] = y_test_idx
    preds_dict["retained85_errs"] = np.abs(preds_dict["w8_cas"][keep_idx] - preds_dict["y_true"][keep_idx])

    t13_df = pd.read_csv(os.path.join(tables_dir, "table13_week6_landmark_localization.csv"))
    t16_df = pd.read_csv(os.path.join(tables_dir, "table16_week6_conformal_intervals.csv"))
    t17_df = pd.read_csv(os.path.join(tables_dir, "table17_week7_cascade_landmarks.csv"))
    t19_df = pd.read_csv(os.path.join(tables_dir, "table19_week7_morphology_and_c2c6.csv"))
    t20_df = pd.read_csv(os.path.join(tables_dir, "table20_week7_mondrian_conformal_and_triage.csv"))
    t20b_df = pd.read_csv(os.path.join(tables_dir, "table20b_week7_gen2_triage.csv"))

    s1_sdr2 = float(t13_df.loc[(t13_df["Model"].str.contains("Dual-AnatFPN")) & (t13_df["Anatomical Subset"].str.contains("Overall")), "SDR ≤2px (%)"].iloc[0])
    cas_sdr2 = float(t17_df.loc[(t17_df["Model"].str.contains("Cascade")) & (t17_df["Anatomical Region"] == "All 23 Landmarks"), "SDR ≤2px (%)"].iloc[0])
    cobb_rule_acc = float(t19_df.loc[t19_df["Task / Method"].str.contains("Cobb-Only"), "Accuracy (%)"].iloc[0])
    w8_morph_acc = float(t21_df.iloc[-1]["Test Acc (%)"])
    w6_kyp_cov = float(t16_df.loc[(t16_df["Nominal Level"] == "95%") & (t16_df["Method"].str.contains("Adaptive")) & (t16_df["Subgroup"] == "Kyphosis"), "Empirical Coverage (%)"].iloc[0])
    w8_kyp_cov = float(t20_df.loc[(t20_df["Nominal Level"] == "95%") & (t20_df["Method"].str.contains("Mondrian")) & (t20_df["Subgroup"] == "Kyphosis"), "Empirical Coverage (%)"].iloc[0])

    def _row_rates(row_idx: int):
        r = t23_df.iloc[row_idx]
        w5 = float(str(r["≤5° (%) [95% CI]"]).split(" ")[0])
        w3 = float(r["≤3° (%)"])
        w2 = float(str(r["≤2° (%) [95% CI]"]).split(" ")[0])
        return w5, w3, w2

    r_w2 = _row_rates(1)
    r_w4 = _row_rates(3)
    r_w6 = _row_rates(5)
    r_w8 = _row_rates(7)

    scorecard = {
        "w2_r34": [r_w2[0], r_w2[1], r_w2[2], 0.0, cobb_rule_acc, 0.0],
        "w4_hol": [r_w4[0], r_w4[1], r_w4[2], 0.0, cobb_rule_acc, 0.0],
        "w6_hyb": [r_w6[0], r_w6[1], r_w6[2], s1_sdr2, cobb_rule_acc, w6_kyp_cov],
        "w8_final": [r_w8[0], r_w8[1], r_w8[2], cas_sdr2, w8_morph_acc, w8_kyp_cov],
    }

    plot_morphology_stacking_and_inflection(y_test_idx, cm_final, t21_df, test_aux, figures_dir)
    plot_clinical_stress_test(t22_df, rot_curve, sample_visuals, figures_dir)
    plot_final_bland_altman_and_ced(preds_dict, bio_meta["final_cascade_raw"], figures_dir)
    plot_master_8week_synthesis(t23_df, t24_df, t20b_df, scorecard, figures_dir)

    # Lưu bảng dự đoán Master Test Tuần 8
    pred_curv_names = [CURVATURE_CLASSES[int(i)] for i in pred_curv_idx]
    out_master_df = pd.DataFrame({
        "patient_id": test_pids,
        "image_file": test_df["image_file"].values,
        "curvature_gt": test_df["curvature_type"].values,
        "curvature_pred_w8": pred_curv_names,
        "prob_lordosis_w8": np.round(p_cal_test[:, 0], 4),
        "prob_straight_w8": np.round(p_cal_test[:, 1], 4),
        "prob_sshaped_w8": np.round(p_cal_test[:, 2], 4),
        "prob_kyphosis_w8": np.round(p_cal_test[:, 3], 4),
        "y_true": np.round(preds_dict["y_true"], 4),
        "y_w8_cascade": np.round(preds_dict["w8_cas"], 4),
        "y_w8_cascade_pb_cal": np.round(preds_dict["w8_cal"], 4),
        "abs_err_w8": np.round(np.abs(preds_dict["w8_cas"] - preds_dict["y_true"]), 4),
        "pi95_mondrian_low": w7_full_df["pi95_mondrian_low"].values,
        "pi95_mondrian_high": w7_full_df["pi95_mondrian_high"].values,
        "pi95_mondrian_covered": w7_full_df["pi95_mondrian_covered"].values,
    })
    out_master_csv = os.path.join(log_dir, "test_preds_week8_final_master.csv")
    out_master_df.to_csv(out_master_csv, index=False)

    # Lưu Plot Cache phục vụ tinh chỉnh đồ thị nhanh nếu cần
    np.savez_compressed(
        os.path.join(log_dir, "week8_plot_cache.npz"),
        y_test_idx=y_test_idx,
        cm_final=cm_final,
        y_true=preds_dict["y_true"],
        w2_r18_mse=preds_dict["w2_r18_mse"],
        w2_r34=preds_dict["w2_r34"],
        w4_hol=preds_dict["w4_hol"],
        w6_hyb=preds_dict["w6_hyb"],
        w8_cas=preds_dict["w8_cas"],
        pred_curv_idx=pred_curv_idx,
        retained85_errs=preds_dict["retained85_errs"],
        upper_arch=test_aux["upper_arch"],
        lower_arch=test_aux["lower_arch"],
    )

    t_b5 = time.time() - t_s5
    total_s = time.time() - t0
    end_dt = datetime.now()

    summary = {
        "start_time": start_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "end_time": end_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "total_time_s": round(total_s, 2),
        "step_timings_s": {
            "step1_bundle_cache": round(t_b1, 2),
            "step2_morphology_meta_stacking": round(t_b2, 2),
            "step3_clinical_stress_test": round(t_b3, 2),
            "step4_biostats_and_fairness": round(t_b4, 2),
            "step5_plots_and_export": round(t_b5, 2),
        },
        "train_stage2_dual_mre_384_px": round(float(bundle["train"]["train_dual_mre_384"][0]), 4),
        "morphology_meta": morph_meta,
        "rotational_equivariance_curve": rot_curve,
        "stress_summary": {
            "clean_cascade_mae": float(t22_df.iloc[0]["Cascade MAE (°)"]),
            "clean_holistic_mae": float(t22_df.iloc[0]["Holistic MAE (°)"]),
            "avg_all10_cascade_mae": round(float(t22_df["Cascade MAE (°)"].mean()), 4),
            "avg_all10_holistic_mae": round(float(t22_df["Holistic MAE (°)"].mean()), 4),
            "avg_all10_cascade_w5": round(float(t22_df["Cascade ≤5° (%)"].mean()), 2),
            "avg_all10_holistic_w5": round(float(t22_df["Holistic ≤5° (%)"].mean()), 2),
        },
        "final_biostats": bio_meta["final_cascade_raw"],
        "final_biostats_pb_cal": bio_meta["final_cascade_pb_cal"],
        "subgroup_hypothesis_tests": bio_meta["subgroup_hypothesis_tests"],
        "scorecard": scorecard,
    }
    sum_path = os.path.join(log_dir, "week8_summary.json")
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[OK] Đã xuất Master Test Predictions: {out_master_csv}", flush=True)
    print(f"[OK] Đã lưu Week 8 Summary JSON: {sum_path}", flush=True)
    print("\n" + "=" * 88, flush=True)
    print(f"[{end_dt.strftime('%Y-%m-%d %H:%M:%S')}] [HOÀN THÀNH] TOÀN BỘ KẾ HOẠCH TUẦN 8 CAPSTONE!", flush=True)
    print(f"  - Thời gian thực: {format_duration(total_s)} ({total_s:.2f} giây)", flush=True)
    print("=" * 88, flush=True)


if __name__ == "__main__":
    main()
