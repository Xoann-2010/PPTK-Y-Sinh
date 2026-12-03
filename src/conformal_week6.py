"""
Module Đánh giá Giải phẫu Mốc xương (Bảng 13), Tổ hợp Liên mô thức & Giải cứu Ngoại lai (Bảng 14–15),
và Khoảng Dự đoán Split-Conformal Không phụ thuộc Phân phối (Bảng 16) cho Tuần 6.
- Mọi tham số tổ hợp (SLSQP), hiệu chỉnh Passing-Bablok, hàm độ khó NNLS và ngưỡng Conformal
  đều được khớp chặt chẽ trên tập Validation (N = 743), đánh giá mù trên tập Test độc lập (N = 748).
"""

import math
import numpy as np
import pandas as pd
from scipy.optimize import minimize, nnls

from biostats_week4 import compute_bland_altman, compute_icc_anova, compute_passing_bablok
from metrics import compute_regression_metrics


def _endplate_angles_np(coords: np.ndarray, idx_l: int, idx_r: int) -> np.ndarray:
    dx = coords[:, idx_r, 0] - coords[:, idx_l, 0]
    dy = coords[:, idx_r, 1] - coords[:, idx_l, 1]
    return np.degrees(np.arctan2(dy, dx))


def _landmark_subset_stats(dists: np.ndarray, idx_list: list) -> dict:
    sub = dists[:, idx_list].reshape(-1)
    return {
        "mre": round(float(np.mean(sub)), 3),
        "medre": round(float(np.median(sub)), 3),
        "sdr2": round(float(np.mean(sub <= 2.0) * 100.0), 2),
        "sdr4": round(float(np.mean(sub <= 4.0) * 100.0), 2),
        "sdr6": round(float(np.mean(sub <= 6.0) * 100.0), 2),
    }


def evaluate_landmark_localization(
    val_gt_coords: np.ndarray,
    val_r34_coords: np.ndarray,
    val_cnx_coords: np.ndarray,
    test_gt_coords: np.ndarray,
    test_r34_coords: np.ndarray,
    test_cnx_coords: np.ndarray,
    test_c7_vis: np.ndarray,
) -> tuple:
    """
    Khớp trọng số hợp nhất tọa độ Dual-AnatFPN trên Validation theo MRE,
    sau đó xuất Bảng 13 đánh giá định vị 23 mốc xương C2-C7 trên Test (N=748).
    """
    best_w_cnx = 0.5
    best_val_mre = float("inf")
    for w_c in np.linspace(0.0, 1.0, 21):
        blend_v = w_c * val_cnx_coords + (1.0 - w_c) * val_r34_coords
        mre_v = float(np.linalg.norm(blend_v - val_gt_coords, axis=-1).mean())
        if mre_v < best_val_mre:
            best_val_mre = mre_v
            best_w_cnx = float(w_c)

    dual_val_coords = best_w_cnx * val_cnx_coords + (1.0 - best_w_cnx) * val_r34_coords
    dual_test_coords = best_w_cnx * test_cnx_coords + (1.0 - best_w_cnx) * test_r34_coords

    gt_a2 = _endplate_angles_np(test_gt_coords, 0, 1)
    gt_a7 = _endplate_angles_np(test_gt_coords, 2, 3)

    med_c7_vis = float(np.median(test_c7_vis))
    low_vis_mask = test_c7_vis < med_c7_vis
    high_vis_mask = ~low_vis_mask

    regions = [
        ("All 23 Landmarks (Overall)", list(range(23)), np.ones(len(test_gt_coords), dtype=bool)),
        ("C2 Region (0,1,4)", [0, 1, 4], np.ones(len(test_gt_coords), dtype=bool)),
        ("C3-C5 Mid-Cervical (5..16)", list(range(5, 17)), np.ones(len(test_gt_coords), dtype=bool)),
        ("C6 Region (17..20)", [17, 18, 19, 20], np.ones(len(test_gt_coords), dtype=bool)),
        ("C7 Region (2,3,21,22)", [2, 3, 21, 22], np.ones(len(test_gt_coords), dtype=bool)),
        ("C7 Endplate | High C7 Vis", [2, 3], high_vis_mask),
        ("C7 Endplate | Low C7 Vis (Occluded)", [2, 3], low_vis_mask),
    ]

    models_cfg = [
        ("ResNet-34-AnatFPN", test_r34_coords),
        ("ConvNeXt-Tiny-AnatFPN", test_cnx_coords),
        (f"Dual-AnatFPN (w_cnx={best_w_cnx:.2f})", dual_test_coords),
    ]

    rows = []
    for m_name, pred_c in models_cfg:
        dists = np.linalg.norm(pred_c - test_gt_coords, axis=-1)  # (N, 23)
        pr_a2 = _endplate_angles_np(pred_c, 0, 1)
        pr_a7 = _endplate_angles_np(pred_c, 2, 3)

        for reg_name, idxs, mask in regions:
            st = _landmark_subset_stats(dists[mask], idxs)
            c2_mae = round(float(np.mean(np.abs(pr_a2[mask] - gt_a2[mask]))), 3)
            c7_mae = round(float(np.mean(np.abs(pr_a7[mask] - gt_a7[mask]))), 3)
            rows.append({
                "Model": m_name,
                "Anatomical Subset": reg_name,
                "N Images": int(mask.sum()),
                "MRE (px)": st["mre"],
                "MedRE (px)": st["medre"],
                "SDR ≤2px (%)": st["sdr2"],
                "SDR ≤4px (%)": st["sdr4"],
                "SDR ≤6px (%)": st["sdr6"],
                "C2 Tilt MAE (°)": c2_mae,
                "C7 Tilt MAE (°)": c7_mae,
            })

    table13_df = pd.DataFrame(rows)

    dual_dists = np.linalg.norm(dual_test_coords - test_gt_coords, axis=-1)
    per_img_lm = pd.DataFrame({
        "dual_mre_px": np.round(dual_dists.mean(axis=1), 4),
        "dual_c2_err_px": np.round(dual_dists[:, [0, 1]].mean(axis=1), 4),
        "dual_c7_err_px": np.round(dual_dists[:, [2, 3]].mean(axis=1), 4),
        "r34_mre_px": np.round(np.linalg.norm(test_r34_coords - test_gt_coords, axis=-1).mean(axis=1), 4),
        "cnx_mre_px": np.round(np.linalg.norm(test_cnx_coords - test_gt_coords, axis=-1).mean(axis=1), 4),
    })

    meta = {
        "dual_coord_weight_cnx": round(best_w_cnx, 4),
        "dual_val_mre_px": round(best_val_mre, 4),
        "median_c7_vis_threshold": round(med_c7_vis, 4),
    }
    return table13_df, dual_val_coords, dual_test_coords, per_img_lm, meta


def _optimize_convex_weights(y_true_val: np.ndarray, preds_list: list) -> np.ndarray:
    """Tối ưu trọng số lồi trên Validation bằng Huber-smoothed MAE với đa điểm khởi tạo."""
    mat = np.column_stack([np.asarray(p, dtype=np.float64) for p in preds_list])
    m = mat.shape[1]

    def obj(w):
        err = mat @ w - y_true_val
        abs_e = np.abs(err)
        delta = 0.25
        huber = np.where(abs_e <= delta, 0.5 * err ** 2 / delta, abs_e - 0.5 * delta)
        return float(np.mean(huber))

    cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    bounds = [(0.0, 1.0)] * m
    inits = [np.ones(m) / m]
    for i in range(m):
        e = np.zeros(m)
        e[i] = 1.0
        inits.append(0.7 * e + 0.3 / m)

    best_res = None
    for init in inits:
        res = minimize(obj, init, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 400, "ftol": 1e-9})
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    w = np.maximum(best_res.x, 0.0)
    w /= np.sum(w)
    return w


def _compute_benchmark_row(
    label: str,
    y_true_val: np.ndarray,
    y_pred_val: np.ndarray,
    y_true_test: np.ndarray,
    y_pred_test: np.ndarray,
    test_curv: np.ndarray,
) -> dict:
    val_m = compute_regression_metrics(y_true_val, y_pred_val) if y_pred_val is not None else {"mae": np.nan}
    t_m = compute_regression_metrics(y_true_test, y_pred_test)
    icc = compute_icc_anova(y_true_test, y_pred_test)
    ba = compute_bland_altman(y_true_test, y_pred_test)

    kyp_mask = test_curv == "Kyphosis"
    tail_mask = np.abs(y_true_test) >= 20.0
    kyp_mae = float(np.mean(np.abs(y_pred_test[kyp_mask] - y_true_test[kyp_mask])))
    tail_mae = float(np.mean(np.abs(y_pred_test[tail_mask] - y_true_test[tail_mask])))

    return {
        "Model / Paradigm": label,
        "Val MAE (°)": round(float(val_m["mae"]), 4) if y_pred_val is not None else np.nan,
        "Test MAE (°)": t_m["mae"],
        "RMSE (°)": t_m["rmse"],
        "MedAE (°)": t_m["medae"],
        "≤ 3° (%)": t_m["within_3deg_pct"],
        "≤ 5° (%)": t_m["within_5deg_pct"],
        "ICC(2,1)": icc["icc2_1"],
        "Kyphosis MAE (°)": round(kyp_mae, 4),
        "Tail |y|≥20° MAE (°)": round(tail_mae, 4),
        "Prop Bias Slope": round(float(ba["prop_slope"]), 5),
        "Prop Bias p": round(float(ba["prop_p"]), 4),
    }


def fit_and_evaluate_cross_paradigm_ensemble(
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    preds_bundle: dict,
) -> tuple:
    """
    Khớp Dual-AnatFPN, Cross-Paradigm Hybrid Ensemble và Passing-Bablok Calibration
    trên Validation (N=743), đánh giá trên Test (N=748), xuất Bảng 14.
    """
    y_val = val_df["cobb_angle"].values.astype(np.float64)
    y_test = test_df["cobb_angle"].values.astype(np.float64)
    test_curv = test_df["curvature_type"].values

    # 1. Dual-AnatFPN Ensemble (R34-AnatFPN TTA-3 + ConvNeXt-AnatFPN TTA-3)
    w_anat = _optimize_convex_weights(
        y_val,
        [preds_bundle["r34_anat_fus"]["val_tta"], preds_bundle["cnx_anat_fus"]["val_tta"]],
    )
    dual_anat_val = w_anat[0] * preds_bundle["r34_anat_fus"]["val_tta"] + w_anat[1] * preds_bundle["cnx_anat_fus"]["val_tta"]
    dual_anat_test = w_anat[0] * preds_bundle["r34_anat_fus"]["test_tta"] + w_anat[1] * preds_bundle["cnx_anat_fus"]["test_tta"]

    dual_geom_val = w_anat[0] * preds_bundle["r34_anat_geom"]["val_tta"] + w_anat[1] * preds_bundle["cnx_anat_geom"]["val_tta"]
    dual_geom_test = w_anat[0] * preds_bundle["r34_anat_geom"]["test_tta"] + w_anat[1] * preds_bundle["cnx_anat_geom"]["test_tta"]

    # 2. Cross-Paradigm Hybrid Ensemble (Holistic W3/W4 5-Arch TTA-3 + ConvNeXt-LDS TTA-3 + R34-AnatFPN TTA-3 + ConvNeXt-AnatFPN TTA-3)
    hyb_names = ["holistic_5arch", "cnx_lds", "r34_anat_fus", "cnx_anat_fus"]
    w_hyb = _optimize_convex_weights(y_val, [preds_bundle[k]["val_tta"] for k in hyb_names])

    hybrid_val = sum(w_hyb[i] * preds_bundle[k]["val_tta"] for i, k in enumerate(hyb_names))
    hybrid_test = sum(w_hyb[i] * preds_bundle[k]["test_tta"] for i, k in enumerate(hyb_names))

    # 3. Passing-Bablok Inverse Calibration khớp chặt chẽ trên Validation của Hybrid Ensemble
    pb_val = compute_passing_bablok(y_val, hybrid_val)
    pb_slope = float(pb_val["slope"])
    pb_int = float(pb_val["intercept"])
    hybrid_cal_val = (hybrid_val - pb_int) / pb_slope
    hybrid_cal_test = (hybrid_test - pb_int) / pb_slope

    pb_test = compute_passing_bablok(y_test, hybrid_test)
    pb_cal_test = compute_passing_bablok(y_test, hybrid_cal_test)

    benchmark_specs = [
        ("W2 Baseline: ResNet-34 (Smooth L1)", "r34_w2"),
        ("W4 Best Single: ConvNeXt-Tiny (TTA-3)", "cnx_w4"),
        ("W4 Holistic Ensemble (5-Arch + TTA-3)", "holistic_5arch"),
        ("W6 Paradigm I (LDS): ConvNeXt-Tiny-LDS (TTA-3)", "cnx_lds"),
        ("W6 Paradigm II (Geom): ResNet-34-AnatFPN (TTA-3)", "r34_anat_geom"),
        ("W6 Paradigm II (Fusion): ResNet-34-AnatFPN (TTA-3)", "r34_anat_fus"),
        ("W6 Paradigm II (Geom): ConvNeXt-Tiny-AnatFPN (TTA-3)", "cnx_anat_geom"),
        ("W6 Paradigm II (Fusion): ConvNeXt-Tiny-AnatFPN (TTA-3)", "cnx_anat_fus"),
    ]

    rows = []
    for disp_lbl, key in benchmark_specs:
        v_arr = preds_bundle[key]["val_tta"]
        t_arr = preds_bundle[key]["test_tta"]
        rows.append(_compute_benchmark_row(disp_lbl, y_val, v_arr, y_test, t_arr, test_curv))

    rows.append(_compute_benchmark_row("W6 Dual-AnatFPN Geom Ensemble (TTA-3)", y_val, dual_geom_val, y_test, dual_geom_test, test_curv))
    rows.append(_compute_benchmark_row("W6 Dual-AnatFPN Fusion Ensemble (TTA-3)", y_val, dual_anat_val, y_test, dual_anat_test, test_curv))
    rows.append(_compute_benchmark_row("W6 Cross-Paradigm Hybrid Ensemble (TTA-3)", y_val, hybrid_val, y_test, hybrid_test, test_curv))
    rows.append(_compute_benchmark_row("W6 Hybrid + Passing-Bablok Cal (Val-fitted)", y_val, hybrid_cal_val, y_test, hybrid_cal_test, test_curv))

    table14_df = pd.DataFrame(rows)

    outputs = {
        "dual_anat_val": dual_anat_val,
        "dual_anat_test": dual_anat_test,
        "dual_geom_val": dual_geom_val,
        "dual_geom_test": dual_geom_test,
        "hybrid_val": hybrid_val,
        "hybrid_test": hybrid_test,
        "hybrid_cal_val": hybrid_cal_val,
        "hybrid_cal_test": hybrid_cal_test,
        "weights_dual_anat": {
            "resnet34_anat_fpn": round(float(w_anat[0]), 4),
            "convnext_tiny_anat_fpn": round(float(w_anat[1]), 4),
        },
        "weights_hybrid": {
            "holistic_5arch_w3": round(float(w_hyb[0]), 4),
            "convnext_tiny_lds": round(float(w_hyb[1]), 4),
            "resnet34_anat_fpn": round(float(w_hyb[2]), 4),
            "convnext_tiny_anat_fpn": round(float(w_hyb[3]), 4),
        },
        "pb_val_fit": {"slope": round(pb_slope, 5), "intercept": round(pb_int, 5)},
        "pb_test_uncal": pb_test,
        "pb_test_cal": pb_cal_test,
    }
    return table14_df, outputs


def _winkler_score(y_true: np.ndarray, low: np.ndarray, high: np.ndarray, alpha: float) -> np.ndarray:
    width = high - low
    below = np.maximum(0.0, low - y_true)
    above = np.maximum(0.0, y_true - high)
    return width + (2.0 / alpha) * (below + above)


def evaluate_split_conformal(
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    y_val_pred: np.ndarray,
    y_test_pred: np.ndarray,
    val_diff_features: np.ndarray,
    test_diff_features: np.ndarray,
    test_c7_vis: np.ndarray,
) -> tuple:
    """
    Khớp Split-Conformal (Homoscedastic vs Locally-Adaptive Normalized bằng NNLS trên Validation N=743),
    kiểm định độ phủ & độ rộng & Winkler Interval Score trên Test (N=748) -> Bảng 16.
    """
    y_val = val_df["cobb_angle"].values.astype(np.float64)
    y_test = test_df["cobb_angle"].values.astype(np.float64)
    test_curv = test_df["curvature_type"].values
    n_val = len(y_val)

    val_abs_err = np.abs(y_val - y_val_pred)

    # Khớp hàm độ khó địa phương không âm hoàn toàn trên Validation
    coef_nnls, _ = nnls(val_diff_features, val_abs_err)
    sigma_floor = 0.50 * float(np.mean(val_abs_err))
    sigma_val = np.maximum(val_diff_features @ coef_nnls, sigma_floor)
    sigma_test = np.maximum(test_diff_features @ coef_nnls, sigma_floor)

    norm_res_val = val_abs_err / sigma_val
    med_c7_vis = float(np.median(test_c7_vis))

    subsets = [
        ("All Test", np.ones(len(y_test), dtype=bool)),
        ("Straight", test_curv == "Straight"),
        ("Lordosis", test_curv == "Lordosis"),
        ("S-shaped", test_curv == "S-shaped"),
        ("Kyphosis", test_curv == "Kyphosis"),
        ("High C7 Vis (≥Med)", test_c7_vis >= med_c7_vis),
        ("Low C7 Vis (<Med)", test_c7_vis < med_c7_vis),
    ]

    rows = []
    intervals = {}
    conformal_meta = {
        "nnls_coefficients": [round(float(c), 5) for c in coef_nnls],
        "sigma_floor_deg": round(sigma_floor, 4),
    }

    for alpha, lvl_lbl in [(0.10, "90%"), (0.05, "95%")]:
        q_level = min(1.0, math.ceil((n_val + 1) * (1.0 - alpha)) / float(n_val))
        q_homo = float(np.quantile(val_abs_err, q_level, method="higher"))
        q_adap = float(np.quantile(norm_res_val, q_level, method="higher"))

        hw_homo = np.full_like(y_test, q_homo, dtype=np.float64)
        hw_adap = q_adap * sigma_test

        conformal_meta[f"q_homo_{lvl_lbl}"] = round(q_homo, 4)
        conformal_meta[f"q_adap_norm_{lvl_lbl}"] = round(q_adap, 4)

        for method_lbl, hw in [
            ("Homoscedastic Split-Conformal", hw_homo),
            ("Adaptive Normalized Split-Conformal", hw_adap),
        ]:
            lo = y_test_pred - hw
            hi = y_test_pred + hw
            width = hi - lo
            covered = (y_test >= lo) & (y_test <= hi)
            winkler = _winkler_score(y_test, lo, hi, alpha)

            if lvl_lbl == "95%" and method_lbl.startswith("Adaptive"):
                intervals["adap_95_low"] = lo
                intervals["adap_95_high"] = hi
                intervals["adap_95_hw"] = hw
                intervals["adap_95_cov"] = covered
            elif lvl_lbl == "95%":
                intervals["homo_95_low"] = lo
                intervals["homo_95_high"] = hi
                intervals["homo_95_hw"] = hw

            for sub_name, mask in subsets:
                w_sub = width[mask]
                q25, q75 = np.percentile(w_sub, [25.0, 75.0])
                rows.append({
                    "Nominal Level": lvl_lbl,
                    "Method": method_lbl,
                    "Subgroup": sub_name,
                    "N": int(mask.sum()),
                    "Empirical Coverage (%)": round(float(np.mean(covered[mask]) * 100.0), 2),
                    "Mean Width (°)": round(float(np.mean(w_sub)), 3),
                    "Median Width (°)": round(float(np.median(w_sub)), 3),
                    "IQR Width (°)": round(float(q75 - q25), 3),
                    "Winkler Score": round(float(np.mean(winkler[mask])), 3),
                })

    intervals["sigma_test"] = sigma_test
    table16_df = pd.DataFrame(rows)
    return table16_df, intervals, conformal_meta


def build_outlier_rescue_table(
    test_df: pd.DataFrame,
    w4_tta_pred: np.ndarray,
    w6_dual_geom: np.ndarray,
    w6_hybrid: np.ndarray,
    w4_holistic_tta: np.ndarray,
    w6_dual_anat: np.ndarray,
    pi95_low: np.ndarray,
    pi95_high: np.ndarray,
) -> pd.DataFrame:
    """Đối chiếu mức giải cứu sai số trên Top 10 ca ngoại lai nặng nhất Tuần 5 -> Bảng 15."""
    outlier_pids = [
        "P_0562", "P_3833", "P_3113", "P_2708", "P_2483",
        "P_3447", "P_2514", "P_3321", "P_1261", "P_4529",
    ]
    pid_to_idx = {str(p): i for i, p in enumerate(test_df["patient_id"].values)}

    rows = []
    for pid in outlier_pids:
        i = pid_to_idx[pid]
        gt = float(test_df["cobb_angle"].iloc[i])
        curv = str(test_df["curvature_type"].iloc[i])
        p_w4 = float(w4_tta_pred[i])
        e_w4 = abs(p_w4 - gt)
        p_geo = float(w6_dual_geom[i])
        p_hyb = float(w6_hybrid[i])
        e_w6 = abs(p_hyb - gt)
        disagree = abs(float(w6_dual_anat[i]) - float(w4_holistic_tta[i]))
        lo, hi = float(pi95_low[i]), float(pi95_high[i])
        in_pi = "Yes" if (lo <= gt <= hi) else "No"

        rows.append({
            "Patient ID": pid,
            "Curvature": curv,
            "GT (°)": round(gt, 2),
            "W4 TTA-3 (°)": round(p_w4, 2),
            "|Err_W4| (°)": round(e_w4, 2),
            "W6 Anat Geom (°)": round(p_geo, 2),
            "W6 Hybrid (°)": round(p_hyb, 2),
            "|Err_W6| (°)": round(e_w6, 2),
            "Δ|Err| (°)": round(e_w6 - e_w4, 2),
            "|Anat-Hol| (°)": round(disagree, 2),
            "95% Adaptive PI": f"[{lo:+.1f}, {hi:+.1f}]",
            "In PI?": in_pi,
        })

    df_out = pd.DataFrame(rows)
    n_in = sum(1 for r in rows if r["In PI?"] == "Yes")
    summary_row = {
        "Patient ID": "Mean (Top 10)",
        "Curvature": "All 10",
        "GT (°)": round(float(df_out["GT (°)"].mean()), 2),
        "W4 TTA-3 (°)": round(float(df_out["W4 TTA-3 (°)"].mean()), 2),
        "|Err_W4| (°)": round(float(df_out["|Err_W4| (°)"].mean()), 2),
        "W6 Anat Geom (°)": round(float(df_out["W6 Anat Geom (°)"].mean()), 2),
        "W6 Hybrid (°)": round(float(df_out["W6 Hybrid (°)"].mean()), 2),
        "|Err_W6| (°)": round(float(df_out["|Err_W6| (°)"].mean()), 2),
        "Δ|Err| (°)": round(float(df_out["Δ|Err| (°)"].mean()), 2),
        "|Anat-Hol| (°)": round(float(df_out["|Anat-Hol| (°)"].mean()), 2),
        "95% Adaptive PI": f"{n_in}/10 covered",
        "In PI?": f"{n_in * 10}%",
    }
    return pd.concat([df_out, pd.DataFrame([summary_row])], ignore_index=True)
