"""
Module Đánh giá Thác Tuần 7 (Bảng 17–20):
- Bảng 17: Đối chuẩn định vị 23 mốc xương Stage-1 vs Stage-2 Zoom-FPN & Multi-Stage Cascade (hệ chuẩn 384x384).
- Bảng 18: Đối chuẩn tổng hợp hồi quy góc Cobb từ Tuần 2 -> Tuần 7 (Multi-Stage Cascade + Passing-Bablok).
- Bảng 19: Chẩn đoán 4 lớp hình thái cột sống cổ (Cobb Rule vs Geometric vs Multi-Task Cascade) & Thẩm định C2-C6 -> C2-C7.
- Bảng 20: CQR-Mondrian Regime-Conditional Split-Conformal (90% / 95%) & Sàng lọc Chuyển tuyến Thế hệ 2 (0% -> 25%).
"""

import math
import numpy as np
import pandas as pd
import scipy.stats as stats
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from biostats_week4 import compute_bland_altman, compute_icc_anova, compute_passing_bablok
from conformal_week6 import _endplate_angles_np, _optimize_convex_weights, _winkler_score
from dataset_week7 import CURVATURE_CLASSES, CURV_TO_IDX
from metrics import compute_regression_metrics


def _lm_stats_w7(coords_pred: np.ndarray, coords_gt: np.ndarray, idx_list: list) -> dict:
    dists = np.linalg.norm(coords_pred - coords_gt, axis=-1)[:, idx_list].reshape(-1)
    return {
        "mre": round(float(np.mean(dists)), 3),
        "medre": round(float(np.median(dists)), 3),
        "sdr15": round(float(np.mean(dists <= 1.5) * 100.0), 2),
        "sdr2": round(float(np.mean(dists <= 2.0) * 100.0), 2),
        "sdr4": round(float(np.mean(dists <= 4.0) * 100.0), 2),
    }


def evaluate_cascade_landmarks(
    val_gt_coords: np.ndarray,
    val_coord_dict: dict,
    test_gt_coords: np.ndarray,
    test_coord_dict: dict,
    test_c7_vis: np.ndarray,
) -> tuple:
    """
    Khớp trọng số hợp nhất tọa độ trên Validation (384x384),
    sau đó xuất Bảng 17 trên Test (N=748).
    """
    # 1. Stage-2 Dual-ZoomFPN tối ưu trên Val
    best_w2, best_mre2 = 0.5, float("inf")
    for w_c in np.linspace(0.0, 1.0, 21):
        blend = w_c * val_coord_dict["s2_cnx"] + (1.0 - w_c) * val_coord_dict["s2_r34"]
        mre = float(np.linalg.norm(blend - val_gt_coords, axis=-1).mean())
        if mre < best_mre2:
            best_mre2, best_w2 = mre, float(w_c)

    val_s2_dual = best_w2 * val_coord_dict["s2_cnx"] + (1.0 - best_w2) * val_coord_dict["s2_r34"]
    test_s2_dual = best_w2 * test_coord_dict["s2_cnx"] + (1.0 - best_w2) * test_coord_dict["s2_r34"]

    # 2. Multi-Stage Cascade Landmarks (Stage-1 + Stage-2, 4 thành phần) tối ưu trên Val
    c_keys = ["s1_r34", "s1_cnx", "s2_r34", "s2_cnx"]
    c_stack_v = np.stack([val_coord_dict[k] for k in c_keys], axis=0)  # (4, N, 23, 2)

    def _mre_obj(w):
        blend = np.tensordot(w, c_stack_v, axes=(0, 0))
        return float(np.linalg.norm(blend - val_gt_coords, axis=-1).mean())

    res = minimize(
        _mre_obj,
        np.array([0.1, 0.1, 0.4, 0.4]),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * 4,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    )
    w_cas = np.maximum(res.x, 0.0)
    w_cas /= np.sum(w_cas)

    val_cas_coords = sum(w_cas[i] * val_coord_dict[k] for i, k in enumerate(c_keys))
    test_cas_coords = sum(w_cas[i] * test_coord_dict[k] for i, k in enumerate(c_keys))

    gt_a2 = _endplate_angles_np(test_gt_coords, 0, 1)
    gt_a7 = _endplate_angles_np(test_gt_coords, 2, 3)
    gt_a6 = _endplate_angles_np(test_gt_coords, 19, 20)
    gt_c2c6 = gt_a2 - gt_a6

    med_vis = float(np.median(test_c7_vis))
    subsets = [
        ("All 23 Landmarks", list(range(23)), np.ones(len(test_gt_coords), dtype=bool)),
        ("C2 Endplate (0,1)", [0, 1], np.ones(len(test_gt_coords), dtype=bool)),
        ("C7 Endplate (2,3)", [2, 3], np.ones(len(test_gt_coords), dtype=bool)),
        ("C7 Endplate | High C7 Vis", [2, 3], test_c7_vis >= med_vis),
        ("C7 Endplate | Low C7 Vis", [2, 3], test_c7_vis < med_vis),
    ]

    eval_list = [
        ("W6 Stage-1 Dual-AnatFPN", test_coord_dict["s1_dual"]),
        ("W7 Stage-2 ResNet-34-ZoomFPN", test_coord_dict["s2_r34"]),
        ("W7 Stage-2 ConvNeXt-Tiny-ZoomFPN", test_coord_dict["s2_cnx"]),
        (f"W7 Stage-2 Dual-ZoomFPN (w={best_w2:.2f})", test_s2_dual),
        ("W7 Multi-Stage Cascade Landmarks", test_cas_coords),
    ]

    rows = []
    for m_lbl, pred_c in eval_list:
        p_a2 = _endplate_angles_np(pred_c, 0, 1)
        p_a7 = _endplate_angles_np(pred_c, 2, 3)
        p_a6 = _endplate_angles_np(pred_c, 19, 20)
        p_c2c6 = p_a2 - p_a6
        for s_lbl, idxs, mask in subsets:
            st = _lm_stats_w7(pred_c[mask], test_gt_coords[mask], idxs)
            rows.append({
                "Model": m_lbl,
                "Anatomical Region": s_lbl,
                "N": int(mask.sum()),
                "MRE (px)": st["mre"],
                "MedRE (px)": st["medre"],
                "SDR ≤1.5px (%)": st["sdr15"],
                "SDR ≤2px (%)": st["sdr2"],
                "SDR ≤4px (%)": st["sdr4"],
                "C2 Tilt MAE (°)": round(float(np.mean(np.abs(p_a2[mask] - gt_a2[mask]))), 3),
                "C7 Tilt MAE (°)": round(float(np.mean(np.abs(p_a7[mask] - gt_a7[mask]))), 3),
                "C2–C6 MAE (°)": round(float(np.mean(np.abs(p_c2c6[mask] - gt_c2c6[mask]))), 3),
            })

    meta = {
        "s2_dual_w_cnx": round(best_w2, 4),
        "s2_dual_val_mre_384": round(best_mre2, 4),
        "cascade_coord_weights": {k: round(float(w_cas[i]), 4) for i, k in enumerate(c_keys)},
        "cascade_val_mre_384": round(float(np.linalg.norm(val_cas_coords - val_gt_coords, axis=-1).mean()), 4),
    }
    return pd.DataFrame(rows), val_s2_dual, test_s2_dual, val_cas_coords, test_cas_coords, meta


def _grand_row(label: str, y_val: np.ndarray, p_val: np.ndarray, y_test: np.ndarray, p_test: np.ndarray, curv_test: np.ndarray) -> dict:
    vm = compute_regression_metrics(y_val, p_val)
    tm = compute_regression_metrics(y_test, p_test)
    icc = compute_icc_anova(y_test, p_test)
    ba = compute_bland_altman(y_test, p_test)
    abs_e = np.abs(p_test - y_test)
    w2_pct = round(float(np.mean(abs_e <= 2.0) * 100.0), 2)
    kyp_mae = round(float(np.mean(abs_e[curv_test == "Kyphosis"])), 4)
    tail_mae = round(float(np.mean(abs_e[np.abs(y_test) >= 20.0])), 4)
    return {
        "Model / Paradigm": label,
        "Val MAE (°)": vm["mae"],
        "Test MAE (°)": tm["mae"],
        "RMSE (°)": tm["rmse"],
        "MedAE (°)": tm["medae"],
        "≤ 2° (%)": w2_pct,
        "≤ 3° (%)": tm["within_3deg_pct"],
        "≤ 5° (%)": tm["within_5deg_pct"],
        "ICC(2,1)": icc["icc2_1"],
        "Kyphosis MAE (°)": kyp_mae,
        "Tail |y|≥20° MAE (°)": tail_mae,
        "Prop Bias Slope": round(float(ba["prop_slope"]), 5),
        "Prop Bias p": round(float(ba["prop_p"]), 4),
    }


def evaluate_grand_cobb_benchmark(
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    bundle: dict,
) -> tuple:
    """Khớp Stage-2 Dual & Multi-Stage Cascade Ensemble trên Validation -> xuất Bảng 18 trên Test."""
    y_val = val_df["cobb_angle"].values.astype(np.float64)
    y_test = test_df["cobb_angle"].values.astype(np.float64)
    curv_test = test_df["curvature_type"].values

    # Stage-2 Dual-ZoomFPN
    w_s2 = _optimize_convex_weights(y_val, [bundle["s2_r34_fus"]["val"], bundle["s2_cnx_fus"]["val"]])
    s2_dual_val = w_s2[0] * bundle["s2_r34_fus"]["val"] + w_s2[1] * bundle["s2_cnx_fus"]["val"]
    s2_dual_test = w_s2[0] * bundle["s2_r34_fus"]["test"] + w_s2[1] * bundle["s2_cnx_fus"]["test"]

    # W7 Multi-Stage Cascade Ensemble (5 models across Holistic + S1 + S2)
    cas_keys = ["w4_holistic", "s1_r34", "s1_cnx", "s2_r34_fus", "s2_cnx_fus"]
    w_cas = _optimize_convex_weights(y_val, [bundle[k]["val"] for k in cas_keys])
    cas_val = sum(w_cas[i] * bundle[k]["val"] for i, k in enumerate(cas_keys))
    cas_test = sum(w_cas[i] * bundle[k]["test"] for i, k in enumerate(cas_keys))

    # Passing-Bablok Calibration khớp trên Validation
    pb_val = compute_passing_bablok(y_val, cas_val)
    cas_cal_val = (cas_val - float(pb_val["intercept"])) / float(pb_val["slope"])
    cas_cal_test = (cas_test - float(pb_val["intercept"])) / float(pb_val["slope"])
    pb_test_cal = compute_passing_bablok(y_test, cas_cal_test)

    specs = [
        ("W2 Baseline: ResNet-34 (Smooth L1)", "w2_r34"),
        ("W4 Holistic Ensemble (5-Arch + TTA-3)", "w4_holistic"),
        ("W6 Stage-1 Dual-AnatFPN (TTA-3)", "w6_s1_dual"),
        ("W6 Cross-Paradigm Hybrid (TTA-3)", "w6_hybrid"),
        ("W7 Stage-2 ResNet-34-ZoomFPN (Geom TTA-3)", "s2_r34_geom"),
        ("W7 Stage-2 ResNet-34-ZoomFPN (Fusion TTA-3)", "s2_r34_fus"),
        ("W7 Stage-2 ConvNeXt-Tiny-ZoomFPN (Geom TTA-3)", "s2_cnx_geom"),
        ("W7 Stage-2 ConvNeXt-Tiny-ZoomFPN (Fusion TTA-3)", "s2_cnx_fus"),
    ]
    rows = [_grand_row(lbl, y_val, bundle[k]["val"], y_test, bundle[k]["test"], curv_test) for lbl, k in specs]
    rows.append(_grand_row("W7 Stage-2 Dual-ZoomFPN (TTA-3)", y_val, s2_dual_val, y_test, s2_dual_test, curv_test))
    rows.append(_grand_row("W7 Multi-Stage Cascade Ensemble (TTA-3)", y_val, cas_val, y_test, cas_test, curv_test))
    rows.append(_grand_row("W7 Cascade + Passing-Bablok Cal (Val-fitted)", y_val, cas_cal_val, y_test, cas_cal_test, curv_test))

    out = {
        "s2_dual_val": s2_dual_val,
        "s2_dual_test": s2_dual_test,
        "cascade_val": cas_val,
        "cascade_test": cas_test,
        "cascade_cal_val": cas_cal_val,
        "cascade_cal_test": cas_cal_test,
        "weights_s2_dual": {"resnet34_zoom_fpn": round(float(w_s2[0]), 4), "convnext_tiny_zoom_fpn": round(float(w_s2[1]), 4)},
        "weights_cascade": {k: round(float(w_cas[i]), 4) for i, k in enumerate(cas_keys)},
        "pb_val_fit": {"slope": pb_val["slope"], "intercept": pb_val["intercept"]},
        "pb_test_cal": pb_test_cal,
    }
    return pd.DataFrame(rows), out


def _extract_geom_curvature_features(coords: np.ndarray, y_cobb: np.ndarray) -> np.ndarray:
    """Trích 12 đặc trưng hình học cột sống cổ C2-C7 (độ lệch dây cung C3..C6 -> phát hiện S-shaped)."""
    a2 = _endplate_angles_np(coords, 0, 1)
    a3 = _endplate_angles_np(coords, 7, 8)
    a4 = _endplate_angles_np(coords, 11, 12)
    a5 = _endplate_angles_np(coords, 15, 16)
    a6 = _endplate_angles_np(coords, 19, 20)
    a7 = _endplate_angles_np(coords, 2, 3)

    # Trung điểm bản đáy C2 (mốc 0,1) và C7 (mốc 2,3), cùng 4 tâm đốt C3..C6
    p_top = 0.5 * (coords[:, 0, :] + coords[:, 1, :])
    p_bot = 0.5 * (coords[:, 2, :] + coords[:, 3, :])
    v_chord = p_bot - p_top
    chord_len = np.maximum(np.linalg.norm(v_chord, axis=1), 1e-4)
    # Vector pháp tuyến hướng về trước/sau
    nx = -v_chord[:, 1] / chord_len
    ny = v_chord[:, 0] / chord_len

    cen_idxs = [[5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]]
    signed_devs = []
    for idxs in cen_idxs:
        c = coords[:, idxs, :].mean(axis=1)
        rel = c - p_top
        d = (rel[:, 0] * nx + rel[:, 1] * ny) / chord_len
        signed_devs.append(d)

    return np.column_stack([
        y_cobb,
        a2 - a7,
        a2 - a6,
        a2 - a3,
        a3 - a4,
        a4 - a5,
        a5 - a6,
        a6 - a7,
        signed_devs[0],
        signed_devs[1],
        signed_devs[2],
        signed_devs[3],
    ])


def evaluate_morphology_and_c2c6(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    val_probs_r34: np.ndarray,
    val_probs_cnx: np.ndarray,
    test_probs_r34: np.ndarray,
    test_probs_cnx: np.ndarray,
    val_coords_dual: np.ndarray,
    test_coords_dual: np.ndarray,
    val_y_c2c6: np.ndarray,
    test_y_c2c6: np.ndarray,
    val_y_c2c7: np.ndarray,
    test_y_c2c7: np.ndarray,
    test_c7_vis: np.ndarray,
) -> tuple:
    """
    Xuất Bảng 19:
    - Phần A: Chẩn đoán 4 lớp hình thái (Cobb Rule vs Geometric Features vs Multi-Task Cascade).
    - Phần B: Đánh giá góc thay thế lâm sàng C2-C6 -> C2-C7 trên Test và nhóm che khuất C7.
    """
    y_curv_tr = np.array([CURV_TO_IDX[str(c)] for c in train_df["curvature_type"]], dtype=np.int64)
    y_curv_val = np.array([CURV_TO_IDX[str(c)] for c in val_df["curvature_type"]], dtype=np.int64)
    y_curv_test = np.array([CURV_TO_IDX[str(c)] for c in test_df["curvature_type"]], dtype=np.int64)

    # 1. Rule-Based Cobb-Only Thresholding (Logistic 1D trên cobb_angle khớp trên Train+Val)
    X_cobb_trval = np.concatenate([train_df["cobb_angle"].values, val_df["cobb_angle"].values])[:, None]
    y_cobb_trval_cls = np.concatenate([y_curv_tr, y_curv_val])
    clf_cobb = LogisticRegression(max_iter=1000, C=2.0)
    clf_cobb.fit(X_cobb_trval, y_cobb_trval_cls)
    probs_cobb_test = clf_cobb.predict_proba(test_df["cobb_angle"].values[:, None])

    # 2. Geometric 23-Landmark Classifier (chỉ khớp trên Val từ tọa độ dự đoán Stage-2)
    geom_val = _extract_geom_curvature_features(val_coords_dual, val_y_c2c7)
    geom_test = _extract_geom_curvature_features(test_coords_dual, test_y_c2c7)
    sc_g = StandardScaler().fit(geom_val)
    clf_geom = LogisticRegression(max_iter=1000, C=1.0)
    clf_geom.fit(sc_g.transform(geom_val), y_curv_val)
    probs_geom_test = clf_geom.predict_proba(sc_g.transform(geom_test))

    # 3. W7 Multi-Task Cascade Morphology Ensemble (tối ưu trọng số ConvNeXt vs R34 theo Val LogLoss)
    best_wc, best_ll = 0.5, float("inf")
    for wc in np.linspace(0.0, 1.0, 21):
        pv = np.clip(wc * val_probs_cnx + (1.0 - wc) * val_probs_r34, 1e-6, 1.0 - 1e-6)
        ll = float(log_loss(y_curv_val, pv))
        if ll < best_ll:
            best_ll, best_wc = ll, float(wc)

    probs_cas_val = best_wc * val_probs_cnx + (1.0 - best_wc) * val_probs_r34
    probs_cas_test = best_wc * test_probs_cnx + (1.0 - best_wc) * test_probs_r34

    def _cls_metrics_row(name: str, probs: np.ndarray) -> dict:
        pred = np.argmax(probs, axis=1)
        f1_per = f1_score(y_curv_test, pred, average=None, labels=[0, 1, 2, 3]) * 100.0
        auc = roc_auc_score(y_curv_test, probs, multi_class="ovr", average="macro") * 100.0
        return {
            "Task / Method": name,
            "Accuracy (%)": round(float(accuracy_score(y_curv_test, pred) * 100.0), 2),
            "Macro-F1 (%)": round(float(f1_score(y_curv_test, pred, average="macro") * 100.0), 2),
            "Cohen Kappa": round(float(cohen_kappa_score(y_curv_test, pred)), 4),
            "Macro AUC (%)": round(float(auc), 2),
            "F1 Lordosis (%)": round(float(f1_per[0]), 2),
            "F1 Straight (%)": round(float(f1_per[1]), 2),
            "F1 S-shaped (%)": round(float(f1_per[2]), 2),
            "F1 Kyphosis (%)": round(float(f1_per[3]), 2),
        }

    cls_rows = [
        _cls_metrics_row("4-Class Morphology | Cobb-Only Rule (Baselines)", probs_cobb_test),
        _cls_metrics_row("4-Class Morphology | Geometric Landmarks Classifier", probs_geom_test),
        _cls_metrics_row(f"4-Class Morphology | W7 Multi-Task Cascade (w={best_wc:.2f})", probs_cas_test),
    ]
    cls_df = pd.DataFrame(cls_rows)

    # Phần B: Thẩm định C2-C6 -> C2-C7 (khớp OLS trên Val từ y_c2c6 dự đoán của Stage-2)
    y_val_gt = val_df["cobb_angle"].values.astype(np.float64)
    y_test_gt = test_df["cobb_angle"].values.astype(np.float64)
    reg_c26 = stats.linregress(val_y_c2c6, y_val_gt)
    c26_to_c7_test = reg_c26.slope * test_y_c2c6 + reg_c26.intercept

    med_vis = float(np.median(test_c7_vis))
    c26_rows = []
    for sub_lbl, mask in [
        ("C2-C6 -> C2-C7 Surrogate | All Test (N=748)", np.ones(len(test_df), dtype=bool)),
        ("C2-C6 -> C2-C7 Surrogate | High C7 Vis (N=374)", test_c7_vis >= med_vis),
        ("C2-C6 -> C2-C7 Surrogate | Low C7 Vis (N=374)", test_c7_vis < med_vis),
    ]:
        r_p, _ = stats.pearsonr(test_y_c2c6[mask], y_test_gt[mask])
        m_sur = compute_regression_metrics(y_test_gt[mask], c26_to_c7_test[mask])
        m_full = compute_regression_metrics(y_test_gt[mask], test_y_c2c7[mask])
        icc_sur = compute_icc_anova(y_test_gt[mask], c26_to_c7_test[mask])
        c26_rows.append({
            "Subset": sub_lbl,
            "N": int(mask.sum()),
            "Pearson r (C2-C6 vs C2-C7)": round(float(r_p), 4),
            "Surrogate MAE (°)": m_sur["mae"],
            "Surrogate ≤5° (%)": m_sur["within_5deg_pct"],
            "Surrogate ICC(2,1)": icc_sur["icc2_1"],
            "Full C2-C7 Cascade MAE (°)": m_full["mae"],
            "Full C2-C7 ≤5° (%)": m_full["within_5deg_pct"],
        })
    c26_df = pd.DataFrame(c26_rows)

    pred_cas_cls = np.argmax(probs_cas_test, axis=1)
    cm = confusion_matrix(y_curv_test, pred_cas_cls, labels=[0, 1, 2, 3])
    morph_meta = {
        "morph_w_cnx": round(best_wc, 4),
        "val_logloss": round(best_ll, 4),
        "confusion_matrix": cm.tolist(),
        "c2c6_to_c2c7_ols": {"slope": round(float(reg_c26.slope), 4), "intercept": round(float(reg_c26.intercept), 4)},
    }
    return cls_df, c26_df, probs_cobb_test, probs_cas_val, probs_cas_test, morph_meta


def evaluate_mondrian_conformal_and_triage(
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    y_val_pred: np.ndarray,
    y_test_pred: np.ndarray,
    val_curv_probs: np.ndarray,
    test_curv_probs: np.ndarray,
    val_feats: np.ndarray,
    test_feats: np.ndarray,
    test_c7_vis: np.ndarray,
) -> tuple:
    """
    Hiệu chuẩn CQR-Mondrian Regime-Conditional Split-Conformal (chỉ dùng nhãn hình thái DỰ ĐOÁN
    để phân tầng Standard vs Inflected/Deformity, không rò rỉ) & Đường cong Chuyển tuyến Gen-2 (0% -> 25%).
    """
    y_val = val_df["cobb_angle"].values.astype(np.float64)
    y_test = test_df["cobb_angle"].values.astype(np.float64)
    curv_test_gt = test_df["curvature_type"].values

    err_val = np.abs(y_val - y_val_pred)
    sigma_floor = 0.50 * float(np.mean(err_val))

    # Khớp hàm tỷ lệ phân vị tau=0.90 bằng L-BFGS-B không âm trên Validation
    tau = 0.90
    d = val_feats.shape[1]

    def _smooth_pinball(w):
        s = np.maximum(val_feats @ w, sigma_floor)
        u = err_val - s
        # Huber-smoothed pinball loss
        loss = np.where(u >= 0.0, tau * u, (tau - 1.0) * u)
        return float(np.mean(loss)) + 1e-4 * float(np.sum(w[1:] ** 2))

    w0 = np.zeros(d, dtype=np.float64)
    w0[0] = float(np.quantile(err_val, 0.90))
    res = minimize(_smooth_pinball, w0, method="L-BFGS-B", bounds=[(0.0, None)] * d)
    w_pin = np.maximum(res.x, 0.0)

    sigma_val = np.maximum(val_feats @ w_pin, sigma_floor)
    sigma_test = np.maximum(test_feats @ w_pin, sigma_floor)
    norm_res_val = err_val / sigma_val

    # Phân tầng Mondrian dựa 100% trên lớp hình thái DỰ ĐOÁN:
    # Standard: {0=Lordosis, 1=Straight} | Inflected/Deformity: {2=S-shaped, 3=Kyphosis}
    pred_cls_val = np.argmax(val_curv_probs, axis=1)
    pred_cls_test = np.argmax(test_curv_probs, axis=1)
    def_mask_val = np.isin(pred_cls_val, [2, 3])
    def_mask_test = np.isin(pred_cls_test, [2, 3])

    med_vis = float(np.median(test_c7_vis))
    subsets = [
        ("All Test", np.ones(len(y_test), dtype=bool)),
        ("Straight", curv_test_gt == "Straight"),
        ("Lordosis", curv_test_gt == "Lordosis"),
        ("S-shaped", curv_test_gt == "S-shaped"),
        ("Kyphosis", curv_test_gt == "Kyphosis"),
        ("High C7 Vis (≥Med)", test_c7_vis >= med_vis),
        ("Low C7 Vis (<Med)", test_c7_vis < med_vis),
    ]

    conf_rows = []
    intervals = {}
    conf_meta = {
        "pinball_weights": [round(float(v), 5) for v in w_pin],
        "sigma_floor_deg": round(sigma_floor, 4),
        "val_regime_counts": {"standard": int((~def_mask_val).sum()), "deformity": int(def_mask_val.sum())},
    }

    for alpha, lvl in [(0.10, "90%"), (0.05, "95%")]:
        # 1. Global Adaptive (chỉ 1 ngưỡng chung trên Val)
        q_lvl_glob = min(1.0, math.ceil((len(y_val) + 1) * (1.0 - alpha)) / float(len(y_val)))
        q_glob = float(np.quantile(norm_res_val, q_lvl_glob, method="higher"))
        hw_glob = q_glob * sigma_test

        # 2. CQR-Mondrian (ngưỡng riêng cho từng chế độ dự đoán trên Val)
        hw_mon = np.zeros_like(y_test, dtype=np.float64)
        q_regimes = {}
        for r_name, m_v, m_t in [
            ("standard", ~def_mask_val, ~def_mask_test),
            ("deformity", def_mask_val, def_mask_test),
        ]:
            sub_res = norm_res_val[m_v]
            ql = min(1.0, math.ceil((len(sub_res) + 1) * (1.0 - alpha)) / float(len(sub_res)))
            qg = float(np.quantile(sub_res, ql, method="higher"))
            hw_mon[m_t] = qg * sigma_test[m_t]
            q_regimes[r_name] = round(qg, 4)

        conf_meta[f"q_global_{lvl}"] = round(q_glob, 4)
        conf_meta[f"q_mondrian_{lvl}"] = q_regimes

        if lvl == "95%":
            intervals["mon_95_low"] = y_test_pred - hw_mon
            intervals["mon_95_high"] = y_test_pred + hw_mon
            intervals["mon_95_hw"] = hw_mon
            intervals["mon_95_cov"] = (y_test >= intervals["mon_95_low"]) & (y_test <= intervals["mon_95_high"])

        for m_lbl, hw in [
            ("W7 Global Adaptive Conformal", hw_glob),
            ("W7 CQR-Mondrian Split-Conformal", hw_mon),
        ]:
            lo = y_test_pred - hw
            hi = y_test_pred + hw
            w = hi - lo
            cov = (y_test >= lo) & (y_test <= hi)
            ws = _winkler_score(y_test, lo, hi, alpha)
            for s_lbl, mask in subsets:
                conf_rows.append({
                    "Nominal Level": lvl,
                    "Method": m_lbl,
                    "Subgroup": s_lbl,
                    "N": int(mask.sum()),
                    "Empirical Coverage (%)": round(float(np.mean(cov[mask]) * 100.0), 2),
                    "Mean Width (°)": round(float(np.mean(w[mask])), 3),
                    "Median Width (°)": round(float(np.median(w[mask])), 3),
                    "Winkler Score": round(float(np.mean(ws[mask])), 3),
                })

    # Phác đồ Sàng lọc Chuyển tuyến Thế hệ 2 (Gen-2 Cascade Referral: 0% -> 25% theo hw_mon 95%)
    triage_score = intervals["mon_95_hw"]
    order_asc = np.argsort(triage_score)  # nhỏ nhất -> chắc chắn nhất giữ lại
    n_test = len(y_test)
    triage_rows = []
    for rate in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25]:
        n_ref = int(round(rate * n_test))
        n_ret = n_test - n_ref
        keep = order_asc[:n_ret]
        m_ret = compute_regression_metrics(y_test[keep], y_test_pred[keep])
        icc_ret = compute_icc_anova(y_test[keep], y_test_pred[keep])
        triage_rows.append({
            "Referral Rate (%)": f"{int(rate * 100)}%",
            "Cases Referred": n_ref,
            "Retained (N)": n_ret,
            "Retained MAE (°)": m_ret["mae"],
            "Retained RMSE (°)": m_ret["rmse"],
            "Retained MedAE (°)": m_ret["medae"],
            "Retained ≤ 3° (%)": m_ret["within_3deg_pct"],
            "Retained ≤ 5° (%)": m_ret["within_5deg_pct"],
            "Retained ICC(2,1)": icc_ret["icc2_1"],
        })

    return pd.DataFrame(conf_rows), pd.DataFrame(triage_rows), intervals, conf_meta
