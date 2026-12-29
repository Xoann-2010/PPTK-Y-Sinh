"""
================================================================================
THỰC NGHIỆM BONUS: PHÂN TÍCH SHAP VALUE & LOẠI BỎ BIẾN / THÀNH PHẦN (ABLATION)
1. Part A1: Exact Interventional SHAP & Leave-One-Out cho Tổ hợp 5 Backbones Toàn ảnh (Val -> Test).
2. Part A2: Exact Interventional SHAP & Leave-One-Out / Stage-Removal cho Multi-Stage Cascade (Val -> Test).
3. Part B:  Exact Multi-Class Linear SHAP cho 26 đặc trưng cơ sinh học & Re-run Mô hình khi loại bỏ
            từng nhóm biến giải phẫu (Train 3.471 x 3 aug fit -> Test 748 eval, Zero Test Leakage).
4. Xuất Bảng 25A, 25B, 25C (.csv/.md/.tex), JSON tóm tắt & Hình 29 (300 DPI).
================================================================================
"""

import json
import os
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
from metrics import compute_regression_metrics
from run_week7 import export_table
from stress_and_master_week8 import extract_rich_biomech_features
from vn_plot_i18n import apply_vn_mpl_style, tr_feature

apply_vn_mpl_style()

FEATURE_NAMES_26 = [
    "y_cobb_pred", "y_c2c6_pred", "geom_c2_c7", "geom_c2_c6",
    "a2_centered", "a3_centered", "a4_centered", "a5_centered", "a6_centered", "a7_centered",
    "seg_C2_C3", "seg_C3_C4", "seg_C4_C5", "seg_C5_C6", "seg_C6_C7",
    "upper_arch_C2_C4", "mid_arch_C3_C5", "lower_arch_C4_C7", "reg_opposition", "max_seg_opp",
    "chord_dev_C3_pct", "chord_dev_C4_pct", "chord_dev_C5_pct", "chord_dev_C6_pct",
    "ishihara_idx_pct", "sigmoid_cross_idx",
]

FEATURE_GROUPS = {
    "G1_Global_Cobb": [0, 2],
    "G2_Surrogate_C2C6": [1, 3],
    "G3_Endplate_Tilts": [4, 5, 6, 7, 8, 9],
    "G4_InterSegmental": [10, 11, 12, 13, 14],
    "G5_Regional_Arches": [15, 16, 17, 18, 19],
    "G6_Chord_Sigmoid": [20, 21, 22, 23, 24, 25],
}


def _fit_convex_mae_slsqp(X_val: np.ndarray, y_val: np.ndarray) -> np.ndarray:
    k = X_val.shape[1]
    if k == 1:
        return np.array([1.0], dtype=np.float64)

    def _obj(w):
        return float(np.mean(np.abs(X_val @ w - y_val)))

    res = minimize(
        _obj, np.ones(k) / k, method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    )
    w = np.maximum(res.x, 0.0)
    return w / np.sum(w)


def _load_aligned(csv_path: str, pids: np.ndarray, col: str = "y_pred") -> np.ndarray:
    df = pd.read_csv(csv_path).set_index("patient_id").loc[pids]
    return df[col].values.astype(np.float64)


def run_regression_shap_and_ablation(val_df: pd.DataFrame, test_df: pd.DataFrame, vt_b: dict) -> dict:
    log_dir = os.path.join(BASE_DIR, "outputs", "logs")
    val_pids = val_df["patient_id"].astype(str).values
    test_pids = test_df["patient_id"].astype(str).values
    y_val = val_df["cobb_angle"].values.astype(np.float64)
    y_test = test_df["cobb_angle"].values.astype(np.float64)

    # ------------------------------------------------------------------
    # PART A1: Holistic 5-Arch Stack (Exact Interventional Linear SHAP + LOO)
    # ------------------------------------------------------------------
    hol_names = [
        "resnet18_smooth_l1", "resnet34_smooth_l1", "resnet50_smooth_l1",
        "efficientnet_v2_s_smooth_l1", "convnext_tiny_smooth_l1",
    ]
    hol_labels = ["ResNet-18", "ResNet-34", "ResNet-50", "EfficientNetV2-S", "ConvNeXt-Tiny"]
    V_hol = np.column_stack([_load_aligned(os.path.join(log_dir, f"val_preds_{n}.csv"), val_pids) for n in hol_names])
    T_hol = np.column_stack([_load_aligned(os.path.join(log_dir, f"test_preds_{n}.csv"), test_pids) for n in hol_names])

    def _ols_fit_eval(Vm: np.ndarray, Tm: np.ndarray):
        w = np.linalg.lstsq(Vm - Vm.mean(axis=0), y_val - y_val.mean(), rcond=None)[0]
        b0 = float(y_val.mean() - Vm.mean(axis=0) @ w)
        shap_m = (Tm - Vm.mean(axis=0)) * w
        yhat = float(y_val.mean()) + shap_m.sum(axis=1)
        assert np.allclose(yhat, Tm @ w + b0)
        mae = float(np.mean(np.abs(yhat - y_test)))
        return mae, w, np.mean(np.abs(shap_m), axis=0)

    hol_base_mae, hol_w, hol_shap = _ols_fit_eval(V_hol, T_hol)
    hol_rows = []
    for i, (nm, lbl) in enumerate(zip(hol_names, hol_labels)):
        mae_loo, _, _ = _ols_fit_eval(np.delete(V_hol, i, axis=1), np.delete(T_hol, i, axis=1))
        solo_mae = float(np.mean(np.abs(T_hol[:, i] - y_test)))
        hol_rows.append({
            "Component": lbl,
            "Solo Test MAE (°)": round(solo_mae, 4),
            "OLS Weight": round(float(hol_w[i]), 4),
            "Mean |SHAP| (°)": round(float(hol_shap[i]), 4),
            "Test MAE If Dropped (°)": round(mae_loo, 4),
            "ΔMAE If Dropped (°)": round(mae_loo - hol_base_mae, 4),
        })

    # ------------------------------------------------------------------
    # PART A2: 5-Component Multi-Stage Cascade (Exact SHAP + LOO / Stage Ablation)
    # ------------------------------------------------------------------
    # Thành phần W4 Holistic trên Val (tổ hợp weighted Week 3) và Test (TTA-3 hoặc weighted opt)
    w4_val = _load_aligned(os.path.join(log_dir, "val_preds_ensemble_week3.csv"), val_pids)
    w4_test = _load_aligned(os.path.join(log_dir, "test_preds_ensemble_weighted_tta3.csv"), test_pids)

    cas_labels = [
        "W11 Holistic (5-Arch)",
        "W13 S1 ResNet-34-AnatFPN",
        "W13 S1 ConvNeXt-AnatFPN",
        "W14 S2 ResNet-34-ZoomFPN",
        "W14 S2 ConvNeXt-ZoomFPN",
    ]
    V_cas = np.column_stack([w4_val, vt_b["val_s1_r34_fus"], vt_b["val_s1_cnx_fus"], vt_b["val_s2_r34_fus"], vt_b["val_s2_cnx_fus"]])
    T_cas = np.column_stack([w4_test, vt_b["test_s1_r34_fus"], vt_b["test_s1_cnx_fus"], vt_b["test_s2_r34_fus"], vt_b["test_s2_cnx_fus"]])

    # Trọng số đóng băng của W7 Multi-Stage Cascade từ week7_summary.json
    w7_path = os.path.join(log_dir, "week7_summary.json")
    with open(w7_path, "r", encoding="utf-8") as f:
        w7_sum = json.load(f)
    wc_cfg = w7_sum["cascade_meta"]["weights_cascade"]
    w_cas_frozen = np.array([
        wc_cfg["w4_holistic"], wc_cfg["s1_r34"], wc_cfg["s1_cnx"], wc_cfg["s2_r34_fus"], wc_cfg["s2_cnx_fus"]
    ], dtype=np.float64)
    w_cas_frozen /= np.sum(w_cas_frozen)

    # Exact interventional SHAP trên Cascade với empirical Val background E[V_cas]
    phi_cas = (T_cas - V_cas.mean(axis=0)) * w_cas_frozen[None, :]
    yhat_cas = float(V_cas.mean(axis=0) @ w_cas_frozen) + phi_cas.sum(axis=1)
    assert np.allclose(yhat_cas, T_cas @ w_cas_frozen)
    cas_base_m = compute_regression_metrics(y_test, yhat_cas)
    cas_mean_shap = np.mean(np.abs(phi_cas), axis=0)

    cas_rows = [{
        "Ablation Scenario": "0. Full Multi-Stage Cascade (All 5 Components)",
        "Weight / Group": "Sum = 1.0000",
        "Mean |SHAP| (°)": round(float(cas_mean_shap.sum()), 4),
        "Test MAE (°)": cas_base_m["mae"],
        "ΔMAE vs Full (°)": 0.0000,
        "Test RMSE (°)": cas_base_m["rmse"],
        "Test ≤ 5° (%)": cas_base_m["within_5deg_pct"],
    }]

    # Leave-One-Component-Out (refit SLSQP trên Val)
    for i, lbl in enumerate(cas_labels):
        keep = [k for k in range(5) if k != i]
        w_sub = _fit_convex_mae_slsqp(V_cas[:, keep], y_val)
        pred_sub = T_cas[:, keep] @ w_sub
        m_sub = compute_regression_metrics(y_test, pred_sub)
        cas_rows.append({
            "Ablation Scenario": f"Drop Component: {lbl}",
            "Weight / Group": f"w={w_cas_frozen[i]:.4f} removed",
            "Mean |SHAP| (°)": round(float(cas_mean_shap[i]), 4),
            "Test MAE (°)": m_sub["mae"],
            "ΔMAE vs Full (°)": round(m_sub["mae"] - cas_base_m["mae"], 4),
            "Test RMSE (°)": m_sub["rmse"],
            "Test ≤ 5° (%)": m_sub["within_5deg_pct"],
        })

    # Stage-level Ablation (xóa cả Stage-2 Zoom hoặc cả Stage-1 AnatFPN)
    stage_drops = [
        ("Drop Entire Stage-2 Zoom (Only W11 + S1)", [0, 1, 2], float(w_cas_frozen[[3, 4]].sum()), float(cas_mean_shap[[3, 4]].sum())),
        ("Drop Entire Stage-1 AnatFPN (Only W11 + S2)", [0, 3, 4], float(w_cas_frozen[[1, 2]].sum()), float(cas_mean_shap[[1, 2]].sum())),
        ("Only Stage-2 Dual-ZoomFPN (Drop W11 & S1)", [3, 4], float(w_cas_frozen[[0, 1, 2]].sum()), float(cas_mean_shap[[0, 1, 2]].sum())),
    ]
    for s_lbl, keep_idx, w_drop, shap_drop in stage_drops:
        w_sub = _fit_convex_mae_slsqp(V_cas[:, keep_idx], y_val)
        m_sub = compute_regression_metrics(y_test, T_cas[:, keep_idx] @ w_sub)
        cas_rows.append({
            "Ablation Scenario": s_lbl,
            "Weight / Group": f"Sum dropped w={w_drop:.4f}",
            "Mean |SHAP| (°)": round(shap_drop, 4),
            "Test MAE (°)": m_sub["mae"],
            "ΔMAE vs Full (°)": round(m_sub["mae"] - cas_base_m["mae"], 4),
            "Test RMSE (°)": m_sub["rmse"],
            "Test ≤ 5° (%)": m_sub["within_5deg_pct"],
        })

    return {
        "holistic_base_mae": round(hol_base_mae, 4),
        "holistic_df": pd.DataFrame(hol_rows),
        "cascade_df": pd.DataFrame(cas_rows),
        "cascade_comp_labels": cas_labels,
        "cascade_weights": [round(float(x), 4) for x in w_cas_frozen],
        "cascade_shap": [round(float(x), 4) for x in cas_mean_shap],
    }


def run_morphology_shap_and_group_ablation(tr_b: dict, vt_b: dict, train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    """
    Part B: Exact Multi-Class SHAP cho 26 đặc trưng cơ sinh học & Re-run HGB+MLP khi loại bỏ từng nhóm biến.
    Huấn luyện 100% trên Train (N=3.471 x 3 jitter), đánh giá mù trên Test (N=748).
    """
    y_tr = np.array([CURV_TO_IDX[str(c)] for c in train_df["curvature_type"]], dtype=np.int64)
    y_test = np.array([CURV_TO_IDX[str(c)] for c in test_df["curvature_type"]], dtype=np.int64)

    tr_coords = 0.40 * tr_b["cnx_coords_384"].astype(np.float64) + 0.60 * tr_b["r34_coords_384"].astype(np.float64)
    test_coords = (
        0.0136 * vt_b["test_s1_r34_coords"]
        + 0.5709 * vt_b["test_s2_r34_coords"]
        + 0.4155 * vt_b["test_s2_cnx_coords"]
    ).astype(np.float64)

    tr_cobb = 0.568 * tr_b["cnx_y_fus"] + 0.432 * tr_b["r34_y_fus"]
    test_cobb = 0.568 * vt_b["test_s2_cnx_fus"] + 0.432 * vt_b["test_s2_r34_fus"]
    tr_c26 = 0.568 * tr_b["cnx_y_c2c6"] + 0.432 * tr_b["r34_y_c2c6"]
    test_c26 = 0.568 * vt_b["test_s2_cnx_c2c6"] + 0.432 * vt_b["test_s2_r34_c2c6"]

    X_tr_clean, _ = extract_rich_biomech_features(tr_coords, tr_cobb, tr_c26)
    X_test, _ = extract_rich_biomech_features(test_coords, test_cobb, test_c26)

    rng = np.random.default_rng(42)
    aug_X, aug_y = [X_tr_clean], [y_tr]
    for _ in range(2):
        noisy_c = tr_coords + rng.normal(0.0, 0.50, size=tr_coords.shape)
        xa, _ = extract_rich_biomech_features(noisy_c, tr_cobb, tr_c26)
        aug_X.append(xa)
        aug_y.append(y_tr)
    X_tr_aug = np.vstack(aug_X)
    y_tr_aug = np.concatenate(aug_y)

    # 1. Exact Multi-Class Linear SHAP trên LogisticRegression(StandardScaler + 26 features)
    sc_lin = StandardScaler().fit(X_tr_aug)
    Z_tr = sc_lin.transform(X_tr_aug)
    Z_test = sc_lin.transform(X_test)
    lr_full = LogisticRegression(C=1.0, max_iter=1500, random_state=42).fit(Z_tr, y_tr_aug)

    # Verify exact additivity of Linear SHAP in log-odds space:
    # log_odds(c, x) = E[log_odds(c)] + sum_j beta[c, j] * (z_j - E[z_j])
    z_bg = Z_tr.mean(axis=0)  # ~0 after StandardScaler
    shap_mc = (Z_test[:, None, :] - z_bg[None, None, :]) * lr_full.coef_[None, :, :]  # (N_test, 4, 26)
    expected_val = lr_full.intercept_ + (lr_full.coef_ @ z_bg)
    logits_recon = expected_val[None, :] + shap_mc.sum(axis=2)
    assert np.allclose(logits_recon, lr_full.decision_function(Z_test), atol=1e-6)

    mean_abs_shap_cls = np.mean(np.abs(shap_mc), axis=0)  # (4, 26)
    mean_abs_shap_all = np.mean(mean_abs_shap_cls, axis=0)  # (26,)

    group_of_idx = {}
    for gname, idxs in FEATURE_GROUPS.items():
        for j in idxs:
            group_of_idx[j] = gname

    shap_rows = []
    for j, fname in enumerate(FEATURE_NAMES_26):
        shap_rows.append({
            "Rank": 0,
            "Feature": fname,
            "Group": group_of_idx[j],
            "Mean |SHAP| Overall": round(float(mean_abs_shap_all[j]), 4),
            "|SHAP| Lordosis": round(float(mean_abs_shap_cls[0, j]), 4),
            "|SHAP| Straight": round(float(mean_abs_shap_cls[1, j]), 4),
            "|SHAP| S-shaped": round(float(mean_abs_shap_cls[2, j]), 4),
            "|SHAP| Kyphosis": round(float(mean_abs_shap_cls[3, j]), 4),
        })
    shap_df = pd.DataFrame(shap_rows).sort_values("Mean |SHAP| Overall", ascending=False).reset_index(drop=True)
    shap_df["Rank"] = np.arange(1, len(shap_df) + 1)

    # 2. Re-run Biomechanical Ensemble (0.25 HGB + 0.75 MLP trained on Train N=3.471 x 3)
    # khi loại bỏ từng nhóm biến giải phẫu
    def _eval_feature_subset(idx_keep: list):
        Xtr_s = X_tr_aug[:, idx_keep]
        Xte_s = X_test[:, idx_keep]
        sc = StandardScaler().fit(Xtr_s)

        hgb = HistGradientBoostingClassifier(
            max_iter=260, max_depth=4, learning_rate=0.045, l2_regularization=2.5,
            min_samples_leaf=24, random_state=42,
        ).fit(Xtr_s, y_tr_aug)
        mlp = MLPClassifier(
            hidden_layer_sizes=(64, 32), alpha=0.8, max_iter=500,
            early_stopping=True, n_iter_no_change=20, random_state=42,
        ).fit(sc.transform(Xtr_s), y_tr_aug)

        p_te = 0.225 * hgb.predict_proba(Xte_s) + 0.775 * mlp.predict_proba(sc.transform(Xte_s))
        pred = np.argmax(p_te, axis=1)
        acc = float(accuracy_score(y_test, pred) * 100.0)
        f1_per = f1_score(y_test, pred, average=None, labels=[0, 1, 2, 3]) * 100.0
        auc = float(roc_auc_score(y_test, p_te, multi_class="ovr", average="macro") * 100.0)
        return {
            "acc": acc,
            "mf1": float(f1_per.mean()),
            "kappa": float(cohen_kappa_score(y_test, pred)),
            "auc": auc,
            "f1_lor": float(f1_per[0]),
            "f1_str": float(f1_per[1]),
            "f1_s": float(f1_per[2]),
            "f1_kyp": float(f1_per[3]),
        }

    all_idx = list(range(26))
    ablation_configs = [
        ("0. Full 26 Biomech Features (Baseline)", all_idx),
        ("Drop G6: Chord Deviations, Ishihara & Sigmoid Cross (6)", [i for i in all_idx if i not in FEATURE_GROUPS["G6_Chord_Sigmoid"]]),
        ("Drop G5: Regional Arches C2–C4/C4–C7 & Opposition (5)", [i for i in all_idx if i not in FEATURE_GROUPS["G5_Regional_Arches"]]),
        ("Drop G4: 5 Inter-Segmental Angles C2–C3..C6–C7 (5)", [i for i in all_idx if i not in FEATURE_GROUPS["G4_InterSegmental"]]),
        ("Drop G3: 6 Mean-Centered Endplate Tilts (6)", [i for i in all_idx if i not in FEATURE_GROUPS["G3_Endplate_Tilts"]]),
        ("Drop G2: C2–C6 Surrogate Angle Features (2)", [i for i in all_idx if i not in FEATURE_GROUPS["G2_Surrogate_C2C6"]]),
        ("Drop G1: Global C2–C7 Cobb Angle Features (2)", [i for i in all_idx if i not in FEATURE_GROUPS["G1_Global_Cobb"]]),
        ("Drop G5 + G6: No Inflection / No Chord Geometry (11)", [i for i in all_idx if i not in (FEATURE_GROUPS["G5_Regional_Arches"] + FEATURE_GROUPS["G6_Chord_Sigmoid"])]),
        ("Only G1: Global C2–C7 Cobb Only (2 features)", FEATURE_GROUPS["G1_Global_Cobb"]),
    ]

    abl_rows = []
    base_res = None
    for cfg_name, idx_keep in ablation_configs:
        r = _eval_feature_subset(idx_keep)
        if base_res is None:
            base_res = r
        abl_rows.append({
            "Feature Ablation Setting": cfg_name,
            "N Features": len(idx_keep),
            "Test Acc (%)": round(r["acc"], 2),
            "ΔAcc (%)": round(r["acc"] - base_res["acc"], 2),
            "Macro-F1 (%)": round(r["mf1"], 2),
            "ΔMacro-F1 (%)": round(r["mf1"] - base_res["mf1"], 2),
            "F1 S-shaped (%)": round(r["f1_s"], 2),
            "ΔF1 S-shaped (%)": round(r["f1_s"] - base_res["f1_s"], 2),
            "Macro AUC (%)": round(r["auc"], 2),
            "Kappa": round(r["kappa"], 4),
        })

    return {
        "shap_26_df": shap_df,
        "group_ablation_df": pd.DataFrame(ablation_configs[0:1]) if False else pd.DataFrame(abl_rows),
        "lr_full_test_acc": round(float(accuracy_score(y_test, lr_full.predict(Z_test)) * 100.0), 2),
    }


def plot_fig29_shap_and_ablation(reg_out: dict, morph_out: dict, figures_dir: str):
    """Vẽ Hình 29 (1x3, 300 DPI): Giá trị SHAP & Thực nghiệm loại bỏ thành phần / nhóm biến."""
    apply_vn_mpl_style()
    fig, axes = plt.subplots(1, 3, figsize=(20.6, 6.4))

    # Khung A: Giá trị |SHAP| chính xác & MAE khi loại từng thành phần/giai đoạn
    ax = axes[0]
    cas_df = reg_out["cascade_df"]
    short_scen = [
        "Đầy đủ Thác\n(Cả 5 nhánh)", "Bỏ T11\nToàn ảnh", "Bỏ GĐ1\nResNet-34",
        "Bỏ GĐ1\nConvNeXt", "Bỏ GĐ2\nResNet-34", "Bỏ GĐ2\nConvNeXt",
        "Bỏ toàn bộ\nGĐ2 Zoom!", "Bỏ toàn bộ\nGĐ1 Anat", "Chỉ giữ\nGĐ2 Zoom"
    ]
    maes = cas_df["Test MAE (°)"].values
    cols = ["#059669"] + ["#0284c7"] * 5 + ["#e11d48", "#f59e0b", "#10b981"]
    x = np.arange(len(maes))
    bars = ax.bar(x, maes, width=0.62, color=cols, alpha=0.90)
    for bar, v in zip(bars, maes):
        ax.text(bar.get_x() + bar.get_width() * 0.5, v + 0.012, f"{v:.3f}°", ha="center", va="bottom", fontsize=7.6, fontweight="bold", rotation=0)
    ax.axhline(maes[0], color="#059669", linestyle="--", linewidth=1.1, alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(short_scen, fontsize=7.7, fontweight="bold", rotation=22, ha="right")
    ax.set_ylim(2.00, max(maes) + 0.09)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.set_ylabel("MAE Kiểm thử Độc lập (°)", fontsize=10.3, fontweight="bold")
    delta_s2 = float(cas_df.loc[cas_df["Ablation Scenario"].str.contains("Entire Stage-2"), "ΔMAE vs Full (°)"].iloc[0])
    ax.set_title(f"(A) Thực nghiệm Loại bỏ Thành phần Mô hình thác\nBỏ GĐ2 Phóng đại làm MAE nhảy vọt ({delta_s2:+.3f}°)", fontsize=11.0, fontweight="bold", pad=10)

    # Hộp giá trị SHAP can thiệp chính xác
    shap_txt = "\n".join(
        f"{lbl}: w={w:.3f}, |SHAP|={s:.2f}°"
        for lbl, w, s in zip(["T11 Toàn", "GĐ1 R34", "GĐ1 CNX", "GĐ2 R34", "GĐ2 CNX"], reg_out["cascade_weights"], reg_out["cascade_shap"])
    )
    ax.text(0.03, 0.97, "|SHAP| tuyến tính (Tham chiếu Thẩm định):\n" + shap_txt, transform=ax.transAxes, ha="left", va="top", fontsize=7.4,
            bbox=dict(boxstyle="round,pad=0.32", fc="#f8fafc", ec="#94a3b8", alpha=0.94))

    # Khung B: 12 Đặc trưng Cơ sinh học hàng đầu theo |SHAP| đa lớp
    ax = axes[1]
    top12 = morph_out["shap_26_df"].head(12).iloc[::-1].reset_index(drop=True)
    y_pos = np.arange(len(top12))
    c_lor = top12["|SHAP| Lordosis"].values
    c_str = top12["|SHAP| Straight"].values
    c_s = top12["|SHAP| S-shaped"].values
    c_kyp = top12["|SHAP| Kyphosis"].values

    ax.barh(y_pos, c_lor, color="#0284c7", height=0.68, label="Ưỡn cổ")
    ax.barh(y_pos, c_str, left=c_lor, color="#10b981", height=0.68, label="Thẳng cổ")
    ax.barh(y_pos, c_s, left=c_lor + c_str, color="#f59e0b", height=0.68, label="Cong chữ S")
    ax.barh(y_pos, c_kyp, left=c_lor + c_str + c_s, color="#e11d48", height=0.68, label="Gù cổ")
    totals = c_lor + c_str + c_s + c_kyp
    for yp, tot in zip(y_pos, totals):
        ax.text(tot + 0.08, yp, f"{tot / 4.0:.2f}", va="center", ha="left", fontsize=8.0, fontweight="bold", color="#0f172a")

    ax.set_yticks(y_pos)
    ax.set_yticklabels([tr_feature(f) for f in top12["Feature"]], fontsize=8.4, fontweight="bold")
    ax.set_xlim(0, max(totals) * 1.15)
    ax.grid(axis="x", linestyle=":", alpha=0.4)
    ax.set_xlabel("Tổng |SHAP| TB các lớp (Đóng góp Log-Odds)", fontsize=10.0, fontweight="bold")
    ax.set_title(f"(B) 12 Đặc trưng Cơ sinh học Hàng đầu (SHAP Đa lớp)\nĐộ chính xác LogReg = {morph_out['lr_full_test_acc']:.2f}% | Số phải = TB |SHAP|", fontsize=11.0, fontweight="bold", pad=10)
    ax.legend(loc="lower right", fontsize=8.3, frameon=True, framealpha=0.92)

    # Khung C: Loại bỏ từng nhóm biến (Độ chính xác & F1 Cong chữ S)
    ax = axes[2]
    abl_df = morph_out["group_ablation_df"]
    short_abl = [
        "Đủ 26\nbiến", "Bỏ G6\n(Dây cung)", "Bỏ G5\n(Cung vùng)", "Bỏ G4\n(Liên đốt)",
        "Bỏ G3\n(Bản đáy)", "Bỏ G2\n(C2–C6)", "Bỏ G1\n(Toàn cục)",
        "Bỏ\nG5+G6", "Chỉ G1\n(2 biến)"
    ]
    xa = np.arange(len(abl_df))
    w_b = 0.36
    b_acc = ax.bar(xa - w_b * 0.5, abl_df["Test Acc (%)"], width=w_b, color="#0f4c81", label="Độ chính xác 4 lớp (%)")
    b_fs = ax.bar(xa + w_b * 0.5, abl_df["F1 S-shaped (%)"], width=w_b, color="#f59e0b", label="F1 Cong chữ S (%)")

    for bar in b_acc:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() * 0.5, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#0f4c81")
    for bar in b_fs:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() * 0.5, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#b45309")

    ax.axhline(abl_df.iloc[0]["Test Acc (%)"], color="#0f4c81", linestyle="--", linewidth=0.9, alpha=0.6)
    ax.set_xticks(xa)
    ax.set_xticklabels(short_abl, fontsize=7.8, fontweight="bold", rotation=20, ha="right")
    ax.set_ylim(0, 96)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.set_ylabel("Điểm trên Tập Kiểm thử (%)", fontsize=10.3, fontweight="bold")
    ax.set_title("(C) Chạy lại Mô hình Khi Loại Nhóm Biến (HGB+MLP, N=748)\nBỏ Dây cung & Điểm uốn (G5+G6) làm Sập F1 Chữ S", fontsize=11.0, fontweight="bold", pad=10)
    ax.legend(loc="upper right", fontsize=8.3, frameon=True, framealpha=0.92)

    fig.tight_layout(w_pad=2.2)
    out_png = os.path.join(figures_dir, "fig29_bonus_shap_and_feature_ablation.png")
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Đã lưu {out_png}", flush=True)


def main():
    tables_dir = os.path.join(BASE_DIR, "outputs", "tables")
    logs_dir = os.path.join(BASE_DIR, "outputs", "logs")
    figures_dir = os.path.join(BASE_DIR, "outputs", "figures")
    roi_dir = os.path.join(BASE_DIR, "data", "raw", "cache_roi_week7")

    train_df = pd.read_csv(os.path.join(BASE_DIR, "data", "processed", "train.csv")).reset_index(drop=True)
    val_df = pd.read_csv(os.path.join(BASE_DIR, "data", "processed", "val.csv")).reset_index(drop=True)
    test_df = pd.read_csv(os.path.join(BASE_DIR, "data", "processed", "test.csv")).reset_index(drop=True)

    tr_z = np.load(os.path.join(roi_dir, "stage2_train_morph_week8.npz"), allow_pickle=True)
    vt_z = np.load(os.path.join(roi_dir, "stage2_val_test_tta3_week8.npz"), allow_pickle=True)
    tr_b = {k: tr_z[k] for k in tr_z.files}
    vt_b = {k: vt_z[k] for k in vt_z.files}

    reg_out = run_regression_shap_and_ablation(val_df, test_df, vt_b)
    morph_out = run_morphology_shap_and_group_ablation(tr_b, vt_b, train_df, val_df, test_df)

    export_table(
        reg_out["holistic_df"], tables_dir, "table25c_bonus_holistic_shap_loo",
        "Table 25C: Exact Interventional SHAP & Leave-One-Out on 5-Arch Holistic Linear Stack (Test N=748)",
        "Exact Interventional SHAP and Leave-One-Out on 5-Arch Holistic Stack", "tab:bonus_holistic_shap",
    )
    export_table(
        reg_out["cascade_df"], tables_dir, "table25b_bonus_cascade_shap_loo",
        "Table 25B: Exact Interventional SHAP & Stage/Component Removal on Multi-Stage Cascade (Test N=748)",
        "Exact Interventional SHAP and Stage Removal on Multi-Stage Cascade", "tab:bonus_cascade_shap",
    )
    export_table(
        morph_out["shap_26_df"], tables_dir, "table25d_bonus_26biomech_shap_ranks",
        "Table 25D: Exact Multi-Class Interventional SHAP Ranking of All 26 Biomechanical Features (Test N=748)",
        "Multi-Class Interventional SHAP Ranking of 26 Biomechanical Features", "tab:bonus_biomech_shap",
    )
    export_table(
        morph_out["group_ablation_df"], tables_dir, "table25_bonus_shap_feature_ablation",
        "Table 25A: Feature-Group Removal Ablation on 4-Class Cervical Morphology (HGB+MLP, Train -> Test N=748)",
        "Feature-Group Removal Ablation on 4-Class Cervical Morphology", "tab:bonus_feature_ablation",
    )

    plot_fig29_shap_and_ablation(reg_out, morph_out, figures_dir)

    summary = {
        "holistic_base_mae": reg_out["holistic_base_mae"],
        "holistic_rows": reg_out["holistic_df"].to_dict(orient="records"),
        "cascade_rows": reg_out["cascade_df"].to_dict(orient="records"),
        "top10_biomech_shap": morph_out["shap_26_df"].head(10).to_dict(orient="records"),
        "feature_ablation_rows": morph_out["group_ablation_df"].to_dict(orient="records"),
        "logreg_26_test_acc_pct": morph_out["lr_full_test_acc"],
    }
    sum_path = os.path.join(logs_dir, "bonus_shap_ablation_summary.json")
    with open(sum_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== TABLE 25C (HOLISTIC 5-ARCH SHAP & LOO) ===")
    print(reg_out["holistic_df"].to_string(index=False))
    print("\n=== TABLE 25B (CASCADE SHAP & STAGE/COMPONENT ABLATION) ===")
    print(reg_out["cascade_df"].to_string(index=False))
    print("\n=== TABLE 25D (TOP 12 BIOMECHANICAL FEATURES EXACT MULTI-CLASS |SHAP|) ===")
    print(morph_out["shap_26_df"].head(12).to_string(index=False))
    print("\n=== TABLE 25A (FEATURE-GROUP REMOVAL ABLATION ON 4-CLASS MORPHOLOGY) ===")
    print(morph_out["group_ablation_df"].to_string(index=False))


if __name__ == "__main__":
    main()
