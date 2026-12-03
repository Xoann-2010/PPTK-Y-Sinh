"""
Module Trực quan hóa Kết quả Tuần 7 (Hình 21–24, DPI 300):
- Hình 21: Lưới 2x4 minh họa Stage-2 Native-RoI Zoom (tinh chỉnh 23 mốc & ảnh nhỏ Stage-1 RoI Crop).
- Hình 22: Định vị 23 mốc Stage-1 vs Stage-2 Cascade + Tiến hóa MAE Tuần 2->7 + Thẩm định C2-C6.
- Hình 23: Ma trận nhầm lẫn 4 lớp Hình thái + Đường cong ROC đa lớp + Đối sánh F1.
- Hình 24: Độ phủ 95% CQR-Mondrian Split-Conformal & Đường cong Chuyển tuyến Gen-1 (W5) vs Gen-2 (W7).
"""

import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import auc, roc_curve
from sklearn.preprocessing import label_binarize

from dataset_week7 import CURVATURE_CLASSES


def plot_coarse_to_fine_zoom_comparison(case_items: list, output_figures_dir: str):
    """Hình 21: Lưới 2x4 minh họa Stage-2 Native-RoI Zoom (192x192 DSNT) kèm khung Stage-1."""
    os.makedirs(output_figures_dir, exist_ok=True)
    sns.set_theme(style="white")
    fig, axes = plt.subplots(
        2, 4,
        figsize=(17.6, 10.6),
        gridspec_kw={"hspace": 0.22, "wspace": 0.04},
    )

    for idx, item in enumerate(case_items):
        ax = axes[idx // 4, idx % 4]
        ax.imshow(item["roi_gray"], cmap="gray", vmin=0, vmax=255)

        gt_r = item["gt_coords_roi"]
        s1_r = item["s1_coords_roi"]
        s2_r = item["s2_coords_roi"]

        ax.scatter(gt_r[:, 0], gt_r[:, 1], s=28, facecolors="none", edgecolors="#00e5ff", linewidths=1.3, label="GT 23 Landmarks" if idx == 0 else None, zorder=4)
        ax.scatter(s1_r[:, 0], s1_r[:, 1], s=18, c="#ffb703", marker="+", linewidths=1.2, label="Stage-1 Coarse" if idx == 0 else None, zorder=4)
        ax.scatter(s2_r[:, 0], s2_r[:, 1], s=18, c="#ff4d6d", marker="x", linewidths=1.35, label="Stage-2 Zoom-FPN" if idx == 0 else None, zorder=5)

        ax.plot([gt_r[0, 0], gt_r[1, 0]], [gt_r[0, 1], gt_r[1, 1]], color="#06d6a0", linestyle="--", linewidth=1.8, label="GT C2/C7" if idx == 0 else None)
        ax.plot([gt_r[2, 0], gt_r[3, 0]], [gt_r[2, 1], gt_r[3, 1]], color="#06d6a0", linestyle="--", linewidth=1.8)
        ax.plot([s2_r[0, 0], s2_r[1, 0]], [s2_r[0, 1], s2_r[1, 1]], color="#ffd166", linestyle="-", linewidth=2.1, label="Stage-2 C2/C7" if idx == 0 else None)
        ax.plot([s2_r[2, 0], s2_r[3, 0]], [s2_r[2, 1], s2_r[3, 1]], color="#ffd166", linestyle="-", linewidth=2.1)

        # Inset góc trên-phải: ảnh toàn phần Stage-1 kèm khung cắt RoI xanh
        ax_in = ax.inset_axes([0.71, 0.71, 0.27, 0.27])
        ax_in.imshow(item["full_gray"], cmap="gray", vmin=0, vmax=255)
        x0, y0, side = item["roi_box"]
        rect = plt.Rectangle((x0, y0), side, side, fill=False, edgecolor="#06d6a0", linewidth=1.6)
        ax_in.add_patch(rect)
        ax_in.set_xlim(0, 384)
        ax_in.set_ylim(384, 0)
        ax_in.set_xticks([])
        ax_in.set_yticks([])
        for sp in ax_in.spines.values():
            sp.set_edgecolor("#06d6a0")
            sp.set_linewidth(1.2)

        ax.set_xlim(0, 384)
        ax.set_ylim(384, 0)
        col_t = "#d62828" if item["is_outlier"] else "#1e8e4e"
        ax.set_title(item["title"], fontsize=10.2, weight="bold", color=col_t, pad=6)
        ax.text(
            0.03, 0.03,
            f"GT={item['y_true']:+.1f}° | W7={item['y_w7']:+.1f}° (|Err|={item['err_w7']:.2f}°)\n"
            f"MRE384 S1→S2: {item['mre_s1']:.2f}→{item['mre_s2']:.2f}px | Curv={item['pred_curv']}",
            transform=ax.transAxes,
            fontsize=7.6,
            color="white",
            weight="bold",
            va="bottom",
            bbox=dict(boxstyle="round,pad=0.26", facecolor="black", alpha=0.78, edgecolor="none"),
        )
        ax.axis("off")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=5, frameon=True, facecolor="white", fontsize=9.0)
    plt.suptitle(
        "Figure 21: Two-Stage Native-RoI Zoom Cascade (Stage-1 Crop Inset → Stage-2 High-Res 192×192 DSNT, Test N=748)",
        fontsize=12.8,
        weight="bold",
        y=0.985,
    )
    fig.subplots_adjust(left=0.015, right=0.985, top=0.885, bottom=0.02, hspace=0.22, wspace=0.04)
    out_path = os.path.join(output_figures_dir, "fig21_week7_coarse_to_fine_zoom_comparison.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Đã xuất Hình 21 (Coarse-to-Fine Zoom): {out_path}", flush=True)


def plot_grand_progression_and_landmarks(
    table17_df: pd.DataFrame,
    table18_df: pd.DataFrame,
    c26_df: pd.DataFrame,
    output_figures_dir: str,
):
    """Hình 22: MRE Stage-1 vs Stage-2/Cascade + Tiến hóa MAE Tuần 2->7 + C2-C6 Surrogate."""
    os.makedirs(output_figures_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(18.6, 6.0))

    # Panel A: MRE (px @ 384) của Stage-1 vs Stage-2 Dual vs Cascade
    ax0 = axes[0]
    m_all = table17_df["Model"].unique().tolist()
    pick_m = [m_all[0], m_all[3], m_all[4]]  # W6 Stage-1 Dual, W7 Stage-2 Dual, W7 Cascade
    short_m = ["W6 Stage-1 Dual", "W7 Stage-2 Dual", "W7 Cascade (S1+S2)"]
    regs = [("All 23 Landmarks", "All 23"), ("C2 Endplate (0,1)", "C2"), ("C7 Endplate (2,3)", "C7"), ("C7 Endplate | Low C7 Vis", "C7 Low-Vis")]
    cols = ["#457b9d", "#2a9d8f", "#d62828"]
    x = np.arange(len(regs))
    w = 0.25
    mx = 0.0
    for mi, (mf, ms) in enumerate(zip(pick_m, short_m)):
        vals = [float(table17_df[(table17_df["Model"] == mf) & (table17_df["Anatomical Region"] == r[0])]["MRE (px)"].iloc[0]) for r in regs]
        mx = max(mx, max(vals))
        bars = ax0.bar(x + (mi - 1) * w, vals, width=w, color=cols[mi], alpha=0.92, label=ms)
        for b, v in zip(bars, vals):
            ax0.text(b.get_x() + b.get_width() / 2.0, v + 0.04, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6, weight="bold")
    ax0.set_xticks(x)
    ax0.set_xticklabels([r[1] for r in regs], fontsize=9.2)
    ax0.set_ylabel("MRE (px in 384×384 Frame)", fontsize=9.8)
    ax0.set_ylim(0, mx * 1.25)
    ax0.set_title("A. Stage-1 vs. Stage-2 Native Zoom Localization", fontsize=10.8, weight="bold")
    ax0.legend(loc="upper left", frameon=True, facecolor="white", fontsize=8.3)

    # Panel B: Tiến hóa MAE Tuần 2 -> Tuần 7
    ax1 = axes[1]
    prog_specs = [
        ("W2 Baseline: ResNet-34 (Smooth L1)", "W2\nR34"),
        ("W4 Holistic Ensemble (5-Arch + TTA-3)", "W4\nHolistic"),
        ("W6 Stage-1 Dual-AnatFPN (TTA-3)", "W6\nS1-Dual"),
        ("W6 Cross-Paradigm Hybrid (TTA-3)", "W6\nHybrid"),
        ("W7 Stage-2 Dual-ZoomFPN (TTA-3)", "W7\nS2-Zoom"),
        ("W7 Multi-Stage Cascade Ensemble (TTA-3)", "W7\nCascade"),
    ]
    lbls, maes, w5s = [], [], []
    for fk, sk in prog_specs:
        r = table18_df[table18_df["Model / Paradigm"] == fk].iloc[0]
        lbls.append(sk)
        maes.append(float(r["Test MAE (°)"]))
        w5s.append(float(r["≤ 5° (%)"]))
    cb = ["#8d99ae", "#1d3557", "#457b9d", "#2a9d8f", "#f4a261", "#d62828"]
    xb = np.arange(len(lbls))
    bars1 = ax1.bar(xb, maes, width=0.56, color=cb, alpha=0.92)
    ax1.set_xticks(xb)
    ax1.set_xticklabels(lbls, fontsize=8.6)
    ax1.set_ylabel("Independent Test MAE (degrees °)", fontsize=9.8)
    ax1.set_ylim(min(maes) - 0.35, max(maes) + 0.35)
    for b, m_v, w_v in zip(bars1, maes, w5s):
        ax1.text(b.get_x() + b.get_width() / 2.0, m_v + 0.02, f"{m_v:.3f}°\n({w_v:.1f}%)", ha="center", va="bottom", fontsize=7.6, weight="bold")
    ax1.set_title("B. Cross-Week Test MAE & ≤5° Accuracy (Weeks 2→7)", fontsize=10.8, weight="bold")

    # Panel C: C2-C6 Surrogate vs Full C2-C7 Cascade
    ax2 = axes[2]
    subs = [("All Test", "All Test\n(N=748)"), ("High C7 Vis", "High C7 Vis\n(N=374)"), ("Low C7 Vis", "Low C7 Vis\n(N=374)")]
    sur_mae, full_mae, r_vals = [], [], []
    for k_sub, _ in subs:
        row = c26_df[c26_df["Subset"].str.contains(k_sub, regex=False)].iloc[0]
        sur_mae.append(float(row["Surrogate MAE (°)"]))
        full_mae.append(float(row["Full C2-C7 Cascade MAE (°)"]))
        r_vals.append(float(row["Pearson r (C2-C6 vs C2-C7)"]))

    xc = np.arange(len(subs))
    wc = 0.34
    bs = ax2.bar(xc - wc / 2, sur_mae, width=wc, color="#457b9d", alpha=0.90, label="C2–C6→C2–C7 Surrogate")
    bf = ax2.bar(xc + wc / 2, full_mae, width=wc, color="#d62828", alpha=0.90, label="Full C2–C7 Cascade")
    for b, v, rv in zip(bs, sur_mae, r_vals):
        ax2.text(b.get_x() + b.get_width() / 2.0, v + 0.05, f"{v:.2f}°\n(r={rv:.2f})", ha="center", va="bottom", fontsize=7.6, weight="bold", color="#1d3557")
    for b, v in zip(bf, full_mae):
        ax2.text(b.get_x() + b.get_width() / 2.0, v + 0.05, f"{v:.2f}°", ha="center", va="bottom", fontsize=7.8, weight="bold", color="#b81d29")
    ax2.set_xticks(xc)
    ax2.set_xticklabels([s[1] for s in subs], fontsize=9.0)
    ax2.set_ylabel("Test MAE vs. True C2–C7 Cobb (degrees °)", fontsize=9.8)
    ax2.set_ylim(0, max(max(sur_mae), max(full_mae)) * 1.28)
    ax2.set_title("C. Clinical Surrogate C2–C6 vs. Full C2–C7 (C7 Occlusion)", fontsize=10.8, weight="bold")
    ax2.legend(loc="upper left", frameon=True, facecolor="white", fontsize=8.3)

    plt.suptitle(
        "Figure 22: Multi-Stage Cascade Localization, Grand Cross-Week Progression & C2–C6 Validation",
        fontsize=12.8,
        weight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = os.path.join(output_figures_dir, "fig22_week7_grand_progression_and_landmarks.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Đã xuất Hình 22 (Grand Progression): {out_path}", flush=True)


def plot_morphology_confusion_and_roc(
    y_curv_test_idx: np.ndarray,
    probs_cas_test: np.ndarray,
    cm: np.ndarray,
    cls_df: pd.DataFrame,
    output_figures_dir: str,
):
    """Hình 23: Ma trận nhầm lẫn 4 lớp Hình thái + ROC đa lớp + F1 so sánh."""
    os.makedirs(output_figures_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(18.6, 5.8))

    # Panel A: Normalized Confusion Matrix
    ax0 = axes[0]
    cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1.0) * 100.0
    annot = np.empty_like(cm, dtype=object)
    for i in range(4):
        for j in range(4):
            annot[i, j] = f"{cm_norm[i, j]:.1f}%\n({cm[i, j]})"
    sns.heatmap(
        cm_norm,
        annot=annot,
        fmt="",
        cmap="Blues",
        xticklabels=CURVATURE_CLASSES,
        yticklabels=CURVATURE_CLASSES,
        cbar=False,
        annot_kws={"size": 9.0, "weight": "bold"},
        ax=ax0,
    )
    acc = float(cls_df.iloc[-1]["Accuracy (%)"])
    kap = float(cls_df.iloc[-1]["Cohen Kappa"])
    ax0.set_xlabel("Predicted Morphology Class", fontsize=9.8)
    ax0.set_ylabel("Ground-Truth Morphology Class", fontsize=9.8)
    ax0.set_title(f"A. W7 Cascade Confusion Matrix (Acc={acc:.2f}%, κ={kap:.3f})", fontsize=10.6, weight="bold")

    # Panel B: Multi-Class ROC Curves
    ax1 = axes[1]
    y_bin = label_binarize(y_curv_test_idx, classes=[0, 1, 2, 3])
    roc_cols = ["#2a9d8f", "#457b9d", "#f4a261", "#d62828"]
    all_fpr = np.linspace(0, 1, 200)
    mean_tpr = np.zeros_like(all_fpr)
    for c_i, c_name in enumerate(CURVATURE_CLASSES):
        fpr, tpr, _ = roc_curve(y_bin[:, c_i], probs_cas_test[:, c_i])
        roc_auc = auc(fpr, tpr)
        mean_tpr += np.interp(all_fpr, fpr, tpr)
        ax1.plot(fpr, tpr, color=roc_cols[c_i], linewidth=2.0, label=f"{c_name} (AUC = {roc_auc:.3f})")
    mean_tpr /= 4.0
    macro_auc = auc(all_fpr, mean_tpr)
    ax1.plot(all_fpr, mean_tpr, color="black", linestyle=":", linewidth=2.2, label=f"Macro-Avg (AUC = {macro_auc:.3f})")
    ax1.plot([0, 1], [0, 1], color="#cccccc", linestyle="--", linewidth=1.2)
    ax1.set_xlabel("False Positive Rate", fontsize=9.8)
    ax1.set_ylabel("True Positive Rate", fontsize=9.8)
    ax1.set_title("B. One-vs-Rest Multi-Class ROC (Test N=748)", fontsize=10.6, weight="bold")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.3)

    # Panel C: Per-Class F1 Comparison
    ax2 = axes[2]
    f1_cols = ["F1 Lordosis (%)", "F1 Straight (%)", "F1 S-shaped (%)", "F1 Kyphosis (%)"]
    m_lbls = ["Cobb-Only Rule", "Geometric Landmarks", "W7 Cascade Multi-Task"]
    m_colors = ["#8d99ae", "#457b9d", "#d62828"]
    x = np.arange(4)
    w = 0.25
    for mi in range(3):
        vals = [float(cls_df.iloc[mi][fc]) for fc in f1_cols]
        bars = ax2.bar(x + (mi - 1) * w, vals, width=w, color=m_colors[mi], alpha=0.92, label=m_lbls[mi])
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2.0, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.4, weight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(CURVATURE_CLASSES, fontsize=9.2)
    ax2.set_ylabel("Per-Class F1-Score (%)", fontsize=9.8)
    ax2.set_ylim(0, 112.0)
    ax2.set_title("C. Per-Class F1 Score: Cobb Rule vs. W7 Cascade", fontsize=10.6, weight="bold")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.3)

    plt.suptitle(
        "Figure 23: Automated 4-Class Cervical Spine Curvature Diagnosis on Independent Test Set (N=748)",
        fontsize=12.8,
        weight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = os.path.join(output_figures_dir, "fig23_week7_morphology_confusion_and_roc.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Đã xuất Hình 23 (Morphology & ROC): {out_path}", flush=True)


def plot_mondrian_conformal_and_triage(
    table16_w6_df: pd.DataFrame,
    table20_conf_df: pd.DataFrame,
    triage_w5_df: pd.DataFrame,
    triage_w7_df: pd.DataFrame,
    output_figures_dir: str,
):
    """Hình 24: Độ phủ 95% CQR-Mondrian vs W6 + Đường cong Chuyển tuyến Gen-1 (W5) vs Gen-2 (W7)."""
    os.makedirs(output_figures_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(16.6, 6.0))

    # Panel A: 95% Empirical Coverage comparison (W6 Global Adaptive vs W7 CQR-Mondrian)
    ax0 = axes[0]
    w6_95 = table16_w6_df[(table16_w6_df["Nominal Level"] == "95%") & (table16_w6_df["Method"].str.startswith("Adaptive"))]
    w7_95 = table20_conf_df[(table20_conf_df["Nominal Level"] == "95%") & (table20_conf_df["Method"].str.contains("Mondrian"))]
    groups = ["All Test", "Straight", "Lordosis", "S-shaped", "Kyphosis", "Low C7 Vis (<Med)"]
    g_short = ["All Test", "Straight", "Lordosis", "S-shaped", "Kyphosis", "Low C7 Vis"]

    cov6, cov7, wid7 = [], [], []
    for g in groups:
        cov6.append(float(w6_95[w6_95["Subgroup"] == g]["Empirical Coverage (%)"].iloc[0]))
        r7 = w7_95[w7_95["Subgroup"] == g].iloc[0]
        cov7.append(float(r7["Empirical Coverage (%)"]))
        wid7.append(float(r7["Mean Width (°)"]))

    xg = np.arange(len(groups))
    w_b = 0.35
    b6 = ax0.bar(xg - w_b / 2, cov6, width=w_b, color="#8d99ae", alpha=0.90, label="W6 Adaptive Split-Conformal")
    b7 = ax0.bar(xg + w_b / 2, cov7, width=w_b, color="#2a9d8f", alpha=0.92, label="W7 CQR-Mondrian Split-Conformal")
    ax0.axhline(95.0, color="#d62828", linestyle="--", linewidth=1.6, label="Nominal Target (95.0%)")

    for b, c in zip(b6, cov6):
        ax0.text(b.get_x() + b.get_width() / 2.0, c + 0.5, f"{c:.1f}%", ha="center", va="bottom", fontsize=7.8, weight="bold", color="#4a4e69")
    for b, c, wd in zip(b7, cov7, wid7):
        if 92.0 <= c <= 95.1:
            ax0.text(b.get_x() + b.get_width() / 2.0, c - 0.6, f"{c:.1f}%\n(W:{wd:.1f}°)", ha="center", va="top", fontsize=7.6, weight="bold", color="white")
        else:
            ax0.text(b.get_x() + b.get_width() / 2.0, c + 0.5, f"{c:.1f}%\n(W:{wd:.1f}°)", ha="center", va="bottom", fontsize=7.6, weight="bold", color="#1b6b61")

    ax0.set_xticks(xg)
    ax0.set_xticklabels(g_short, fontsize=8.9)
    ax0.set_ylabel("Empirical 95% Coverage (%)", fontsize=9.8)
    ax0.set_ylim(75.0, 108.5)
    ax0.set_title("A. Subgroup 95% Coverage: W6 Adaptive vs. W7 CQR-Mondrian", fontsize=10.6, weight="bold")
    ax0.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.3)

    # Panel B: Gen-1 (W5) vs Gen-2 (W7 Cascade) Referral Curve
    ax1 = axes[1]
    rates = [float(s.replace("%", "")) for s in triage_w7_df["Referral Rate (%)"]]
    mae_w5 = triage_w5_df["Triage MAE (°)"].values
    mae_w7 = triage_w7_df["Retained MAE (°)"].values
    w5_ret_w5 = triage_w5_df["Retained ≤ 5° (%)"].values
    w5_ret_w7 = triage_w7_df["Retained ≤ 5° (%)"].values

    l1, = ax1.plot(rates, mae_w5, marker="s", linestyle="--", linewidth=1.9, color="#457b9d", label="W5 Gen-1 MAE (Holistic Triage)")
    l2, = ax1.plot(rates, mae_w7, marker="o", linewidth=2.4, color="#1d3557", label="W7 Gen-2 MAE (Cascade + Mondrian)")
    ax1.set_xlabel("Proportion of Uncertain Cases Referred to Clinician (%)", fontsize=9.8)
    ax1.set_ylabel("Retained Test MAE (degrees °)", fontsize=9.8, color="#1d3557")
    ax1.tick_params(axis="y", labelcolor="#1d3557")
    ax1.set_xticks(rates)
    ax1.set_ylim(1.86, 2.98)

    for r_v, m_v in zip(rates, mae_w7):
        ax1.text(r_v, m_v - 0.032, f"{m_v:.2f}°", ha="center", va="top", fontsize=7.9, weight="bold", color="#1d3557")

    ax2 = ax1.twinx()
    ax2.grid(False)
    l3, = ax2.plot(rates, w5_ret_w5, marker="^", linestyle="--", linewidth=1.8, color="#f4a261", label="W5 Gen-1 Within ±5° (%)")
    l4, = ax2.plot(rates, w5_ret_w7, marker="D", linewidth=2.4, color="#d62828", label="W7 Gen-2 Within ±5° (%)")
    ax2.set_ylabel("Clinical Acceptance Rate ≤ 5° (%)", fontsize=9.8, color="#d62828")
    ax2.tick_params(axis="y", labelcolor="#d62828")
    ax2.set_ylim(85.8, 99.0)

    for r_v, w_v in zip(rates, w5_ret_w7):
        if abs(r_v - 5.0) < 0.5:
            ax2.text(r_v, w_v - 0.38, f"{w_v:.1f}%", ha="center", va="top", fontsize=7.9, weight="bold", color="#d62828")
        else:
            ax2.text(r_v, w_v + 0.35, f"{w_v:.1f}%", ha="center", va="bottom", fontsize=7.9, weight="bold", color="#d62828")

    lines = [l1, l2, l3, l4]
    ax1.legend(lines, [l.get_label() for l in lines], loc="upper center", ncol=2, frameon=True, facecolor="white", fontsize=7.8)
    ax1.set_title("B. Selective Referral Efficiency: Week 5 Gen-1 vs. Week 7 Gen-2", fontsize=10.6, weight="bold")

    plt.suptitle(
        "Figure 24: CQR-Mondrian Regime-Conditional Conformal & Gen-2 Cascade Referral (Test N=748)",
        fontsize=12.8,
        weight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = os.path.join(output_figures_dir, "fig24_week7_mondrian_conformal_and_triage.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Đã xuất Hình 24 (Mondrian & Triage): {out_path}", flush=True)
