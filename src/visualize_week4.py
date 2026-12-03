"""
Module Trực quan hóa Thống kê Y sinh Tuần 4 (DPI 300) trên Tập Test Độc lập (N = 748):
- Hình 10: Biểu đồ Tương đồng Bland-Altman & Phân bố Sai biệt Đo lường
- Hình 11: Hồi quy Tương đương Passing-Bablok / Deming & Đường cong Sai số Tích lũy (CED)
- Hình 12: Phân bố Sai số theo Hình thái Độ cong & Biểu đồ Forest Giới hạn Tương đồng 12 Phân nhóm
"""

import os
import numpy as np
import pandas as pd
import scipy.stats as stats
import matplotlib.pyplot as plt
import seaborn as sns


CURVATURE_PALETTE = {
    "Lordosis": "#2b5c8f",
    "Straight": "#e07a5f",
    "Kyphosis": "#d62828",
    "S-shaped": "#2a9d8f",
}


def plot_bland_altman_week4(
    pred_df: pd.DataFrame,
    ba_stats: dict,
    icc_stats: dict,
    model_title: str,
    output_figures_dir: str,
):
    """Hình 10: Phân tích tương đồng Bland-Altman & phân bố sai biệt AI - Bác sĩ trên tập Test."""
    os.makedirs(output_figures_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.2))

    y_true = pred_df["y_true"].values
    y_pred = pred_df["y_pred"].values
    mean_vals = 0.5 * (y_true + y_pred)
    diffs = y_pred - y_true

    # Panel A: Bland-Altman Plot
    ax0 = axes[0]
    plot_df = pred_df.copy()
    plot_df["mean_cobb"] = mean_vals
    plot_df["diff_cobb"] = diffs

    sns.scatterplot(
        data=plot_df,
        x="mean_cobb",
        y="diff_cobb",
        hue="curvature_type",
        palette=CURVATURE_PALETTE,
        alpha=0.72,
        s=36,
        edgecolor="white",
        linewidth=0.35,
        ax=ax0,
    )

    x_min, x_max = mean_vals.min() - 3.0, mean_vals.max() + 14.0
    ax0.set_xlim(x_min, x_max)

    # Dải 95% CI cho Bias và LoA
    ax0.axhspan(ba_stats["bias_ci_low"], ba_stats["bias_ci_high"], color="#1d3557", alpha=0.14)
    ax0.axhspan(ba_stats["loa_high_ci_low"], ba_stats["loa_high_ci_high"], color="#d62828", alpha=0.12)
    ax0.axhspan(ba_stats["loa_low_ci_low"], ba_stats["loa_low_ci_high"], color="#d62828", alpha=0.12)

    ax0.axhline(0.0, color="#6c757d", linestyle=":", linewidth=1.1)
    ax0.axhline(ba_stats["bias"], color="#1d3557", linestyle="-", linewidth=2.0, label=f"Mean Bias = {ba_stats['bias']:+.2f}°")
    ax0.axhline(ba_stats["loa_high"], color="#d62828", linestyle="--", linewidth=1.8, label=f"±1.96 SD (95% LoA)")
    ax0.axhline(ba_stats["loa_low"], color="#d62828", linestyle="--", linewidth=1.8)
    ax0.axhline(5.0, color="#2a9d8f", linestyle="-.", linewidth=1.1, alpha=0.8, label="Clinical ±5.0°")
    ax0.axhline(-5.0, color="#2a9d8f", linestyle="-.", linewidth=1.1, alpha=0.8)

    # Xu hướng Proportional Bias
    x_trend = np.linspace(mean_vals.min(), mean_vals.max(), 100)
    y_trend = ba_stats["prop_slope"] * x_trend + ba_stats["prop_intercept"]
    ax0.plot(
        x_trend,
        y_trend,
        color="#f77f00",
        linestyle="-",
        linewidth=1.5,
        alpha=0.85,
        label=f"Trend slope={ba_stats['prop_slope']:+.3f} (p={ba_stats['prop_p']:.3f})",
    )

    # Nhãn giá trị ở lề phải trong biểu đồ
    x_lbl = mean_vals.max() + 2.2
    ax0.text(x_lbl, ba_stats["loa_high"] + 0.45, f"+1.96 SD\n{ba_stats['loa_high']:+.2f}°", color="#d62828", fontsize=8.4, weight="bold", va="bottom")
    ax0.text(
        x_lbl,
        ba_stats["bias"] + 0.55,
        f"Bias {ba_stats['bias']:+.2f}°",
        color="#1d3557",
        fontsize=8.3,
        weight="bold",
        va="bottom",
        bbox=dict(boxstyle="square,pad=0.08", facecolor="white", edgecolor="none", alpha=0.85),
    )
    ax0.text(x_lbl, ba_stats["loa_low"] - 0.45, f"-1.96 SD\n{ba_stats['loa_low']:+.2f}°", color="#d62828", fontsize=8.4, weight="bold", va="top")

    y_lim_abs = max(abs(diffs).max(), abs(ba_stats["loa_low"]), ba_stats["loa_high"]) + 4.8
    ax0.set_ylim(-y_lim_abs, y_lim_abs)
    ax0.set_title("A. Bland-Altman Agreement Plot (AI Predicted vs. Ground Truth)", fontsize=11.5, weight="bold")
    ax0.set_xlabel("Mean of Predicted & Ground-Truth Cobb Angle (degrees °)", fontsize=10.5)
    ax0.set_ylabel("Difference: AI − Ground Truth (degrees °)", fontsize=10.5)
    ax0.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", fontsize=8.0)

    # Panel B: Phân bố sai biệt d = AI - GT
    ax1 = axes[1]
    sns.histplot(diffs, bins=36, stat="density", color="#457b9d", alpha=0.45, edgecolor="white", label="Observed Diffs", ax=ax1)
    sns.kdeplot(diffs, color="#1d3557", linewidth=2.0, label="KDE Curve", ax=ax1)

    grid = np.linspace(diffs.min() - 2.0, diffs.max() + 2.0, 300)
    norm_pdf = stats.norm.pdf(grid, loc=ba_stats["bias"], scale=ba_stats["sd_diff"])
    ax1.plot(grid, norm_pdf, color="#f77f00", linestyle="--", linewidth=1.8, label="Normal Fit N(μ, σ²)")

    ax1.axvline(ba_stats["bias"], color="#1d3557", linestyle="-", linewidth=1.8)
    ax1.axvline(ba_stats["loa_low"], color="#d62828", linestyle="--", linewidth=1.6)
    ax1.axvline(ba_stats["loa_high"], color="#d62828", linestyle="--", linewidth=1.6)
    ax1.axvspan(-5.0, 5.0, color="#a8dadc", alpha=0.22, label="Clinical Window (±5°)")

    y_peak = max(ax1.get_ylim()[1], norm_pdf.max())
    ax1.set_ylim(0, y_peak * 1.28)

    stats_box = (
        f"Test Cohort (N = {ba_stats['n']})\n"
        f"Bias = {ba_stats['bias']:+.3f}° [{ba_stats['bias_ci_low']:+.2f}°, {ba_stats['bias_ci_high']:+.2f}°]\n"
        f"SD Diff = {ba_stats['sd_diff']:.3f}°\n"
        f"95% LoA = [{ba_stats['loa_low']:+.2f}°, {ba_stats['loa_high']:+.2f}°]\n"
        f"SEM = {icc_stats['sem']:.2f}° | MDC95 = {icc_stats['mdc95']:.2f}°\n"
        f"Within 95% LoA: {ba_stats['within_loa_pct']:.1f}%\n"
        f"Within ±5°: {ba_stats['within_5deg_pct']:.1f}% | p(Wilcoxon)={ba_stats['wilcoxon_p']:.3f}"
    )
    ax1.text(
        0.97,
        0.97,
        stats_box,
        transform=ax1.transAxes,
        fontsize=8.3,
        verticalalignment="top",
        horizontalalignment="right",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#cccccc", alpha=0.93),
    )

    ax1.set_title("B. Distribution of Paired Measurement Differences (d = AI − GT)", fontsize=11.5, weight="bold")
    ax1.set_xlabel("Measurement Difference AI − Ground Truth (degrees °)", fontsize=10.5)
    ax1.set_ylabel("Probability Density", fontsize=10.5)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", fontsize=8.3)

    plt.suptitle(
        f"Figure 10: Bland-Altman Reliability & Measurement Error Analysis on Independent Test Set ({model_title})",
        fontsize=12.8,
        weight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out_path = os.path.join(output_figures_dir, "fig10_week4_bland_altman.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Đã xuất Hình 10 (Bland-Altman): {out_path}", flush=True)


def plot_passing_bablok_and_ced(
    pred_df: pd.DataFrame,
    pb_stats: dict,
    deming_stats: dict,
    icc_stats: dict,
    ccc_stats: dict,
    all_models_preds_dict: dict,
    model_title: str,
    output_figures_dir: str,
):
    """Hình 11: Hồi quy Passing-Bablok / Deming & Đường cong sai số tích lũy (CED) trên Test N=748."""
    os.makedirs(output_figures_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.2))

    # Panel A: Passing-Bablok & Deming Regression
    ax0 = axes[0]
    y_true = pred_df["y_true"].values
    y_pred = pred_df["y_pred"].values
    min_v = min(y_true.min(), y_pred.min()) - 3.0
    max_v = max(y_true.max(), y_pred.max()) + 3.0
    xg = np.linspace(min_v, max_v, 200)

    ax0.fill_between(xg, xg - 5.0, xg + 5.0, color="#a8dadc", alpha=0.25, label="Clinical Tolerance (±5°)")
    ax0.plot(xg, xg, color="black", linestyle="--", linewidth=1.6, label="Identity (y = x)")

    sns.scatterplot(
        data=pred_df,
        x="y_true",
        y="y_pred",
        hue="curvature_type",
        palette=CURVATURE_PALETTE,
        alpha=0.68,
        s=34,
        edgecolor="white",
        linewidth=0.35,
        ax=ax0,
    )

    y_pb = pb_stats["slope"] * xg + pb_stats["intercept"]
    y_dem = deming_stats["slope"] * xg + deming_stats["intercept"]
    ax0.plot(xg, y_pb, color="#d62828", linestyle="-", linewidth=2.1, label=f"Passing-Bablok (y={pb_stats['slope']:.3f}x{pb_stats['intercept']:+.2f})")
    ax0.plot(xg, y_dem, color="#f77f00", linestyle="-.", linewidth=1.7, label=f"Deming (y={deming_stats['slope']:.3f}x{deming_stats['intercept']:+.2f})")

    stats_text = (
        f"Model: {model_title} (Test N={len(pred_df)})\n"
        f"ICC(2,1) = {icc_stats['icc2_1']:.4f} [{icc_stats['icc2_1_ci_low']:.3f}, {icc_stats['icc2_1_ci_high']:.3f}]\n"
        f"ICC(3,1) = {icc_stats['icc3_1']:.4f} | Lin's CCC = {ccc_stats['ccc']:.4f}\n"
        f"Passing-Bablok Slope = {pb_stats['slope']:.3f} [{pb_stats['slope_ci_low']:.3f}, {pb_stats['slope_ci_high']:.3f}]\n"
        f"Passing-Bablok Intercept = {pb_stats['intercept']:+.2f}° [{pb_stats['intercept_ci_low']:+.2f}°, {pb_stats['intercept_ci_high']:+.2f}°]\n"
        f"Deming Slope = {deming_stats['slope']:.3f} | Intercept = {deming_stats['intercept']:+.2f}°"
    )
    ax0.text(
        0.03,
        0.97,
        stats_text,
        transform=ax0.transAxes,
        fontsize=8.2,
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#cccccc", alpha=0.94),
    )

    ax0.set_xlim(min_v, max_v)
    ax0.set_ylim(min_v, max_v)
    ax0.set_title("A. Method Equivalence: Passing-Bablok & Deming Regression", fontsize=11.5, weight="bold")
    ax0.set_xlabel("Ground Truth C2-C7 Cobb Angle (degrees °)", fontsize=10.5)
    ax0.set_ylabel("Predicted C2-C7 Cobb Angle (degrees °)", fontsize=10.5)
    ax0.legend(loc="lower right", frameon=True, facecolor="white", fontsize=7.8)

    # Panel B: Cumulative Error Distribution (CED Curve)
    ax1 = axes[1]
    thresholds = np.linspace(0.0, 10.0, 201)
    colors = ["#6c757d", "#457b9d", "#a8dadc", "#f4a261", "#2a9d8f", "#1d3557", "#d62828"]
    linestyles = [":", "--", ":", "-.", "-.", "-", "-"]

    for idx, (m_label, abs_err_arr) in enumerate(all_models_preds_dict.items()):
        cdf = [np.mean(abs_err_arr <= th) * 100.0 for th in thresholds]
        w3 = np.mean(abs_err_arr <= 3.0) * 100.0
        w5 = np.mean(abs_err_arr <= 5.0) * 100.0
        is_ens = "Ensemble" in m_label
        lw = 2.6 if is_ens else 1.7
        ax1.plot(
            thresholds,
            cdf,
            label=f"{m_label} (≤3°:{w3:.1f}%, ≤5°:{w5:.1f}%)",
            color=colors[idx % len(colors)],
            linestyle=linestyles[idx % len(linestyles)],
            linewidth=lw,
            alpha=0.95 if is_ens else 0.82,
        )

    for th_val, th_lbl, y_lbl in [(2.0, "2°", 94.0), (3.0, "3°", 94.0), (5.0, "5° (Clinical)", 60.0)]:
        ax1.axvline(th_val, color="#8d99ae" if th_val < 5 else "#d62828", linestyle="--", linewidth=1.2)
        ax1.text(th_val + 0.12, y_lbl, th_lbl, color="#495057" if th_val < 5 else "#d62828", fontsize=8.8, weight="bold")

    ax1.set_xlim(0.0, 10.0)
    ax1.set_ylim(0.0, 102.0)
    ax1.set_title("B. Cumulative Error Distribution (CED) Curve on Test Set", fontsize=11.5, weight="bold")
    ax1.set_xlabel("Absolute Prediction Error Threshold (degrees °)", fontsize=10.5)
    ax1.set_ylabel("Cumulative Proportion of Test Cases (%)", fontsize=10.5)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.1)

    plt.suptitle(
        "Figure 11: Method Comparison & Cumulative Error Distribution on Independent Test Set (N=748)",
        fontsize=12.8,
        weight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out_path = os.path.join(output_figures_dir, "fig11_week4_passing_bablok_ced.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Đã xuất Hình 11 (Passing-Bablok & CED): {out_path}", flush=True)


def plot_test_subgroups_and_forest(
    pred_df: pd.DataFrame,
    subgroup_df: pd.DataFrame,
    hyp_tests: dict,
    model_title: str,
    output_figures_dir: str,
):
    """Hình 12: Phân bố sai số theo 4 hình thái độ cong & Forest Plot Bias / 95% LoA trên 13 phân nhóm."""
    os.makedirs(output_figures_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(15.8, 6.8), gridspec_kw={"width_ratios": [1.0, 1.15]})

    # Panel A: Boxplot theo 4 nhóm độ cong
    ax0 = axes[0]
    order = ["Straight", "Lordosis", "S-shaped", "Kyphosis"]
    sns.boxplot(
        data=pred_df,
        x="curvature_type",
        y="abs_error",
        hue="curvature_type",
        order=order,
        hue_order=order,
        palette=CURVATURE_PALETTE,
        width=0.52,
        showfliers=True,
        fliersize=3.2,
        legend=False,
        ax=ax0,
    )
    ax0.axhline(5.0, color="#d62828", linestyle="--", linewidth=1.3, label="Clinical Threshold (5.0°)")
    ax0.axhline(3.0, color="#1d3557", linestyle=":", linewidth=1.3, label="Strict Tolerance (3.0°)")

    y_max = pred_df["abs_error"].max()
    for idx, cur in enumerate(order):
        sub_row = subgroup_df[(subgroup_df["Category"] == "Curvature") & (subgroup_df["Subgroup"] == cur)].iloc[0]
        mae_c = sub_row["MAE (°)"]
        w5_c = sub_row["≤ 5° (%)"]
        icc_c = sub_row["ICC(2,1)"]
        ax0.scatter([idx], [mae_c], color="white", edgecolor="black", s=55, zorder=5, label="Mean (MAE)" if idx == 0 else None)
        ax0.text(
            idx,
            y_max * 1.03,
            f"n={int(sub_row['N'])}\nMAE={mae_c:.2f}°\nICC={icc_c:.3f}\n≤5°:{w5_c:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.0,
            weight="bold",
        )

    kw_p = hyp_tests["curvature_kruskal_p"]
    kw_txt = f"Kruskal-Wallis H={hyp_tests['curvature_kruskal_H']:.2f}, p={kw_p:.3f}"
    ax0.set_ylim(-0.3, y_max * 1.44)
    ax0.set_title(f"A. Absolute Error by Curvature Morphology ({kw_txt})", fontsize=11.0, weight="bold")
    ax0.set_xlabel("Cervical Curvature Type", fontsize=10.5)
    ax0.set_ylabel("Absolute Prediction Error |AI − GT| (degrees °)", fontsize=10.5)
    ax0.legend(loc="upper center", ncol=3, frameon=True, facecolor="white", fontsize=8.3)

    # Panel B: Forest Plot Bias & 95% LoA qua Toàn bộ + 12 Phân nhóm
    ax1 = axes[1]
    df_f = subgroup_df.copy().reset_index(drop=True)
    y_pos = np.arange(len(df_f))[::-1]

    ax1.axvspan(-5.0, 5.0, color="#a8dadc", alpha=0.22, label="Clinical ±5° Band")
    ax1.axvline(0.0, color="black", linestyle="--", linewidth=1.2)

    for idx, row in df_f.iterrows():
        yp = y_pos[idx]
        bias = row["Bias (°)"]
        lo = row["LoA Lower (°)"]
        hi = row["LoA Upper (°)"]
        is_overall = row["Subgroup"] == "All Test"
        col = "#d62828" if is_overall else ("#2b5c8f" if abs(bias) < 0.8 else "#e07a5f")
        lw = 2.4 if is_overall else 1.7
        ax1.plot([lo, hi], [yp, yp], color=col, linewidth=lw, alpha=0.88)
        ax1.plot([lo, lo], [yp - 0.18, yp + 0.18], color=col, linewidth=lw)
        ax1.plot([hi, hi], [yp - 0.18, yp + 0.18], color=col, linewidth=lw)
        ax1.scatter([bias], [yp], color=col, marker="D", s=46 if is_overall else 34, zorder=5)

    # Chia nhóm bằng đường ngang mờ
    for sep in [len(df_f) - 1.5, len(df_f) - 5.5, len(df_f) - 7.5, len(df_f) - 9.5]:
        ax1.axhline(sep, color="#dddddd", linestyle="-", linewidth=0.9)

    y_labels = [f"{r['Subgroup']} (n={int(r['N'])})" for _, r in df_f.iterrows()]
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(y_labels, fontsize=8.8)

    min_x = min(df_f["LoA Lower (°)"].min() - 1.5, -10.5)
    max_loA = max(df_f["LoA Upper (°)"].max(), 9.0)
    x_right_col = max_loA + 1.8
    ax1.set_xlim(min_x, max_loA + 11.5)

    ax1.text(x_right_col, len(df_f) - 0.15, "Bias  | MAE  | ≤5°", fontsize=8.2, weight="bold", color="#1d3557")
    for idx, row in df_f.iterrows():
        yp = y_pos[idx]
        ax1.text(
            x_right_col,
            yp,
            f"{row['Bias (°)']:+.2f}° | {row['MAE (°)']:.2f}° | {row['≤ 5° (%)']:.1f}%",
            fontsize=8.0,
            va="center",
            weight="bold" if row["Subgroup"] == "All Test" else "normal",
        )

    ax1.set_ylim(-1.35, len(df_f) + 0.35)
    ax1.set_title("B. Bias & 95% LoA Consistency Across Clinical & Demographic Subgroups", fontsize=11.0, weight="bold")
    ax1.set_xlabel("Measurement Difference AI − GT (Mean Bias ♦ & 95% LoA Bars, °)", fontsize=10.2)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.3)

    plt.suptitle(
        f"Figure 12: Subgroup Reliability & Agreement Consistency on Independent Test Set ({model_title})",
        fontsize=12.8,
        weight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out_path = os.path.join(output_figures_dir, "fig12_week4_test_subgroups_outliers.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Đã xuất Hình 12 (Subgroups & Forest Plot): {out_path}", flush=True)
