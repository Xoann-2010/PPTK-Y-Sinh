"""
Module Trực quan hóa Thống kê Y sinh Tuần 11 (tương ứng mã tuần 4, DPI 300) trên Tập Kiểm thử Độc lập (N = 748):
- Hình 10: Biểu đồ Tương đồng Bland–Altman & Phân bố Sai biệt Đo lường
- Hình 11: Hồi quy Tương đương Passing–Bablok / Deming & Đường cong Sai số Tích lũy (CED)
- Hình 12: Phân bố Sai số theo Hình thái & Biểu đồ Rừng Giới hạn Tương đồng 13 Phân nhóm
"""

import os
import numpy as np
import pandas as pd
import scipy.stats as stats
import matplotlib.pyplot as plt
import seaborn as sns

from vn_plot_i18n import CURV_VN, apply_vn_mpl_style, tr_curv, tr_model, tr_subgroup


CURVATURE_PALETTE = {
    "Lordosis": "#2b5c8f",
    "Straight": "#e07a5f",
    "Kyphosis": "#d62828",
    "S-shaped": "#2a9d8f",
}
CURV_PALETTE_VN = {CURV_VN[k]: v for k, v in CURVATURE_PALETTE.items()}


def plot_bland_altman_week4(
    pred_df: pd.DataFrame,
    ba_stats: dict,
    icc_stats: dict,
    model_title: str,
    output_figures_dir: str,
):
    """Hình 10: Phân tích tương đồng Bland–Altman & phân bố sai biệt AI − Chuẩn vàng trên tập kiểm thử."""
    os.makedirs(output_figures_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")
    apply_vn_mpl_style()
    fig, axes = plt.subplots(1, 2, figsize=(15.2, 6.2))

    y_true = pred_df["y_true"].values
    y_pred = pred_df["y_pred"].values
    mean_vals = 0.5 * (y_true + y_pred)
    diffs = y_pred - y_true
    m_vn = tr_model(model_title)

    # Khung A: Biểu đồ Bland-Altman
    ax0 = axes[0]
    plot_df = pred_df.copy()
    plot_df["mean_cobb"] = mean_vals
    plot_df["diff_cobb"] = diffs
    plot_df["hinh_thai"] = plot_df["curvature_type"].map(CURV_VN)

    sns.scatterplot(
        data=plot_df,
        x="mean_cobb",
        y="diff_cobb",
        hue="hinh_thai",
        palette=CURV_PALETTE_VN,
        alpha=0.72,
        s=36,
        edgecolor="white",
        linewidth=0.35,
        ax=ax0,
    )

    x_min, x_max = mean_vals.min() - 3.0, mean_vals.max() + 14.5
    ax0.set_xlim(x_min, x_max)

    # Dải KTC 95% cho Độ chệch và LoA
    ax0.axhspan(ba_stats["bias_ci_low"], ba_stats["bias_ci_high"], color="#1d3557", alpha=0.14)
    ax0.axhspan(ba_stats["loa_high_ci_low"], ba_stats["loa_high_ci_high"], color="#d62828", alpha=0.12)
    ax0.axhspan(ba_stats["loa_low_ci_low"], ba_stats["loa_low_ci_high"], color="#d62828", alpha=0.12)

    ax0.axhline(0.0, color="#6c757d", linestyle=":", linewidth=1.1)
    ax0.axhline(ba_stats["bias"], color="#1d3557", linestyle="-", linewidth=2.0, label=f"Độ chệch TB = {ba_stats['bias']:+.2f}°")
    ax0.axhline(ba_stats["loa_high"], color="#d62828", linestyle="--", linewidth=1.8, label="±1,96 ĐLC (95% LoA)")
    ax0.axhline(ba_stats["loa_low"], color="#d62828", linestyle="--", linewidth=1.8)
    ax0.axhline(5.0, color="#2a9d8f", linestyle="-.", linewidth=1.1, alpha=0.8, label="Chuẩn lâm sàng ±5,0°")
    ax0.axhline(-5.0, color="#2a9d8f", linestyle="-.", linewidth=1.1, alpha=0.8)

    # Xu hướng sai số tỷ lệ
    x_trend = np.linspace(mean_vals.min(), mean_vals.max(), 100)
    y_trend = ba_stats["prop_slope"] * x_trend + ba_stats["prop_intercept"]
    ax0.plot(
        x_trend,
        y_trend,
        color="#f77f00",
        linestyle="-",
        linewidth=1.5,
        alpha=0.85,
        label=f"Hệ số góc tỷ lệ = {ba_stats['prop_slope']:+.3f} (p={ba_stats['prop_p']:.3f})",
    )

    x_lbl = mean_vals.max() + 2.2
    ax0.text(x_lbl, ba_stats["loa_high"] + 0.45, f"+1,96 ĐLC\n{ba_stats['loa_high']:+.2f}°", color="#d62828", fontsize=8.3, weight="bold", va="bottom")
    ax0.text(
        x_lbl,
        ba_stats["bias"] + 0.55,
        f"Độ chệch {ba_stats['bias']:+.2f}°",
        color="#1d3557",
        fontsize=8.2,
        weight="bold",
        va="bottom",
        bbox=dict(boxstyle="square,pad=0.08", facecolor="white", edgecolor="none", alpha=0.85),
    )
    ax0.text(x_lbl, ba_stats["loa_low"] - 0.45, f"-1,96 ĐLC\n{ba_stats['loa_low']:+.2f}°", color="#d62828", fontsize=8.3, weight="bold", va="top")

    y_lim_abs = max(abs(diffs).max(), abs(ba_stats["loa_low"]), ba_stats["loa_high"]) + 5.0
    ax0.set_ylim(-y_lim_abs, y_lim_abs)
    ax0.set_title("A. Biểu đồ Đồng thuận Bland–Altman (AI Dự đoán vs. Chuẩn vàng)", fontsize=11.3, weight="bold")
    ax0.set_xlabel("Trung bình Góc Cobb Dự đoán & Chuẩn vàng (độ °)", fontsize=10.3)
    ax0.set_ylabel("Sai biệt: AI − Chuẩn vàng (độ °)", fontsize=10.3)
    ax0.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", fontsize=7.8)

    # Khung B: Phân bố sai biệt d = AI - GT
    ax1 = axes[1]
    sns.histplot(diffs, bins=36, stat="density", color="#457b9d", alpha=0.45, edgecolor="white", label="Sai biệt thực nghiệm", ax=ax1)
    sns.kdeplot(diffs, color="#1d3557", linewidth=2.0, label="Đường mật độ KDE", ax=ax1)

    grid = np.linspace(diffs.min() - 2.0, diffs.max() + 2.0, 300)
    norm_pdf = stats.norm.pdf(grid, loc=ba_stats["bias"], scale=ba_stats["sd_diff"])
    ax1.plot(grid, norm_pdf, color="#f77f00", linestyle="--", linewidth=1.8, label="Phân phối chuẩn N(μ, σ²)")

    ax1.axvline(ba_stats["bias"], color="#1d3557", linestyle="-", linewidth=1.8)
    ax1.axvline(ba_stats["loa_low"], color="#d62828", linestyle="--", linewidth=1.6)
    ax1.axvline(ba_stats["loa_high"], color="#d62828", linestyle="--", linewidth=1.6)
    ax1.axvspan(-5.0, 5.0, color="#a8dadc", alpha=0.22, label="Vùng lâm sàng (±5°)")

    y_peak = max(ax1.get_ylim()[1], norm_pdf.max())
    ax1.set_ylim(0, y_peak * 1.28)

    stats_box = (
        f"Tập kiểm thử (N = {ba_stats['n']})\n"
        f"Độ chệch = {ba_stats['bias']:+.3f}° [{ba_stats['bias_ci_low']:+.2f}°, {ba_stats['bias_ci_high']:+.2f}°]\n"
        f"ĐLC sai biệt = {ba_stats['sd_diff']:.3f}°\n"
        f"95% LoA = [{ba_stats['loa_low']:+.2f}°, {ba_stats['loa_high']:+.2f}°]\n"
        f"SEM = {icc_stats['sem']:.2f}° | MDC95 = {icc_stats['mdc95']:.2f}°\n"
        f"Trong 95% LoA: {ba_stats['within_loa_pct']:.1f}%\n"
        f"Trong ±5°: {ba_stats['within_5deg_pct']:.1f}% | p(Wilcoxon)={ba_stats['wilcoxon_p']:.3f}"
    )
    ax1.text(
        0.97,
        0.97,
        stats_box,
        transform=ax1.transAxes,
        fontsize=8.2,
        verticalalignment="top",
        horizontalalignment="right",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#cccccc", alpha=0.93),
    )

    ax1.set_title("B. Phân bố Sai biệt Ghép cặp (d = AI − Chuẩn vàng)", fontsize=11.3, weight="bold")
    ax1.set_xlabel("Sai biệt đo lường AI − Chuẩn vàng (độ °)", fontsize=10.3)
    ax1.set_ylabel("Mật độ xác suất", fontsize=10.3)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", fontsize=8.2)

    plt.suptitle(
        f"Hình 10 (Tuần 11): Phân tích Độ tin cậy & Sai số Đo lường Bland–Altman ({m_vn})",
        fontsize=12.6,
        weight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out_path = os.path.join(output_figures_dir, "fig10_week4_bland_altman.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Đã xuất Hình 10 (Bland–Altman): {out_path}", flush=True)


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
    """Hình 11: Hồi quy Passing–Bablok / Deming & Đường cong sai số tích lũy (CED) trên Kiểm thử N = 748."""
    os.makedirs(output_figures_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")
    apply_vn_mpl_style()
    fig, axes = plt.subplots(1, 2, figsize=(15.2, 6.2))

    # Khung A: Hồi quy Passing-Bablok & Deming
    ax0 = axes[0]
    df_p = pred_df.copy()
    df_p["hinh_thai"] = df_p["curvature_type"].map(CURV_VN)
    y_true = df_p["y_true"].values
    y_pred = df_p["y_pred"].values
    min_v = min(y_true.min(), y_pred.min()) - 3.0
    max_v = max(y_true.max(), y_pred.max()) + 3.0
    xg = np.linspace(min_v, max_v, 200)

    ax0.fill_between(xg, xg - 5.0, xg + 5.0, color="#a8dadc", alpha=0.25, label="Dung sai lâm sàng (±5°)")
    ax0.plot(xg, xg, color="black", linestyle="--", linewidth=1.6, label="Đường đồng nhất (y = x)")

    sns.scatterplot(
        data=df_p,
        x="y_true",
        y="y_pred",
        hue="hinh_thai",
        palette=CURV_PALETTE_VN,
        alpha=0.68,
        s=34,
        edgecolor="white",
        linewidth=0.35,
        ax=ax0,
    )

    y_pb = pb_stats["slope"] * xg + pb_stats["intercept"]
    y_dem = deming_stats["slope"] * xg + deming_stats["intercept"]
    ax0.plot(xg, y_pb, color="#d62828", linestyle="-", linewidth=2.1, label=f"Passing–Bablok (y={pb_stats['slope']:.3f}x{pb_stats['intercept']:+.2f})")
    ax0.plot(xg, y_dem, color="#f77f00", linestyle="-.", linewidth=1.7, label=f"Deming (y={deming_stats['slope']:.3f}x{deming_stats['intercept']:+.2f})")

    m_vn = tr_model(model_title)
    stats_text = (
        f"Mô hình: {m_vn} (Kiểm thử N={len(df_p)})\n"
        f"ICC(2,1) = {icc_stats['icc2_1']:.4f} [{icc_stats['icc2_1_ci_low']:.3f}, {icc_stats['icc2_1_ci_high']:.3f}]\n"
        f"ICC(3,1) = {icc_stats['icc3_1']:.4f} | Lin's CCC = {ccc_stats['ccc']:.4f}\n"
        f"Hệ số góc PB = {pb_stats['slope']:.3f} [{pb_stats['slope_ci_low']:.3f}, {pb_stats['slope_ci_high']:.3f}]\n"
        f"Hệ số chặn PB = {pb_stats['intercept']:+.2f}° [{pb_stats['intercept_ci_low']:+.2f}°, {pb_stats['intercept_ci_high']:+.2f}°]\n"
        f"Hệ số góc Deming = {deming_stats['slope']:.3f} | Chặn = {deming_stats['intercept']:+.2f}°"
    )
    ax0.text(
        0.03,
        0.97,
        stats_text,
        transform=ax0.transAxes,
        fontsize=8.0,
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#cccccc", alpha=0.94),
    )

    ax0.set_xlim(min_v, max_v)
    ax0.set_ylim(min_v, max_v)
    ax0.set_title("A. Hồi quy Tương đương Passing–Bablok & Deming", fontsize=11.3, weight="bold")
    ax0.set_xlabel("Góc Cobb C2–C7 Chuẩn vàng (độ °)", fontsize=10.3)
    ax0.set_ylabel("Góc Cobb C2–C7 Dự đoán (độ °)", fontsize=10.3)
    ax0.legend(loc="lower right", frameon=True, facecolor="white", fontsize=7.6)

    # Khung B: Đường cong sai số tích lũy CED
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
            label=f"{tr_model(m_label)} (≤3°:{w3:.1f}%, ≤5°:{w5:.1f}%)",
            color=colors[idx % len(colors)],
            linestyle=linestyles[idx % len(linestyles)],
            linewidth=lw,
            alpha=0.95 if is_ens else 0.82,
        )

    for th_val, th_lbl, y_lbl in [(2.0, "2°", 94.0), (3.0, "3°", 94.0), (5.0, "5° (Lâm sàng)", 60.0)]:
        ax1.axvline(th_val, color="#8d99ae" if th_val < 5 else "#d62828", linestyle="--", linewidth=1.2)
        ax1.text(th_val + 0.12, y_lbl, th_lbl, color="#495057" if th_val < 5 else "#d62828", fontsize=8.8, weight="bold")

    ax1.set_xlim(0.0, 10.0)
    ax1.set_ylim(0.0, 102.0)
    ax1.set_title("B. Đường cong Sai số Tích lũy (CED) trên Tập Kiểm thử", fontsize=11.3, weight="bold")
    ax1.set_xlabel("Ngưỡng sai số tuyệt đối (độ °)", fontsize=10.3)
    ax1.set_ylabel("Tỷ lệ tích lũy số ca kiểm thử (%)", fontsize=10.3)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", fontsize=7.9)

    plt.suptitle(
        "Hình 11 (Tuần 11): Đối sánh Phương pháp Đo & Phân phối Sai số Tích lũy (Kiểm thử N = 748)",
        fontsize=12.6,
        weight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out_path = os.path.join(output_figures_dir, "fig11_week4_passing_bablok_ced.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Đã xuất Hình 11 (Passing–Bablok & CED): {out_path}", flush=True)


def plot_test_subgroups_and_forest(
    pred_df: pd.DataFrame,
    subgroup_df: pd.DataFrame,
    hyp_tests: dict,
    model_title: str,
    output_figures_dir: str,
):
    """Hình 12: Phân bố sai số theo 4 hình thái & Biểu đồ rừng độ chệch / 95% LoA trên 13 phân nhóm."""
    os.makedirs(output_figures_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")
    apply_vn_mpl_style()
    fig, axes = plt.subplots(1, 2, figsize=(16.0, 6.8), gridspec_kw={"width_ratios": [1.0, 1.15]})

    # Khung A: Biểu đồ hộp theo 4 nhóm hình thái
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
    ax0.axhline(5.0, color="#d62828", linestyle="--", linewidth=1.3, label="Ngưỡng lâm sàng (5,0°)")
    ax0.axhline(3.0, color="#1d3557", linestyle=":", linewidth=1.3, label="Dung sai chặt (3,0°)")

    y_max = pred_df["abs_error"].max()
    for idx, cur in enumerate(order):
        sub_row = subgroup_df[(subgroup_df["Category"] == "Curvature") & (subgroup_df["Subgroup"] == cur)].iloc[0]
        mae_c = sub_row["MAE (°)"]
        w5_c = sub_row["≤ 5° (%)"]
        icc_c = sub_row["ICC(2,1)"]
        ax0.scatter([idx], [mae_c], color="white", edgecolor="black", s=55, zorder=5, label="Trung bình (MAE)" if idx == 0 else None)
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
    kw_txt = f"Kruskal–Wallis H={hyp_tests['curvature_kruskal_H']:.2f}, p={kw_p:.3f}"
    ax0.set_xticks(range(len(order)))
    ax0.set_xticklabels([tr_curv(c) for c in order], fontsize=9.6)
    ax0.set_ylim(-0.3, y_max * 1.44)
    ax0.set_title(f"A. Sai số Tuyệt đối theo Hình thái ({kw_txt})", fontsize=10.8, weight="bold")
    ax0.set_xlabel("Hình thái cột sống cổ", fontsize=10.3)
    ax0.set_ylabel("Sai số tuyệt đối |AI − Chuẩn vàng| (độ °)", fontsize=10.3)
    ax0.legend(loc="upper center", ncol=3, frameon=True, facecolor="white", fontsize=8.1)

    # Khung B: Biểu đồ rừng Độ chệch & 95% LoA qua Toàn bộ + 12 Phân nhóm
    ax1 = axes[1]
    df_f = subgroup_df.copy().reset_index(drop=True)
    y_pos = np.arange(len(df_f))[::-1]

    ax1.axvspan(-5.0, 5.0, color="#a8dadc", alpha=0.22, label="Dải lâm sàng ±5°")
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

    for sep in [len(df_f) - 1.5, len(df_f) - 5.5, len(df_f) - 7.5, len(df_f) - 9.5]:
        ax1.axhline(sep, color="#dddddd", linestyle="-", linewidth=0.9)

    y_labels = [f"{tr_subgroup(r['Subgroup'])} (n={int(r['N'])})" for _, r in df_f.iterrows()]
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(y_labels, fontsize=8.8)

    min_x = min(df_f["LoA Lower (°)"].min() - 1.5, -10.5)
    max_loA = max(df_f["LoA Upper (°)"].max(), 9.0)
    x_right_col = max_loA + 1.8
    ax1.set_xlim(min_x, max_loA + 12.2)

    ax1.text(x_right_col, len(df_f) - 0.15, "Độ chệch | MAE  | ≤5°", fontsize=8.1, weight="bold", color="#1d3557")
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
    ax1.set_title("B. Độ chệch & Giới hạn Tương đồng 95% trên Các Phân nhóm", fontsize=10.8, weight="bold")
    ax1.set_xlabel("Sai biệt AI − Chuẩn vàng (Độ chệch ♦ & thanh 95% LoA, °)", fontsize=10.1)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.3)

    m_vn = tr_model(model_title)
    plt.suptitle(
        f"Hình 12 (Tuần 11): Độ tin cậy Phân nhóm & Tính nhất quán trên Tập Kiểm thử ({m_vn})",
        fontsize=12.6,
        weight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out_path = os.path.join(output_figures_dir, "fig12_week4_test_subgroups_outliers.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Đã xuất Hình 12 (Phân nhóm & Biểu đồ rừng): {out_path}", flush=True)
