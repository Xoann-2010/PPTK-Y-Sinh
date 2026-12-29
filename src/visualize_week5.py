"""
Module Trực quan hóa Tuần 12 (tương ứng mã tuần 5, DPI 300):
- Hình 13: Lưới Bản đồ nhiệt Chú ý Giải phẫu (LayerCAM & Eigen-CAM) trên 4 hình thái
- Hình 14: Mổ xẻ Định tính & Định lượng Ca Ngoại lai (P_0562, P_3833) vs Ca Chuẩn xác
- Hình 15: Độ bất định Dự đoán & Đường cong Sàng lọc Chuyển tuyến Lâm sàng
- Hình 16: Hiệu chỉnh Hậu xử lý Không Rò rỉ (Thẩm định → Kiểm thử) khử Sai số Tỷ lệ
"""

import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from vn_plot_i18n import apply_vn_mpl_style, tr_case_title, tr_curv, tr_mechanism


def _overlay_cam_on_gray(gray_384: np.ndarray, hmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    gray_rgb = cv2.cvtColor(gray_384, cv2.COLOR_GRAY2RGB).astype(np.float32) / 255.0
    cmap = plt.get_cmap("turbo")(np.clip(hmap, 0.0, 1.0))[:, :, :3].astype(np.float32)
    blend = (1.0 - alpha) * gray_rgb + alpha * cmap
    return np.clip(blend, 0.0, 1.0)


def plot_gradcam_anatomical_grid(
    sample_items: list,
    output_figures_dir: str,
):
    """Hình 13: Lưới 4x4 trực quan hóa bản đồ nhiệt chú ý đối chiếu 23 mốc xương C2–C7."""
    os.makedirs(output_figures_dir, exist_ok=True)
    apply_vn_mpl_style()
    fig, axes = plt.subplots(len(sample_items), 4, figsize=(15.4, 14.8))

    col_titles = [
        "Ảnh X-quang + 23 Mốc Chuẩn vàng (C2–C7)",
        "ResNet-34 (LayerCAM đa tỷ lệ)",
        "ConvNeXt-Tiny (LayerCAM đa tỷ lệ)",
        "ConvNeXt-Tiny (Eigen-CAM Tầng 4)",
    ]

    for r_idx, item in enumerate(sample_items):
        gray = item["gray"]
        lm = item["lm"]
        rx1, ry1, rx2, ry2 = lm["roi_box"]
        pts = lm["pts_arr"]
        c2l, c2r = lm["c2l"], lm["c2r"]
        c7l, c7r = lm["c7l"], lm["c7r"]

        # Cột 0: Ảnh CLAHE + 23 mốc + đường C2/C7
        ax0 = axes[r_idx, 0]
        ax0.imshow(gray, cmap="gray")
        ax0.scatter(pts[:, 0], pts[:, 1], s=14, c="#00f5d4", edgecolors="black", linewidths=0.35, zorder=4)
        ax0.plot([c2l[0], c2r[0]], [c2l[1], c2r[1]], color="#06d6a0", linewidth=2.4, label="Bản đáy C2")
        ax0.plot([c7l[0], c7r[0]], [c7l[1], c7r[1]], color="#ffd166", linewidth=2.4, label="Bản đáy C7")
        ax0.text(
            0.03, 0.96,
            f"{tr_curv(item['curvature'])} ({item['patient_id']})\nChuẩn: {item['y_true']:+.1f}° | AI: {item['y_pred']:+.1f}°",
            transform=ax0.transAxes,
            fontsize=8.6,
            weight="bold",
            color="white",
            va="top",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="black", alpha=0.68, edgecolor="none"),
        )
        ax0.axis("off")

        maps = [
            (item["r34_cam"], item["r34_hit"], item["r34_share"]),
            (item["cnx_cam"], item["cnx_hit"], item["cnx_share"]),
            (item["eig_cam"], item["eig_hit"], item["eig_share"]),
        ]
        for c_idx, (hmap, hit, share) in enumerate(maps, start=1):
            ax = axes[r_idx, c_idx]
            blend = _overlay_cam_on_gray(gray, hmap, alpha=0.45)
            ax.imshow(blend)
            rect = plt.Rectangle((rx1, ry1), rx2 - rx1, ry2 - ry1, fill=False, edgecolor="#00f5d4", linestyle="--", linewidth=1.4)
            ax.add_patch(rect)
            py, px = np.unravel_index(np.argmax(hmap), hmap.shape)
            ax.scatter([px], [py], marker="*", s=110, c="white", edgecolors="black", linewidths=0.6, zorder=5)
            hit_str = "TRÚNG C2–C7" if hit >= 0.5 else "NGOÀI VÙNG"
            ax.text(
                0.03, 0.96,
                f"Đỉnh: {hit_str} | Tỷ trọng vùng: {share:.1f}%",
                transform=ax.transAxes,
                fontsize=8.1,
                weight="bold",
                color="white",
                va="top",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="black", alpha=0.68, edgecolor="none"),
            )
            ax.axis("off")

        if r_idx == 0:
            for c_idx, ct in enumerate(col_titles):
                axes[0, c_idx].set_title(ct, fontsize=10.2, weight="bold", pad=8)

    plt.suptitle(
        "Hình 13 (Tuần 12): Định vị Chú ý Giải phẫu qua 4 Hình thái Cột sống Cổ (Tập Kiểm thử Độc lập)",
        fontsize=12.8,
        weight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    out_path = os.path.join(output_figures_dir, "fig13_week5_gradcam_anatomical_grid.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Đã xuất Hình 13 (Lưới Grad-CAM Giải phẫu): {out_path}", flush=True)


def plot_outlier_case_studies(
    case_items: list,
    output_figures_dir: str,
):
    """Hình 14: Lưới 2x4 phân tích sâu 2 ca ngoại lai cực đại đối chiếu 2 ca khó chuẩn xác."""
    os.makedirs(output_figures_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")
    apply_vn_mpl_style()
    fig, axes = plt.subplots(2, 4, figsize=(16.5, 9.2), gridspec_kw={"height_ratios": [1.35, 1.0]})

    for c_idx, item in enumerate(case_items):
        ax_img = axes[0, c_idx]
        gray = item["gray"]
        lm = item["lm"]
        blend = _overlay_cam_on_gray(gray, item["cnx_cam"], alpha=0.40)
        ax_img.imshow(blend)

        c2l, c2r = lm["c2l"], lm["c2r"]
        c7l, c7r = lm["c7l"], lm["c7r"]
        ax_img.plot([c2l[0], c2r[0]], [c2l[1], c2r[1]], color="#06d6a0", linewidth=2.5, label="Bản đáy C2")
        ax_img.plot([c7l[0], c7r[0]], [c7l[1], c7r[1]], color="#ffd166", linewidth=2.5, label="Bản đáy C7")

        c7_cx = 0.5 * (c7l[0] + c7r[0])
        c7_cy = 0.5 * (c7l[1] + c7r[1])
        circ = plt.Circle((c7_cx, c7_cy), 24, fill=False, edgecolor="#ff4d6d", linestyle="--", linewidth=1.7)
        ax_img.add_patch(circ)

        tag_col = "#d62828" if item["is_outlier"] else "#1e8e4e"
        ax_img.set_title(tr_case_title(item["title"]), fontsize=10.0, weight="bold", color=tag_col, pad=7)
        ax_img.text(
            0.03, 0.04,
            f"Chuẩn={item['y_true']:+.1f}° | TTA-3={item['y_pred_tta']:+.1f}° | |Sai số|={item['abs_error']:.2f}°\n"
            f"Độ rõ C7={item['c7_vis']:.2f} | ĐLC giữa mạng={item['arch_sd']:.2f}°",
            transform=ax_img.transAxes,
            fontsize=7.9,
            color="white",
            weight="bold",
            va="bottom",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="black", alpha=0.72, edgecolor="none"),
        )
        ax_img.axis("off")

        ax_bar = axes[1, c_idx]
        labels = ["R18", "R34", "R50", "EffV2", "ConvNeXt", "TH(Tối ưu)", "TH(TTA)"]
        vals = item["member_preds"] + [item["y_pred_opt"], item["y_pred_tta"]]
        bar_cols = ["#8d99ae", "#457b9d", "#6c757d", "#f4a261", "#2a9d8f", "#1d3557", "#d62828"]

        y_pos = np.arange(len(labels))[::-1]
        bars = ax_bar.barh(y_pos, vals, color=bar_cols, height=0.62, alpha=0.90)
        ax_bar.axvline(item["y_true"], color="black", linestyle="--", linewidth=1.8, label=f"Chuẩn vàng ({item['y_true']:+.1f}°)")
        ax_bar.axvline(0.0, color="#cccccc", linestyle=":", linewidth=1.0)

        all_x = vals + [item["y_true"]]
        xmin, xmax = min(all_x) - 6.0, max(all_x) + 8.5
        ax_bar.set_xlim(xmin, xmax)
        span_x = max(xmax - xmin, 1.0)
        gt_val = float(item["y_true"])
        for bar, v in zip(bars, vals):
            off = 0.6 if v >= 0 else -0.6
            ha = "left" if v >= 0 else "right"
            outside_collides_gt = (
                (v >= 0 and -0.02 * span_x <= (gt_val - v) <= 0.22 * span_x)
                or (v < 0 and -0.02 * span_x <= (v - gt_val) <= 0.22 * span_x)
            )
            if outside_collides_gt and abs(v) >= 6.5:
                anchor_x = max(xmin, 0.0) if v >= 0 else min(xmax, 0.0)
                in_x = anchor_x + (0.04 * span_x if v >= 0 else -0.04 * span_x)
                ax_bar.text(
                    in_x,
                    bar.get_y() + bar.get_height() / 2.0,
                    f"{v:+.1f}°",
                    va="center",
                    ha="left" if v >= 0 else "right",
                    fontsize=7.6,
                    weight="bold",
                    color="white",
                )
            else:
                ax_bar.text(v + off, bar.get_y() + bar.get_height() / 2.0, f"{v:+.1f}°", va="center", ha=ha, fontsize=7.8, weight="bold")

        ax_bar.set_yticks(y_pos)
        ax_bar.set_yticklabels(labels, fontsize=8.2)
        ax_bar.set_xlabel("Góc Cobb dự đoán (độ °)", fontsize=9.0)
        ax_bar.set_title(tr_mechanism(item["mechanism"]), fontsize=8.3, weight="bold", color="#2e2e2e")
        ax_bar.legend(loc="lower right", frameon=True, facecolor="white", fontsize=7.6)

    plt.suptitle(
        "Hình 14 (Tuần 12): Kiểm toán Định tính & Đa mô hình các Ca Ngoại lai vs. Ca Khó Chính xác",
        fontsize=12.8,
        weight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    out_path = os.path.join(output_figures_dir, "fig14_week5_outlier_audit_cases.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Đã xuất Hình 14 (Phân tích ca ngoại lai): {out_path}", flush=True)


def plot_uncertainty_and_referral(
    pred_df: pd.DataFrame,
    sigma_total: np.ndarray,
    triage_score: np.ndarray,
    unc_stats: dict,
    referral_df: pd.DataFrame,
    output_figures_dir: str,
):
    """Hình 15: Độ bất định dự đoán theo tầng sai số & Đường cong Sàng lọc Chuyển tuyến."""
    os.makedirs(output_figures_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")
    apply_vn_mpl_style()
    fig, axes = plt.subplots(1, 2, figsize=(15.2, 5.8))

    # Khung A: Phân bố độ bất định theo 3 tầng sai số lâm sàng
    ax0 = axes[0]
    df_u = pd.DataFrame({
        "sigma_total": sigma_total,
        "abs_error": pred_df["abs_error"].values,
    })
    bins = [-0.1, 3.0, 5.0, 100.0]
    labels = ["Chuẩn chặt (≤ 3°)", "Giáp ranh (3°–5°)", "Vượt ngưỡng (> 5°)"]
    df_u["error_tier"] = pd.cut(df_u["abs_error"], bins=bins, labels=labels)
    pal = {"Chuẩn chặt (≤ 3°)": "#2a9d8f", "Giáp ranh (3°–5°)": "#f4a261", "Vượt ngưỡng (> 5°)": "#d62828"}

    sns.boxplot(
        data=df_u,
        x="error_tier",
        y="sigma_total",
        hue="error_tier",
        order=labels,
        hue_order=labels,
        palette=pal,
        width=0.50,
        showfliers=True,
        fliersize=3.2,
        legend=False,
        ax=ax0,
    )

    y_top = float(df_u["sigma_total"].max())
    for idx, lbl in enumerate(labels):
        sub = df_u.loc[df_u["error_tier"] == lbl, "sigma_total"].values
        ax0.scatter([idx], [np.mean(sub)], color="white", edgecolor="black", s=55, zorder=5, label="Độ bất định TB" if idx == 0 else None)
        ax0.text(
            idx,
            y_top * 1.03,
            f"n={len(sub)}\nTB={np.mean(sub):.2f}°\nTr.vị={np.median(sub):.2f}°",
            ha="center",
            va="bottom",
            fontsize=8.2,
            weight="bold",
        )

    def _fmt_p(p: float) -> str:
        return "p<0.0001" if p < 1e-4 else f"p={p:.4f}"

    ax0.set_ylim(0, y_top * 1.33)
    ax0.set_title("A. Độ bất định Nhận thức theo Tầng Sai số Lâm sàng", fontsize=11.1, weight="bold")
    ax0.set_xlabel("Tầng độ chính xác trên tập kiểm thử", fontsize=10.3)
    ax0.set_ylabel("Độ lệch chuẩn bất định Tổ hợp + TTA (độ °)", fontsize=10.3)
    ax0.text(
        0.03, 0.97,
        f"Vượt ngưỡng vs Đạt chuẩn (>5° vs ≤5°):\n"
        f"  ĐLC nhận thức: Spearman r={unc_stats['spearman_total_r']:+.3f} ({_fmt_p(unc_stats['spearman_total_p'])}), MW {_fmt_p(unc_stats['mannwhitney_sigma_p'])}\n"
        f"  Điểm chuyển tuyến: r={unc_stats['spearman_triage_r']:+.3f} ({_fmt_p(unc_stats['spearman_triage_p'])}), MW {_fmt_p(unc_stats['mannwhitney_triage_p'])}",
        transform=ax0.transAxes,
        fontsize=7.9,
        va="top",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="white", edgecolor="#cccccc", alpha=0.92),
    )

    # Khung B: Đường cong Sàng lọc Chuyển tuyến (trục kép)
    ax1 = axes[1]
    rates = [float(s.replace("%", "")) for s in referral_df["Referral Rate (%)"]]
    mae_tri = referral_df["Triage MAE (°)"].values
    mae_pure = referral_df["Pure-SD MAE (°)"].values
    w5_ret = referral_df["Retained ≤ 5° (%)"].values

    l1, = ax1.plot(rates, mae_tri, marker="o", linewidth=2.3, color="#1d3557", label="MAE giữ lại (Chuyển tuyến tổng hợp)")
    l2, = ax1.plot(rates, mae_pure, marker="s", linestyle="--", linewidth=1.8, color="#457b9d", label="MAE giữ lại (ĐLC thuần)")
    ax1.set_xlabel("Tỷ lệ ca bất định chuyển bác sĩ kiểm tra (%)", fontsize=10.3)
    ax1.set_ylabel("MAE Kiểm thử phần giữ lại (độ °)", fontsize=10.3, color="#1d3557")
    ax1.tick_params(axis="y", labelcolor="#1d3557")
    ax1.set_xticks(rates)
    ax1.set_ylim(2.26, 2.80)

    ax2 = ax1.twinx()
    ax2.grid(False)
    l3, = ax2.plot(rates, w5_ret, marker="D", linewidth=2.3, color="#d62828", label="Tỷ lệ giữ lại đạt ≤ 5° (%)")
    ax2.set_ylabel("Tỷ lệ đạt chuẩn lâm sàng ≤ 5° (%)", fontsize=10.3, color="#d62828")
    ax2.tick_params(axis="y", labelcolor="#d62828")
    ax2.set_ylim(87.2, 93.2)

    for r_v, m_v, w_v in zip(rates, mae_tri, w5_ret):
        if r_v <= 10.0:
            ax1.text(r_v, m_v + 0.022, f"{m_v:.2f}°", ha="center", va="bottom", fontsize=8.0, color="#1d3557", weight="bold")
            ax2.text(r_v, w_v - 0.30, f"{w_v:.1f}%", ha="center", va="top", fontsize=8.0, color="#d62828", weight="bold")
        else:
            ax1.text(r_v, m_v - 0.024, f"{m_v:.2f}°", ha="center", va="top", fontsize=8.0, color="#1d3557", weight="bold")
            ax2.text(r_v, w_v + 0.28, f"{w_v:.1f}%", ha="center", va="bottom", fontsize=8.0, color="#d62828", weight="bold")

    lines = [l1, l2, l3]
    lbls = [l.get_label() for l in lines]
    ax1.legend(lines, lbls, loc="upper center", frameon=True, facecolor="white", fontsize=8.1)
    ax1.set_title("B. Đường cong Sàng lọc Chuyển tuyến Chọn lọc (Độ bao phủ – Rủi ro)", fontsize=11.1, weight="bold")

    plt.suptitle(
        "Hình 15 (Tuần 12): Định lượng Độ bất định & Phác đồ Chuyển tuyến Bác sĩ (Kiểm thử N = 748)",
        fontsize=12.6,
        weight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out_path = os.path.join(output_figures_dir, "fig15_week5_uncertainty_and_referral.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Đã xuất Hình 15 (Bất định & Chuyển tuyến): {out_path}", flush=True)


def plot_posthoc_calibration(
    test_y_true: np.ndarray,
    raw_pred: np.ndarray,
    pb_cal_pred: np.ndarray,
    cal_summary: dict,
    table12_df: pd.DataFrame,
    output_figures_dir: str,
):
    """Hình 16: Khử Sai số tỷ lệ & So sánh KTC 95% hệ số góc/chặn Passing–Bablok sau hiệu chỉnh."""
    os.makedirs(output_figures_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")
    apply_vn_mpl_style()
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 5.6), gridspec_kw={"width_ratios": [1.45, 0.85, 0.85]})

    # Khung A: Xu hướng sai số tỷ lệ Bland-Altman trước và sau hiệu chỉnh PB
    ax0 = axes[0]
    m_raw = 0.5 * (test_y_true + raw_pred)
    d_raw = raw_pred - test_y_true
    m_cal = 0.5 * (test_y_true + pb_cal_pred)
    d_cal = pb_cal_pred - test_y_true

    ax0.scatter(m_raw, d_raw, s=16, alpha=0.22, color="#8d99ae", edgecolors="none", label="Sai biệt thô (AI − Chuẩn)")
    ax0.scatter(m_cal, d_cal, s=16, alpha=0.22, color="#2a9d8f", edgecolors="none", label="Sai biệt sau PB")
    ax0.axhline(0.0, color="black", linestyle="--", linewidth=1.2)
    ax0.axhspan(-5.0, 5.0, color="#a8dadc", alpha=0.14, label="Vùng lâm sàng (±5°)")

    ba_raw = cal_summary["test_eval"]["Uncalibrated (Weighted Opt)"]["bland_altman"]
    ba_pb = cal_summary["test_eval"]["Passing-Bablok Inverse Cal (Val-fitted)"]["bland_altman"]

    xg = np.linspace(min(m_raw.min(), m_cal.min()), max(m_raw.max(), m_cal.max()), 150)
    ax0.plot(
        xg,
        ba_raw["prop_slope"] * xg + ba_raw["prop_intercept"],
        color="#d62828",
        linewidth=2.5,
        label=f"Xu hướng thô: góc={ba_raw['prop_slope']:+.3f} (p<0.0001)",
    )
    ax0.plot(
        xg,
        ba_pb["prop_slope"] * xg + ba_pb["prop_intercept"],
        color="#1d3557",
        linewidth=2.5,
        label=f"Xu hướng PB: góc={ba_pb['prop_slope']:+.3f} (p={ba_pb['prop_p']:.3f})",
    )

    ax0.set_ylim(-14.0, 14.0)
    ax0.set_title("A. Triệt tiêu Sai số Tỷ lệ Bland–Altman", fontsize=11.0, weight="bold")
    ax0.set_xlabel("Trung bình Góc Cobb Dự đoán & Chuẩn vàng (°)", fontsize=10.0)
    ax0.set_ylabel("Sai biệt AI − Chuẩn vàng (°)", fontsize=10.0)
    ax0.legend(loc="upper right", frameon=True, facecolor="white", fontsize=7.8)

    # Khung B & C: KTC 95% Hệ số góc & Hệ số chặn Passing–Bablok
    methods = list(cal_summary["test_eval"].keys())
    short_names = [
        "Chưa hiệu chỉnh\n(Tối ưu)",
        "Hiệu chỉnh OLS\n(Khớp Thẩm định)",
        "Nghịch đảo Deming\n(Khớp Thẩm định)",
        "Nghịch đảo PB\n(Khớp Thẩm định)",
    ]
    y_pos = np.arange(len(methods))[::-1]

    ax1 = axes[1]
    ax1.axvline(1.0, color="#2a9d8f", linestyle="--", linewidth=1.5, label="Hệ số góc lý tưởng = 1,0")
    for idx, m_name in enumerate(methods):
        pb = cal_summary["test_eval"][m_name]["passing_bablok"]
        yp = y_pos[idx]
        col = "#2a9d8f" if pb["slope_includes_1"] else "#d62828"
        ax1.plot([pb["slope_ci_low"], pb["slope_ci_high"]], [yp, yp], color=col, linewidth=2.4)
        ax1.scatter([pb["slope"]], [yp], color=col, s=55, marker="D", zorder=5)
        ax1.text(pb["slope"], yp + 0.16, f"{pb['slope']:.3f}", ha="center", va="bottom", fontsize=8.3, weight="bold", color=col)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(short_names, fontsize=8.6)
    ax1.set_xlim(0.91, 1.055)
    ax1.set_ylim(-0.6, len(methods) - 0.3)
    ax1.set_title("B. Hệ số góc Passing–Bablok [KTC 95%]", fontsize=10.6, weight="bold")
    ax1.set_xlabel("Ước lượng hệ số góc", fontsize=9.8)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", fontsize=7.8)

    ax2 = axes[2]
    ax2.axvline(0.0, color="#2a9d8f", linestyle="--", linewidth=1.5, label="Hệ số chặn lý tưởng = 0°")
    for idx, m_name in enumerate(methods):
        pb = cal_summary["test_eval"][m_name]["passing_bablok"]
        yp = y_pos[idx]
        col = "#2a9d8f" if pb["intercept_includes_0"] else "#d62828"
        ax2.plot([pb["intercept_ci_low"], pb["intercept_ci_high"]], [yp, yp], color=col, linewidth=2.4)
        ax2.scatter([pb["intercept"]], [yp], color=col, s=55, marker="D", zorder=5)
        ax2.text(pb["intercept"], yp + 0.16, f"{pb['intercept']:+.2f}°", ha="center", va="bottom", fontsize=8.3, weight="bold", color=col)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([])
    ax2.set_xlim(-0.58, 0.72)
    ax2.set_ylim(-0.6, len(methods) - 0.3)
    ax2.set_title("C. Hệ số chặn Passing–Bablok [KTC 95%]", fontsize=10.6, weight="bold")
    ax2.set_xlabel("Hệ số chặn (độ °)", fontsize=9.8)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", fontsize=7.8)

    plt.suptitle(
        "Hình 16 (Tuần 12): Hiệu chỉnh Hậu kỳ Không Rò rỉ (Khớp Thẩm định N=743 → Kiểm thử N=748)",
        fontsize=12.6,
        weight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out_path = os.path.join(output_figures_dir, "fig16_week5_posthoc_calibration.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Đã xuất Hình 16 (Hiệu chỉnh hậu kỳ): {out_path}", flush=True)
