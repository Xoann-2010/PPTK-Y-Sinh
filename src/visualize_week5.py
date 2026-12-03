"""
Module Trực quan hóa Tuần 5 (DPI 300):
- Hình 13: Lưới Bản đồ nhiệt Chú ý Giải phẫu (Grad-CAM / LayerCAM & Eigen-CAM) trên 4 hình thái
- Hình 14: Mổ xẻ Định tính & Định lượng Ca Ngoại lai (P_0562, P_3833) vs Ca Chuẩn xác
- Hình 15: Độ bất định Dự đoán & Đường cong Sàng lọc Chuyển tuyến Lâm sàng (Risk-Coverage)
- Hình 16: Hiệu chỉnh Hậu xử lý Không Rò rỉ (Validation -> Test) khử Proportional Bias
"""

import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns


def _overlay_cam_on_gray(gray_384: np.ndarray, hmap: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    gray_rgb = cv2.cvtColor(gray_384, cv2.COLOR_GRAY2RGB).astype(np.float32) / 255.0
    cmap = plt.get_cmap("turbo")(np.clip(hmap, 0.0, 1.0))[:, :, :3].astype(np.float32)
    blend = (1.0 - alpha) * gray_rgb + alpha * cmap
    return np.clip(blend, 0.0, 1.0)


def plot_gradcam_anatomical_grid(
    sample_items: list,
    output_figures_dir: str,
):
    """
    Hình 13: Lưới 4x4 trực quan hóa bản đồ nhiệt chú ý (ResNet-34 LayerCAM, ConvNeXt LayerCAM, Eigen-CAM)
    đối chiếu trực tiếp với 23 mốc xương đốt sống C2-C7 chuẩn vàng.
    """
    os.makedirs(output_figures_dir, exist_ok=True)
    fig, axes = plt.subplots(len(sample_items), 4, figsize=(15.2, 14.8))

    col_titles = [
        "Radiograph + Gold Landmarks (C2-C7)",
        "ResNet-34 (Multi-Scale LayerCAM)",
        "ConvNeXt-Tiny (Multi-Scale LayerCAM)",
        "ConvNeXt-Tiny (Eigen-CAM Stage 4)",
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
        ax0.plot([c2l[0], c2r[0]], [c2l[1], c2r[1]], color="#06d6a0", linewidth=2.4, label="C2 endplate")
        ax0.plot([c7l[0], c7r[0]], [c7l[1], c7r[1]], color="#ffd166", linewidth=2.4, label="C7 endplate")
        ax0.text(
            0.03, 0.96,
            f"{item['curvature']} ({item['patient_id']})\nGT: {item['y_true']:+.1f}° | AI: {item['y_pred']:+.1f}°",
            transform=ax0.transAxes,
            fontsize=8.8,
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
            hit_str = "IN-ROI" if hit >= 0.5 else "OUT-ROI"
            ax.text(
                0.03, 0.96,
                f"Peak: {hit_str} | ROI Share: {share:.1f}%",
                transform=ax.transAxes,
                fontsize=8.4,
                weight="bold",
                color="white",
                va="top",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="black", alpha=0.68, edgecolor="none"),
            )
            ax.axis("off")

        if r_idx == 0:
            for c_idx, ct in enumerate(col_titles):
                axes[0, c_idx].set_title(ct, fontsize=10.5, weight="bold", pad=8)

    plt.suptitle(
        "Figure 13: Anatomical Attention Localization Across All Four Curvature Morphologies (Independent Test Set)",
        fontsize=13.0,
        weight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.975])
    out_path = os.path.join(output_figures_dir, "fig13_week5_gradcam_anatomical_grid.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Đã xuất Hình 13 (Grad-CAM Anatomical Grid): {out_path}", flush=True)


def plot_outlier_case_studies(
    case_items: list,
    output_figures_dir: str,
):
    """
    Hình 14: Lưới 2x4 phân tích sâu 2 ca ngoại lai cực đại (P_0562, P_3833)
    đối chiếu với 2 ca khó dự đoán chuẩn xác (Kyphosis chuẩn & High-Lordosis chuẩn).
    """
    os.makedirs(output_figures_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 4, figsize=(16.5, 9.2), gridspec_kw={"height_ratios": [1.35, 1.0]})

    for c_idx, item in enumerate(case_items):
        # Hàng 0: Ảnh X-quang + C2/C7 endplate + vùng mờ C7 + LayerCAM
        ax_img = axes[0, c_idx]
        gray = item["gray"]
        lm = item["lm"]
        blend = _overlay_cam_on_gray(gray, item["cnx_cam"], alpha=0.40)
        ax_img.imshow(blend)

        c2l, c2r = lm["c2l"], lm["c2r"]
        c7l, c7r = lm["c7l"], lm["c7r"]
        ax_img.plot([c2l[0], c2r[0]], [c2l[1], c2r[1]], color="#06d6a0", linewidth=2.5, label="C2 endplate")
        ax_img.plot([c7l[0], c7r[0]], [c7l[1], c7r[1]], color="#ffd166", linewidth=2.5, label="C7 endplate")

        # Vẽ vòng tròn chú ý quanh bản đáy C7
        c7_cx = 0.5 * (c7l[0] + c7r[0])
        c7_cy = 0.5 * (c7l[1] + c7r[1])
        circ = plt.Circle((c7_cx, c7_cy), 24, fill=False, edgecolor="#ff4d6d", linestyle="--", linewidth=1.7)
        ax_img.add_patch(circ)

        tag_col = "#d62828" if item["is_outlier"] else "#1e8e4e"
        ax_img.set_title(item["title"], fontsize=10.0, weight="bold", color=tag_col, pad=7)
        ax_img.text(
            0.03, 0.04,
            f"GT={item['y_true']:+.1f}° | TTA-3={item['y_pred_tta']:+.1f}° | |Err|={item['abs_error']:.2f}°\n"
            f"C7 Vis Ratio={item['c7_vis']:.2f} | Arch SD={item['arch_sd']:.2f}°",
            transform=ax_img.transAxes,
            fontsize=8.1,
            color="white",
            weight="bold",
            va="bottom",
            bbox=dict(boxstyle="round,pad=0.28", facecolor="black", alpha=0.72, edgecolor="none"),
        )
        ax_img.axis("off")

        # Hàng 1: So sánh dự đoán của 5 kiến trúc thành viên + Ensemble vs GT
        ax_bar = axes[1, c_idx]
        labels = ["R18", "R34", "R50", "EffV2", "ConvNeXt", "Ens(Opt)", "Ens(TTA)"]
        vals = item["member_preds"] + [item["y_pred_opt"], item["y_pred_tta"]]
        bar_cols = ["#8d99ae", "#457b9d", "#6c757d", "#f4a261", "#2a9d8f", "#1d3557", "#d62828"]

        y_pos = np.arange(len(labels))[::-1]
        bars = ax_bar.barh(y_pos, vals, color=bar_cols, height=0.62, alpha=0.90)
        ax_bar.axvline(item["y_true"], color="black", linestyle="--", linewidth=1.8, label=f"GT ({item['y_true']:+.1f}°)")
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
                # Đặt nhãn màu trắng gọn bên trong phần hiển thị của thanh bar (tránh tràn khỏi xmin/xmax khi trục không chứa 0)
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
        ax_bar.set_yticklabels(labels, fontsize=8.4)
        ax_bar.set_xlabel("Predicted Angle (degrees °)", fontsize=9.0)
        ax_bar.set_title(item["mechanism"], fontsize=8.6, weight="bold", color="#2e2e2e")
        ax_bar.legend(loc="lower right", frameon=True, facecolor="white", fontsize=7.8)

    plt.suptitle(
        "Figure 14: Qualitative & Multi-Model Audit of Top Test Outliers vs. Challenging Accurate Cases",
        fontsize=13.0,
        weight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    out_path = os.path.join(output_figures_dir, "fig14_week5_outlier_audit_cases.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Đã xuất Hình 14 (Outlier Audit Cases): {out_path}", flush=True)


def plot_uncertainty_and_referral(
    pred_df: pd.DataFrame,
    sigma_total: np.ndarray,
    triage_score: np.ndarray,
    unc_stats: dict,
    referral_df: pd.DataFrame,
    output_figures_dir: str,
):
    """Hình 15: Độ bất định dự đoán theo nhóm sai số & Đường cong Sàng lọc Chuyển tuyến (Risk-Coverage)."""
    os.makedirs(output_figures_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.8))

    # Panel A: Phân bố sigma_total theo 3 tầng sai số lâm sàng
    ax0 = axes[0]
    df_u = pd.DataFrame({
        "sigma_total": sigma_total,
        "abs_error": pred_df["abs_error"].values,
    })
    bins = [-0.1, 3.0, 5.0, 100.0]
    labels = ["Strict (≤ 3°)", "Borderline (3°–5°)", "Out-of-Tolerance (> 5°)"]
    df_u["error_tier"] = pd.cut(df_u["abs_error"], bins=bins, labels=labels)
    pal = {"Strict (≤ 3°)": "#2a9d8f", "Borderline (3°–5°)": "#f4a261", "Out-of-Tolerance (> 5°)": "#d62828"}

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
        ax0.scatter([idx], [np.mean(sub)], color="white", edgecolor="black", s=55, zorder=5, label="Mean Uncertainty" if idx == 0 else None)
        ax0.text(
            idx,
            y_top * 1.03,
            f"n={len(sub)}\nMean={np.mean(sub):.2f}°\nMed={np.median(sub):.2f}°",
            ha="center",
            va="bottom",
            fontsize=8.3,
            weight="bold",
        )

    def _fmt_p(p: float) -> str:
        return "p<0.0001" if p < 1e-4 else f"p={p:.4f}"

    ax0.set_ylim(0, y_top * 1.33)
    ax0.set_title("A. Predictive Epistemic Uncertainty by Clinical Error Tier", fontsize=11.3, weight="bold")
    ax0.set_xlabel("Test Prediction Accuracy Tier", fontsize=10.3)
    ax0.set_ylabel("Ensemble + TTA Uncertainty SD (degrees °)", fontsize=10.3)
    ax0.text(
        0.03, 0.97,
        f"Out-of-Tolerance vs Tolerant (>5° vs ≤5°):\n"
        f"  Epistemic SD: Spearman r={unc_stats['spearman_total_r']:+.3f} ({_fmt_p(unc_stats['spearman_total_p'])}), MW {_fmt_p(unc_stats['mannwhitney_sigma_p'])}\n"
        f"  Composite Triage: r={unc_stats['spearman_triage_r']:+.3f} ({_fmt_p(unc_stats['spearman_triage_p'])}), MW {_fmt_p(unc_stats['mannwhitney_triage_p'])}",
        transform=ax0.transAxes,
        fontsize=8.1,
        va="top",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="white", edgecolor="#cccccc", alpha=0.92),
    )

    # Panel B: Risk-Coverage / Selective Clinical Referral Curve (trục kép)
    ax1 = axes[1]
    rates = [float(s.replace("%", "")) for s in referral_df["Referral Rate (%)"]]
    mae_tri = referral_df["Triage MAE (°)"].values
    mae_pure = referral_df["Pure-SD MAE (°)"].values
    w5_ret = referral_df["Retained ≤ 5° (%)"].values

    l1, = ax1.plot(rates, mae_tri, marker="o", linewidth=2.3, color="#1d3557", label="Retained MAE (Composite Triage)")
    l2, = ax1.plot(rates, mae_pure, marker="s", linestyle="--", linewidth=1.8, color="#457b9d", label="Retained MAE (Pure Epistemic SD)")
    ax1.set_xlabel("Proportion of Uncertain Cases Referred to Clinician (%)", fontsize=10.3)
    ax1.set_ylabel("Retained Test MAE (degrees °)", fontsize=10.3, color="#1d3557")
    ax1.tick_params(axis="y", labelcolor="#1d3557")
    ax1.set_xticks(rates)
    ax1.set_ylim(2.26, 2.80)

    ax2 = ax1.twinx()
    ax2.grid(False)
    l3, = ax2.plot(rates, w5_ret, marker="D", linewidth=2.3, color="#d62828", label="Retained Within ±5° (%)")
    ax2.set_ylabel("Clinical Acceptance Rate ≤ 5° (%)", fontsize=10.3, color="#d62828")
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
    ax1.legend(lines, lbls, loc="upper center", frameon=True, facecolor="white", fontsize=8.3)
    ax1.set_title("B. Selective Clinical Referral Curve (Risk-Coverage Trade-off)", fontsize=11.3, weight="bold")

    plt.suptitle(
        "Figure 15: Uncertainty Quantification & Selective Radiologist Referral Strategy (Test N=748)",
        fontsize=12.8,
        weight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out_path = os.path.join(output_figures_dir, "fig15_week5_uncertainty_and_referral.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Đã xuất Hình 15 (Uncertainty & Referral): {out_path}", flush=True)


def plot_posthoc_calibration(
    test_y_true: np.ndarray,
    raw_pred: np.ndarray,
    pb_cal_pred: np.ndarray,
    cal_summary: dict,
    table12_df: pd.DataFrame,
    output_figures_dir: str,
):
    """Hình 16: Khử Proportional Bias & So sánh Passing-Bablok Slope/Intercept 95% CI sau hiệu chỉnh."""
    os.makedirs(output_figures_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(15.8, 5.6), gridspec_kw={"width_ratios": [1.45, 0.85, 0.85]})

    # Panel A: Xu hướng Bland-Altman Proportional Bias trước và sau PB Inverse Calibration
    ax0 = axes[0]
    m_raw = 0.5 * (test_y_true + raw_pred)
    d_raw = raw_pred - test_y_true
    m_cal = 0.5 * (test_y_true + pb_cal_pred)
    d_cal = pb_cal_pred - test_y_true

    ax0.scatter(m_raw, d_raw, s=16, alpha=0.22, color="#8d99ae", edgecolors="none", label="Raw Diffs (AI - GT)")
    ax0.scatter(m_cal, d_cal, s=16, alpha=0.22, color="#2a9d8f", edgecolors="none", label="PB-Calibrated Diffs")
    ax0.axhline(0.0, color="black", linestyle="--", linewidth=1.2)
    ax0.axhspan(-5.0, 5.0, color="#a8dadc", alpha=0.14, label="Clinical Window (±5°)")

    ba_raw = cal_summary["test_eval"]["Uncalibrated (Weighted Opt)"]["bland_altman"]
    ba_pb = cal_summary["test_eval"]["Passing-Bablok Inverse Cal (Val-fitted)"]["bland_altman"]

    xg = np.linspace(min(m_raw.min(), m_cal.min()), max(m_raw.max(), m_cal.max()), 150)
    ax0.plot(
        xg,
        ba_raw["prop_slope"] * xg + ba_raw["prop_intercept"],
        color="#d62828",
        linewidth=2.5,
        label=f"Raw Trend: slope={ba_raw['prop_slope']:+.3f} (p<0.0001)",
    )
    ax0.plot(
        xg,
        ba_pb["prop_slope"] * xg + ba_pb["prop_intercept"],
        color="#1d3557",
        linewidth=2.5,
        label=f"PB-Cal Trend: slope={ba_pb['prop_slope']:+.3f} (p={ba_pb['prop_p']:.3f})",
    )

    ax0.set_ylim(-14.0, 14.0)
    ax0.set_title("A. Elimination of Bland-Altman Proportional Bias", fontsize=11.0, weight="bold")
    ax0.set_xlabel("Mean of Predicted & Ground-Truth Cobb Angle (°)", fontsize=10.0)
    ax0.set_ylabel("Difference AI - Ground Truth (°)", fontsize=10.0)
    ax0.legend(loc="upper right", frameon=True, facecolor="white", fontsize=7.9)

    # Panel B & C: Passing-Bablok Slope 95% CI & Intercept 95% CI
    methods = list(cal_summary["test_eval"].keys())
    short_names = ["Uncalibrated\n(Weighted Opt)", "OLS Cal\n(Val-fitted)", "Deming Inv\n(Val-fitted)", "PB Inverse\n(Val-fitted)"]
    y_pos = np.arange(len(methods))[::-1]

    ax1 = axes[1]
    ax1.axvline(1.0, color="#2a9d8f", linestyle="--", linewidth=1.5, label="Ideal Slope = 1.0")
    for idx, m_name in enumerate(methods):
        pb = cal_summary["test_eval"][m_name]["passing_bablok"]
        yp = y_pos[idx]
        col = "#2a9d8f" if pb["slope_includes_1"] else "#d62828"
        ax1.plot([pb["slope_ci_low"], pb["slope_ci_high"]], [yp, yp], color=col, linewidth=2.4)
        ax1.scatter([pb["slope"]], [yp], color=col, s=55, marker="D", zorder=5)
        ax1.text(pb["slope"], yp + 0.16, f"{pb['slope']:.3f}", ha="center", va="bottom", fontsize=8.3, weight="bold", color=col)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(short_names, fontsize=8.8)
    ax1.set_xlim(0.91, 1.055)
    ax1.set_ylim(-0.6, len(methods) - 0.3)
    ax1.set_title("B. Passing-Bablok Slope [95% CI]", fontsize=10.8, weight="bold")
    ax1.set_xlabel("Slope Estimate", fontsize=9.8)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.0)

    ax2 = axes[2]
    ax2.axvline(0.0, color="#2a9d8f", linestyle="--", linewidth=1.5, label="Ideal Intercept = 0°")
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
    ax2.set_title("C. Passing-Bablok Intercept [95% CI]", fontsize=10.8, weight="bold")
    ax2.set_xlabel("Intercept (degrees °)", fontsize=9.8)
    ax2.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.0)

    plt.suptitle(
        "Figure 16: Zero-Leakage Post-hoc Calibration (Fitted on Val N=743, Evaluated on Test N=748)",
        fontsize=12.8,
        weight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out_path = os.path.join(output_figures_dir, "fig16_week5_posthoc_calibration.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Đã xuất Hình 16 (Post-hoc Calibration): {out_path}", flush=True)
