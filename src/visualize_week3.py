"""
Module Trực quan hóa Kết quả Tuần 10 (tương ứng mã tuần 3, DPI 300):
- Hình 7: Cắt lớp Hàm mất mát trên ResNet-18
- Hình 8: Đối chuẩn 5 Kiến trúc & Tổ hợp Đa mô hình
- Hình 9: Tương quan Tổ hợp tốt nhất & Phân bố Sai số 4 Hình thái
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from vn_plot_i18n import CURV_VN, apply_vn_mpl_style, tr_curv, tr_model


def plot_loss_ablation(loss_results_df: pd.DataFrame, loss_histories_dict: dict, output_figures_dir: str):
    """Hình 7: Đường cong hội tụ & đối chuẩn định lượng 4 hàm mất mát trên ResNet-18."""
    os.makedirs(output_figures_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")
    apply_vn_mpl_style()
    fig, axes = plt.subplots(1, 2, figsize=(14.2, 5.6))

    palette = ["#d62828", "#f77f00", "#2a9d8f", "#1d3557"]
    markers = ["o", "^", "s", "D"]

    # Khung A: Đường cong hội tụ MAE thẩm định
    ax0 = axes[0]
    for idx, (label, hist_df) in enumerate(loss_histories_dict.items()):
        c = palette[idx % len(palette)]
        m = markers[idx % len(markers)]
        ax0.plot(
            hist_df["epoch"],
            hist_df["val_mae"],
            marker=m,
            markersize=4.5,
            linewidth=2.2,
            label=tr_model(label),
            color=c,
            alpha=0.9,
        )

    ax0.axhline(3.0, color="#6c757d", linestyle="--", linewidth=1.2, label="Mốc tham chiếu 3,0°")
    ax0.set_title("A. Hội tụ MAE Thẩm định theo Hàm mất mát (ResNet-18)", fontsize=11.3, weight="bold")
    ax0.set_xlabel("Vòng huấn luyện (Epoch)", fontsize=10.5)
    ax0.set_ylabel("MAE Thẩm định (độ °)", fontsize=10.5)
    ax0.legend(frameon=True, facecolor="white", fontsize=9.3)

    # Khung B: Biểu đồ cột nhóm so sánh MAE, RMSE, Trung vị AE
    ax1 = axes[1]
    df_plot = loss_results_df.copy()
    labels_vn = [tr_model(lbl) for lbl in df_plot["display_label"].tolist()]
    x = np.arange(len(labels_vn))
    width = 0.25

    b1 = ax1.bar(x - width, df_plot["mae"], width, label="MAE Thẩm định (°)", color="#1d3557")
    b2 = ax1.bar(x, df_plot["rmse"], width, label="RMSE Thẩm định (°)", color="#457b9d")
    b3 = ax1.bar(x + width, df_plot["medae"], width, label="Trung vị AE (°)", color="#2a9d8f")

    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + 0.06,
                f"{h:.2f}°",
                ha="center",
                va="bottom",
                fontsize=8.2,
                weight="bold",
            )

    xtick_labels = [
        f"{lbl}\n(≤5°: {pct:.1f}%)" for lbl, pct in zip(labels_vn, df_plot["within_5deg_pct"])
    ]
    ax1.set_xticks(x)
    ax1.set_xticklabels(xtick_labels, fontsize=9.2)
    ax1.set_ylim(0, max(df_plot["rmse"].max() * 1.28, 5.1))
    ax1.set_title("B. So sánh Sai số Hồi quy (Thẩm định N = 743)", fontsize=11.3, weight="bold")
    ax1.set_ylabel("Độ lớn sai số (độ °)", fontsize=10.5)
    ax1.legend(frameon=True, facecolor="white", loc="upper center", ncol=3, fontsize=8.8)

    plt.suptitle(
        "Hình 7 (Tuần 10): Thực nghiệm Cắt lớp Hàm mất mát trên Mạng khung xương ResNet-18",
        fontsize=12.8,
        weight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out_path = os.path.join(output_figures_dir, "fig7_week3_loss_ablation.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Đã xuất Hình 7 (Cắt lớp hàm mất mát): {out_path}", flush=True)


def plot_backbone_comparison(backbone_results_df: pd.DataFrame, output_figures_dir: str):
    """Hình 8: Đối chuẩn 5 mạng khung xương & Tổ hợp đa mô hình."""
    os.makedirs(output_figures_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")
    apply_vn_mpl_style()
    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.9))

    df_plot = backbone_results_df.copy().reset_index(drop=True)
    names_raw = df_plot["display_name"].tolist()
    names_vn = [tr_model(n) for n in names_raw]
    x = np.arange(len(names_vn))
    w = 0.34

    # Khung A: MAE Thẩm định & Trung vị AE
    ax0 = axes[0]
    mae_colors = ["#e63946" if "Ensemble" in n else "#2b5c8f" for n in names_raw]
    bars_mae = ax0.bar(x - w / 2, df_plot["mae"], w, label="MAE Thẩm định (°)", color=mae_colors, alpha=0.92)
    bars_med = ax0.bar(x + w / 2, df_plot["medae"], w, label="Trung vị AE (°)", color="#2a9d8f", alpha=0.88)

    ax0.axhline(2.50, color="#d62828", linestyle="--", linewidth=1.4, label="Mục tiêu Tuần 10 (2,50°)")

    for bar in bars_mae:
        h = bar.get_height()
        ax0.text(bar.get_x() + bar.get_width() / 2.0, h + 0.05, f"{h:.2f}°", ha="center", va="bottom", fontsize=8.0, weight="bold")
    for bar in bars_med:
        h = bar.get_height()
        ax0.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 0.05,
            f"{h:.2f}°",
            ha="center",
            va="bottom",
            fontsize=8.0,
            bbox=dict(boxstyle="square,pad=0.05", facecolor="white", edgecolor="none", alpha=0.8),
        )

    ax0.set_xticks(x)
    ax0.set_xticklabels(names_vn, rotation=18, ha="right", fontsize=8.8)
    ax0.set_ylim(0, df_plot["mae"].max() * 1.24)
    ax0.set_title("A. MAE & Trung vị Sai số Tuyệt đối theo Kiến trúc", fontsize=11.3, weight="bold")
    ax0.set_ylabel("Sai số tuyệt đối (độ °)", fontsize=10.5)
    ax0.legend(frameon=True, facecolor="white", loc="upper right", fontsize=8.8)

    # Khung B: Tỷ lệ đạt chuẩn lâm sàng (≤5° và ≤3°) + chú thích R²
    ax1 = axes[1]
    b_5 = ax1.bar(x - w / 2, df_plot["within_5deg_pct"], w, label="Trong ngưỡng ±5° (%)", color="#1d3557", alpha=0.92)
    b_3 = ax1.bar(x + w / 2, df_plot["within_3deg_pct"], w, label="Trong ngưỡng ±3° (%)", color="#f4a261", alpha=0.92)

    for idx, bar in enumerate(b_5):
        h = bar.get_height()
        r2_val = df_plot.loc[idx, "r2"]
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            h + 0.8,
            f"{h:.1f}%\n(R²={r2_val:.3f})",
            ha="center",
            va="bottom",
            fontsize=7.6,
            weight="bold",
        )
    for bar in b_3:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2.0, h + 0.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.8)

    ax1.set_xticks(x)
    ax1.set_xticklabels(names_vn, rotation=18, ha="right", fontsize=8.8)
    ax1.set_ylim(45, 102)
    ax1.set_title("B. Tỷ lệ Đạt chuẩn Lâm sàng (±5° / ±3°) & R²", fontsize=11.3, weight="bold")
    ax1.set_ylabel("Tỷ lệ ca thẩm định (%)", fontsize=10.5)
    ax1.legend(frameon=True, facecolor="white", loc="lower right", fontsize=9.0)

    plt.suptitle(
        "Hình 8 (Tuần 10): Đối chuẩn 5 Mạng khung xương & Tổ hợp Đa mô hình (Thẩm định N = 743)",
        fontsize=12.8,
        weight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out_path = os.path.join(output_figures_dir, "fig8_week3_backbone_comparison.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Đã xuất Hình 8 (Đối chuẩn kiến trúc & tổ hợp): {out_path}", flush=True)


def plot_ensemble_scatter_and_subgroups(
    ensemble_pred_df: pd.DataFrame,
    ensemble_metrics: dict,
    model_title: str,
    output_figures_dir: str,
):
    """Hình 9: Biểu đồ tương quan của Tổ hợp tốt nhất & Phân bố sai số 4 nhóm hình thái."""
    os.makedirs(output_figures_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")
    apply_vn_mpl_style()
    palette = {"Lordosis": "#2b5c8f", "Straight": "#e07a5f", "Kyphosis": "#d62828", "S-shaped": "#2a9d8f"}
    palette_vn = {CURV_VN[k]: v for k, v in palette.items()}

    df_p = ensemble_pred_df.copy()
    df_p["hinh_thai"] = df_p["curvature_type"].map(CURV_VN)
    m_vn = tr_model(model_title)

    fig, axes = plt.subplots(1, 2, figsize=(14.6, 6.2))

    # Khung A: Biểu đồ tương quan chuẩn vàng vs dự đoán
    ax0 = axes[0]
    min_val = min(df_p["y_true"].min(), df_p["y_pred"].min()) - 3.0
    max_val = max(df_p["y_true"].max(), df_p["y_pred"].max()) + 3.0
    x_line = np.linspace(min_val, max_val, 200)

    ax0.fill_between(x_line, x_line - 5.0, x_line + 5.0, color="#a8dadc", alpha=0.28, label="Dung sai lâm sàng (±5°)")
    ax0.plot(x_line, x_line, color="black", linestyle="--", linewidth=1.7, label="Đường đồng nhất (y = x)")

    sns.scatterplot(
        data=df_p,
        x="y_true",
        y="y_pred",
        hue="hinh_thai",
        palette=palette_vn,
        alpha=0.72,
        s=38,
        edgecolor="white",
        linewidth=0.35,
        ax=ax0,
    )

    stats_text = (
        f"Mô hình: {m_vn}\n"
        f"N (Thẩm định) = {len(df_p)}\n"
        f"MAE = {ensemble_metrics['mae']:.3f}° | MedAE = {ensemble_metrics['medae']:.3f}°\n"
        f"RMSE = {ensemble_metrics['rmse']:.3f}° | Độ chệch = {ensemble_metrics['bias']:+.3f}°\n"
        f"R² = {ensemble_metrics['r2']:.4f} | r = {ensemble_metrics['pearson_r']:.4f}\n"
        f"Đạt ±3°: {ensemble_metrics['within_3deg_pct']:.1f}% | ±5°: {ensemble_metrics['within_5deg_pct']:.1f}%"
    )
    ax0.text(
        0.03,
        0.97,
        stats_text,
        transform=ax0.transAxes,
        fontsize=8.6,
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#cccccc", alpha=0.93),
    )

    ax0.set_title("A. Tương quan Góc Cobb Chuẩn vàng vs. Dự đoán", fontsize=11.3, weight="bold")
    ax0.set_xlabel("Góc Cobb C2–C7 Chuẩn vàng (độ °)", fontsize=10.5)
    ax0.set_ylabel("Góc Cobb C2–C7 Dự đoán (độ °)", fontsize=10.5)
    ax0.set_xlim(min_val, max_val)
    ax0.set_ylim(min_val, max_val)
    ax0.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.3, title="Hình thái")

    # Khung B: Biểu đồ hộp theo 4 hình thái
    ax1 = axes[1]
    order = ["Straight", "Lordosis", "S-shaped", "Kyphosis"]
    sns.boxplot(
        data=df_p,
        x="curvature_type",
        y="abs_error",
        hue="curvature_type",
        order=order,
        hue_order=order,
        palette=palette,
        width=0.52,
        showfliers=True,
        fliersize=3.2,
        legend=False,
        ax=ax1,
    )

    ax1.axhline(5.0, color="#d62828", linestyle="--", linewidth=1.3, label="Ngưỡng lâm sàng (5,0°)")
    ax1.axhline(3.0, color="#1d3557", linestyle=":", linewidth=1.3, label="Dung sai chặt (3,0°)")

    y_max = df_p["abs_error"].max()
    for idx, cur in enumerate(order):
        sub = df_p[df_p["curvature_type"] == cur]
        mae_c = sub["abs_error"].mean()
        w5_c = (sub["abs_error"] <= 5.0).mean() * 100.0
        ax1.scatter([idx], [mae_c], color="white", edgecolor="black", s=55, zorder=5, label="Trung bình (MAE)" if idx == 0 else None)
        ax1.text(
            idx,
            y_max * 1.03,
            f"n={len(sub)}\nMAE={mae_c:.2f}°\n≤5°:{w5_c:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.3,
            weight="bold",
        )

    ax1.set_xticks(range(len(order)))
    ax1.set_xticklabels([tr_curv(c) for c in order], fontsize=9.8)
    ax1.set_ylim(-0.3, y_max * 1.38)
    ax1.set_title("B. Phân bố Sai số Tuyệt đối theo 4 Nhóm Hình thái", fontsize=11.3, weight="bold")
    ax1.set_xlabel("Hình thái cột sống cổ", fontsize=10.5)
    ax1.set_ylabel("Sai số tuyệt đối |Dự đoán − Chuẩn vàng| (°)", fontsize=10.5)
    ax1.legend(loc="upper center", ncol=3, frameon=True, facecolor="white", fontsize=8.3)

    plt.suptitle(
        f"Hình 9 (Tuần 10): Tương quan Tập Thẩm định & Phân tích Theo Hình thái ({m_vn})",
        fontsize=12.8,
        weight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out_path = os.path.join(output_figures_dir, "fig9_week3_ensemble_scatter_and_subgroups.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Đã xuất Hình 9 (Tương quan & Hình thái): {out_path}", flush=True)
