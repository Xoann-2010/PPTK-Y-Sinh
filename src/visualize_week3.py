"""
Module Trực quan hóa Kết quả Tuần 3 (DPI 300):
- Hình 7: Cắt lớp Hàm mất mát (Loss Function Ablation) trên ResNet-18
- Hình 8: Đối chuẩn các Kiến trúc Hiện đại (5 Backbones) & Multi-Model Ensemble
- Hình 9: Parity Scatter Plot của Tổ hợp Ensemble & Phân tích Sai số Phân nhóm Giải phẫu
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def plot_loss_ablation(loss_results_df: pd.DataFrame, loss_histories_dict: dict, output_figures_dir: str):
    """Hình 7: Đường cong hội tụ & đối chuẩn định lượng 4 hàm mất mát trên ResNet-18."""
    os.makedirs(output_figures_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.5))

    palette = ["#d62828", "#f77f00", "#2a9d8f", "#1d3557"]
    markers = ["o", "^", "s", "D"]

    # Panel A: Đường cong hội tụ Val MAE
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
            label=label,
            color=c,
            alpha=0.9,
        )

    ax0.axhline(3.0, color="#6c757d", linestyle="--", linewidth=1.2, label="3.0° Reference")
    ax0.set_title("A. Validation MAE Convergence by Loss Function (ResNet-18)", fontsize=11.5, weight="bold")
    ax0.set_xlabel("Epoch", fontsize=10.5)
    ax0.set_ylabel("Validation MAE (degrees °)", fontsize=10.5)
    ax0.legend(frameon=True, facecolor="white", fontsize=9.5)

    # Panel B: Biểu đồ cột nhóm so sánh Val MAE, Val RMSE, Median AE
    ax1 = axes[1]
    df_plot = loss_results_df.copy()
    labels = df_plot["display_label"].tolist()
    x = np.arange(len(labels))
    width = 0.25

    b1 = ax1.bar(x - width, df_plot["mae"], width, label="Val MAE (°)", color="#1d3557")
    b2 = ax1.bar(x, df_plot["rmse"], width, label="Val RMSE (°)", color="#457b9d")
    b3 = ax1.bar(x + width, df_plot["medae"], width, label="Median AE (°)", color="#2a9d8f")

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
        f"{lbl}\n(≤5°: {pct:.1f}%)" for lbl, pct in zip(labels, df_plot["within_5deg_pct"])
    ]
    ax1.set_xticks(x)
    ax1.set_xticklabels(xtick_labels, fontsize=9.2)
    ax1.set_ylim(0, max(df_plot["rmse"].max() * 1.28, 5.1))
    ax1.set_title("B. Quantitative Regression Error Comparison (Val N=743)", fontsize=11.5, weight="bold")
    ax1.set_ylabel("Error Magnitude (degrees °)", fontsize=10.5)
    ax1.legend(frameon=True, facecolor="white", loc="upper center", ncol=3, fontsize=9.0)

    plt.suptitle(
        "Figure 7: Loss Function Ablation Study on ResNet-18 Backbone",
        fontsize=13,
        weight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out_path = os.path.join(output_figures_dir, "fig7_week3_loss_ablation.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Đã xuất Hình 7 (Loss Ablation): {out_path}", flush=True)


def plot_backbone_comparison(backbone_results_df: pd.DataFrame, output_figures_dir: str):
    """Hình 8: Đối chuẩn 5 kiến trúc Backbone & Tổ hợp Đa mô hình Ensemble."""
    os.makedirs(output_figures_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8))

    df_plot = backbone_results_df.copy().reset_index(drop=True)
    names = df_plot["display_name"].tolist()
    x = np.arange(len(names))
    w = 0.34

    # Panel A: Val MAE & Median AE
    ax0 = axes[0]
    mae_colors = [
        "#e63946" if "Ensemble" in n else "#2b5c8f" for n in names
    ]
    bars_mae = ax0.bar(x - w / 2, df_plot["mae"], w, label="Val MAE (°)", color=mae_colors, alpha=0.92)
    bars_med = ax0.bar(x + w / 2, df_plot["medae"], w, label="Median AE (°)", color="#2a9d8f", alpha=0.88)

    ax0.axhline(2.50, color="#d62828", linestyle="--", linewidth=1.4, label="Week 3 Target (2.50°)")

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
    ax0.set_xticklabels(names, rotation=20, ha="right", fontsize=9.2)
    ax0.set_ylim(0, df_plot["mae"].max() * 1.22)
    ax0.set_title("A. Validation MAE & Median Absolute Error by Architecture", fontsize=11.5, weight="bold")
    ax0.set_ylabel("Absolute Error (degrees °)", fontsize=10.5)
    ax0.legend(frameon=True, facecolor="white", loc="upper right", fontsize=9.0)

    # Panel B: Tỷ lệ đạt chuẩn lâm sàng (≤5° và ≤3°) + chú thích R²
    ax1 = axes[1]
    b_5 = ax1.bar(x - w / 2, df_plot["within_5deg_pct"], w, label="Within ±5° (%)", color="#1d3557", alpha=0.92)
    b_3 = ax1.bar(x + w / 2, df_plot["within_3deg_pct"], w, label="Within ±3° (%)", color="#f4a261", alpha=0.92)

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
    ax1.set_xticklabels(names, rotation=20, ha="right", fontsize=9.2)
    ax1.set_ylim(45, 102)
    ax1.set_title("B. Clinical Tolerance Rates (±5° / ±3°) & R² Score", fontsize=11.5, weight="bold")
    ax1.set_ylabel("Percentage of Validation Cases (%)", fontsize=10.5)
    ax1.legend(frameon=True, facecolor="white", loc="lower right", fontsize=9.2)

    plt.suptitle(
        "Figure 8: Benchmarking Modern Deep Backbones & Multi-Model Ensemble (Validation N=743)",
        fontsize=13,
        weight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out_path = os.path.join(output_figures_dir, "fig8_week3_backbone_comparison.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Đã xuất Hình 8 (Backbone & Ensemble Comparison): {out_path}", flush=True)


def plot_ensemble_scatter_and_subgroups(
    ensemble_pred_df: pd.DataFrame,
    ensemble_metrics: dict,
    model_title: str,
    output_figures_dir: str,
):
    """Hình 9: Parity Scatter Plot của mô hình Ensemble tốt nhất & Boxplot sai số theo 4 nhóm độ cong."""
    os.makedirs(output_figures_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")
    palette = {"Lordosis": "#2b5c8f", "Straight": "#e07a5f", "Kyphosis": "#d62828", "S-shaped": "#2a9d8f"}

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2))

    # Panel A: Parity Scatter Plot
    ax0 = axes[0]
    min_val = min(ensemble_pred_df["y_true"].min(), ensemble_pred_df["y_pred"].min()) - 3.0
    max_val = max(ensemble_pred_df["y_true"].max(), ensemble_pred_df["y_pred"].max()) + 3.0
    x_line = np.linspace(min_val, max_val, 200)

    ax0.fill_between(x_line, x_line - 5.0, x_line + 5.0, color="#a8dadc", alpha=0.28, label="Clinical Tolerance (±5°)")
    ax0.plot(x_line, x_line, color="black", linestyle="--", linewidth=1.7, label="Identity Line (y = x)")

    sns.scatterplot(
        data=ensemble_pred_df,
        x="y_true",
        y="y_pred",
        hue="curvature_type",
        palette=palette,
        alpha=0.72,
        s=38,
        edgecolor="white",
        linewidth=0.35,
        ax=ax0,
    )

    stats_text = (
        f"Model: {model_title}\n"
        f"N (Val) = {len(ensemble_pred_df)}\n"
        f"MAE = {ensemble_metrics['mae']:.3f}° | MedAE = {ensemble_metrics['medae']:.3f}°\n"
        f"RMSE = {ensemble_metrics['rmse']:.3f}° | Bias = {ensemble_metrics['bias']:+.3f}°\n"
        f"R² = {ensemble_metrics['r2']:.4f} | r = {ensemble_metrics['pearson_r']:.4f}\n"
        f"Within ±3°: {ensemble_metrics['within_3deg_pct']:.1f}% | ±5°: {ensemble_metrics['within_5deg_pct']:.1f}%"
    )
    ax0.text(
        0.03,
        0.97,
        stats_text,
        transform=ax0.transAxes,
        fontsize=8.8,
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#cccccc", alpha=0.93),
    )

    ax0.set_title("A. Parity Plot: Ground Truth vs. Predicted Cobb Angle", fontsize=11.5, weight="bold")
    ax0.set_xlabel("Ground Truth C2-C7 Cobb Angle (degrees °)", fontsize=10.5)
    ax0.set_ylabel("Predicted C2-C7 Cobb Angle (degrees °)", fontsize=10.5)
    ax0.set_xlim(min_val, max_val)
    ax0.set_ylim(min_val, max_val)
    ax0.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.5)

    # Panel B: Boxplot phân nhóm theo 4 hình thái độ cong
    ax1 = axes[1]
    order = ["Straight", "Lordosis", "S-shaped", "Kyphosis"]
    sns.boxplot(
        data=ensemble_pred_df,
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

    ax1.axhline(5.0, color="#d62828", linestyle="--", linewidth=1.3, label="Clinical Threshold (5.0°)")
    ax1.axhline(3.0, color="#1d3557", linestyle=":", linewidth=1.3, label="Strict Tolerance (3.0°)")

    y_max = ensemble_pred_df["abs_error"].max()
    for idx, cur in enumerate(order):
        sub = ensemble_pred_df[ensemble_pred_df["curvature_type"] == cur]
        mae_c = sub["abs_error"].mean()
        w5_c = (sub["abs_error"] <= 5.0).mean() * 100.0
        ax1.scatter([idx], [mae_c], color="white", edgecolor="black", s=55, zorder=5, label="Mean (MAE)" if idx == 0 else None)
        ax1.text(
            idx,
            y_max * 1.03,
            f"n={len(sub)}\nMAE={mae_c:.2f}°\n≤5°:{w5_c:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.3,
            weight="bold",
        )

    ax1.set_ylim(-0.3, y_max * 1.38)
    ax1.set_title("B. Absolute Error Distribution by Anatomical Curvature Type", fontsize=11.5, weight="bold")
    ax1.set_xlabel("Cervical Curvature Morphology", fontsize=10.5)
    ax1.set_ylabel("Absolute Prediction Error |y_pred - y_true| (°)", fontsize=10.5)
    ax1.legend(loc="upper center", ncol=3, frameon=True, facecolor="white", fontsize=8.5)

    plt.suptitle(
        f"Figure 9: Validation Parity & Anatomical Subgroup Analysis ({model_title})",
        fontsize=13,
        weight="bold",
        y=1.02,
    )
    plt.tight_layout()
    out_path = os.path.join(output_figures_dir, "fig9_week3_ensemble_scatter_and_subgroups.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Đã xuất Hình 9 (Ensemble Scatter & Subgroups): {out_path}", flush=True)
