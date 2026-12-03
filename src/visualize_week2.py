"""
Module Trực quan hóa Kết quả Tuần 2 (DPI 300):
- Hình 4: Minh họa Tiền xử lý ảnh X-quang (Raw vs CLAHE + Letterbox Padding)
- Hình 5: Đường cong huấn luyện (Validation MAE & R2 qua các Epochs)
- Hình 6: Biểu đồ Tương quan Dự đoán vs Thực tế (Validation Parity Plot)
"""

import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from dataset import apply_clahe_rgb, letterbox_pad_and_resize


def plot_preprocessing_samples(base_dir: str, output_figures_dir: str, img_size: int = 384):
    val_csv = os.path.join(base_dir, "data", "processed", "val.csv")
    img_dir = os.path.join(base_dir, "datasets-PNG", "datasets-PNG")
    df = pd.read_csv(val_csv)

    # Chọn 4 mẫu đại diện cho 4 loại độ cong
    samples = []
    for cur in ["Lordosis", "Straight", "Kyphosis", "S-shaped"]:
        sub = df[df["curvature_type"] == cur]
        if len(sub) > 0:
            samples.append(sub.iloc[0])

    fig, axes = plt.subplots(2, len(samples), figsize=(14, 7.5))
    fig.suptitle("Figure 4: X-ray Preprocessing Pipeline (Raw Radiograph vs. CLAHE + Letterbox Padding)",
                 fontsize=13, weight="bold", y=0.98)

    for col_idx, row in enumerate(samples):
        img_path = os.path.join(img_dir, row["image_file"])
        img_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        img_raw_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_clahe = apply_clahe_rgb(img_bgr)
        img_proc = letterbox_pad_and_resize(img_clahe, target_size=img_size)

        h0, w0 = img_raw_rgb.shape[:2]
        axes[0, col_idx].imshow(img_raw_rgb)
        axes[0, col_idx].set_title(f"{row['curvature_type']} ({row['patient_id']})\nRaw: {w0}x{h0} | Cobb: {row['cobb_angle']:.1f}°", fontsize=10)
        axes[0, col_idx].axis("off")

        axes[1, col_idx].imshow(img_proc)
        axes[1, col_idx].set_title(f"Preprocessed: {img_size}x{img_size}\nCLAHE + Aspect-Preserved Pad", fontsize=10)
        axes[1, col_idx].axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = os.path.join(output_figures_dir, "fig4_week2_preprocessing_samples.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[OK] Đã xuất Hình 4 (Preprocessing): {out_path}")


def plot_training_curves(histories: dict, output_figures_dir: str):
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    colors = ["#e63946", "#2a9d8f", "#1d3557", "#f4a261"]
    for idx, (exp_label, hist_df) in enumerate(histories.items()):
        c = colors[idx % len(colors)]
        axes[0].plot(hist_df["epoch"], hist_df["val_mae"], marker="o", markersize=4, linewidth=2.2, label=exp_label, color=c)
        axes[1].plot(hist_df["epoch"], hist_df["val_r2"], marker="s", markersize=4, linewidth=2.2, label=exp_label, color=c)

    axes[0].axhline(5.0, color="gray", linestyle="--", linewidth=1.2, label="Clinical Threshold (5.0°)")
    axes[0].set_title("Validation MAE Convergence Across Epochs", fontsize=12, weight="bold")
    axes[0].set_xlabel("Epoch", fontsize=11)
    axes[0].set_ylabel("Validation MAE (degrees °)", fontsize=11)
    axes[0].legend(frameon=True, facecolor="white")

    axes[1].set_title("Validation Coefficient of Determination (R²) Across Epochs", fontsize=12, weight="bold")
    axes[1].set_xlabel("Epoch", fontsize=11)
    axes[1].set_ylabel("Validation R²", fontsize=11)
    axes[1].set_ylim(bottom=max(0.0, axes[1].get_ylim()[0]))
    axes[1].legend(frameon=True, facecolor="white", loc="lower right")

    plt.suptitle("Figure 5: Week 2 Baseline Training & Convergence Comparison", fontsize=13, weight="bold", y=1.02)
    plt.tight_layout()
    out_path = os.path.join(output_figures_dir, "fig5_week2_training_curves.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Đã xuất Hình 5 (Training Curves): {out_path}")


def plot_val_scatter(pred_df: pd.DataFrame, model_title: str, metrics: dict, output_figures_dir: str):
    sns.set_theme(style="whitegrid")
    palette = {"Lordosis": "#2b5c8f", "Straight": "#e07a5f", "Kyphosis": "#d62828", "S-shaped": "#81b29a"}

    plt.figure(figsize=(8.5, 7.5))
    min_val = min(pred_df["y_true"].min(), pred_df["y_pred"].min()) - 3
    max_val = max(pred_df["y_true"].max(), pred_df["y_pred"].max()) + 3
    x_line = np.linspace(min_val, max_val, 200)

    # Vùng chấp nhận lâm sàng ±5°
    plt.fill_between(x_line, x_line - 5.0, x_line + 5.0, color="#a8dadc", alpha=0.25, label="Clinical Tolerance (±5°)")
    plt.plot(x_line, x_line, color="black", linestyle="--", linewidth=1.8, label="Identity Line (y = x)")

    sns.scatterplot(
        data=pred_df,
        x="y_true",
        y="y_pred",
        hue="curvature_type",
        palette=palette,
        alpha=0.72,
        s=42,
        edgecolor="white",
        linewidth=0.4,
    )

    stats_text = (
        f"Best Model: {model_title}\n"
        f"N (Val) = {len(pred_df)}\n"
        f"MAE = {metrics['mae']:.2f}°\n"
        f"RMSE = {metrics['rmse']:.2f}°\n"
        f"R² = {metrics['r2']:.3f} | r = {metrics['pearson_r']:.3f}\n"
        f"Within ±5°: {metrics['within_5deg_pct']:.1f}%"
    )
    plt.text(
        0.04, 0.96, stats_text,
        transform=plt.gca().transAxes,
        fontsize=10,
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="#cccccc", alpha=0.92),
    )

    plt.title(f"Figure 6: Predicted vs. Ground-Truth Cobb Angle on Validation Set ({model_title})", fontsize=12.5, weight="bold", pad=12)
    plt.xlabel("Ground Truth C2-C7 Cobb Angle (degrees °)", fontsize=11)
    plt.ylabel("Predicted C2-C7 Cobb Angle (degrees °)", fontsize=11)
    plt.xlim(min_val, max_val)
    plt.ylim(min_val, max_val)
    plt.legend(loc="lower right", frameon=True, facecolor="white")
    plt.tight_layout()

    out_path = os.path.join(output_figures_dir, "fig6_week2_val_scatter.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[OK] Đã xuất Hình 6 (Validation Scatter): {out_path}")
