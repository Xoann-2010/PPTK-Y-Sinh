"""
Module Trực quan hóa Kết quả Tuần 9 (tương ứng mã tuần 2, DPI 300):
- Hình 4: Minh họa Tiền xử lý ảnh X-quang (Ảnh gốc vs CLAHE + Đệm viền đồng tỷ lệ)
- Hình 5: Đường cong huấn luyện (MAE & R² thẩm định qua các vòng huấn luyện)
- Hình 6: Biểu đồ tương quan dự đoán vs chuẩn vàng trên tập thẩm định
"""

import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from dataset import apply_clahe_rgb, letterbox_pad_and_resize
from vn_plot_i18n import CURV_VN, apply_vn_mpl_style, tr_curv, tr_model


def plot_preprocessing_samples(base_dir: str, output_figures_dir: str, img_size: int = 384):
    val_csv = os.path.join(base_dir, "data", "processed", "val.csv")
    img_dir = os.path.join(base_dir, "data", "raw", "datasets-PNG", "datasets-PNG")
    df = pd.read_csv(val_csv)
    apply_vn_mpl_style()

    # Chọn 4 mẫu đại diện cho 4 nhóm hình thái
    samples = []
    for cur in ["Lordosis", "Straight", "Kyphosis", "S-shaped"]:
        sub = df[df["curvature_type"] == cur]
        if len(sub) > 0:
            samples.append(sub.iloc[0])

    fig, axes = plt.subplots(2, len(samples), figsize=(14, 7.5))
    fig.suptitle(
        "Hình 4 (Tuần 9): Quy trình Tiền xử lý X-quang (Ảnh gốc vs. CLAHE + Đệm viền Đồng tỷ lệ)",
        fontsize=12.8,
        weight="bold",
        y=0.98,
    )

    for col_idx, row in enumerate(samples):
        img_path = os.path.join(img_dir, row["image_file"])
        img_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
        img_raw_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        img_clahe = apply_clahe_rgb(img_bgr)
        img_proc = letterbox_pad_and_resize(img_clahe, target_size=img_size)

        h0, w0 = img_raw_rgb.shape[:2]
        axes[0, col_idx].imshow(img_raw_rgb)
        axes[0, col_idx].set_title(
            f"{tr_curv(row['curvature_type'])} ({row['patient_id']})\nẢnh gốc: {w0}×{h0} | Cobb: {row['cobb_angle']:.1f}°",
            fontsize=10,
        )
        axes[0, col_idx].axis("off")

        axes[1, col_idx].imshow(img_proc)
        axes[1, col_idx].set_title(
            f"Sau xử lý: {img_size}×{img_size}\nCLAHE + Đệm viền giữ tỷ lệ",
            fontsize=10,
        )
        axes[1, col_idx].axis("off")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = os.path.join(output_figures_dir, "fig4_week2_preprocessing_samples.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[OK] Đã xuất Hình 4 (Tiền xử lý): {out_path}")


def plot_training_curves(histories: dict, output_figures_dir: str):
    sns.set_theme(style="whitegrid")
    apply_vn_mpl_style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    colors = ["#e63946", "#2a9d8f", "#1d3557", "#f4a261"]
    for idx, (exp_label, hist_df) in enumerate(histories.items()):
        c = colors[idx % len(colors)]
        lbl_vn = tr_model(exp_label)
        axes[0].plot(hist_df["epoch"], hist_df["val_mae"], marker="o", markersize=4, linewidth=2.2, label=lbl_vn, color=c)
        axes[1].plot(hist_df["epoch"], hist_df["val_r2"], marker="s", markersize=4, linewidth=2.2, label=lbl_vn, color=c)

    axes[0].axhline(5.0, color="gray", linestyle="--", linewidth=1.2, label="Ngưỡng lâm sàng (5,0°)")
    axes[0].set_title("Hội tụ MAE trên Tập Thẩm định qua Các Vòng", fontsize=11.5, weight="bold")
    axes[0].set_xlabel("Vòng huấn luyện (Epoch)", fontsize=10.5)
    axes[0].set_ylabel("MAE Thẩm định (độ °)", fontsize=10.5)
    axes[0].legend(frameon=True, facecolor="white")

    axes[1].set_title("Hệ số Xác định (R²) Tập Thẩm định qua Các Vòng", fontsize=11.5, weight="bold")
    axes[1].set_xlabel("Vòng huấn luyện (Epoch)", fontsize=10.5)
    axes[1].set_ylabel("R² Thẩm định", fontsize=10.5)
    axes[1].set_ylim(bottom=max(0.0, axes[1].get_ylim()[0]))
    axes[1].legend(frameon=True, facecolor="white", loc="lower right")

    plt.suptitle("Hình 5 (Tuần 9): So sánh Hội tụ Huấn luyện Các Mô hình Cơ sở", fontsize=13, weight="bold", y=1.02)
    plt.tight_layout()
    out_path = os.path.join(output_figures_dir, "fig5_week2_training_curves.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Đã xuất Hình 5 (Đường cong huấn luyện): {out_path}")


def plot_val_scatter(pred_df: pd.DataFrame, model_title: str, metrics: dict, output_figures_dir: str):
    sns.set_theme(style="whitegrid")
    apply_vn_mpl_style()
    palette_vn = {
        CURV_VN["Lordosis"]: "#2b5c8f",
        CURV_VN["Straight"]: "#e07a5f",
        CURV_VN["Kyphosis"]: "#d62828",
        CURV_VN["S-shaped"]: "#81b29a",
    }
    df_p = pred_df.copy()
    df_p["hinh_thai"] = df_p["curvature_type"].map(CURV_VN)

    plt.figure(figsize=(8.5, 7.5))
    min_val = min(df_p["y_true"].min(), df_p["y_pred"].min()) - 3
    max_val = max(df_p["y_true"].max(), df_p["y_pred"].max()) + 3
    x_line = np.linspace(min_val, max_val, 200)

    # Vùng chấp nhận lâm sàng ±5°
    plt.fill_between(x_line, x_line - 5.0, x_line + 5.0, color="#a8dadc", alpha=0.25, label="Vùng dung sai lâm sàng (±5°)")
    plt.plot(x_line, x_line, color="black", linestyle="--", linewidth=1.8, label="Đường đồng nhất (y = x)")

    sns.scatterplot(
        data=df_p,
        x="y_true",
        y="y_pred",
        hue="hinh_thai",
        palette=palette_vn,
        alpha=0.72,
        s=42,
        edgecolor="white",
        linewidth=0.4,
    )

    m_vn = tr_model(model_title)
    stats_text = (
        f"Mô hình tốt nhất: {m_vn}\n"
        f"N (Thẩm định) = {len(df_p)}\n"
        f"MAE = {metrics['mae']:.2f}°\n"
        f"RMSE = {metrics['rmse']:.2f}°\n"
        f"R² = {metrics['r2']:.3f} | r = {metrics['pearson_r']:.3f}\n"
        f"Trong ngưỡng ±5°: {metrics['within_5deg_pct']:.1f}%"
    )
    plt.text(
        0.04, 0.96, stats_text,
        transform=plt.gca().transAxes,
        fontsize=10,
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="#cccccc", alpha=0.92),
    )

    plt.title(f"Hình 6 (Tuần 9): Góc Cobb Dự đoán vs. Chuẩn vàng trên Tập Thẩm định ({m_vn})", fontsize=12.0, weight="bold", pad=12)
    plt.xlabel("Góc Cobb C2–C7 Chuẩn vàng (độ °)", fontsize=11)
    plt.ylabel("Góc Cobb C2–C7 Dự đoán (độ °)", fontsize=11)
    plt.xlim(min_val, max_val)
    plt.ylim(min_val, max_val)
    plt.legend(loc="lower right", frameon=True, facecolor="white", title="Hình thái")
    plt.tight_layout()

    out_path = os.path.join(output_figures_dir, "fig6_week2_val_scatter.png")
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[OK] Đã xuất Hình 6 (Phân tán Thẩm định): {out_path}")
