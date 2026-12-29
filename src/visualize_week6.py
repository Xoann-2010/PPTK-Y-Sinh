"""
Module Trực quan hóa Kết quả Tuần 13 (tương ứng mã tuần 6, Hình 17–20, DPI 300):
- Hình 17: Lưới 2x4 đối chiếu 23 mốc giải phẫu dự đoán vs chuẩn vàng
- Hình 18: Độ chính xác định vị mốc theo đốt sống, tiến trình MAE Tuần 9→13 & cải thiện Gù cổ / Đuôi cực trị
- Hình 19: Dải khoảng bảo chứng độ phủ 95% Split-Conformal thích nghi trên 748 ca kiểm thử
- Hình 20: Giải cứu 10 ca ngoại lai Tuần 12 & Hồi quy Passing–Bablok Tổ hợp lai
"""

import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from vn_plot_i18n import apply_vn_mpl_style, tr_case_title, tr_curv, tr_subgroup


def plot_anatomical_keypoints_grid(case_items: list, output_figures_dir: str):
    """Hình 17: Lưới 2x4 trực quan hóa 23 mốc giải phẫu & đường bản đáy C2/C7."""
    os.makedirs(output_figures_dir, exist_ok=True)
    sns.set_theme(style="white")
    apply_vn_mpl_style()
    fig, axes = plt.subplots(
        2, 4,
        figsize=(17.2, 10.4),
        gridspec_kw={"hspace": 0.20, "wspace": 0.04},
    )

    for idx, item in enumerate(case_items):
        r = idx // 4
        c = idx % 4
        ax = axes[r, c]
        ax.imshow(item["gray"], cmap="gray", vmin=0, vmax=255)

        gt_c = item["gt_coords"]
        pr_c = item["pred_coords"]

        for k in range(4):
            ax.plot([gt_c[k, 0], pr_c[k, 0]], [gt_c[k, 1], pr_c[k, 1]], color="#ffffff", alpha=0.55, linewidth=0.9)

        ax.scatter(gt_c[:, 0], gt_c[:, 1], s=26, facecolors="none", edgecolors="#00e5ff", linewidths=1.25, label="23 mốc chuẩn vàng" if idx == 0 else None, zorder=4)
        ax.scatter(pr_c[:, 0], pr_c[:, 1], s=16, c="#ff4d6d", marker="x", linewidths=1.35, label="Dự đoán Dual-AnatFPN" if idx == 0 else None, zorder=5)

        ax.plot([gt_c[0, 0], gt_c[1, 0]], [gt_c[0, 1], gt_c[1, 1]], color="#06d6a0", linestyle="--", linewidth=1.8, label="Bản đáy C2/C7 chuẩn" if idx == 0 else None)
        ax.plot([gt_c[2, 0], gt_c[3, 0]], [gt_c[2, 1], gt_c[3, 1]], color="#06d6a0", linestyle="--", linewidth=1.8)

        ax.plot([pr_c[0, 0], pr_c[1, 0]], [pr_c[0, 1], pr_c[1, 1]], color="#ffd166", linestyle="-", linewidth=2.1, label="Bản đáy C2/C7 dự đoán" if idx == 0 else None)
        ax.plot([pr_c[2, 0], pr_c[3, 0]], [pr_c[2, 1], pr_c[3, 1]], color="#ffd166", linestyle="-", linewidth=2.1)

        ax.set_xlim(0, 384)
        ax.set_ylim(384, 0)
        title_col = "#d62828" if item["is_outlier"] else "#1e8e4e"
        ax.set_title(tr_case_title(item["title"]), fontsize=10.2, weight="bold", color=title_col, pad=6)

        ax.text(
            0.03, 0.03,
            f"Chuẩn={item['y_true']:+.1f}° | T11={item['y_w4']:+.1f}° | T13={item['y_w6']:+.1f}°\n"
            f"|Sai số| T11→T13: {item['err_w4']:.2f}°→{item['err_w6']:.2f}° | MRE={item['mre_px']:.2f}px",
            transform=ax.transAxes,
            fontsize=7.6,
            color="white",
            weight="bold",
            va="bottom",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="black", alpha=0.76, edgecolor="none"),
        )
        ax.axis("off")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=4, frameon=True, facecolor="white", fontsize=9.2)
    plt.suptitle(
        "Hình 17 (Tuần 13): Định vị 23 Mốc Xương & Bản đáy (Dual-AnatFPN, Suy luận chỉ từ Ảnh Kiểm thử N=748)",
        fontsize=12.6,
        weight="bold",
        y=0.985,
    )
    fig.subplots_adjust(left=0.015, right=0.985, top=0.885, bottom=0.02, hspace=0.20, wspace=0.04)
    out_path = os.path.join(output_figures_dir, "fig17_week6_anatomical_keypoints_grid.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Đã xuất Hình 17 (Lưới 23 mốc): {out_path}", flush=True)


def plot_paradigm_ablation_and_landmarks(
    table13_df: pd.DataFrame,
    table14_df: pd.DataFrame,
    output_figures_dir: str,
):
    """Hình 18: Định vị mốc theo vùng + Tiến trình MAE Tuần 9→13 + Cải thiện Gù cổ & Đuôi cực trị."""
    os.makedirs(output_figures_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")
    apply_vn_mpl_style()
    fig, axes = plt.subplots(1, 3, figsize=(18.4, 5.9))

    # Khung A: MRE (px) theo phân vùng giải phẫu
    ax0 = axes[0]
    reg_order = [
        ("C2 Region (0,1,4)", "Vùng C2"),
        ("C3-C5 Mid-Cervical (5..16)", "C3–C5"),
        ("C6 Region (17..20)", "Vùng C6"),
        ("C7 Region (2,3,21,22)", "Vùng C7"),
        ("C7 Endplate | Low C7 Vis (Occluded)", "C7 bị che mờ"),
    ]
    model_names = table13_df["Model"].unique().tolist()
    model_lbl_vn = {
        "ResNet-34-AnatFPN": "ResNet-34-AnatFPN",
        "ConvNeXt-AnatFPN": "ConvNeXt-AnatFPN",
        "Dual-AnatFPN": "Kép Dual-AnatFPN",
    }
    palette = ["#457b9d", "#2a9d8f", "#d62828"]
    x = np.arange(len(reg_order))
    width = 0.25

    max_mre = 0.0
    for m_idx, m_name in enumerate(model_names):
        vals = []
        for full_r, _ in reg_order:
            sub = table13_df[(table13_df["Model"] == m_name) & (table13_df["Anatomical Subset"] == full_r)]
            vals.append(float(sub["MRE (px)"].iloc[0]))
        max_mre = max(max_mre, max(vals))
        pos = x + (m_idx - 1) * width
        short_m = m_name.split(" (")[0]
        bars = ax0.bar(pos, vals, width=width, color=palette[m_idx], alpha=0.90, label=model_lbl_vn.get(short_m, short_m))
        for b, v in zip(bars, vals):
            ax0.text(b.get_x() + b.get_width() / 2.0, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6, weight="bold")

    ax0.set_xticks(x)
    ax0.set_xticklabels([r[1] for r in reg_order], fontsize=9.0)
    ax0.set_ylabel("Sai số định vị trung bình — MRE (px @ 384×384)", fontsize=9.6)
    ax0.set_ylim(0, max_mre * 1.26)
    ax0.set_title("A. Sai số Định vị 23 Mốc theo Vùng Giải phẫu", fontsize=10.8, weight="bold")
    ax0.legend(loc="upper left", frameon=True, facecolor="white", fontsize=8.1)

    # Khung B: Tiến trình MAE từ Tuần 9 -> Tuần 13 (Kiểm thử N = 748)
    ax1 = axes[1]
    pick_keys = [
        ("W2 Baseline: ResNet-34 (Smooth L1)", "T9\nR34"),
        ("W4 Best Single: ConvNeXt-Tiny (TTA-3)", "T11\nConvNeXt"),
        ("W4 Holistic Ensemble (5-Arch + TTA-3)", "T11\nToàn ảnh"),
        ("W6 Paradigm I (LDS): ConvNeXt-Tiny-LDS (TTA-3)", "T13\nCNX-LDS"),
        ("W6 Dual-AnatFPN Fusion Ensemble (TTA-3)", "T13\nDual-AnatFPN"),
        ("W6 Cross-Paradigm Hybrid Ensemble (TTA-3)", "T13\nTổ hợp lai"),
    ]
    p_labels, p_maes, p_w5 = [], [], []
    for full_k, short_k in pick_keys:
        row = table14_df[table14_df["Model / Paradigm"] == full_k].iloc[0]
        p_labels.append(short_k)
        p_maes.append(float(row["Test MAE (°)"]))
        p_w5.append(float(row["≤ 5° (%)"]))

    cols_b = ["#8d99ae", "#457b9d", "#1d3557", "#f4a261", "#2a9d8f", "#d62828"]
    xb = np.arange(len(p_labels))
    bars_b = ax1.bar(xb, p_maes, width=0.56, color=cols_b, alpha=0.92)
    ax1.set_xticks(xb)
    ax1.set_xticklabels(p_labels, fontsize=8.5)
    ax1.set_ylabel("MAE Kiểm thử Độc lập (độ °)", fontsize=9.8)
    min_b, max_b = min(p_maes), max(p_maes)
    ax1.set_ylim(max(0.0, min_b - 0.35), max_b + 0.38)
    for b, m_v, w5_v in zip(bars_b, p_maes, p_w5):
        ax1.text(b.get_x() + b.get_width() / 2.0, m_v + 0.025, f"{m_v:.3f}°\n({w5_v:.1f}%)", ha="center", va="bottom", fontsize=7.8, weight="bold")
    ax1.set_title("B. Tiến trình MAE & Đạt chuẩn ≤ 5° (Tuần 9 → Tuần 13)", fontsize=10.8, weight="bold")

    # Khung C: Cải thiện ở nhóm khó Gù cổ và Đuôi |y| >= 20°
    ax2 = axes[2]
    hard_keys = [
        ("W4 Holistic Ensemble (5-Arch + TTA-3)", "T11 Toàn ảnh"),
        ("W6 Paradigm I (LDS): ConvNeXt-Tiny-LDS (TTA-3)", "T13 LDS"),
        ("W6 Dual-AnatFPN Fusion Ensemble (TTA-3)", "T13 Dual-Anat"),
        ("W6 Cross-Paradigm Hybrid Ensemble (TTA-3)", "T13 Tổ hợp lai"),
        ("W6 Hybrid + Passing-Bablok Cal (Val-fitted)", "T13 Lai + PB"),
    ]
    h_lbls, kyp_vals, tail_vals = [], [], []
    for full_k, sk in hard_keys:
        row = table14_df[table14_df["Model / Paradigm"] == full_k].iloc[0]
        h_lbls.append(sk)
        kyp_vals.append(float(row["Kyphosis MAE (°)"]))
        tail_vals.append(float(row["Tail |y|≥20° MAE (°)"]))

    xh = np.arange(len(h_lbls))
    w_h = 0.34
    b1 = ax2.bar(xh - w_h / 2, kyp_vals, width=w_h, color="#e63946", alpha=0.88, label="Gù cổ (N=77)")
    b2 = ax2.bar(xh + w_h / 2, tail_vals, width=w_h, color="#1d3557", alpha=0.88, label="Đuôi |Cobb|≥20°")
    for b, v in zip(b1, kyp_vals):
        ax2.text(b.get_x() + b.get_width() / 2.0, v + 0.04, f"{v:.2f}°", ha="center", va="bottom", fontsize=7.8, weight="bold", color="#b81d29")
    for b, v in zip(b2, tail_vals):
        ax2.text(b.get_x() + b.get_width() / 2.0, v + 0.04, f"{v:.2f}°", ha="center", va="bottom", fontsize=7.8, weight="bold", color="#1d3557")

    ax2.set_xticks(xh)
    ax2.set_xticklabels(h_lbls, fontsize=8.3, rotation=12)
    ax2.set_ylabel("MAE Kiểm thử Phân nhóm (độ °)", fontsize=9.8)
    ax2.set_ylim(0, max(max(kyp_vals), max(tail_vals)) * 1.24)
    ax2.set_title("C. MAE Ca khó: Gù cổ & Đuôi Cực trị", fontsize=10.8, weight="bold")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", fontsize=8.3)

    plt.suptitle(
        "Hình 18 (Tuần 13): Độ chính xác Mốc Xương & Đối chuẩn Mô hình Giải phẫu (Kiểm thử N = 748)",
        fontsize=12.6,
        weight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = os.path.join(output_figures_dir, "fig18_week6_paradigm_ablation_and_landmarks.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Đã xuất Hình 18 (Mốc xương & đối chuẩn): {out_path}", flush=True)


def plot_conformal_prediction_intervals(
    y_true_test: np.ndarray,
    y_pred_test: np.ndarray,
    intervals: dict,
    table16_df: pd.DataFrame,
    output_figures_dir: str,
):
    """Hình 19: Dải dự đoán 95% Conformal thích nghi & Độ phủ/Độ rộng theo Hình thái."""
    os.makedirs(output_figures_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")
    apply_vn_mpl_style()
    fig, axes = plt.subplots(1, 2, figsize=(16.4, 5.9))

    # Khung A: 748 ca kiểm thử sắp xếp theo góc dự đoán
    ax0 = axes[0]
    order = np.argsort(y_pred_test)
    idx = np.arange(len(order))
    yp = y_pred_test[order]
    yt = y_true_test[order]
    lo = intervals["adap_95_low"][order]
    hi = intervals["adap_95_high"][order]
    cov = intervals["adap_95_cov"][order]

    ax0.fill_between(idx, lo, hi, color="#457b9d", alpha=0.26, label="Dải khoảng bảo chứng thích nghi 95%")
    ax0.plot(idx, yp, color="#1d3557", linewidth=1.4, label="Góc Cobb dự đoán (Tổ hợp lai)")
    ax0.scatter(idx[cov], yt[cov], s=10, color="#2a9d8f", alpha=0.65, label=f"Chuẩn vàng trong dải (n={int(cov.sum())})")
    ax0.scatter(idx[~cov], yt[~cov], s=26, color="#d62828", marker="x", linewidths=1.3, label=f"Chuẩn vàng ngoài dải (n={int((~cov).sum())})", zorder=5)

    cov_pct = float(np.mean(cov) * 100.0)
    mean_w = float(np.mean(hi - lo))
    ax0.set_xlabel("Thứ tự phim kiểm thử sắp theo góc dự đoán (0 → 747)", fontsize=9.8)
    ax0.set_ylabel("Góc Cobb Cổ C2–C7 (độ °)", fontsize=9.8)
    ax0.set_title(f"A. Khoảng Bảo chứng Thích nghi 95% (Độ phủ={cov_pct:.2f}%, Rộng TB={mean_w:.2f}°)", fontsize=10.5, weight="bold")
    ax0.legend(loc="upper left", frameon=True, facecolor="white", fontsize=8.1)

    # Khung B: Độ phủ 95% & Độ rộng trung bình theo 5 nhóm
    ax1 = axes[1]
    sub_95 = table16_df[table16_df["Nominal Level"] == "95%"]
    groups = ["All Test", "Straight", "Lordosis", "S-shaped", "Kyphosis"]
    homo_cov, adap_cov, homo_w, adap_w = [], [], [], []
    for g in groups:
        r_h = sub_95[(sub_95["Method"] == "Homoscedastic Split-Conformal") & (sub_95["Subgroup"] == g)].iloc[0]
        r_a = sub_95[(sub_95["Method"] == "Adaptive Normalized Split-Conformal") & (sub_95["Subgroup"] == g)].iloc[0]
        homo_cov.append(float(r_h["Empirical Coverage (%)"]))
        adap_cov.append(float(r_a["Empirical Coverage (%)"]))
        homo_w.append(float(r_h["Mean Width (°)"]))
        adap_w.append(float(r_a["Mean Width (°)"]))

    xg = np.arange(len(groups))
    w_b = 0.34
    bh = ax1.bar(xg - w_b / 2, homo_cov, width=w_b, color="#8d99ae", alpha=0.90, label="Khoảng cố định 95% (Đồng phương sai)")
    ba = ax1.bar(xg + w_b / 2, adap_cov, width=w_b, color="#2a9d8f", alpha=0.92, label="Khoảng thích nghi 95% (Chuẩn hóa)")
    ax1.axhline(95.0, color="#d62828", linestyle="--", linewidth=1.6, label="Mục tiêu danh nghĩa (95,0%)")

    for b, c_v, wid in zip(bh, homo_cov, homo_w):
        ax1.text(b.get_x() + b.get_width() / 2.0, c_v + 0.6, f"{c_v:.1f}%\n(R:{wid:.1f}°)", ha="center", va="bottom", fontsize=7.4, weight="bold", color="#4a4e69")
    for b, c_v, wid in zip(ba, adap_cov, adap_w):
        ax1.text(b.get_x() + b.get_width() / 2.0, c_v + 0.6, f"{c_v:.1f}%\n(R:{wid:.1f}°)", ha="center", va="bottom", fontsize=7.4, weight="bold", color="#1b6b61")

    ax1.set_xticks(xg)
    ax1.set_xticklabels([tr_subgroup(g) for g in groups], fontsize=9.1)
    ax1.set_ylabel("Độ phủ thực nghiệm 95% (%)", fontsize=9.8)
    ax1.set_ylim(75.0, 108.5)
    ax1.set_title("B. Độ phủ Thực nghiệm & Độ rộng Khoảng theo Nhóm (Mức 95%)", fontsize=10.5, weight="bold")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.0)

    plt.suptitle(
        "Hình 19 (Tuần 13): Khoảng Dự đoán Bảo chứng Không Tham số (Hiệu chuẩn Thẩm định N=743 → Kiểm thử N=748)",
        fontsize=12.4,
        weight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = os.path.join(output_figures_dir, "fig19_week6_conformal_prediction_intervals.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Đã xuất Hình 19 (Conformal Split): {out_path}", flush=True)


def plot_cross_paradigm_diagnostics(
    table15_df: pd.DataFrame,
    y_true_test: np.ndarray,
    y_hybrid_cal_test: np.ndarray,
    table14_df: pd.DataFrame,
    pb_cal_test: dict,
    output_figures_dir: str,
):
    """Hình 20: Giải cứu 10 ca ngoại lai Tuần 12 & Thỏa thuận Passing–Bablok Tổ hợp lai."""
    os.makedirs(output_figures_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")
    apply_vn_mpl_style()
    fig, axes = plt.subplots(1, 2, figsize=(16.4, 6.2))

    # Khung A: Biểu đồ quả tạ giải cứu 10 ca ngoại lai
    ax0 = axes[0]
    df_p = table15_df[table15_df["Patient ID"] != "Mean (Top 10)"].copy().iloc[::-1].reset_index(drop=True)
    yp = np.arange(len(df_p))

    e4 = df_p["|Err_W4| (°)"].values.astype(float)
    e6 = df_p["|Err_W6| (°)"].values.astype(float)
    lbls = [f"{r['Patient ID']} ({tr_curv(r['Curvature'])})" for _, r in df_p.iterrows()]

    for i in range(len(df_p)):
        improved = e6[i] < e4[i]
        seg_col = "#2a9d8f" if improved else "#f4a261"
        ax0.plot([e4[i], e6[i]], [yp[i], yp[i]], color=seg_col, linewidth=2.6, zorder=2)
        rmax = max(e4[i], e6[i])
        delta = e6[i] - e4[i]
        txt_col = "#1b6b61" if improved else "#b5651d"
        ax0.text(rmax + 0.45, yp[i], f"{delta:+.2f}°", va="center", ha="left", fontsize=8.2, weight="bold", color=txt_col)

    ax0.scatter(e4, yp, s=62, color="#d62828", zorder=4, label="|Sai số| Toàn ảnh T11 (TTA-3)")
    ax0.scatter(e6, yp, s=62, color="#1d3557", marker="D", zorder=5, label="|Sai số| Tổ hợp lai T13")
    ax0.axvline(5.0, color="#6c757d", linestyle="--", linewidth=1.2, label="Dung sai lâm sàng (±5°)")

    ax0.set_yticks(yp)
    ax0.set_yticklabels(lbls, fontsize=8.6)
    ax0.set_xlim(0.0, max(max(e4), max(e6)) + 3.8)
    ax0.set_xlabel("Sai số tuyệt đối |Dự đoán − Chuẩn vàng| (độ °)", fontsize=9.8)
    mean_d = float(np.mean(e6 - e4))
    ax0.set_title(f"A. Giải cứu 10 Ca Ngoại lai Tuần 12 (TB Δ|Sai số| = {mean_d:+.2f}°)", fontsize=10.8, weight="bold")
    ax0.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.0)

    # Khung B: Tương quan + Passing-Bablok của Tổ hợp lai T13 sau hiệu chỉnh PB
    ax1 = axes[1]
    abs_err = np.abs(y_hybrid_cal_test - y_true_test)
    within5 = abs_err <= 5.0
    ax1.scatter(y_true_test[within5], y_hybrid_cal_test[within5], s=18, alpha=0.58, color="#2a9d8f", label=f"Trong ngưỡng ±5° (n={int(within5.sum())})")
    ax1.scatter(y_true_test[~within5], y_hybrid_cal_test[~within5], s=26, alpha=0.80, color="#d62828", marker="^", label=f"Vượt > 5° (n={int((~within5).sum())})")

    lims = [min(y_true_test.min(), y_hybrid_cal_test.min()) - 3.0, max(y_true_test.max(), y_hybrid_cal_test.max()) + 3.0]
    ax1.plot(lims, lims, color="black", linestyle="--", linewidth=1.4, label="Đường đồng nhất (y = x)")
    x_line = np.linspace(lims[0], lims[1], 100)
    y_pb = pb_cal_test["slope"] * x_line + pb_cal_test["intercept"]
    ax1.plot(x_line, y_pb, color="#1d3557", linewidth=2.0, label=f"Passing–Bablok (góc={pb_cal_test['slope']:.3f})")

    cal_row = table14_df[table14_df["Model / Paradigm"] == "W6 Hybrid + Passing-Bablok Cal (Val-fitted)"].iloc[0]
    p_pb = float(cal_row["Prop Bias p"])
    p_txt = "p<0.0001" if p_pb < 1e-4 else f"p={p_pb:.4f}"
    ax1.text(
        0.03, 0.97,
        f"MAE Kiểm thử = {cal_row['Test MAE (°)']:.4f}° | RMSE = {cal_row['RMSE (°)']:.4f}°\n"
        f"Đạt ±5° = {cal_row['≤ 5° (%)']:.2f}% | ICC(2,1) = {cal_row['ICC(2,1)']:.4f}\n"
        f"Hệ số góc PB = {pb_cal_test['slope']:.3f} [{pb_cal_test['slope_ci_low']:.3f}, {pb_cal_test['slope_ci_high']:.3f}]\n"
        f"Hệ số chặn PB = {pb_cal_test['intercept']:+.2f}° [{pb_cal_test['intercept_ci_low']:+.2f}, {pb_cal_test['intercept_ci_high']:+.2f}]\n"
        f"Sai số tỷ lệ = {cal_row['Prop Bias Slope']:+.5f} ({p_txt})",
        transform=ax1.transAxes,
        fontsize=8.0,
        va="top",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cccccc", alpha=0.94),
    )

    ax1.set_xlim(lims)
    ax1.set_ylim(lims)
    ax1.set_xlabel("Góc Cobb Cổ Chuẩn vàng (độ °)", fontsize=9.8)
    ax1.set_ylabel("Dự đoán Tổ hợp lai Tuần 13 Hiệu chỉnh (độ °)", fontsize=9.8)
    ax1.set_title("B. Đồng thuận Tổ hợp lai Hiệu chỉnh (Kiểm thử N = 748)", fontsize=10.8, weight="bold")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.0)

    plt.suptitle(
        "Hình 20 (Tuần 13): Phân tích Giải cứu Ngoại lai & Chẩn đoán Tổ hợp lai Không Rò rỉ",
        fontsize=12.6,
        weight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = os.path.join(output_figures_dir, "fig20_week6_cross_paradigm_diagnostics.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Đã xuất Hình 20 (Chẩn đoán tổ hợp lai): {out_path}", flush=True)
