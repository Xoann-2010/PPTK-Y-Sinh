"""
Module Trực quan hóa Kết quả Tuần 14 (tương ứng mã tuần 7, Hình 21–24, DPI 300):
- Hình 21: Lưới 2x4 minh họa Giai đoạn 2 Phóng đại ảnh gốc (tinh chỉnh 23 mốc & khung cắt GĐ1).
- Hình 22: Định vị 23 mốc GĐ1 vs GĐ2 + Tiến hóa MAE Tuần 9→14 + Thẩm định góc thay thế C2–C6.
- Hình 23: Ma trận nhầm lẫn 4 lớp Hình thái + Đường cong ROC đa lớp + Đối sánh F1.
- Hình 24: Độ phủ 95% CQR-Mondrian & Đường cong Sàng lọc Chuyển tuyến Thế hệ 1 (T12) vs Thế hệ 2 (T14).
"""

import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import auc, roc_curve
from sklearn.preprocessing import label_binarize

from dataset_week7 import CURVATURE_CLASSES
from vn_plot_i18n import apply_vn_mpl_style, tr_case_title, tr_curv, tr_subgroup


CURVATURE_CLASSES_VN = [tr_curv(c) for c in CURVATURE_CLASSES]


def plot_coarse_to_fine_zoom_comparison(case_items: list, output_figures_dir: str):
    """Hình 21: Lưới 2x4 minh họa Giai đoạn 2 Phóng đại vùng cổ (192x192 DSNT) kèm khung GĐ1."""
    os.makedirs(output_figures_dir, exist_ok=True)
    sns.set_theme(style="white")
    apply_vn_mpl_style()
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

        ax.scatter(gt_r[:, 0], gt_r[:, 1], s=28, facecolors="none", edgecolors="#00e5ff", linewidths=1.3, label="23 mốc chuẩn vàng" if idx == 0 else None, zorder=4)
        ax.scatter(s1_r[:, 0], s1_r[:, 1], s=18, c="#ffb703", marker="+", linewidths=1.2, label="Giai đoạn 1 (Thô)" if idx == 0 else None, zorder=4)
        ax.scatter(s2_r[:, 0], s2_r[:, 1], s=18, c="#ff4d6d", marker="x", linewidths=1.35, label="Giai đoạn 2 (Zoom-FPN)" if idx == 0 else None, zorder=5)

        ax.plot([gt_r[0, 0], gt_r[1, 0]], [gt_r[0, 1], gt_r[1, 1]], color="#06d6a0", linestyle="--", linewidth=1.8, label="C2/C7 chuẩn" if idx == 0 else None)
        ax.plot([gt_r[2, 0], gt_r[3, 0]], [gt_r[2, 1], gt_r[3, 1]], color="#06d6a0", linestyle="--", linewidth=1.8)
        ax.plot([s2_r[0, 0], s2_r[1, 0]], [s2_r[0, 1], s2_r[1, 1]], color="#ffd166", linestyle="-", linewidth=2.1, label="C2/C7 GĐ2" if idx == 0 else None)
        ax.plot([s2_r[2, 0], s2_r[3, 0]], [s2_r[2, 1], s2_r[3, 1]], color="#ffd166", linestyle="-", linewidth=2.1)

        # Ảnh thu nhỏ góc trên-phải: toàn ảnh GĐ1 kèm khung cắt xanh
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
        ax.set_title(tr_case_title(item["title"]), fontsize=10.2, weight="bold", color=col_t, pad=6)
        ax.text(
            0.03, 0.03,
            f"Chuẩn={item['y_true']:+.1f}° | T14={item['y_w7']:+.1f}° (|Sai số|={item['err_w7']:.2f}°)\n"
            f"MRE GĐ1→GĐ2: {item['mre_s1']:.2f}→{item['mre_s2']:.2f}px | {tr_curv(item['pred_curv'])}",
            transform=ax.transAxes,
            fontsize=7.4,
            color="white",
            weight="bold",
            va="bottom",
            bbox=dict(boxstyle="round,pad=0.26", facecolor="black", alpha=0.78, edgecolor="none"),
        )
        ax.axis("off")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=5, frameon=True, facecolor="white", fontsize=9.0)
    plt.suptitle(
        "Hình 21 (Tuần 14): Thác Phóng đại 2 Giai đoạn Từ Ảnh gốc (Khung cắt GĐ1 → GĐ2 DSNT 192×192, Kiểm thử N=748)",
        fontsize=12.5,
        weight="bold",
        y=0.985,
    )
    fig.subplots_adjust(left=0.015, right=0.985, top=0.885, bottom=0.02, hspace=0.22, wspace=0.04)
    out_path = os.path.join(output_figures_dir, "fig21_week7_coarse_to_fine_zoom_comparison.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Đã xuất Hình 21 (Phóng đại từ thô đến tinh): {out_path}", flush=True)


def plot_grand_progression_and_landmarks(
    table17_df: pd.DataFrame,
    table18_df: pd.DataFrame,
    c26_df: pd.DataFrame,
    output_figures_dir: str,
):
    """Hình 22: MRE GĐ1 vs GĐ2/Thác + Tiến hóa MAE Tuần 9→14 + Góc thay thế C2–C6."""
    os.makedirs(output_figures_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")
    apply_vn_mpl_style()
    fig, axes = plt.subplots(1, 3, figsize=(18.6, 6.0))

    # Khung A: MRE (px @ 384) của Giai đoạn 1 vs Giai đoạn 2 vs Thác
    ax0 = axes[0]
    m_all = table17_df["Model"].unique().tolist()
    pick_m = [m_all[0], m_all[3], m_all[4]]
    short_m = ["T13 GĐ1 Kép", "T14 GĐ2 Kép", "T14 Thác (GĐ1+GĐ2)"]
    regs = [
        ("All 23 Landmarks", "Đủ 23 mốc"),
        ("C2 Endplate (0,1)", "Bản đáy C2"),
        ("C7 Endplate (2,3)", "Bản đáy C7"),
        ("C7 Endplate | Low C7 Vis", "C7 che mờ"),
    ]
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
    ax0.set_xticklabels([r[1] for r in regs], fontsize=9.0)
    ax0.set_ylabel("MRE (px trên khung 384×384)", fontsize=9.8)
    ax0.set_ylim(0, mx * 1.25)
    ax0.set_title("A. Định vị Mốc: GĐ1 vs. GĐ2 Phóng đại", fontsize=10.6, weight="bold")
    ax0.legend(loc="upper left", frameon=True, facecolor="white", fontsize=8.1)

    # Khung B: Tiến hóa MAE Tuần 9 -> Tuần 14
    ax1 = axes[1]
    prog_specs = [
        ("W2 Baseline: ResNet-34 (Smooth L1)", "T9\nR34"),
        ("W4 Holistic Ensemble (5-Arch + TTA-3)", "T11\nToàn ảnh"),
        ("W6 Stage-1 Dual-AnatFPN (TTA-3)", "T13\nGĐ1-Kép"),
        ("W6 Cross-Paradigm Hybrid (TTA-3)", "T13\nLai"),
        ("W7 Stage-2 Dual-ZoomFPN (TTA-3)", "T14\nGĐ2-Zoom"),
        ("W7 Multi-Stage Cascade Ensemble (TTA-3)", "T14\nThác"),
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
    ax1.set_xticklabels(lbls, fontsize=8.4)
    ax1.set_ylabel("MAE Kiểm thử Độc lập (độ °)", fontsize=9.8)
    ax1.set_ylim(min(maes) - 0.35, max(maes) + 0.35)
    for b, m_v, w_v in zip(bars1, maes, w5s):
        ax1.text(b.get_x() + b.get_width() / 2.0, m_v + 0.02, f"{m_v:.3f}°\n({w_v:.1f}%)", ha="center", va="bottom", fontsize=7.6, weight="bold")
    ax1.set_title("B. Tiến trình MAE & Đạt chuẩn ≤ 5° (Tuần 9 → 14)", fontsize=10.6, weight="bold")

    # Khung C: Góc thay thế C2-C6 vs Mô hình thác C2-C7 đầy đủ
    ax2 = axes[2]
    subs = [
        ("All Test", "Toàn tập\n(N=748)"),
        ("High C7 Vis", "C7 rõ\n(N=374)"),
        ("Low C7 Vis", "C7 che mờ\n(N=374)"),
    ]
    sur_mae, full_mae, r_vals = [], [], []
    for k_sub, _ in subs:
        row = c26_df[c26_df["Subset"].str.contains(k_sub, regex=False)].iloc[0]
        sur_mae.append(float(row["Surrogate MAE (°)"]))
        full_mae.append(float(row["Full C2-C7 Cascade MAE (°)"]))
        r_vals.append(float(row["Pearson r (C2-C6 vs C2-C7)"]))

    xc = np.arange(len(subs))
    wc = 0.34
    bs = ax2.bar(xc - wc / 2, sur_mae, width=wc, color="#457b9d", alpha=0.90, label="Góc thay thế C2–C6→C2–C7")
    bf = ax2.bar(xc + wc / 2, full_mae, width=wc, color="#d62828", alpha=0.90, label="Mô hình thác C2–C7 đầy đủ")
    for b, v, rv in zip(bs, sur_mae, r_vals):
        ax2.text(b.get_x() + b.get_width() / 2.0, v + 0.05, f"{v:.2f}°\n(r={rv:.2f})", ha="center", va="bottom", fontsize=7.6, weight="bold", color="#1d3557")
    for b, v in zip(bf, full_mae):
        ax2.text(b.get_x() + b.get_width() / 2.0, v + 0.05, f"{v:.2f}°", ha="center", va="bottom", fontsize=7.8, weight="bold", color="#b81d29")
    ax2.set_xticks(xc)
    ax2.set_xticklabels([s[1] for s in subs], fontsize=8.8)
    ax2.set_ylabel("MAE so với Góc Cobb C2–C7 thật (độ °)", fontsize=9.8)
    ax2.set_ylim(0, max(max(sur_mae), max(full_mae)) * 1.28)
    ax2.set_title("C. Góc thay thế C2–C6 vs. Đầy đủ C2–C7 (Che mờ C7)", fontsize=10.6, weight="bold")
    ax2.legend(loc="upper left", frameon=True, facecolor="white", fontsize=8.1)

    plt.suptitle(
        "Hình 22 (Tuần 14): Định vị Mốc Thác Đa giai đoạn, Tiến trình Tuần 9–14 & Thẩm định C2–C6",
        fontsize=12.6,
        weight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = os.path.join(output_figures_dir, "fig22_week7_grand_progression_and_landmarks.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Đã xuất Hình 22 (Tiến trình tổng hợp): {out_path}", flush=True)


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
    apply_vn_mpl_style()
    fig, axes = plt.subplots(1, 3, figsize=(18.6, 5.8))

    # Khung A: Ma trận nhầm lẫn chuẩn hóa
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
        xticklabels=CURVATURE_CLASSES_VN,
        yticklabels=CURVATURE_CLASSES_VN,
        cbar=False,
        annot_kws={"size": 9.0, "weight": "bold"},
        ax=ax0,
    )
    acc = float(cls_df.iloc[-1]["Accuracy (%)"])
    kap = float(cls_df.iloc[-1]["Cohen Kappa"])
    ax0.set_xlabel("Hình thái dự đoán", fontsize=9.8)
    ax0.set_ylabel("Hình thái chuẩn vàng", fontsize=9.8)
    ax0.set_title(f"A. Ma trận Nhầm lẫn Thác T14 (Độ ch.xác={acc:.2f}%, κ={kap:.3f})", fontsize=10.4, weight="bold")

    # Khung B: Đường cong ROC đa lớp
    ax1 = axes[1]
    y_bin = label_binarize(y_curv_test_idx, classes=[0, 1, 2, 3])
    roc_cols = ["#2a9d8f", "#457b9d", "#f4a261", "#d62828"]
    all_fpr = np.linspace(0, 1, 200)
    mean_tpr = np.zeros_like(all_fpr)
    for c_i, c_name_vn in enumerate(CURVATURE_CLASSES_VN):
        fpr, tpr, _ = roc_curve(y_bin[:, c_i], probs_cas_test[:, c_i])
        roc_auc = auc(fpr, tpr)
        mean_tpr += np.interp(all_fpr, fpr, tpr)
        ax1.plot(fpr, tpr, color=roc_cols[c_i], linewidth=2.0, label=f"{c_name_vn} (AUC = {roc_auc:.3f})")
    mean_tpr /= 4.0
    macro_auc = auc(all_fpr, mean_tpr)
    ax1.plot(all_fpr, mean_tpr, color="black", linestyle=":", linewidth=2.2, label=f"Trung bình vĩ mô (AUC = {macro_auc:.3f})")
    ax1.plot([0, 1], [0, 1], color="#cccccc", linestyle="--", linewidth=1.2)
    ax1.set_xlabel("Tỷ lệ dương tính giả (FPR)", fontsize=9.8)
    ax1.set_ylabel("Tỷ lệ dương tính thật (TPR)", fontsize=9.8)
    ax1.set_title("B. Đường cong ROC Một-chọi-Tất cả (Kiểm thử N = 748)", fontsize=10.4, weight="bold")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.1)

    # Khung C: So sánh F1 từng lớp
    ax2 = axes[2]
    f1_cols = ["F1 Lordosis (%)", "F1 Straight (%)", "F1 S-shaped (%)", "F1 Kyphosis (%)"]
    m_lbls = ["Luật ngưỡng Cobb", "Hình học 12 biến mốc", "Đa tác vụ Thác T14"]
    m_colors = ["#8d99ae", "#457b9d", "#d62828"]
    x = np.arange(4)
    w = 0.25
    for mi in range(3):
        vals = [float(cls_df.iloc[mi][fc]) for fc in f1_cols]
        bars = ax2.bar(x + (mi - 1) * w, vals, width=w, color=m_colors[mi], alpha=0.92, label=m_lbls[mi])
        for b, v in zip(bars, vals):
            ax2.text(b.get_x() + b.get_width() / 2.0, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.4, weight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(CURVATURE_CLASSES_VN, fontsize=9.2)
    ax2.set_ylabel("Điểm F1 từng lớp (%)", fontsize=9.8)
    ax2.set_ylim(0, 112.0)
    ax2.set_title("C. Điểm F1 từng lớp: Luật Cobb vs. Thác T14", fontsize=10.4, weight="bold")
    ax2.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.1)

    plt.suptitle(
        "Hình 23 (Tuần 14): Chẩn đoán Tự động 4 Lớp Hình thái Cổ trên Tập Kiểm thử (N = 748)",
        fontsize=12.6,
        weight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = os.path.join(output_figures_dir, "fig23_week7_morphology_confusion_and_roc.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Đã xuất Hình 23 (Hình thái & ROC): {out_path}", flush=True)


def plot_mondrian_conformal_and_triage(
    table16_w6_df: pd.DataFrame,
    table20_conf_df: pd.DataFrame,
    triage_w5_df: pd.DataFrame,
    triage_w7_df: pd.DataFrame,
    output_figures_dir: str,
):
    """Hình 24: Độ phủ 95% CQR-Mondrian vs T13 + Đường cong Chuyển tuyến Thế hệ 1 (T12) vs Thế hệ 2 (T14)."""
    os.makedirs(output_figures_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")
    apply_vn_mpl_style()
    fig, axes = plt.subplots(1, 2, figsize=(16.6, 6.0))

    # Khung A: So sánh độ phủ 95% (Thích nghi T13 vs CQR-Mondrian T14)
    ax0 = axes[0]
    w6_95 = table16_w6_df[(table16_w6_df["Nominal Level"] == "95%") & (table16_w6_df["Method"].str.startswith("Adaptive"))]
    w7_95 = table20_conf_df[(table20_conf_df["Nominal Level"] == "95%") & (table20_conf_df["Method"].str.contains("Mondrian"))]
    groups = ["All Test", "Straight", "Lordosis", "S-shaped", "Kyphosis", "Low C7 Vis (<Med)"]
    g_short = ["Toàn tập", "Thẳng cổ", "Ưỡn cổ", "Cong chữ S", "Gù cổ", "C7 che mờ"]

    cov6, cov7, wid7 = [], [], []
    for g in groups:
        cov6.append(float(w6_95[w6_95["Subgroup"] == g]["Empirical Coverage (%)"].iloc[0]))
        r7 = w7_95[w7_95["Subgroup"] == g].iloc[0]
        cov7.append(float(r7["Empirical Coverage (%)"]))
        wid7.append(float(r7["Mean Width (°)"]))

    xg = np.arange(len(groups))
    w_b = 0.35
    b6 = ax0.bar(xg - w_b / 2, cov6, width=w_b, color="#8d99ae", alpha=0.90, label="Tuần 13: Conformal thích nghi")
    b7 = ax0.bar(xg + w_b / 2, cov7, width=w_b, color="#2a9d8f", alpha=0.92, label="Tuần 14: CQR-Mondrian theo chế độ")
    ax0.axhline(95.0, color="#d62828", linestyle="--", linewidth=1.6, label="Mục tiêu danh nghĩa (95,0%)")

    for b, c in zip(b6, cov6):
        ax0.text(b.get_x() + b.get_width() / 2.0, c + 0.5, f"{c:.1f}%", ha="center", va="bottom", fontsize=7.8, weight="bold", color="#4a4e69")
    for b, c, wd in zip(b7, cov7, wid7):
        if 92.0 <= c <= 95.1:
            ax0.text(b.get_x() + b.get_width() / 2.0, c - 0.6, f"{c:.1f}%\n(R:{wd:.1f}°)", ha="center", va="top", fontsize=7.5, weight="bold", color="white")
        else:
            ax0.text(b.get_x() + b.get_width() / 2.0, c + 0.5, f"{c:.1f}%\n(R:{wd:.1f}°)", ha="center", va="bottom", fontsize=7.5, weight="bold", color="#1b6b61")

    ax0.set_xticks(xg)
    ax0.set_xticklabels(g_short, fontsize=8.9)
    ax0.set_ylabel("Độ phủ thực nghiệm 95% (%)", fontsize=9.8)
    ax0.set_ylim(75.0, 108.5)
    ax0.set_title("A. Độ phủ 95% theo Phân nhóm: Thích nghi T13 vs. Mondrian T14", fontsize=10.4, weight="bold")
    ax0.legend(loc="lower right", frameon=True, facecolor="white", fontsize=8.0)

    # Khung B: Đường cong chuyển tuyến Thế hệ 1 (T12) vs Thế hệ 2 (T14)
    ax1 = axes[1]
    rates = [float(s.replace("%", "")) for s in triage_w7_df["Referral Rate (%)"]]
    mae_w5 = triage_w5_df["Triage MAE (°)"].values
    mae_w7 = triage_w7_df["Retained MAE (°)"].values
    w5_ret_w5 = triage_w5_df["Retained ≤ 5° (%)"].values
    w5_ret_w7 = triage_w7_df["Retained ≤ 5° (%)"].values

    l1, = ax1.plot(rates, mae_w5, marker="s", linestyle="--", linewidth=1.9, color="#457b9d", label="T12 Thế hệ 1 MAE (Toàn ảnh)")
    l2, = ax1.plot(rates, mae_w7, marker="o", linewidth=2.4, color="#1d3557", label="T14 Thế hệ 2 MAE (Thác + Mondrian)")
    ax1.set_xlabel("Tỷ lệ ca bất định chuyển bác sĩ kiểm tra (%)", fontsize=9.8)
    ax1.set_ylabel("MAE Kiểm thử phần giữ lại (độ °)", fontsize=9.8, color="#1d3557")
    ax1.tick_params(axis="y", labelcolor="#1d3557")
    ax1.set_xticks(rates)
    ax1.set_ylim(1.86, 2.98)

    for r_v, m_v in zip(rates, mae_w7):
        ax1.text(r_v, m_v - 0.032, f"{m_v:.2f}°", ha="center", va="top", fontsize=7.9, weight="bold", color="#1d3557")

    ax2 = ax1.twinx()
    ax2.grid(False)
    l3, = ax2.plot(rates, w5_ret_w5, marker="^", linestyle="--", linewidth=1.8, color="#f4a261", label="T12 Thế hệ 1 Đạt ±5° (%)")
    l4, = ax2.plot(rates, w5_ret_w7, marker="D", linewidth=2.4, color="#d62828", label="T14 Thế hệ 2 Đạt ±5° (%)")
    ax2.set_ylabel("Tỷ lệ đạt chuẩn lâm sàng ≤ 5° (%)", fontsize=9.8, color="#d62828")
    ax2.tick_params(axis="y", labelcolor="#d62828")
    ax2.set_ylim(85.8, 99.0)

    for r_v, w_v in zip(rates, w5_ret_w7):
        if abs(r_v - 5.0) < 0.5:
            ax2.text(r_v, w_v - 0.38, f"{w_v:.1f}%", ha="center", va="top", fontsize=7.9, weight="bold", color="#d62828")
        else:
            ax2.text(r_v, w_v + 0.35, f"{w_v:.1f}%", ha="center", va="bottom", fontsize=7.9, weight="bold", color="#d62828")

    lines = [l1, l2, l3, l4]
    ax1.legend(lines, [l.get_label() for l in lines], loc="upper center", ncol=2, frameon=True, facecolor="white", fontsize=7.6)
    ax1.set_title("B. Hiệu quả Sàng lọc Chuyển tuyến: T12 Thế hệ 1 vs. T14 Thế hệ 2", fontsize=10.4, weight="bold")

    plt.suptitle(
        "Hình 24 (Tuần 14): Khoảng Bảo chứng CQR-Mondrian Theo Chế độ & Chuyển tuyến Thế hệ 2 (Kiểm thử N = 748)",
        fontsize=12.4,
        weight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = os.path.join(output_figures_dir, "fig24_week7_mondrian_conformal_and_triage.png")
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[OK] Đã xuất Hình 24 (Mondrian & Chuyển tuyến): {out_path}", flush=True)
