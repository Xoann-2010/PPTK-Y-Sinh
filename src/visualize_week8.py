"""
Module Trực quan hóa Tổng hợp Tuần 15 (tương ứng mã tuần 8, Hình 25–28, DPI = 300):
- fig25_week8_morphology_stacking_and_inflection.png: Ma trận nhầm lẫn xếp chồng, Pha uốn cong cơ sinh học,
  và Đối chuẩn 5 phương pháp chẩn đoán 4 lớp hình thái.
- fig26_week8_clinical_stress_test.png: Kiểm thử trên ảnh gốc và 9 biến đổi.
- fig27_week8_final_bland_altman_and_ced.png: Bland–Altman, Passing–Bablok & Đường cong CED (Tuần 9 → Tuần 15).
- fig28_week8_master_8week_synthesis.png: Bảng điều khiển tổng kết Tuần 8–15 (Quỹ đạo MAE, Biểu đồ rừng 14 phân nhóm,
  Bảng điểm 6 trụ cột & Sàng lọc chuyển tuyến).
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from vn_plot_i18n import apply_vn_mpl_style, tr_curv, tr_subgroup

apply_vn_mpl_style()

CURV_CLASSES = ["Lordosis", "Straight", "S-shaped", "Kyphosis"]
CURV_CLASSES_VN = [tr_curv(c) for c in CURV_CLASSES]
CURV_COLORS = {"Lordosis": "#0284c7", "Straight": "#10b981", "S-shaped": "#f59e0b", "Kyphosis": "#e11d48"}


def plot_morphology_stacking_and_inflection(
    y_test_idx: np.ndarray,
    cm_final: np.ndarray,
    t21_df: pd.DataFrame,
    test_aux: dict,
    figures_dir: str,
):
    """Hình 25: Ma trận nhầm lẫn Xếp chồng, Pha uốn cong cơ sinh học, và Đối chuẩn 4 lớp."""
    apply_vn_mpl_style()
    fig, axes = plt.subplots(1, 3, figsize=(19.2, 5.9))

    # Khung A: Ma trận nhầm lẫn
    ax = axes[0]
    row_sum = np.maximum(cm_final.sum(axis=1, keepdims=True), 1)
    cm_pct = (cm_final / row_sum) * 100.0
    ax.imshow(cm_pct, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels(CURV_CLASSES_VN, fontsize=9.4, rotation=14)
    ax.set_yticklabels(CURV_CLASSES_VN, fontsize=9.4)
    ax.set_xlabel("Hình thái dự đoán", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Hình thái lâm sàng tham chiếu", fontsize=10.5, fontweight="bold")

    acc_tot = float(np.trace(cm_final) / np.sum(cm_final) * 100.0)
    ax.set_title(f"(A) Ma trận Nhầm lẫn Siêu mô hình Tuần 15\nĐộ chính xác = {acc_tot:.2f}% (Kiểm thử N=748)", fontsize=11.3, fontweight="bold", pad=10)

    for i in range(4):
        for j in range(4):
            txt_c = "white" if cm_pct[i, j] > 52.0 else "#0f172a"
            ax.text(j, i, f"{cm_final[i, j]}\n({cm_pct[i, j]:.1f}%)", ha="center", va="center", color=txt_c, fontsize=9.5, fontweight="bold")

    # Khung B: Pha uốn cong cơ sinh học (Cung trên C2–C4 vs Cung dưới C4–C7)
    ax = axes[1]
    u_arch = test_aux["upper_arch"]
    l_arch = test_aux["lower_arch"]
    for idx, cname in enumerate(CURV_CLASSES):
        m = (y_test_idx == idx)
        z_o = 4 if cname == "S-shaped" else (3 if cname == "Kyphosis" else 2)
        alpha_v = 0.78 if cname in ("S-shaped", "Kyphosis") else 0.50
        sz = 24 if cname == "S-shaped" else 16
        ax.scatter(u_arch[m], l_arch[m], s=sz, c=CURV_COLORS[cname], alpha=alpha_v, edgecolors="none", label=f"{tr_curv(cname)} (n={m.sum()})", zorder=z_o)

    ax.axhline(0.0, color="#334155", linestyle="--", linewidth=1.0, alpha=0.8)
    ax.axvline(0.0, color="#334155", linestyle="--", linewidth=1.0, alpha=0.8)
    ax.set_xlim(-35, 42)
    ax.set_ylim(-35, 42)
    ax.grid(True, linestyle=":", alpha=0.35)
    ax.set_xlabel("Cung cổ trên C2–C4 (°)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Cung cổ dưới C4–C7 (°)", fontsize=10.5, fontweight="bold")
    ax.set_title("(B) Không gian Pha Điểm uốn Cơ sinh học\nGóc phần tư nghịch chiều tách lớp Cong chữ S", fontsize=11.3, fontweight="bold", pad=10)
    ax.legend(loc="lower left", fontsize=8.4, frameon=True, framealpha=0.92, markerscale=1.3)
    ax.text(22, -28, "Cong chữ S\n(Trên + / Dưới -)", fontsize=8.2, color="#b45309", fontweight="bold", ha="center", bbox=dict(boxstyle="round,pad=0.25", fc="#fef3c7", ec="#f59e0b", alpha=0.88))
    ax.text(-21, 28, "Cong chữ S\n(Trên - / Dưới +)", fontsize=8.2, color="#b45309", fontweight="bold", ha="center", bbox=dict(boxstyle="round,pad=0.25", fc="#fef3c7", ec="#f59e0b", alpha=0.88))

    # Khung C: So sánh 5 phương pháp chẩn đoán 4 lớp hình thái
    ax = axes[2]
    pick_rows = [0, 1, 2, 3, 5]
    sub = t21_df.iloc[pick_rows].reset_index(drop=True)
    short_names = ["Logistic\nCobb", "CNN\nT14", "Hình học\n12d", "Sinh học\n26d", "T15 Xếp\nchồng"]
    x = np.arange(len(sub))
    w = 0.25
    b1 = ax.bar(x - w, sub["Test Acc (%)"], width=w, color="#0f4c81", label="Độ chính xác (%)")
    b2 = ax.bar(x, sub["Macro-F1 (%)"], width=w, color="#0d9488", label="F1 vĩ mô (%)")
    b3 = ax.bar(x + w, sub["F1 S-shaped (%)"], width=w, color="#f59e0b", label="F1 Cong chữ S (%)")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() * 0.5, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    ax.axhline(80.0, color="#dc2626", linestyle="--", linewidth=1.0, alpha=0.7, label="Mốc 80%")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, fontsize=8.8, fontweight="bold")
    ax.set_ylim(0, 102)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.set_ylabel("Điểm phân loại (%)", fontsize=10.5, fontweight="bold")
    ax.set_title("(C) Bước nhảy Hình thái Tuần 14 → Tuần 15\nMcNemar p < 10⁻⁴ vs logistic Cobb & CNN T14", fontsize=11.3, fontweight="bold", pad=10)
    ax.legend(loc="upper left", fontsize=8.1, frameon=True, framealpha=0.92, ncol=2)

    fig.tight_layout(w_pad=2.2)
    out_path = os.path.join(figures_dir, "fig25_week8_morphology_stacking_and_inflection.png")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Đã lưu {out_path}", flush=True)


def plot_clinical_stress_test(t22_df: pd.DataFrame, rot_curve: list, sample_visuals: dict, figures_dir: str):
    """Hình 26: Kiểm thử trên ảnh gốc và 9 biến đổi (Kiểm thử N = 748)."""
    apply_vn_mpl_style()
    fig = plt.figure(figsize=(18.6, 11.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.95, 1.05], hspace=0.35, wspace=0.22)

    # Khung A: 5 ảnh mẫu biến đổi nhiễu
    ax_host = fig.add_subplot(gs[0, 0])
    ax_host.set_axis_off()
    vis_order = [
        ("clean", "Gốc 0°"),
        ("rot_p10", "Nghiêng +10° (OOD)"),
        ("noise15", "Nhiễu σ=15"),
        ("gamma140", "Tối γ=1,40"),
        ("c7_veil", "Mờ vai +40"),
    ]
    pid = sample_visuals["clean"]["patient_id"]
    gt_ang = sample_visuals["clean"]["y_true"]
    ax_host.set_title(f"(A) Ảnh Mẫu Kiểm thử Chịu nhiễu ({pid}, Cobb chuẩn = {gt_ang:.1f}°)", fontsize=11.8, fontweight="bold", pad=12)

    sub_gs = gs[0, 0].subgridspec(1, 5, wspace=0.06)
    for k, (vk, vtitle) in enumerate(vis_order):
        sax = fig.add_subplot(sub_gs[0, k])
        item = sample_visuals[vk]
        sax.imshow(item["img"], cmap="gray", vmin=0, vmax=255)
        c = item["coords"]
        sax.plot([c[0, 0], c[1, 0]], [c[0, 1], c[1, 1]], color="#38bdf8", linewidth=2.0)
        sax.plot([c[2, 0], c[3, 0]], [c[2, 1], c[3, 1]], color="#f43f5e", linewidth=2.0)
        sax.scatter(c[[0, 1, 2, 3], 0], c[[0, 1, 2, 3], 1], c=["#38bdf8", "#38bdf8", "#f43f5e", "#f43f5e"], s=14, zorder=5)
        sax.set_xticks([])
        sax.set_yticks([])
        err_c = abs(item["y_cas"] - gt_ang)
        err_h = abs(item["y_hol"] - gt_ang)
        sax.set_title(vtitle, fontsize=8.8, fontweight="bold", pad=4)
        sax.set_xlabel(f"Thác: {item['y_cas']:.1f}° (Δ{err_c:.1f}°)\nToàn: {item['y_hol']:.1f}° (Δ{err_h:.1f}°)", fontsize=7.8, color="#0f172a")

    # Khung B: Đường cong bất biến xoay (-10..+10 độ)
    ax_rot = fig.add_subplot(gs[0, 1])
    angs = [r["angle"] for r in rot_curve]
    hol_m = [r["hol_mae"] for r in rot_curve]
    s2_m = [r["s2_mae"] for r in rot_curve]
    cas_m = [r["cas_mae"] for r in rot_curve]
    ax_rot.plot(angs, hol_m, marker="s", linewidth=2.2, color="#e11d48", label="Đơn mô hình Toàn ảnh (ConvNeXt)")
    ax_rot.plot(angs, s2_m, marker="^", linewidth=2.0, linestyle="--", color="#0284c7", label="Giai đoạn 2 Kép ZoomFPN")
    ax_rot.plot(angs, cas_m, marker="o", linewidth=2.6, color="#059669", label="Mô hình thác Đa giai đoạn")
    ax_rot.axvspan(-6.0, 6.0, color="#ecfdf5", alpha=0.55, label="Vùng tăng cường khi học (±6°)")
    for x_v, y_h, y_c in zip(angs, hol_m, cas_m):
        ax_rot.text(x_v, y_h + 0.10, f"{y_h:.2f}°", ha="center", va="bottom", fontsize=8.3, color="#be123c", fontweight="bold")
        ax_rot.text(x_v, y_c - 0.14, f"{y_c:.2f}°", ha="center", va="top", fontsize=8.3, color="#047857", fontweight="bold")
    ax_rot.set_xticks(angs)
    ax_rot.set_xticklabels([f"{a:+.0f}°" for a in angs], fontsize=9.5)
    ax_rot.set_ylim(1.7, max(hol_m) + 0.55)
    ax_rot.grid(True, linestyle=":", alpha=0.45)
    ax_rot.set_xlabel("Góc nghiêng tư thế chụp trong mặt phẳng (°)", fontsize=10.3, fontweight="bold")
    ax_rot.set_ylabel("MAE kiểm thử nội bộ (°)", fontsize=10.3, fontweight="bold")
    ax_rot.set_title("(B) Sai số khi xoay ảnh trong Mặt phẳng (-10° tới +10°)", fontsize=11.8, fontweight="bold", pad=10)
    ax_rot.legend(loc="upper center", fontsize=8.3, ncol=2, frameon=True, framealpha=0.92)

    # Khung C: Biểu đồ cột nhóm MAE qua 10 điều kiện nhiễu
    ax_mae = fig.add_subplot(gs[1, 0])
    cond_labels = [
        "1. Ảnh sạch", "2. Nghiêng ±5°", "3. Nghiêng ±10°", "4. Nhiễu σ=8", "5. Nhiễu σ=15",
        "6. Sáng γ=0,7", "7. Tối γ=1,4", "8. Tương phản 0,7×", "9. Mờ vai C7", "10. Lệch khung",
    ]
    x = np.arange(len(t22_df))
    w = 0.27
    ax_mae.bar(x - w, t22_df["Holistic MAE (°)"], width=w, color="#fb7185", label="Toàn ảnh ConvNeXt")
    ax_mae.bar(x, t22_df["Stage-2 Zoom MAE (°)"], width=w, color="#38bdf8", label="Giai đoạn 2 ZoomFPN")
    b_c = ax_mae.bar(x + w, t22_df["Cascade MAE (°)"], width=w, color="#10b981", label="Mô hình thác")
    for bar in b_c:
        h = bar.get_height()
        ax_mae.text(bar.get_x() + bar.get_width() * 0.5, h + 0.05, f"{h:.2f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#065f46")

    ax_mae.set_xticks(x)
    ax_mae.set_xticklabels(cond_labels, fontsize=8.4, rotation=24, ha="right")
    ax_mae.set_ylim(0, max(t22_df["Holistic MAE (°)"].max(), t22_df["Cascade MAE (°)"].max()) + 0.65)
    ax_mae.grid(axis="y", linestyle=":", alpha=0.4)
    ax_mae.set_ylabel("MAE Kiểm thử (°)", fontsize=10.3, fontweight="bold")
    ax_mae.set_title("(C) MAE trên ảnh gốc và 9 biến đổi (°)", fontsize=11.8, fontweight="bold", pad=10)
    ax_mae.legend(loc="upper left", fontsize=8.6, frameon=True, framealpha=0.92, ncol=3)

    # Khung D: Tỷ lệ giữ vững chuẩn ≤ 5° (%)
    ax_w5 = fig.add_subplot(gs[1, 1])
    ax_w5.plot(x, t22_df["Holistic ≤5° (%)"], marker="s", linewidth=2.1, color="#e11d48", label="Toàn ảnh ConvNeXt ≤5° (%)")
    ax_w5.plot(x, t22_df["Cascade ≤5° (%)"], marker="o", linewidth=2.4, color="#059669", label="Mô hình thác ≤5° (%)")
    ax_w5.fill_between(x, t22_df["Holistic ≤5° (%)"], t22_df["Cascade ≤5° (%)"], color="#10b981", alpha=0.14, label="Biên lợi ích chịu nhiễu")
    for i_x, (yh5, yc5) in enumerate(zip(t22_df["Holistic ≤5° (%)"], t22_df["Cascade ≤5° (%)"])):
        ax_w5.text(i_x, yc5 + 0.7, f"{yc5:.1f}%", ha="center", va="bottom", fontsize=7.6, color="#065f46", fontweight="bold")
        if yc5 - yh5 >= 3.0:
            ax_w5.text(i_x, yh5 - 1.3, f"{yh5:.1f}%", ha="center", va="top", fontsize=7.4, color="#be123c")

    ax_w5.set_xticks(x)
    ax_w5.set_xticklabels(cond_labels, fontsize=8.4, rotation=24, ha="right")
    ax_w5.set_ylim(min(t22_df["Holistic ≤5° (%)"].min() - 6.0, 72.0), 99.0)
    ax_w5.axhline(90.0, color="#64748b", linestyle="--", linewidth=0.9, label="Mốc chuẩn 90%")
    ax_w5.grid(True, linestyle=":", alpha=0.4)
    ax_w5.set_ylabel("Tỷ lệ ca trong ngưỡng ±5° (%)", fontsize=10.3, fontweight="bold")
    ax_w5.set_title("(D) Tỷ lệ sai số ≤ 5° theo điều kiện", fontsize=11.8, fontweight="bold", pad=10)
    ax_w5.legend(loc="lower left", fontsize=8.3, frameon=True, framealpha=0.92, ncol=2)

    out_path = os.path.join(figures_dir, "fig26_week8_clinical_stress_test.png")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Đã lưu {out_path}", flush=True)


def plot_final_bland_altman_and_ced(preds_dict: dict, final_bs: dict, figures_dir: str):
    """Hình 27: Bland–Altman tổng kết, Passing–Bablok, và Đường cong CED (Tuần 9 → Tuần 15)."""
    apply_vn_mpl_style()
    y_true = preds_dict["y_true"]
    y_cas = preds_dict["w8_cas"]
    curv_idx = preds_dict["y_test_idx"]
    ba = final_bs["bland_altman"]
    pb = final_bs["passing_bablok"]
    icc = final_bs["icc"]
    ccc = final_bs["ccc"]

    fig, axes = plt.subplots(1, 3, figsize=(19.2, 5.9))

    # Khung A: Bland-Altman kèm dải KTC 95% LoA
    ax = axes[0]
    m = 0.5 * (y_true + y_cas)
    d = y_cas - y_true
    for c_i, cname in enumerate(CURV_CLASSES):
        mask = (curv_idx == c_i)
        ax.scatter(m[mask], d[mask], s=14, alpha=0.60, color=CURV_COLORS[cname], edgecolors="none", label=tr_curv(cname))

    ax.axhline(ba["bias"], color="#0f172a", linewidth=1.8, linestyle="-")
    ax.axhline(ba["loa_high"], color="#dc2626", linewidth=1.5, linestyle="--")
    ax.axhline(ba["loa_low"], color="#dc2626", linewidth=1.5, linestyle="--")
    ax.axhspan(ba["bias_ci_low"], ba["bias_ci_high"], color="#94a3b8", alpha=0.25)
    ax.axhspan(ba["loa_high_ci_low"], ba["loa_high_ci_high"], color="#fca5a5", alpha=0.25)
    ax.axhspan(ba["loa_low_ci_low"], ba["loa_low_ci_high"], color="#fca5a5", alpha=0.25)

    xs = np.linspace(m.min(), m.max(), 100)
    ax.plot(xs, ba["prop_slope"] * xs + ba["prop_intercept"], color="#7c3aed", linewidth=1.4, linestyle=":", label=f"Xu hướng (góc={ba['prop_slope']:+.4f}, p={ba['prop_p']:.3f})")

    ax.text(m.max() - 1.0, ba["loa_high"] + 0.35, f"+1,96 ĐLC = {ba['loa_high']:+.2f}°", ha="right", va="bottom", fontsize=8.4, color="#b91c1c", fontweight="bold")
    ax.text(m.max() - 1.0, ba["loa_low"] - 0.35, f"-1,96 ĐLC = {ba['loa_low']:+.2f}°", ha="right", va="top", fontsize=8.4, color="#b91c1c", fontweight="bold")
    ax.text(m.min() + 1.0, ba["bias"] + 0.35, f"Độ chệch = {ba['bias']:+.3f}°", ha="left", va="bottom", fontsize=8.4, color="#0f172a", fontweight="bold")

    limit = max(25, 5 * np.ceil((np.max(np.abs(d)) + 1) / 5))
    ax.set_ylim(-limit, limit)
    for j in np.flatnonzero(np.abs(d) > 20):
        ax.annotate(f"{d[j]:+.2f}°", (m[j], d[j]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9, color="#9f1239")
    ax.grid(True, linestyle=":", alpha=0.35)
    ax.set_xlabel("Trung bình Góc Cobb tham chiếu & Thác T15 (°)", fontsize=10.3, fontweight="bold")
    ax.set_ylabel("Dự đoán − tham chiếu (°)", fontsize=10.3, fontweight="bold")
    ax.set_title(f"(A) Đồng thuận Bland–Altman Tổng kết (N={final_bs['n']})\nKiểm định sai lệch tỷ lệ (p = {ba['prop_p']:.3f})", fontsize=11.3, fontweight="bold", pad=10)
    ax.legend(loc="upper right", fontsize=7.9, ncol=2, frameon=True, framealpha=0.92)

    # Khung B: Tương đương Passing-Bablok
    ax = axes[1]
    ax.scatter(y_true, y_cas, s=13, alpha=0.55, color="#0284c7", edgecolors="none")
    lims = [min(y_true.min(), y_cas.min()) - 3.0, max(y_true.max(), y_cas.max()) + 3.0]
    xx = np.linspace(lims[0], lims[1], 100)
    ax.plot(xx, xx, color="#0f172a", linestyle="--", linewidth=1.5, label="Đường đồng nhất (y = x)")
    ax.plot(xx, pb["slope"] * xx + pb["intercept"], color="#e11d48", linewidth=2.0, label=f"PB: y = {pb['slope']:.3f}x {pb['intercept']:+.2f}")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.grid(True, linestyle=":", alpha=0.35)
    ax.set_xlabel("Góc Cobb tham chiếu (°)", fontsize=10.3, fontweight="bold")
    ax.set_ylabel("Dự đoán Mô hình thác Tuần 15 (°)", fontsize=10.3, fontweight="bold")
    ax.set_title(f"(B) Hồi quy Passing–Bablok\nMAE = {final_bs['mae']:.3f}° | R² = {final_bs['r2']:.4f} | {final_bs['within_5deg_pct']:.2f}% ≤ 5°", fontsize=11.3, fontweight="bold", pad=10)
    info_txt = (
        f"ICC(2,1) = {icc['icc2_1']:.4f} [{icc['icc2_1_ci_low']:.4f}, {icc['icc2_1_ci_high']:.4f}]\n"
        f"Lin CCC  = {ccc['ccc']:.4f} (Cb = {ccc['bias_correction_cb']:.4f})\n"
        f"SEM = {icc['sem']:.2f}° | MDC95 = {icc['mdc95']:.2f}°\n"
        f"Hệ số góc PB = {pb['slope']:.3f} [{pb['slope_ci_low']:.3f}, {pb['slope_ci_high']:.3f}]"
    )
    ax.text(0.04, 0.96, info_txt, transform=ax.transAxes, ha="left", va="top", fontsize=8.1, bbox=dict(boxstyle="round,pad=0.35", fc="#f8fafc", ec="#94a3b8", alpha=0.94))
    ax.legend(loc="lower right", fontsize=8.4, frameon=True, framealpha=0.92)

    # Khung C: Đường cong sai số tích lũy (CED) từ 0 -> 10 độ
    ax = axes[2]
    t_grid = np.linspace(0.0, 10.0, 201)
    ced_specs = [
        ("T9 ResNet-18 (MSE)", np.abs(preds_dict["w2_r18_mse"] - y_true), "#94a3b8", ":"),
        ("T9 ResNet-34 (Smooth L1)", np.abs(preds_dict["w2_r34"] - y_true), "#64748b", "--"),
        ("T11 Tổ hợp 5 mạng (TTA-3)", np.abs(preds_dict["w4_hol"] - y_true), "#f59e0b", "-."),
        ("T13 Tổ hợp lai Giải phẫu", np.abs(preds_dict["w6_hyb"] - y_true), "#0284c7", "-"),
        ("T15 Mô hình thác (Tự động 100%)", np.abs(y_cas - y_true), "#059669", "-"),
    ]
    if "retained85_errs" in preds_dict:
        ced_specs.append(("T15 Thác + Chuyển 15% (N=636)", preds_dict["retained85_errs"], "#7c3aed", "-"))

    for lbl, e_arr, col, ls in ced_specs:
        y_ced = [(e_arr <= t).mean() * 100.0 for t in t_grid]
        lw = 2.5 if ("Mô hình thác" in lbl or "Chuyển" in lbl) else 1.7
        ax.plot(t_grid, y_ced, color=col, linestyle=ls, linewidth=lw, label=lbl)

    for thr, tcol in [(2.0, "#cbd5e1"), (3.0, "#94a3b8"), (5.0, "#475569")]:
        ax.axvline(thr, color=tcol, linestyle="--", linewidth=1.0)
        ax.text(thr + 0.12, 12.0, f"{thr:.0f}°", fontsize=8.5, color="#334155", fontweight="bold")

    w2_exact = float((np.abs(y_cas - y_true) <= 2.0).mean() * 100.0)
    ax.set_xlim(0.0, 10.0)
    ax.set_ylim(0.0, 102.0)
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.set_xlabel("Ngưỡng sai số tuyệt đối |ŷ − y| (°)", fontsize=10.3, fontweight="bold")
    ax.set_ylabel("Tỷ lệ tích lũy bệnh nhân (%)", fontsize=10.3, fontweight="bold")
    ax.set_title(f"(C) Phân phối Sai số Tích lũy (CED: T9 → T15)\n{w2_exact:.2f}% ≤ 2° | {final_bs['within_3deg_pct']:.2f}% ≤ 3° | {final_bs['within_5deg_pct']:.2f}% ≤ 5°", fontsize=11.3, fontweight="bold", pad=10)
    ax.legend(loc="lower right", fontsize=7.9, frameon=True, framealpha=0.94)

    fig.tight_layout(w_pad=2.2)
    out_path = os.path.join(figures_dir, "fig27_week8_final_bland_altman_and_ced.png")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Đã lưu {out_path}", flush=True)


def plot_master_8week_synthesis(t23_df: pd.DataFrame, t24_df: pd.DataFrame, triage_df: pd.DataFrame, scorecard: dict, figures_dir: str):
    """Hình 28: Bảng điều khiển Tổng kết Toàn diện Tuần 8–15 (2x2)."""
    apply_vn_mpl_style()
    fig, axes = plt.subplots(2, 2, figsize=(19.0, 11.4))

    # Khung A: Quỹ đạo Tuần 8-15 (MAE kiểm thử [KTC 95%] + <=5%)
    ax = axes[0, 0]
    pick = [0, 1, 2, 3, 5, 6, 7]
    sub = t23_df.iloc[pick].reset_index(drop=True)
    x_lbls = ["T9 R18\n(MSE)", "T9 R34\n(SmL1)", "T10 CNX\n(Đơn)", "T11 Toàn\n(5 mạng)", "T13 Lai\n(Giải phẫu)", "T14 GĐ2\n(Phóng đại)", "T15 Thác\nHoàn chỉnh"]

    maes, lo_errs, hi_errs, w5s = [], [], [], []
    for _, row in sub.iterrows():
        s_mae = row["MAE (°) [95% CI]"]
        pt = float(s_mae.split(" ")[0])
        ci = s_mae.split("[")[1].rstrip("]").split(",")
        lo, hi = float(ci[0]), float(ci[1])
        maes.append(pt)
        lo_errs.append(pt - lo)
        hi_errs.append(hi - pt)
        w5s.append(float(row["≤5° (%) [95% CI]"].split(" ")[0]))

    x = np.arange(len(x_lbls))
    cols = ["#94a3b8", "#64748b", "#f59e0b", "#fb923c", "#0284c7", "#0ea5e9", "#059669"]
    bars = ax.bar(x, maes, yerr=[lo_errs, hi_errs], capsize=4, color=cols, alpha=0.88, error_kw={"ecolor": "#0f172a", "elinewidth": 1.3})
    for bar, v, hi_e in zip(bars, maes, hi_errs):
        ax.text(bar.get_x() + bar.get_width() * 0.5, v + hi_e + 0.08, f"{v:.3f}°", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#0f172a")

    ax2 = ax.twinx()
    ax2.plot(x, w5s, marker="D", color="#7c3aed", linewidth=2.2, label="Tỷ lệ đạt ≤ 5° (%)")
    for idx_w, (xi, wi) in enumerate(zip(x, w5s)):
        dy_off = 0.85 if idx_w >= 4 else -1.35
        va_s = "bottom" if dy_off > 0 else "top"
        ax2.text(xi, wi + dy_off, f"{wi:.1f}%", ha="center", va=va_s, fontsize=7.9, color="#5b21b6", fontweight="bold", bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.72))
    ax2.set_ylim(64, 99)
    ax2.set_ylabel("Số ca trong ngưỡng ±5° (%)", fontsize=10.3, fontweight="bold", color="#5b21b6")

    rel_red = (maes[0] - maes[-1]) / maes[0] * 100.0
    ax.set_xticks(x)
    ax.set_xticklabels(x_lbls, fontsize=8.6, fontweight="bold")
    ax.set_ylim(0, max(maes) + 0.90)
    ax.grid(axis="y", linestyle=":", alpha=0.35)
    ax.set_ylabel("MAE kiểm thử nội bộ (°) [KTC 95%]", fontsize=10.3, fontweight="bold")
    ax.set_title(f"(A) Quỹ đạo Nghiên cứu Tuần 8–15: Giảm {rel_red:.1f}% Sai số\nMAE: {maes[0]:.3f}° → {maes[-1]:.3f}° | ≤5°: {w5s[0]:.2f}% → {w5s[-1]:.2f}% (p < 10⁻⁴)", fontsize=11.3, fontweight="bold", pad=10)

    # Khung B: Biểu đồ rừng 14 phân nhóm (Tuần 15 vs Tuần 11)
    ax = axes[0, 1]
    sub_b = t24_df.iloc[1:].reset_index(drop=True)[::-1].reset_index(drop=True)
    y_pos = np.arange(len(sub_b))
    w8_m, w8_l, w8_h, w4_m = [], [], [], []
    for _, row in sub_b.iterrows():
        pt = float(row["W8 MAE (°)"])
        ci = row["W8 MAE 95% CI"].strip("[]").split(",")
        lo, hi = float(ci[0]), float(ci[1])
        w8_m.append(pt)
        w8_l.append(pt - lo)
        w8_h.append(hi - pt)
        w4_m.append(float(row["W4 MAE (°)"]))

    ax.errorbar(w8_m, y_pos, xerr=[w8_l, w8_h], fmt="o", color="#059669", ecolor="#10b981", elinewidth=2.0, capsize=3.5, markersize=6, label="Tuần 15 Thác cuối [KTC 95%]")
    ax.scatter(w4_m, y_pos, marker="x", s=42, color="#e11d48", linewidths=1.8, label="Tuần 11 Toàn ảnh (Tham chiếu)", zorder=5)
    ax.axvline(float(t24_df.iloc[0]["W8 MAE (°)"]), color="#059669", linestyle="--", linewidth=1.1, alpha=0.7)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{tr_subgroup(r['Subgroup'])} (n={r['N']})" for _, r in sub_b.iterrows()], fontsize=8.5)
    ax.set_xlim(1.3, 4.35)
    ax.grid(axis="x", linestyle=":", alpha=0.4)
    ax.set_xlabel("MAE Kiểm thử Phân nhóm (°)", fontsize=10.3, fontweight="bold")
    ax.set_title("(B) MAE theo 14 phân nhóm\nSo sánh tuần 15 với tuần 11", fontsize=11.3, fontweight="bold", pad=10)
    ax.legend(loc="lower right", fontsize=8.4, frameon=True, framealpha=0.92)

    # Khung C: Bảng điểm 6 Trụ cột Lâm sàng
    ax = axes[1, 0]
    pillars = [
        "Cobb ≤5°\n(%)", "Cobb ≤3°\n(%)", "Cobb ≤2°\n(%)",
        "Mốc xương\nSDR ≤2px", "4 Hình thái\nĐộ ch.xác", "Gù cổ\nPhủ 95%"
    ]
    w2_scores = scorecard["w2_r34"]
    w4_scores = scorecard["w4_hol"]
    w6_scores = scorecard["w6_hyb"]
    w8_scores = scorecard["w8_final"]

    xp = np.arange(len(pillars))
    wp = 0.20
    ax.bar(xp - 1.5 * wp, w2_scores, width=wp, color="#94a3b8", label="T9 Cơ sở (R34)")
    ax.bar(xp - 0.5 * wp, w4_scores, width=wp, color="#f59e0b", label="T11 Toàn ảnh (5 mạng)")
    ax.bar(xp + 0.5 * wp, w6_scores, width=wp, color="#0284c7", label="T13 Lai giải phẫu")
    b8 = ax.bar(xp + 1.5 * wp, w8_scores, width=wp, color="#059669", label="T15 Hệ thống cuối")
    for bar in b8:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() * 0.5, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#065f46")

    ax.set_xticks(xp)
    ax.set_xticklabels(pillars, fontsize=8.8, fontweight="bold")
    ax.set_ylim(0, 108)
    ax.axhline(90.0, color="#64748b", linestyle=":", linewidth=1.0)
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.set_ylabel("Chỉ số Hiệu năng Lâm sàng (%)", fontsize=10.3, fontweight="bold")
    ax.set_title("(C) Sáu chỉ số đánh giá (Tuần 9 → 15)", fontsize=11.3, fontweight="bold", pad=10)
    ax.legend(loc="upper left", fontsize=8.2, frameon=True, framealpha=0.92, ncol=2)

    # Khung D: Đường cong Sàng lọc Chuyển tuyến
    ax = axes[1, 1]
    rates = [float(str(r).rstrip("%")) for r in triage_df["Referral Rate (%)"]]
    ret_mae = triage_df["Retained MAE (°)"].values
    ret_w5 = triage_df["Retained ≤ 5° (%)"].values
    ret_w3 = triage_df["Retained ≤ 3° (%)"].values

    l1 = ax.plot(rates, ret_mae, marker="o", linewidth=2.4, color="#0f4c81", label="MAE phần giữ lại (°)")
    for idx_r, (xr, ym) in enumerate(zip(rates, ret_mae)):
        dy = -0.013 if idx_r == len(rates) - 1 else 0.009
        va_m = "top" if dy < 0 else "bottom"
        ax.text(xr, ym + dy, f"{ym:.3f}°", ha="center", va=va_m, fontsize=8.0, color="#0f4c81", fontweight="bold")
    ax.set_ylim(1.90, 2.20)
    ax.set_ylabel("MAE Kiểm thử phần giữ lại (°)", fontsize=10.3, fontweight="bold", color="#0f4c81")

    ax_r = ax.twinx()
    l2 = ax_r.plot(rates, ret_w5, marker="s", linewidth=2.2, color="#059669", label="Giữ lại đạt ≤5° (%)")
    l3 = ax_r.plot(rates, ret_w3, marker="^", linewidth=2.0, linestyle="--", color="#f59e0b", label="Giữ lại đạt ≤3° (%)")
    ax_r.set_ylim(72.0, 97.5)
    ax_r.set_ylabel("Tỷ lệ đạt chuẩn phần giữ lại (%)", fontsize=10.3, fontweight="bold", color="#059669")

    lines = l1 + l2 + l3
    labels = [l.get_label() for l in lines]
    ax.legend(lines, labels, loc="center left", fontsize=8.4, frameon=True, framealpha=0.94)
    ax.set_xticks(rates)
    ax.set_xticklabels([f"{int(r)}%" for r in rates], fontsize=9.5)
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.set_xlabel("Tỷ lệ chuyển chuyên gia (Độ rộng Mondrian cao nhất %)", fontsize=10.3, fontweight="bold")
    r25_mae = float(ret_mae[-1])
    r25_w5 = float(ret_w5[-1])
    ax.set_title(f"(D) Chuyển đọc sau hiệu chỉnh Passing–Bablok\nChuyển 25% → MAE {r25_mae:.3f}° & {r25_w5:.2f}% trong ±5°", fontsize=11.3, fontweight="bold", pad=10)

    fig.tight_layout(h_pad=2.4, w_pad=2.4)
    out_path = os.path.join(figures_dir, "fig28_week8_master_8week_synthesis.png")
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] Đã lưu {out_path}", flush=True)
