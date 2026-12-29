"""Tạo ảnh minh họa bài toán dễ hiểu, không dùng từ hoa mỹ (fig_minh_hoa_bai_toan.png)
từ ảnh X-quang thật trong bộ dữ liệu CSXA để người nghe nắm ngay bài toán ở Slide 4."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from vn_plot_i18n import apply_vn_mpl_style  # noqa: E402


def get_vertebra_centers(pts: np.ndarray) -> np.ndarray:
    c2 = pts[[0, 1, 4]].mean(axis=0)
    c3 = pts[5:9].mean(axis=0)
    c4 = pts[9:13].mean(axis=0)
    c5 = pts[13:17].mean(axis=0)
    c6 = pts[17:21].mean(axis=0)
    c7 = pts[[21, 22, 2, 3]].mean(axis=0)
    return np.vstack([c2, c3, c4, c5, c6, c7])


def ordered_quad(four_pts: np.ndarray) -> np.ndarray:
    c = four_pts.mean(axis=0)
    ang = np.arctan2(four_pts[:, 1] - c[1], four_pts[:, 0] - c[0])
    q = four_pts[np.argsort(ang)]
    return np.vstack([q, q[0]])


def crop_spine(gray: np.ndarray, pts: np.ndarray, pad_x: float = 78.0, pad_y: float = 46.0):
    xmin, ymin = pts.min(axis=0)
    xmax, ymax = pts.max(axis=0)
    cx = 0.5 * (xmin + xmax)
    half_h = max(0.5 * (ymax - ymin) + pad_y, 118.0)
    half_w = max(0.5 * (xmax - xmin) + pad_x, half_h * 0.74)
    x0 = int(np.clip(cx - half_w * 0.88, 0, 384 - 40))
    x1 = int(np.clip(cx + half_w * 1.12, x0 + 40, 384))
    y0 = int(np.clip(ymin - pad_y * 0.85, 0, 384 - 40))
    y1 = int(np.clip(ymax + pad_y * 1.10, y0 + 40, 384))
    return gray[y0:y1, x0:x1], x0, y0


def draw_extended_endplate(ax, p_post, p_ant, ext_left=16.0, ext_right=44.0, color="#ffd166", lw=2.6):
    v = p_ant - p_post
    u = v / (np.linalg.norm(v) + 1e-8)
    a = p_post - u * ext_left
    b = p_ant + u * ext_right
    ax.plot([a[0], b[0]], [a[1], b[1]], color=color, linewidth=lw, solid_capstyle="round", zorder=6)
    return a, b


def find_clear_s_shaped(df: pd.DataFrame, pid_to_idx: dict, coords_all: np.ndarray) -> str:
    sub = df[(df["curvature_type"] == "S-shaped") & (df["cobb_angle"].between(4.0, 14.0))]
    best_pid, best_score = "P_0308", -1.0
    for _, r in sub.iterrows():
        pid = str(r["patient_id"])
        ctr = get_vertebra_centers(coords_all[pid_to_idx[pid]])
        chord = ctr[-1] - ctr[0]
        nvec = np.array([-chord[1], chord[0]]) / (np.linalg.norm(chord) + 1e-6)
        d = (ctr[1:5] - ctr[0]) @ nvec
        cross = max(0.0, float(d.max())) * max(0.0, float(-d.min()))
        if cross > best_score:
            best_score, best_pid = cross, pid
    return best_pid


def main():
    apply_vn_mpl_style()
    df = pd.read_csv(ROOT / "data" / "processed" / "test.csv")
    z = np.load(ROOT / "data" / "raw" / "cache_384_clahe" / "landmarks_23_384.npz", allow_pickle=True)
    pids = list(z["patient_ids"])
    coords_all = z["coords"].astype(np.float32)
    if coords_all.max() <= 1.5:
        coords_all = coords_all * 384.0
    pid_to_idx = {pid: i for i, pid in enumerate(pids)}

    def load_case(pid: str):
        row = df[df["patient_id"] == pid].iloc[0]
        gray = np.array(Image.open(ROOT / "data" / "raw" / "cache_384_clahe" / row["image_file"]).convert("L"))
        return row, gray, coords_all[pid_to_idx[pid]].copy()

    s_pid = find_clear_s_shaped(df, pid_to_idx, coords_all)
    kyp_candidates = df[(df["curvature_type"] == "Kyphosis") & (df["cobb_angle"].between(-20.0, -12.0))]
    kyp_pid = str(kyp_candidates.iloc[0]["patient_id"]) if len(kyp_candidates) else "P_4692"

    fig = plt.figure(figsize=(16.0, 5.5), dpi=300, facecolor="white")
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.08, 2.15], wspace=0.07, left=0.012, right=0.988, top=0.86, bottom=0.03)

    # Khung A: Đo góc Cobb C2-C7
    ax_a = fig.add_subplot(gs[0])
    row_a, gray_a, pts_a = load_case("P_3764")
    crop_a, x0, y0 = crop_spine(gray_a, pts_a, pad_x=104, pad_y=44)
    p_a = pts_a - np.array([x0, y0])
    ax_a.imshow(crop_a, cmap="gray", vmin=0, vmax=255)

    for s in (5, 9, 13, 17):
        quad = ordered_quad(p_a[s:s + 4])
        ax_a.plot(quad[:, 0], quad[:, 1], color="#38bdf8", linewidth=1.2, alpha=0.82, zorder=4)
    quad_c7 = ordered_quad(p_a[[21, 22, 2, 3]])
    ax_a.plot(quad_c7[:, 0], quad_c7[:, 1], color="#fb7185", linewidth=1.1, linestyle=":", alpha=0.85, zorder=4)
    ax_a.scatter(p_a[:, 0], p_a[:, 1], s=22, c="#00f5d4", edgecolors="#0f172a", linewidths=0.7, zorder=7)

    _, b2 = draw_extended_endplate(ax_a, p_a[0], p_a[1], ext_left=14, ext_right=42, color="#22c55e", lw=2.8)
    draw_extended_endplate(ax_a, p_a[2], p_a[3], ext_left=14, ext_right=42, color="#fbbf24", lw=2.8)

    c7_center = p_a[[21, 22, 2, 3]].mean(axis=0)
    circ = patches.Circle((c7_center[0], c7_center[1] + 3), radius=24, fill=False, edgecolor="#ff4d6d", linestyle="--", linewidth=2.1, zorder=8)
    ax_a.add_patch(circ)

    w_a = crop_a.shape[1]
    ax_a.annotate(
        "Bờ dưới đốt C2 (góc α₂)",
        xy=(b2[0] - 4, b2[1]),
        xytext=(min(b2[0] - 14, w_a * 0.48), max(28, b2[1] - 26)),
        color="#4ade80", fontsize=8.8, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#4ade80", lw=1.5),
        bbox=dict(boxstyle="round,pad=0.22", fc="#0f172a", ec="#22c55e", alpha=0.88), zorder=9,
    )
    ax_a.annotate(
        "Bờ dưới đốt C7 (góc α₇)\nBóng vai có thể che bờ xương",
        xy=(c7_center[0] + 14, c7_center[1]),
        xytext=(min(c7_center[0] + 16, w_a * 0.42), c7_center[1] - 54),
        color="#fda4af", fontsize=8.5, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="#ff4d6d", lw=1.6),
        bbox=dict(boxstyle="round,pad=0.24", fc="#1e1b4b", ec="#ff4d6d", alpha=0.92), zorder=9,
    )
    ax_a.text(
        0.03, 0.97, "23 điểm mốc từ đốt C2 đến C7",
        transform=ax_a.transAxes, va="top", ha="left", fontsize=8.6, fontweight="bold", color="#67e8f9",
        bbox=dict(boxstyle="round,pad=0.24", fc="#0f172a", ec="none", alpha=0.84), zorder=9,
    )
    ax_a.text(
        0.50, 0.03, f"Góc Cobb = α₂ − α₇ ({row_a['cobb_angle']:+.1f}°)".replace(".", ","),
        transform=ax_a.transAxes, va="bottom", ha="center", fontsize=8.4, fontweight="bold", color="white",
        bbox=dict(boxstyle="round,pad=0.28", fc="#991b1b", ec="#fca5a5", alpha=0.93), zorder=9,
    )
    ax_a.set_xlim(0, crop_a.shape[1])
    ax_a.set_ylim(crop_a.shape[0], 0)
    ax_a.set_xticks([])
    ax_a.set_yticks([])
    ax_a.set_title("(A) Cách đo góc Cobb C2–C7 trên phim X-quang cổ nghiêng", fontsize=11.0, fontweight="bold", color="#991b1b", pad=8)

    # Khung B: 4 dạng cong
    gs_b = gridspec.GridSpecFromSubplotSpec(1, 4, subplot_spec=gs[1], wspace=0.05)
    specs = [
        ("P_3764", "1. Ưỡn cổ (35,5%)", "Đường cong hướng ra trước", "#0284c7"),
        ("P_3854", "2. Thẳng cổ (34,5%)", "Các đốt gần thẳng hàng", "#059669"),
        (s_pid, "3. Cong chữ S (19,8%)", "Uốn 2 chiều cắt dây cung\n(Góc dương trên phim này)", "#d97706"),
        (kyp_pid, "4. Gù cổ (10,2% · Ít mẫu)", "Cong gập ngược ra sau\n(Góc âm trên phim này)", "#e11d48"),
    ]
    for idx, (pid, title_top, desc_bot, col) in enumerate(specs):
        ax = fig.add_subplot(gs_b[idx])
        row_i, gray_i, pts_i = load_case(pid)
        crop_i, xi0, yi0 = crop_spine(gray_i, pts_i, pad_x=62, pad_y=42)
        pi = pts_i - np.array([xi0, yi0])
        centers = get_vertebra_centers(pi)

        ax.imshow(crop_i, cmap="gray", vmin=0, vmax=255)
        ax.plot([centers[0, 0], centers[-1, 0]], [centers[0, 1], centers[-1, 1]], color="#ffffff", linestyle="--", linewidth=1.6, alpha=0.90, zorder=5)
        ax.plot(centers[:, 0], centers[:, 1], color=col, linewidth=3.3, zorder=6)
        ax.scatter(centers[:, 0], centers[:, 1], s=35, c="white", edgecolors=col, linewidths=1.8, zorder=7)
        draw_extended_endplate(ax, pi[0], pi[1], ext_left=8, ext_right=22, color="#fde047", lw=2.0)
        draw_extended_endplate(ax, pi[2], pi[3], ext_left=8, ext_right=22, color="#fde047", lw=2.0)

        ax.text(
            0.50, 0.97, f"Góc Cobb = {row_i['cobb_angle']:+.1f}°".replace(".", ","),
            transform=ax.transAxes, va="top", ha="center", fontsize=8.8, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.22", fc=col, ec="white", lw=0.8, alpha=0.94), zorder=8,
        )
        ax.text(
            0.50, 0.03, desc_bot,
            transform=ax.transAxes, va="bottom", ha="center", fontsize=8.0, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.24", fc="#0f172a", ec=col, lw=1.1, alpha=0.89), zorder=8,
        )
        ax.set_xlim(0, crop_i.shape[1])
        ax.set_ylim(crop_i.shape[0], 0)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(col)
            sp.set_linewidth(2.2)
        ax.set_title(title_top, fontsize=10.0, fontweight="bold", color=col, pad=7)

    fig.text(
        0.67, 0.935,
        "(B) 4 dạng cong cột sống cổ (Đường nét đứt trắng là dây cung nối C2–C7; dạng chữ S uốn qua dây cung dù góc Cobb dương)",
        ha="center", va="center", fontsize=10.8, fontweight="bold", color="#991b1b",
    )

    out_path = ROOT / "outputs" / "figures" / "fig_minh_hoa_bai_toan.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[SAVED] {out_path} ({os.path.getsize(out_path):,} bytes)")


if __name__ == "__main__":
    main()
