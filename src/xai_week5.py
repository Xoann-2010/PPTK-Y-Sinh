"""
Module Giải thích Mô hình Học sâu (XAI), Audit Ca Sai số Biên,
Lượng hóa Độ bất định & Hiệu chỉnh Khử Co Đuôi (Tuần 5)
- Multi-Scale Regression LayerCAM (Stage 3 + Stage 4) & Eigen-CAM trên ConvNeXt-Tiny và ResNet-34
- Định lượng định vị giải phẫu đối chiếu 23 mốc xương C2-C7 chuẩn vàng từ datasets-JSON (N = 748)
- Phân tích Top 5 ca chuẩn nhất & Top 10 ca ngoại lai (kèm C7 Shoulder Occlusion Visibility Index)
- Phác đồ Sàng lọc & Chuyển tuyến Lâm sàng theo Độ bất định (Selective Referral Curve)
- Hiệu chỉnh hậu xử lý không rò rỉ (Validation -> Test): OLS, Deming Inverse, Passing-Bablok Inverse
"""

import gc
import json
import math
import os
import cv2
import numpy as np
import pandas as pd
import scipy.stats as stats
import torch

from models import CervicalCobbRegressor
from metrics import compute_regression_metrics
from biostats_week4 import (
    compute_bland_altman,
    compute_deming_regression,
    compute_icc_anova,
    compute_lins_ccc,
    compute_passing_bablok,
)


def load_landmarks_384(json_path: str, target_size: int = 384) -> dict:
    """Ánh xạ 23 mốc giải phẫu C2-C7 từ kích thước ảnh gốc sang không gian 384x384 Letterbox."""
    with open(json_path, "r", encoding="utf-8") as f:
        jd = json.load(f)

    h0 = int(jd["imageHeight"])
    w0 = int(jd["imageWidth"])
    scale = target_size / max(h0, w0)
    new_w = int(round(w0 * scale))
    new_h = int(round(h0 * scale))
    pad_x = (target_size - new_w) // 2
    pad_y = (target_size - new_h) // 2

    all_pts = {}
    pts_list = []
    for s in jd["shapes"]:
        lbl = s["label"]
        px, py = s["points"][0]
        x_t = float(px * scale + pad_x)
        y_t = float(py * scale + pad_y)
        all_pts[lbl] = (x_t, y_t)
        pts_list.append([x_t, y_t])

    pts_arr = np.array(pts_list, dtype=np.float32)

    # Tạo mặt nạ giải phẫu C2-C7: bao lồi 23 mốc + đệm giải phẫu 22 px, cắt gọn trong vùng ảnh thực
    valid_x1 = max(0, pad_x)
    valid_y1 = max(0, pad_y)
    valid_x2 = min(target_size, pad_x + new_w)
    valid_y2 = min(target_size, pad_y + new_h)

    hull = cv2.convexHull(np.round(pts_arr).astype(np.int32))
    mask_u8 = np.zeros((target_size, target_size), dtype=np.uint8)
    cv2.fillConvexPoly(mask_u8, hull, 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45))
    mask_u8 = cv2.dilate(mask_u8, kernel, iterations=1)

    valid_mask = np.zeros((target_size, target_size), dtype=np.uint8)
    valid_mask[valid_y1:valid_y2, valid_x1:valid_x2] = 1
    spine_mask = (mask_u8 & valid_mask) > 0

    rx1 = max(valid_x1, int(np.floor(pts_arr[:, 0].min())) - 22)
    ry1 = max(valid_y1, int(np.floor(pts_arr[:, 1].min())) - 22)
    rx2 = min(valid_x2, int(np.ceil(pts_arr[:, 0].max())) + 22)
    ry2 = min(valid_y2, int(np.ceil(pts_arr[:, 1].max())) + 22)

    c2l = all_pts["C2 bottom left"]
    c2r = all_pts["C2 bottom right"]
    c7l = all_pts["C7 bottom left"]
    c7r = all_pts["C7 bottom right"]

    a2 = math.degrees(math.atan2(c2r[1] - c2l[1], c2r[0] - c2l[0]))
    a7 = math.degrees(math.atan2(c7r[1] - c7l[1], c7r[0] - c7l[0]))

    return {
        "image_width": w0,
        "image_height": h0,
        "valid_box": (valid_x1, valid_y1, valid_x2, valid_y2),
        "roi_box": (rx1, ry1, rx2, ry2),
        "all_pts": all_pts,
        "pts_arr": pts_arr,
        "spine_mask": spine_mask,
        "c2l": c2l,
        "c2r": c2r,
        "c7l": c7l,
        "c7r": c7r,
        "c2_tilt_deg": round(a2, 2),
        "c7_tilt_deg": round(a7, 2),
        "cobb_json": round(a2 - a7, 4),
    }


def compute_c7_visibility_ratio(gray_384: np.ndarray, lm_info: dict) -> float:
    """Đo tỷ số độ nét cạnh Sobel quanh bản đáy C7 so với vùng C2-C4 để lượng hóa mức che mờ vai."""
    gx = cv2.Sobel(gray_384, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_384, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.hypot(gx, gy)

    c7_cx = int(round(0.5 * (lm_info["c7l"][0] + lm_info["c7r"][0])))
    c7_cy = int(round(0.5 * (lm_info["c7l"][1] + lm_info["c7r"][1])))
    x1 = max(0, c7_cx - 20)
    x2 = min(384, c7_cx + 21)
    y1 = max(0, c7_cy - 18)
    y2 = min(384, c7_cy + 19)
    patch_c7 = gmag[y1:y2, x1:x2]

    pts_c24 = [
        pt for k, pt in lm_info["all_pts"].items()
        if k.startswith(("C2 ", "C3 ", "C4 "))
    ]
    arr_c24 = np.array(pts_c24, dtype=np.float32)
    cx1 = max(0, int(np.floor(arr_c24[:, 0].min())) - 12)
    cy1 = max(0, int(np.floor(arr_c24[:, 1].min())) - 12)
    cx2 = min(384, int(np.ceil(arr_c24[:, 0].max())) + 12)
    cy2 = min(384, int(np.ceil(arr_c24[:, 1].max())) + 12)
    patch_c24 = gmag[cy1:cy2, cx1:cx2]

    c7_std = float(np.std(patch_c7)) if patch_c7.size > 0 else 0.0
    c24_std = float(np.std(patch_c24)) if patch_c24.size > 0 else 1.0
    return round(c7_std / max(1e-6, c24_std), 4)


def normalize_heatmap_in_box(hmap: np.ndarray, valid_box: tuple) -> np.ndarray:
    """Chuẩn hóa bản đồ nhiệt về [0, 1] chỉ bên trong vùng ảnh thực (loại bỏ dải đệm Letterbox)."""
    vx1, vy1, vx2, vy2 = valid_box
    out = np.zeros_like(hmap, dtype=np.float32)
    crop = hmap[vy1:vy2, vx1:vx2]
    if crop.size == 0:
        return out
    lo = float(np.min(crop))
    hi = float(np.max(crop))
    if hi - lo > 1e-8:
        out[vy1:vy2, vx1:vx2] = (crop - lo) / (hi - lo)
    return out


def extract_multiscale_cam_and_eigencam(
    model: torch.nn.Module,
    x_norm: torch.Tensor,
    backbone_name: str,
    valid_box: tuple,
) -> dict:
    """
    Trích xuất đồng thời Multi-Scale Magnitude LayerCAM (Stage 3 + Stage 4) và Eigen-CAM (Stage 4).
    Dùng |dY/dA| * |A| để bảo toàn cả đặc trưng góc dương (Lordosis) lẫn góc âm (Kyphosis).
    """
    if backbone_name == "convnext_tiny":
        tl3 = model.encoder.features[5][-1]
        tl4 = model.encoder.features[7][-1]
    elif backbone_name == "resnet34":
        tl3 = model.encoder.layer3[-1]
        tl4 = model.encoder.layer4[-1]
    else:
        raise ValueError(f"Chưa hỗ trợ trích xuất CAM cho backbone: {backbone_name}")

    a3, g3, a4, g4 = [], [], [], []
    hooks = [
        tl3.register_forward_hook(lambda mod, inp, out: a3.append(out)),
        tl3.register_full_backward_hook(lambda mod, gin, gout: g3.append(gout[0])),
        tl4.register_forward_hook(lambda mod, inp, out: a4.append(out)),
        tl4.register_full_backward_hook(lambda mod, gin, gout: g4.append(gout[0])),
    ]

    try:
        model.zero_grad(set_to_none=True)
        out = model(x_norm)
        pred_val = float(out.detach().item())
        out.sum().backward()
    finally:
        for h in hooks:
            h.remove()

    # Magnitude LayerCAM tại Stage 3 (24x24) và Stage 4 (12x12)
    raw_s3 = (g3[0].abs() * a3[0].abs()).sum(dim=1).squeeze(0).detach().cpu().numpy()
    raw_s4 = (g4[0].abs() * a4[0].abs()).sum(dim=1).squeeze(0).detach().cpu().numpy()

    s3_up = normalize_heatmap_in_box(cv2.resize(raw_s3, (384, 384), interpolation=cv2.INTER_CUBIC), valid_box)
    s4_up = normalize_heatmap_in_box(cv2.resize(raw_s4, (384, 384), interpolation=cv2.INTER_CUBIC), valid_box)
    ms_cam = normalize_heatmap_in_box(0.5 * s3_up + 0.5 * s4_up, valid_box)

    # Eigen-CAM tại Stage 4 (12x12): thành phần chính thứ nhất SVD trên kênh đặc trưng
    fm4 = a4[0].squeeze(0).detach().cpu().numpy()
    c4, h4, w4 = fm4.shape
    flat = fm4.reshape(c4, -1)
    flat = flat - flat.mean(axis=1, keepdims=True)
    _, _, vt = np.linalg.svd(flat, full_matrices=False)
    eig_small = np.abs(vt[0].reshape(h4, w4))
    eig_up = normalize_heatmap_in_box(cv2.resize(eig_small, (384, 384), interpolation=cv2.INTER_CUBIC), valid_box)

    return {
        "pred": pred_val,
        "cam_s3": s3_up,
        "cam_s4": s4_up,
        "cam_ms": ms_cam,
        "eig_s4": eig_up,
    }


def _cam_metrics_single(hmap: np.ndarray, lm_info: dict) -> tuple:
    """Tính Pointing Game hit, Spine ROI Attention Share (%) và Enrichment Ratio (x)."""
    mask = lm_info["spine_mask"]
    vx1, vy1, vx2, vy2 = lm_info["valid_box"]
    valid_area = max(1, (vx2 - vx1) * (vy2 - vy1))
    roi_area_share = float(mask.sum()) / float(valid_area)

    py, px = np.unravel_index(np.argmax(hmap), hmap.shape)
    hit = 1.0 if mask[py, px] else 0.0

    total_mass = float(hmap[vy1:vy2, vx1:vx2].sum())
    if total_mass > 1e-8:
        roi_mass_share = float(hmap[mask].sum()) / total_mass
    else:
        roi_mass_share = 0.0

    enrichment = roi_mass_share / max(1e-6, roi_area_share)
    return hit, roi_mass_share * 100.0, roi_area_share * 100.0, enrichment


def evaluate_xai_localization_on_test(
    base_dir: str,
    test_meta_df: pd.DataFrame,
    device: torch.device,
) -> tuple:
    """
    Chạy định lượng XAI trên toàn bộ N=748 phim Test cho ResNet-34, ConvNeXt-Tiny, Eigen-CAM và Fused CAM.
    Trả về (table9_df, per_image_xai_df).
    """
    cache_dir = os.path.join(base_dir, "data", "raw", "cache_384_clahe")
    json_dir = os.path.join(base_dir, "data", "raw", "datasets-JSON", "datasets-JSON")
    ckpt_dir = os.path.join(base_dir, "data", "raw", "checkpoints") if os.path.isdir(os.path.join(base_dir, "data", "raw", "checkpoints")) else os.path.join(base_dir, "outputs", "checkpoints")

    mean_gpu = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_gpu = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1)

    n_test = len(test_meta_df)
    lm_cache = []
    c7_vis_list = np.zeros(n_test, dtype=np.float32)
    imgs_u8 = np.zeros((n_test, 384, 384), dtype=np.uint8)

    for i, row in test_meta_df.iterrows():
        fname = row["image_file"]
        gray = cv2.imread(os.path.join(cache_dir, fname), cv2.IMREAD_GRAYSCALE)
        imgs_u8[i] = gray
        lm = load_landmarks_384(os.path.join(json_dir, fname.replace(".png", ".json")), target_size=384)
        lm_cache.append(lm)
        c7_vis_list[i] = compute_c7_visibility_ratio(gray, lm)

    # Pass 1: ResNet-34 CAM (lưu heatmap thu gọn 96x96 uint8 để ghép Fused CAM mà không tốn RAM)
    r34_small = np.zeros((n_test, 96, 96), dtype=np.uint8)
    r34_records = []

    m_r34 = CervicalCobbRegressor("resnet34", pretrained=False, dropout_rate=0.2).to(device)
    m_r34.load_state_dict(torch.load(os.path.join(ckpt_dir, "best_resnet34_smooth_l1.pth"), map_location=device, weights_only=False)["model_state_dict"])
    m_r34.eval()

    for i in range(n_test):
        x = torch.from_numpy(imgs_u8[i]).to(device, dtype=torch.float32).div_(255.0).view(1, 1, 384, 384).expand(1, 3, 384, 384).sub(mean_gpu).div_(std_gpu)
        res = extract_multiscale_cam_and_eigencam(m_r34, x, "resnet34", lm_cache[i]["valid_box"])
        hit, share, area_sh, enr = _cam_metrics_single(res["cam_ms"], lm_cache[i])
        r34_records.append((hit, share, area_sh, enr))
        r34_small[i] = np.round(cv2.resize(res["cam_ms"], (96, 96), interpolation=cv2.INTER_AREA) * 255.0).astype(np.uint8)

    del m_r34
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Pass 2: ConvNeXt-Tiny LayerCAM, Eigen-CAM & Fused Dual-Backbone CAM
    cnx_records, eig_records, fused_records = [], [], []
    m_cnx = CervicalCobbRegressor("convnext_tiny", pretrained=False, dropout_rate=0.2).to(device)
    m_cnx.load_state_dict(torch.load(os.path.join(ckpt_dir, "best_convnext_tiny_smooth_l1.pth"), map_location=device, weights_only=False)["model_state_dict"])
    m_cnx.eval()

    for i in range(n_test):
        x = torch.from_numpy(imgs_u8[i]).to(device, dtype=torch.float32).div_(255.0).view(1, 1, 384, 384).expand(1, 3, 384, 384).sub(mean_gpu).div_(std_gpu)
        res = extract_multiscale_cam_and_eigencam(m_cnx, x, "convnext_tiny", lm_cache[i]["valid_box"])
        cnx_records.append(_cam_metrics_single(res["cam_ms"], lm_cache[i]))
        eig_records.append(_cam_metrics_single(res["eig_s4"], lm_cache[i]))

        r34_up = cv2.resize(r34_small[i].astype(np.float32) / 255.0, (384, 384), interpolation=cv2.INTER_CUBIC)
        fused = normalize_heatmap_in_box(0.55 * res["cam_ms"] + 0.45 * r34_up, lm_cache[i]["valid_box"])
        fused_records.append(_cam_metrics_single(fused, lm_cache[i]))

    del m_cnx
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    per_img_df = pd.DataFrame({
        "patient_id": test_meta_df["patient_id"].values,
        "image_file": test_meta_df["image_file"].values,
        "curvature_type": test_meta_df["curvature_type"].values,
        "c2_tilt_deg": [lm["c2_tilt_deg"] for lm in lm_cache],
        "c7_tilt_deg": [lm["c7_tilt_deg"] for lm in lm_cache],
        "c7_visibility_ratio": c7_vis_list,
        "roi_area_pct": [r[2] for r in cnx_records],
        "r34_hit": [r[0] for r in r34_records],
        "r34_roi_share": [r[1] for r in r34_records],
        "r34_enrichment": [r[3] for r in r34_records],
        "cnx_hit": [r[0] for r in cnx_records],
        "cnx_roi_share": [r[1] for r in cnx_records],
        "cnx_enrichment": [r[3] for r in cnx_records],
        "eig_hit": [r[0] for r in eig_records],
        "eig_roi_share": [r[1] for r in eig_records],
        "eig_enrichment": [r[3] for r in eig_records],
        "fused_hit": [r[0] for r in fused_records],
        "fused_roi_share": [r[1] for r in fused_records],
        "fused_enrichment": [r[3] for r in fused_records],
    })

    # Tổng hợp Bảng 9 theo Phương pháp & Phân nhóm độ cong
    rows = []
    methods_cfg = [
        ("ResNet-34 (Multi-Scale LayerCAM)", "r34"),
        ("ConvNeXt-Tiny (Eigen-CAM Stage 4)", "eig"),
        ("ConvNeXt-Tiny (Multi-Scale LayerCAM)", "cnx"),
        ("Fused Dual-Backbone CAM (ConvNeXt + ResNet-34)", "fused"),
    ]
    for m_label, pfx in methods_cfg:
        for grp_name, sub_df in [("All Test", per_img_df)] + [
            (cur, per_img_df[per_img_df["curvature_type"] == cur])
            for cur in ["Straight", "Lordosis", "S-shaped", "Kyphosis"]
        ]:
            rows.append({
                "XAI Method": m_label,
                "Subgroup": grp_name,
                "N": len(sub_df),
                "Pointing Game (%)": round(float(sub_df[f"{pfx}_hit"].mean() * 100.0), 2),
                "C2-C7 Attention Share (%)": round(float(sub_df[f"{pfx}_roi_share"].mean()), 2),
                "C2-C7 ROI Area (%)": round(float(sub_df["roi_area_pct"].mean()), 2),
                "ROI Enrichment (x)": round(float(sub_df[f"{pfx}_enrichment"].mean()), 2),
            })

    table9_df = pd.DataFrame(rows)
    return table9_df, per_img_df, lm_cache


def _classify_outlier_mechanism(row: pd.Series, vis_q25: float) -> str:
    if row["abs_error"] < 0.25:
        return "Exact Anatomical Consensus"
    if row["curvature_type"] == "Kyphosis" and row["y_true"] < -15.0:
        return "Extreme Negative Tail + C7 Shoulder Occlusion"
    if row["curvature_type"] == "Kyphosis" and row["y_true"] > 5.0:
        return "Focal-vs-Global Kyphosis Paradox + Occluded C7"
    if abs(row["y_true"]) >= 25.0 and abs(row["y_pred_tta"]) < abs(row["y_true"]):
        return "High-Lordosis Tail Shrinkage (Regression Dilution)"
    if row["c7_visibility_ratio"] <= vis_q25:
        return "Low-Contrast C7 Endplate (Shoulder Overlap)"
    return "Subtle Endplate Boundary / Morphological Ambiguity"


def build_outlier_audit_table(
    per_img_xai_df: pd.DataFrame,
    test_meta_df: pd.DataFrame,
    member_preds_dict: dict,
    ens_opt_pred: np.ndarray,
    ens_tta_pred: np.ndarray,
) -> tuple:
    """Tạo Bảng 10: Audit Top 5 ca chính xác nhất & Top 10 ca sai số lớn nhất trên Tập Test."""
    df = test_meta_df[["patient_id", "image_file", "curvature_type", "age", "gender", "symptom", "cobb_angle"]].copy()
    df = df.rename(columns={"cobb_angle": "y_true"})
    df["y_pred_opt"] = np.round(ens_opt_pred, 2)
    df["y_pred_tta"] = np.round(ens_tta_pred, 2)
    df["error"] = np.round(ens_tta_pred - df["y_true"], 2)
    df["abs_error"] = np.round(np.abs(df["error"]), 2)

    member_cols = []
    for k, arr in member_preds_dict.items():
        df[k] = np.round(arr, 2)
        member_cols.append(k)
    df["ens_arch_std"] = np.round(np.std(df[member_cols].values, axis=1, ddof=1), 2)

    df = df.merge(
        per_img_xai_df[["patient_id", "c2_tilt_deg", "c7_tilt_deg", "c7_visibility_ratio", "cnx_hit", "cnx_roi_share"]],
        on="patient_id",
        how="left",
    )

    vis_q25 = float(np.percentile(df["c7_visibility_ratio"], 25))
    df["mechanism"] = df.apply(lambda r: _classify_outlier_mechanism(r, vis_q25), axis=1)

    best5 = df.sort_values("abs_error", ascending=True).head(5).copy()
    best5["Audit Group"] = "Top 5 Best"
    worst10 = df.sort_values("abs_error", ascending=False).head(10).copy()
    worst10["Audit Group"] = "Top 10 Worst"

    audit_full = pd.concat([best5, worst10], ignore_index=True)
    table10_df = audit_full[[
        "Audit Group", "patient_id", "image_file", "curvature_type", "age", "gender",
        "y_true", "y_pred_opt", "y_pred_tta", "error", "abs_error",
        "ens_arch_std", "c7_visibility_ratio", "mechanism",
    ]].rename(columns={
        "patient_id": "Patient ID",
        "image_file": "Image",
        "curvature_type": "Curvature",
        "age": "Age",
        "gender": "Gender",
        "y_true": "GT (°)",
        "y_pred_opt": "Opt (°)",
        "y_pred_tta": "TTA-3 (°)",
        "error": "Error (°)",
        "abs_error": "|Error| (°)",
        "ens_arch_std": "Arch SD (°)",
        "c7_visibility_ratio": "C7 Vis",
        "mechanism": "Identified Mechanism",
    })
    return table10_df, audit_full, df


def analyze_uncertainty_and_referral(
    y_true: np.ndarray,
    ens_pred: np.ndarray,
    member_preds_mat: np.ndarray,
    tta_angle_preds_mat: np.ndarray,
    train_mean_cobb: float,
) -> tuple:
    """
    Lượng hóa độ bất định (Arch SD + TTA SD + Tail Distance) và xây dựng phác đồ
    chuyển tuyến chọn lọc (Risk-Coverage Referral Curve).
    """
    abs_err = np.abs(ens_pred - y_true)
    sigma_arch = np.std(member_preds_mat, axis=1, ddof=1)
    sigma_tta = np.std(tta_angle_preds_mat, axis=1, ddof=1)
    sigma_total = np.sqrt(sigma_arch ** 2 + sigma_tta ** 2)
    tail_dist = np.abs(ens_pred - train_mean_cobb)

    def _z(v):
        return (v - np.mean(v)) / max(1e-8, np.std(v))

    triage_score = 0.70 * _z(sigma_total) + 0.30 * _z(tail_dist)

    sp_arch, p_arch = stats.spearmanr(sigma_arch, abs_err)
    sp_tot, p_tot = stats.spearmanr(sigma_total, abs_err)
    sp_tri, p_tri = stats.spearmanr(triage_score, abs_err)
    pr_tri, p_pr_tri = stats.pearsonr(triage_score, abs_err)

    mask_oot = abs_err > 5.0
    mw_u, mw_p = stats.mannwhitneyu(sigma_total[mask_oot], sigma_total[~mask_oot], alternative="greater")
    mw_tri_u, mw_tri_p = stats.mannwhitneyu(triage_score[mask_oot], triage_score[~mask_oot], alternative="greater")

    # Phác đồ chuyển tuyến theo tỷ lệ 0% -> 25% dựa trên Pure Epistemic SD và Composite Triage Score
    n = len(y_true)
    order_pure = np.argsort(sigma_total)[::-1]
    order_triage = np.argsort(triage_score)[::-1]

    rows = []
    for pct in [0, 5, 10, 15, 20, 25]:
        n_ref = int(round(n * pct / 100.0))
        keep_mask = np.ones(n, dtype=bool)
        if n_ref > 0:
            keep_mask[order_triage[:n_ref]] = False

        yt_k = y_true[keep_mask]
        yp_k = ens_pred[keep_mask]
        reg = compute_regression_metrics(yt_k, yp_k)
        icc = compute_icc_anova(yt_k, yp_k)

        # Cũng ghi nhận MAE khi lọc thuần theo sigma_total để so sánh minh bạch
        keep_pure = np.ones(n, dtype=bool)
        if n_ref > 0:
            keep_pure[order_pure[:n_ref]] = False
        reg_pure = compute_regression_metrics(y_true[keep_pure], ens_pred[keep_pure])

        rows.append({
            "Referral Rate (%)": f"{pct}%",
            "Cases Referred": n_ref,
            "Retained (N)": int(keep_mask.sum()),
            "Pure-SD MAE (°)": reg_pure["mae"],
            "Triage MAE (°)": reg["mae"],
            "Triage RMSE (°)": reg["rmse"],
            "Triage MedAE (°)": reg["medae"],
            "Retained ≤ 3° (%)": reg["within_3deg_pct"],
            "Retained ≤ 5° (%)": reg["within_5deg_pct"],
            "Retained ICC(2,1)": icc["icc2_1"],
        })

    table11_df = pd.DataFrame(rows)
    unc_stats = {
        "sigma_arch_mean": round(float(np.mean(sigma_arch)), 4),
        "sigma_tta_mean": round(float(np.mean(sigma_tta)), 4),
        "sigma_total_mean": round(float(np.mean(sigma_total)), 4),
        "sigma_total_oot_mean": round(float(np.mean(sigma_total[mask_oot])), 4),
        "sigma_total_ok_mean": round(float(np.mean(sigma_total[~mask_oot])), 4),
        "spearman_arch_r": round(float(sp_arch), 4),
        "spearman_arch_p": float(p_arch),
        "spearman_total_r": round(float(sp_tot), 4),
        "spearman_total_p": float(p_tot),
        "spearman_triage_r": round(float(sp_tri), 4),
        "spearman_triage_p": float(p_tri),
        "pearson_triage_r": round(float(pr_tri), 4),
        "pearson_triage_p": float(p_pr_tri),
        "mannwhitney_sigma_U": float(mw_u),
        "mannwhitney_sigma_p": float(mw_p),
        "mannwhitney_triage_U": float(mw_tri_u),
        "mannwhitney_triage_p": float(mw_tri_p),
    }
    return unc_stats, table11_df, sigma_arch, sigma_tta, sigma_total, triage_score


def evaluate_posthoc_calibration(
    val_y_true: np.ndarray,
    val_y_pred: np.ndarray,
    test_y_true: np.ndarray,
    test_y_pred: np.ndarray,
) -> tuple:
    """
    Khớp hiệu chỉnh tuyến tính CHỈ trên tập Validation (N=743), sau đó kiểm chứng
    khả năng khử Proportional Bias trên tập Test độc lập (N=748).
    """
    ols = stats.linregress(val_y_pred, val_y_true)
    dem_val = compute_deming_regression(val_y_true, val_y_pred, delta=1.0)
    pb_val = compute_passing_bablok(val_y_true, val_y_pred)

    y_cal_ols = ols.slope * test_y_pred + ols.intercept
    y_cal_dem = (test_y_pred - dem_val["intercept"]) / dem_val["slope"]
    y_cal_pb = (test_y_pred - pb_val["intercept"]) / pb_val["slope"]

    configs = [
        ("Uncalibrated (Weighted Opt)", "y_cal = y", test_y_pred),
        (
            "OLS Calibration (Val-fitted)",
            f"y_cal = {ols.slope:.4f}y {ols.intercept:+.4f}",
            y_cal_ols,
        ),
        (
            "Deming Inverse Cal (Val-fitted)",
            f"y_cal = (y { -dem_val['intercept']:+.4f}) / {dem_val['slope']:.4f}",
            y_cal_dem,
        ),
        (
            "Passing-Bablok Inverse Cal (Val-fitted)",
            f"y_cal = (y { -pb_val['intercept']:+.4f}) / {pb_val['slope']:.4f}",
            y_cal_pb,
        ),
    ]

    rows = []
    cal_summary = {"val_fit": {"ols_slope": float(ols.slope), "ols_intercept": float(ols.intercept), "deming": dem_val, "passing_bablok": pb_val}, "test_eval": {}}

    for name, formula, yp in configs:
        reg = compute_regression_metrics(test_y_true, yp)
        icc = compute_icc_anova(test_y_true, yp)
        ccc = compute_lins_ccc(test_y_true, yp)
        ba = compute_bland_altman(test_y_true, yp)
        pb = compute_passing_bablok(test_y_true, yp)

        rows.append({
            "Calibration Method": name,
            "Val-Fitted Formula": formula,
            "Test MAE (°)": reg["mae"],
            "Test RMSE (°)": reg["rmse"],
            "MedAE (°)": reg["medae"],
            "≤ 5° (%)": reg["within_5deg_pct"],
            "ICC(2,1)": icc["icc2_1"],
            "Lin CCC": ccc["ccc"],
            "Bias (°)": ba["bias"],
            "Prop Bias Slope": ba["prop_slope"],
            "Prop Bias p": round(ba["prop_p"], 4),
            "PB Slope [95% CI]": f"{pb['slope']:.3f} [{pb['slope_ci_low']:.3f}, {pb['slope_ci_high']:.3f}]",
            "PB Intercept [95% CI]": f"{pb['intercept']:+.2f} [{pb['intercept_ci_low']:+.2f}, {pb['intercept_ci_high']:+.2f}]",
            "Slope=1 & Int=0": "Yes" if (pb["slope_includes_1"] and pb["intercept_includes_0"]) else ("Slope=1 only" if pb["slope_includes_1"] else ("Int=0 only" if pb["intercept_includes_0"] else "No")),
        })
        cal_summary["test_eval"][name] = {
            "formula": formula,
            "mae": reg["mae"],
            "rmse": reg["rmse"],
            "medae": reg["medae"],
            "within_5deg_pct": reg["within_5deg_pct"],
            "icc2_1": icc["icc2_1"],
            "ccc": ccc["ccc"],
            "bland_altman": ba,
            "passing_bablok": pb,
        }

    table12_df = pd.DataFrame(rows)
    return cal_summary, table12_df, y_cal_pb
