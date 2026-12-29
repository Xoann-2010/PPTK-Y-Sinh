"""
Module Phân tích Tổng hợp & Kiểm thử Chịu lỗi Lâm sàng Tuần 8 (Capstone Week 8):
- Trích xuất xác định đặc trưng Stage-2 trên Train (448->384 center-crop, N=3.471) & Val/Test TTA-3.
- Bảng 21: Tổ hợp Đa luồng Thần kinh - Cơ sinh học (Neuro-Biomechanical Meta-Stacking) chẩn đoán
  4 lớp hình thái cột sống cổ (Lordosis, Straight, S-shaped, Kyphosis) với 26 đặc trưng uốn cong.
- Bảng 22: Kiểm thử Chịu lỗi Lâm sàng End-to-End (Clinical Stress-Test) qua 10 điều kiện nhiễu ảnh X-quang
  trên Test độc lập (N=748), so sánh Single Holistic CNN vs Stage-2 Zoom vs Multi-Stage Cascade.
- Bảng 23 & Bảng 24: Chứng nhận Thống kê Y sinh Toàn diện (Bootstrap B=2.000 95% CI, Wilcoxon/McNemar)
  & Kiểm định Công bằng 15 phân nhóm lâm sàng/nhân khẩu học (Tuần 2 -> Tuần 8).
"""

import gc
import math
import os
import time
import cv2
import numpy as np
import pandas as pd
import scipy.stats as stats
import torch
import torch.nn.functional as F
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader, Dataset

from biostats_week4 import (
    add_age_group,
    compute_bland_altman,
    compute_full_biostats,
    compute_icc_anova,
    compute_lins_ccc,
    run_subgroup_hypothesis_tests,
)
from conformal_week6 import _endplate_angles_np
from dataset_week6 import CSXAWeek6Dataset, prepare_landmarks_cache
from dataset_week7 import CURVATURE_CLASSES, CURV_TO_IDX, CSXAWeek7ZoomDataset, extract_stage1_dual_preds, prepare_stage2_zoom_cache
from metrics import compute_regression_metrics
from models import CervicalCobbRegressor
from models_week6 import CervicalAnatomicalFPN
from models_week7 import CascadeZoomAnatFPN
from train_week6 import predict_anatomical_fpn_with_tta, predict_holistic_with_tta
from train_week7 import _roi_to_384_np, predict_zoom_fpn_with_tta


def _make_norm_tensors(device: torch.device):
    mean_gpu = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_gpu = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    return mean_gpu, std_gpu


class _TrainCenterCropRoIDataset(Dataset):
    """Dataset cắt tâm xác định 448x448 -> 384x384 trên tập Train (N=3.471) cho suy luận Stage-2."""

    def __init__(self, csv_path: str, roi_cache_dir: str, roi_meta_map: dict):
        self.df = pd.read_csv(csv_path).reset_index(drop=True)
        self.roi_cache_dir = roi_cache_dir
        self.roi_meta_map = roi_meta_map

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        pid = str(row["patient_id"])
        fn = str(row["image_file"])
        img_448 = cv2.imread(os.path.join(self.roi_cache_dir, fn), cv2.IMREAD_GRAYSCALE)
        if img_448 is None:
            raise FileNotFoundError(f"Không tìm thấy ảnh RoI: {fn}")
        if img_448.shape[0] == 448 and img_448.shape[1] == 448:
            img_384 = img_448[32:416, 32:416]
        else:
            img_384 = cv2.resize(img_448, (384, 384), interpolation=cv2.INTER_AREA)
        roi_box = self.roi_meta_map[pid]["roi_box"].astype(np.float32)
        out_sz = int(self.roi_meta_map[pid]["out_size"])
        return torch.from_numpy(np.ascontiguousarray(img_384)).unsqueeze(0), roi_box, out_sz


def extract_stage2_train_val_test_bundle(base_dir: str, device: torch.device) -> dict:
    """
    Nạp hoặc trích xuất toàn bộ đầu ra Stage-2 (0° cho Train N=3.471; TTA-3 cho Val N=743 & Test N=748),
    kèm kiểm tra bất biến tọa độ Train MRE < 2.0 px.
    """
    train_csv = os.path.join(base_dir, "data", "processed", "train.csv")
    val_csv = os.path.join(base_dir, "data", "processed", "val.csv")
    test_csv = os.path.join(base_dir, "data", "processed", "test.csv")
    img_dir = os.path.join(base_dir, "data", "raw", "datasets-PNG", "datasets-PNG")
    cache_384_dir = os.path.join(base_dir, "data", "raw", "cache_384_clahe")
    roi_cache_dir = os.path.join(base_dir, "data", "raw", "cache_roi_week7")
    ckpt_dir = os.path.join(base_dir, "data", "raw", "checkpoints") if os.path.isdir(os.path.join(base_dir, "data", "raw", "checkpoints")) else os.path.join(base_dir, "outputs", "checkpoints")

    lm_map = prepare_landmarks_cache(base_dir, img_size=384)
    stage1_map = extract_stage1_dual_preds(base_dir, device)
    roi_meta_map = prepare_stage2_zoom_cache(base_dir, stage1_map, lm_map, margin_eval_384=46.0, margin_train_384=54.0)

    train_df = pd.read_csv(train_csv).reset_index(drop=True)
    val_df = pd.read_csv(val_csv).reset_index(drop=True)
    test_df = pd.read_csv(test_csv).reset_index(drop=True)

    tr_npz = os.path.join(roi_cache_dir, "stage2_train_morph_week8.npz")
    vt_npz = os.path.join(roi_cache_dir, "stage2_val_test_tta3_week8.npz")

    if os.path.exists(tr_npz):
        zt = np.load(tr_npz, allow_pickle=True)
        tr_bundle = {k: zt[k] for k in zt.files}
        print(f"[W8 CACHE] Đã nạp Stage-2 Train features ({len(tr_bundle['patient_ids'])} ca) từ {tr_npz}", flush=True)
    else:
        t0 = time.time()
        print(f"[W8 INFER] Đang trích xuất Stage-2 trên Train (N={len(train_df)}, 448->384 center-crop)...", flush=True)
        tr_ds = _TrainCenterCropRoIDataset(train_csv, roi_cache_dir, roi_meta_map)
        tr_loader = DataLoader(tr_ds, batch_size=16, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
        mean_gpu, std_gpu = _make_norm_tensors(device)

        def _run_tr_one(bb: str, ckpt: str):
            m = CascadeZoomAnatFPN(backbone_name=bb, pretrained=False, fpn_dim=128, num_landmarks=23, num_classes=4, dropout_rate=0.2).to(device)
            m.load_state_dict(torch.load(os.path.join(ckpt_dir, ckpt), map_location=device, weights_only=False)["model_state_dict"])
            m.eval()
            c_list, fus_list, c26_list, prob_list = [], [], [], []
            with torch.no_grad():
                for imgs, roi_boxes, out_szs in tr_loader:
                    x = imgs.to(device, non_blocking=True, dtype=torch.float32).div_(255.0).expand(-1, 3, -1, -1).sub(mean_gpu).div_(std_gpu)
                    with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                        out = m(x)
                    c_roi = out["coords_roi"].float().cpu().numpy()
                    rb = roi_boxes.numpy()
                    osz = out_szs.numpy().astype(np.float32)
                    # Nếu out_sz == 448, center-crop bắt đầu tại (32, 32) trong ảnh 448x448
                    shift = np.where(osz == 448.0, 32.0, 0.0)[:, None, None]
                    scale_to_384 = (rb[:, 2] / osz)[:, None, None]
                    c_384 = rb[:, :2][:, None, :] + (c_roi + shift) * scale_to_384

                    c_list.append(c_384.astype(np.float32))
                    fus_list.append(out["y_fusion"].float().cpu().numpy())
                    c26_list.append(out["y_c2c6"].float().cpu().numpy())
                    prob_list.append(out["curv_probs"].float().cpu().numpy())
            del m
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            return (
                np.concatenate(c_list, axis=0),
                np.concatenate(fus_list, axis=0).astype(np.float64),
                np.concatenate(c26_list, axis=0).astype(np.float64),
                np.concatenate(prob_list, axis=0).astype(np.float64),
            )

        r34_c, r34_y, r34_c26, r34_p = _run_tr_one("resnet34", "best_resnet34_zoom_fpn.pth")
        cnx_c, cnx_y, cnx_c26, cnx_p = _run_tr_one("convnext_tiny", "best_convnext_tiny_zoom_fpn.pth")

        tr_pids = train_df["patient_id"].astype(str).values
        tr_gt_c = np.stack([lm_map[p]["coords"] for p in tr_pids], axis=0)
        dual_c = 0.40 * cnx_c + 0.60 * r34_c
        tr_mre = float(np.linalg.norm(dual_c - tr_gt_c, axis=-1).mean())
        print(f"[W8 SANITY] Stage-2 Train Center-Crop Dual MRE = {tr_mre:.4f} px (trong {time.time() - t0:.2f}s)", flush=True)
        if tr_mre > 2.5:
            raise RuntimeError(f"Train Center-Crop Dual MRE quá cao ({tr_mre:.3f} px > 2.5 px) - kiểm tra lại công thức tọa độ!")

        tr_bundle = {
            "patient_ids": tr_pids.astype("<U16"),
            "r34_coords_384": r34_c,
            "cnx_coords_384": cnx_c,
            "r34_y_fus": r34_y,
            "cnx_y_fus": cnx_y,
            "r34_y_c2c6": r34_c26,
            "cnx_y_c2c6": cnx_c26,
            "r34_probs": r34_p,
            "cnx_probs": cnx_p,
            "train_dual_mre_384": np.array([tr_mre], dtype=np.float64),
        }
        np.savez_compressed(tr_npz, **tr_bundle)

    if os.path.exists(vt_npz):
        zv = np.load(vt_npz, allow_pickle=True)
        vt_bundle = {k: zv[k] for k in zv.files}
        print(f"[W8 CACHE] Đã nạp Val/Test Stage-2 TTA-3 bundle từ {vt_npz}", flush=True)
    else:
        t1 = time.time()
        print("[W8 INFER] Đang suy luận TTA-3 Stage-1 & Stage-2 trên Validation (743) & Test (748)...", flush=True)
        val_zoom_ds = CSXAWeek7ZoomDataset(val_csv, roi_cache_dir, lm_map, roi_meta_map, is_train=False, preload_ram=True)
        test_zoom_ds = CSXAWeek7ZoomDataset(test_csv, roi_cache_dir, lm_map, roi_meta_map, is_train=False, preload_ram=True)
        val_zoom_loader = DataLoader(val_zoom_ds, batch_size=16, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
        test_zoom_loader = DataLoader(test_zoom_ds, batch_size=16, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

        s2_r34_v = predict_zoom_fpn_with_tta(os.path.join(ckpt_dir, "best_resnet34_zoom_fpn.pth"), "resnet34", val_zoom_loader, device)
        s2_r34_t = predict_zoom_fpn_with_tta(os.path.join(ckpt_dir, "best_resnet34_zoom_fpn.pth"), "resnet34", test_zoom_loader, device)
        s2_cnx_v = predict_zoom_fpn_with_tta(os.path.join(ckpt_dir, "best_convnext_tiny_zoom_fpn.pth"), "convnext_tiny", val_zoom_loader, device)
        s2_cnx_t = predict_zoom_fpn_with_tta(os.path.join(ckpt_dir, "best_convnext_tiny_zoom_fpn.pth"), "convnext_tiny", test_zoom_loader, device)

        val_ds_384 = CSXAWeek6Dataset(val_csv, img_dir, lm_map, img_size=384, is_train=False, use_clahe=True, cache_dir=cache_384_dir, preload_ram=True, return_uint8=True)
        test_ds_384 = CSXAWeek6Dataset(test_csv, img_dir, lm_map, img_size=384, is_train=False, use_clahe=True, cache_dir=cache_384_dir, preload_ram=True, return_uint8=True)
        val_loader_384 = DataLoader(val_ds_384, batch_size=32, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
        test_loader_384 = DataLoader(test_ds_384, batch_size=32, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

        s1_r34_v = predict_anatomical_fpn_with_tta(os.path.join(ckpt_dir, "best_resnet34_anat_fpn.pth"), "resnet34", val_loader_384, device)
        s1_r34_t = predict_anatomical_fpn_with_tta(os.path.join(ckpt_dir, "best_resnet34_anat_fpn.pth"), "resnet34", test_loader_384, device)
        s1_cnx_v = predict_anatomical_fpn_with_tta(os.path.join(ckpt_dir, "best_convnext_tiny_anat_fpn.pth"), "convnext_tiny", val_loader_384, device)
        s1_cnx_t = predict_anatomical_fpn_with_tta(os.path.join(ckpt_dir, "best_convnext_tiny_anat_fpn.pth"), "convnext_tiny", test_loader_384, device)

        vt_bundle = {
            "val_s2_r34_coords": s2_r34_v["coords_384"], "val_s2_cnx_coords": s2_cnx_v["coords_384"],
            "test_s2_r34_coords": s2_r34_t["coords_384"], "test_s2_cnx_coords": s2_cnx_t["coords_384"],
            "val_s1_r34_coords": s1_r34_v["coords_384"], "val_s1_cnx_coords": s1_cnx_v["coords_384"],
            "test_s1_r34_coords": s1_r34_t["coords_384"], "test_s1_cnx_coords": s1_cnx_t["coords_384"],
            "val_s2_r34_probs": s2_r34_v["curv_probs_tta"], "val_s2_cnx_probs": s2_cnx_v["curv_probs_tta"],
            "test_s2_r34_probs": s2_r34_t["curv_probs_tta"], "test_s2_cnx_probs": s2_cnx_t["curv_probs_tta"],
            "val_s2_r34_fus": s2_r34_v["y_fusion_tta"], "val_s2_cnx_fus": s2_cnx_v["y_fusion_tta"],
            "test_s2_r34_fus": s2_r34_t["y_fusion_tta"], "test_s2_cnx_fus": s2_cnx_t["y_fusion_tta"],
            "val_s2_r34_c2c6": s2_r34_v["y_c2c6_tta"], "val_s2_cnx_c2c6": s2_cnx_v["y_c2c6_tta"],
            "test_s2_r34_c2c6": s2_r34_t["y_c2c6_tta"], "test_s2_cnx_c2c6": s2_cnx_t["y_c2c6_tta"],
            "val_s1_r34_fus": s1_r34_v["y_fusion_tta"], "val_s1_cnx_fus": s1_cnx_v["y_fusion_tta"],
            "test_s1_r34_fus": s1_r34_t["y_fusion_tta"], "test_s1_cnx_fus": s1_cnx_t["y_fusion_tta"],
        }
        np.savez_compressed(vt_npz, **vt_bundle)
        print(f"[W8 INFER] Hoàn tất trích xuất & cache Val/Test TTA-3 trong {time.time() - t1:.2f}s -> {vt_npz}", flush=True)

    return {
        "train": tr_bundle,
        "vt": vt_bundle,
        "train_df": train_df,
        "val_df": val_df,
        "test_df": test_df,
        "lm_map": lm_map,
        "stage1_map": stage1_map,
        "roi_meta_map": roi_meta_map,
    }


def extract_rich_biomech_features(coords_384: np.ndarray, y_cobb: np.ndarray, y_c2c6: np.ndarray) -> tuple:
    """
    Trích 26 đặc trưng cơ sinh học bất biến tịnh tiến & tỷ lệ từ 23 mốc giải phẫu C2-C7:
    - 4 góc tổng thể (y_cobb, y_c2c6, a2-a7, a2-a6)
    - 6 độ nghiêng bản đáy chuẩn hóa trung bình (a2..a7 - mean)
    - 5 góc liên đốt sống kề nhau (C2-C3 .. C6-C7)
    - 5 chỉ số cung vùng & đảo chiều uốn cong (Upper C2-C4, Mid C3-C5, Lower C4-C7, Regional Opposition, Max Seg Opposition)
    - 6 độ lệch dây cung trực giao C2-C7 (%): d3..d6, Chỉ số Ishihara (tổng), Chỉ số Cắt chéo Sigmoid (Inflection Product)
    """
    a2 = _endplate_angles_np(coords_384, 0, 1)
    a3 = _endplate_angles_np(coords_384, 7, 8)
    a4 = _endplate_angles_np(coords_384, 11, 12)
    a5 = _endplate_angles_np(coords_384, 15, 16)
    a6 = _endplate_angles_np(coords_384, 19, 20)
    a7 = _endplate_angles_np(coords_384, 2, 3)

    a_stack = np.column_stack([a2, a3, a4, a5, a6, a7])
    a_mean = a_stack.mean(axis=1, keepdims=True)
    a_centered = a_stack - a_mean  # 6 cols

    s23 = a2 - a3
    s34 = a3 - a4
    s45 = a4 - a5
    s56 = a5 - a6
    s67 = a6 - a7
    segs = np.column_stack([s23, s34, s45, s56, s67])  # 5 cols

    upper_arch = a2 - a4
    mid_arch = a3 - a5
    lower_arch = a4 - a7
    reg_opp = -(upper_arch * lower_arch) / 100.0
    max_seg_opp = np.maximum(0.0, segs.max(axis=1) * (-segs.min(axis=1))) / 25.0

    # Dây cung C2 (trung điểm 0,1) -> C7 (trung điểm 2,3) & 4 tâm đốt C3..C6
    p_top = 0.5 * (coords_384[:, 0, :] + coords_384[:, 1, :])
    p_bot = 0.5 * (coords_384[:, 2, :] + coords_384[:, 3, :])
    v_chord = p_bot - p_top
    chord_len = np.maximum(np.linalg.norm(v_chord, axis=1), 1e-4)
    nx = -v_chord[:, 1] / chord_len
    ny = v_chord[:, 0] / chord_len

    cen_idxs = [[5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]]
    devs = []
    for idxs in cen_idxs:
        c = coords_384[:, idxs, :].mean(axis=1)
        rel = c - p_top
        d_pct = ((rel[:, 0] * nx + rel[:, 1] * ny) / chord_len) * 100.0
        devs.append(d_pct)
    d_mat = np.column_stack(devs)  # 4 cols (%)
    ishihara_idx = d_mat.sum(axis=1)
    sigmoid_cross = np.maximum(0.0, d_mat.max(axis=1)) * np.maximum(0.0, -d_mat.min(axis=1))

    feats = np.column_stack([
        y_cobb,
        y_c2c6,
        a2 - a7,
        a2 - a6,
        a_centered,       # 6
        segs,             # 5
        upper_arch,
        mid_arch,
        lower_arch,
        reg_opp,
        max_seg_opp,
        d_mat,            # 4
        ishihara_idx,
        sigmoid_cross,
    ])
    aux = {
        "upper_arch": upper_arch,
        "lower_arch": lower_arch,
        "ishihara_idx": ishihara_idx,
        "sigmoid_cross": sigmoid_cross,
    }
    return feats.astype(np.float64), aux


def _bootstrap_acc_ci(y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    correct = (y_true == y_pred).astype(np.float64)
    accs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        accs[b] = correct[idx].mean() * 100.0
    lo, hi = np.percentile(accs, [2.5, 97.5])
    return float(lo), float(hi)


def _exact_mcnemar_binary(ok_a: np.ndarray, ok_b: np.ndarray) -> float:
    """Kiểm định McNemar chính xác giữa hai bộ phân loại nhị phân đúng/sai."""
    n10 = int(np.sum(ok_a & (~ok_b)))
    n01 = int(np.sum((~ok_a) & ok_b))
    n_disc = n10 + n01
    if n_disc == 0:
        return 1.0
    res = stats.binomtest(min(n10, n01), n=n_disc, p=0.5, alternative="two-sided")
    return float(res.pvalue)


def evaluate_morphology_meta_stacking(bundle: dict) -> tuple:
    """
    Bảng 21: Meta-Stacking Thần kinh - Cơ sinh học (Zero Test Leakage) cho chẩn đoán 4 lớp hình thái:
    - Stream A: HGB + MLP + RBF-SVC huấn luyện trên 3.471 ca Train (tọa độ Stage-2 kèm jitter 0.50px mô phỏng nhiễu Test).
    - Stream B: Stratified 5-Fold OOF trên Validation (743 ca) với 26 đặc trưng cơ sinh học.
    - Stream C: W7 Stage-2 Multi-Task Zoom-FPN (ResNet-34 + ConvNeXt-Tiny TTA-3).
    - Tổ hợp & hiệu chuẩn ngưỡng xác suất nghiêm ngặt trên Validation OOF -> đánh giá mù trên Test (N=748).
    """
    tr_df, val_df, test_df = bundle["train_df"], bundle["val_df"], bundle["test_df"]
    tr_b, vt_b = bundle["train"], bundle["vt"]

    y_tr = np.array([CURV_TO_IDX[str(c)] for c in tr_df["curvature_type"]], dtype=np.int64)
    y_val = np.array([CURV_TO_IDX[str(c)] for c in val_df["curvature_type"]], dtype=np.int64)
    y_test = np.array([CURV_TO_IDX[str(c)] for c in test_df["curvature_type"]], dtype=np.int64)

    # Tọa độ Cascade / Dual-Stage2 (trọng số Stage-2 = 0.40 CNX + 0.60 R34 từ Table 17; Cascade từ Week 7)
    tr_coords = 0.40 * tr_b["cnx_coords_384"].astype(np.float64) + 0.60 * tr_b["r34_coords_384"].astype(np.float64)
    val_coords = (
        0.0136 * vt_b["val_s1_r34_coords"]
        + 0.5709 * vt_b["val_s2_r34_coords"]
        + 0.4155 * vt_b["val_s2_cnx_coords"]
    ).astype(np.float64)
    test_coords = (
        0.0136 * vt_b["test_s1_r34_coords"]
        + 0.5709 * vt_b["test_s2_r34_coords"]
        + 0.4155 * vt_b["test_s2_cnx_coords"]
    ).astype(np.float64)

    tr_cobb = 0.568 * tr_b["cnx_y_fus"] + 0.432 * tr_b["r34_y_fus"]
    val_cobb = 0.568 * vt_b["val_s2_cnx_fus"] + 0.432 * vt_b["val_s2_r34_fus"]
    test_cobb = 0.568 * vt_b["test_s2_cnx_fus"] + 0.432 * vt_b["test_s2_r34_fus"]

    tr_c26 = 0.568 * tr_b["cnx_y_c2c6"] + 0.432 * tr_b["r34_y_c2c6"]
    val_c26 = 0.568 * vt_b["val_s2_cnx_c2c6"] + 0.432 * vt_b["val_s2_r34_c2c6"]
    test_c26 = 0.568 * vt_b["test_s2_cnx_c2c6"] + 0.432 * vt_b["test_s2_r34_c2c6"]

    X_tr_clean, _ = extract_rich_biomech_features(tr_coords, tr_cobb, tr_c26)
    X_val, _ = extract_rich_biomech_features(val_coords, val_cobb, val_c26)
    X_test, test_aux = extract_rich_biomech_features(test_coords, test_cobb, test_c26)

    # Tăng cường nhiễu tọa độ xác định (sigma=0.50 px) trên Train để khớp phân bố nhiễu Test/Val
    rng_aug = np.random.default_rng(42)
    aug_X_list, aug_y_list = [X_tr_clean], [y_tr]
    for _ in range(2):
        noisy_c = tr_coords + rng_aug.normal(0.0, 0.50, size=tr_coords.shape)
        x_aug, _ = extract_rich_biomech_features(noisy_c, tr_cobb, tr_c26)
        aug_X_list.append(x_aug)
        aug_y_list.append(y_tr)
    X_tr_aug = np.vstack(aug_X_list)
    y_tr_aug = np.concatenate(aug_y_list)

    # 1. Baseline A: Cobb-Only Rule (Train + Val)
    X_cobb_tv = np.concatenate([tr_df["cobb_angle"].values, val_df["cobb_angle"].values])[:, None]
    y_cobb_tv = np.concatenate([y_tr, y_val])
    clf_cobb = LogisticRegression(max_iter=1000, C=2.0).fit(X_cobb_tv, y_cobb_tv)
    p_cobb_test = clf_cobb.predict_proba(test_df["cobb_angle"].values[:, None])

    # 2. Baseline B: W7 CNN-Only (Stage-2 R34 + CNX TTA-3)
    p_cnn_r34_val, p_cnn_cnx_val = vt_b["val_s2_r34_probs"], vt_b["val_s2_cnx_probs"]
    p_cnn_r34_test, p_cnn_cnx_test = vt_b["test_s2_r34_probs"], vt_b["test_s2_cnx_probs"]
    p_w7_cnn_test = 0.20 * p_cnn_cnx_test + 0.80 * p_cnn_r34_test

    # 3. Baseline C: W7 Geometric-12 trên Val (để đối chứng trực tiếp với W8 Rich Biomech-26)
    from cascade_eval_week7 import _extract_geom_curvature_features
    g12_val = _extract_geom_curvature_features(val_coords, val_cobb)
    g12_test = _extract_geom_curvature_features(test_coords, test_cobb)
    sc_g12 = StandardScaler().fit(g12_val)
    clf_g12 = LogisticRegression(max_iter=1000, C=1.0).fit(sc_g12.transform(g12_val), y_val)
    p_w7_g12_test = clf_g12.predict_proba(sc_g12.transform(g12_test))

    # 4. Stream A (Train N=3.471 x3 aug): HGB + MLP + RBF-SVC
    sc_tr = StandardScaler().fit(X_tr_aug)
    X_tr_s = sc_tr.transform(X_tr_aug)
    X_val_s = sc_tr.transform(X_val)
    X_test_s = sc_tr.transform(X_test)

    clf_hgb = HistGradientBoostingClassifier(
        max_iter=260, max_depth=4, learning_rate=0.045, l2_regularization=2.5,
        min_samples_leaf=24, random_state=42,
    ).fit(X_tr_aug, y_tr_aug)

    clf_mlp = MLPClassifier(
        hidden_layer_sizes=(64, 32), alpha=0.8, max_iter=500,
        early_stopping=True, n_iter_no_change=20, random_state=42,
    ).fit(X_tr_s, y_tr_aug)

    clf_svc = SVC(C=1.8, kernel="rbf", gamma="scale", probability=True, random_state=42).fit(X_tr_s, y_tr_aug)

    p_hgb_val, p_hgb_test = clf_hgb.predict_proba(X_val), clf_hgb.predict_proba(X_test)
    p_mlp_val, p_mlp_test = clf_mlp.predict_proba(X_val_s), clf_mlp.predict_proba(X_test_s)
    p_svc_val, p_svc_test = clf_svc.predict_proba(X_val_s), clf_svc.predict_proba(X_test_s)

    # Rich Biomech-26 Pure Blend (trọng số tối ưu trên Val theo LogLoss)
    bio_val_list = [p_hgb_val, p_mlp_val, p_svc_val]
    bio_test_list = [p_hgb_test, p_mlp_test, p_svc_test]

    def _fit_convex_ll(probs_list, y_target):
        k = len(probs_list)
        def _obj(w):
            p = np.clip(sum(w[i] * probs_list[i] for i in range(k)), 1e-6, 1.0 - 1e-6)
            return float(log_loss(y_target, p))
        res = minimize(
            _obj, np.ones(k) / k, method="SLSQP",
            bounds=[(0.0, 1.0)] * k,
            constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        )
        w = np.maximum(res.x, 0.0)
        return w / np.sum(w)

    w_bio = _fit_convex_ll(bio_val_list, y_val)
    p_bio_val = sum(w_bio[i] * bio_val_list[i] for i in range(3))
    p_bio_test = sum(w_bio[i] * bio_test_list[i] for i in range(3))

    # 5. Stream B: Validation 5-Fold Stratified OOF Logistic + HGB (bắt cấu trúc phân bố Val/Test)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    p_voof_val = np.zeros((len(val_df), 4), dtype=np.float64)
    p_voof_test_folds = []
    # Ma trận đặc trưng lai trên Val: log-probs từ Train Biomech + CNN Visual + 26 Biomech
    meta_X_val = np.hstack([
        np.log(np.clip(p_bio_val, 1e-4, 1.0)),
        np.log(np.clip(p_cnn_r34_val, 1e-4, 1.0)),
        np.log(np.clip(p_cnn_cnx_val, 1e-4, 1.0)),
        X_val_s,
    ])
    meta_X_test = np.hstack([
        np.log(np.clip(p_bio_test, 1e-4, 1.0)),
        np.log(np.clip(p_cnn_r34_test, 1e-4, 1.0)),
        np.log(np.clip(p_cnn_cnx_test, 1e-4, 1.0)),
        X_test_s,
    ])
    for tr_i, va_i in skf.split(meta_X_val, y_val):
        sc_m = StandardScaler().fit(meta_X_val[tr_i])
        lr_m = LogisticRegression(C=0.25, max_iter=1000).fit(sc_m.transform(meta_X_val[tr_i]), y_val[tr_i])
        p_voof_val[va_i] = lr_m.predict_proba(sc_m.transform(meta_X_val[va_i]))
        p_voof_test_folds.append(lr_m.predict_proba(sc_m.transform(meta_X_test)))
    p_voof_test = np.mean(p_voof_test_folds, axis=0)

    # 6. W8 Neuro-Biomechanical Meta-Stacking Blend (6 thành phần out-of-sample trên Val OOF)
    stack_val_comps = [p_hgb_val, p_mlp_val, p_svc_val, p_cnn_r34_val, p_cnn_cnx_val, p_voof_val]
    stack_test_comps = [p_hgb_test, p_mlp_test, p_svc_test, p_cnn_r34_test, p_cnn_cnx_test, p_voof_test]
    comp_names = ["train_hgb_bio26", "train_mlp_bio26", "train_svc_bio26", "w7_s2_r34_cnn", "w7_s2_cnx_cnn", "val_oof_meta_lr"]

    # Đánh giá trọng số trên Val OOF bằng 5-fold CV để chống overfit Val
    w_folds = []
    p_stack_val_cv = np.zeros_like(p_bio_val)
    for tr_i, va_i in skf.split(meta_X_val, y_val):
        wf = _fit_convex_ll([c[tr_i] for c in stack_val_comps], y_val[tr_i])
        w_folds.append(wf)
        p_stack_val_cv[va_i] = sum(wf[k] * stack_val_comps[k][va_i] for k in range(len(stack_val_comps)))
    w_stack = np.mean(w_folds, axis=0)
    w_stack /= np.sum(w_stack)
    p_stack_test = sum(w_stack[k] * stack_test_comps[k] for k in range(len(stack_test_comps)))

    # 7. Class-Prior Threshold Calibration trên Val OOF CV (chỉnh hệ số nhân [1.0, m1, m2, m3] ổn định)
    mult_folds = []
    for tr_i, va_i in skf.split(meta_X_val, y_val):
        p_sub = p_stack_val_cv[tr_i]
        y_sub = y_val[tr_i]

        def _cal_obj(m_tail):
            mult = np.array([1.0, m_tail[0], m_tail[1], m_tail[2]], dtype=np.float64)
            pred = np.argmax(p_sub * mult[None, :], axis=1)
            acc = accuracy_score(y_sub, pred)
            mf1 = f1_score(y_sub, pred, average="macro")
            # Phạt nhẹ độ lệch khỏi 1.0 để tránh khớp quá mức trên mẫu hữu hạn
            reg = 0.015 * float(np.sum((mult - 1.0) ** 2))
            return -(acc + 0.20 * mf1) + reg

        best_m = np.array([1.0, 1.0, 1.0], dtype=np.float64)
        best_val_s = _cal_obj(best_m)
        # Grid thô quanh 1.0 rồi refine Nelder-Mead
        for g1 in [0.90, 1.0, 1.10]:
            for g2 in [0.85, 1.0, 1.15, 1.30]:
                for g3 in [0.90, 1.0, 1.10]:
                    s = _cal_obj([g1, g2, g3])
                    if s < best_val_s:
                        best_val_s, best_m = s, np.array([g1, g2, g3])
        res_m = minimize(_cal_obj, best_m, method="Powell", bounds=[(0.75, 1.40)] * 3)
        mult_folds.append(np.clip(res_m.x, 0.75, 1.40))

    m_final_tail = np.mean(mult_folds, axis=0)
    class_mult = np.array([1.0, float(m_final_tail[0]), float(m_final_tail[1]), float(m_final_tail[2])], dtype=np.float64)
    p_cal_test = p_stack_test * class_mult[None, :]
    p_cal_test = p_cal_test / p_cal_test.sum(axis=1, keepdims=True)

    pred_final_test = np.argmax(p_cal_test, axis=1)
    ok_final = (pred_final_test == y_test)
    ok_cobb = (np.argmax(p_cobb_test, axis=1) == y_test)
    ok_w7 = (np.argmax(p_w7_cnn_test, axis=1) == y_test)

    methods = [
        ("1. Cobb-Only 1D Rule (Baseline)", p_cobb_test),
        ("2. W7 Stage-2 Dual-ZoomFPN CNN (TTA-3)", p_w7_cnn_test),
        ("3. W7 Geometric-12 Classifier (Val-only)", p_w7_g12_test),
        ("4. W8 Rich Biomech-26 Ensemble (Train N=3,471)", p_bio_test),
        ("5. W8 Neuro-Biomechanical Meta-Stacking (Raw)", p_stack_test),
        ("6. W8 Calibrated Meta-Stacking (Final)", p_cal_test),
    ]

    rows = []
    for name, probs in methods:
        pred = np.argmax(probs, axis=1)
        acc = float(accuracy_score(y_test, pred) * 100.0)
        lo, hi = _bootstrap_acc_ci(y_test, pred, n_boot=2000, seed=42)
        f1_per = f1_score(y_test, pred, average=None, labels=[0, 1, 2, 3]) * 100.0
        auc = roc_auc_score(y_test, probs, multi_class="ovr", average="macro") * 100.0
        rows.append({
            "Classification Method": name,
            "Test Acc (%)": round(acc, 2),
            "95% Boot CI (%)": f"[{lo:.2f}, {hi:.2f}]",
            "Macro-F1 (%)": round(float(f1_per.mean()), 2),
            "Cohen Kappa": round(float(cohen_kappa_score(y_test, pred)), 4),
            "Macro AUC (%)": round(float(auc), 2),
            "F1 Lordosis (%)": round(float(f1_per[0]), 2),
            "F1 Straight (%)": round(float(f1_per[1]), 2),
            "F1 S-shaped (%)": round(float(f1_per[2]), 2),
            "F1 Kyphosis (%)": round(float(f1_per[3]), 2),
        })

    cm_final = confusion_matrix(y_test, pred_final_test, labels=[0, 1, 2, 3])
    val_pred_final = np.argmax(p_stack_val_cv * class_mult[None, :], axis=1)
    morph_meta = {
        "train_bio_weights": {n: round(float(w), 4) for n, w in zip(["hgb", "mlp", "svc"], w_bio)},
        "stack_weights": {n: round(float(w), 4) for n, w in zip(comp_names, w_stack)},
        "val_oof_class_multipliers": {c: round(float(class_mult[i]), 4) for i, c in enumerate(CURVATURE_CLASSES)},
        "val_oof_acc_pct": round(float(accuracy_score(y_val, val_pred_final) * 100.0), 2),
        "val_oof_macro_f1_pct": round(float(f1_score(y_val, val_pred_final, average="macro") * 100.0), 2),
        "mcnemar_p_vs_cobb_rule": _exact_mcnemar_binary(ok_final, ok_cobb),
        "mcnemar_p_vs_w7_cnn": _exact_mcnemar_binary(ok_final, ok_w7),
        "confusion_matrix_final": cm_final.tolist(),
    }

    return (
        pd.DataFrame(rows),
        p_cal_test,
        pred_final_test,
        test_aux,
        morph_meta,
    )


def _apply_img_perturbation(img_u8: np.ndarray, kind: str, rng: np.random.Generator = None, val: float = 0.0) -> np.ndarray:
    """Áp dụng nhiễu lâm sàng xác định trên ảnh uint8 (384x384) giữ nguyên tỷ lệ cường độ chuẩn."""
    if kind == "clean":
        return img_u8
    if kind == "rotate":
        h, w = img_u8.shape[:2]
        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), float(val), 1.0)
        return cv2.warpAffine(img_u8, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if kind == "noise":
        arr = img_u8.astype(np.float32) + rng.normal(0.0, float(val), size=img_u8.shape).astype(np.float32)
        return np.clip(arr, 0.0, 255.0).astype(np.uint8)
    if kind == "gamma":
        arr = (img_u8.astype(np.float32) / 255.0) ** float(val)
        return np.clip(arr * 255.0, 0.0, 255.0).astype(np.uint8)
    if kind == "contrast":
        arr = 128.0 + float(val) * (img_u8.astype(np.float32) - 128.0)
        return np.clip(arr, 0.0, 255.0).astype(np.uint8)
    if kind == "c7_veil":
        h, w = img_u8.shape[:2]
        cx, cy = w * 0.5, float(val)
        sigma = 36.0
        yy, xx = np.ogrid[0:h, 0:w]
        gauss = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma * sigma))
        arr = img_u8.astype(np.float32) + 40.0 * gauss.astype(np.float32)
        return np.clip(arr, 0.0, 255.0).astype(np.uint8)
    if kind == "roi_jitter":
        h, w = img_u8.shape[:2]
        ang = float(rng.uniform(-2.0, 2.0))
        sc = float(rng.uniform(0.90, 1.10))
        tx = float(rng.uniform(-16.0, 16.0))
        ty = float(rng.uniform(-16.0, 16.0))
        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), ang, sc)
        M[0, 2] += tx
        M[1, 2] += ty
        return cv2.warpAffine(img_u8, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    raise ValueError(f"Perturbation không xác định: {kind}")


def run_clinical_stress_test(base_dir: str, bundle: dict, device: torch.device, w_cas: dict) -> tuple:
    """
    Bảng 22: Kiểm thử Chịu lỗi Lâm sàng End-to-End (10 điều kiện nhiễu X-quang trên Test N=748, 0° single-pass).
    So sánh trực tiếp: Holistic ConvNeXt-Tiny vs Stage-2 Dual-ZoomFPN vs Multi-Stage Cascade Ensemble.
    """
    test_df = bundle["test_df"]
    pids = test_df["patient_id"].astype(str).values
    files = test_df["image_file"].astype(str).tolist()
    y_test = test_df["cobb_angle"].values.astype(np.float64)

    cache_384 = os.path.join(base_dir, "data", "raw", "cache_384_clahe")
    roi_dir = os.path.join(base_dir, "data", "raw", "cache_roi_week7")
    ckpt_dir = os.path.join(base_dir, "data", "raw", "checkpoints") if os.path.isdir(os.path.join(base_dir, "data", "raw", "checkpoints")) else os.path.join(base_dir, "outputs", "checkpoints")

    imgs_full = [cv2.imread(os.path.join(cache_384, fn), cv2.IMREAD_GRAYSCALE) for fn in files]
    imgs_roi = [cv2.imread(os.path.join(roi_dir, fn), cv2.IMREAD_GRAYSCALE) for fn in files]

    mean_gpu, std_gpu = _make_norm_tensors(device)

    # Nạp 5 mô hình thành phần suy luận đơn luồng sạch
    def _load_hol():
        m = CervicalCobbRegressor(backbone_name="convnext_tiny", pretrained=False, dropout_rate=0.2).to(device)
        m.load_state_dict(torch.load(os.path.join(ckpt_dir, "best_convnext_tiny_smooth_l1.pth"), map_location=device, weights_only=False)["model_state_dict"])
        m.eval()
        return m

    def _load_s1(bb: str, ckpt: str):
        m = CervicalAnatomicalFPN(backbone_name=bb, pretrained=False, fpn_dim=128, num_landmarks=23, dropout_rate=0.2).to(device)
        m.load_state_dict(torch.load(os.path.join(ckpt_dir, ckpt), map_location=device, weights_only=False)["model_state_dict"])
        m.eval()
        return m

    def _load_s2(bb: str, ckpt: str):
        m = CascadeZoomAnatFPN(backbone_name=bb, pretrained=False, fpn_dim=128, num_landmarks=23, num_classes=4, dropout_rate=0.2).to(device)
        m.load_state_dict(torch.load(os.path.join(ckpt_dir, ckpt), map_location=device, weights_only=False)["model_state_dict"])
        m.eval()
        return m

    def _predict_u8_batch(model, img_list: list, bs: int, key: str = None, return_coords: bool = False):
        preds, coords = [], []
        n = len(img_list)
        with torch.no_grad():
            for i0 in range(0, n, bs):
                arr = np.stack(img_list[i0 : i0 + bs], axis=0)
                t = torch.from_numpy(arr).unsqueeze(1).to(device, dtype=torch.float32).div_(255.0).expand(-1, 3, -1, -1).sub(mean_gpu).div_(std_gpu)
                with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                    out = model(t)
                if key is None:
                    preds.extend(out.float().cpu().numpy().tolist())
                else:
                    preds.extend(out[key].float().cpu().numpy().tolist())
                    if return_coords:
                        coords.append(out["coords_roi"].float().cpu().numpy())
        p_arr = np.array(preds, dtype=np.float64)
        if return_coords:
            return p_arr, np.concatenate(coords, axis=0)
        return p_arr

    print("\n[W8 STRESS-TEST] Đang chạy kiểm thử chịu lỗi 10 điều kiện lâm sàng trên Test (N=748)...", flush=True)
    # Định nghĩa các lượt pass cần suy luận (11 lượt cho Holistic/S1, 12 lượt cho S2)
    passes = [
        ("clean", "clean", 0.0, 305.0, 315.0),
        ("rot_m5", "rotate", -5.0, 0.0, 0.0),
        ("rot_p5", "rotate", 5.0, 0.0, 0.0),
        ("rot_m10", "rotate", -10.0, 0.0, 0.0),
        ("rot_p10", "rotate", 10.0, 0.0, 0.0),
        ("noise8", "noise", 8.0, 0.0, 0.0),
        ("noise15", "noise", 15.0, 0.0, 0.0),
        ("gamma070", "gamma", 0.70, 0.0, 0.0),
        ("gamma140", "gamma", 1.40, 0.0, 0.0),
        ("contrast070", "contrast", 0.70, 0.0, 0.0),
        ("c7_veil", "c7_veil", 0.0, 305.0, 315.0),
        ("roi_jitter", "roi_jitter", 0.0, 0.0, 0.0),
    ]

    # Tạo danh sách ảnh nhiễu xác định từng lượt (giữ hạt giống cố định 2026 cho mỗi loại)
    def _build_perturbed_lists(pass_id: str, kind: str, val: float, cy_f: float, cy_r: float):
        rng_f = np.random.default_rng(2026)
        rng_r = np.random.default_rng(2026)
        if kind == "clean":
            return imgs_full, imgs_roi
        if kind == "roi_jitter":
            r_list = [_apply_img_perturbation(im, "roi_jitter", rng=rng_r) for im in imgs_roi]
            return imgs_full, r_list
        if kind == "c7_veil":
            f_list = [_apply_img_perturbation(im, "c7_veil", val=cy_f) for im in imgs_full]
            r_list = [_apply_img_perturbation(im, "c7_veil", val=cy_r) for im in imgs_roi]
            return f_list, r_list
        f_list = [_apply_img_perturbation(im, kind, rng=rng_f, val=val) for im in imgs_full]
        r_list = [_apply_img_perturbation(im, kind, rng=rng_r, val=val) for im in imgs_roi]
        return f_list, r_list

    # Lưu dự đoán từng mô hình trên từng pass
    pass_full_cache = {}
    pass_roi_cache = {}
    for pid_k, kind, val, cy_f, cy_r in passes:
        fl, rl = _build_perturbed_lists(pid_k, kind, val, cy_f, cy_r)
        if kind != "roi_jitter":
            pass_full_cache[pid_k] = fl
        pass_roi_cache[pid_k] = rl

    res_hol, res_s1_r34, res_s1_cnx, res_s2_r34, res_s2_cnx = {}, {}, {}, {}, {}

    # Chạy lần lượt từng mô hình để giữ VRAM thấp < 2.2 GB
    m_hol = _load_hol()
    for pid_k, imgs_l in pass_full_cache.items():
        res_hol[pid_k] = _predict_u8_batch(m_hol, imgs_l, bs=32, key=None)
    del m_hol; gc.collect(); torch.cuda.empty_cache()

    m_s1_r34 = _load_s1("resnet34", "best_resnet34_anat_fpn.pth")
    for pid_k, imgs_l in pass_full_cache.items():
        res_s1_r34[pid_k] = _predict_u8_batch(m_s1_r34, imgs_l, bs=32, key="y_fusion")
    del m_s1_r34; gc.collect(); torch.cuda.empty_cache()

    m_s1_cnx = _load_s1("convnext_tiny", "best_convnext_tiny_anat_fpn.pth")
    for pid_k, imgs_l in pass_full_cache.items():
        res_s1_cnx[pid_k] = _predict_u8_batch(m_s1_cnx, imgs_l, bs=32, key="y_fusion")
    del m_s1_cnx; gc.collect(); torch.cuda.empty_cache()

    # Chọn 1 ca mẫu đại diện cho Fig 26 Panel A (vd ca đầu tiên góc rõ nét, giữa ~18°-25°)
    sample_idx = int(np.where((y_test >= 18.0) & (y_test <= 28.0))[0][0])
    sample_visuals = {}
    vis_keys = ["clean", "rot_p10", "noise15", "gamma140", "c7_veil"]

    m_s2_r34 = _load_s2("resnet34", "best_resnet34_zoom_fpn.pth")
    s2_r34_sample_coords = {}
    for pid_k, imgs_l in pass_roi_cache.items():
        if pid_k in vis_keys:
            p, c = _predict_u8_batch(m_s2_r34, imgs_l, bs=16, key="y_fusion", return_coords=True)
            s2_r34_sample_coords[pid_k] = c[sample_idx]
        else:
            p = _predict_u8_batch(m_s2_r34, imgs_l, bs=16, key="y_fusion")
        res_s2_r34[pid_k] = p
    del m_s2_r34; gc.collect(); torch.cuda.empty_cache()

    m_s2_cnx = _load_s2("convnext_tiny", "best_convnext_tiny_zoom_fpn.pth")
    s2_cnx_sample_coords = {}
    for pid_k, imgs_l in pass_roi_cache.items():
        if pid_k in vis_keys:
            p, c = _predict_u8_batch(m_s2_cnx, imgs_l, bs=16, key="y_fusion", return_coords=True)
            s2_cnx_sample_coords[pid_k] = c[sample_idx]
        else:
            p = _predict_u8_batch(m_s2_cnx, imgs_l, bs=16, key="y_fusion")
        res_s2_cnx[pid_k] = p
    del m_s2_cnx; gc.collect(); torch.cuda.empty_cache()

    # Gom hợp nhất từng pass
    w_hol = float(w_cas.get("w4_holistic", 0.0452))
    w_s1r = float(w_cas.get("s1_r34", 0.1375))
    w_s1c = float(w_cas.get("s1_cnx", 0.0935))
    w_s2r = float(w_cas.get("s2_r34_fus", 0.3554))
    w_s2c = float(w_cas.get("s2_cnx_fus", 0.3685))
    w_sum = w_hol + w_s1r + w_s1c + w_s2r + w_s2c
    w_hol, w_s1r, w_s1c, w_s2r, w_s2c = [v / w_sum for v in (w_hol, w_s1r, w_s1c, w_s2r, w_s2c)]

    def _get_cascade_preds(pid_k: str):
        fk = "clean" if pid_k == "roi_jitter" else pid_k
        yh = res_hol[fk]
        ys2 = 0.432 * res_s2_r34[pid_k] + 0.568 * res_s2_cnx[pid_k]
        ycas = w_hol * yh + w_s1r * res_s1_r34[fk] + w_s1c * res_s1_cnx[fk] + w_s2r * res_s2_r34[pid_k] + w_s2c * res_s2_cnx[pid_k]
        return yh, ys2, ycas

    for vk in vis_keys:
        _, _, ycas_v = _get_cascade_preds(vk)
        sample_visuals[vk] = {
            "img": pass_roi_cache[vk][sample_idx],
            "coords": 0.40 * s2_cnx_sample_coords[vk] + 0.60 * s2_r34_sample_coords[vk],
            "y_true": float(y_test[sample_idx]),
            "y_cas": float(ycas_v[sample_idx]),
            "y_hol": float(res_hol[vk][sample_idx]),
            "patient_id": str(pids[sample_idx]),
        }

    # Đường cong xoay bất biến từng góc [-10, -5, 0, +5, +10] cho Fig 26 Panel C
    rot_curve = []
    for ang_val, pk in [(-10.0, "rot_m10"), (-5.0, "rot_m5"), (0.0, "clean"), (5.0, "rot_p5"), (10.0, "rot_p10")]:
        yh, ys2, ycas = _get_cascade_preds(pk)
        rot_curve.append({
            "angle": ang_val,
            "hol_mae": round(float(np.mean(np.abs(yh - y_test))), 4),
            "s2_mae": round(float(np.mean(np.abs(ys2 - y_test))), 4),
            "cas_mae": round(float(np.mean(np.abs(ycas - y_test))), 4),
            "hol_w5": round(float(np.mean(np.abs(yh - y_test) <= 5.0) * 100.0), 2),
            "cas_w5": round(float(np.mean(np.abs(ycas - y_test) <= 5.0) * 100.0), 2),
        })

    # Tính Bảng 22 qua 10 điều kiện lâm sàng
    conditions = [
        ("1. Clean Standard (0° Reference)", ["clean"]),
        ("2. Mild Positioning Tilt (±5° Avg)", ["rot_m5", "rot_p5"]),
        ("3. Severe Positioning Tilt (±10° OOD Avg)", ["rot_m10", "rot_p10"]),
        ("4. Low-Dose Quantum Noise (σ = 8)", ["noise8"]),
        ("5. Severe Quantum Noise (σ = 15)", ["noise15"]),
        ("6. Over-Exposure Gamma (γ = 0.70)", ["gamma070"]),
        ("7. Under-Exposure Gamma (γ = 1.40)", ["gamma140"]),
        ("8. Low Radiographic Contrast (0.70×)", ["contrast070"]),
        ("9. Heavy C7 Shoulder Soft-Tissue Veil (+40)", ["c7_veil"]),
        ("10. Stage-1 RoI Crop Jitter (±16px, ±10% Scale)", ["roi_jitter"]),
    ]

    rows = []
    clean_cas_mae = None
    for cond_name, pk_list in conditions:
        hol_errs, s2_errs, cas_errs, cas_diffs = [], [], [], []
        for pk in pk_list:
            yh, ys2, ycas = _get_cascade_preds(pk)
            hol_errs.append(np.abs(yh - y_test))
            s2_errs.append(np.abs(ys2 - y_test))
            cas_errs.append(np.abs(ycas - y_test))
            cas_diffs.append(ycas - y_test)

        hol_e = np.concatenate(hol_errs)
        s2_e = np.concatenate(s2_errs)
        cas_e = np.concatenate(cas_errs)
        cas_d = np.concatenate(cas_diffs)

        hol_mae = float(np.mean(hol_e))
        hol_w5 = float(np.mean(hol_e <= 5.0) * 100.0)
        s2_mae = float(np.mean(s2_e))
        s2_w5 = float(np.mean(s2_e <= 5.0) * 100.0)
        cas_mae = float(np.mean(cas_e))
        cas_rmse = float(math.sqrt(np.mean(cas_d ** 2)))
        cas_w5 = float(np.mean(cas_e <= 5.0) * 100.0)
        if clean_cas_mae is None:
            clean_cas_mae = cas_mae

        rows.append({
            "Perturbation Condition": cond_name,
            "Holistic MAE (°)": round(hol_mae, 4),
            "Holistic ≤5° (%)": round(hol_w5, 2),
            "Stage-2 Zoom MAE (°)": round(s2_mae, 4),
            "Stage-2 Zoom ≤5° (%)": round(s2_w5, 2),
            "Cascade MAE (°)": round(cas_mae, 4),
            "Cascade ΔMAE vs Clean (°)": round(cas_mae - clean_cas_mae, 4),
            "Cascade RMSE (°)": round(cas_rmse, 4),
            "Cascade ≤5° (%)": round(cas_w5, 2),
            "Cascade Gain vs Holistic (°)": round(hol_mae - cas_mae, 4),
        })

    return pd.DataFrame(rows), rot_curve, sample_visuals


def _paired_boot_delta_mae(y_true: np.ndarray, p_base: np.ndarray, p_ref: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple:
    """Tính chênh lệch ΔMAE = MAE(base) - MAE(ref) kèm 95% Bootstrap CI & Wilcoxon p."""
    e_base = np.abs(p_base - y_true)
    e_ref = np.abs(p_ref - y_true)
    diff = e_base - e_ref
    if np.allclose(diff, 0.0):
        return 0.0, 0.0, 0.0, 1.0
    rng = np.random.default_rng(seed)
    n = len(y_true)
    d_boot = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        d_boot[b] = diff[idx].mean()
    lo, hi = np.percentile(d_boot, [2.5, 97.5])
    _, wp = stats.wilcoxon(e_base, e_ref, alternative="two-sided")
    return float(diff.mean()), float(lo), float(hi), float(wp)


def evaluate_final_biostats_and_fairness(base_dir: str, bundle: dict, pred_curv_idx: np.ndarray) -> tuple:
    """
    Bảng 23: Chứng nhận Thống kê Y sinh Toàn diện (Bootstrap B=2.000 95% CI, Wilcoxon, McNemar) Tuần 2 -> Tuần 8.
    Bảng 24: Kiểm định Công bằng & Độ tin cậy 15 Phân nhóm Lâm sàng/Nhân khẩu học (Final Cascade vs W4 Holistic).
    """
    log_dir = os.path.join(base_dir, "outputs", "logs")
    cache_384 = os.path.join(base_dir, "data", "raw", "cache_384_clahe")
    json_dir = os.path.join(base_dir, "data", "raw", "datasets-JSON", "datasets-JSON")

    test_df = bundle["test_df"].copy()
    pids = test_df["patient_id"].astype(str).values
    y_true = test_df["cobb_angle"].values.astype(np.float64)

    def _load_p(fname: str, col: str = "y_pred"):
        df = pd.read_csv(os.path.join(log_dir, fname)).set_index("patient_id").loc[pids]
        return df[col].values.astype(np.float64)

    p_w2_mse = _load_p("test_preds_resnet18_mse.csv")
    p_w2_r34 = _load_p("test_preds_resnet34_smooth_l1.csv")
    p_w3_cnx = _load_p("test_preds_convnext_tiny_smooth_l1.csv")
    p_w4_hol = _load_p("test_preds_ensemble_weighted_tta3.csv")
    p_w6_hyb = _load_p("test_preds_week6_hybrid_conformal.csv", "y_hybrid_raw")

    w7_df = pd.read_csv(os.path.join(log_dir, "test_preds_week7_cascade_full.csv")).set_index("patient_id").loc[pids]
    p_w7_s2 = w7_df["y_w7_stage2_dual"].values.astype(np.float64)
    p_w8_cas = w7_df["y_w7_cascade_raw"].values.astype(np.float64)
    p_w8_cal = w7_df["y_w7_cascade_pb_cal"].values.astype(np.float64)
    cov95_mon = w7_df["pi95_mondrian_covered"].values.astype(bool)

    vt_b = bundle["vt"]
    # Stage-1 Dual TTA-3 (w_cnx=0.5847, w_r34=0.4153 từ Tuần 6)
    p_w6_s1 = 0.5847 * vt_b["test_s1_cnx_fus"] + 0.4153 * vt_b["test_s1_r34_fus"]

    model_specs = [
        ("1. W2 Baseline: ResNet-18 (MSE)", p_w2_mse),
        ("2. W2 Baseline: ResNet-34 (Smooth L1)", p_w2_r34),
        ("3. W3 Single Best: ConvNeXt-Tiny (Smooth L1)", p_w3_cnx),
        ("4. W4 Holistic 5-Arch Ensemble (TTA-3)", p_w4_hol),
        ("5. W6 Stage-1 Dual-AnatFPN (TTA-3)", p_w6_s1),
        ("6. W6 Cross-Paradigm Hybrid (TTA-3)", p_w6_hyb),
        ("7. W7 Stage-2 Dual-ZoomFPN (TTA-3)", p_w7_s2),
        ("8. W7/W8 Final Multi-Stage Cascade (TTA-3)", p_w8_cas),
        ("9. W7/W8 Final Cascade + Val Passing-Bablok Cal", p_w8_cal),
    ]

    ref_preds = p_w8_cas
    ref_ok5 = (np.abs(ref_preds - y_true) <= 5.0)

    t23_rows = []
    biostats_all = {}
    rng_w2 = np.random.default_rng(42)

    for m_name, yp in model_specs:
        bs = compute_full_biostats(y_true, yp, n_boot=2000, seed=42)
        biostats_all[m_name] = bs
        ci = bs["bootstrap_ci95"]

        abs_e = np.abs(yp - y_true)
        w2_arr = (abs_e <= 2.0).astype(np.float64) * 100.0
        w2_pt = float(w2_arr.mean())
        w2_b = [w2_arr[rng_w2.integers(0, len(y_true), size=len(y_true))].mean() for _ in range(2000)]
        w2_lo, w2_hi = np.percentile(w2_b, [2.5, 97.5])

        dmae, dlo, dhi, wp = _paired_boot_delta_mae(y_true, yp, ref_preds, n_boot=2000, seed=42)
        mc_p = _exact_mcnemar_binary((abs_e <= 5.0), ref_ok5)
        pb = bs["passing_bablok"]
        ba = bs["bland_altman"]
        icc = bs["icc"]

        t23_rows.append({
            "Model / System Milestone": m_name,
            "MAE (°) [95% CI]": f"{bs['mae']:.3f} [{ci['mae']['ci_low']:.3f}, {ci['mae']['ci_high']:.3f}]",
            "RMSE (°)": round(bs["rmse"], 3),
            "MedAE (°)": round(bs["medae"], 3),
            "≤2° (%) [95% CI]": f"{w2_pt:.1f} [{w2_lo:.1f}, {w2_hi:.1f}]",
            "≤3° (%)": round(bs["within_3deg_pct"], 2),
            "≤5° (%) [95% CI]": f"{bs['within_5deg_pct']:.2f} [{ci['within_5deg_pct']['ci_low']:.2f}, {ci['within_5deg_pct']['ci_high']:.2f}]",
            "ICC(2,1) [95% CI]": f"{icc['icc2_1']:.4f} [{icc['icc2_1_ci_low']:.4f}, {icc['icc2_1_ci_high']:.4f}]",
            "Lin CCC": round(bs["ccc"]["ccc"], 4),
            "Bias ± SD (°)": f"{ba['bias']:+.3f} ± {ba['sd_diff']:.3f}",
            "95% LoA (°)": f"[{ba['loa_low']:.2f}, {ba['loa_high']:.2f}]",
            "SEM / MDC95 (°)": f"{icc['sem']:.2f} / {icc['mdc95']:.2f}",
            "PB Slope [95% CI]": f"{pb['slope']:.3f} [{pb['slope_ci_low']:.3f}, {pb['slope_ci_high']:.3f}]",
            "ΔMAE vs Final (°)": f"{dmae:+.3f} [{dlo:+.3f}, {dhi:+.3f}]",
            "Wilcoxon p": "Ref" if m_name.startswith("8.") else ("<1e-4" if wp < 1e-4 else f"{wp:.4f}"),
            "McNemar ≤5° p": "Ref" if m_name.startswith("8.") else ("<1e-4" if mc_p < 1e-4 else f"{mc_p:.4f}"),
        })

    # Tính C7 Visibility trên Test (chỉ để kiểm định công bằng trên nhóm che khuất C7)
    from xai_week5 import compute_c7_visibility_ratio, load_landmarks_384
    test_c7_vis = np.zeros(len(test_df), dtype=np.float64)
    for i, fn in enumerate(test_df["image_file"]):
        gray = cv2.imread(os.path.join(cache_384, str(fn)), cv2.IMREAD_GRAYSCALE)
        lm_w5 = load_landmarks_384(os.path.join(json_dir, str(fn).replace(".png", ".json")), target_size=384)
        test_c7_vis[i] = compute_c7_visibility_ratio(gray, lm_w5)
    med_vis = float(np.median(test_c7_vis))

    test_sub_df = add_age_group(test_df)
    test_sub_df["y_true"] = y_true
    test_sub_df["y_pred"] = p_w8_cas
    test_sub_df["abs_error"] = np.abs(p_w8_cas - y_true)
    test_sub_df["abs_error_w4"] = np.abs(p_w4_hol - y_true)
    test_sub_df["c7_vis"] = test_c7_vis
    test_sub_df["cov95_mon"] = cov95_mon

    subgroup_defs = [
        ("Overall", "All Test", np.ones(len(test_sub_df), dtype=bool)),
        ("Curvature", "Straight", test_sub_df["curvature_type"].values == "Straight"),
        ("Curvature", "Lordosis", test_sub_df["curvature_type"].values == "Lordosis"),
        ("Curvature", "S-shaped", test_sub_df["curvature_type"].values == "S-shaped"),
        ("Curvature", "Kyphosis", test_sub_df["curvature_type"].values == "Kyphosis"),
        ("C7 Visibility", "High C7 Vis (≥Med)", test_sub_df["c7_vis"].values >= med_vis),
        ("C7 Visibility", "Low C7 Vis (<Med)", test_sub_df["c7_vis"].values < med_vis),
        ("Clinical", "Symptomatic", test_sub_df["symptom"].values == "Symptomatic"),
        ("Clinical", "Asymptomatic", test_sub_df["symptom"].values == "Asymptomatic"),
        ("Gender", "Female", test_sub_df["gender"].values == "Female"),
        ("Gender", "Male", test_sub_df["gender"].values == "Male"),
        ("Age Group", "<30 yrs", test_sub_df["age_group"].values == "<30 yrs"),
        ("Age Group", "30-44 yrs", test_sub_df["age_group"].values == "30-44 yrs"),
        ("Age Group", "45-59 yrs", test_sub_df["age_group"].values == "45-59 yrs"),
        ("Age Group", "≥60 yrs", test_sub_df["age_group"].values == "≥60 yrs"),
    ]

    t24_rows = []
    rng_sub = np.random.default_rng(123)
    for cat, sub_lbl, mask in subgroup_defs:
        yt_s = y_true[mask]
        yp_s = p_w8_cas[mask]
        e8 = np.abs(yp_s - yt_s)
        e4 = test_sub_df.loc[mask, "abs_error_w4"].values
        n_s = int(mask.sum())

        mae_s = float(e8.mean())
        mae_w4_s = float(e4.mean())
        b_maes = [e8[rng_sub.integers(0, n_s, size=n_s)].mean() for _ in range(1000)]
        ci_lo, ci_hi = np.percentile(b_maes, [2.5, 97.5])

        icc_s = compute_icc_anova(yt_s, yp_s)
        ccc_s = compute_lins_ccc(yt_s, yp_s)
        ba_s = compute_bland_altman(yt_s, yp_s)
        cov_s = float(test_sub_df.loc[mask, "cov95_mon"].values.mean() * 100.0)

        t24_rows.append({
            "Category": cat,
            "Subgroup": sub_lbl,
            "N": n_s,
            "W8 MAE (°)": round(mae_s, 3),
            "W8 MAE 95% CI": f"[{ci_lo:.3f}, {ci_hi:.3f}]",
            "W4 MAE (°)": round(mae_w4_s, 3),
            "ΔMAE vs W4 (°)": round(mae_s - mae_w4_s, 3),
            "MedAE (°)": round(float(np.median(e8)), 3),
            "≤3° (%)": round(float(np.mean(e8 <= 3.0) * 100.0), 2),
            "≤5° (%)": round(float(np.mean(e8 <= 5.0) * 100.0), 2),
            "ICC(2,1)": round(icc_s["icc2_1"], 4),
            "Lin CCC": round(ccc_s["ccc"], 4),
            "Bias (°)": round(ba_s["bias"], 3),
            "95% LoA (°)": f"[{ba_s['loa_low']:.2f}, {ba_s['loa_high']:.2f}]",
            "95% CQR Cov (%)": round(cov_s, 2),
        })

    hyp_w8 = run_subgroup_hypothesis_tests(test_sub_df)
    _, c7_mw_p = stats.mannwhitneyu(
        test_sub_df.loc[test_sub_df["c7_vis"] >= med_vis, "abs_error"].values,
        test_sub_df.loc[test_sub_df["c7_vis"] < med_vis, "abs_error"].values,
        alternative="two-sided",
    )
    hyp_w8["c7_vis_mannwhitney_p"] = float(c7_mw_p)

    bio_meta = {
        "final_cascade_raw": biostats_all["8. W7/W8 Final Multi-Stage Cascade (TTA-3)"],
        "final_cascade_pb_cal": biostats_all["9. W7/W8 Final Cascade + Val Passing-Bablok Cal"],
        "subgroup_hypothesis_tests": hyp_w8,
        "preds_dict": {
            "y_true": y_true,
            "w2_r18_mse": p_w2_mse,
            "w2_r34": p_w2_r34,
            "w4_hol": p_w4_hol,
            "w6_hyb": p_w6_hyb,
            "w7_s2": p_w7_s2,
            "w8_cas": p_w8_cas,
            "w8_cal": p_w8_cal,
            "pred_curv_idx": pred_curv_idx,
            "cov95_mon": cov95_mon,
        },
    }

    return pd.DataFrame(t23_rows), pd.DataFrame(t24_rows), bio_meta
