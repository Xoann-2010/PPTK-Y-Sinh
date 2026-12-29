"""
Module Dataset, Landmark Cache & Label Distribution Smoothing (LDS) cho Tuần 6:
- Chuẩn hóa thứ tự 23 điểm mốc giải phẫu đốt sống cổ C2-C7 từ datasets-JSON.
- Cache 23 tọa độ mốc đã ánh xạ sang hệ tọa độ 384x384 Letterbox vào `.npz`.
- Tính trọng số LDS (Label Distribution Smoothing) từ tập Train để giảm co đuôi phân bố.
- Data Augmentation trên ảnh xám uint8 đồng biến chính xác cả 23 điểm mốc và giữ toàn bộ
  mốc nằm trong khung [3.0, 381.0] (kèm mô phỏng bóng mờ mô mềm vùng vai quanh C7).
"""

import json
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import pandas as pd
import scipy.ndimage as ndimage
import torch
from torch.utils.data import Dataset

from dataset import apply_clahe_gray, letterbox_pad_and_resize


CANONICAL_23_LANDMARKS = [
    "C2 bottom left",   # 0
    "C2 bottom right",  # 1
    "C7 bottom left",   # 2
    "C7 bottom right",  # 3
    "C2 centroid",      # 4
    "C3 top left",      # 5
    "C3 top right",     # 6
    "C3 bottom left",   # 7
    "C3 bottom right",  # 8
    "C4 top left",      # 9
    "C4 top right",     # 10
    "C4 bottom left",   # 11
    "C4 bottom right",  # 12
    "C5 top left",      # 13
    "C5 top right",     # 14
    "C5 bottom left",   # 15
    "C5 bottom right",  # 16
    "C6 top left",      # 17
    "C6 top right",     # 18
    "C6 bottom left",   # 19
    "C6 bottom right",  # 20
    "C7 top left",      # 21
    "C7 top right",     # 22
]


def prepare_landmarks_cache(base_dir: str, img_size: int = 384) -> dict:
    """Lưu hoặc nạp cache 23 mốc giải phẫu (384x384 Letterbox) cho toàn bộ 4.962 ca CSXA."""
    cache_dir = os.path.join(base_dir, "data", f"cache_{img_size}_clahe")
    os.makedirs(cache_dir, exist_ok=True)
    npz_path = os.path.join(cache_dir, f"landmarks_23_{img_size}.npz")

    if os.path.exists(npz_path):
        data = np.load(npz_path, allow_pickle=False)
        pids = data["patient_ids"]
        coords = data["coords"]
        a2 = data["a2"]
        a7 = data["a7"]
        a6 = data["a6"]
        out = {}
        for i, pid in enumerate(pids):
            out[str(pid)] = {
                "coords": coords[i],
                "a2": float(a2[i]),
                "a7": float(a7[i]),
                "a6": float(a6[i]),
            }
        print(f"[LANDMARK CACHE] Đã nạp cache 23 mốc cho {len(out)} ca từ: {npz_path}", flush=True)
        return out

    t0 = time.time()
    full_csv = os.path.join(base_dir, "data", "processed", "full_dataset.csv")
    json_dir = os.path.join(base_dir, "data", "raw", "datasets-JSON", "datasets-JSON")
    df = pd.read_csv(full_csv)
    n = len(df)

    pids = np.empty(n, dtype="<U16")
    coords = np.zeros((n, len(CANONICAL_23_LANDMARKS), 2), dtype=np.float32)
    a2_arr = np.zeros(n, dtype=np.float32)
    a7_arr = np.zeros(n, dtype=np.float32)
    a6_arr = np.zeros(n, dtype=np.float32)

    for i, row in df.iterrows():
        pid = str(row["patient_id"])
        jpath = os.path.join(json_dir, str(row["image_file"]).replace(".png", ".json"))
        with open(jpath, "r", encoding="utf-8") as f:
            jd = json.load(f)

        h0 = int(jd["imageHeight"])
        w0 = int(jd["imageWidth"])
        scale = img_size / max(h0, w0)
        new_w = int(round(w0 * scale))
        new_h = int(round(h0 * scale))
        pad_x = (img_size - new_w) // 2
        pad_y = (img_size - new_h) // 2

        pts_map = {s["label"]: s["points"][0] for s in jd["shapes"]}
        arr = np.zeros((len(CANONICAL_23_LANDMARKS), 2), dtype=np.float32)
        for k, name in enumerate(CANONICAL_23_LANDMARKS):
            px, py = pts_map[name]
            arr[k, 0] = float(px * scale + pad_x)
            arr[k, 1] = float(py * scale + pad_y)

        pids[i] = pid
        coords[i] = arr
        a2_arr[i] = math.degrees(math.atan2(float(arr[1, 1] - arr[0, 1]), float(arr[1, 0] - arr[0, 0])))
        a7_arr[i] = math.degrees(math.atan2(float(arr[3, 1] - arr[2, 1]), float(arr[3, 0] - arr[2, 0])))
        a6_arr[i] = math.degrees(math.atan2(float(arr[20, 1] - arr[19, 1]), float(arr[20, 0] - arr[19, 0])))

    np.savez_compressed(npz_path, patient_ids=pids, coords=coords, a2=a2_arr, a7=a7_arr, a6=a6_arr)
    print(f"[LANDMARK CACHE] Đã tạo & lưu cache 23 mốc ({n} ca) trong {time.time() - t0:.2f}s -> {npz_path}", flush=True)

    out = {}
    for i, pid in enumerate(pids):
        out[str(pid)] = {
            "coords": coords[i],
            "a2": float(a2_arr[i]),
            "a7": float(a7_arr[i]),
            "a6": float(a6_arr[i]),
        }
    return out


def compute_lds_weights(
    train_cobb: np.ndarray,
    bin_width: float = 1.0,
    kernel_sigma: float = 3.0,
    alpha: float = 0.5,
    clip_bounds: tuple = (0.60, 3.50),
) -> dict:
    """
    Tính trọng số Label Distribution Smoothing (LDS, Yang et al., ICML 2021)
    chỉ trên tập Train để tăng cường gradient cho vùng đuôi Kyphosis và High-Lordosis.
    """
    y = np.asarray(train_cobb, dtype=np.float64)
    edges = np.arange(-46.0, 64.0, bin_width)
    hist, _ = np.histogram(y, bins=edges)

    sigma_bins = float(kernel_sigma) / float(bin_width)
    eff_density = ndimage.gaussian_filter1d(hist.astype(np.float64), sigma=sigma_bins, mode="nearest")
    eff_density = np.maximum(eff_density, 1e-6)

    bin_idx = np.clip(np.searchsorted(edges, y, side="right") - 1, 0, len(hist) - 1)
    raw_w = np.power(eff_density[bin_idx], -float(alpha))
    raw_w = raw_w / np.mean(raw_w)
    clipped_w = np.clip(raw_w, float(clip_bounds[0]), float(clip_bounds[1]))
    norm_w = clipped_w / np.mean(clipped_w)

    return {
        "weights": norm_w.astype(np.float32),
        "bin_edges": edges.tolist(),
        "min_w": round(float(norm_w.min()), 4),
        "max_w": round(float(norm_w.max()), 4),
        "mean_kyphosis_w": round(float(norm_w[y < -2.0].mean()), 4) if np.any(y < -2.0) else 1.0,
        "mean_tail_lordosis_w": round(float(norm_w[y > 25.0].mean()), 4) if np.any(y > 25.0) else 1.0,
        "mean_center_w": round(float(norm_w[(y >= 0.0) & (y <= 20.0)].mean()), 4),
    }


def _rand_u(low: float, high: float) -> float:
    return float(low + (high - low) * torch.rand(1).item())


def apply_landmark_safe_augmentation_gray(
    img_gray: np.ndarray,
    coords_384: np.ndarray,
) -> tuple:
    """
    Augmentation bảo toàn góc Cobb & đồng biến chính xác 23 tọa độ mốc trong [3.0, 381.0]:
    - Xoay ±6.0° và co giãn [0.94, 1.06].
    - Dịch chuyển giới hạn sao cho toàn bộ 23 mốc sau biến đổi nằm gọn trong [3.0, 381.0].
    - Biến thiên độ sáng/tương phản và mô phỏng bóng mờ mô mềm vùng vai (p=0.20) quanh C7.
    """
    h, w = img_gray.shape[:2]
    pts = coords_384.astype(np.float32).copy()

    angle = _rand_u(-6.0, 6.0)
    scale = _rand_u(0.94, 1.06)
    M_rs = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
    pts_rs = (pts @ M_rs[:, :2].T) + M_rs[:, 2]

    tx_min = max(-0.04 * w, 3.0 - float(pts_rs[:, 0].min()))
    tx_max = min(0.04 * w, (w - 3.0) - float(pts_rs[:, 0].max()))
    tx = 0.5 * (tx_min + tx_max) if tx_min > tx_max else _rand_u(tx_min, tx_max)

    ty_min = max(-0.04 * h, 3.0 - float(pts_rs[:, 1].min()))
    ty_max = min(0.04 * h, (h - 3.0) - float(pts_rs[:, 1].max()))
    ty = 0.5 * (ty_min + ty_max) if ty_min > ty_max else _rand_u(ty_min, ty_max)

    M = M_rs.copy()
    M[0, 2] += tx
    M[1, 2] += ty

    img_aug = cv2.warpAffine(img_gray, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    pts_aug = (pts @ M[:, :2].T) + M[:, 2]
    pts_aug[:, 0] = np.clip(pts_aug[:, 0], 1.0, float(w - 2))
    pts_aug[:, 1] = np.clip(pts_aug[:, 1], 1.0, float(h - 2))

    # Jitter độ sáng / tương phản
    alpha = _rand_u(0.88, 1.12)
    beta = _rand_u(-15.0, 15.0)
    img_aug = cv2.convertScaleAbs(img_aug, alpha=alpha, beta=beta)

    # Mô phỏng bóng mờ mô mềm vùng vai dưới quanh C7 (p = 0.20)
    if float(torch.rand(1).item()) < 0.20:
        c7_cx = 0.5 * float(pts_aug[2, 0] + pts_aug[3, 0]) + _rand_u(-12.0, 12.0)
        c7_cy = 0.5 * float(pts_aug[2, 1] + pts_aug[3, 1]) + _rand_u(-8.0, 12.0)
        sigma = _rand_u(22.0, 34.0)
        amp = _rand_u(10.0, 26.0)
        rad = int(math.ceil(3.0 * sigma))
        x1 = max(0, int(math.floor(c7_cx - rad)))
        x2 = min(w, int(math.ceil(c7_cx + rad + 1)))
        y1 = max(0, int(math.floor(c7_cy - rad)))
        y2 = min(h, int(math.ceil(c7_cy + rad + 1)))
        if x2 > x1 and y2 > y1:
            yy, xx = np.ogrid[y1:y2, x1:x2]
            gauss = np.exp(-((xx - c7_cx) ** 2 + (yy - c7_cy) ** 2) / (2.0 * sigma * sigma))
            patch = img_aug[y1:y2, x1:x2].astype(np.float32) + amp * gauss.astype(np.float32)
            img_aug[y1:y2, x1:x2] = np.clip(patch, 0.0, 255.0).astype(np.uint8)

    a2_aug = math.degrees(math.atan2(float(pts_aug[1, 1] - pts_aug[0, 1]), float(pts_aug[1, 0] - pts_aug[0, 0])))
    a7_aug = math.degrees(math.atan2(float(pts_aug[3, 1] - pts_aug[2, 1]), float(pts_aug[3, 0] - pts_aug[2, 0])))
    return img_aug, pts_aug.astype(np.float32), float(a2_aug), float(a7_aug)


class CSXAWeek6Dataset(Dataset):
    """Dataset đa nhiệm (Ảnh X-quang + 23 mốc giải phẫu + góc bản đáy + trọng số LDS)."""

    def __init__(
        self,
        csv_path: str,
        img_dir: str,
        landmarks_map: dict,
        img_size: int = 384,
        is_train: bool = False,
        use_clahe: bool = True,
        cache_dir: str = None,
        preload_ram: bool = True,
        return_uint8: bool = True,
        sample_weights: np.ndarray = None,
    ):
        self.df = pd.read_csv(csv_path).reset_index(drop=True)
        self.img_dir = img_dir
        self.landmarks_map = landmarks_map
        self.img_size = img_size
        self.is_train = is_train
        self.use_clahe = use_clahe
        self.cache_dir = cache_dir
        self.preload_ram = preload_ram
        self.return_uint8 = return_uint8

        if sample_weights is not None:
            if len(sample_weights) != len(self.df):
                raise ValueError("Chiều dài sample_weights không khớp dataset")
            self.sample_weights = np.asarray(sample_weights, dtype=np.float32)
        else:
            self.sample_weights = np.ones(len(self.df), dtype=np.float32)

        self.mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)

        self.ram_images = None
        if self.preload_ram and self.cache_dir and os.path.exists(self.cache_dir):
            t_load = time.time()
            files = self.df["image_file"].tolist()

            def _read_cached(fname: str):
                return cv2.imread(os.path.join(self.cache_dir, fname), cv2.IMREAD_GRAYSCALE)

            with ThreadPoolExecutor(max_workers=8) as ex:
                self.ram_images = list(ex.map(_read_cached, files))

            mem_mb = sum(im.nbytes for im in self.ram_images if im is not None) / (1024 ** 2)
            print(f"[RAM PRELOAD W6] Nạp xong {len(self.ram_images)} ảnh ({mem_mb:.1f} MB) trong {time.time() - t_load:.2f}s", flush=True)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        pid = str(row["patient_id"])
        fname = str(row["image_file"])

        if self.ram_images is not None and self.ram_images[idx] is not None:
            gray = self.ram_images[idx]
        else:
            cached_path = os.path.join(self.cache_dir, fname) if self.cache_dir else None
            if cached_path and os.path.exists(cached_path):
                gray = cv2.imread(cached_path, cv2.IMREAD_GRAYSCALE)
            else:
                img_bgr = cv2.imread(os.path.join(self.img_dir, fname), cv2.IMREAD_COLOR)
                gray = apply_clahe_gray(img_bgr) if self.use_clahe else cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
                gray = letterbox_pad_and_resize(gray, target_size=self.img_size)

        lm = self.landmarks_map[pid]
        coords = lm["coords"]
        a2 = lm["a2"]
        a7 = lm["a7"]

        if self.is_train:
            gray, coords, a2, a7 = apply_landmark_safe_augmentation_gray(gray, coords)

        if self.return_uint8:
            img_tensor = torch.from_numpy(np.ascontiguousarray(gray)).unsqueeze(0)
        else:
            t_gray = torch.from_numpy(np.ascontiguousarray(gray)).float().div_(255.0)
            img_tensor = t_gray.unsqueeze(0).expand(3, -1, -1).sub(self.mean).div_(self.std)

        target_dict = {
            "cobb": torch.tensor(float(row["cobb_angle"]), dtype=torch.float32),
            "coords": torch.from_numpy(np.ascontiguousarray(coords)),
            "a2": torch.tensor(float(a2), dtype=torch.float32),
            "a7": torch.tensor(float(a7), dtype=torch.float32),
            "weight": torch.tensor(float(self.sample_weights[idx]), dtype=torch.float32),
        }
        meta_dict = {
            "patient_id": pid,
            "curvature_type": str(row["curvature_type"]),
            "age": int(row["age"]),
            "gender": str(row["gender"]),
        }
        return img_tensor, target_dict, meta_dict
