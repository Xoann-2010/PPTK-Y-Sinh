"""
Module Dataset và Tiền xử lý ảnh X-quang Cột sống cổ (CSXA)
- Bảo toàn tỷ lệ khung hình tuyệt đối (Letterbox Padding) để không làm biến dạng góc Cobb.
- Tăng cường độ tương phản cục bộ xương đốt sống bằng CLAHE.
- Hỗ trợ nạp sẵn toàn bộ ảnh cache 384x384 vào RAM (preload_ram=True) giúp loại bỏ
  nghẽn cổ chai I/O và độ trễ spawn worker trên Windows.
- Augmentation an toàn hình học trên ảnh xám 1 kênh (nhanh gấp 3 lần).
"""

import os
import time
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


def apply_clahe_gray(img_bgr: np.ndarray, clip_limit: float = 2.0, tile_grid_size=(8, 8)) -> np.ndarray:
    """Áp dụng CLAHE lên ảnh xám để làm nét bờ xương bản đáy đốt sống C2-C7."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(gray)


def apply_clahe_rgb(img_bgr: np.ndarray, clip_limit: float = 2.0, tile_grid_size=(8, 8)) -> np.ndarray:
    """Áp dụng CLAHE và chuyển về 3 kênh RGB."""
    enhanced = apply_clahe_gray(img_bgr, clip_limit=clip_limit, tile_grid_size=tile_grid_size)
    return cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)


def letterbox_pad_and_resize(img: np.ndarray, target_size: int = 384) -> np.ndarray:
    """
    Resize ảnh giữ nguyên tỷ lệ khung hình (Aspect-Ratio Preserving)
    và đệm viền đen đối xứng thành ảnh vuông target_size x target_size.
    Bảo toàn 100% giá trị góc hình học trên phim X-quang.
    """
    h, w = img.shape[:2]
    scale = target_size / max(h, w)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))

    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR)

    pad_w = target_size - new_w
    pad_h = target_size - new_h
    top = pad_h // 2
    bottom = pad_h - top
    left = pad_w // 2
    right = pad_w - left

    pad_val = 0 if img.ndim == 2 else (0, 0, 0)
    padded = cv2.copyMakeBorder(resized, top, bottom, left, right, borderType=cv2.BORDER_CONSTANT, value=pad_val)
    return padded


def prepare_preprocessed_cache(csv_path: str, img_dir: str, cache_dir: str, img_size: int = 384, use_clahe: bool = True):
    """Tạo bộ đệm ảnh đã áp dụng CLAHE + Letterbox Padding để tăng tốc huấn luyện GPU."""
    os.makedirs(cache_dir, exist_ok=True)
    df = pd.read_csv(csv_path)
    files = df["image_file"].tolist()

    missing = [f for f in files if not os.path.exists(os.path.join(cache_dir, f))]
    if not missing:
        print(f"[CACHE] Đã sẵn sàng toàn bộ {len(files)} ảnh tiền xử lý tại: {cache_dir}", flush=True)
        return

    print(f"[CACHE] Đang tiền xử lý {len(missing)} ảnh ({img_size}x{img_size}, CLAHE={use_clahe})...", flush=True)

    def _process_one(fname: str):
        src_p = os.path.join(img_dir, fname)
        dst_p = os.path.join(cache_dir, fname)
        img_bgr = cv2.imread(src_p, cv2.IMREAD_COLOR)
        if img_bgr is None:
            return
        proc = apply_clahe_gray(img_bgr) if use_clahe else cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        proc = letterbox_pad_and_resize(proc, target_size=img_size)
        cv2.imwrite(dst_p, proc)

    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(_process_one, missing))

    print(f"[CACHE] Hoàn tất lưu bộ đệm tiền xử lý tại: {cache_dir}", flush=True)


def apply_geometric_safe_augmentation_gray(img_gray: np.ndarray) -> np.ndarray:
    """
    Augmentation bảo toàn góc Cobb C2-C7 trên ảnh xám 1 kênh:
    - Xoay toàn ảnh nhẹ (±5°): góc tương đối giữa C2 và C7 bất biến theo phép quay phẳng.
    - Co giãn đồng tỷ lệ (0.94 - 1.06) và dịch chuyển nhẹ (±4%).
    - Biến thiên độ sáng / tương phản (±12%).
    """
    h, w = img_gray.shape[:2]

    def rand_u(low: float, high: float) -> float:
        return low + (high - low) * float(torch.rand(1).item())

    angle = rand_u(-5.0, 5.0)
    scale = rand_u(0.94, 1.06)
    tx = rand_u(-0.04 * w, 0.04 * w)
    ty = rand_u(-0.04 * h, 0.04 * h)

    center = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D(center, angle, scale)
    M[0, 2] += tx
    M[1, 2] += ty
    img_gray = cv2.warpAffine(img_gray, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    alpha = rand_u(0.88, 1.12)
    beta = rand_u(-15.0, 15.0)
    img_gray = cv2.convertScaleAbs(img_gray, alpha=alpha, beta=beta)

    return img_gray


class CSXADataset(Dataset):
    """PyTorch Dataset cho bài toán hồi quy góc Cobb C2-C7 trên ảnh X-quang CSXA."""

    def __init__(
        self,
        csv_path: str,
        img_dir: str,
        img_size: int = 384,
        is_train: bool = False,
        use_clahe: bool = True,
        cache_dir: str = None,
        preload_ram: bool = True,
        return_uint8: bool = False,
    ):
        self.df = pd.read_csv(csv_path).reset_index(drop=True)
        self.img_dir = img_dir
        self.img_size = img_size
        self.is_train = is_train
        self.use_clahe = use_clahe
        self.cache_dir = cache_dir
        self.preload_ram = preload_ram
        self.return_uint8 = return_uint8

        self.mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)

        self.ram_images = None
        if self.preload_ram and self.cache_dir and os.path.exists(self.cache_dir):
            t_load = time.time()
            files = self.df["image_file"].tolist()

            def _read_cached(fname: str):
                p = os.path.join(self.cache_dir, fname)
                return cv2.imread(p, cv2.IMREAD_GRAYSCALE)

            with ThreadPoolExecutor(max_workers=8) as ex:
                self.ram_images = list(ex.map(_read_cached, files))

            mem_mb = sum(im.nbytes for im in self.ram_images if im is not None) / (1024 ** 2)
            print(f"[RAM PRELOAD] Nạp xong {len(self.ram_images)} ảnh ({mem_mb:.1f} MB) trong {time.time() - t_load:.2f}s", flush=True)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        fname = row["image_file"]

        if self.ram_images is not None and self.ram_images[idx] is not None:
            gray = self.ram_images[idx]
        else:
            cached_path = os.path.join(self.cache_dir, fname) if self.cache_dir else None
            if cached_path and os.path.exists(cached_path):
                gray = cv2.imread(cached_path, cv2.IMREAD_GRAYSCALE)
            else:
                img_path = os.path.join(self.img_dir, fname)
                img_bgr = cv2.imread(img_path, cv2.IMREAD_COLOR)
                if img_bgr is None:
                    raise FileNotFoundError(f"Không đọc được ảnh X-quang tại: {img_path}")
                gray = apply_clahe_gray(img_bgr) if self.use_clahe else cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
                gray = letterbox_pad_and_resize(gray, target_size=self.img_size)

        if self.is_train:
            gray = apply_geometric_safe_augmentation_gray(gray)

        if self.return_uint8:
            tensor = torch.from_numpy(np.ascontiguousarray(gray)).unsqueeze(0)
        else:
            # Chuyển uint8 [H, W] -> float32 [3, H, W] chuẩn hóa ImageNet siêu nhanh
            t_gray = torch.from_numpy(np.ascontiguousarray(gray)).float().div_(255.0)
            tensor = t_gray.unsqueeze(0).expand(3, -1, -1).sub(self.mean).div_(self.std)

        target = torch.tensor(float(row["cobb_angle"]), dtype=torch.float32)

        meta = {
            "patient_id": str(row["patient_id"]),
            "curvature_type": str(row["curvature_type"]),
            "age": int(row["age"]),
            "gender": str(row["gender"]),
        }
        return tensor, target, meta
