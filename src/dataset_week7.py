"""
Module Dữ liệu Thác Thô-tới-Tinh Trên Vùng Cột sống Độ phân giải Gốc (Tuần 7):
- Trích xuất tọa độ & dự đoán Giai đoạn 1 (Dual-AnatFPN Tuần 6) hoàn toàn từ ảnh 384x384.
- Cắt vùng cột sống C2-C7 trực tiếp từ ảnh X-quang gốc độ phân giải cao (datasets-PNG)
  bằng khung vuông tỷ lệ 1:1 (chống méo góc), áp dụng Spine-Local CLAHE cục bộ:
  + Val / Test: khung cắt dựa 100% trên tọa độ dự đoán Stage-1 (zero ground-truth leakage).
  + Train: khung cắt 448x448 hỗ trợ jitter không gian xuống 384x384 giữ trọn 23 mốc trong [4, 380].
- Xuất đầy đủ nhãn đa nhiệm: góc Cobb, nhãn hình thái 4 lớp, 23 mốc tọa độ RoI/384 và roi_box chính xác.
"""

from concurrent.futures import ThreadPoolExecutor
import math
import os
import time
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from dataset import apply_clahe_gray
from dataset_week6 import CSXAWeek6Dataset, prepare_landmarks_cache
from models_week6 import CervicalAnatomicalFPN


CURVATURE_CLASSES = ["Lordosis", "Straight", "S-shaped", "Kyphosis"]
CURV_TO_IDX = {c: i for i, c in enumerate(CURVATURE_CLASSES)}


def extract_stage1_dual_preds(base_dir: str, device: torch.device) -> dict:
    """Suy luận hoặc nạp cache dự đoán Stage-1 Dual-AnatFPN (w_cnx=0.45 cho mốc, 0.5847 cho góc)."""
    cache_384 = os.path.join(base_dir, "data", "raw", "cache_384_clahe")
    os.makedirs(cache_384, exist_ok=True)
    npz_path = os.path.join(cache_384, "stage1_dual_preds_384.npz")

    if os.path.exists(npz_path):
        z = np.load(npz_path, allow_pickle=True)
        pids = z["patient_ids"]
        s1_c = z["s1_coords_384"]
        s1_y = z["s1_y_fusion"]
        out = {
            str(p): {"s1_coords_384": s1_c[i], "s1_y_fusion": float(s1_y[i])}
            for i, p in enumerate(pids)
        }
        print(f"[STAGE-1 CACHE] Đã nạp dự đoán Stage-1 cho {len(out)} ca từ: {npz_path}", flush=True)
        return out

    t0 = time.time()
    full_csv = os.path.join(base_dir, "data", "processed", "full_dataset.csv")
    img_dir = os.path.join(base_dir, "data", "raw", "datasets-PNG", "datasets-PNG")
    ckpt_dir = os.path.join(base_dir, "data", "raw", "checkpoints") if os.path.isdir(os.path.join(base_dir, "data", "raw", "checkpoints")) else os.path.join(base_dir, "outputs", "checkpoints")

    lm_map = prepare_landmarks_cache(base_dir, img_size=384)
    ds = CSXAWeek6Dataset(
        full_csv, img_dir, lm_map, img_size=384, is_train=False, use_clahe=True,
        cache_dir=cache_384, preload_ram=True, return_uint8=True,
    )
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    mean_gpu = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_gpu = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1)

    def _infer_one(bb: str, ckpt_name: str):
        m = CervicalAnatomicalFPN(bb, pretrained=False, fpn_dim=128, num_landmarks=23, dropout_rate=0.2).to(device)
        m.load_state_dict(torch.load(os.path.join(ckpt_dir, ckpt_name), map_location=device, weights_only=False)["model_state_dict"])
        m.eval()
        coords_l, fus_l = [], []
        with torch.no_grad():
            for imgs, _, _ in loader:
                x = imgs.to(device, non_blocking=True, dtype=torch.float32).div_(255.0).expand(-1, 3, -1, -1).sub(mean_gpu).div_(std_gpu)
                with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                    out = m(x)
                coords_l.append(out["coords_384"].float().cpu().numpy())
                fus_l.extend(out["y_fusion"].float().cpu().numpy().tolist())
        del m
        return np.concatenate(coords_l, axis=0), np.array(fus_l, dtype=np.float32)

    r34_c, r34_y = _infer_one("resnet34", "best_resnet34_anat_fpn.pth")
    cnx_c, cnx_y = _infer_one("convnext_tiny", "best_convnext_tiny_anat_fpn.pth")
    if device.type == "cuda":
        torch.cuda.empty_cache()

    s1_coords = (0.45 * cnx_c + 0.55 * r34_c).astype(np.float32)
    s1_y = (0.5847 * cnx_y + 0.4153 * r34_y).astype(np.float32)
    pids = ds.df["patient_id"].astype(str).values

    np.savez_compressed(
        npz_path,
        patient_ids=pids.astype("<U16"),
        s1_coords_384=s1_coords,
        s1_y_fusion=s1_y,
        r34_coords_384=r34_c.astype(np.float32),
        cnx_coords_384=cnx_c.astype(np.float32),
    )
    print(f"[STAGE-1 CACHE] Đã suy luận & lưu 4.962 ca trong {time.time() - t0:.2f}s -> {npz_path}", flush=True)
    return {
        str(p): {"s1_coords_384": s1_coords[i], "s1_y_fusion": float(s1_y[i])}
        for i, p in enumerate(pids)
    }


def prepare_stage2_zoom_cache(
    base_dir: str,
    stage1_map: dict,
    lm_map: dict,
    margin_eval_384: float = 46.0,
    margin_train_384: float = 54.0,
) -> dict:
    """
    Cắt ảnh RoI cột sống trực tiếp từ ảnh X-quang gốc + áp dụng Spine-Local CLAHE.
    Trả về từ điển pid -> {"roi_box": np.ndarray([x0_384, y0_384, side_384]), "out_size": int}.
    """
    roi_dir = os.path.join(base_dir, "data", "raw", "cache_roi_week7")
    os.makedirs(roi_dir, exist_ok=True)
    meta_npz = os.path.join(roi_dir, "roi_boxes_meta.npz")

    if os.path.exists(meta_npz):
        z = np.load(meta_npz, allow_pickle=True)
        pids = z["patient_ids"]
        boxes = z["roi_boxes"]
        sizes = z["out_sizes"]
        if len(pids) == 4962:
            print(f"[STAGE-2 ROI CACHE] Đã nạp metadata RoI cho {len(pids)} ca từ: {meta_npz}", flush=True)
            return {
                str(p): {"roi_box": boxes[i].astype(np.float32), "out_size": int(sizes[i])}
                for i, p in enumerate(pids)
            }

    t0 = time.time()
    train_pids = set(pd.read_csv(os.path.join(base_dir, "data", "processed", "train.csv"))["patient_id"].astype(str))
    full_df = pd.read_csv(os.path.join(base_dir, "data", "processed", "full_dataset.csv")).reset_index(drop=True)
    img_dir = os.path.join(base_dir, "data", "raw", "datasets-PNG", "datasets-PNG")
    n = len(full_df)

    pids_arr = np.empty(n, dtype="<U16")
    boxes_arr = np.zeros((n, 3), dtype=np.float32)
    sizes_arr = np.zeros(n, dtype=np.int32)

    def _build_one(idx_row):
        idx, row = idx_row
        pid = str(row["patient_id"])
        fname = str(row["image_file"])
        is_tr = pid in train_pids

        s1_c = stage1_map[pid]["s1_coords_384"]
        if is_tr:
            ref_c = 0.5 * s1_c + 0.5 * lm_map[pid]["coords"]
            margin = margin_train_384
            side_min, side_max, out_sz = 240.0, 360.0, 448
        else:
            ref_c = s1_c
            margin = margin_eval_384
            side_min, side_max, out_sz = 220.0, 348.0, 384

        xmin, xmax = float(ref_c[:, 0].min()), float(ref_c[:, 0].max())
        ymin, ymax = float(ref_c[:, 1].min()), float(ref_c[:, 1].max())
        cx = 0.5 * (xmin + xmax)
        cy = 0.5 * (ymin + ymax)
        side_384 = float(np.clip(max(xmax - xmin, ymax - ymin) + 2.0 * margin, side_min, side_max))

        src_path = os.path.join(img_dir, fname)
        raw_gray = cv2.imread(src_path, cv2.IMREAD_GRAYSCALE)
        if raw_gray is None:
            raise FileNotFoundError(f"Không tìm thấy ảnh gốc: {src_path}")
        h0, w0 = raw_gray.shape[:2]

        scale_0 = 384.0 / max(h0, w0)
        new_w = int(round(w0 * scale_0))
        new_h = int(round(h0 * scale_0))
        pad_x = (384 - new_w) // 2
        pad_y = (384 - new_h) // 2

        x0_raw = int(round(((cx - 0.5 * side_384) - pad_x) / scale_0))
        y0_raw = int(round(((cy - 0.5 * side_384) - pad_y) / scale_0))
        side_raw = max(64, int(round(side_384 / scale_0)))

        # Đệm viền đen đối xứng nếu khung cắt tràn biên ảnh gốc, bảo toàn 100% tỷ lệ 1:1
        pad_l = max(0, -x0_raw)
        pad_t = max(0, -y0_raw)
        pad_r = max(0, (x0_raw + side_raw) - w0)
        pad_b = max(0, (y0_raw + side_raw) - h0)
        if pad_l or pad_t or pad_r or pad_b:
            padded = cv2.copyMakeBorder(raw_gray, pad_t, pad_b, pad_l, pad_r, borderType=cv2.BORDER_CONSTANT, value=0)
        else:
            padded = raw_gray

        crop = padded[y0_raw + pad_t : y0_raw + pad_t + side_raw, x0_raw + pad_l : x0_raw + pad_l + side_raw]
        crop_clahe = apply_clahe_gray(crop, clip_limit=2.0, tile_grid_size=(8, 8))
        interp = cv2.INTER_AREA if out_sz < side_raw else cv2.INTER_CUBIC
        roi_resized = cv2.resize(crop_clahe, (out_sz, out_sz), interpolation=interp)

        dst_path = os.path.join(roi_dir, fname)
        cv2.imwrite(dst_path, roi_resized)

        x0_384_exact = float(x0_raw * scale_0 + pad_x)
        y0_384_exact = float(y0_raw * scale_0 + pad_y)
        side_384_exact = float(side_raw * scale_0)
        return idx, pid, np.array([x0_384_exact, y0_384_exact, side_384_exact], dtype=np.float32), out_sz

    print(f"[STAGE-2 ROI CACHE] Đang cắt & xử lý {n} ảnh RoI từ ảnh gốc PNG...", flush=True)
    with ThreadPoolExecutor(max_workers=8) as ex:
        for idx, pid, box, out_sz in ex.map(_build_one, list(full_df.iterrows())):
            pids_arr[idx] = pid
            boxes_arr[idx] = box
            sizes_arr[idx] = out_sz

    np.savez_compressed(meta_npz, patient_ids=pids_arr, roi_boxes=boxes_arr, out_sizes=sizes_arr)
    print(f"[STAGE-2 ROI CACHE] Hoàn tất tạo cache {n} ảnh RoI trong {time.time() - t0:.2f}s -> {roi_dir}", flush=True)
    return {
        str(p): {"roi_box": boxes_arr[i], "out_size": int(sizes_arr[i])}
        for i, p in enumerate(pids_arr)
    }


def _rand_u(low: float, high: float) -> float:
    return float(low + (high - low) * torch.rand(1).item())


def apply_zoom_augmentation_gray(img_448: np.ndarray, coords_448: np.ndarray) -> tuple:
    """
    Augmentation từ RoI 448x448 -> 384x384 giữ toàn bộ 23 mốc trong [4.0, 380.0],
    đồng thời cập nhật chính xác góc bản đáy a2, a7, a6.
    """
    h_in, w_in = img_448.shape[:2]
    out_sz = 384
    pts = coords_448.astype(np.float32).copy()

    angle = _rand_u(-6.0, 6.0)
    scale = _rand_u(0.93, 1.07)
    M_rs = cv2.getRotationMatrix2D((w_in / 2.0, h_in / 2.0), angle, scale)

    # Dịch tâm 224 -> 192 (offset cơ bản -32.0) kèm jitter [-16, +16] kẹp theo vùng 23 mốc
    offset_x = 0.5 * (out_sz - w_in)
    offset_y = 0.5 * (out_sz - h_in)
    pts_base = (pts @ M_rs[:, :2].T) + np.array([M_rs[0, 2] + offset_x, M_rs[1, 2] + offset_y], dtype=np.float32)

    tx_min = max(-16.0, 4.0 - float(pts_base[:, 0].min()))
    tx_max = min(16.0, (out_sz - 4.0) - float(pts_base[:, 0].max()))
    tx = 0.5 * (tx_min + tx_max) if tx_min > tx_max else _rand_u(tx_min, tx_max)

    ty_min = max(-16.0, 4.0 - float(pts_base[:, 1].min()))
    ty_max = min(16.0, (out_sz - 4.0) - float(pts_base[:, 1].max()))
    ty = 0.5 * (ty_min + ty_max) if ty_min > ty_max else _rand_u(ty_min, ty_max)

    M = M_rs.copy()
    M[0, 2] += offset_x + tx
    M[1, 2] += offset_y + ty

    img_384 = cv2.warpAffine(img_448, M, (out_sz, out_sz), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    pts_aug = (pts @ M[:, :2].T) + M[:, 2]
    pts_aug[:, 0] = np.clip(pts_aug[:, 0], 1.5, float(out_sz - 2.5))
    pts_aug[:, 1] = np.clip(pts_aug[:, 1], 1.5, float(out_sz - 2.5))

    alpha = _rand_u(0.88, 1.12)
    beta = _rand_u(-15.0, 15.0)
    img_384 = cv2.convertScaleAbs(img_384, alpha=alpha, beta=beta)

    # Mô phỏng bóng mờ mô mềm vùng vai quanh C7 (p = 0.20)
    if float(torch.rand(1).item()) < 0.20:
        c7_cx = 0.5 * float(pts_aug[2, 0] + pts_aug[3, 0]) + _rand_u(-14.0, 14.0)
        c7_cy = 0.5 * float(pts_aug[2, 1] + pts_aug[3, 1]) + _rand_u(-10.0, 14.0)
        sigma = _rand_u(24.0, 38.0)
        amp = _rand_u(10.0, 26.0)
        rad = int(math.ceil(3.0 * sigma))
        x1 = max(0, int(math.floor(c7_cx - rad)))
        x2 = min(out_sz, int(math.ceil(c7_cx + rad + 1)))
        y1 = max(0, int(math.floor(c7_cy - rad)))
        y2 = min(out_sz, int(math.ceil(c7_cy + rad + 1)))
        if x2 > x1 and y2 > y1:
            yy, xx = np.ogrid[y1:y2, x1:x2]
            gauss = np.exp(-((xx - c7_cx) ** 2 + (yy - c7_cy) ** 2) / (2.0 * sigma * sigma))
            patch = img_384[y1:y2, x1:x2].astype(np.float32) + amp * gauss.astype(np.float32)
            img_384[y1:y2, x1:x2] = np.clip(patch, 0.0, 255.0).astype(np.uint8)

    a2_aug = math.degrees(math.atan2(float(pts_aug[1, 1] - pts_aug[0, 1]), float(pts_aug[1, 0] - pts_aug[0, 0])))
    a7_aug = math.degrees(math.atan2(float(pts_aug[3, 1] - pts_aug[2, 1]), float(pts_aug[3, 0] - pts_aug[2, 0])))
    a6_aug = math.degrees(math.atan2(float(pts_aug[20, 1] - pts_aug[19, 1]), float(pts_aug[20, 0] - pts_aug[19, 0])))
    return img_384, pts_aug.astype(np.float32), float(a2_aug), float(a7_aug), float(a6_aug)


class CSXAWeek7ZoomDataset(Dataset):
    """Dataset ảnh RoI độ phân giải gốc (448 Train / 384 Val-Test) kèm nhãn 23 mốc & 4 lớp hình thái."""

    def __init__(
        self,
        csv_path: str,
        roi_cache_dir: str,
        landmarks_map: dict,
        roi_meta_map: dict,
        is_train: bool = False,
        preload_ram: bool = True,
        sample_weights: np.ndarray = None,
    ):
        self.df = pd.read_csv(csv_path).reset_index(drop=True)
        self.roi_cache_dir = roi_cache_dir
        self.landmarks_map = landmarks_map
        self.roi_meta_map = roi_meta_map
        self.is_train = is_train

        if sample_weights is not None:
            if len(sample_weights) != len(self.df):
                raise ValueError("Chiều dài sample_weights không khớp dataset Week 7")
            self.sample_weights = np.asarray(sample_weights, dtype=np.float32)
        else:
            self.sample_weights = np.ones(len(self.df), dtype=np.float32)

        self.ram_images = None
        if preload_ram:
            t_load = time.time()
            files = self.df["image_file"].tolist()

            def _read_roi(fn: str):
                return cv2.imread(os.path.join(self.roi_cache_dir, fn), cv2.IMREAD_GRAYSCALE)

            with ThreadPoolExecutor(max_workers=8) as ex:
                self.ram_images = list(ex.map(_read_roi, files))

            mem_mb = sum(im.nbytes for im in self.ram_images if im is not None) / (1024 ** 2)
            print(f"[RAM PRELOAD W7] Nạp xong {len(self.ram_images)} ảnh RoI ({mem_mb:.1f} MB) trong {time.time() - t_load:.2f}s", flush=True)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        pid = str(row["patient_id"])
        fname = str(row["image_file"])
        curv_str = str(row["curvature_type"])
        curv_idx = CURV_TO_IDX[curv_str]

        if self.ram_images is not None and self.ram_images[idx] is not None:
            img_cache = self.ram_images[idx]
        else:
            img_cache = cv2.imread(os.path.join(self.roi_cache_dir, fname), cv2.IMREAD_GRAYSCALE)

        lm = self.landmarks_map[pid]
        coords_384 = lm["coords"]
        rm = self.roi_meta_map[pid]
        roi_box = rm["roi_box"]  # [x0_384, y0_384, side_384]
        out_sz = rm["out_size"]

        coords_cache = ((coords_384 - roi_box[:2]) * (float(out_sz) / float(roi_box[2]))).astype(np.float32)

        if self.is_train:
            img_384, coords_roi, a2, a7, a6 = apply_zoom_augmentation_gray(img_cache, coords_cache)
        else:
            img_384 = img_cache
            coords_roi = np.clip(coords_cache, 0.5, 383.5)
            a2, a7, a6 = lm["a2"], lm["a7"], lm["a6"]

        img_tensor = torch.from_numpy(np.ascontiguousarray(img_384)).unsqueeze(0)
        target_dict = {
            "cobb": torch.tensor(float(row["cobb_angle"]), dtype=torch.float32),
            "curv_idx": torch.tensor(int(curv_idx), dtype=torch.long),
            "coords_roi": torch.from_numpy(np.ascontiguousarray(coords_roi)),
            "coords_384": torch.from_numpy(np.ascontiguousarray(coords_384)),
            "a2": torch.tensor(float(a2), dtype=torch.float32),
            "a7": torch.tensor(float(a7), dtype=torch.float32),
            "a6": torch.tensor(float(a6), dtype=torch.float32),
            "weight": torch.tensor(float(self.sample_weights[idx]), dtype=torch.float32),
            "roi_box": torch.from_numpy(np.ascontiguousarray(roi_box)),
        }
        meta_dict = {
            "patient_id": pid,
            "curvature_type": curv_str,
            "age": int(row["age"]),
            "gender": str(row["gender"]),
        }
        return img_tensor, target_dict, meta_dict
