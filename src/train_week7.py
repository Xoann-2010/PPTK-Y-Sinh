"""
Module Huấn luyện & Suy luận Thác Giai đoạn 2 (Zoom-FPN Tuần 7):
- Huấn luyện ResNet-34-ZoomFPN & ConvNeXt-Tiny-ZoomFPN với AMP, unscale + grad clip (5.0).
- Chọn checkpoint tốt nhất theo Val Fusion MAE; quy đổi tọa độ RoI -> 384x384 chuẩn để theo dõi MRE & Acc 4 lớp.
- Suy luận TTA-3 (0°, -3°, +3°) chỉ từ ảnh RoI cho y_fusion, y_geom, y_c2c6 và xác suất 4 lớp hình thái.
"""

import gc
import json
import math
import os
import time
from datetime import datetime
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from dataset_week7 import CURVATURE_CLASSES, CURV_TO_IDX
from metrics import compute_regression_metrics
from models_week7 import CascadeAnatomicalLoss, CascadeZoomAnatFPN
from train_baseline import format_duration, prepare_images_on_device, set_seed
from train_week6 import rotate_tensor_batch


def compute_curv_class_weights(train_curvatures) -> torch.Tensor:
    """Tính trọng số lớp tỉ lệ nghịch căn bậc hai tần suất trên tập Train (chuẩn hóa trung bình = 1.0)."""
    counts = np.zeros(len(CURVATURE_CLASSES), dtype=np.float64)
    for c in train_curvatures:
        counts[CURV_TO_IDX[str(c)]] += 1.0
    counts = np.maximum(counts, 1.0)
    w = 1.0 / np.sqrt(counts)
    w = w / np.mean(w)
    return torch.tensor(w, dtype=torch.float32)


def _roi_to_384_np(coords_roi: np.ndarray, roi_box: np.ndarray) -> np.ndarray:
    """Quy đổi tọa độ RoI 384x384 về không gian Letterbox chuẩn 384x384."""
    xy0 = roi_box[:, :2][:, None, :]
    side = roi_box[:, 2][:, None, None]
    return (coords_roi / 384.0) * side + xy0


def _evaluate_zoom_fpn(model, loader, criterion, device, mean_gpu, std_gpu):
    model.eval()
    total_loss = 0.0
    all_targets, all_fusion, all_geom = [], [], []
    all_curv_gt, all_curv_pred = [], []
    all_mre_384 = []
    all_ids, all_curv_str = [], []

    with torch.no_grad():
        for images, target_dict, meta in loader:
            images = prepare_images_on_device(images, device, mean_gpu, std_gpu)
            t_gpu = {k: v.to(device, non_blocking=True) for k, v in target_dict.items()}
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                out = model(images)
            loss, _ = criterion(out, t_gpu)
            total_loss += float(loss.item()) * images.size(0)

            coords_roi_pr = out["coords_roi"].detach().cpu().numpy()
            roi_box = target_dict["roi_box"].numpy()
            coords_384_pr = _roi_to_384_np(coords_roi_pr, roi_box)
            coords_384_gt = target_dict["coords_384"].numpy()
            dists_384 = np.linalg.norm(coords_384_pr - coords_384_gt, axis=-1)
            all_mre_384.extend(dists_384.mean(axis=1).tolist())

            all_targets.extend(target_dict["cobb"].numpy().tolist())
            all_fusion.extend(out["y_fusion"].detach().float().cpu().numpy().tolist())
            all_geom.extend(out["y_geom"].detach().float().cpu().numpy().tolist())
            all_curv_gt.extend(target_dict["curv_idx"].numpy().tolist())
            all_curv_pred.extend(out["curv_logits"].detach().argmax(dim=-1).cpu().numpy().tolist())
            all_ids.extend(meta["patient_id"])
            all_curv_str.extend(meta["curvature_type"])

    y_true = np.array(all_targets, dtype=np.float64)
    y_fus = np.array(all_fusion, dtype=np.float64)
    y_geo = np.array(all_geom, dtype=np.float64)

    metrics = compute_regression_metrics(y_true, y_fus)
    geom_metrics = compute_regression_metrics(y_true, y_geo)
    metrics["geom_mae"] = geom_metrics["mae"]
    metrics["mre_384_px"] = round(float(np.mean(all_mre_384)), 4)
    metrics["curv_acc_pct"] = round(float(np.mean(np.array(all_curv_gt) == np.array(all_curv_pred)) * 100.0), 2)
    metrics["loss"] = round(total_loss / len(loader.dataset), 4)

    err = y_fus - y_true
    pred_df = pd.DataFrame({
        "patient_id": all_ids,
        "curvature_type": all_curv_str,
        "y_true": np.round(y_true, 4),
        "y_pred": np.round(y_fus, 4),
        "y_geom": np.round(y_geo, 4),
        "mre_384_px": np.round(all_mre_384, 4),
        "curv_pred_idx": all_curv_pred,
        "error": np.round(err, 4),
        "abs_error": np.round(np.abs(err), 4),
    })
    return metrics, pred_df


def train_zoom_fpn_experiment(
    base_dir: str,
    train_ds,
    val_ds,
    backbone: str = "resnet34",
    epochs: int = 24,
    batch_size: int = 32,
    grad_accum_steps: int = 1,
    lr_backbone: float = 2.5e-4,
    lr_head: float = 7.5e-4,
    patience: int = 8,
    weight_decay: float = 1e-4,
    seed: int = 42,
    force_retrain: bool = False,
):
    """Huấn luyện hoặc tái sử dụng CascadeZoomAnatFPN, chọn best theo Val Fusion MAE."""
    exp_name = f"{backbone}_zoom_fpn"
    ckpt_dir = os.path.join(base_dir, "data", "raw", "checkpoints") if os.path.isdir(os.path.join(base_dir, "data", "raw", "checkpoints")) else os.path.join(base_dir, "outputs", "checkpoints")
    log_dir = os.path.join(base_dir, "outputs", "logs")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    ckpt_path = os.path.join(ckpt_dir, f"best_{exp_name}.pth")
    hist_csv = os.path.join(log_dir, f"history_{exp_name}.csv")
    preds_csv = os.path.join(log_dir, f"val_preds_{exp_name}.csv")
    meta_json = os.path.join(log_dir, f"meta_{exp_name}.json")

    if (not force_retrain) and all(os.path.exists(p) for p in [ckpt_path, hist_csv, preds_csv, meta_json]):
        with open(meta_json, "r", encoding="utf-8") as f:
            best_metrics = json.load(f)
        print(
            f"[REUSE W7] {exp_name:24s} | Best Ep {best_metrics['best_epoch']:02d}/{best_metrics['epochs_run']:02d} | "
            f"Val MAE: {best_metrics['mae']:.4f}° | MRE_384: {best_metrics['mre_384_px']:.3f}px | Curv Acc: {best_metrics['curv_acc_pct']:.2f}%",
            flush=True,
        )
        return best_metrics, pd.read_csv(hist_csv), pd.read_csv(preds_csv)

    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    mean_gpu = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_gpu = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=(device.type == "cuda"))
    val_loader = DataLoader(val_ds, batch_size=max(8, batch_size), shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    cls_w = compute_curv_class_weights(train_ds.df["curvature_type"].values)
    model = CascadeZoomAnatFPN(backbone_name=backbone, pretrained=True, fpn_dim=128, num_landmarks=23, num_classes=4, dropout_rate=0.2).to(device)
    criterion = CascadeAnatomicalLoss(class_weights=cls_w, hm_sigma_px=5.0).to(device)
    optimizer = torch.optim.AdamW(model.get_param_groups(lr_backbone, lr_head), weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler(enabled=(device.type == "cuda"))

    start_dt = datetime.now()
    print("\n" + "=" * 88, flush=True)
    print(
        f"[{start_dt.strftime('%Y-%m-%d %H:%M:%S')}] [HUẤN LUYỆN W7] {exp_name.upper()} "
        f"(Batch={batch_size}x{grad_accum_steps}, LR_bb={lr_backbone}, LR_hd={lr_head})",
        flush=True,
    )
    print("=" * 88, flush=True)

    best_val_mae = float("inf")
    best_metrics, best_pred_df, best_epoch = None, None, 0
    epochs_no_improve = 0
    history = []
    t_start = time.time()
    num_batches = len(train_loader)

    for epoch in range(1, epochs + 1):
        ep_start = time.time()
        model.train()
        running_loss = 0.0
        train_targets, train_preds = [], []
        optimizer.zero_grad(set_to_none=True)

        for batch_idx, (images, target_dict, _) in enumerate(train_loader):
            images = prepare_images_on_device(images, device, mean_gpu, std_gpu)
            t_gpu = {k: v.to(device, non_blocking=True) for k, v in target_dict.items()}

            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                out = model(images)
            loss_raw, _ = criterion(out, t_gpu)
            loss_scaled = loss_raw / grad_accum_steps
            scaler.scale(loss_scaled).backward()

            if ((batch_idx + 1) % grad_accum_steps == 0) or ((batch_idx + 1) == num_batches):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            running_loss += float(loss_raw.item()) * images.size(0)
            train_targets.extend(target_dict["cobb"].numpy().tolist())
            train_preds.extend(out["y_fusion"].detach().float().cpu().numpy().tolist())

        scheduler.step()
        train_loss = running_loss / len(train_ds)
        if not math.isfinite(train_loss):
            raise RuntimeError(f"NaN/Inf train_loss tại {exp_name} Epoch {epoch}")

        train_metrics = compute_regression_metrics(np.array(train_targets), np.array(train_preds))
        val_metrics, val_pred_df = _evaluate_zoom_fpn(model, val_loader, criterion, device, mean_gpu, std_gpu)

        ep_time = time.time() - ep_start
        elapsed = time.time() - t_start
        eta = (elapsed / epoch) * (epochs - epoch)

        history.append({
            "epoch": epoch,
            "lr_backbone": optimizer.param_groups[0]["lr"],
            "train_loss": round(train_loss, 4),
            "train_mae": train_metrics["mae"],
            "val_loss": val_metrics["loss"],
            "val_mae": val_metrics["mae"],
            "val_geom_mae": val_metrics["geom_mae"],
            "val_mre_384_px": val_metrics["mre_384_px"],
            "val_curv_acc_pct": val_metrics["curv_acc_pct"],
            "val_rmse": val_metrics["rmse"],
            "val_within_5deg": val_metrics["within_5deg_pct"],
            "epoch_time_s": round(ep_time, 2),
        })

        flag = ""
        if val_metrics["mae"] < best_val_mae:
            best_val_mae = val_metrics["mae"]
            best_metrics = val_metrics.copy()
            best_metrics["best_epoch"] = epoch
            best_pred_df = val_pred_df.copy()
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save({
                "epoch": epoch,
                "backbone": backbone,
                "fpn_dim": 128,
                "num_landmarks": 23,
                "num_classes": 4,
                "model_state_dict": model.state_dict(),
                "val_metrics": best_metrics,
            }, ckpt_path)
            flag = " [BEST SAVED]"
        else:
            epochs_no_improve += 1

        print(
            f"[{datetime.now().strftime('%H:%M:%S')}] Ep {epoch:02d}/{epochs:02d} ({ep_time:5.2f}s | Elapsed {format_duration(elapsed)} | ETA {format_duration(eta)}) | "
            f"TrMAE: {train_metrics['mae']:.2f}° | ValFus: {val_metrics['mae']:.2f}° | Geom: {val_metrics['geom_mae']:.2f}° | "
            f"MRE384: {val_metrics['mre_384_px']:.2f}px | Curv: {val_metrics['curv_acc_pct']:.1f}% | <=5°: {val_metrics['within_5deg_pct']:.1f}%{flag}",
            flush=True,
        )
        if epochs_no_improve >= patience:
            print(f"[EARLY STOPPING] Dừng tại Epoch {epoch}.", flush=True)
            break

    total_time = time.time() - t_start
    end_dt = datetime.now()
    history_df = pd.DataFrame(history)
    history_df.to_csv(hist_csv, index=False)
    best_pred_df.to_csv(preds_csv, index=False)

    best_metrics.update({
        "experiment": exp_name,
        "backbone": backbone,
        "loss_fn": "cascade_multitask_lds",
        "epochs_run": len(history),
        "best_epoch": best_epoch,
        "train_time_s": round(total_time, 2),
        "avg_epoch_s": round(total_time / len(history), 2),
        "start_time": start_dt.strftime("%H:%M:%S"),
        "end_time": end_dt.strftime("%H:%M:%S"),
    })
    with open(meta_json, "w", encoding="utf-8") as f:
        json.dump(best_metrics, f, ensure_ascii=False, indent=2)

    del model, optimizer, scheduler, scaler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return best_metrics, history_df, best_pred_df


def predict_zoom_fpn_with_tta(
    ckpt_path: str,
    backbone: str,
    loader: DataLoader,
    device: torch.device,
    angles: tuple = (0.0, -3.0, 3.0),
) -> dict:
    """
    Suy luận TTA-3 chỉ từ ảnh RoI trên Val / Test cho CascadeZoomAnatFPN.
    Quy đổi đầy đủ coords_roi -> coords_384 và kp_spread_384_px chính xác theo roi_box.
    """
    mean_gpu = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_gpu = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1)

    model = CascadeZoomAnatFPN(backbone_name=backbone, pretrained=False, fpn_dim=128, num_landmarks=23, num_classes=4, dropout_rate=0.2).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)["model_state_dict"])
    model.eval()

    coords_roi_l, coords_384_l, spread_384_l, roi_boxes_l = [], [], [], []
    fusion_ang = [[] for _ in angles]
    geom_ang = [[] for _ in angles]
    c2c6_ang = [[] for _ in angles]
    prob_ang = [[] for _ in angles]

    with torch.no_grad():
        for images, target_dict, _ in loader:
            x01 = images.to(device, non_blocking=True, dtype=torch.float32).div_(255.0)
            roi_box_np = target_dict["roi_box"].numpy()
            if angles[0] == 0.0:
                roi_boxes_l.append(roi_box_np)

            for a_idx, ang in enumerate(angles):
                x_rot = rotate_tensor_batch(x01, ang)
                x_norm = x_rot.expand(-1, 3, -1, -1).sub(mean_gpu).div_(std_gpu)
                with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                    out = model(x_norm)
                fusion_ang[a_idx].extend(out["y_fusion"].float().cpu().numpy().tolist())
                geom_ang[a_idx].extend(out["y_geom"].float().cpu().numpy().tolist())
                c2c6_ang[a_idx].extend(out["y_c2c6"].float().cpu().numpy().tolist())
                prob_ang[a_idx].append(out["curv_probs"].float().cpu().numpy())

                if a_idx == 0:
                    c_roi = out["coords_roi"].float().cpu().numpy()
                    c_384 = _roi_to_384_np(c_roi, roi_box_np)
                    sp_roi = out["kp_spread_px"].float().cpu().numpy()
                    sp_384 = sp_roi * (roi_box_np[:, 2][:, None] / 384.0)
                    coords_roi_l.append(c_roi)
                    coords_384_l.append(c_384)
                    spread_384_l.append(sp_384)

    mat_fus = np.column_stack([np.array(p, dtype=np.float64) for p in fusion_ang])
    mat_geo = np.column_stack([np.array(p, dtype=np.float64) for p in geom_ang])
    mat_c26 = np.column_stack([np.array(p, dtype=np.float64) for p in c2c6_ang])
    probs_stack = np.stack([np.concatenate(p, axis=0) for p in prob_ang], axis=0)  # (A, N, 4)

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "coords_roi": np.concatenate(coords_roi_l, axis=0),
        "coords_384": np.concatenate(coords_384_l, axis=0),
        "kp_spread_384_px": np.concatenate(spread_384_l, axis=0),
        "roi_box": np.concatenate(roi_boxes_l, axis=0),
        "y_fusion_raw": mat_fus[:, 0],
        "y_fusion_tta": mat_fus.mean(axis=1),
        "sigma_tta_fusion": mat_fus.std(axis=1, ddof=0),
        "y_geom_raw": mat_geo[:, 0],
        "y_geom_tta": mat_geo.mean(axis=1),
        "y_c2c6_tta": mat_c26.mean(axis=1),
        "curv_probs_tta": probs_stack.mean(axis=0),  # (N, 4)
    }
