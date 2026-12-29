"""
Module Huấn luyện & Suy luận TTA cho Tuần 6:
- Paradigm I (LDS): Huấn luyện ConvNeXt-Tiny với LDSWeightedSmoothL1Loss (cân bằng đuôi phân bố).
- Paradigm II (Anatomical FPN): Huấn luyện ResNet-34-AnatFPN & ConvNeXt-Tiny-AnatFPN
  đa nhiệm (23 mốc DSNT + góc bản đáy C2/C7 + Cobb hình học + Residual Fusion).
- Suy luận TTA-3 (0°, -3°, +3°) cho cả mô hình Holistic LDS và AnatomicalFPN, chỉ dùng ảnh đầu vào.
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
import torch.nn.functional as F
from torch.utils.data import DataLoader

from metrics import compute_regression_metrics
from models import CervicalCobbRegressor
from models_week6 import (
    AnatomicalMultiTaskLoss,
    CervicalAnatomicalFPN,
    LDSWeightedSmoothL1Loss,
)
from train_baseline import format_duration, prepare_images_on_device, set_seed


def rotate_tensor_batch(x_gray: torch.Tensor, angle_deg: float) -> torch.Tensor:
    """Xoay batch tensor (B, 1, H, W) theo góc angle_deg để thực hiện TTA."""
    if abs(angle_deg) < 1e-6:
        return x_gray
    rad = np.deg2rad(-angle_deg)
    cos_a = float(np.cos(rad))
    sin_a = float(np.sin(rad))
    theta = torch.tensor([[cos_a, -sin_a, 0.0], [sin_a, cos_a, 0.0]], device=x_gray.device, dtype=x_gray.dtype)
    theta = theta.unsqueeze(0).expand(x_gray.size(0), -1, -1)
    grid = F.affine_grid(theta, x_gray.size(), align_corners=False)
    return F.grid_sample(x_gray, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def _evaluate_lds_holistic(model, loader, criterion, device, mean_gpu, std_gpu):
    model.eval()
    total_loss = 0.0
    all_targets, all_preds = [], []
    all_ids, all_curvs = [], []

    with torch.no_grad():
        for images, target_dict, meta in loader:
            images = prepare_images_on_device(images, device, mean_gpu, std_gpu)
            cobb_gt = target_dict["cobb"].to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                preds = model(images)
            loss = criterion(preds, cobb_gt, weight=None)
            total_loss += float(loss.item()) * images.size(0)
            all_targets.extend(cobb_gt.cpu().numpy().tolist())
            all_preds.extend(preds.float().cpu().numpy().tolist())
            all_ids.extend(meta["patient_id"])
            all_curvs.extend(meta["curvature_type"])

    y_true = np.array(all_targets, dtype=np.float64)
    y_pred = np.array(all_preds, dtype=np.float64)
    metrics = compute_regression_metrics(y_true, y_pred)
    metrics["loss"] = round(total_loss / len(loader.dataset), 4)

    err = y_pred - y_true
    pred_df = pd.DataFrame({
        "patient_id": all_ids,
        "curvature_type": all_curvs,
        "y_true": np.round(y_true, 4),
        "y_pred": np.round(y_pred, 4),
        "error": np.round(err, 4),
        "abs_error": np.round(np.abs(err), 4),
    })
    return metrics, pred_df


def train_lds_holistic_experiment(
    base_dir: str,
    train_ds,
    val_ds,
    backbone: str = "convnext_tiny",
    epochs: int = 18,
    batch_size: int = 16,
    grad_accum_steps: int = 2,
    lr: float = 2e-4,
    patience: int = 6,
    weight_decay: float = 1e-4,
    seed: int = 42,
    force_retrain: bool = False,
):
    """Huấn luyện hoặc nạp checkpoint ConvNeXt-Tiny với LDSWeightedSmoothL1Loss."""
    exp_name = f"{backbone}_lds"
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
            f"[REUSE W6] {exp_name:24s} | Best Ep {best_metrics['best_epoch']:02d}/{best_metrics['epochs_run']:02d} | "
            f"Val MAE: {best_metrics['mae']:.4f}° | <=5°: {best_metrics['within_5deg_pct']:.2f}%",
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
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    model = CervicalCobbRegressor(backbone_name=backbone, pretrained=True, dropout_rate=0.2).to(device)
    criterion = LDSWeightedSmoothL1Loss(beta=2.0).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler(enabled=(device.type == "cuda"))

    start_dt = datetime.now()
    print("\n" + "=" * 88, flush=True)
    print(f"[{start_dt.strftime('%Y-%m-%d %H:%M:%S')}] [HUẤN LUYỆN W6] {exp_name.upper()} (Batch={batch_size}x{grad_accum_steps}, LR={lr})", flush=True)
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
            cobb_gt = target_dict["cobb"].to(device, non_blocking=True)
            w_lds = target_dict["weight"].to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                preds = model(images)
            loss_raw = criterion(preds, cobb_gt, weight=w_lds)
            loss_scaled = loss_raw / grad_accum_steps
            scaler.scale(loss_scaled).backward()

            if ((batch_idx + 1) % grad_accum_steps == 0) or ((batch_idx + 1) == num_batches):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            running_loss += float(loss_raw.item()) * images.size(0)
            train_targets.extend(cobb_gt.detach().cpu().numpy().tolist())
            train_preds.extend(preds.detach().float().cpu().numpy().tolist())

        scheduler.step()
        train_loss = running_loss / len(train_ds)
        if not math.isfinite(train_loss):
            raise RuntimeError(f"NaN/Inf train_loss tại {exp_name} Epoch {epoch}")

        train_metrics = compute_regression_metrics(np.array(train_targets), np.array(train_preds))
        val_metrics, val_pred_df = _evaluate_lds_holistic(model, val_loader, criterion, device, mean_gpu, std_gpu)

        ep_time = time.time() - ep_start
        elapsed = time.time() - t_start
        eta = (elapsed / epoch) * (epochs - epoch)

        history.append({
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": round(train_loss, 4),
            "train_mae": train_metrics["mae"],
            "val_loss": val_metrics["loss"],
            "val_mae": val_metrics["mae"],
            "val_rmse": val_metrics["rmse"],
            "val_r2": val_metrics["r2"],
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
                "loss_name": "lds_smooth_l1",
                "model_state_dict": model.state_dict(),
                "val_metrics": best_metrics,
            }, ckpt_path)
            flag = " [BEST SAVED]"
        else:
            epochs_no_improve += 1

        print(
            f"[{datetime.now().strftime('%H:%M:%S')}] Ep {epoch:02d}/{epochs:02d} ({ep_time:5.2f}s | Elapsed {format_duration(elapsed)} | ETA {format_duration(eta)}) | "
            f"Train MAE: {train_metrics['mae']:.2f}° | Val MAE: {val_metrics['mae']:.2f}° | <=5°: {val_metrics['within_5deg_pct']:.1f}%{flag}",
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
        "loss_fn": "lds_smooth_l1",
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


def _evaluate_anatomical_fpn(model, loader, criterion, device, mean_gpu, std_gpu):
    model.eval()
    total_loss = 0.0
    all_targets, all_fusion, all_geom = [], [], []
    all_a2, all_a7, all_c2sp, all_c7sp = [], [], [], []
    all_mre_per_sample = []
    all_ids, all_curvs = [], []

    with torch.no_grad():
        for images, target_dict, meta in loader:
            images = prepare_images_on_device(images, device, mean_gpu, std_gpu)
            t_gpu = {k: v.to(device, non_blocking=True) for k, v in target_dict.items()}
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                out = model(images)
            loss, _ = criterion(out, t_gpu)
            total_loss += float(loss.item()) * images.size(0)

            coords_pred = out["coords_384"].detach().cpu().numpy()
            coords_gt = target_dict["coords"].numpy()
            dists = np.linalg.norm(coords_pred - coords_gt, axis=-1)  # (B, 23)
            all_mre_per_sample.extend(dists.mean(axis=1).tolist())

            all_targets.extend(target_dict["cobb"].numpy().tolist())
            all_fusion.extend(out["y_fusion"].detach().float().cpu().numpy().tolist())
            all_geom.extend(out["y_geom"].detach().float().cpu().numpy().tolist())
            all_a2.extend(out["a2"].detach().float().cpu().numpy().tolist())
            all_a7.extend(out["a7"].detach().float().cpu().numpy().tolist())
            all_c2sp.extend(out["c2_spread_px"].detach().float().cpu().numpy().tolist())
            all_c7sp.extend(out["c7_spread_px"].detach().float().cpu().numpy().tolist())
            all_ids.extend(meta["patient_id"])
            all_curvs.extend(meta["curvature_type"])

    y_true = np.array(all_targets, dtype=np.float64)
    y_fus = np.array(all_fusion, dtype=np.float64)
    y_geo = np.array(all_geom, dtype=np.float64)

    metrics = compute_regression_metrics(y_true, y_fus)
    geom_metrics = compute_regression_metrics(y_true, y_geo)
    metrics["geom_mae"] = geom_metrics["mae"]
    metrics["mre_px"] = round(float(np.mean(all_mre_per_sample)), 4)
    metrics["loss"] = round(total_loss / len(loader.dataset), 4)

    err = y_fus - y_true
    pred_df = pd.DataFrame({
        "patient_id": all_ids,
        "curvature_type": all_curvs,
        "y_true": np.round(y_true, 4),
        "y_pred": np.round(y_fus, 4),
        "y_geom": np.round(y_geo, 4),
        "a2_pred": np.round(all_a2, 4),
        "a7_pred": np.round(all_a7, 4),
        "mre_px": np.round(all_mre_per_sample, 4),
        "c2_spread_px": np.round(all_c2sp, 4),
        "c7_spread_px": np.round(all_c7sp, 4),
        "error": np.round(err, 4),
        "abs_error": np.round(np.abs(err), 4),
    })
    return metrics, pred_df


def train_anatomical_fpn_experiment(
    base_dir: str,
    train_ds,
    val_ds,
    backbone: str = "resnet34",
    epochs: int = 25,
    batch_size: int = 32,
    grad_accum_steps: int = 1,
    lr_backbone: float = 2.5e-4,
    lr_head: float = 7.5e-4,
    patience: int = 8,
    weight_decay: float = 1e-4,
    seed: int = 42,
    force_retrain: bool = False,
):
    """Huấn luyện hoặc nạp checkpoint CervicalAnatomicalFPN chọn theo Val Fusion MAE."""
    exp_name = f"{backbone}_anat_fpn"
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
            f"[REUSE W6] {exp_name:24s} | Best Ep {best_metrics['best_epoch']:02d}/{best_metrics['epochs_run']:02d} | "
            f"Val Fusion MAE: {best_metrics['mae']:.4f}° (Geom {best_metrics['geom_mae']:.4f}°, MRE {best_metrics['mre_px']:.2f}px)",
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
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))

    model = CervicalAnatomicalFPN(backbone_name=backbone, pretrained=True, fpn_dim=128, num_landmarks=23, dropout_rate=0.2).to(device)
    criterion = AnatomicalMultiTaskLoss().to(device)
    optimizer = torch.optim.AdamW(model.get_param_groups(lr_backbone, lr_head), weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler(enabled=(device.type == "cuda"))

    start_dt = datetime.now()
    print("\n" + "=" * 88, flush=True)
    print(
        f"[{start_dt.strftime('%Y-%m-%d %H:%M:%S')}] [HUẤN LUYỆN W6] {exp_name.upper()} "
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
        val_metrics, val_pred_df = _evaluate_anatomical_fpn(model, val_loader, criterion, device, mean_gpu, std_gpu)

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
            "val_mre_px": val_metrics["mre_px"],
            "val_rmse": val_metrics["rmse"],
            "val_r2": val_metrics["r2"],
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
                "model_state_dict": model.state_dict(),
                "val_metrics": best_metrics,
            }, ckpt_path)
            flag = " [BEST SAVED]"
        else:
            epochs_no_improve += 1

        print(
            f"[{datetime.now().strftime('%H:%M:%S')}] Ep {epoch:02d}/{epochs:02d} ({ep_time:5.2f}s | Elapsed {format_duration(elapsed)} | ETA {format_duration(eta)}) | "
            f"Train MAE: {train_metrics['mae']:.2f}° | Val Fusion: {val_metrics['mae']:.2f}° | Geom: {val_metrics['geom_mae']:.2f}° | "
            f"MRE: {val_metrics['mre_px']:.2f}px | <=5°: {val_metrics['within_5deg_pct']:.1f}%{flag}",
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
        "loss_fn": "anat_multitask_lds",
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


def predict_holistic_with_tta(
    ckpt_path: str,
    backbone: str,
    loader: DataLoader,
    device: torch.device,
    angles: tuple = (0.0, -3.0, 3.0),
) -> dict:
    """Suy luận TTA-3 cho mô hình hồi quy toàn ảnh (ConvNeXt-Tiny-LDS)."""
    mean_gpu = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_gpu = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1)

    model = CervicalCobbRegressor(backbone_name=backbone, pretrained=False, dropout_rate=0.2).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)["model_state_dict"])
    model.eval()

    per_ang = [[] for _ in angles]
    with torch.no_grad():
        for images, _, _ in loader:
            x01 = images.to(device, non_blocking=True, dtype=torch.float32).div_(255.0)
            for a_idx, ang in enumerate(angles):
                x_rot = rotate_tensor_batch(x01, ang)
                x_norm = x_rot.expand(-1, 3, -1, -1).sub(mean_gpu).div_(std_gpu)
                with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                    p = model(x_norm)
                per_ang[a_idx].extend(p.float().cpu().numpy().tolist())

    mat = np.column_stack([np.array(p, dtype=np.float64) for p in per_ang])
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "y_raw": mat[:, 0],
        "y_tta": mat.mean(axis=1),
        "sigma_tta": mat.std(axis=1, ddof=0),
    }


def predict_anatomical_fpn_with_tta(
    ckpt_path: str,
    backbone: str,
    loader: DataLoader,
    device: torch.device,
    angles: tuple = (0.0, -3.0, 3.0),
) -> dict:
    """
    Suy luận chỉ từ ảnh X-quang (không dùng nhãn JSON) với TTA-3 cho CervicalAnatomicalFPN.
    - Trích coords_384, kp_spread_px, a2, a7 tại góc chuẩn 0.0°.
    - Trích trung bình TTA-3 và độ lệch chuẩn TTA cho cả y_geom và y_fusion.
    """
    mean_gpu = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_gpu = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1)

    model = CervicalAnatomicalFPN(backbone_name=backbone, pretrained=False, fpn_dim=128, num_landmarks=23, dropout_rate=0.2).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)["model_state_dict"])
    model.eval()

    coords_list, spread_list, a2_list, a7_list = [], [], [], []
    fusion_ang = [[] for _ in angles]
    geom_ang = [[] for _ in angles]

    with torch.no_grad():
        for images, _, _ in loader:
            x01 = images.to(device, non_blocking=True, dtype=torch.float32).div_(255.0)
            for a_idx, ang in enumerate(angles):
                x_rot = rotate_tensor_batch(x01, ang)
                x_norm = x_rot.expand(-1, 3, -1, -1).sub(mean_gpu).div_(std_gpu)
                with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                    out = model(x_norm)
                fusion_ang[a_idx].extend(out["y_fusion"].float().cpu().numpy().tolist())
                geom_ang[a_idx].extend(out["y_geom"].float().cpu().numpy().tolist())
                if a_idx == 0:
                    coords_list.append(out["coords_384"].float().cpu().numpy())
                    spread_list.append(out["kp_spread_px"].float().cpu().numpy())
                    a2_list.extend(out["a2"].float().cpu().numpy().tolist())
                    a7_list.extend(out["a7"].float().cpu().numpy().tolist())

    mat_fus = np.column_stack([np.array(p, dtype=np.float64) for p in fusion_ang])
    mat_geo = np.column_stack([np.array(p, dtype=np.float64) for p in geom_ang])

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "coords_384": np.concatenate(coords_list, axis=0),
        "kp_spread_px": np.concatenate(spread_list, axis=0),
        "a2_pred": np.array(a2_list, dtype=np.float64),
        "a7_pred": np.array(a7_list, dtype=np.float64),
        "y_fusion_raw": mat_fus[:, 0],
        "y_fusion_tta": mat_fus.mean(axis=1),
        "sigma_tta_fusion": mat_fus.std(axis=1, ddof=0),
        "y_geom_raw": mat_geo[:, 0],
        "y_geom_tta": mat_geo.mean(axis=1),
        "sigma_tta_geom": mat_geo.std(axis=1, ddof=0),
    }
