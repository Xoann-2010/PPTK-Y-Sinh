"""
Module Huấn luyện & Đánh giá Mô hình Hồi quy Học sâu (Tuần 2 & Tuần 3)
- Hỗ trợ Automatic Mixed Precision (AMP) trên GPU RTX, Gradient Accumulation, CosineAnnealingLR và Early Stopping.
- Tối ưu hóa truyền tải CPU -> GPU qua tensor uint8 và chuẩn hóa ImageNet trực tiếp trên GPU.
- Hiển thị đầy đủ thời gian thực (wall-clock timestamps), thời lượng mỗi epoch và ETA.
"""

import gc
import json
import math
import os
import time
import random
from datetime import datetime
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import CSXADataset
from models import CervicalCobbRegressor
from losses import get_loss_function
from metrics import compute_regression_metrics


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def format_duration(seconds: float) -> str:
    m, s = divmod(int(round(seconds)), 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h:02d}h {m:02d}m {s:02d}s"
    return f"{m:02d}m {s:02d}s"


def prepare_images_on_device(
    images: torch.Tensor,
    device: torch.device,
    mean_gpu: torch.Tensor = None,
    std_gpu: torch.Tensor = None,
) -> torch.Tensor:
    """Chuyển batch ảnh sang device và chuẩn hóa ImageNet trên GPU nếu đầu vào là uint8 (B, 1, H, W)."""
    if images.dtype == torch.uint8:
        if mean_gpu is None:
            mean_gpu = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).view(1, 3, 1, 1)
        if std_gpu is None:
            std_gpu = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1)
        x = images.to(device, non_blocking=True, dtype=torch.float32).div_(255.0)
        if x.shape[1] == 1:
            x = x.expand(-1, 3, -1, -1)
        return x.sub(mean_gpu).div_(std_gpu)
    return images.to(device, non_blocking=True)


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    mean_gpu: torch.Tensor = None,
    std_gpu: torch.Tensor = None,
):
    model.eval()
    total_loss = 0.0
    all_targets, all_preds = [], []
    all_ids, all_curvatures = [], []

    if mean_gpu is None:
        mean_gpu = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    if std_gpu is None:
        std_gpu = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1)

    with torch.no_grad():
        for images, targets, meta in loader:
            images = prepare_images_on_device(images, device, mean_gpu, std_gpu)
            targets = targets.to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                preds = model(images)
            loss = criterion(preds, targets)

            total_loss += loss.item() * images.size(0)
            all_targets.extend(targets.cpu().numpy().tolist())
            all_preds.extend(preds.float().cpu().numpy().tolist())
            all_ids.extend(meta["patient_id"])
            all_curvatures.extend(meta["curvature_type"])

    avg_loss = total_loss / len(loader.dataset)
    y_true_arr = np.array(all_targets, dtype=np.float64)
    y_pred_arr = np.array(all_preds, dtype=np.float64)
    metrics = compute_regression_metrics(y_true_arr, y_pred_arr)
    metrics["loss"] = round(avg_loss, 4)

    err_arr = y_pred_arr - y_true_arr
    pred_df = pd.DataFrame({
        "patient_id": all_ids,
        "curvature_type": all_curvatures,
        "y_true": np.round(y_true_arr, 4),
        "y_pred": np.round(y_pred_arr, 4),
        "error": np.round(err_arr, 4),
        "abs_error": np.round(np.abs(err_arr), 4),
    })
    return metrics, pred_df


def train_experiment(
    base_dir: str,
    backbone: str = "resnet18",
    loss_name: str = "smooth_l1",
    epochs: int = 25,
    batch_size: int = 32,
    lr: float = 3e-4,
    img_size: int = 384,
    patience: int = 8,
    num_workers: int = 0,
    seed: int = 42,
    train_ds: CSXADataset = None,
    val_ds: CSXADataset = None,
    grad_accum_steps: int = 1,
    weight_decay: float = 1e-4,
    exp_name_override: str = None,
):
    set_seed(seed)
    exp_name = exp_name_override if exp_name_override else f"{backbone}_{loss_name}"
    grad_accum_steps = max(1, int(grad_accum_steps))
    start_dt = datetime.now()
    start_ts_str = start_dt.strftime("%Y-%m-%d %H:%M:%S")

    print("\n" + "=" * 86, flush=True)
    print(f"[{start_ts_str}] [EXPERIMENT] Bắt đầu huấn luyện: {exp_name.upper()}", flush=True)
    print(
        f"  - Backbone: {backbone} | Loss: {loss_name} | ImgSize: {img_size} | "
        f"Epochs: {epochs} | Batch: {batch_size}x{grad_accum_steps} (eff={batch_size * grad_accum_steps}) | LR: {lr}",
        flush=True,
    )
    print("=" * 86, flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    print(
        f"[DEVICE] Thiết bị thực thi: {device}"
        + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""),
        flush=True,
    )

    mean_gpu = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std_gpu = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1)

    if train_ds is None or val_ds is None:
        img_dir = os.path.join(base_dir, "data", "raw", "datasets-PNG", "datasets-PNG")
        cache_dir = os.path.join(base_dir, "data", f"cache_{img_size}_clahe")
        train_csv = os.path.join(base_dir, "data", "processed", "train.csv")
        val_csv = os.path.join(base_dir, "data", "processed", "val.csv")
        train_ds = CSXADataset(train_csv, img_dir, img_size=img_size, is_train=True, use_clahe=True, cache_dir=cache_dir, preload_ram=True, return_uint8=True)
        val_ds = CSXADataset(val_csv, img_dir, img_size=img_size, is_train=False, use_clahe=True, cache_dir=cache_dir, preload_ram=True, return_uint8=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(num_workers > 0),
    )

    model = CervicalCobbRegressor(backbone_name=backbone, pretrained=True, dropout_rate=0.2).to(device)
    criterion = get_loss_function(loss_name)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler(enabled=(device.type == "cuda"))

    ckpt_dir = os.path.join(base_dir, "data", "raw", "checkpoints") if os.path.isdir(os.path.join(base_dir, "data", "raw", "checkpoints")) else os.path.join(base_dir, "outputs", "checkpoints")
    log_dir = os.path.join(base_dir, "outputs", "logs")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    best_val_mae = float("inf")
    best_metrics = None
    best_pred_df = None
    best_epoch = 0
    epochs_no_improve = 0
    history = []

    ckpt_path = os.path.join(ckpt_dir, f"best_{exp_name}.pth")
    start_train_time = time.time()
    num_batches = len(train_loader)

    for epoch in range(1, epochs + 1):
        ep_start = time.time()
        model.train()
        running_loss = 0.0
        train_targets, train_preds = [], []
        optimizer.zero_grad(set_to_none=True)

        for batch_idx, (images, targets, _) in enumerate(train_loader):
            images = prepare_images_on_device(images, device, mean_gpu, std_gpu)
            targets = targets.to(device, non_blocking=True)

            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                preds = model(images)
            loss_raw = criterion(preds, targets)
            loss_scaled = loss_raw / grad_accum_steps

            scaler.scale(loss_scaled).backward()

            if ((batch_idx + 1) % grad_accum_steps == 0) or ((batch_idx + 1) == num_batches):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            running_loss += loss_raw.item() * images.size(0)
            train_targets.extend(targets.detach().cpu().numpy().tolist())
            train_preds.extend(preds.detach().float().cpu().numpy().tolist())

        scheduler.step()

        train_loss = running_loss / len(train_ds)
        if not math.isfinite(train_loss):
            raise RuntimeError(f"Phát hiện giá trị loss bất thường ({train_loss}) tại {exp_name} Epoch {epoch}")

        train_metrics = compute_regression_metrics(np.array(train_targets), np.array(train_preds))
        val_metrics, val_pred_df = evaluate_model(model, val_loader, criterion, device, mean_gpu, std_gpu)

        if not math.isfinite(val_metrics["mae"]):
            raise RuntimeError(f"Phát hiện giá trị Val MAE bất thường tại {exp_name} Epoch {epoch}")

        ep_time = time.time() - ep_start
        elapsed_total = time.time() - start_train_time
        avg_ep_time = elapsed_total / epoch
        eta_sec = avg_ep_time * (epochs - epoch)
        now_str = datetime.now().strftime("%H:%M:%S")
        curr_lr = optimizer.param_groups[0]["lr"]

        row_log = {
            "epoch": epoch,
            "lr": curr_lr,
            "train_loss": round(train_loss, 4),
            "train_mae": train_metrics["mae"],
            "train_rmse": train_metrics["rmse"],
            "val_loss": val_metrics["loss"],
            "val_mae": val_metrics["mae"],
            "val_rmse": val_metrics["rmse"],
            "val_r2": val_metrics["r2"],
            "val_pearson_r": val_metrics["pearson_r"],
            "val_within_5deg": val_metrics["within_5deg_pct"],
            "epoch_time_s": round(ep_time, 2),
        }
        history.append(row_log)

        improved_flag = ""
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
                "loss_name": loss_name,
                "model_state_dict": model.state_dict(),
                "val_metrics": best_metrics,
            }, ckpt_path)
            improved_flag = " [BEST SAVED]"
        else:
            epochs_no_improve += 1

        print(
            f"[{now_str}] Epoch {epoch:02d}/{epochs:02d} ({ep_time:5.2f}s | Elapsed {format_duration(elapsed_total)} | ETA {format_duration(eta_sec)}) | "
            f"Train MAE: {train_metrics['mae']:.2f}° | Val MAE: {val_metrics['mae']:.2f}° | "
            f"R2: {val_metrics['r2']:.3f} | <=5°: {val_metrics['within_5deg_pct']:.1f}%{improved_flag}",
            flush=True,
        )

        if epochs_no_improve >= patience:
            print(f"[{datetime.now().strftime('%H:%M:%S')}] [EARLY STOPPING] Dừng sớm tại Epoch {epoch} (không cải thiện sau {patience} epochs).", flush=True)
            break

    total_time = time.time() - start_train_time
    end_dt = datetime.now()
    history_df = pd.DataFrame(history)
    history_csv = os.path.join(log_dir, f"history_{exp_name}.csv")
    preds_csv = os.path.join(log_dir, f"val_preds_{exp_name}.csv")
    meta_json = os.path.join(log_dir, f"meta_{exp_name}.json")

    history_df.to_csv(history_csv, index=False)
    best_pred_df.to_csv(preds_csv, index=False)

    best_metrics["experiment"] = exp_name
    best_metrics["backbone"] = backbone
    best_metrics["loss_fn"] = loss_name
    best_metrics["epochs_run"] = len(history)
    best_metrics["batch_size"] = batch_size
    best_metrics["grad_accum_steps"] = grad_accum_steps
    best_metrics["lr"] = lr
    best_metrics["start_time"] = start_dt.strftime("%H:%M:%S")
    best_metrics["end_time"] = end_dt.strftime("%H:%M:%S")
    best_metrics["train_time_s"] = round(total_time, 2)
    best_metrics["avg_epoch_s"] = round(total_time / len(history), 2)

    with open(meta_json, "w", encoding="utf-8") as f:
        json.dump(best_metrics, f, ensure_ascii=False, indent=2)

    print(
        f"[{end_dt.strftime('%H:%M:%S')}] [HOÀN THÀNH] {exp_name} | "
        f"Best Epoch: {best_epoch}/{len(history)} | Best Val MAE: {best_val_mae:.3f}° | "
        f"Thời gian thực: {format_duration(total_time)} ({total_time:.2f}s)",
        flush=True,
    )

    del model, optimizer, scheduler, scaler
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return best_metrics, history_df, best_pred_df
