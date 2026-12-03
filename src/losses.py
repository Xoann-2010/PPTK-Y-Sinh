"""
Module Hàm mất mát cho bài toán hồi quy góc Cobb (Tuần 3 - Loss Ablation)
- MSE Loss        : phạt bậc hai, nhạy với ngoại lai
- L1 Loss         : phạt tuyến tính, tối ưu trực tiếp MAE
- Smooth L1 Loss  : bậc hai khi |e| < beta, tuyến tính khi |e| >= beta (beta = 2.0°)
- Wing Loss       : log-hóa vùng sai số nhỏ-trung bình (khuếch đại gradient), tuyến tính vùng lớn
                    (Feng et al., CVPR 2018), tham số w = 5.0°, epsilon = 1.0°

Toàn bộ loss được tính ở float32 (ngoài autocast) để ổn định số học khi dùng AMP.
"""

import math
import torch
import torch.nn as nn


class WingLoss(nn.Module):
    """
    Wing(x) = w * ln(1 + |x| / eps)        nếu |x| < w
            = |x| - C                      nếu |x| >= w
    với C = w - w * ln(1 + w / eps) để hàm liên tục tại |x| = w.
    """

    def __init__(self, w: float = 5.0, epsilon: float = 1.0):
        super().__init__()
        self.w = float(w)
        self.eps = float(epsilon)
        self.C = self.w - self.w * math.log(1.0 + self.w / self.eps)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = (pred.float() - target.float()).abs()
        loss = torch.where(diff < self.w, self.w * torch.log1p(diff / self.eps), diff - self.C)
        return loss.mean()


class _Float32Wrapper(nn.Module):
    """Ép tính loss ở float32 cho các loss chuẩn của PyTorch."""

    def __init__(self, loss_fn: nn.Module):
        super().__init__()
        self.loss_fn = loss_fn

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.loss_fn(pred.float(), target.float())


LOSS_DISPLAY_NAMES = {
    "mse": "MSE",
    "l1": "L1 (MAE)",
    "smooth_l1": "Smooth L1 (β=2°)",
    "wing": "Wing (w=5°, ε=1°)",
}


def get_loss_function(loss_name: str) -> nn.Module:
    name = loss_name.lower()
    if name == "mse":
        return _Float32Wrapper(nn.MSELoss())
    if name == "l1":
        return _Float32Wrapper(nn.L1Loss())
    if name == "smooth_l1":
        return _Float32Wrapper(nn.SmoothL1Loss(beta=2.0))
    if name == "wing":
        return WingLoss(w=5.0, epsilon=1.0)
    raise ValueError(f"Hàm loss chưa hỗ trợ: {loss_name}")
