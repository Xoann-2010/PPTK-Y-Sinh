"""
Module Kiến trúc Đa nhiệm Giải phẫu (CervicalAnatomicalFPN) & Hàm Mất Mát Tuần 6:
- FPN (12x12 -> 24x24 -> 48x48 -> 96x96) + Differentiable Spatial Soft-Argmax (DSNT)
  dự đoán đồng thời 23 tọa độ mốc giải phẫu C2-C7 ở mức dưới điểm ảnh (384x384).
- Lượng giác bản đáy khả vi tính góc nghiêng C2, C6, C7 và góc Cobb hình học trắng (y_geom = a2 - a7).
- Nhánh Residual Fusion tách gradient (y_fusion = y_geom + delta_res) kết hợp đặc trưng toàn cục và hình học.
- Hàm mất mát LDSWeightedSmoothL1Loss (ICML 2021) & AnatomicalMultiTaskLoss tính toàn bộ ở float32.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class CervicalAnatomicalFPN(nn.Module):
    """Mạng hồi quy góc Cobb dẫn hướng 23 mốc giải phẫu với FPN + DSNT."""

    def __init__(
        self,
        backbone_name: str = "convnext_tiny",
        pretrained: bool = True,
        fpn_dim: int = 128,
        num_landmarks: int = 23,
        dropout_rate: float = 0.2,
    ):
        super().__init__()
        self.backbone_name = backbone_name.lower()
        self.fpn_dim = int(fpn_dim)
        self.num_landmarks = int(num_landmarks)

        if self.backbone_name == "resnet34":
            weights = models.ResNet34_Weights.DEFAULT if pretrained else None
            base = models.resnet34(weights=weights)
            self.stem = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
            self.stage1 = base.layer1   # (B, 64, 96, 96)
            self.stage2 = base.layer2   # (B, 128, 48, 48)
            self.stage3 = base.layer3   # (B, 256, 24, 24)
            self.stage4 = base.layer4   # (B, 512, 12, 12)
            self.avgpool = base.avgpool
            self.global_norm = nn.Identity()
            in_ch = (64, 128, 256, 512)
            g_dim = 512

        elif self.backbone_name == "convnext_tiny":
            weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
            base = models.convnext_tiny(weights=weights)
            self.stem = nn.Identity()
            self.stage1 = base.features[0:2]  # (B, 96, 96, 96)
            self.stage2 = base.features[2:4]  # (B, 192, 48, 48)
            self.stage3 = base.features[4:6]  # (B, 384, 24, 24)
            self.stage4 = base.features[6:8]  # (B, 768, 12, 12)
            self.avgpool = base.avgpool
            self.global_norm = base.classifier[0]  # LayerNorm2d((768,))
            in_ch = (96, 192, 384, 768)
            g_dim = 768

        else:
            raise ValueError(f"Backbone Week 6 chưa được hỗ trợ: {backbone_name}")

        self._backbone_modules = nn.ModuleList([
            self.stem, self.stage1, self.stage2, self.stage3, self.stage4, self.avgpool, self.global_norm
        ])

        # Tháp đặc trưng FPN đa tỷ lệ (tối đa tại stride 4 -> 96x96)
        self.lat1 = nn.Sequential(nn.Conv2d(in_ch[0], self.fpn_dim, kernel_size=1, bias=False), nn.GroupNorm(16, self.fpn_dim), nn.GELU())
        self.lat2 = nn.Sequential(nn.Conv2d(in_ch[1], self.fpn_dim, kernel_size=1, bias=False), nn.GroupNorm(16, self.fpn_dim), nn.GELU())
        self.lat3 = nn.Sequential(nn.Conv2d(in_ch[2], self.fpn_dim, kernel_size=1, bias=False), nn.GroupNorm(16, self.fpn_dim), nn.GELU())
        self.lat4 = nn.Sequential(nn.Conv2d(in_ch[3], self.fpn_dim, kernel_size=1, bias=False), nn.GroupNorm(16, self.fpn_dim), nn.GELU())

        self.refine = nn.Sequential(
            nn.Conv2d(self.fpn_dim, self.fpn_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(16, self.fpn_dim),
            nn.GELU(),
            nn.Conv2d(self.fpn_dim, self.fpn_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(16, self.fpn_dim),
            nn.GELU(),
        )
        self.hm_head = nn.Conv2d(self.fpn_dim, self.num_landmarks, kernel_size=1)

        # Lưới tọa độ DSNT chuẩn hóa về tâm pixel (j + 0.5) * 4.0 trong không gian 384x384
        grid_1d = (torch.arange(96, dtype=torch.float32) + 0.5) * 4.0
        self.register_buffer("grid_x", grid_1d.view(1, 1, 1, 96))
        self.register_buffer("grid_y", grid_1d.view(1, 1, 96, 1))

        # Nhánh hợp nhất phần dư tách gradient hình học
        self.global_proj = nn.Sequential(
            nn.Linear(g_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(p=dropout_rate),
        )
        geom_feat_dim = self.num_landmarks * 2 + 6
        self.res_mlp = nn.Sequential(
            nn.Linear(128 + geom_feat_dim, 64),
            nn.GELU(),
            nn.Dropout(p=dropout_rate * 0.5),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.res_mlp[-1].weight)
        nn.init.zeros_(self.res_mlp[-1].bias)

        self._head_modules = nn.ModuleList([
            self.lat1, self.lat2, self.lat3, self.lat4, self.refine, self.hm_head, self.global_proj, self.res_mlp
        ])

    def get_param_groups(self, lr_backbone: float, lr_head: float) -> list:
        backbone_params = [p for m in self._backbone_modules for p in m.parameters() if p.requires_grad]
        head_params = [p for m in self._head_modules for p in m.parameters() if p.requires_grad]
        return [
            {"params": backbone_params, "lr": float(lr_backbone)},
            {"params": head_params, "lr": float(lr_head)},
        ]

    @staticmethod
    def _endplate_angle(coords: torch.Tensor, idx_left: int, idx_right: int) -> torch.Tensor:
        dx = coords[:, idx_right, 0] - coords[:, idx_left, 0]
        dy = coords[:, idx_right, 1] - coords[:, idx_left, 1]
        dx_safe = F.softplus(dx - 4.0) + 4.0
        return torch.rad2deg(torch.atan2(dy, dx_safe))

    def forward(self, x: torch.Tensor) -> dict:
        h0 = self.stem(x)
        s1 = self.stage1(h0)
        s2 = self.stage2(s1)
        s3 = self.stage3(s2)
        s4 = self.stage4(s3)
        g = self.global_norm(self.avgpool(s4)).flatten(1)

        p4 = self.lat4(s4)
        p3 = self.lat3(s3) + F.interpolate(p4, scale_factor=2, mode="bilinear", align_corners=False)
        p2 = self.lat2(s2) + F.interpolate(p3, scale_factor=2, mode="bilinear", align_corners=False)
        p1 = self.lat1(s1) + F.interpolate(p2, scale_factor=2, mode="bilinear", align_corners=False)

        hm_logits = self.hm_head(self.refine(p1))

        # Ép hoàn toàn sang float32 cho phép tính DSNT và lượng giác để đảm bảo ổn định AMP
        hm_f32 = hm_logits.float()
        B, K, H, W = hm_f32.shape
        log_probs = F.log_softmax(hm_f32.flatten(2), dim=-1).view(B, K, H, W)
        probs = log_probs.exp()

        pred_x = (probs * self.grid_x).sum(dim=(2, 3))
        pred_y = (probs * self.grid_y).sum(dim=(2, 3))
        coords_384 = torch.stack([pred_x, pred_y], dim=-1)

        var_x = (probs * (self.grid_x - pred_x.view(B, K, 1, 1)).pow(2)).sum(dim=(2, 3))
        var_y = (probs * (self.grid_y - pred_y.view(B, K, 1, 1)).pow(2)).sum(dim=(2, 3))
        kp_spread_px = torch.sqrt(var_x + var_y + 1e-4)

        a2 = self._endplate_angle(coords_384, 0, 1)
        a7 = self._endplate_angle(coords_384, 2, 3)
        a6 = self._endplate_angle(coords_384, 19, 20)
        y_geom = a2 - a7
        y_c2c6 = a2 - a6

        c2_spread = 0.5 * (kp_spread_px[:, 0] + kp_spread_px[:, 1])
        c7_spread = 0.5 * (kp_spread_px[:, 2] + kp_spread_px[:, 3])

        geom_vec = torch.cat([
            ((coords_384.detach() - 192.0) / 192.0).flatten(1),
            torch.stack([
                y_geom.detach() / 20.0,
                y_c2c6.detach() / 20.0,
                a2.detach() / 20.0,
                a7.detach() / 20.0,
                c2_spread.detach() / 10.0,
                c7_spread.detach() / 10.0,
            ], dim=-1),
        ], dim=-1)

        g_proj = self.global_proj(g.float())
        delta_res = self.res_mlp(torch.cat([g_proj, geom_vec], dim=-1)).squeeze(-1)
        y_fusion = y_geom + delta_res

        return {
            "y_fusion": y_fusion,
            "y_geom": y_geom,
            "delta_res": delta_res,
            "a2": a2,
            "a7": a7,
            "a6": a6,
            "coords_384": coords_384,
            "kp_spread_px": kp_spread_px,
            "c2_spread_px": c2_spread,
            "c7_spread_px": c7_spread,
            "log_probs": log_probs,
        }


class LDSWeightedSmoothL1Loss(nn.Module):
    """Hàm mất mát Smooth L1 có trọng số mật độ nhãn LDS tính trên float32."""

    def __init__(self, beta: float = 2.0):
        super().__init__()
        self.beta = float(beta)

    def forward(self, pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor = None) -> torch.Tensor:
        elem = F.smooth_l1_loss(pred.float(), target.float(), beta=self.beta, reduction="none")
        if weight is not None:
            elem = elem * weight.float()
        return elem.mean()


class AnatomicalMultiTaskLoss(nn.Module):
    """Hàm mất mát đa nhiệm: Fusion Cobb + Geom Cobb + Endplate C2/C7 + 23 Landmarks Coord & KL Heatmap."""

    def __init__(self, beta_angle: float = 2.0, beta_coord: float = 2.0, hm_sigma_px: float = 6.0):
        super().__init__()
        self.beta_angle = float(beta_angle)
        self.beta_coord = float(beta_coord)
        self.hm_sigma_px = float(hm_sigma_px)

        grid_1d = (torch.arange(96, dtype=torch.float32) + 0.5) * 4.0
        self.register_buffer("grid_x", grid_1d.view(1, 1, 1, 96))
        self.register_buffer("grid_y", grid_1d.view(1, 1, 96, 1))

        # Ưu tiên gấp 2.2x bản đáy C2/C7 (mốc 0..3) và 1.5x C6 dưới / C7 trên (19..22)
        w_kp = torch.ones(23, dtype=torch.float32)
        w_kp[0:4] = 2.2
        w_kp[19:23] = 1.5
        w_kp = w_kp / w_kp.mean()
        self.register_buffer("w_kp", w_kp)

    def forward(self, out: dict, target_dict: dict) -> tuple:
        cobb_gt = target_dict["cobb"].float()
        coords_gt = target_dict["coords"].float()
        a2_gt = target_dict["a2"].float()
        a7_gt = target_dict["a7"].float()
        w_lds = target_dict["weight"].float()

        loss_fusion = (F.smooth_l1_loss(out["y_fusion"].float(), cobb_gt, beta=self.beta_angle, reduction="none") * w_lds).mean()
        loss_geom = (F.smooth_l1_loss(out["y_geom"].float(), cobb_gt, beta=self.beta_angle, reduction="none") * w_lds).mean()
        loss_a2 = (F.smooth_l1_loss(out["a2"].float(), a2_gt, beta=self.beta_angle, reduction="none") * w_lds).mean()
        loss_a7 = (F.smooth_l1_loss(out["a7"].float(), a7_gt, beta=self.beta_angle, reduction="none") * w_lds).mean()
        loss_endplate = 0.5 * (loss_a2 + loss_a7)

        # Mất mát tọa độ mốc giải phẫu (có trọng số ưu tiên bản đáy C2/C7)
        coord_elem = F.smooth_l1_loss(out["coords_384"].float(), coords_gt, beta=self.beta_coord, reduction="none")
        loss_coord = (coord_elem * self.w_kp.view(1, 23, 1)).mean()

        # Mất mát phân phối nhiệt Gaussian KL-divergence
        gx = coords_gt[:, :, 0].unsqueeze(-1).unsqueeze(-1)
        gy = coords_gt[:, :, 1].unsqueeze(-1).unsqueeze(-1)
        dist_sq = (self.grid_x - gx).pow(2) + (self.grid_y - gy).pow(2)
        target_hm = torch.exp(-dist_sq / (2.0 * self.hm_sigma_px * self.hm_sigma_px))
        target_hm = target_hm / (target_hm.sum(dim=(2, 3), keepdim=True) + 1e-8)

        log_p = out["log_probs"].float()
        kl_map = target_hm * (torch.log(target_hm + 1e-8) - log_p)
        kl_per_kp = kl_map.sum(dim=(2, 3))
        loss_hm = (kl_per_kp * self.w_kp.view(1, 23)).mean()

        total = (
            1.0 * loss_fusion
            + 0.6 * loss_geom
            + 0.4 * loss_endplate
            + 0.8 * loss_coord
            + 1.0 * loss_hm
        )
        comp = {
            "total": float(total.detach().item()),
            "fusion": float(loss_fusion.detach().item()),
            "geom": float(loss_geom.detach().item()),
            "endplate": float(loss_endplate.detach().item()),
            "coord": float(loss_coord.detach().item()),
            "hm": float(loss_hm.detach().item()),
        }
        return total, comp
