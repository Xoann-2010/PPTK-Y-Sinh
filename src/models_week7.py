"""
Module Kiến trúc Thác Phóng đại Vùng Cột sống Gốc (CascadeZoomAnatFPN) & Hàm Mất Mát Tuần 7:
- Ghép CoordConv chuẩn hóa [-1, +1] tại mức 96x96 và nội suy phân giải cao lên 192x192 (stride = 2.0 px).
- DSNT 192x192 (float32) dự đoán 23 mốc xương tinh chỉnh và lượng giác bản đáy C2..C7.
- Đầu ra song song: Phân loại Hình thái Cột sống Cổ 4 lớp (Lordosis, Straight, S-shaped, Kyphosis)
  + Hồi quy Phần dư Cobb (y_fusion = y_geom + delta_res).
- Hàm mất mát CascadeAnatomicalLoss: tích hợp Relative Endplate Vector Loss (11 cặp) +
  Vertebral Center Chain & Ordering Penalty + KL Heatmap (192x192) + CrossEntropy 4 lớp.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


ENDPLATE_11_PAIRS = [
    (0, 1),    # C2 bottom
    (2, 3),    # C7 bottom
    (5, 6),    # C3 top
    (7, 8),    # C3 bottom
    (9, 10),   # C4 top
    (11, 12),  # C4 bottom
    (13, 14),  # C5 top
    (15, 16),  # C5 bottom
    (17, 18),  # C6 top
    (19, 20),  # C6 bottom
    (21, 22),  # C7 top
]


class CascadeZoomAnatFPN(nn.Module):
    """Mạng Cascade Stage-2 độ phân giải cao (stride=2 DSNT + CoordConv + 4-Class Morphology)."""

    def __init__(
        self,
        backbone_name: str = "convnext_tiny",
        pretrained: bool = True,
        fpn_dim: int = 128,
        num_landmarks: int = 23,
        num_classes: int = 4,
        dropout_rate: float = 0.2,
    ):
        super().__init__()
        self.backbone_name = backbone_name.lower()
        self.fpn_dim = int(fpn_dim)
        self.num_landmarks = int(num_landmarks)
        self.num_classes = int(num_classes)

        if self.backbone_name == "resnet34":
            weights = models.ResNet34_Weights.DEFAULT if pretrained else None
            base = models.resnet34(weights=weights)
            self.stem = nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool)
            self.stage1 = base.layer1
            self.stage2 = base.layer2
            self.stage3 = base.layer3
            self.stage4 = base.layer4
            self.avgpool = base.avgpool
            self.global_norm = nn.Identity()
            in_ch = (64, 128, 256, 512)
            g_dim = 512

        elif self.backbone_name == "convnext_tiny":
            weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
            base = models.convnext_tiny(weights=weights)
            self.stem = nn.Identity()
            self.stage1 = base.features[0:2]
            self.stage2 = base.features[2:4]
            self.stage3 = base.features[4:6]
            self.stage4 = base.features[6:8]
            self.avgpool = base.avgpool
            self.global_norm = base.classifier[0]
            in_ch = (96, 192, 384, 768)
            g_dim = 768

        else:
            raise ValueError(f"Backbone Week 7 chưa được hỗ trợ: {backbone_name}")

        self._backbone_modules = nn.ModuleList([
            self.stem, self.stage1, self.stage2, self.stage3, self.stage4, self.avgpool, self.global_norm
        ])

        self.lat1 = nn.Sequential(nn.Conv2d(in_ch[0], self.fpn_dim, 1, bias=False), nn.GroupNorm(16, self.fpn_dim), nn.GELU())
        self.lat2 = nn.Sequential(nn.Conv2d(in_ch[1], self.fpn_dim, 1, bias=False), nn.GroupNorm(16, self.fpn_dim), nn.GELU())
        self.lat3 = nn.Sequential(nn.Conv2d(in_ch[2], self.fpn_dim, 1, bias=False), nn.GroupNorm(16, self.fpn_dim), nn.GELU())
        self.lat4 = nn.Sequential(nn.Conv2d(in_ch[3], self.fpn_dim, 1, bias=False), nn.GroupNorm(16, self.fpn_dim), nn.GELU())

        # CoordConv 2 kênh [-1, +1] ở 96x96 + nâng độ phân giải lên 192x192 (stride = 2.0 px)
        lin = torch.linspace(-1.0, 1.0, 96, dtype=torch.float32)
        yy, xx = torch.meshgrid(lin, lin, indexing="ij")
        self.register_buffer("coord_grid_96", torch.stack([xx, yy], dim=0).unsqueeze(0))

        self.coord_conv = nn.Sequential(
            nn.Conv2d(self.fpn_dim + 2, self.fpn_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(16, self.fpn_dim),
            nn.GELU(),
        )
        self.up_refine = nn.Sequential(
            nn.Conv2d(self.fpn_dim, 96, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(16, 96),
            nn.GELU(),
        )
        self.hm_head = nn.Conv2d(96, self.num_landmarks, kernel_size=1)

        # Lưới DSNT 192x192 tâm (j + 0.5) * 2.0
        grid_1d = (torch.arange(192, dtype=torch.float32) + 0.5) * 2.0
        self.register_buffer("grid_x", grid_1d.view(1, 1, 1, 192))
        self.register_buffer("grid_y", grid_1d.view(1, 1, 192, 1))

        # Nhánh Đa nhiệm: Phân loại hình thái 4 lớp + Residual Fusion
        self.global_proj = nn.Sequential(
            nn.Linear(g_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(p=dropout_rate),
        )
        geom_dim = self.num_landmarks * 2 + 6 + 5  # 46 + 6 + 5 = 57
        shared_dim = 128 + geom_dim               # 185

        self.curv_head = nn.Sequential(
            nn.Linear(shared_dim, 64),
            nn.GELU(),
            nn.Dropout(p=0.15),
            nn.Linear(64, self.num_classes),
        )
        self.res_mlp = nn.Sequential(
            nn.Linear(shared_dim + self.num_classes, 64),
            nn.GELU(),
            nn.Dropout(p=0.10),
            nn.Linear(64, 1),
        )
        nn.init.zeros_(self.res_mlp[-1].weight)
        nn.init.zeros_(self.res_mlp[-1].bias)

        self._head_modules = nn.ModuleList([
            self.lat1, self.lat2, self.lat3, self.lat4,
            self.coord_conv, self.up_refine, self.hm_head,
            self.global_proj, self.curv_head, self.res_mlp,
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

        coord_b = self.coord_grid_96.expand(p1.size(0), -1, -1, -1).to(dtype=p1.dtype)
        p1_c = self.coord_conv(torch.cat([p1, coord_b], dim=1))
        p0_up = F.interpolate(p1_c, scale_factor=2, mode="bilinear", align_corners=False)
        hm_logits = self.hm_head(self.up_refine(p0_up))

        hm_f32 = hm_logits.float()
        B, K, H, W = hm_f32.shape
        log_probs = F.log_softmax(hm_f32.flatten(2), dim=-1).view(B, K, H, W)
        probs = log_probs.exp()

        pred_x = (probs * self.grid_x).sum(dim=(2, 3))
        pred_y = (probs * self.grid_y).sum(dim=(2, 3))
        coords_roi = torch.stack([pred_x, pred_y], dim=-1)

        var_x = (probs * (self.grid_x - pred_x.view(B, K, 1, 1)).pow(2)).sum(dim=(2, 3))
        var_y = (probs * (self.grid_y - pred_y.view(B, K, 1, 1)).pow(2)).sum(dim=(2, 3))
        kp_spread_px = torch.sqrt(var_x + var_y + 1e-4)

        a2 = self._endplate_angle(coords_roi, 0, 1)
        a3 = self._endplate_angle(coords_roi, 7, 8)
        a4 = self._endplate_angle(coords_roi, 11, 12)
        a5 = self._endplate_angle(coords_roi, 15, 16)
        a6 = self._endplate_angle(coords_roi, 19, 20)
        a7 = self._endplate_angle(coords_roi, 2, 3)

        y_geom = a2 - a7
        y_c2c6 = a2 - a6
        inter_seg = torch.stack([a2 - a3, a3 - a4, a4 - a5, a5 - a6, a6 - a7], dim=-1)

        c2_spread = 0.5 * (kp_spread_px[:, 0] + kp_spread_px[:, 1])
        c7_spread = 0.5 * (kp_spread_px[:, 2] + kp_spread_px[:, 3])

        geom_vec = torch.cat([
            ((coords_roi.detach() - 192.0) / 192.0).flatten(1),
            torch.stack([
                y_geom.detach() / 20.0,
                y_c2c6.detach() / 20.0,
                a2.detach() / 20.0,
                a7.detach() / 20.0,
                c2_spread.detach() / 10.0,
                c7_spread.detach() / 10.0,
            ], dim=-1),
            inter_seg.detach() / 10.0,
        ], dim=-1)

        shared_h = torch.cat([self.global_proj(g.float()), geom_vec], dim=-1)
        curv_logits = self.curv_head(shared_h)
        curv_probs = F.softmax(curv_logits, dim=-1)

        delta_res = self.res_mlp(torch.cat([shared_h, curv_probs.detach()], dim=-1)).squeeze(-1)
        y_fusion = y_geom + delta_res

        return {
            "y_fusion": y_fusion,
            "y_geom": y_geom,
            "y_c2c6": y_c2c6,
            "delta_res": delta_res,
            "a2": a2,
            "a7": a7,
            "a6": a6,
            "curv_logits": curv_logits,
            "curv_probs": curv_probs,
            "coords_roi": coords_roi,
            "kp_spread_px": kp_spread_px,
            "c2_spread_px": c2_spread,
            "c7_spread_px": c7_spread,
            "log_probs": log_probs,
        }


class CascadeAnatomicalLoss(nn.Module):
    """Hàm mất mát đa nhiệm Tuần 7 ở float32: góc + tọa độ + véc-tơ bản đáy + chuỗi đốt sống + KL 192 + 4 lớp hình thái."""

    def __init__(self, class_weights: torch.Tensor = None, hm_sigma_px: float = 5.0):
        super().__init__()
        self.hm_sigma_px = float(hm_sigma_px)

        grid_1d = (torch.arange(192, dtype=torch.float32) + 0.5) * 2.0
        self.register_buffer("grid_x", grid_1d.view(1, 1, 1, 192))
        self.register_buffer("grid_y", grid_1d.view(1, 1, 192, 1))

        w_kp = torch.ones(23, dtype=torch.float32)
        w_kp[0:4] = 2.2
        w_kp[19:23] = 1.5
        w_kp = w_kp / w_kp.mean()
        self.register_buffer("w_kp", w_kp)

        w_vec = torch.ones(len(ENDPLATE_11_PAIRS), dtype=torch.float32)
        w_vec[0:2] = 2.5
        w_vec = w_vec / w_vec.mean()
        self.register_buffer("w_vec", w_vec)

        if class_weights is not None:
            self.register_buffer("class_weights", class_weights.float())
        else:
            self.register_buffer("class_weights", torch.ones(4, dtype=torch.float32))

    @staticmethod
    def _vertebral_centers(coords: torch.Tensor) -> torch.Tensor:
        c2 = coords[:, [0, 1, 4], :].mean(dim=1)
        c3 = coords[:, [5, 6, 7, 8], :].mean(dim=1)
        c4 = coords[:, [9, 10, 11, 12], :].mean(dim=1)
        c5 = coords[:, [13, 14, 15, 16], :].mean(dim=1)
        c6 = coords[:, [17, 18, 19, 20], :].mean(dim=1)
        c7 = coords[:, [2, 3, 21, 22], :].mean(dim=1)
        return torch.stack([c2, c3, c4, c5, c6, c7], dim=1)  # (B, 6, 2)

    def forward(self, out: dict, target_dict: dict) -> tuple:
        cobb_gt = target_dict["cobb"].float()
        coords_gt = target_dict["coords_roi"].float()
        a2_gt = target_dict["a2"].float()
        a7_gt = target_dict["a7"].float()
        curv_gt = target_dict["curv_idx"].long()
        w_lds = target_dict["weight"].float()

        loss_fusion = (F.smooth_l1_loss(out["y_fusion"].float(), cobb_gt, beta=2.0, reduction="none") * w_lds).mean()
        loss_geom = (F.smooth_l1_loss(out["y_geom"].float(), cobb_gt, beta=2.0, reduction="none") * w_lds).mean()
        loss_a2 = (F.smooth_l1_loss(out["a2"].float(), a2_gt, beta=2.0, reduction="none") * w_lds).mean()
        loss_a7 = (F.smooth_l1_loss(out["a7"].float(), a7_gt, beta=2.0, reduction="none") * w_lds).mean()
        loss_endplate = 0.5 * (loss_a2 + loss_a7)

        coords_pr = out["coords_roi"].float()
        coord_elem = F.smooth_l1_loss(coords_pr, coords_gt, beta=1.5, reduction="none")
        loss_coord = (coord_elem * self.w_kp.view(1, 23, 1)).mean()

        # Relative Endplate Vector Loss trên 11 cặp trái-phải
        idx_l = [p[0] for p in ENDPLATE_11_PAIRS]
        idx_r = [p[1] for p in ENDPLATE_11_PAIRS]
        vec_pr = coords_pr[:, idx_r, :] - coords_pr[:, idx_l, :]
        vec_gt = coords_gt[:, idx_r, :] - coords_gt[:, idx_l, :]
        vec_elem = F.smooth_l1_loss(vec_pr, vec_gt, beta=1.2, reduction="none")
        loss_vec = (vec_elem * self.w_vec.view(1, 11, 1)).mean()

        # Vertebral Center Chain & Vertical Ordering Penalty
        cen_pr = self._vertebral_centers(coords_pr)
        cen_gt = self._vertebral_centers(coords_gt)
        chain_pr = cen_pr[:, 1:, :] - cen_pr[:, :-1, :]
        chain_gt = cen_gt[:, 1:, :] - cen_gt[:, :-1, :]
        loss_chain_step = F.smooth_l1_loss(chain_pr, chain_gt, beta=1.5)
        order_viol = F.relu((cen_pr[:, :-1, 1] + 6.0) - cen_pr[:, 1:, 1]).mean()
        loss_chain = loss_chain_step + 0.5 * order_viol

        # KL Heatmap trên 192x192
        gx = coords_gt[:, :, 0].unsqueeze(-1).unsqueeze(-1)
        gy = coords_gt[:, :, 1].unsqueeze(-1).unsqueeze(-1)
        dist_sq = (self.grid_x - gx).pow(2) + (self.grid_y - gy).pow(2)
        target_hm = torch.exp(-dist_sq / (2.0 * self.hm_sigma_px * self.hm_sigma_px))
        target_hm = target_hm / (target_hm.sum(dim=(2, 3), keepdim=True) + 1e-8)

        log_p = out["log_probs"].float()
        kl_map = target_hm * (torch.log(target_hm + 1e-8) - log_p)
        loss_hm = (kl_map.sum(dim=(2, 3)) * self.w_kp.view(1, 23)).mean()

        # Phân loại hình thái 4 lớp
        loss_curv = F.cross_entropy(
            out["curv_logits"].float(),
            curv_gt,
            weight=self.class_weights,
            label_smoothing=0.03,
        )

        total = (
            1.0 * loss_fusion
            + 0.6 * loss_geom
            + 0.4 * loss_endplate
            + 0.7 * loss_coord
            + 0.8 * loss_vec
            + 0.3 * loss_chain
            + 1.0 * loss_hm
            + 0.35 * loss_curv
        )
        comp = {
            "total": float(total.detach().item()),
            "fusion": float(loss_fusion.detach().item()),
            "coord": float(loss_coord.detach().item()),
            "vec": float(loss_vec.detach().item()),
            "chain": float(loss_chain.detach().item()),
            "curv": float(loss_curv.detach().item()),
        }
        return total, comp
