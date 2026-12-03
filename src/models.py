"""
Module Kiến trúc Mô hình Hồi quy Học sâu (Deep Regression Architectures)
Hỗ trợ các backbone Baseline (ResNet-18, ResNet-34) cho Tuần 2
và các backbone nâng cao (ResNet-50, EfficientNetV2-S, ConvNeXt-Tiny) cho Tuần 3.
"""

import torch
import torch.nn as nn
import torchvision.models as models


class CervicalCobbRegressor(nn.Module):
    """Mô hình hồi quy liên tục góc Cobb C2-C7 từ ảnh X-quang cột sống cổ."""

    def __init__(self, backbone_name: str = "resnet18", pretrained: bool = True, dropout_rate: float = 0.2):
        super().__init__()
        self.backbone_name = backbone_name.lower()

        if self.backbone_name == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            base = models.resnet18(weights=weights)
            in_features = base.fc.in_features
            base.fc = nn.Identity()
            self.encoder = base

        elif self.backbone_name == "resnet34":
            weights = models.ResNet34_Weights.DEFAULT if pretrained else None
            base = models.resnet34(weights=weights)
            in_features = base.fc.in_features
            base.fc = nn.Identity()
            self.encoder = base

        elif self.backbone_name == "resnet50":
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            base = models.resnet50(weights=weights)
            in_features = base.fc.in_features
            base.fc = nn.Identity()
            self.encoder = base

        elif self.backbone_name == "efficientnet_v2_s":
            weights = models.EfficientNet_V2_S_Weights.DEFAULT if pretrained else None
            base = models.efficientnet_v2_s(weights=weights)
            in_features = base.classifier[1].in_features
            base.classifier = nn.Identity()
            self.encoder = base

        elif self.backbone_name == "convnext_tiny":
            weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
            base = models.convnext_tiny(weights=weights)
            in_features = base.classifier[2].in_features
            base.classifier[2] = nn.Identity()
            self.encoder = base

        else:
            raise ValueError(f"Backbone chưa được hỗ trợ: {backbone_name}")

        # Regression Head: xuất trực tiếp 1 giá trị thực liên tục (góc Cobb °)
        self.regressor = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate * 0.5),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.encoder(x)
        out = self.regressor(features)
        return out.squeeze(-1)
