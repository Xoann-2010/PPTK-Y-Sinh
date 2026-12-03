# Table 9: Quantitative XAI Anatomical Localization Against 23 C2-C7 Landmarks (Test N=748)

| XAI Method                                     | Subgroup   |   N |   Pointing Game (%) |   C2-C7 Attention Share (%) |   C2-C7 ROI Area (%) |   ROI Enrichment (x) |
|:-----------------------------------------------|:-----------|----:|--------------------:|----------------------------:|---------------------:|---------------------:|
| ResNet-34 (Multi-Scale LayerCAM)               | All Test   | 748 |               88.64 |                       37.55 |                14.17 |                 2.68 |
| ResNet-34 (Multi-Scale LayerCAM)               | Straight   | 258 |               84.5  |                       34.74 |                13.95 |                 2.52 |
| ResNet-34 (Multi-Scale LayerCAM)               | Lordosis   | 264 |               98.48 |                       41.97 |                14.41 |                 2.95 |
| ResNet-34 (Multi-Scale LayerCAM)               | S-shaped   | 149 |               92.62 |                       38.11 |                14.28 |                 2.69 |
| ResNet-34 (Multi-Scale LayerCAM)               | Kyphosis   |  77 |               61.04 |                       30.76 |                13.86 |                 2.24 |
| ConvNeXt-Tiny (Eigen-CAM Stage 4)              | All Test   | 748 |              100    |                       40.95 |                14.17 |                 2.91 |
| ConvNeXt-Tiny (Eigen-CAM Stage 4)              | Straight   | 258 |              100    |                       40.46 |                13.95 |                 2.92 |
| ConvNeXt-Tiny (Eigen-CAM Stage 4)              | Lordosis   | 264 |              100    |                       41.63 |                14.41 |                 2.91 |
| ConvNeXt-Tiny (Eigen-CAM Stage 4)              | S-shaped   | 149 |              100    |                       41.18 |                14.28 |                 2.91 |
| ConvNeXt-Tiny (Eigen-CAM Stage 4)              | Kyphosis   |  77 |              100    |                       39.79 |                13.86 |                 2.88 |
| ConvNeXt-Tiny (Multi-Scale LayerCAM)           | All Test   | 748 |               99.6  |                       49.47 |                14.17 |                 3.53 |
| ConvNeXt-Tiny (Multi-Scale LayerCAM)           | Straight   | 258 |              100    |                       49.53 |                13.95 |                 3.59 |
| ConvNeXt-Tiny (Multi-Scale LayerCAM)           | Lordosis   | 264 |               99.62 |                       49.22 |                14.41 |                 3.45 |
| ConvNeXt-Tiny (Multi-Scale LayerCAM)           | S-shaped   | 149 |               99.33 |                       49.96 |                14.28 |                 3.54 |
| ConvNeXt-Tiny (Multi-Scale LayerCAM)           | Kyphosis   |  77 |               98.7  |                       49.16 |                13.86 |                 3.57 |
| Fused Dual-Backbone CAM (ConvNeXt + ResNet-34) | All Test   | 748 |               98.66 |                       45.95 |                14.17 |                 3.28 |
| Fused Dual-Backbone CAM (ConvNeXt + ResNet-34) | Straight   | 258 |               97.67 |                       45.03 |                13.95 |                 3.26 |
| Fused Dual-Backbone CAM (ConvNeXt + ResNet-34) | Lordosis   | 264 |              100    |                       47.38 |                14.41 |                 3.33 |
| Fused Dual-Backbone CAM (ConvNeXt + ResNet-34) | S-shaped   | 149 |               97.99 |                       46.67 |                14.28 |                 3.31 |
| Fused Dual-Backbone CAM (ConvNeXt + ResNet-34) | Kyphosis   |  77 |               98.7  |                       42.77 |                13.86 |                 3.11 |
