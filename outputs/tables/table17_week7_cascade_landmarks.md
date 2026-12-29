# Table 17: Stage-1 vs. Stage-2 Native-RoI Zoom & Multi-Stage Cascade 23-Landmark Localization (Test N=748)

| Model                            | Anatomical Region         |   N |   MRE (px) |   MedRE (px) |   SDR ≤1.5px (%) |   SDR ≤2px (%) |   SDR ≤4px (%) |   C2 Tilt MAE (°) |   C7 Tilt MAE (°) |   C2–C6 MAE (°) |
|:---------------------------------|:--------------------------|----:|-----------:|-------------:|-----------------:|---------------:|---------------:|------------------:|------------------:|----------------:|
| W6 Stage-1 Dual-AnatFPN          | All 23 Landmarks          | 748 |      1.403 |        1.125 |            68.86 |          84.22 |          98.45 |             1.696 |             1.816 |           2.436 |
| W6 Stage-1 Dual-AnatFPN          | C2 Endplate (0,1)         | 748 |      1.211 |        0.973 |            78.21 |          90.71 |          98.86 |             1.696 |             1.816 |           2.436 |
| W6 Stage-1 Dual-AnatFPN          | C7 Endplate (2,3)         | 748 |      1.602 |        1.171 |            64.97 |          79.48 |          96.06 |             1.696 |             1.816 |           2.436 |
| W6 Stage-1 Dual-AnatFPN          | C7 Endplate | High C7 Vis | 374 |      1.218 |        1.001 |            75.53 |          88.5  |          98.26 |             1.707 |             1.646 |           2.503 |
| W6 Stage-1 Dual-AnatFPN          | C7 Endplate | Low C7 Vis  | 374 |      1.987 |        1.376 |            54.41 |          70.45 |          93.85 |             1.685 |             1.985 |           2.37  |
| W7 Stage-2 ResNet-34-ZoomFPN     | All 23 Landmarks          | 748 |      1.174 |        0.92  |            80.42 |          91.72 |          98.9  |             1.633 |             1.732 |           2.305 |
| W7 Stage-2 ResNet-34-ZoomFPN     | C2 Endplate (0,1)         | 748 |      0.986 |        0.8   |            86.76 |          95.25 |          99.2  |             1.633 |             1.732 |           2.305 |
| W7 Stage-2 ResNet-34-ZoomFPN     | C7 Endplate (2,3)         | 748 |      1.331 |        0.919 |            75.53 |          87.03 |          97.93 |             1.633 |             1.732 |           2.305 |
| W7 Stage-2 ResNet-34-ZoomFPN     | C7 Endplate | High C7 Vis | 374 |      1.028 |        0.779 |            85.16 |          94.39 |          99.47 |             1.686 |             1.607 |           2.384 |
| W7 Stage-2 ResNet-34-ZoomFPN     | C7 Endplate | Low C7 Vis  | 374 |      1.633 |        1.123 |            65.91 |          79.68 |          96.39 |             1.58  |             1.856 |           2.226 |
| W7 Stage-2 ConvNeXt-Tiny-ZoomFPN | All 23 Landmarks          | 748 |      1.24  |        0.948 |            78.16 |          89.95 |          98.64 |             1.593 |             1.713 |           2.328 |
| W7 Stage-2 ConvNeXt-Tiny-ZoomFPN | C2 Endplate (0,1)         | 748 |      1.058 |        0.828 |            86.43 |          94.65 |          99    |             1.593 |             1.713 |           2.328 |
| W7 Stage-2 ConvNeXt-Tiny-ZoomFPN | C7 Endplate (2,3)         | 748 |      1.409 |        0.972 |            73.13 |          84.49 |          97.13 |             1.593 |             1.713 |           2.328 |
| W7 Stage-2 ConvNeXt-Tiny-ZoomFPN | C7 Endplate | High C7 Vis | 374 |      1.094 |        0.84  |            82.75 |          93.45 |          98.8  |             1.589 |             1.518 |           2.373 |
| W7 Stage-2 ConvNeXt-Tiny-ZoomFPN | C7 Endplate | Low C7 Vis  | 374 |      1.724 |        1.153 |            63.5  |          75.53 |          95.45 |             1.596 |             1.907 |           2.282 |
| W7 Stage-2 Dual-ZoomFPN (w=0.40) | All 23 Landmarks          | 748 |      1.158 |        0.902 |            81.11 |          92.15 |          98.89 |             1.537 |             1.664 |           2.224 |
| W7 Stage-2 Dual-ZoomFPN (w=0.40) | C2 Endplate (0,1)         | 748 |      0.972 |        0.788 |            88.1  |          95.45 |          99.13 |             1.537 |             1.664 |           2.224 |
| W7 Stage-2 Dual-ZoomFPN (w=0.40) | C7 Endplate (2,3)         | 748 |      1.316 |        0.905 |            76.14 |          87.63 |          97.86 |             1.537 |             1.664 |           2.224 |
| W7 Stage-2 Dual-ZoomFPN (w=0.40) | C7 Endplate | High C7 Vis | 374 |      1.019 |        0.752 |            85.7  |          95.19 |          99.2  |             1.551 |             1.535 |           2.296 |
| W7 Stage-2 Dual-ZoomFPN (w=0.40) | C7 Endplate | Low C7 Vis  | 374 |      1.612 |        1.121 |            66.58 |          80.08 |          96.52 |             1.522 |             1.794 |           2.152 |
| W7 Multi-Stage Cascade Landmarks | All 23 Landmarks          | 748 |      1.16  |        0.902 |            81.04 |          92.16 |          98.9  |             1.535 |             1.662 |           2.223 |
| W7 Multi-Stage Cascade Landmarks | C2 Endplate (0,1)         | 748 |      0.974 |        0.787 |            87.77 |          95.39 |          99.13 |             1.535 |             1.662 |           2.223 |
| W7 Multi-Stage Cascade Landmarks | C7 Endplate (2,3)         | 748 |      1.317 |        0.904 |            75.94 |          87.63 |          97.86 |             1.535 |             1.662 |           2.223 |
| W7 Multi-Stage Cascade Landmarks | C7 Endplate | High C7 Vis | 374 |      1.02  |        0.754 |            85.96 |          95.05 |          99.2  |             1.55  |             1.532 |           2.296 |
| W7 Multi-Stage Cascade Landmarks | C7 Endplate | Low C7 Vis  | 374 |      1.613 |        1.128 |            65.91 |          80.21 |          96.52 |             1.521 |             1.792 |           2.151 |
