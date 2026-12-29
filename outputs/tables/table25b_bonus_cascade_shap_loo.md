# Table 25B: Exact Interventional SHAP & Stage/Component Removal on Multi-Stage Cascade (Test N=748)

| Ablation Scenario                              | Weight / Group       |   Mean |SHAP| (°) |   Test MAE (°) |   ΔMAE vs Full (°) |   Test RMSE (°) |   Test ≤ 5° (%) |
|:-----------------------------------------------|:---------------------|------------------:|---------------:|-------------------:|----------------:|----------------:|
| 0. Full Multi-Stage Cascade (All 5 Components) | Sum = 1.0000         |            9.6166 |         2.1182 |             0      |          2.9186 |           93.45 |
| Drop Component: W11 Holistic (5-Arch)          | w=0.0455 removed     |            0.4187 |         2.121  |             0.0028 |          2.929  |           93.45 |
| Drop Component: W13 S1 ResNet-34-AnatFPN       | w=0.1375 removed     |            1.3039 |         2.1143 |            -0.0039 |          2.9219 |           93.45 |
| Drop Component: W13 S1 ConvNeXt-AnatFPN        | w=0.0933 removed     |            0.9084 |         2.1116 |            -0.0066 |          2.9226 |           93.45 |
| Drop Component: W14 S2 ResNet-34-ZoomFPN       | w=0.3554 removed     |            3.3853 |         2.1706 |             0.0524 |          2.9434 |           91.84 |
| Drop Component: W14 S2 ConvNeXt-ZoomFPN        | w=0.3683 removed     |            3.6003 |         2.1644 |             0.0462 |          2.9872 |           93.45 |
| Drop Entire Stage-2 Zoom (Only W11 + S1)       | Sum dropped w=0.7237 |            6.9856 |         2.3082 |             0.19   |          3.0642 |           90.78 |
| Drop Entire Stage-1 AnatFPN (Only W11 + S2)    | Sum dropped w=0.2308 |            2.2123 |         2.1035 |            -0.0147 |          2.9181 |           93.32 |
| Only Stage-2 Dual-ZoomFPN (Drop W11 & S1)      | Sum dropped w=0.2763 |            2.631  |         2.1198 |             0.0016 |          2.9532 |           93.05 |
