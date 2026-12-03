# Table 5: Subgroup Error Analysis on Validation Set (N=743)

| Model                            | Subgroup Category   | Subgroup       |   N |   MAE (°) |   RMSE (°) |   Median AE (°) |   Max Error (°) |   Bias (°) |   ≤ 3° (%) |   ≤ 5° (%) |
|:---------------------------------|:--------------------|:---------------|----:|----------:|-----------:|----------------:|----------------:|-----------:|-----------:|-----------:|
| ConvNeXt-Tiny (Smooth L1 (β=2°)) | Overall             | All Validation | 743 |    2.7541 |     3.5769 |          2.2206 |           17.39 |    -0.1838 |      62.85 |      84.66 |
| ConvNeXt-Tiny (Smooth L1 (β=2°)) | Curvature Type      | Straight       | 257 |    2.6864 |     3.4398 |          2.1525 |           10.15 |     0.1372 |      64.98 |      85.99 |
| ConvNeXt-Tiny (Smooth L1 (β=2°)) | Curvature Type      | Lordosis       | 264 |    2.8547 |     3.6903 |          2.36   |           17.39 |    -0.4988 |      60.98 |      84.09 |
| ConvNeXt-Tiny (Smooth L1 (β=2°)) | Curvature Type      | S-shaped       | 147 |    2.6393 |     3.6378 |          2.0078 |           12.16 |    -0.4716 |      66.67 |      84.35 |
| ConvNeXt-Tiny (Smooth L1 (β=2°)) | Curvature Type      | Kyphosis       |  75 |    2.8575 |     3.5116 |          2.4709 |            8.68 |     0.3893 |      54.67 |      82.67 |
| ConvNeXt-Tiny (Smooth L1 (β=2°)) | Clinical Status     | Symptomatic    | 721 |    2.7368 |     3.5574 |          2.2206 |           17.39 |    -0.185  |      63.11 |      85.16 |
| ConvNeXt-Tiny (Smooth L1 (β=2°)) | Clinical Status     | Asymptomatic   |  22 |    3.3205 |     4.1677 |          2.4549 |            9.2  |    -0.1433 |      54.55 |      68.18 |
| Ensemble (Weighted Opt)          | Overall             | All Validation | 743 |    2.6041 |     3.3273 |          2.146  |           11.79 |     0.0317 |      64.87 |      86.41 |
| Ensemble (Weighted Opt)          | Curvature Type      | Straight       | 257 |    2.4791 |     3.196  |          1.9717 |            9.89 |     0.2806 |      68.87 |      85.6  |
| Ensemble (Weighted Opt)          | Curvature Type      | Lordosis       | 264 |    2.7053 |     3.418  |          2.2525 |           10.09 |    -0.3733 |      61.74 |      86.36 |
| Ensemble (Weighted Opt)          | Curvature Type      | S-shaped       | 147 |    2.5983 |     3.3805 |          2.0739 |           11.79 |    -0.1958 |      66.67 |      87.07 |
| Ensemble (Weighted Opt)          | Curvature Type      | Kyphosis       |  75 |    2.6876 |     3.3397 |          2.5673 |            8.61 |     1.0507 |      58.67 |      88    |
| Ensemble (Weighted Opt)          | Clinical Status     | Symptomatic    | 721 |    2.5769 |     3.2919 |          2.1384 |           11.79 |     0.0395 |      65.33 |      86.82 |
| Ensemble (Weighted Opt)          | Clinical Status     | Asymptomatic   |  22 |    3.4971 |     4.33   |          3.0896 |            9.89 |    -0.222  |      50    |      72.73 |
