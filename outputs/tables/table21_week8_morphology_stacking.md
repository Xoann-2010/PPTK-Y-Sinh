# Table 21: Neuro-Biomechanical Meta-Stacking for 4-Class Cervical Morphology (Test N=748)

| Classification Method                          |   Test Acc (%) | 95% Boot CI (%)   |   Macro-F1 (%) |   Cohen Kappa |   Macro AUC (%) |   F1 Lordosis (%) |   F1 Straight (%) |   F1 S-shaped (%) |   F1 Kyphosis (%) |
|:-----------------------------------------------|---------------:|:------------------|---------------:|--------------:|----------------:|------------------:|------------------:|------------------:|------------------:|
| 1. Cobb-Only 1D Rule (Baseline)                |          65.11 | [61.63, 68.58]    |          54.23 |        0.481  |           85.08 |             79.44 |             69.12 |             12.15 |             56.2  |
| 2. W7 Stage-2 Dual-ZoomFPN CNN (TTA-3)         |          75.94 | [72.99, 78.74]    |          72.75 |        0.6595 |           92.15 |             85.88 |             79.85 |             47.55 |             77.71 |
| 3. W7 Geometric-12 Classifier (Val-only)       |          77.81 | [74.87, 80.62]    |          74.59 |        0.6793 |           91.61 |             87.68 |             80.65 |             43.15 |             86.9  |
| 4. W8 Rich Biomech-26 Ensemble (Train N=3,471) |          82.62 | [80.08, 85.16]    |          81.03 |        0.7511 |           96.06 |             89.3  |             84.92 |             61.48 |             88.44 |
| 5. W8 Neuro-Biomechanical Meta-Stacking (Raw)  |          82.75 | [80.08, 85.43]    |          81.34 |        0.7532 |           96.13 |             89.09 |             85.07 |             61.99 |             89.19 |
| 6. W8 Calibrated Meta-Stacking (Final)         |          83.02 | [80.35, 85.70]    |          81.58 |        0.7572 |           96.13 |             89.59 |             85.29 |             62.27 |             89.19 |
