# Table 19A: Automated 4-Class Cervical Spine Curvature Diagnosis (Test N=748)

| Task / Method                                       |   Accuracy (%) |   Macro-F1 (%) |   Cohen Kappa |   Macro AUC (%) |   F1 Lordosis (%) |   F1 Straight (%) |   F1 S-shaped (%) |   F1 Kyphosis (%) |
|:----------------------------------------------------|---------------:|---------------:|--------------:|----------------:|------------------:|------------------:|------------------:|------------------:|
| 4-Class Morphology | Cobb-Only Rule (Baselines)     |          65.11 |          54.23 |        0.481  |           85.08 |             79.44 |             69.12 |             12.15 |             56.2  |
| 4-Class Morphology | Geometric Landmarks Classifier |          77.81 |          74.59 |        0.6793 |           91.62 |             87.68 |             80.65 |             43.15 |             86.9  |
| 4-Class Morphology | W7 Multi-Task Cascade (w=0.20) |          75.94 |          72.75 |        0.6595 |           92.15 |             85.88 |             79.85 |             47.55 |             77.71 |
