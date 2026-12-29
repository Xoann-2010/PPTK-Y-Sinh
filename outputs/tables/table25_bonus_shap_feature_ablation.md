# Table 25A: Feature-Group Removal Ablation on 4-Class Cervical Morphology (HGB+MLP, Train -> Test N=748)

| Feature Ablation Setting                                |   N Features |   Test Acc (%) |   ΔAcc (%) |   Macro-F1 (%) |   ΔMacro-F1 (%) |   F1 S-shaped (%) |   ΔF1 S-shaped (%) |   Macro AUC (%) |   Kappa |
|:--------------------------------------------------------|-------------:|---------------:|-----------:|---------------:|----------------:|------------------:|-------------------:|----------------:|--------:|
| 0. Full 26 Biomech Features (Baseline)                  |           26 |          82.62 |       0    |          81.03 |            0    |             61.48 |               0    |           96.06 |  0.7511 |
| Drop G6: Chord Deviations, Ishihara & Sigmoid Cross (6) |           20 |          74.2  |      -8.42 |          70.06 |          -10.97 |             44.26 |             -17.23 |           92.91 |  0.6258 |
| Drop G5: Regional Arches C2–C4/C4–C7 & Opposition (5)   |           21 |          83.29 |       0.67 |          81.72 |            0.69 |             63    |               1.52 |           96.02 |  0.7609 |
| Drop G4: 5 Inter-Segmental Angles C2–C3..C6–C7 (5)      |           21 |          82.49 |      -0.13 |          80.86 |           -0.17 |             61.76 |               0.28 |           95.97 |  0.7492 |
| Drop G3: 6 Mean-Centered Endplate Tilts (6)             |           20 |          82.75 |       0.13 |          80.95 |           -0.08 |             60.61 |              -0.88 |           96    |  0.7526 |
| Drop G2: C2–C6 Surrogate Angle Features (2)             |           24 |          83.02 |       0.4  |          81.65 |            0.61 |             63.12 |               1.64 |           96.04 |  0.7587 |
| Drop G1: Global C2–C7 Cobb Angle Features (2)           |           24 |          82.75 |       0.13 |          81.28 |            0.25 |             61.82 |               0.34 |           96.08 |  0.7539 |
| Drop G5 + G6: No Inflection / No Chord Geometry (11)    |           15 |          74.47 |      -8.16 |          71.27 |           -9.76 |             45.16 |             -16.32 |           92.94 |  0.6312 |
| Only G1: Global C2–C7 Cobb Only (2 features)            |            2 |          66.58 |     -16.04 |          57.64 |          -23.4  |             17.82 |             -43.66 |           85.87 |  0.5086 |
