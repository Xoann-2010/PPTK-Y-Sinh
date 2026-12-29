# Table 25D: Exact Multi-Class Interventional SHAP Ranking of All 26 Biomechanical Features (Test N=748)

|   Rank | Feature           | Group              |   Mean |SHAP| Overall |   |SHAP| Lordosis |   |SHAP| Straight |   |SHAP| S-shaped |   |SHAP| Kyphosis |
|-------:|:------------------|:-------------------|----------------------:|------------------:|------------------:|------------------:|------------------:|
|      1 | chord_dev_C5_pct  | G6_Chord_Sigmoid   |                1.9438 |            2.7238 |            0.5598 |            0.604  |            3.8876 |
|      2 | chord_dev_C4_pct  | G6_Chord_Sigmoid   |                1.5783 |            1.7284 |            0.1444 |            1.2839 |            3.1566 |
|      3 | chord_dev_C6_pct  | G6_Chord_Sigmoid   |                0.9565 |            0.9941 |            0.6948 |            0.2242 |            1.9131 |
|      4 | ishihara_idx_pct  | G6_Chord_Sigmoid   |                0.8572 |            1.2557 |            0.0472 |            0.4587 |            1.6672 |
|      5 | chord_dev_C3_pct  | G6_Chord_Sigmoid   |                0.5436 |            0.7055 |            0.661  |            0.4262 |            0.3817 |
|      6 | y_c2c6_pred       | G2_Surrogate_C2C6  |                0.3925 |            0.3549 |            0.1174 |            0.3127 |            0.7849 |
|      7 | y_cobb_pred       | G1_Global_Cobb     |                0.3107 |            0.0283 |            0.4352 |            0.1863 |            0.5932 |
|      8 | sigmoid_cross_idx | G6_Chord_Sigmoid   |                0.2631 |            0.5261 |            0.0488 |            0.3218 |            0.1555 |
|      9 | reg_opposition    | G5_Regional_Arches |                0.2514 |            0.3982 |            0.0256 |            0.5028 |            0.079  |
|     10 | max_seg_opp       | G5_Regional_Arches |                0.0859 |            0.0998 |            0.0719 |            0.1039 |            0.0678 |
|     11 | seg_C2_C3         | G4_InterSegmental  |                0.0728 |            0.1388 |            0.0068 |            0.0473 |            0.0983 |
|     12 | seg_C3_C4         | G4_InterSegmental  |                0.0602 |            0.0241 |            0.0608 |            0.0596 |            0.0964 |
|     13 | upper_arch_C2_C4  | G5_Regional_Arches |                0.054  |            0.1055 |            0.0371 |            0.0709 |            0.0026 |
|     14 | a3_centered       | G3_Endplate_Tilts  |                0.0478 |            0.0227 |            0.0391 |            0.0337 |            0.0956 |
|     15 | mid_arch_C3_C5    | G5_Regional_Arches |                0.0471 |            0.013  |            0.0422 |            0.039  |            0.0942 |
|     16 | a2_centered       | G3_Endplate_Tilts  |                0.042  |            0.0801 |            0.0251 |            0.0589 |            0.004  |
|     17 | geom_c2_c7        | G1_Global_Cobb     |                0.0395 |            0.0661 |            0.0266 |            0.0524 |            0.0129 |
|     18 | a5_centered       | G3_Endplate_Tilts  |                0.0345 |            0.004  |            0.0341 |            0.035  |            0.0651 |
|     19 | seg_C6_C7         | G4_InterSegmental  |                0.0331 |            0.0661 |            0.0321 |            0.0279 |            0.0061 |
|     20 | a4_centered       | G3_Endplate_Tilts  |                0.032  |            0.064  |            0.028  |            0.0339 |            0.0021 |
|     21 | a7_centered       | G3_Endplate_Tilts  |                0.0286 |            0.0376 |            0.0225 |            0.0346 |            0.0195 |
|     22 | geom_c2_c6        | G2_Surrogate_C2C6  |                0.0283 |            0.0408 |            0.0141 |            0.0424 |            0.0157 |
|     23 | seg_C4_C5         | G4_InterSegmental  |                0.0262 |            0.0458 |            0.0052 |            0.0014 |            0.0524 |
|     24 | seg_C5_C6         | G4_InterSegmental  |                0.0185 |            0.0177 |            0.0281 |            0.0089 |            0.0192 |
|     25 | a6_centered       | G3_Endplate_Tilts  |                0.0153 |            0.0135 |            0.0014 |            0.017  |            0.0291 |
|     26 | lower_arch_C4_C7  | G5_Regional_Arches |                0.0073 |            0.0003 |            0.0044 |            0.0103 |            0.0143 |
