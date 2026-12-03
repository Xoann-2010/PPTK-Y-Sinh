# Table 13: 23-Landmark Anatomical Localization Evaluation on Independent Test Set (N=748)

| Model                     | Anatomical Subset                   |   N Images |   MRE (px) |   MedRE (px) |   SDR ≤2px (%) |   SDR ≤4px (%) |   SDR ≤6px (%) |   C2 Tilt MAE (°) |   C7 Tilt MAE (°) |
|:--------------------------|:------------------------------------|-----------:|-----------:|-------------:|---------------:|---------------:|---------------:|------------------:|------------------:|
| ResNet-34-AnatFPN         | All 23 Landmarks (Overall)          |        748 |      1.468 |        1.165 |          82.86 |          98.13 |          99.16 |             1.766 |             1.898 |
| ResNet-34-AnatFPN         | C2 Region (0,1,4)                   |        748 |      1.429 |        1.129 |          83.91 |          98.4  |          99.29 |             1.766 |             1.898 |
| ResNet-34-AnatFPN         | C3-C5 Mid-Cervical (5..16)          |        748 |      1.457 |        1.179 |          82.89 |          98.46 |          99.28 |             1.766 |             1.898 |
| ResNet-34-AnatFPN         | C6 Region (17..20)                  |        748 |      1.423 |        1.12  |          84.46 |          98.33 |          99.23 |             1.766 |             1.898 |
| ResNet-34-AnatFPN         | C7 Region (2,3,21,22)               |        748 |      1.578 |        1.193 |          80.38 |          96.72 |          98.66 |             1.766 |             1.898 |
| ResNet-34-AnatFPN         | C7 Endplate | High C7 Vis           |        374 |      1.28  |        1.023 |          87.57 |          98.4  |          99.06 |             1.755 |             1.713 |
| ResNet-34-AnatFPN         | C7 Endplate | Low C7 Vis (Occluded) |        374 |      2.08  |        1.488 |          67.11 |          91.71 |          97.19 |             1.776 |             2.083 |
| ConvNeXt-Tiny-AnatFPN     | All 23 Landmarks (Overall)          |        748 |      1.485 |        1.208 |          81.07 |          98.05 |          99.29 |             1.758 |             1.833 |
| ConvNeXt-Tiny-AnatFPN     | C2 Region (0,1,4)                   |        748 |      1.368 |        1.127 |          84.31 |          98.44 |          99.42 |             1.758 |             1.833 |
| ConvNeXt-Tiny-AnatFPN     | C3-C5 Mid-Cervical (5..16)          |        748 |      1.488 |        1.23  |          80.53 |          98.3  |          99.4  |             1.758 |             1.833 |
| ConvNeXt-Tiny-AnatFPN     | C6 Region (17..20)                  |        748 |      1.455 |        1.181 |          83.05 |          98.2  |          99.4  |             1.758 |             1.833 |
| ConvNeXt-Tiny-AnatFPN     | C7 Region (2,3,21,22)               |        748 |      1.591 |        1.229 |          78.28 |          96.86 |          98.76 |             1.758 |             1.833 |
| ConvNeXt-Tiny-AnatFPN     | C7 Endplate | High C7 Vis           |        374 |      1.304 |        1.119 |          84.89 |          98.26 |          99.06 |             1.775 |             1.66  |
| ConvNeXt-Tiny-AnatFPN     | C7 Endplate | Low C7 Vis (Occluded) |        374 |      2.056 |        1.458 |          67.51 |          92.51 |          97.46 |             1.742 |             2.006 |
| Dual-AnatFPN (w_cnx=0.45) | All 23 Landmarks (Overall)          |        748 |      1.403 |        1.125 |          84.22 |          98.45 |          99.23 |             1.696 |             1.816 |
| Dual-AnatFPN (w_cnx=0.45) | C2 Region (0,1,4)                   |        748 |      1.308 |        1.041 |          86.85 |          98.84 |          99.29 |             1.696 |             1.816 |
| Dual-AnatFPN (w_cnx=0.45) | C3-C5 Mid-Cervical (5..16)          |        748 |      1.399 |        1.149 |          84.04 |          98.66 |          99.34 |             1.696 |             1.816 |
| Dual-AnatFPN (w_cnx=0.45) | C6 Region (17..20)                  |        748 |      1.38  |        1.104 |          85.63 |          98.66 |          99.36 |             1.696 |             1.816 |
| Dual-AnatFPN (w_cnx=0.45) | C7 Region (2,3,21,22)               |        748 |      1.513 |        1.146 |          81.38 |          97.33 |          98.73 |             1.696 |             1.816 |
| Dual-AnatFPN (w_cnx=0.45) | C7 Endplate | High C7 Vis           |        374 |      1.218 |        1     |          88.5  |          98.26 |          99.06 |             1.707 |             1.646 |
| Dual-AnatFPN (w_cnx=0.45) | C7 Endplate | Low C7 Vis (Occluded) |        374 |      1.987 |        1.376 |          70.45 |          93.85 |          97.19 |             1.685 |             1.985 |
