"""Từ điển & cấu hình phông chữ tiếng Việt dùng chung cho toàn bộ biểu đồ (Hình 1–29)."""

from __future__ import annotations

import matplotlib.pyplot as plt


CURV_VN = {
    "Lordosis": "Ưỡn cổ",
    "Straight": "Thẳng cổ",
    "S-shaped": "Cong chữ S",
    "Kyphosis": "Gù cổ",
}

SUBGROUP_VN = {
    "All Test": "Toàn tập kiểm thử",
    "All": "Toàn tập",
    "Lordosis": "Ưỡn cổ",
    "Straight": "Thẳng cổ",
    "S-shaped": "Cong chữ S",
    "Kyphosis": "Gù cổ",
    "High C7 Vis (≥Med)": "C7 rõ (≥ trung vị)",
    "Low C7 Vis (<Med)": "C7 che mờ (< trung vị)",
    "High C7 Vis": "C7 rõ",
    "Low C7 Vis": "C7 che mờ",
    "Symptomatic": "Có triệu chứng",
    "Asymptomatic": "Không triệu chứng",
    "Female": "Nữ giới",
    "Male": "Nam giới",
    "<30 yrs": "< 30 tuổi",
    "30-44 yrs": "30–44 tuổi",
    "45-59 yrs": "45–59 tuổi",
    "≥60 yrs": "≥ 60 tuổi",
}

MODEL_VN = {
    "MSE": "Hàm MSE",
    "MSE Loss": "Hàm MSE",
    "L1": "Hàm L1",
    "L1 Loss": "Hàm L1",
    "Smooth L1": "Hàm Smooth L1",
    "Smooth L1 Loss": "Hàm Smooth L1",
    "Wing": "Hàm Wing",
    "Wing Loss": "Hàm Wing",
    "ResNet-18 (MSE)": "ResNet-18 (Hàm MSE)",
    "ResNet-18 (L1)": "ResNet-18 (Hàm L1)",
    "ResNet-18 (Smooth L1)": "ResNet-18 (Smooth L1)",
    "ResNet-18 (Wing Loss)": "ResNet-18 (Hàm Wing)",
    "ResNet-34 (Smooth L1)": "ResNet-34 (Smooth L1)",
    "ResNet-50 (Smooth L1)": "ResNet-50 (Smooth L1)",
    "EfficientNetV2-S (Smooth L1)": "EfficientNetV2-S (Smooth L1)",
    "ConvNeXt-Tiny (Smooth L1)": "ConvNeXt-Tiny (Smooth L1)",
    "Equal-Weight Ensemble (5-Arch)": "Tổ hợp 5 mạng (Trọng số đều)",
    "Ensemble (Equal 5-Arch)": "Tổ hợp 5 mạng (Trọng số đều)",
    "Optimal Weighted Ensemble": "Tổ hợp 5 mạng (Tối ưu)",
    "Weighted Ensemble (5-Arch)": "Tổ hợp 5 mạng (Tối ưu)",
    "Ensemble (Weighted Opt)": "Tổ hợp 5 mạng (Tối ưu)",
    "Ensemble (Weighted + TTA-3)": "Tổ hợp 5 mạng (Tối ưu + TTA-3)",
}

MECHANISM_VN = {
    "Exact Anatomical Consensus": "Đồng thuận giải phẫu chuẩn xác",
    "Extreme Negative Tail + C7 Shoulder Occlusion": "Gù cổ cực trị + Vai che mờ đốt C7",
    "Focal-vs-Global Kyphosis Paradox + Occluded C7": "Gù cục bộ ngược dấu + Che mờ C7",
    "High-Lordosis Tail Shrinkage (Regression Dilution)": "Co đuôi ưỡn nặng (Hồi quy về trung bình)",
    "Low-Contrast C7 Endplate (Shoulder Overlap)": "Bản đáy C7 tương phản thấp (Bóng vai)",
    "Subtle Endplate Boundary / Morphological Ambiguity": "Ranh giới bản đáy mờ / Giao thoa hình thái",
}

FEATURE_VN = {
    "y_cobb_pred": "Góc dự đoán C2–C7 (°)",
    "y_c2c6_pred": "Góc dự đoán C2–C6 (°)",
    "geom_c2_c7": "Góc hình học C2–C7 (°)",
    "geom_c2_c6": "Góc hình học C2–C6 (°)",
    "a2_centered": "Độ nghiêng C2 chuẩn hóa (°)",
    "a3_centered": "Độ nghiêng C3 chuẩn hóa (°)",
    "a4_centered": "Độ nghiêng C4 chuẩn hóa (°)",
    "a5_centered": "Độ nghiêng C5 chuẩn hóa (°)",
    "a6_centered": "Độ nghiêng C6 chuẩn hóa (°)",
    "a7_centered": "Độ nghiêng C7 chuẩn hóa (°)",
    "seg_C2_C3": "Góc liên đốt C2–C3 (°)",
    "seg_C3_C4": "Góc liên đốt C3–C4 (°)",
    "seg_C4_C5": "Góc liên đốt C4–C5 (°)",
    "seg_C5_C6": "Góc liên đốt C5–C6 (°)",
    "seg_C6_C7": "Góc liên đốt C6–C7 (°)",
    "upper_arch_C2_C4": "Cung cổ trên C2–C4 (°)",
    "mid_arch_C3_C5": "Cung cổ giữa C3–C5 (°)",
    "lower_arch_C4_C7": "Cung cổ dưới C4–C7 (°)",
    "reg_opposition": "Độ đối nghịch uốn cong vùng",
    "max_seg_opp": "Đối nghịch liên đốt cực đại",
    "chord_dev_C3_pct": "Độ lệch dây cung C3 (%)",
    "chord_dev_C4_pct": "Độ lệch dây cung C4 (%)",
    "chord_dev_C5_pct": "Độ lệch dây cung C5 (%)",
    "chord_dev_C6_pct": "Độ lệch dây cung C6 (%)",
    "ishihara_idx_pct": "Chỉ số độ cong Ishihara (%)",
    "sigmoid_cross_idx": "Chỉ số giao cắt chữ S",
}


def apply_vn_mpl_style() -> None:
    """Áp dụng phông chữ hỗ trợ đầy đủ dấu tiếng Việt sau seaborn.set_theme."""
    plt.rcParams.update({
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Arial", "Calibri", "DejaVu Sans"],
        "axes.unicode_minus": False,
    })


def tr_curv(label: str) -> str:
    return CURV_VN.get(str(label), str(label))


def tr_subgroup(label: str) -> str:
    return SUBGROUP_VN.get(str(label), str(label))


def tr_model(label: str) -> str:
    s = str(label)
    if s in MODEL_VN:
        return MODEL_VN[s]
    s = s.replace("Wing Loss", "Hàm Wing").replace("Smooth L1", "Smooth L1")
    return s


def tr_mechanism(label: str) -> str:
    return MECHANISM_VN.get(str(label), str(label))


def tr_feature(label: str) -> str:
    return FEATURE_VN.get(str(label), str(label))


def tr_case_title(title: str) -> str:
    """Chuyển tiêu đề ca bệnh mẫu trong lưới ảnh X-quang sang tiếng Việt."""
    s = str(title)
    replacements = [
        ("Outlier #1:", "Ngoại lai #1:"),
        ("Outlier #2:", "Ngoại lai #2:"),
        ("Accurate Kyphosis:", "Ca gù cổ chuẩn:"),
        ("Accurate High-Lordosis:", "Ca ưỡn nặng chuẩn:"),
        ("Rep Lordosis:", "Mẫu Ưỡn cổ:"),
        ("Rep Straight:", "Mẫu Thẳng cổ:"),
        ("Rep S-shaped:", "Mẫu Cong chữ S:"),
        ("Rep Kyphosis:", "Mẫu Gù cổ:"),
        ("Hard Case:", "Ca khó:"),
    ]
    for k, v in replacements:
        s = s.replace(k, v)
    for k, v in CURV_VN.items():
        s = s.replace(f"({k})", f"({v})")
    return s
