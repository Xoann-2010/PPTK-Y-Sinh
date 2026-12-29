"""
Script Thống kê Mô tả (EDA) và Tạo Bảng 1 (Table 1: Baseline Characteristics) chuẩn bài báo quốc tế
Xuất định dạng CSV, Markdown, và mã LaTeX cho Overleaf.
Đồng thời xuất các biểu đồ chất lượng cao (DPI 300) phục vụ báo cáo.
"""

import os
import pandas as pd
import numpy as np
import scipy.stats as stats
import matplotlib.pyplot as plt
import seaborn as sns

def compute_table1(full_dataset_path: str, output_tables_dir: str):
    df = pd.read_csv(full_dataset_path)

    # Thêm nhóm tuổi trước khi chia tách
    df["age_group"] = pd.cut(df["age"], bins=[0, 30, 50, 70, 120], labels=["<30", "30-49", "50-69", "≥70"])

    overall = df
    train = df[df["split"] == "train"]
    val = df[df["split"] == "val"]
    test = df[df["split"] == "test"]

    groups = [("Overall", overall), ("Train", train), ("Validation", val), ("Test", test)]

    rows = []

    def add_row(category, overall_val, train_val, val_val, test_val, p_val=""):
        rows.append({
            "Characteristic": category,
            f"Overall (N={len(overall)})": overall_val,
            f"Train (N={len(train)})": train_val,
            f"Validation (N={len(val)})": val_val,
            f"Test (N={len(test)})": test_val,
            "p-value": p_val
        })

    # 1. Tuổi (Age)
    f_stat, p_age = stats.f_oneway(train["age"], val["age"], test["age"])
    add_row(
        "Age (years), Mean ± SD",
        f"{overall['age'].mean():.1f} ± {overall['age'].std():.1f}",
        f"{train['age'].mean():.1f} ± {train['age'].std():.1f}",
        f"{val['age'].mean():.1f} ± {val['age'].std():.1f}",
        f"{test['age'].mean():.1f} ± {test['age'].std():.1f}",
        f"{p_age:.3f}" if p_age >= 0.001 else "<0.001"
    )

    add_row(
        "Age (years), Median (IQR) [Range]",
        f"{overall['age'].median():.0f} ({overall['age'].quantile(0.25):.0f}-{overall['age'].quantile(0.75):.0f}) [{overall['age'].min()}-{overall['age'].max()}]",
        f"{train['age'].median():.0f} ({train['age'].quantile(0.25):.0f}-{train['age'].quantile(0.75):.0f}) [{train['age'].min()}-{train['age'].max()}]",
        f"{val['age'].median():.0f} ({val['age'].quantile(0.25):.0f}-{val['age'].quantile(0.75):.0f}) [{val['age'].min()}-{val['age'].max()}]",
        f"{test['age'].median():.0f} ({test['age'].quantile(0.25):.0f}-{test['age'].quantile(0.75):.0f}) [{test['age'].min()}-{test['age'].max()}]",
        "-"
    )

    # Nhóm tuổi
    chi2_age, p_age_grp, _, _ = stats.chi2_contingency(pd.crosstab(df["age_group"], df["split"]))
    add_row("Age groups, n (%)", "", "", "", "", f"{p_age_grp:.3f}" if p_age_grp >= 0.001 else "<0.001")
    for ag in ["<30", "30-49", "50-69", "≥70"]:
        add_row(
            f"  {ag} years",
            f"{(overall['age_group'] == ag).sum()} ({(overall['age_group'] == ag).mean()*100:.1f}%)",
            f"{(train['age_group'] == ag).sum()} ({(train['age_group'] == ag).mean()*100:.1f}%)",
            f"{(val['age_group'] == ag).sum()} ({(val['age_group'] == ag).mean()*100:.1f}%)",
            f"{(test['age_group'] == ag).sum()} ({(test['age_group'] == ag).mean()*100:.1f}%)",
            "-"
        )

    # 2. Giới tính (Gender)
    chi2_gender, p_gender, _, _ = stats.chi2_contingency(pd.crosstab(df["gender"], df["split"]))
    add_row("Gender, n (%)", "", "", "", "", f"{p_gender:.3f}" if p_gender >= 0.001 else "<0.001")
    for g in ["Male", "Female"]:
        add_row(
            f"  {g}",
            f"{(overall['gender'] == g).sum()} ({(overall['gender'] == g).mean()*100:.1f}%)",
            f"{(train['gender'] == g).sum()} ({(train['gender'] == g).mean()*100:.1f}%)",
            f"{(val['gender'] == g).sum()} ({(val['gender'] == g).mean()*100:.1f}%)",
            f"{(test['gender'] == g).sum()} ({(test['gender'] == g).mean()*100:.1f}%)",
            "-"
        )

    # 3. Triệu chứng lâm sàng (Symptom)
    chi2_sym, p_sym, _, _ = stats.chi2_contingency(pd.crosstab(df["symptom"], df["split"]))
    add_row("Symptom status, n (%)", "", "", "", "", f"{p_sym:.3f}" if p_sym >= 0.001 else "<0.001")
    for s in ["Symptomatic", "Asymptomatic"]:
        add_row(
            f"  {s}",
            f"{(overall['symptom'] == s).sum()} ({(overall['symptom'] == s).mean()*100:.1f}%)",
            f"{(train['symptom'] == s).sum()} ({(train['symptom'] == s).mean()*100:.1f}%)",
            f"{(val['symptom'] == s).sum()} ({(val['symptom'] == s).mean()*100:.1f}%)",
            f"{(test['symptom'] == s).sum()} ({(test['symptom'] == s).mean()*100:.1f}%)",
            "-"
        )

    # 4. Phân loại độ cong cột sống (Curvature classification)
    chi2_cur, p_cur, _, _ = stats.chi2_contingency(pd.crosstab(df["curvature_type"], df["split"]))
    add_row("Cervical Curvature, n (%)", "", "", "", "", f"{p_cur:.3f}" if p_cur >= 0.001 else "<0.001")
    for c in ["Lordosis", "Straight", "Kyphosis", "S-shaped"]:
        add_row(
            f"  {c}",
            f"{(overall['curvature_type'] == c).sum()} ({(overall['curvature_type'] == c).mean()*100:.1f}%)",
            f"{(train['curvature_type'] == c).sum()} ({(train['curvature_type'] == c).mean()*100:.1f}%)",
            f"{(val['curvature_type'] == c).sum()} ({(val['curvature_type'] == c).mean()*100:.1f}%)",
            f"{(test['curvature_type'] == c).sum()} ({(test['curvature_type'] == c).mean()*100:.1f}%)",
            "-"
        )

    # 5. Góc Cobb C2-C7 (° - Biến định lượng liên tục)
    f_cobb, p_cobb = stats.f_oneway(train["cobb_angle"], val["cobb_angle"], test["cobb_angle"])
    add_row(
        "C2-C7 Cobb Angle (°), Mean ± SD",
        f"{overall['cobb_angle'].mean():.2f} ± {overall['cobb_angle'].std():.2f}",
        f"{train['cobb_angle'].mean():.2f} ± {train['cobb_angle'].std():.2f}",
        f"{val['cobb_angle'].mean():.2f} ± {val['cobb_angle'].std():.2f}",
        f"{test['cobb_angle'].mean():.2f} ± {test['cobb_angle'].std():.2f}",
        f"{p_cobb:.3f}" if p_cobb >= 0.001 else "<0.001"
    )

    add_row(
        "C2-C7 Cobb Angle (°), Median (IQR) [Range]",
        f"{overall['cobb_angle'].median():.2f} ({overall['cobb_angle'].quantile(0.25):.2f}-{overall['cobb_angle'].quantile(0.75):.2f}) [{overall['cobb_angle'].min():.1f}-{overall['cobb_angle'].max():.1f}]",
        f"{train['cobb_angle'].median():.2f} ({train['cobb_angle'].quantile(0.25):.2f}-{train['cobb_angle'].quantile(0.75):.2f}) [{train['cobb_angle'].min():.1f}-{train['cobb_angle'].max():.1f}]",
        f"{val['cobb_angle'].median():.2f} ({val['cobb_angle'].quantile(0.25):.2f}-{val['cobb_angle'].quantile(0.75):.2f}) [{val['cobb_angle'].min():.1f}-{val['cobb_angle'].max():.1f}]",
        f"{test['cobb_angle'].median():.2f} ({test['cobb_angle'].quantile(0.25):.2f}-{test['cobb_angle'].quantile(0.75):.2f}) [{test['cobb_angle'].min():.1f}-{test['cobb_angle'].max():.1f}]",
        "-"
    )

    table1_df = pd.DataFrame(rows)

    os.makedirs(output_tables_dir, exist_ok=True)
    csv_file = os.path.join(output_tables_dir, "table1_demographics.csv")
    md_file = os.path.join(output_tables_dir, "table1_demographics.md")
    tex_file = os.path.join(output_tables_dir, "table1_demographics.tex")

    table1_df.to_csv(csv_file, index=False)

    # Xuất Markdown
    with open(md_file, "w", encoding="utf-8") as f:
        f.write("# Table 1: Demographic and Clinical Characteristics of the CSXA Dataset\n\n")
        f.write(table1_df.to_markdown(index=False))
        f.write("\n\n*p-values denote comparison across Train, Validation, and Test cohorts using One-way ANOVA for continuous variables and Chi-square test for categorical variables. p > 0.05 indicates well-balanced split without statistical discrepancy.*\n")

    # Xuất LaTeX Table
    with open(tex_file, "w", encoding="utf-8") as f:
        f.write(table1_df.to_latex(index=False, caption="Baseline Demographic and Morphometric Characteristics of the CSXA Cohort", label="tab:table1"))

    print(f"[OK] Đã tạo Bảng 1 thành công tại:")
    print(f"    - CSV:  {csv_file}")
    print(f"    - MD:   {md_file}")
    print(f"    - TeX:  {tex_file}")

    return table1_df


from vn_plot_i18n import CURV_VN, apply_vn_mpl_style, tr_curv


def generate_visualizations(full_dataset_path: str, output_figures_dir: str):
    df = pd.read_csv(full_dataset_path)
    os.makedirs(output_figures_dir, exist_ok=True)

    sns.set_theme(style="whitegrid", font="sans-serif")
    apply_vn_mpl_style()
    palette = {"Lordosis": "#2b5c8f", "Straight": "#e07a5f", "Kyphosis": "#d62828", "S-shaped": "#81b29a"}
    palette_vn = {CURV_VN[k]: v for k, v in palette.items()}

    # Hình 1: Phân phối góc Cobb theo 4 nhóm hình thái độ cong
    plt.figure(figsize=(10, 6))
    for cur_type in ["Lordosis", "Straight", "Kyphosis", "S-shaped"]:
        subset = df[df["curvature_type"] == cur_type]
        sns.kdeplot(
            subset["cobb_angle"],
            label=f"{tr_curv(cur_type)} (TB = {subset['cobb_angle'].mean():.1f}°)",
            color=palette[cur_type],
            linewidth=2.5,
            fill=True,
            alpha=0.15,
        )

    plt.axvline(0, color="black", linestyle="--", alpha=0.7, label="Ngưỡng trung tính (0°)")
    plt.axvline(12, color="gray", linestyle=":", alpha=0.7, label="Ngưỡng ưỡn sinh lý (12°)")
    plt.title("Hình 1 (Tuần 8): Phân bố Góc Cobb C2–C7 theo 4 Nhóm Hình thái Cột sống Cổ", fontsize=12.8, weight="bold", pad=12)
    plt.xlabel("Góc Cobb C2–C7 (độ °)", fontsize=11)
    plt.ylabel("Mật độ xác suất", fontsize=11)
    plt.legend(frameon=True, facecolor="white", framealpha=0.9, loc="upper right")
    plt.tight_layout()
    fig1_path = os.path.join(output_figures_dir, "fig1_cobb_angle_distribution.png")
    plt.savefig(fig1_path, dpi=300)
    plt.close()
    print(f"[OK] Đã xuất Hình 1: {fig1_path}")

    # Hình 2: Tương quan Góc Cobb theo Độ tuổi
    plt.figure(figsize=(10, 6))
    df_sample = df.sample(n=min(1500, len(df)), random_state=42).copy()
    df_sample["hinh_thai"] = df_sample["curvature_type"].map(CURV_VN)
    sns.scatterplot(
        data=df_sample,
        x="age",
        y="cobb_angle",
        hue="hinh_thai",
        palette=palette_vn,
        alpha=0.6,
        s=35,
        edgecolor="none",
    )
    sns.regplot(
        data=df,
        x="age",
        y="cobb_angle",
        scatter=False,
        color="#1d3557",
        line_kws={"linewidth": 2.5, "label": "Xu hướng tuyến tính toàn cục"},
    )
    plt.title("Hình 2 (Tuần 8): Biến thiên Góc Cobb C2–C7 theo Độ tuổi Bệnh nhân", fontsize=12.8, weight="bold", pad=12)
    plt.xlabel("Tuổi bệnh nhân (năm)", fontsize=11)
    plt.ylabel("Góc Cobb C2–C7 (độ °)", fontsize=11)
    plt.legend(title="Hình thái cột sống cổ", frameon=True, facecolor="white", framealpha=0.9, loc="upper right")
    plt.tight_layout()
    fig2_path = os.path.join(output_figures_dir, "fig2_age_vs_cobb_scatter.png")
    plt.savefig(fig2_path, dpi=300)
    plt.close()
    print(f"[OK] Đã xuất Hình 2: {fig2_path}")

    # Hình 3: Đối chiếu tỷ lệ cân bằng Huấn luyện / Thẩm định / Kiểm thử
    plt.figure(figsize=(8, 5))
    cross_tab = pd.crosstab(df["split"], df["curvature_type"], normalize="index") * 100
    cross_tab = cross_tab.loc[["train", "val", "test"]]
    cross_tab.columns = [tr_curv(c) for c in cross_tab.columns]
    cross_tab.plot(kind="bar", stacked=True, color=[palette_vn[c] for c in cross_tab.columns], figsize=(8, 5), width=0.55)
    plt.title("Hình 3 (Tuần 8): Tỷ lệ Cân bằng Phân tầng 4 Hình thái trên 3 Tập Dữ liệu", fontsize=12, weight="bold", pad=12)
    plt.xlabel("Phân tập dữ liệu", fontsize=11)
    plt.ylabel("Tỷ lệ (%)", fontsize=11)
    plt.ylim(0, 105)
    plt.xticks(ticks=[0, 1, 2], labels=["Huấn luyện (70%)", "Thẩm định (15%)", "Kiểm thử (15%)"], rotation=0)
    plt.legend(title="Hình thái", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    fig3_path = os.path.join(output_figures_dir, "fig3_split_balance.png")
    plt.savefig(fig3_path, dpi=300)
    plt.close()
    print(f"[OK] Đã xuất Hình 3: {fig3_path}")


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dataset_file = os.path.join(base_dir, "data", "processed", "full_dataset.csv")
    tables_dir = os.path.join(base_dir, "outputs", "tables")
    figures_dir = os.path.join(base_dir, "outputs", "figures")

    compute_table1(dataset_file, tables_dir)
    generate_visualizations(dataset_file, figures_dir)
