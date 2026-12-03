"""
Module Phân tích Độ tin cậy Thống kê Y sinh và Sai số Đo lường (Tuần 4)
Bao gồm:
- Phân tích Bland-Altman (Mean Bias, 95% LoA kèm 95% CI, t-test/Wilcoxon, Proportional Bias)
- Hệ số tương quan nội lớp ICC(2,1), ICC(3,1), ICC(2,2) kèm 95% CI giải tích (McGraw & Wong, 1996)
- Sai số đo lường chuẩn (SEM) & Ngưỡng phát hiện thay đổi nhỏ nhất (MDC95)
- Hệ số tương quan hợp chuẩn Lin's CCC (rho_c, C_b)
- Hồi quy đối chiếu phương pháp Passing-Bablok (1983) và Deming Regression
- Khoảng tin cậy Bootstrap phi tham số (B = 2.000 mẫu lặp)
- Kiểm định giả thuyết theo phân nhóm (Kruskal-Wallis, ANOVA, Mann-Whitney U, Spearman)
"""

import math
import numpy as np
import pandas as pd
import scipy.stats as stats


def compute_icc_anova(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Tính ICC(2,1), ICC(3,1), ICC(2,2) theo bảng ANOVA hai chiều, kèm 95% CI, SEM và MDC95."""
    y1 = np.asarray(y_true, dtype=np.float64)
    y2 = np.asarray(y_pred, dtype=np.float64)
    Y = np.column_stack([y1, y2])
    n, k = Y.shape  # k = 2

    grand_mean = np.mean(Y)
    row_means = np.mean(Y, axis=1)
    col_means = np.mean(Y, axis=0)

    ss_total = float(np.sum((Y - grand_mean) ** 2))
    ss_rows = float(k * np.sum((row_means - grand_mean) ** 2))
    ss_cols = float(n * np.sum((col_means - grand_mean) ** 2))
    ss_err = max(1e-12, ss_total - ss_rows - ss_cols)

    df_r = n - 1
    df_c = k - 1
    df_e = (n - 1) * (k - 1)

    ms_r = ss_rows / df_r
    ms_c = ss_cols / df_c
    ms_e = ss_err / df_e

    # ICC(2,1): Two-way random-effects, absolute agreement, single rater
    denom_2_1 = ms_r + (k - 1) * ms_e + (k / n) * (ms_c - ms_e)
    icc2_1 = float((ms_r - ms_e) / denom_2_1) if denom_2_1 > 0 else 0.0

    # ICC(3,1): Two-way mixed-effects, consistency, single rater
    denom_3_1 = ms_r + (k - 1) * ms_e
    icc3_1 = float((ms_r - ms_e) / denom_3_1) if denom_3_1 > 0 else 0.0

    # ICC(2,2): Two-way random-effects, absolute agreement, average of k=2 raters
    denom_2_k = ms_r + (ms_c - ms_e) / n
    icc2_k = float((ms_r - ms_e) / denom_2_k) if denom_2_k > 0 else 0.0

    # 95% CI giải tích cho ICC(3,1)
    f_obs = ms_r / ms_e
    f_l_31 = f_obs / stats.f.ppf(0.975, df_r, df_e)
    f_u_31 = f_obs * stats.f.ppf(0.975, df_e, df_r)
    icc3_1_low = float((f_l_31 - 1.0) / (f_l_31 + k - 1.0))
    icc3_1_high = float((f_u_31 - 1.0) / (f_u_31 + k - 1.0))

    # 95% CI giải tích cho ICC(2,1) theo McGraw & Wong (1996)
    icc_clip = min(0.999999, max(1e-6, icc2_1))
    a = (k * icc_clip) / (n * (1.0 - icc_clip))
    b = 1.0 + (k * icc_clip * (n - 1.0)) / (n * (1.0 - icc_clip))
    num_v = (a * ms_c + b * ms_e) ** 2
    den_v = ((a * ms_c) ** 2) / df_c + ((b * ms_e) ** 2) / df_e
    v = max(1.0, float(num_v / den_v))

    f_star_low = stats.f.ppf(0.975, df_r, v)
    f_star_high = stats.f.ppf(0.975, v, df_r)

    l_num = n * (ms_r - f_star_low * ms_e)
    l_den = f_star_low * (k * ms_c + (k * n - k - n) * ms_e) + n * ms_r
    icc2_1_low = float(l_num / l_den) if l_den > 0 else 0.0

    u_num = n * (f_star_high * ms_r - ms_e)
    u_den = k * ms_c + (k * n - k - n) * ms_e + n * f_star_high * ms_r
    icc2_1_high = float(u_num / u_den) if u_den > 0 else 0.0

    # SEM (Standard Error of Measurement) và MDC95 (Minimal Detectable Change)
    var_sem = max(1e-12, ms_e + (ms_c - ms_e) / n)
    sem = float(math.sqrt(var_sem))
    mdc95 = float(1.96 * math.sqrt(2.0) * sem)

    return {
        "icc2_1": round(icc2_1, 4),
        "icc2_1_ci_low": round(icc2_1_low, 4),
        "icc2_1_ci_high": round(icc2_1_high, 4),
        "icc3_1": round(icc3_1, 4),
        "icc3_1_ci_low": round(icc3_1_low, 4),
        "icc3_1_ci_high": round(icc3_1_high, 4),
        "icc2_2": round(icc2_k, 4),
        "sem": round(sem, 4),
        "mdc95": round(mdc95, 4),
    }


def compute_lins_ccc(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Tính hệ số tương quan hợp chuẩn Lin's Concordance Correlation Coefficient (CCC)."""
    x = np.asarray(y_true, dtype=np.float64)
    y = np.asarray(y_pred, dtype=np.float64)
    mx, my = np.mean(x), np.mean(y)
    vx = np.var(x, ddof=0)
    vy = np.var(y, ddof=0)
    sxy = np.mean((x - mx) * (y - my))

    denom = vx + vy + (mx - my) ** 2
    ccc = float((2.0 * sxy) / denom) if denom > 0 else 0.0
    r = float(sxy / math.sqrt(vx * vy)) if (vx > 0 and vy > 0) else 0.0
    cb = float(ccc / r) if abs(r) > 1e-12 else 0.0

    return {
        "ccc": round(ccc, 4),
        "pearson_r": round(r, 4),
        "bias_correction_cb": round(cb, 4),
    }


def compute_bland_altman(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Tính toán đầy đủ chỉ số tương đồng Bland-Altman (Bias, 95% LoA kèm 95% CI, Proportional Bias)."""
    x = np.asarray(y_true, dtype=np.float64)
    y = np.asarray(y_pred, dtype=np.float64)
    n = len(x)
    d = y - x
    m = 0.5 * (x + y)

    bias = float(np.mean(d))
    sd_diff = float(np.std(d, ddof=1))
    t_crit = float(stats.t.ppf(0.975, df=n - 1))

    se_bias = sd_diff / math.sqrt(n)
    bias_ci_low = bias - t_crit * se_bias
    bias_ci_high = bias + t_crit * se_bias

    loa_low = bias - 1.96 * sd_diff
    loa_high = bias + 1.96 * sd_diff

    # Bland & Altman (1999) exact SE cho biên 95% LoA
    se_loa = sd_diff * math.sqrt((1.0 / n) + (1.96 ** 2) / (2.0 * (n - 1)))
    loa_low_ci_low = loa_low - t_crit * se_loa
    loa_low_ci_high = loa_low + t_crit * se_loa
    loa_high_ci_low = loa_high - t_crit * se_loa
    loa_high_ci_high = loa_high + t_crit * se_loa

    within_loa_pct = float(np.mean((d >= loa_low) & (d <= loa_high)) * 100.0)
    within_5deg_pct = float(np.mean(np.abs(d) <= 5.0) * 100.0)

    _, ttest_p = stats.ttest_rel(y, x)
    # Wilcoxon kiểm định trung vị hiệu số == 0
    try:
        _, wilcoxon_p = stats.wilcoxon(d)
    except ValueError:
        wilcoxon_p = 1.0

    # Kiểm định độ lệch tỷ lệ (Proportional Bias): d ~ m
    reg = stats.linregress(m, d)

    return {
        "n": int(n),
        "bias": round(bias, 4),
        "bias_ci_low": round(bias_ci_low, 4),
        "bias_ci_high": round(bias_ci_high, 4),
        "sd_diff": round(sd_diff, 4),
        "loa_low": round(loa_low, 4),
        "loa_low_ci_low": round(loa_low_ci_low, 4),
        "loa_low_ci_high": round(loa_low_ci_high, 4),
        "loa_high": round(loa_high, 4),
        "loa_high_ci_low": round(loa_high_ci_low, 4),
        "loa_high_ci_high": round(loa_high_ci_high, 4),
        "loa_width": round(loa_high - loa_low, 4),
        "within_loa_pct": round(within_loa_pct, 2),
        "within_5deg_pct": round(within_5deg_pct, 2),
        "ttest_p": float(ttest_p),
        "wilcoxon_p": float(wilcoxon_p),
        "prop_slope": round(float(reg.slope), 5),
        "prop_intercept": round(float(reg.intercept), 4),
        "prop_r": round(float(reg.rvalue), 4),
        "prop_p": float(reg.pvalue),
    }


def compute_passing_bablok(x: np.ndarray, y: np.ndarray) -> dict:
    """
    Hồi quy phi tham số Passing-Bablok (Passing & Bablok, 1983).
    Kiểm định tương đương phương pháp đo: H0 slope = 1 và intercept = 0.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = len(x)

    iu, ju = np.triu_indices(n, k=1)
    dx = x[ju] - x[iu]
    dy = y[ju] - y[iu]

    # Loại các cặp trùng hoàn toàn (dx == 0 và dy == 0)
    non_identical = ~((dx == 0.0) & (dy == 0.0))
    dx = dx[non_identical]
    dy = dy[non_identical]

    # Xử lý cặp dx == 0, dy != 0 -> +inf / -inf theo chuẩn Passing-Bablok
    s = np.empty_like(dx)
    zero_dx = dx == 0.0
    s[zero_dx] = np.where(dy[zero_dx] > 0.0, np.inf, -np.inf)
    s[~zero_dx] = dy[~zero_dx] / dx[~zero_dx]

    # Loại các cặp có S_ij == -1
    s = s[~np.isclose(s, -1.0, atol=1e-12)]
    s_sorted = np.sort(s)
    N = len(s_sorted)

    K = int(np.sum(s_sorted < -1.0))

    if N % 2 == 1:
        idx_m = min(N - 1, max(0, (N - 1) // 2 + K))
        slope = float(s_sorted[idx_m])
    else:
        idx1 = min(N - 1, max(0, (N // 2) - 1 + K))
        idx2 = min(N - 1, max(0, (N // 2) + K))
        slope = float(0.5 * (s_sorted[idx1] + s_sorted[idx2]))

    # Khoảng tin cậy 95% giải tích theo Passing-Bablok (1983)
    c_alpha = 1.96 * math.sqrt(n * (n - 1.0) * (2.0 * n + 5.0) / 18.0)
    m1 = int(round((N - c_alpha) / 2.0))
    m2 = N - m1 + 1

    # Chuyển 1-based (m1 + K, m2 + K) sang 0-based
    ci_low_idx = min(N - 1, max(0, m1 + K - 1))
    ci_high_idx = min(N - 1, max(0, m2 + K - 1))

    slope_ci_low = float(s_sorted[ci_low_idx])
    slope_ci_high = float(s_sorted[ci_high_idx])

    intercept = float(np.median(y - slope * x))
    intercept_ci_low = float(np.median(y - slope_ci_high * x))
    intercept_ci_high = float(np.median(y - slope_ci_low * x))

    return {
        "slope": round(slope, 4),
        "slope_ci_low": round(slope_ci_low, 4),
        "slope_ci_high": round(slope_ci_high, 4),
        "intercept": round(intercept, 4),
        "intercept_ci_low": round(intercept_ci_low, 4),
        "intercept_ci_high": round(intercept_ci_high, 4),
        "n_valid_pairs": int(N),
        "k_offset": int(K),
        "slope_includes_1": bool(slope_ci_low <= 1.0 <= slope_ci_high),
        "intercept_includes_0": bool(intercept_ci_low <= 0.0 <= intercept_ci_high),
    }


def compute_deming_regression(x: np.ndarray, y: np.ndarray, delta: float = 1.0) -> dict:
    """Hồi quy Deming trực giao (mặc định tỷ lệ phương sai sai số đo delta = 1.0)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = len(x)
    mx, my = np.mean(x), np.mean(y)
    sxx = float(np.sum((x - mx) ** 2) / (n - 1))
    syy = float(np.sum((y - my) ** 2) / (n - 1))
    sxy = float(np.sum((x - mx) * (y - my)) / (n - 1))

    if abs(sxy) < 1e-12:
        slope = 1.0
    else:
        slope = float((syy - delta * sxx + math.sqrt((syy - delta * sxx) ** 2 + 4.0 * delta * (sxy ** 2))) / (2.0 * sxy))
    intercept = float(my - slope * mx)
    return {
        "slope": round(slope, 4),
        "intercept": round(intercept, 4),
    }


def _fast_icc_and_ccc(y1: np.ndarray, y2: np.ndarray):
    """Hàm nội bộ tối ưu tốc độ cho vòng lặp Bootstrap B = 2.000."""
    n = len(y1)
    m1 = y1.mean()
    m2 = y2.mean()
    v1 = np.mean((y1 - m1) ** 2)
    v2 = np.mean((y2 - m2) ** 2)
    cov12 = np.mean((y1 - m1) * (y2 - m2))

    r = cov12 / math.sqrt(max(1e-18, v1 * v2))
    ccc = (2.0 * cov12) / max(1e-18, v1 + v2 + (m1 - m2) ** 2)

    # ANOVA 2 chiều với k = 2
    grand = 0.5 * (m1 + m2)
    row_m = 0.5 * (y1 + y2)
    ss_tot = np.sum((y1 - grand) ** 2) + np.sum((y2 - grand) ** 2)
    ss_r = 2.0 * np.sum((row_m - grand) ** 2)
    ss_c = n * ((m1 - grand) ** 2 + (m2 - grand) ** 2)
    ss_e = max(1e-12, ss_tot - ss_r - ss_c)

    ms_r = ss_r / (n - 1)
    ms_c = ss_c
    ms_e = ss_e / (n - 1)

    icc2_1 = (ms_r - ms_e) / (ms_r + ms_e + (2.0 / n) * (ms_c - ms_e))
    icc3_1 = (ms_r - ms_e) / (ms_r + ms_e)

    # Deming (delta=1)
    sxx = v1 * n / (n - 1)
    syy = v2 * n / (n - 1)
    sxy = cov12 * n / (n - 1)
    dem_slope = (syy - sxx + math.sqrt((syy - sxx) ** 2 + 4.0 * sxy * sxy)) / (2.0 * sxy)
    dem_int = m2 - dem_slope * m1
    return r, ccc, icc2_1, icc3_1, dem_slope, dem_int


def bootstrap_biostats(y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = 2000, seed: int = 42) -> dict:
    """
    Bootstrap phi tham số B = 2.000 mẫu lặp để ước lượng 95% CI [2.5%, 97.5%]
    cho toàn bộ các chỉ số hồi quy, độ tin cậy y sinh và ngưỡng lâm sàng.
    """
    x = np.asarray(y_true, dtype=np.float64)
    y = np.asarray(y_pred, dtype=np.float64)
    n = len(x)
    rng = np.random.default_rng(seed)

    keys = [
        "mae", "rmse", "medae", "r2", "pearson_r", "spearman_r",
        "ccc", "icc2_1", "icc3_1", "bias", "sd_diff", "loa_low", "loa_high",
        "within_3deg_pct", "within_5deg_pct", "within_10deg_pct",
        "deming_slope", "deming_intercept",
    ]
    samples = {k: np.empty(n_boot, dtype=np.float64) for k in keys}

    rx = stats.rankdata(x)
    ry = stats.rankdata(y)

    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        xb = x[idx]
        yb = y[idx]
        db = yb - xb
        abs_db = np.abs(db)

        mae = np.mean(abs_db)
        rmse = math.sqrt(np.mean(db * db))
        medae = np.median(abs_db)
        ss_res = np.sum(db * db)
        ss_tot = np.sum((xb - xb.mean()) ** 2)
        r2 = 1.0 - ss_res / max(1e-18, ss_tot)

        r, ccc, icc2_1, icc3_1, d_slope, d_int = _fast_icc_and_ccc(xb, yb)

        # Spearman nhanh trên rank của mẫu bootstrap (hoặc tính chính xác rank mẫu con)
        rxb = stats.rankdata(xb)
        ryb = stats.rankdata(yb)
        sp_r = np.corrcoef(rxb, ryb)[0, 1]

        bias = np.mean(db)
        sd_d = np.std(db, ddof=1)
        loa_l = bias - 1.96 * sd_d
        loa_h = bias + 1.96 * sd_d

        samples["mae"][b] = mae
        samples["rmse"][b] = rmse
        samples["medae"][b] = medae
        samples["r2"][b] = r2
        samples["pearson_r"][b] = r
        samples["spearman_r"][b] = sp_r
        samples["ccc"][b] = ccc
        samples["icc2_1"][b] = icc2_1
        samples["icc3_1"][b] = icc3_1
        samples["bias"][b] = bias
        samples["sd_diff"][b] = sd_d
        samples["loa_low"][b] = loa_l
        samples["loa_high"][b] = loa_h
        samples["within_3deg_pct"][b] = np.mean(abs_db <= 3.0) * 100.0
        samples["within_5deg_pct"][b] = np.mean(abs_db <= 5.0) * 100.0
        samples["within_10deg_pct"][b] = np.mean(abs_db <= 10.0) * 100.0
        samples["deming_slope"][b] = d_slope
        samples["deming_intercept"][b] = d_int

    ci_out = {}
    for k, arr in samples.items():
        lo, hi = np.percentile(arr, [2.5, 97.5])
        ci_out[k] = {
            "ci_low": round(float(lo), 4),
            "ci_high": round(float(hi), 4),
            "boot_std": round(float(np.std(arr, ddof=1)), 4),
        }
    return ci_out


def compute_full_biostats(y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = 2000, seed: int = 42) -> dict:
    """Tổng hợp toàn bộ các chỉ số thống kê y sinh & độ tin cậy cho một mô hình."""
    x = np.asarray(y_true, dtype=np.float64)
    y = np.asarray(y_pred, dtype=np.float64)
    d = y - x
    abs_d = np.abs(d)

    mae = float(np.mean(abs_d))
    rmse = float(math.sqrt(np.mean(d ** 2)))
    medae = float(np.median(abs_d))
    r2 = float(1.0 - np.sum(d ** 2) / np.sum((x - np.mean(x)) ** 2))
    sp_r, sp_p = stats.spearmanr(x, y)

    icc = compute_icc_anova(x, y)
    ccc = compute_lins_ccc(x, y)
    ba = compute_bland_altman(x, y)
    pb = compute_passing_bablok(x, y)
    dem = compute_deming_regression(x, y, delta=1.0)
    boot = bootstrap_biostats(x, y, n_boot=n_boot, seed=seed)

    return {
        "n": int(len(x)),
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "medae": round(medae, 4),
        "max_error": round(float(np.max(abs_d)), 4),
        "r2": round(r2, 4),
        "pearson_r": ccc["pearson_r"],
        "spearman_r": round(float(sp_r), 4),
        "spearman_p": float(sp_p),
        "within_3deg_pct": round(float(np.mean(abs_d <= 3.0) * 100.0), 2),
        "within_5deg_pct": round(float(np.mean(abs_d <= 5.0) * 100.0), 2),
        "within_10deg_pct": round(float(np.mean(abs_d <= 10.0) * 100.0), 2),
        "icc": icc,
        "ccc": ccc,
        "bland_altman": ba,
        "passing_bablok": pb,
        "deming": dem,
        "bootstrap_ci95": boot,
    }


def add_age_group(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    bins = [0, 29, 44, 59, 150]
    labels = ["<30 yrs", "30-44 yrs", "45-59 yrs", "≥60 yrs"]
    df["age_group"] = pd.cut(df["age"], bins=bins, labels=labels, right=True).astype(str)
    return df


def run_subgroup_hypothesis_tests(test_pred_df: pd.DataFrame) -> dict:
    """Thực hiện kiểm định giả thuyết sai biệt sai số giữa các phân nhóm giải phẫu & nhân khẩu học."""
    df = add_age_group(test_pred_df)

    # 1. Curvature Type (4 nhóm): Kruskal-Wallis & One-way ANOVA
    curv_order = ["Straight", "Lordosis", "S-shaped", "Kyphosis"]
    curv_groups = [df.loc[df["curvature_type"] == c, "abs_error"].values for c in curv_order]
    kw_curv_h, kw_curv_p = stats.kruskal(*curv_groups)
    anova_curv_f, anova_curv_p = stats.f_oneway(*curv_groups)

    # 2. Clinical Status (Symptomatic vs Asymptomatic): Mann-Whitney U
    sym_err = df.loc[df["symptom"] == "Symptomatic", "abs_error"].values
    asym_err = df.loc[df["symptom"] == "Asymptomatic", "abs_error"].values
    mw_sym_u, mw_sym_p = stats.mannwhitneyu(sym_err, asym_err, alternative="two-sided")

    # 3. Gender (Female vs Male): Mann-Whitney U
    f_err = df.loc[df["gender"] == "Female", "abs_error"].values
    m_err = df.loc[df["gender"] == "Male", "abs_error"].values
    mw_gen_u, mw_gen_p = stats.mannwhitneyu(f_err, m_err, alternative="two-sided")

    # 4. Age groups (4 nhóm): Kruskal-Wallis & Spearman age vs abs_error
    age_order = ["<30 yrs", "30-44 yrs", "45-59 yrs", "≥60 yrs"]
    age_groups = [df.loc[df["age_group"] == a, "abs_error"].values for a in age_order if (df["age_group"] == a).sum() > 0]
    kw_age_h, kw_age_p = stats.kruskal(*age_groups)
    sp_age_r, sp_age_p = stats.spearmanr(df["age"].values, df["abs_error"].values)
    pr_age_r, pr_age_p = stats.pearsonr(df["age"].values, df["abs_error"].values)

    return {
        "curvature_kruskal_H": round(float(kw_curv_h), 4),
        "curvature_kruskal_p": float(kw_curv_p),
        "curvature_anova_F": round(float(anova_curv_f), 4),
        "curvature_anova_p": float(anova_curv_p),
        "symptom_mannwhitney_U": round(float(mw_sym_u), 2),
        "symptom_mannwhitney_p": float(mw_sym_p),
        "gender_mannwhitney_U": round(float(mw_gen_u), 2),
        "gender_mannwhitney_p": float(mw_gen_p),
        "age_group_kruskal_H": round(float(kw_age_h), 4),
        "age_group_kruskal_p": float(kw_age_p),
        "age_abs_err_spearman_r": round(float(sp_age_r), 4),
        "age_abs_err_spearman_p": float(sp_age_p),
        "age_abs_err_pearson_r": round(float(pr_age_r), 4),
        "age_abs_err_pearson_p": float(pr_age_p),
    }
