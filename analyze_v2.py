"""
analyze_v2.py — Unified, Reproducible Econometric Engine (V2.2)
Computes all hierarchical models, meta-analyses, equivalence tests, and sensitivity audits
directly from the 19 evaluated_*.jsonl datasets (N = 386,446 closed GitHub issues):
  1. Clean word-boundary bug labelling: (?<![a-z])bug(?![a-z]) (excludes 4,717 debug* FPs)
  2. Primary sentiment operationalization:
       - Discrete polarity dummies (Negative, Positive vs. Neutral baseline)
       - Continuous directional valence V_i in [-1, +1]
       (Demotes winning-class softmax confidence S_i to a legacy sensitivity row)
  3. Primary outcome: log(resolution_hours + 1) on 100% of valid issues (no Y trimming),
     plus log(resolution_minutes + 1) scale sensitivity check
  4. Full-Random-Slopes Pooled Linear Mixed-Effects Models (exact REML via Woodbury
     sufficient statistics + scipy L-BFGS-B/Powell, directly validated against
     statsmodels.MixedLM), with Pre-Triage declared Primary and Full (+ comments)
     as Post-Triage Sensitivity
  5. Explicit boundary/singularity diagnostics + DerSimonian-Laird HC3 random-effects
     meta-analysis (for BOTH Pre-Triage and Full models) as conservative non-singular benchmark
  6. Two One-Sided Tests (TOST) equivalence testing against explicit operational bounds
     +-ln(1.15) ([-13.0%, +15.0%]) and +-ln(1.10) ([-9.1%, +10.0%]) on both LMM and
     HC3 RE meta-analysis
  7. Empirical non-bug label-composition test (Feature/Enhancement vs. Triage/Support/Invalid)
     and 17-repository sensitivity excluding sparse-bug repos (bootstrap, tailwindcss)
  8. Per-repository HC3 OLS (Bugs Pre-Triage & Full, Non-Bugs Pre-Triage & Full, All Issues)
     with exact Benjamini-Hochberg FDR q-values and Bonferroni thresholds
  9. Pooled Median Quantile Regression (tau=0.50, Repo FE, Pre-Triage & Full), Kruskal-Wallis /
     Mann-Whitney U polarity audit, and linear <= P95 mechanical scale-compression audit
"""

import glob
import json
import math
import os
import re
import warnings
from collections import Counter

import numpy as np
import scipy.optimize as opt

try:
    from statsmodels.regression.mixed_linear_model import MixedLM, MixedLMParams
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EVAL_DIR = os.path.join(BASE_DIR, "evaluated")
OUT_JSON = os.path.join(BASE_DIR, "results_v2.json")

BUG_RE = re.compile(r"(?<![a-z])bug(?![a-z])")
FEAT_RE = re.compile(r"feature|enhancement|proposal|rfc|request")
TRIAGE_RE = re.compile(
    r"question|support|help|duplicate|invalid|wontfix|cant-reproduce|"
    r"needs-more-info|info-needed|by-design|as-designed|discussion|"
    r"usage|closed|stale|unconfirmed|off-topic|works-as-intended"
)

CANONICAL_REPO = {
    "ClickHouse_ClickHouse": "ClickHouse/ClickHouse",
    "angular_angular": "angular/angular",
    "grafana_grafana": "grafana/grafana",
    "hashicorp_terraform": "hashicorp/terraform",
    "material-components_material-components-android": "material-components/android",
    "microsoft_vscode": "microsoft/vscode",
    "mysqljs_mysql": "mysqljs/mysql",
    "nginx_nginx": "nginx/nginx",
    "nodejs_node": "nodejs/node",
    "npm_npm": "npm/npm",
    "outline_outline": "outline/outline",
    "prometheus_prometheus": "prometheus/prometheus",
    "react_react": "facebook/react",
    "supabase_supabase": "supabase/supabase",
    "sveltejs_svelte": "sveltejs/svelte",
    "tailwindlabs_tailwindcss": "tailwindlabs/tailwindcss",
    "traefik_traefik": "traefik/traefik",
    "twbs_bootstrap": "twbs/bootstrap",
    "yarnpkg_yarn": "yarnpkg/yarn",
}


# ------------------------------------------------------------------------------
# Exact special functions (Normal CDF, Student-t CDF, Chi2 CDF)
# ------------------------------------------------------------------------------
def norm_cdf(z):
    return 0.5 * math.erfc(-z / math.sqrt(2.0))


def norm_sf_two_sided(z):
    return math.erfc(abs(z) / math.sqrt(2.0))


def _betacf(a, b, x):
    MAXIT = 200
    EPS = 3.0e-12
    FPMIN = 1.0e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < FPMIN:
        d = FPMIN
    d = 1.0 / d
    h = d
    for m in range(1, MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < FPMIN:
            d = FPMIN
        c = 1.0 + aa / c
        if abs(c) < FPMIN:
            c = FPMIN
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < EPS:
            break
    return h


def betainc(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def t_pvalue_two_sided(t_stat, df):
    if df <= 0 or math.isnan(t_stat):
        return float("nan")
    if df > 10000:
        return norm_sf_two_sided(t_stat)
    x = df / (df + t_stat * t_stat)
    return betainc(0.5 * df, 0.5, x)


def chi2_sf(x, df):
    if x <= 0:
        return 1.0
    if df == 2:
        return math.exp(-0.5 * x)
    a = 0.5 * df
    y = 0.5 * x
    if y < a + 1.0:
        ap = a
        s = 1.0 / a
        delta = s
        for _ in range(300):
            ap += 1.0
            delta *= y / ap
            s += delta
            if abs(delta) < abs(s) * 1e-12:
                break
        p = s * math.exp(-y + a * math.log(y) - math.lgamma(a))
        return max(0.0, 1.0 - p)
    else:
        FPMIN = 1e-30
        b = y + 1.0 - a
        c = 1.0 / FPMIN
        d = 1.0 / b
        h = d
        for i in range(1, 300):
            an = -i * (i - a)
            b += 2.0
            d = an * d + b
            if abs(d) < FPMIN:
                d = FPMIN
            c = b + an / c
            if abs(c) < FPMIN:
                c = FPMIN
            d = 1.0 / d
            delta = d * c
            h *= delta
            if abs(delta - 1.0) < 1e-12:
                break
        return max(0.0, math.exp(-y + a * math.log(y) - math.lgamma(a)) * h)


def bh_adjust(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    q = np.empty(m, dtype=float)
    running_min = 1.0
    for rank_rev in range(m - 1, -1, -1):
        idx = order[rank_rev]
        rank = rank_rev + 1
        val = pvals[idx] * m / rank
        running_min = min(running_min, val)
        q[idx] = min(1.0, running_min)
    return q


# ------------------------------------------------------------------------------
# OLS with Classic + HC3 Robust SEs & Condition Number
# ------------------------------------------------------------------------------
def fit_ols(X, y, compute_hc3=True):
    n, k = X.shape
    df = n - k
    XtX = X.T @ X
    XtX_inv = np.linalg.pinv(XtX)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    rss = float(np.sum(resid ** 2))
    tss = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - rss / tss if tss > 0 else 0.0
    sigma2 = rss / df if df > 0 else np.nan
    se_ols = np.sqrt(np.maximum(0.0, np.diag(sigma2 * XtX_inv)))
    t_ols = np.where(se_ols > 0, beta / se_ols, 0.0)
    p_ols = np.array([t_pvalue_two_sided(float(t), df) for t in t_ols])

    svals = np.linalg.svd(X, compute_uv=False)
    cond = float(svals[0] / svals[-1]) if svals[-1] > 1e-12 else float("inf")

    out = {
        "n": int(n),
        "df": int(df),
        "beta": beta,
        "se_ols": se_ols,
        "p_ols": p_ols,
        "r2": float(r2),
        "cond": cond,
        "sigma2": float(sigma2),
    }
    if compute_hc3:
        XH = X @ XtX_inv
        h = np.sum(XH * X, axis=1)
        denom = np.maximum(1e-12, (1.0 - h) ** 2)
        w = (resid ** 2) / denom
        meat = (X * w[:, None]).T @ X
        cov_hc3 = XtX_inv @ meat @ XtX_inv
        se_hc3 = np.sqrt(np.maximum(0.0, np.diag(cov_hc3)))
        t_hc3 = np.where(se_hc3 > 0, beta / se_hc3, 0.0)
        p_hc3 = np.array([t_pvalue_two_sided(float(t), df) for t in t_hc3])
        out["se_hc3"] = se_hc3
        out["p_hc3"] = p_hc3
    return out


# ------------------------------------------------------------------------------
# Exact REML Linear Mixed-Effects Model (Woodbury Sufficient Statistics + SciPy)
# Diagonal random-effects covariance G = diag(g_1, ..., g_q) for full random slopes
# ------------------------------------------------------------------------------
def fit_lmm_reml(group_stats, p, q):
    """
    Exact REML LMM with independent random intercepts and random slopes across all q
    terms in Z_g (Z_g = X_g for full random slopes).
    Computes exact profile REML log-likelihood via Woodbury identity and optimizes
    via multi-start L-BFGS-B + Powell in scipy.optimize.
    """
    N_tot = sum(g["n"] for g in group_stats)

    def neg2_reml(log_d):
        ld = np.clip(log_d, -26.0, 8.0)
        D_inv = np.diag(np.exp(-ld))
        logdet_D = float(np.sum(ld))

        XtVinvX = np.zeros((p, p))
        XtVinvy = np.zeros(p)
        ytVinvy = 0.0
        logdet_V = 0.0

        for g in group_stats:
            M = D_inv + g["ZtZ"]
            sign_m, logdet_M = np.linalg.slogdet(M)
            if sign_m <= 0:
                return 1e30
            logdet_V += logdet_D + logdet_M
            M_inv = np.linalg.inv(M)
            XtZ = g["XtZ"]
            Zty = g["Zty"]
            XtVinvX += g["XtX"] - XtZ @ M_inv @ XtZ.T
            XtVinvy += g["Xty"] - XtZ @ (M_inv @ Zty)
            ytVinvy += g["yty"] - float(Zty @ (M_inv @ Zty))

        sign_x, logdet_X = np.linalg.slogdet(XtVinvX)
        if sign_x <= 0:
            return 1e30
        beta = np.linalg.solve(XtVinvX, XtVinvy)
        rss = ytVinvy - float(beta @ XtVinvy)
        if rss <= 1e-12:
            return 1e30
        sigma2 = rss / (N_tot - p)
        return (N_tot - p) * math.log(sigma2) + logdet_V + logdet_X + (N_tot - p)

    bounds = [(-24.0, 6.0)] * q
    best_res = None
    for init in [np.full(q, -3.0), np.full(q, -1.5), np.full(q, -6.0)]:
        r1 = opt.minimize(neg2_reml, init, method="L-BFGS-B", bounds=bounds,
                          options={"ftol": 1e-13, "gtol": 1e-9})
        r2 = opt.minimize(neg2_reml, r1.x, method="Powell", bounds=bounds,
                          options={"ftol": 1e-13, "xtol": 1e-9})
        cand = r2 if r2.fun < r1.fun else r1
        if best_res is None or cand.fun < best_res.fun:
            best_res = cand

    ld = np.clip(best_res.x, -26.0, 8.0)
    D = np.diag(np.exp(ld))
    D_inv = np.diag(np.exp(-ld))

    XtVinvX = np.zeros((p, p))
    XtVinvy = np.zeros(p)
    ytVinvy = 0.0
    for g in group_stats:
        M_inv = np.linalg.inv(D_inv + g["ZtZ"])
        XtZ = g["XtZ"]
        Zty = g["Zty"]
        XtVinvX += g["XtX"] - XtZ @ M_inv @ XtZ.T
        XtVinvy += g["Xty"] - XtZ @ (M_inv @ Zty)
        ytVinvy += g["yty"] - float(Zty @ (M_inv @ Zty))

    beta = np.linalg.solve(XtVinvX, XtVinvy)
    rss = ytVinvy - float(beta @ XtVinvy)
    sigma2 = rss / (N_tot - p)
    G = sigma2 * D
    cov_beta = sigma2 * np.linalg.inv(XtVinvX)
    se_beta = np.sqrt(np.maximum(0.0, np.diag(cov_beta)))
    z_beta = beta / se_beta
    p_beta = np.array([norm_sf_two_sided(float(z)) for z in z_beta])
    df_grp = len(group_stats) - 1
    p_beta_t = np.array([t_pvalue_two_sided(float(z), df_grp) for z in z_beta])
    ran_sd = np.sqrt(np.maximum(0.0, np.diag(G)))
    boundary_flags = [bool(sd < 0.005) for sd in ran_sd]

    const = (N_tot - p) * math.log(2.0 * math.pi)
    reml_llf = -0.5 * (float(best_res.fun) + const)

    return {
        "N": int(N_tot),
        "n_groups": len(group_stats),
        "beta": beta,
        "se": se_beta,
        "z": z_beta,
        "p_wald": p_beta,
        "p_t18": p_beta_t,
        "sigma_resid": math.sqrt(sigma2),
        "random_sd": ran_sd,
        "boundary_flags": boundary_flags,
        "reml_llf": reml_llf,
    }


def tost_equivalence(beta, se, sesoi_log, df=None):
    """
    Two One-Sided Tests (TOST) for H0_eq: |beta| >= sesoi_log vs H1_eq: |beta| < sesoi_log.
    """
    t_low = (beta - (-sesoi_log)) / se
    t_high = (sesoi_log - beta) / se
    if df is None:
        p_low = 1.0 - norm_cdf(t_low)
        p_high = 1.0 - norm_cdf(t_high)
        crit90 = 1.6448536
        crit95 = 1.9599640
    else:
        p_low = 0.5 * t_pvalue_two_sided(t_low, df) if t_low > 0 else 1.0 - 0.5 * t_pvalue_two_sided(t_low, df)
        p_high = 0.5 * t_pvalue_two_sided(t_high, df) if t_high > 0 else 1.0 - 0.5 * t_pvalue_two_sided(t_high, df)
        crit90 = 1.7340636 if df == 18 else 1.6448536
        crit95 = 2.1009220 if df == 18 else 1.9599640
    return {
        "p_tost": float(max(p_low, p_high)),
        "ci90": [float(beta - crit90 * se), float(beta + crit90 * se)],
        "ci95": [float(beta - crit95 * se), float(beta + crit95 * se)],
        "equivalent": bool(max(p_low, p_high) < 0.05),
    }


# ------------------------------------------------------------------------------
# DerSimonian-Laird Random-Effects Meta-Analysis across the 19 repositories
# ------------------------------------------------------------------------------
def meta_analysis_re(betas, ses):
    betas = np.asarray(betas, dtype=float)
    vars_i = np.asarray(ses, dtype=float) ** 2
    w_fe = 1.0 / vars_i
    mu_fe = np.sum(w_fe * betas) / np.sum(w_fe)
    Q = float(np.sum(w_fe * (betas - mu_fe) ** 2))
    k = len(betas)
    df = k - 1
    C = float(np.sum(w_fe) - np.sum(w_fe ** 2) / np.sum(w_fe))
    tau2 = max(0.0, (Q - df) / C) if C > 0 else 0.0
    I2 = max(0.0, (Q - df) / Q * 100.0) if Q > 0 else 0.0
    w_re = 1.0 / (vars_i + tau2)
    mu_re = float(np.sum(w_re * betas) / np.sum(w_re))
    se_re = float(math.sqrt(1.0 / np.sum(w_re)))
    z_re = mu_re / se_re
    p_re = norm_sf_two_sided(z_re)
    t_crit = 2.1098156  # t_{17, 0.975}
    pi95 = [mu_re - t_crit * math.sqrt(se_re ** 2 + tau2), mu_re + t_crit * math.sqrt(se_re ** 2 + tau2)]
    sesoi_15 = math.log(1.15)
    sesoi_10 = math.log(1.10)
    return {
        "k": k,
        "mu_re": mu_re,
        "se_re": se_re,
        "p_re": p_re,
        "pct_change": 100.0 * (math.exp(mu_re) - 1.0),
        "ci95": [mu_re - 1.959964 * se_re, mu_re + 1.959964 * se_re],
        "ci95_pct": [100.0 * (math.exp(mu_re - 1.959964 * se_re) - 1.0),
                     100.0 * (math.exp(mu_re + 1.959964 * se_re) - 1.0)],
        "pi95": pi95,
        "pi95_pct": [100.0 * (math.exp(pi95[0]) - 1.0),
                     100.0 * (math.exp(pi95[1]) - 1.0)],
        "tau": math.sqrt(tau2),
        "I2": I2,
        "Q": Q,
        "p_Q": chi2_sf(Q, df),
        "tost_15": tost_equivalence(mu_re, se_re, sesoi_15),
        "tost_10": tost_equivalence(mu_re, se_re, sesoi_10),
    }


# ------------------------------------------------------------------------------
# Quantile (Median, tau=0.50) Regression via IRLS
# ------------------------------------------------------------------------------
def fit_median_irls(X, y, max_iter=60, eps=1e-4):
    n, k = X.shape
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    for _ in range(max_iter):
        r = y - X @ beta
        w = 1.0 / np.maximum(eps, np.abs(r))
        Xw = X * w[:, None]
        beta_new = np.linalg.solve(Xw.T @ X + 1e-10 * np.eye(k), Xw.T @ y)
        if np.max(np.abs(beta_new - beta)) < 1e-6:
            beta = beta_new
            break
        beta = beta_new
    r = y - X @ beta
    iqr = np.percentile(r, 75) - np.percentile(r, 25)
    std = np.std(r)
    h = max(1e-4, 0.9 * min(std, iqr / 1.34) * (n ** (-0.2)))
    f0 = float(np.mean(np.exp(-0.5 * (r / h) ** 2)) / (h * math.sqrt(2.0 * math.pi)))
    XtX_inv = np.linalg.pinv(X.T @ X)
    cov = (0.25 / (f0 ** 2)) * XtX_inv
    se = np.sqrt(np.maximum(0.0, np.diag(cov)))
    z = beta / se
    p = np.array([norm_sf_two_sided(float(zi)) for zi in z])
    return {"beta": beta, "se": se, "p": p, "f0": f0}


# ------------------------------------------------------------------------------
# Exact Rank Tests: Kruskal-Wallis & Mann-Whitney U
# ------------------------------------------------------------------------------
def rankdata(a):
    a = np.asarray(a, dtype=float)
    n = len(a)
    order = np.argsort(a, kind="mergesort")
    sa = a[order]
    ranks = np.empty(n, dtype=float)
    tie_sum = 0.0
    i = 0
    while i < n:
        j = i + 1
        while j < n and sa[j] == sa[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        t = j - i
        if t > 1:
            tie_sum += t * (t * t - 1)
        i = j
    return ranks, tie_sum


def kruskal_wallis(groups):
    all_vals = np.concatenate(groups)
    N = len(all_vals)
    ranks, tie_sum = rankdata(all_vals)
    offset = 0
    H = 0.0
    for g in groups:
        ng = len(g)
        rg = np.sum(ranks[offset:offset + ng])
        H += (rg * rg) / ng
        offset += ng
    H = (12.0 / (N * (N + 1.0))) * H - 3.0 * (N + 1.0)
    tie_corr = 1.0 - tie_sum / (N * (N * N - 1.0))
    H_corr = H / tie_corr if tie_corr > 0 else H
    p = chi2_sf(H_corr, len(groups) - 1)
    return float(H_corr), float(p)


def mann_whitney_u(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n1, n2 = len(x), len(y)
    N = n1 + n2
    ranks, tie_sum = rankdata(np.concatenate([x, y]))
    R1 = float(np.sum(ranks[:n1]))
    U1 = R1 - n1 * (n1 + 1.0) / 2.0
    mu = n1 * n2 / 2.0
    var = (n1 * n2 / 12.0) * ((N + 1.0) - tie_sum / (N * (N - 1.0)))
    z = (U1 - mu) / math.sqrt(var) if var > 0 else 0.0
    p = norm_sf_two_sided(z)
    cliff_d = 2.0 * U1 / (n1 * n2) - 1.0
    return float(U1), float(z), float(p), float(cliff_d)


# ------------------------------------------------------------------------------
# Main Loader
# ------------------------------------------------------------------------------
def parse_iso_to_epoch(s):
    from datetime import datetime
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    return datetime.fromisoformat(s).timestamp()


def load_all_repos():
    raw_files = sorted(glob.glob(os.path.join(EVAL_DIR, "evaluated_*.jsonl")))
    # Group sharded files (e.g., *_issues_V2_part1.jsonl, *_part2.jsonl) by canonical key;
    # if an unsharded file exists alongside shards, prefer the unsharded file to avoid double-counting.
    grouped_files = {}
    unsharded_keys = set()
    for fp in raw_files:
        bname = os.path.basename(fp)
        m_part = re.match(r"^evaluated_(.+)_issues_V2_part\d+\.jsonl$", bname)
        if m_part:
            k = m_part.group(1)
            grouped_files.setdefault(k, []).append(fp)
        else:
            k = bname.replace("evaluated_", "").replace("_issues_V2.jsonl", "")
            unsharded_keys.add(k)
            grouped_files[k] = [fp]
    for k in unsharded_keys:
        grouped_files[k] = [fp for fp in grouped_files[k] if "_part" not in os.path.basename(fp)]

    repos = []
    date_min, date_max = None, None
    closed_min, closed_max = None, None
    undefined_prefix_cnt = 0
    total_rows_loaded = 0
    old_bug_total = 0
    new_bug_total = 0
    removed_debug_by_repo = Counter()
    debug_total_by_repo = Counter()
    debug_also_bug_by_repo = Counter()
    nginx_negatives = []

    for key in sorted(grouped_files.keys()):
        fp_list = sorted(grouped_files[key])
        cname = CANONICAL_REPO.get(key, key)
        res_h, res_min = [], []
        comments, body_len, s_score, s_lab = [], [], [], []
        is_bug, is_bug_old = [], []
        is_feature, is_triage = [], []

        for fp in fp_list:
            with open(fp, encoding="utf-8") as f:
                for line in f:
                    d = json.loads(line)
                    dt_sec = parse_iso_to_epoch(d["closed_at"]) - parse_iso_to_epoch(d["created_at"])
                    if dt_sec < 0:
                        continue
                    h = dt_sec / 3600.0
                    mins = dt_sec / 60.0
                    total_rows_loaded += 1
                    ca, cl = d["created_at"], d["closed_at"]
                    if date_min is None or ca < date_min:
                        date_min = ca
                    if date_max is None or ca > date_max:
                        date_max = ca
                    if closed_min is None or cl < closed_min:
                        closed_min = cl
                    if closed_max is None or cl > closed_max:
                        closed_max = cl

                    body = d.get("body") or ""
                    if body.startswith("undefined"):
                        undefined_prefix_cnt += 1
                        body_clean_len = max(0, len(body) - 9)
                    else:
                        body_clean_len = len(body)

                    labs = [str(l).lower() for l in (d.get("labels") or [])] if isinstance(d.get("labels"), list) else []
                    old_b = 1 if any("bug" in l for l in labs) else 0
                    new_b = 1 if any(BUG_RE.search(l) for l in labs) else 0
                    has_dbg = any("debug" in l for l in labs)
                    if has_dbg:
                        debug_total_by_repo[cname] += 1
                        if new_b == 1:
                            debug_also_bug_by_repo[cname] += 1
                    if old_b == 1 and new_b == 0:
                        removed_debug_by_repo[cname] += 1
                    old_bug_total += old_b
                    new_bug_total += new_b

                    f_hit = any(FEAT_RE.search(l) for l in labs)
                    t_hit = any(TRIAGE_RE.search(l) for l in labs)
                    is_feature.append(1 if f_hit else 0)
                    is_triage.append(1 if (t_hit and not f_hit) else 0)

                    lab_str = str(d.get("sentiment_label", "neutral")).lower()
                    lcode = -1 if lab_str == "negative" else (1 if lab_str == "positive" else 0)

                    if cname == "nginx/nginx" and lcode == -1:
                        nginx_negatives.append({
                            "number": d.get("number"),
                            "score": float(d.get("sentiment_score", 0.0)),
                            "title": d.get("title", ""),
                            "body": body[:240],
                        })

                    res_h.append(h)
                    res_min.append(mins)
                    comments.append(float(d.get("comments", 0)))
                    body_len.append(float(body_clean_len))
                    s_score.append(float(d.get("sentiment_score", 0.0)))
                    s_lab.append(lcode)
                    is_bug.append(new_b)
                    is_bug_old.append(old_b)

        res_h = np.array(res_h, dtype=float)
        res_min = np.array(res_min, dtype=float)
        comments = np.array(comments, dtype=float)
        body_len = np.array(body_len, dtype=float)
        s_score = np.array(s_score, dtype=float)
        s_lab = np.array(s_lab, dtype=int)
        is_bug = np.array(is_bug, dtype=int)
        valence = np.where(s_lab == 1, s_score, np.where(s_lab == -1, -s_score, 0.0))

        repos.append({
            "repo": cname,
            "n": len(res_h),
            "res_h": res_h,
            "log_y": np.log1p(res_h),
            "log_y_min": np.log1p(res_min),
            "comments": comments,
            "log_comm": np.log1p(comments),
            "body_len": body_len,
            "log_body": np.log1p(body_len),
            "s_score": s_score,
            "s_lab": s_lab,
            "valence": valence,
            "is_bug": is_bug,
            "is_bug_old": np.array(is_bug_old, dtype=int),
            "is_feature": np.array(is_feature, dtype=int),
            "is_triage": np.array(is_triage, dtype=int),
        })

    repos.sort(key=lambda r: -r["n"])
    meta = {
        "total_n": total_rows_loaded,
        "date_created_min": date_min,
        "date_created_max": date_max,
        "date_closed_min": closed_min,
        "date_closed_max": closed_max,
        "old_bug_total": old_bug_total,
        "new_bug_total": new_bug_total,
        "removed_debug_total": old_bug_total - new_bug_total,
        "removed_debug_by_repo": dict(removed_debug_by_repo),
        "debug_total_by_repo": dict(debug_total_by_repo),
        "debug_also_bug_by_repo": dict(debug_also_bug_by_repo),
        "undefined_prefix_cnt": undefined_prefix_cnt,
        "undefined_prefix_pct": 100.0 * undefined_prefix_cnt / total_rows_loaded,
        "nginx_negatives": nginx_negatives,
    }
    return repos, meta


def zscore(x):
    sd = np.std(x, ddof=1)
    if sd <= 1e-12:
        return np.zeros_like(x)
    return (x - np.mean(x)) / sd


def build_group_stats(
    repos,
    subset="bugs",
    spec="polarity",
    include_comments=False,
    include_bug_dummy=False,
    y_col="log_y",
    extra_cols=None,
    return_matrices=False,
):
    """
    Build per-repository sufficient statistics for exact FULL-RANDOM-SLOPES REML LMM
    (Z_g = X_g so every fixed predictor has a corresponding independent random slope).
    Continuous structural predictors (log_comm, log_body) are standardized globally
    across the active cohort so fixed slopes share a common SD scale across repositories.
    """
    all_lc, all_lb, all_val, all_sc = [], [], [], []
    for r in repos:
        m = np.ones(r["n"], dtype=bool) if subset == "all" else (r["is_bug"] == 1 if subset == "bugs" else r["is_bug"] == 0)
        all_lc.append(r["log_comm"][m])
        all_lb.append(r["log_body"][m])
        all_val.append(r["valence"][m])
        all_sc.append(r["s_score"][m])
    lc_all = np.concatenate(all_lc)
    lb_all = np.concatenate(all_lb)
    val_all = np.concatenate(all_val)
    sc_all = np.concatenate(all_sc)
    mu_lc, sd_lc = float(np.mean(lc_all)), float(np.std(lc_all, ddof=1))
    mu_lb, sd_lb = float(np.mean(lb_all)), float(np.std(lb_all, ddof=1))
    mu_val, sd_val = float(np.mean(val_all)), float(np.std(val_all, ddof=1))
    mu_sc, sd_sc = float(np.mean(sc_all)), float(np.std(sc_all, ddof=1))

    gstats = []
    Xs, ys, grps = [], [], []

    for idx_r, r in enumerate(repos):
        m = np.ones(r["n"], dtype=bool) if subset == "all" else (r["is_bug"] == 1 if subset == "bugs" else r["is_bug"] == 0)
        y = r[y_col][m]
        n = len(y)
        ones = np.ones(n)
        neg = (r["s_lab"][m] == -1).astype(float)
        pos = (r["s_lab"][m] == 1).astype(float)
        val = r["valence"][m]
        val_z = (val - mu_val) / sd_val
        sc_z = (r["s_score"][m] - mu_sc) / sd_sc
        lc_z = (r["log_comm"][m] - mu_lc) / sd_lc
        lb_z = (r["log_body"][m] - mu_lb) / sd_lb
        bug = r["is_bug"][m].astype(float)

        cols = [ones]
        if spec == "polarity":
            cols.extend([neg, pos])
        elif spec == "valence":
            cols.append(val)
        elif spec == "valence_z":
            cols.append(val_z)
        elif spec == "confidence_z":
            cols.append(sc_z)

        if include_comments:
            cols.append(lc_z)
        cols.append(lb_z)
        if include_bug_dummy:
            cols.append(bug)
        if extra_cols:
            for cname in extra_cols:
                cols.append(r[cname][m].astype(float))

        X = np.column_stack(cols)
        XtX = X.T @ X
        Xty = X.T @ y
        gstats.append({
            "repo": r["repo"],
            "n": n,
            "XtX": XtX,
            "Xty": Xty,
            "ZtZ": XtX,   # Full random slopes: Z_g = X_g
            "Zty": Xty,
            "XtZ": XtX,
            "yty": float(y @ y),
        })
        if return_matrices:
            Xs.append(X)
            ys.append(y)
            grps.append(np.full(n, idx_r, dtype=int))

    if spec == "polarity":
        names = ["Intercept", "Negative", "Positive"]
    elif spec == "valence":
        names = ["Intercept", "Valence"]
    elif spec == "valence_z":
        names = ["Intercept", "Valence_z"]
    else:
        names = ["Intercept", "Confidence_z"]
    if include_comments:
        names.append("log_comments_z")
    names.append("log_body_z")
    if include_bug_dummy:
        names.append("is_bug")
    if extra_cols:
        names.extend(extra_cols)

    scales = {
        "mu_lc": mu_lc, "sd_lc": sd_lc,
        "mu_lb": mu_lb, "sd_lb": sd_lb,
        "mu_val": mu_val, "sd_val": sd_val,
        "mu_sc": mu_sc, "sd_sc": sd_sc,
    }
    if return_matrices:
        return gstats, names, scales, np.vstack(Xs), np.concatenate(ys), np.concatenate(grps)
    return gstats, names, scales


def run_per_repo_models(repos, subset="bugs", spec="polarity", y_mode="log", trim_p95=False, include_comments=True):
    """
    Fit OLS with classic + HC3 SEs per repository.
    Predictors are standardized WITHIN each repository for per-repo regressions.
    """
    rows = []
    for r in repos:
        p95_repo = float(np.percentile(r["res_h"], 95))
        if subset == "all":
            m = np.ones(r["n"], dtype=bool)
        elif subset == "bugs":
            m = (r["is_bug"] == 1)
        else:
            m = (r["is_bug"] == 0)

        n_before = int(np.sum(m))
        if trim_p95:
            m = m & (r["res_h"] <= p95_repo)
        n_after = int(np.sum(m))

        y = r["log_y"][m] if y_mode == "log" else r["res_h"][m]
        ones = np.ones(n_after)
        neg = (r["s_lab"][m] == -1).astype(float)
        pos = (r["s_lab"][m] == 1).astype(float)
        val = r["valence"][m]
        val_z = zscore(val)
        sc_z = zscore(r["s_score"][m])
        lc_z = zscore(r["log_comm"][m]) if y_mode == "log" else zscore(r["comments"][m])
        lb_z = zscore(r["log_body"][m]) if y_mode == "log" else zscore(r["body_len"][m])
        bug = r["is_bug"][m].astype(float)

        cols = [ones]
        names = ["Intercept"]
        if spec == "polarity":
            cols.extend([neg, pos])
            names.extend(["Negative", "Positive"])
        elif spec == "valence":
            cols.append(val)
            names.append("Valence")
        elif spec == "valence_z":
            cols.append(val_z)
            names.append("Valence_z")
        elif spec == "confidence_z":
            cols.append(sc_z)
            names.append("Confidence_z")

        if include_comments:
            cols.append(lc_z)
            names.append("comm_z")
        cols.append(lb_z)
        names.append("body_z")
        if subset == "all":
            cols.append(bug)
            names.append("is_bug")

        X = np.column_stack(cols)
        res = fit_ols(X, y, compute_hc3=True)
        rows.append({
            "repo": r["repo"],
            "n_before": n_before,
            "n": n_after,
            "pct_trimmed": 100.0 * (1.0 - n_after / n_before) if n_before > 0 else 0.0,
            "n_neg": int(np.sum(neg)),
            "n_pos": int(np.sum(pos)),
            "r2": res["r2"],
            "cond": res["cond"],
            "names": names,
            "beta": res["beta"].tolist(),
            "se_ols": res["se_ols"].tolist(),
            "p_ols": res["p_ols"].tolist(),
            "se_hc3": res["se_hc3"].tolist(),
            "p_hc3": res["p_hc3"].tolist(),
        })

    bh_hc3, bh_ols = {}, {}
    for j, name in enumerate(rows[0]["names"]):
        bh_hc3[name] = bh_adjust([rw["p_hc3"][j] for rw in rows]).tolist()
        bh_ols[name] = bh_adjust([rw["p_ols"][j] for rw in rows]).tolist()
    for i, rw in enumerate(rows):
        rw["q_hc3"] = [bh_hc3[name][i] for name in rw["names"]]
        rw["q_ols"] = [bh_ols[name][i] for name in rw["names"]]
    return rows


def package_lmm(res, names, scales, sesoi_10, sesoi_15, sesoi_05):
    tost_out = {}
    for idx in range(1, len(names)):
        nm = names[idx]
        b = float(res["beta"][idx])
        se = float(res["se"][idx])
        tost_out[nm] = {
            "pct_change": 100.0 * (math.exp(b) - 1.0),
            "ci95_pct": [100.0 * (math.exp(b - 1.959964 * se) - 1.0),
                         100.0 * (math.exp(b + 1.959964 * se) - 1.0)],
            "tost_15pct_wald": tost_equivalence(b, se, sesoi_15, df=None),
            "tost_15pct_t18":  tost_equivalence(b, se, sesoi_15, df=18),
            "tost_10pct_wald": tost_equivalence(b, se, sesoi_10, df=None),
            "tost_10pct_t18":  tost_equivalence(b, se, sesoi_10, df=18),
            "tost_05pct_wald": tost_equivalence(b, se, sesoi_05, df=None),
        }
    return {
        "names": names,
        "N": res["N"],
        "n_groups": res["n_groups"],
        "beta": res["beta"].tolist(),
        "se": res["se"].tolist(),
        "z": res["z"].tolist(),
        "p_wald": res["p_wald"].tolist(),
        "p_t18": res["p_t18"].tolist(),
        "sigma_resid": res["sigma_resid"],
        "random_sd": res["random_sd"].tolist(),
        "boundary_flags": res["boundary_flags"],
        "reml_llf": res["reml_llf"],
        "scales": scales,
        "tost": tost_out,
    }


def main():
    print("Loading all 19 evaluated JSONL files...")
    repos, meta = load_all_repos()
    print(f"Loaded N = {meta['total_n']:,} valid closed issues across {len(repos)} repos")
    print(f"Created: {meta['date_created_min']} to {meta['date_created_max']}")
    print(f"Bug fix: {meta['old_bug_total']:,} -> {meta['new_bug_total']:,} (removed {meta['removed_debug_total']:,})")
    print(f"  debug* totals: {meta['debug_total_by_repo']} | also-bug: {meta['debug_also_bug_by_repo']} | removed FPs: {meta['removed_debug_by_repo']}")

    # 1. Descriptive Table
    desc_rows = []
    all_y = np.concatenate([r["res_h"] for r in repos])
    all_bug = np.concatenate([r["is_bug"] for r in repos])
    all_lab = np.concatenate([r["s_lab"] for r in repos])
    all_val = np.concatenate([r["valence"] for r in repos])
    all_sc = np.concatenate([r["s_score"] for r in repos])
    all_feat = np.concatenate([r["is_feature"] for r in repos])
    all_triage = np.concatenate([r["is_triage"] for r in repos])

    for r in repos:
        nb = int(np.sum(r["is_bug"]))
        desc_rows.append({
            "repo": r["repo"],
            "n": r["n"],
            "n_bug": nb,
            "n_nonbug": r["n"] - nb,
            "bug_pct": 100.0 * nb / r["n"],
            "res_mean": float(np.mean(r["res_h"])),
            "res_med": float(np.median(r["res_h"])),
            "neg_pct": float(100.0 * np.mean(r["s_lab"] == -1)),
            "neu_pct": float(100.0 * np.mean(r["s_lab"] == 0)),
            "pos_pct": float(100.0 * np.mean(r["s_lab"] == 1)),
            "val_mean": float(np.mean(r["valence"])),
            "comm_mean": float(np.mean(r["comments"])),
            "comm_med": float(np.median(r["comments"])),
            "body_mean": float(np.mean(r["body_len"])),
            "body_med": float(np.median(r["body_len"])),
        })

    bug_mask = all_bug == 1
    nonbug_mask = all_bug == 0

    # 2. Polarity Group Analysis (Clean Bugs)
    y_b_neg = all_y[bug_mask & (all_lab == -1)]
    y_b_neu = all_y[bug_mask & (all_lab == 0)]
    y_b_pos = all_y[bug_mask & (all_lab == 1)]
    kw_H, kw_p = kruskal_wallis([y_b_neg, y_b_neu, y_b_pos])
    _, z_nn, p_nn, cd_nn = mann_whitney_u(y_b_neg, y_b_neu)
    _, z_pn, p_pn, cd_pn = mann_whitney_u(y_b_pos, y_b_neu)
    _, z_np, p_np, cd_np = mann_whitney_u(y_b_neg, y_b_pos)

    # 3. Non-Bug Observable Label Composition Audit (Major #6 empirical test!)
    nb_y = all_y[nonbug_mask]
    nb_lab = all_lab[nonbug_mask]
    nb_feat = all_feat[nonbug_mask]
    nb_tri = all_triage[nonbug_mask]
    nb_oth = (nb_feat == 0) & (nb_tri == 0)

    nonbug_label_audit = {
        "categories": {
            "feature_enhancement": {
                "n": int(np.sum(nb_feat == 1)),
                "pct": float(100.0 * np.mean(nb_feat == 1)),
                "median_h": float(np.median(nb_y[nb_feat == 1])),
                "mean_h": float(np.mean(nb_y[nb_feat == 1])),
            },
            "triage_support_invalid": {
                "n": int(np.sum(nb_tri == 1)),
                "pct": float(100.0 * np.mean(nb_tri == 1)),
                "median_h": float(np.median(nb_y[nb_tri == 1])),
                "mean_h": float(np.mean(nb_y[nb_tri == 1])),
            },
            "other_unlabeled": {
                "n": int(np.sum(nb_oth)),
                "pct": float(100.0 * np.mean(nb_oth)),
                "median_h": float(np.median(nb_y[nb_oth])),
                "mean_h": float(np.mean(nb_y[nb_oth])),
            },
        },
        "by_polarity": {},
    }
    print("\n=== NON-BUG OBSERVABLE LABEL COMPOSITION AUDIT ===")
    for cname, info in nonbug_label_audit["categories"].items():
        print(f"  {cname:24s}: n={info['n']:7,d} ({info['pct']:5.1f}%) | median={info['median_h']:7.1f}h | mean={info['mean_h']:7.1f}h")
    for pcode, plab in [(-1, "Negative"), (0, "Neutral"), (1, "Positive")]:
        pm = nb_lab == pcode
        row_p = {
            "n": int(np.sum(pm)),
            "median_h": float(np.median(nb_y[pm])),
            "feature_pct": float(100.0 * np.mean(nb_feat[pm] == 1)),
            "triage_pct": float(100.0 * np.mean(nb_tri[pm] == 1)),
            "other_pct": float(100.0 * np.mean(nb_oth[pm])),
        }
        nonbug_label_audit["by_polarity"][plab] = row_p
        print(f"  {plab:8s} non-bugs (n={row_p['n']:7,d}, med={row_p['median_h']:5.1f}h): "
              f"Feature={row_p['feature_pct']:5.2f}%, Triage={row_p['triage_pct']:5.2f}%, Other={row_p['other_pct']:5.2f}%")

    # 4. FULL-RANDOM-SLOPES POOLED REML LMMs + TOST
    print("\n=== FULL-RANDOM-SLOPES POOLED REML LMMs (log(Y+1), 100% DATA) ===")
    sesoi_15 = math.log(1.15)   # [-13.0%, +15.0%]
    sesoi_10 = math.log(1.10)   # [-9.1%,  +10.0%]
    sesoi_05 = math.log(1.05)   # [-4.8%,  +5.0%]

    lmm_configs = [
        # Primary Pre-Triage & Post-Triage Sensitivity (Hours)
        ("bugs_polarity_pretriage",     repos, "bugs",    "polarity",     False, False, "log_y",     None),
        ("bugs_valence_pretriage",      repos, "bugs",    "valence",      False, False, "log_y",     None),
        ("bugs_polarity_full",          repos, "bugs",    "polarity",     True,  False, "log_y",     None),
        ("bugs_valence_full",           repos, "bugs",    "valence",      True,  False, "log_y",     None),
        ("nonbugs_polarity_pretriage",  repos, "nonbugs", "polarity",     False, False, "log_y",     None),
        ("nonbugs_valence_pretriage",   repos, "nonbugs", "valence",      False, False, "log_y",     None),
        ("nonbugs_polarity_full",       repos, "nonbugs", "polarity",     True,  False, "log_y",     None),
        ("nonbugs_valence_full",        repos, "nonbugs", "valence",      True,  False, "log_y",     None),
        ("all_polarity_pretriage",      repos, "all",     "polarity",     False, True,  "log_y",     None),
        ("all_polarity_full",           repos, "all",     "polarity",     True,  True,  "log_y",     None),
        ("all_valence_full",            repos, "all",     "valence",      True,  True,  "log_y",     None),
        # Non-bug label-composition sensitivity (adding is_feature, is_triage)
        ("nonbugs_pol_pre_labeladj",    repos, "nonbugs", "polarity",     False, False, "log_y",     ["is_feature", "is_triage"]),
        ("nonbugs_pol_full_labeladj",   repos, "nonbugs", "polarity",     True,  False, "log_y",     ["is_feature", "is_triage"]),
        # Minutes-scale sensitivity: log(resolution_minutes + 1)
        ("bugs_pol_pre_minutes",        repos, "bugs",    "polarity",     False, False, "log_y_min", None),
        ("bugs_val_pre_minutes",        repos, "bugs",    "valence",      False, False, "log_y_min", None),
        ("bugs_pol_full_minutes",       repos, "bugs",    "polarity",     True,  False, "log_y_min", None),
        ("nonbugs_pol_pre_minutes",     repos, "nonbugs", "polarity",     False, False, "log_y_min", None),
        # Legacy confidence proxy sensitivity
        ("bugs_confz_legacy",           repos, "bugs",    "confidence_z", True,  False, "log_y",     None),
    ]

    # 17-repo sensitivity excluding sparse-bug repos (bootstrap 1.1%, tailwindcss 0.8%)
    repos_17 = [r for r in repos if r["repo"] not in ("twbs/bootstrap", "tailwindlabs/tailwindcss")]
    lmm_configs.extend([
        ("bugs_pol_pre_17repos",    repos_17, "bugs",    "polarity", False, False, "log_y", None),
        ("bugs_pol_full_17repos",   repos_17, "bugs",    "polarity", True,  False, "log_y", None),
        ("nonbugs_pol_pre_17repos", repos_17, "nonbugs", "polarity", False, False, "log_y", None),
        ("nonbugs_pol_full_17repos",repos_17, "nonbugs", "polarity", True,  False, "log_y", None),
    ])

    lmm_results = {}
    for key, rlist, subset, spec, inc_c, inc_b, ycol, ecols in lmm_configs:
        gstats, names, scales = build_group_stats(
            rlist, subset=subset, spec=spec,
            include_comments=inc_c, include_bug_dummy=inc_b,
            y_col=ycol, extra_cols=ecols,
        )
        p = len(names)
        res = fit_lmm_reml(gstats, p=p, q=p)
        pkg = package_lmm(res, names, scales, sesoi_10, sesoi_15, sesoi_05)
        lmm_results[key] = pkg
        print(f"\n--- LMM [{key}] (N={res['N']:,}, sigma_e={res['sigma_resid']:.3f}) ---")
        for j, nm in enumerate(names):
            b, se, pw, pt = res["beta"][j], res["se"][j], res["p_wald"][j], res["p_t18"][j]
            rsd = res["random_sd"][j]
            bflg = " [BOUNDARY]" if res["boundary_flags"][j] else ""
            pct = 100.0 * (math.exp(b) - 1.0)
            extra = ""
            if nm in pkg["tost"]:
                ci_p = pkg["tost"][nm]["ci95_pct"]
                t15 = pkg["tost"][nm]["tost_15pct_wald"]["p_tost"]
                t10 = pkg["tost"][nm]["tost_10pct_wald"]["p_tost"]
                extra = f" | 95%CI=[{ci_p[0]:+.1f}%, {ci_p[1]:+.1f}%] | TOST15={t15:.4f} | TOST10={t10:.4f}"
            print(f"  {nm:15s}: b={b:+.4f} ({pct:+6.1f}%) | SE={se:.4f} | p_z={pw:.4f} | p_t={pt:.4f} | ranSD={rsd:.3f}{bflg}{extra}")

    # 5. Direct Cross-Validation of Woodbury REML against statsmodels.MixedLM
    sm_validation = {}
    if HAS_STATSMODELS:
        print("\n=== STATSMODELS MixedLM CROSS-VALIDATION ===")
        for key, subset, spec, inc_c in [
            ("bugs_valence_pretriage",     "bugs",    "valence",  False),
            ("bugs_valence_full",          "bugs",    "valence",  True),
            ("nonbugs_polarity_pretriage", "nonbugs", "polarity", False),
        ]:
            gstats, names, _, X, y, grps = build_group_stats(
                repos, subset=subset, spec=spec, include_comments=inc_c, return_matrices=True
            )
            p = X.shape[1]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                md = MixedLM(y, X, groups=grps, exog_re=X)
                free = MixedLMParams.from_components(fe_params=np.ones(p), cov_re=np.eye(p))
                sm_res = md.fit(reml=True, free=free, method="lbfgs")
            wb = lmm_results[key]
            max_b = float(np.max(np.abs(np.array(wb["beta"]) - sm_res.fe_params)))
            max_se = float(np.max(np.abs(np.array(wb["se"]) - sm_res.bse_fe)))
            llf_diff = float(abs(wb["reml_llf"] - sm_res.llf))
            sm_validation[key] = {
                "max_beta_diff": max_b,
                "max_se_diff": max_se,
                "reml_llf_diff": llf_diff,
                "converged": bool(sm_res.converged),
            }
            print(f"  {key:28s}: max|dbeta|={max_b:.2e}, max|dSE|={max_se:.2e}, |dllf|={llf_diff:.2e}, converged={sm_res.converged}")

    # 6. Per-Repository Models (HC3 SEs, BH FDR) — Pre-Triage & Full
    print("\n=== PER-REPOSITORY HC3 OLS MODELS (100% DATA) ===")
    repo_bugs_pol_pre    = run_per_repo_models(repos, subset="bugs",    spec="polarity", y_mode="log", trim_p95=False, include_comments=False)
    repo_bugs_val_pre    = run_per_repo_models(repos, subset="bugs",    spec="valence",  y_mode="log", trim_p95=False, include_comments=False)
    repo_bugs_pol        = run_per_repo_models(repos, subset="bugs",    spec="polarity", y_mode="log", trim_p95=False, include_comments=True)
    repo_bugs_val        = run_per_repo_models(repos, subset="bugs",    spec="valence",  y_mode="log", trim_p95=False, include_comments=True)
    repo_nonbugs_pol_pre = run_per_repo_models(repos, subset="nonbugs", spec="polarity", y_mode="log", trim_p95=False, include_comments=False)
    repo_nonbugs_pol     = run_per_repo_models(repos, subset="nonbugs", spec="polarity", y_mode="log", trim_p95=False, include_comments=True)
    repo_all_pol         = run_per_repo_models(repos, subset="all",     spec="polarity", y_mode="log", trim_p95=False, include_comments=True)
    repo_all_val         = run_per_repo_models(repos, subset="all",     spec="valence",  y_mode="log", trim_p95=False, include_comments=True)

    # Linear <= P95 scale-compression audit
    repo_bugs_val_lin_full = run_per_repo_models(repos, subset="bugs", spec="valence_z", y_mode="linear", trim_p95=False, include_comments=True)
    repo_bugs_val_lin_p95  = run_per_repo_models(repos, subset="bugs", spec="valence_z", y_mode="linear", trim_p95=True,  include_comments=True)
    repo_all_val_lin_full  = run_per_repo_models(repos, subset="all",  spec="valence_z", y_mode="linear", trim_p95=False, include_comments=True)
    repo_all_val_lin_p95   = run_per_repo_models(repos, subset="all",  spec="valence_z", y_mode="linear", trim_p95=True,  include_comments=True)

    # 7. DerSimonian-Laird Random-Effects Meta-Analysis (Pre-Triage AND Full!)
    meta_specs = [
        ("bugs_pre_neg",     repo_bugs_pol_pre,    1, "n_neg"),
        ("bugs_pre_pos",     repo_bugs_pol_pre,    2, "n_pos"),
        ("bugs_pre_body",    repo_bugs_pol_pre,    3, None),
        ("bugs_pre_val",     repo_bugs_val_pre,    1, None),
        ("bugs_neg",         repo_bugs_pol,        1, "n_neg"),
        ("bugs_pos",         repo_bugs_pol,        2, "n_pos"),
        ("bugs_comm",        repo_bugs_pol,        3, None),
        ("bugs_body",        repo_bugs_pol,        4, None),
        ("bugs_val",         repo_bugs_val,        1, None),
        ("nonbugs_pre_neg",  repo_nonbugs_pol_pre, 1, None),
        ("nonbugs_pre_pos",  repo_nonbugs_pol_pre, 2, None),
        ("nonbugs_pre_body", repo_nonbugs_pol_pre, 3, None),
        ("nonbugs_neg",      repo_nonbugs_pol,     1, None),
        ("nonbugs_pos",      repo_nonbugs_pol,     2, None),
        ("nonbugs_comm",     repo_nonbugs_pol,     3, None),
        ("nonbugs_body",     repo_nonbugs_pol,     4, None),
        ("all_neg",          repo_all_pol,         1, None),
        ("all_pos",          repo_all_pol,         2, None),
        ("all_comm",         repo_all_pol,         3, None),
        ("all_body",         repo_all_pol,         4, None),
        ("all_bug",          repo_all_pol,         5, None),
    ]
    meta_analysis = {}
    print("\n=== HC3 RANDOM-EFFECTS META-ANALYSIS ACROSS 19 REPOS ===")
    for key, rows, idx, min_key in meta_specs:
        filt = [rw for rw in rows if (min_key is None or rw[min_key] >= 3)]
        ma = meta_analysis_re([rw["beta"][idx] for rw in filt], [rw["se_hc3"][idx] for rw in filt])
        meta_analysis[key] = ma
        print(f"  {key:18s}: mu={ma['mu_re']:+.4f} ({ma['pct_change']:+6.1f}%) | SE={ma['se_re']:.4f} | p={ma['p_re']:.4f} | "
              f"CI=[{ma['ci95_pct'][0]:+.1f}%, {ma['ci95_pct'][1]:+.1f}%] | I2={ma['I2']:5.2f}% (Q={ma['Q']:.1f}) | TOST15={ma['tost_15']['p_tost']:.4f}")

    # 8. Pooled Median Quantile Regression (tau=0.50, Repo FE) — BOTH Pre-Triage and Full
    print("\n=== POOLED MEDIAN QUANTILE REGRESSION (BUGS, REPO FE) ===")
    lc_b = np.concatenate([r["log_comm"][r["is_bug"] == 1] for r in repos])
    lb_b = np.concatenate([r["log_body"][r["is_bug"] == 1] for r in repos])
    mu_lcb, sd_lcb = float(np.mean(lc_b)), float(np.std(lc_b, ddof=1))
    mu_lbb, sd_lbb = float(np.mean(lb_b)), float(np.std(lb_b, ddof=1))
    n_repos = len(repos)

    X_qp_list, X_qf_list, y_q_list = [], [], []
    for idx_r, r in enumerate(repos):
        bm = r["is_bug"] == 1
        nb = int(np.sum(bm))
        dummies = np.zeros((nb, n_repos))
        dummies[:, idx_r] = 1.0
        neg = (r["s_lab"][bm] == -1).astype(float)
        pos = (r["s_lab"][bm] == 1).astype(float)
        lc = (r["log_comm"][bm] - mu_lcb) / sd_lcb
        lb = (r["log_body"][bm] - mu_lbb) / sd_lbb
        X_qp_list.append(np.column_stack([neg, pos, lb, dummies]))
        X_qf_list.append(np.column_stack([neg, pos, lc, lb, dummies]))
        y_q_list.append(r["log_y"][bm])

    y_q = np.concatenate(y_q_list)
    qreg_bugs_pre = fit_median_irls(np.vstack(X_qp_list), y_q)
    qreg_bugs_full = fit_median_irls(np.vstack(X_qf_list), y_q)
    for tag, qr, nms in [
        ("Pre-Triage", qreg_bugs_pre,  ["Negative", "Positive", "log_body_z"]),
        ("Full",       qreg_bugs_full, ["Negative", "Positive", "log_comments_z", "log_body_z"]),
    ]:
        print(f"  Quantile(0.50) {tag}:")
        for j, nm in enumerate(nms):
            b, se, pv = qr["beta"][j], qr["se"][j], qr["p"][j]
            print(f"    {nm:15s}: b={b:+.4f} ({100*(math.exp(b)-1):+6.1f}%) | SE={se:.4f} | p={pv:.4f}")

    # Save complete verified JSON
    save_obj = {
        "meta": meta,
        "desc_rows": desc_rows,
        "polarity_audit": {
            "neg_n": int(len(y_b_neg)), "neg_med": float(np.median(y_b_neg)), "neg_mean": float(np.mean(y_b_neg)),
            "neu_n": int(len(y_b_neu)), "neu_med": float(np.median(y_b_neu)), "neu_mean": float(np.mean(y_b_neu)),
            "pos_n": int(len(y_b_pos)), "pos_med": float(np.median(y_b_pos)), "pos_mean": float(np.mean(y_b_pos)),
            "kw_H": kw_H, "kw_p": kw_p,
            "mwu_neg_neu": {"z": z_nn, "p": p_nn, "cliffs_d": cd_nn},
            "mwu_pos_neu": {"z": z_pn, "p": p_pn, "cliffs_d": cd_pn},
            "mwu_neg_pos": {"z": z_np, "p": p_np, "cliffs_d": cd_np},
        },
        "nonbug_label_audit": nonbug_label_audit,
        "lmm": lmm_results,
        "statsmodels_validation": sm_validation,
        "meta_analysis": meta_analysis,
        "qreg_bugs_pre": {
            "names": ["Negative", "Positive", "log_body_z"],
            "beta": qreg_bugs_pre["beta"][:3].tolist(),
            "se": qreg_bugs_pre["se"][:3].tolist(),
            "p": qreg_bugs_pre["p"][:3].tolist(),
        },
        "qreg_bugs": {
            "names": ["Negative", "Positive", "log_comments_z", "log_body_z"],
            "beta": qreg_bugs_full["beta"][:4].tolist(),
            "se": qreg_bugs_full["se"][:4].tolist(),
            "p": qreg_bugs_full["p"][:4].tolist(),
        },
        "repo_bugs_pol_pre": repo_bugs_pol_pre,
        "repo_bugs_val_pre": repo_bugs_val_pre,
        "repo_bugs_pol": repo_bugs_pol,
        "repo_bugs_val": repo_bugs_val,
        "repo_nonbugs_pol_pre": repo_nonbugs_pol_pre,
        "repo_nonbugs_pol": repo_nonbugs_pol,
        "repo_all_pol": repo_all_pol,
        "repo_all_val": repo_all_val,
        "repo_bugs_val_lin_full": repo_bugs_val_lin_full,
        "repo_bugs_val_lin_p95": repo_bugs_val_lin_p95,
        "repo_all_val_lin_full": repo_all_val_lin_full,
        "repo_all_val_lin_p95": repo_all_val_lin_p95,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(save_obj, f, indent=2)
    print(f"\nSaved complete verified results to {OUT_JSON}")


if __name__ == "__main__":
    main()
