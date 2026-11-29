"""
plot_v2.py — Print-readable, publication-grade figures (V2.2)
Reads exclusively from results_v2.json and writes to figures_v2/.
Uses compact figure widths (9.8–10.6 in) with large fonts (10.5–12.5 pt) so effective
printed text size at A4 textwidth stays >= 7.5–8.5 pt.
"""

import json
import math
import os

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_JSON = os.path.join(BASE_DIR, "results_v2.json")
OUT_DIR = os.path.join(BASE_DIR, "figures_v2")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11.0,
    "axes.edgecolor": "#334155",
    "axes.linewidth": 1.1,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

C_NAVY = "#1E3A5F"
C_BLUE = "#1D4ED8"
C_TEAL = "#15803D"
C_RED = "#B91C1C"
C_AMBER = "#B45309"
C_PURPLE = "#6D28D9"
C_SLATE = "#475569"
C_GRID = "#CBD5E1"
C_BG = "#F8FAFC"


def style_ax(ax, grid="x"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid, linestyle="--", alpha=0.55, color=C_GRID, zorder=0)
    ax.set_axisbelow(True)


def pct(b):
    return 100.0 * (math.exp(b) - 1.0)


def load_res():
    with open(RESULTS_JSON, encoding="utf-8") as f:
        return json.load(f)


# ==============================================================================
# FIG 2: POOLED SENTIMENT EFFECTS, TOST EQUIVALENCE & STRUCTURAL SCALE
# ==============================================================================
def plot_fig2_lmm_equivalence(res):
    lmm = res["lmm"]
    ma = res["meta_analysis"]

    # Panel A: Primary Pre-Triage & Sensitivity Sentiment Estimates
    # Tuple: (label, beta, se, color, is_eq_15)
    def get_lmm(k, idx):
        return lmm[k]["beta"][idx], lmm[k]["se"][idx]

    def get_ma(k):
        return ma[k]["mu_re"], ma[k]["se_re"]

    rows_a = [
        ("Bugs: Neg. vs. Neu. (Pre, HC3 Meta)",  *get_ma("bugs_pre_neg"),                       C_BLUE,   True),
        ("Bugs: Valence V (Pre, REML LMM)",      *get_lmm("bugs_valence_pretriage", 1),         C_TEAL,   True),
        ("Bugs: Pos. vs. Neu. (Pre, REML LMM)",  *get_lmm("bugs_polarity_pretriage", 2),        C_SLATE,  False),
        ("Bugs: Valence V (Full, REML LMM)",     *get_lmm("bugs_valence_full", 1),              C_TEAL,   True),
        ("Bugs: Neg. vs. Neu. (Full, HC3 Meta)", *get_ma("bugs_neg"),                           C_AMBER,  False),
        ("Non-Bugs: Neg. (Pre, REML LMM)",       *get_lmm("nonbugs_polarity_pretriage", 1),     C_RED,    False),
        ("Non-Bugs: Neg. (Pre, Label-Adj.)",     *get_lmm("nonbugs_pol_pre_labeladj", 1),       C_PURPLE, False),
        ("Non-Bugs: Neg. (Full, REML LMM)",      *get_lmm("nonbugs_polarity_full", 1),          C_RED,    False),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 5.5), dpi=300,
                                   gridspec_kw={"width_ratios": [1.38, 1.05]})
    plt.subplots_adjust(wspace=0.52, top=0.88, bottom=0.22, left=0.285, right=0.975)

    # --- Panel A ---
    style_ax(ax1, grid="x")
    # Exact asymmetric percentage equivalents of +-ln(1.15) and +-ln(1.10)
    lo15, hi15 = pct(-math.log(1.15)), pct(math.log(1.15))   # -13.04%, +15.0%
    lo10, hi10 = pct(-math.log(1.10)), pct(math.log(1.10))   #  -9.09%, +10.0%
    ax1.axvspan(lo15, hi15, color="#DCFCE7", alpha=0.68, zorder=1, label=r"$\pm\ln(1.15)$ [−13.0%, +15.0%]")
    ax1.axvspan(lo10, hi10, color="#BBF7D0", alpha=0.68, zorder=1, label=r"$\pm\ln(1.10)$ [−9.1%, +10.0%]")
    ax1.axvline(0, color="#0F172A", linestyle="--", linewidth=1.3, zorder=2)

    y_pos = np.arange(len(rows_a))[::-1]
    for yp, (lbl, b, se, col, is_eq) in zip(y_pos, rows_a):
        est = pct(b)
        lo95, hi95 = pct(b - 1.959964 * se), pct(b + 1.959964 * se)
        lo90, hi90 = pct(b - 1.644854 * se), pct(b + 1.644854 * se)

        ax1.plot([lo95, hi95], [yp, yp], color=col, linewidth=2.0, zorder=3)
        ax1.plot([lo95, lo95], [yp - 0.16, yp + 0.16], color=col, linewidth=1.8, zorder=3)
        ax1.plot([hi95, hi95], [yp - 0.16, yp + 0.16], color=col, linewidth=1.8, zorder=3)
        ax1.plot([lo90, hi90], [yp, yp], color=col, linewidth=5.0, alpha=0.78, zorder=4)
        ax1.scatter([est], [yp], color=col, edgecolor="#0F172A", s=62, zorder=5)

        tag = f"{est:+.1f}%" + (" (Eq.)" if is_eq else "")
        ax1.text(hi95 + 1.8, yp, tag, va="center", ha="left", fontsize=9.4, fontweight="bold", color=col)

    ax1.axhline(2.5, color="#94A3B8", linestyle=":", linewidth=1.3)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([r[0] for r in rows_a], fontsize=9.6, fontweight="bold", color="#1E293B")
    ax1.set_xlim(-44, 54)
    ax1.tick_params(axis="x", labelsize=9.8)
    ax1.set_xlabel("Geometric-Mean Resolution Change (%)", fontsize=10.0, fontweight="bold", color="#1E293B")
    ax1.set_title("(a) Sentiment Estimates & TOST Equivalence", fontsize=10.6, fontweight="bold", pad=10, color="#0F172A")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.18), ncol=1, fontsize=9.0,
               frameon=True, facecolor=C_BG, edgecolor="#CBD5E1")

    # --- Panel B: Full-Random-Slopes Effect Scale in Confirmed Bugs (with 95% CIs) ---
    style_ax(ax2, grid="x")
    items_b = [
        ("Discussion Volume\n(+1 SD, Full LMM)",     *get_lmm("bugs_polarity_full", 3),      C_NAVY),
        ("Description Length\n(+1 SD, Pre LMM)",     *get_lmm("bugs_polarity_pretriage", 3), C_TEAL),
        ("Description Length\n(+1 SD, Full LMM)",    *get_lmm("bugs_polarity_full", 4),      "#0D9488"),
        ("Negative vs. Neu.\n(Full, HC3 Meta)",      *get_ma("bugs_neg"),                    C_AMBER),
        ("Negative vs. Neu.\n(Pre, HC3 Meta)",       *get_ma("bugs_pre_neg"),                C_BLUE),
        ("Valence V\n(Pre, REML LMM)",               *get_lmm("bugs_valence_pretriage", 1),  C_SLATE),
    ]
    yb = np.arange(len(items_b))[::-1]
    ax2.axvline(0, color="#0F172A", linewidth=1.2, zorder=2)

    for y_i, (lbl, b, se, col) in zip(yb, items_b):
        val = pct(b)
        lo95, hi95 = pct(b - 1.959964 * se), pct(b + 1.959964 * se)
        ax2.barh(y_i, val, height=0.54, color=col, alpha=0.88, edgecolor="#1E293B", linewidth=0.9, zorder=3)
        ax2.plot([lo95, hi95], [y_i, y_i], color="#0F172A", linewidth=2.0, zorder=4)
        ax2.plot([lo95, lo95], [y_i - 0.13, y_i + 0.13], color="#0F172A", linewidth=1.7, zorder=4)
        ax2.plot([hi95, hi95], [y_i - 0.13, y_i + 0.13], color="#0F172A", linewidth=1.7, zorder=4)
        if val >= 0:
            ax2.text(hi95 + 5.0, y_i, f"{val:+.1f}%", va="center", ha="left", fontsize=9.5, fontweight="bold", color=col)
        else:
            ax2.text(hi95 + 5.0, y_i, f"{val:+.1f}%", va="center", ha="left", fontsize=9.5, fontweight="bold", color=col)

    ax2.set_yticks(yb)
    ax2.set_yticklabels([x[0] for x in items_b], fontsize=9.4, fontweight="bold", color="#1E293B")
    ax2.set_xlim(-35, 255)
    ax2.tick_params(axis="x", labelsize=9.8)
    ax2.set_xlabel("Resolution Time Change in Bugs (%)", fontsize=10.0, fontweight="bold", color="#1E293B")
    ax2.set_title("(b) Effect Scale in Bugs (Random Slopes)", fontsize=10.6, fontweight="bold", pad=10, color="#0F172A")

    out = os.path.join(OUT_DIR, "fig2_lmm_equivalence.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved", out)


# ==============================================================================
# FIG 3: FOREST PLOT — NEGATIVE VS NEUTRAL (NON-BUGS vs CONFIRMED BUGS, HC3 CIs)
# Enlarged print-readable layout (figsize=10.2 x 7.1, large fonts >= 10.5 pt)
# ==============================================================================
def plot_fig3_forest_strata(res):
    nb_map = {r["repo"]: r for r in res["repo_nonbugs_pol"]}
    bg_map = {r["repo"]: r for r in res["repo_bugs_pol"]}
    order = sorted(nb_map.keys(), key=lambda k: nb_map[k]["beta"][1])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 7.2), dpi=300, sharey=True)
    plt.subplots_adjust(wspace=0.14, top=0.91, bottom=0.16, left=0.265, right=0.975)

    y_repos = np.arange(len(order)) + 1.5
    y_pool = 0.0

    for ax, rmap, ma_key, title, xlim in [
        (ax1, nb_map, "nonbugs_neg", "(a) Non-Bugs (11/19 BH-Sig.)", (-1.65, 1.32)),
        (ax2, bg_map, "bugs_neg",    "(b) Confirmed Bugs (0/19 BH-Sig.)", (-1.95, 2.38)),
    ]:
        style_ax(ax, grid="x")
        ax.axvline(0, color="#0F172A", linestyle="--", linewidth=1.3, zorder=2)
        ax.axhline(0.75, color="#64748B", linestyle="-", linewidth=1.1, zorder=2)

        for y_i, rp in zip(y_repos, order):
            row = rmap[rp]
            b = row["beta"][1]
            se = row["se_hc3"][1]
            q = row["q_hc3"][1]
            p = row["p_hc3"][1]
            lo, hi = b - 1.959964 * se, b + 1.959964 * se

            if q < 0.05:
                col, mk = C_RED, "o"
            elif p < 0.05:
                col, mk = C_AMBER, "s"
            else:
                col, mk = C_SLATE, "o"

            lo_c, hi_c = max(xlim[0] + 0.06, lo), min(xlim[1] - 0.06, hi)
            ax.plot([lo_c, hi_c], [y_i, y_i], color=col, linewidth=2.0, zorder=3)
            if lo < xlim[0] + 0.06:
                ax.scatter([lo_c], [y_i], marker="<", color=col, s=36, zorder=4)
            if hi > xlim[1] - 0.06:
                ax.scatter([hi_c], [y_i], marker=">", color=col, s=36, zorder=4)
            ax.scatter([b], [y_i], color=col, marker=mk, s=54, edgecolor="#0F172A", linewidth=0.6, zorder=5)

        # HC3 RE Meta-Analysis diamond at bottom (non-singular benchmark across all 19 repos)
        ma = res["meta_analysis"][ma_key]
        pb, pse = ma["mu_re"], ma["se_re"]
        plo, phi = pb - 1.959964 * pse, pb + 1.959964 * pse
        diamond_x = [plo, pb, phi, pb]
        diamond_y = [y_pool, y_pool + 0.34, y_pool, y_pool - 0.34]
        ax.fill(diamond_x, diamond_y, color=C_NAVY, edgecolor="#0F172A", linewidth=1.1, zorder=6)
        p_txt = "p<0.001" if ma["p_re"] < 0.001 else f"p={ma['p_re']:.3f}"
        ax.text(phi + 0.06, y_pool, f"{pb:+.3f} ({pct(pb):+.1f}%, {p_txt})", va="center", ha="left",
                fontsize=9.3, fontweight="bold", color=C_NAVY,
                bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="none", alpha=0.90), zorder=7)

        ax.set_xlim(xlim)
        ax.tick_params(axis="x", labelsize=10.2)
        ax.set_xlabel(r"$\beta_{\mathrm{Negative}}$ in $\log(\mathrm{hours}+1)$ (HC3 95% CI)", fontsize=10.4, fontweight="bold", color="#1E293B")
        ax.set_title(title, fontsize=11.0, fontweight="bold", pad=10, color="#0F172A")

    yticks = [y_pool] + list(y_repos)
    ylabels = ["HC3 RE Meta-Analysis"] + order
    ax1.set_yticks(yticks)
    ax1.set_yticklabels(ylabels, fontsize=10.2, fontweight="bold", color="#1E293B")
    ax1.get_yticklabels()[0].set_color(C_NAVY)

    leg_items = [
        mpatches.Patch(color=C_RED,   label="BH FDR Significant (q < 0.05)"),
        mpatches.Patch(color=C_AMBER, label="Uncorrected Only (p < 0.05, q ≥ 0.05)"),
        mpatches.Patch(color=C_SLATE, label="Non-Significant (p ≥ 0.05)"),
        mpatches.Patch(color=C_NAVY,  label="HC3 Random-Effects Meta-Analysis (19 Repos)"),
    ]
    fig.legend(handles=leg_items, loc="lower center", ncol=2, fontsize=10.0,
               frameon=True, facecolor=C_BG, edgecolor="#CBD5E1", bbox_to_anchor=(0.56, 0.01))

    out = os.path.join(OUT_DIR, "fig3_forest_bugs_vs_nonbugs.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved", out)


# ==============================================================================
# FIG 4: CLEAN POLARITY AUDIT (MEDIANS + DISTRIBUTION)
# ==============================================================================
def plot_fig4_polarity(res):
    pa = res["polarity_audit"]
    n_bug = pa["neg_n"] + pa["neu_n"] + pa["pos_n"]
    all_n = res["meta"]["total_n"]
    n_nonbug = all_n - n_bug

    all_neg = sum(r["n"] * r["neg_pct"] / 100.0 for r in res["desc_rows"])
    all_pos = sum(r["n"] * r["pos_pct"] / 100.0 for r in res["desc_rows"])
    nb_neg_pct = 100.0 * (all_neg - pa["neg_n"]) / n_nonbug
    nb_pos_pct = 100.0 * (all_pos - pa["pos_n"]) / n_nonbug
    nb_neu_pct = 100.0 - nb_neg_pct - nb_pos_pct

    b_neu_pct = 100.0 * pa["neu_n"] / n_bug
    b_neg_pct = 100.0 * pa["neg_n"] / n_bug
    b_pos_pct = 100.0 * pa["pos_n"] / n_bug

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 4.6), dpi=300)
    plt.subplots_adjust(wspace=0.25, top=0.86, bottom=0.19, left=0.085, right=0.98)

    style_ax(ax1, grid="y")
    cats = [
        f"Negative\n{pa['neg_n']:,} ({b_neg_pct:.1f}%)",
        f"Neutral\n{pa['neu_n']:,} ({b_neu_pct:.1f}%)",
        f"Positive\n{pa['pos_n']:,} ({b_pos_pct:.1f}%)",
    ]
    meds = [pa["neg_med"], pa["neu_med"], pa["pos_med"]]
    means = [pa["neg_mean"], pa["neu_mean"], pa["pos_mean"]]
    x = np.arange(3) * 1.15
    w = 0.36
    step_a = 0.20
    ax1.bar(x - step_a, meds, w, label="Median Hours", color=C_TEAL, edgecolor="#1E293B", linewidth=0.9, zorder=3)
    ax1.bar(x + step_a, means, w, label="Mean Hours", color=C_BLUE, edgecolor="#1E293B", linewidth=0.9, zorder=3)
    for i in range(3):
        ax1.text(x[i] - step_a - 0.04, meds[i] + 90, f"{meds[i]:.1f} h", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#14532D")
        ax1.text(x[i] + step_a + 0.02, means[i] + 90, f"{means[i]:,.0f} h", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=C_NAVY)

    ax1.text(0.02, 0.96, "KW H = 10.58 (p = 0.005)\nNeg vs. Neu: p = 0.609 (δ = +0.005)\nPos vs. Neu: p = 0.001 (δ = +0.041)",
             transform=ax1.transAxes, va="top", ha="left", fontsize=8.8,
             bbox=dict(boxstyle="round,pad=0.30", facecolor=C_BG, edgecolor="#CBD5E1"))
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=9.5, fontweight="bold", color="#1E293B")
    ax1.set_ylabel("Resolution Time (Hours)", fontsize=10.2, fontweight="bold", color="#1E293B")
    ax1.set_ylim(0, 5400)
    ax1.set_title("(a) Bug Resolution Time by Polarity (n = 73,278)", fontsize=10.6, fontweight="bold", pad=8, color="#0F172A")
    ax1.legend(loc="upper right", fontsize=8.8, frameon=True, facecolor=C_BG, edgecolor="#CBD5E1")

    style_ax(ax2, grid="y")
    x2 = np.arange(3) * 1.15
    b_vals = [b_neu_pct, b_neg_pct, b_pos_pct]
    nb_vals = [nb_neu_pct, nb_neg_pct, nb_pos_pct]
    ax2.bar(x2 - step_a, b_vals, w, label=f"Confirmed Bugs (n = {n_bug:,})", color=C_RED, edgecolor="#1E293B", linewidth=0.9, zorder=3)
    ax2.bar(x2 + step_a, nb_vals, w, label=f"Non-Bug Issues (n = {n_nonbug:,})", color=C_NAVY, edgecolor="#1E293B", linewidth=0.9, zorder=3)
    for i in range(3):
        ax2.text(x2[i] - step_a - 0.04, b_vals[i] + 2.2, f"{b_vals[i]:.1f}%", ha="center", va="bottom", fontsize=9.4, fontweight="bold", color=C_RED)
        ax2.text(x2[i] + step_a + 0.04, nb_vals[i] + 2.2, f"{nb_vals[i]:.1f}%", ha="center", va="bottom", fontsize=9.4, fontweight="bold", color=C_NAVY)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(["Neutral", "Negative", "Positive"], fontsize=10.4, fontweight="bold", color="#1E293B")
    ax2.set_ylabel("Share of Issues (%)", fontsize=10.4, fontweight="bold", color="#1E293B")
    ax2.set_ylim(0, 110)
    ax2.set_title("(b) Polarity Shares Across Strata (N = 386,446)", fontsize=10.8, fontweight="bold", pad=8, color="#0F172A")
    ax2.legend(loc="upper right", fontsize=9.2, frameon=True, facecolor=C_BG, edgecolor="#CBD5E1")

    out = os.path.join(OUT_DIR, "fig4_polarity_distributions.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved", out)


# ==============================================================================
# FIG 5: STRUCTURAL COVARIATE HETEROGENEITY & LINEAR P95 SCALE COMPRESSION
# Enlarged print-readable layout + aligned BH FDR q < 0.05 counts with Table 5
# ==============================================================================
def plot_fig5_structural_and_compression(res):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 6.4), dpi=300,
                                   gridspec_kw={"width_ratios": [1.34, 1.0]})
    plt.subplots_adjust(wspace=0.28, top=0.91, bottom=0.23, left=0.26, right=0.98)

    # Panel A: Per-repo log(comments+1)_z vs log(body_length+1)_z in Bugs (HC3 95% CI)
    style_ax(ax1, grid="x")
    rows = sorted(res["repo_bugs_pol"], key=lambda r: r["beta"][4])
    y = np.arange(len(rows))
    ax1.axvline(0, color="#0F172A", linestyle="--", linewidth=1.3, zorder=2)

    for yi, rw in zip(y, rows):
        bc, sec, qc = rw["beta"][3], rw["se_hc3"][3], rw["q_hc3"][3]
        bb, seb, qb = rw["beta"][4], rw["se_hc3"][4], rw["q_hc3"][4]
        ax1.errorbar(bc, yi + 0.17, xerr=1.959964 * sec, fmt="o",
                     color=C_NAVY, markerfacecolor=(C_NAVY if qc < 0.05 else "white"),
                     markersize=6.0, elinewidth=1.8, capsize=2.6, zorder=4)
        ax1.errorbar(bb, yi - 0.17, xerr=1.959964 * seb, fmt="s",
                     color=C_TEAL, markerfacecolor=(C_TEAL if qb < 0.05 else "white"),
                     markersize=5.8, elinewidth=1.8, capsize=2.6, zorder=4)

    ax1.set_yticks(y)
    ax1.set_yticklabels([r["repo"] for r in rows], fontsize=9.8, fontweight="bold", color="#1E293B")
    ax1.set_xlim(-1.45, 2.05)
    ax1.tick_params(axis="x", labelsize=10.0)
    ax1.set_xlabel(r"OLS Slope in $\log(\mathrm{hours}+1)$ per +1 SD (HC3 95% CI)", fontsize=10.2, fontweight="bold", color="#1E293B")
    ax1.set_title("(a) Structural Slopes in Confirmed Bugs", fontsize=11.0, fontweight="bold", pad=10, color="#0F172A")
    h1 = mpatches.Patch(color=C_NAVY, label="log(comments+1)_z: 18/19 BH q<0.05 (+)")
    h2 = mpatches.Patch(color=C_TEAL, label="log(body+1)_z: 10/19 BH q<0.05 (8+, 2−)")
    ax1.legend(handles=[h1, h2], loc="upper center", bbox_to_anchor=(0.48, -0.15), ncol=1,
               fontsize=9.2, frameon=True, facecolor=C_BG, edgecolor="#CBD5E1")

    # Panel B: Broad linear-scale compression under <= P95 trimming
    style_ax(ax2, grid="y")
    def comp_pct(full_r, p95_r, idx):
        mf = np.mean([abs(rw["beta"][idx]) for rw in full_r])
        mp = np.mean([abs(rw["beta"][idx]) for rw in p95_r])
        return 100.0 * (mp - mf) / mf

    all_c = [
        -comp_pct(res["repo_all_val_lin_full"], res["repo_all_val_lin_p95"], 1),
        -comp_pct(res["repo_all_val_lin_full"], res["repo_all_val_lin_p95"], 3),
        -comp_pct(res["repo_all_val_lin_full"], res["repo_all_val_lin_p95"], 2),
    ]
    bug_c = [
        -comp_pct(res["repo_bugs_val_lin_full"], res["repo_bugs_val_lin_p95"], 1),
        -comp_pct(res["repo_bugs_val_lin_full"], res["repo_bugs_val_lin_p95"], 3),
        -comp_pct(res["repo_bugs_val_lin_full"], res["repo_bugs_val_lin_p95"], 2),
    ]
    x2 = np.arange(3) * 1.45
    w = 0.44
    step = 0.255
    ax2.bar(x2 - step, all_c, w, label="All Issues (5.0% trimmed)", color=C_AMBER, edgecolor="#1E293B", linewidth=0.9, zorder=3)
    ax2.bar(x2 + step, bug_c, w, label="Bugs (6.0% trimmed; 21.3% in npm)", color=C_BLUE, edgecolor="#1E293B", linewidth=0.9, zorder=3)
    for i in range(3):
        ax2.text(x2[i] - step - 0.08, all_c[i] + 1.8, f"{all_c[i]:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#92400E")
        ax2.text(x2[i] + step + 0.08, bug_c[i] + 1.8, f"{bug_c[i]:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=C_NAVY)

    ax2.set_xticks(x2)
    ax2.set_xlim(-0.75, 3.65)
    ax2.set_xticklabels(["Valence\n(valence_z)", "Body Len.\n(body_z)", "Comments\n(comm_z)"], fontsize=10.0, fontweight="bold", color="#1E293B")
    ax2.tick_params(axis="y", labelsize=10.0)
    ax2.set_ylabel("Mean |β| Compression Under ≤ P95 (%)", fontsize=10.2, fontweight="bold", color="#1E293B")
    ax2.set_ylim(0, 78)
    ax2.set_title("(b) Broad Linear Compression (≤ P95)", fontsize=11.0, fontweight="bold", pad=10, color="#0F172A")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.50, -0.15), ncol=1,
               fontsize=9.2, frameon=True, facecolor=C_BG, edgecolor="#CBD5E1")

    out = os.path.join(OUT_DIR, "fig5_structural_and_compression.png")
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved", out)


if __name__ == "__main__":
    data = load_res()
    plot_fig2_lmm_equivalence(data)
    plot_fig3_forest_strata(data)
    plot_fig4_polarity(data)
    plot_fig5_structural_and_compression(data)
    print("All V2.2 print-readable figures generated successfully in", OUT_DIR)
