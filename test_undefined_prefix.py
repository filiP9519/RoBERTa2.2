"""
test_undefined_prefix.py — Empirical Ablation Test for the Ingestion "undefined" Prefix
Evaluates whether the 9-character literal prefix "undefined" prepended to stored issue
bodies prior to RoBERTa inference affected polarity classification or directional valence.

Draws a deterministic stratified sample (seed=42) of N = 1,500 issues across all 19
repositories (500 Negative, 500 Neutral, 500 Positive — stratified by archived polarity
and proportional to repository size within each polarity class), runs
Cloudy1225/stackoverflow-roberta-base-sentiment (max_length=512, matching RoBERTa.ipynb)
twice on every issue:
  (A) WITH the original archived "undefined" prefix
  (B) WITHOUT the 9-character "undefined" prefix (stripped)
Computes:
  - Exact reproduction rate of (A) against archived JSONL labels
  - Stratified & inverse-probability corpus-weighted agreement (%) and Cohen's kappa
  - Full 3x3 label-flip confusion matrix (Neg / Neu / Pos)
  - Directional bias check (net change in Negative and Positive share)
  - Valence correlation r(V_with, V_without) and mean |Delta V|
  - Subgroup comparison: Short bodies (< 100 clean chars) vs. Longer bodies (>= 100 chars)
  - Bug vs. Non-Bug subgroup comparison
Saves complete results to undefined_ablation_results.json.
"""

import glob
import json
import math
import os
import random
import re
from collections import Counter

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
EVAL_DIR = os.path.join(SCRIPT_DIR, "evaluated")
OUT_JSON = os.path.join(SCRIPT_DIR, "undefined_ablation_results.json")
MODEL_NAME = "Cloudy1225/stackoverflow-roberta-base-sentiment"
BUG_RE = re.compile(r"(?<![a-z])bug(?![a-z])")
LABELS = ["negative", "neutral", "positive"]


def cohens_kappa(y1, y2, labels=LABELS):
    n = len(y1)
    if n == 0:
        return float("nan")
    po = sum(a == b for a, b in zip(y1, y2)) / n
    c1 = Counter(y1)
    c2 = Counter(y2)
    pe = sum((c1[l] / n) * (c2[l] / n) for l in labels)
    return (po - pe) / (1.0 - pe) if pe < 1.0 else 1.0


def weighted_kappa(pairs_weights, labels=LABELS):
    w_tot = sum(w for _, _, w in pairs_weights)
    po = sum(w for a, b, w in pairs_weights if a == b) / w_tot
    p1 = {l: sum(w for a, _, w in pairs_weights if a == l) / w_tot for l in labels}
    p2 = {l: sum(w for _, b, w in pairs_weights if b == l) / w_tot for l in labels}
    pe = sum(p1[l] * p2[l] for l in labels)
    return po, (po - pe) / (1.0 - pe) if pe < 1.0 else 1.0


def load_stratified_sample(n_per_class=500, seed=42):
    """Reservoir-sample n_per_class issues per polarity across all 19 repos."""
    rng = random.Random(seed)
    reservoirs = {c: [] for c in LABELS}
    counts = Counter()

    files = sorted(glob.glob(os.path.join(EVAL_DIR, "evaluated_*.jsonl")))
    for fp in files:
        base = os.path.basename(fp)
        repo_key = re.sub(r"_part\d+\.jsonl$", "", base.replace("evaluated_", "").replace("_issues_V2.jsonl", ""))
        repo_key = repo_key.replace("_issues_V2", "")
        with open(fp, encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                body = d.get("body") or ""
                if not body.startswith("undefined"):
                    continue
                lab = str(d.get("sentiment_label", "neutral")).lower()
                if lab not in reservoirs:
                    continue
                counts[lab] += 1
                k = counts[lab]
                clean_body = body[9:].lstrip()
                labs = [str(x).lower() for x in (d.get("labels") or [])] if isinstance(d.get("labels"), list) else []
                is_bug = 1 if any(BUG_RE.search(x) for x in labs) else 0
                item = {
                    "repo": repo_key,
                    "number": d.get("number"),
                    "is_bug": is_bug,
                    "archived_label": lab,
                    "archived_score": float(d.get("sentiment_score", 0.0)),
                    "body_with": body,
                    "body_without": clean_body,
                    "clean_len": len(clean_body),
                }
                res = reservoirs[lab]
                if len(res) < n_per_class:
                    res.append(item)
                else:
                    j = rng.randint(1, k)
                    if j <= n_per_class:
                        res[j - 1] = item

    sample = []
    for c in LABELS:
        sample.extend(reservoirs[c])
    return sample, dict(counts)


@torch.no_grad()
def predict_batch(model, tokenizer, id2label, texts, batch_size=16):
    # Sort by text length for tight dynamic padding (4-5x faster on CPU, mathematically identical)
    order = sorted(range(len(texts)), key=lambda idx: len(texts[idx]))
    preds_lab = [None] * len(texts)
    preds_score = [0.0] * len(texts)
    preds_val = [0.0] * len(texts)
    for start in range(0, len(order), batch_size):
        chunk_idx = order[start : start + batch_size]
        batch = [texts[idx] for idx in chunk_idx]
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        logits = model(**enc).logits
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        for orig_idx, row in zip(chunk_idx, probs):
            idx = int(np.argmax(row))
            lab = id2label[idx].lower()
            sc = float(row[idx])
            val = sc if lab == "positive" else (-sc if lab == "negative" else 0.0)
            preds_lab[orig_idx] = lab
            preds_score[orig_idx] = sc
            preds_val[orig_idx] = val
        done = min(start + batch_size, len(order))
        if done % 320 == 0 or done == len(order):
            print(f"  Scored {done}/{len(order)} (max_seq={enc['input_ids'].shape[1]})...", flush=True)
    return preds_lab, preds_score, preds_val


def main():
    print(f"Sampling N = 1,500 stratified issues (500 per polarity) from {EVAL_DIR}...")
    sample, corpus_counts = load_stratified_sample(n_per_class=500, seed=42)
    tot_corpus = sum(corpus_counts.values())
    print(f"Corpus counts with 'undefined' prefix: {corpus_counts} (total = {tot_corpus:,})")

    print(f"Loading model {MODEL_NAME} on CPU...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    model.eval()

    # Map model config id2label (handle LABEL_0/1/2 or negative/neutral/positive)
    raw_id2label = model.config.id2label
    print("Model raw id2label:", raw_id2label)
    id2label = {}
    for k, v in raw_id2label.items():
        vl = str(v).lower()
        if vl in LABELS:
            id2label[int(k)] = vl
        elif vl == "label_0":
            id2label[int(k)] = "negative"
        elif vl == "label_1":
            id2label[int(k)] = "neutral"
        elif vl == "label_2":
            id2label[int(k)] = "positive"
        else:
            id2label[int(k)] = vl
    print("Normalized id2label:", id2label)

    print("Running inference WITH 'undefined' prefix...", flush=True)
    lab_with, sc_with, val_with = predict_batch(
        model, tokenizer, id2label, [x["body_with"] for x in sample], batch_size=16
    )
    print("Running inference WITHOUT 'undefined' prefix...", flush=True)
    lab_wo, sc_wo, val_wo = predict_batch(
        model, tokenizer, id2label, [x["body_without"] for x in sample], batch_size=16
    )

    archived_labs = [x["archived_label"] for x in sample]
    repro_rate = 100.0 * sum(a == b for a, b in zip(archived_labs, lab_with)) / len(sample)

    # Unweighted stratified metrics
    strat_agree = 100.0 * sum(a == b for a, b in zip(lab_with, lab_wo)) / len(sample)
    strat_kappa = cohens_kappa(lab_with, lab_wo)

    # Confusion matrix: rows = WITH undefined, cols = WITHOUT undefined
    cm = {r: {c: 0 for c in LABELS} for r in LABELS}
    for a, b in zip(lab_with, lab_wo):
        cm[a][b] += 1

    # Corpus-weighted population estimates (inverse-probability weights by archived class)
    class_w = {c: (corpus_counts[c] / tot_corpus) / (500.0 / len(sample)) for c in LABELS}
    pw = [(a, b, class_w[x["archived_label"]]) for a, b, x in zip(lab_with, lab_wo, sample)]
    pop_agree_frac, pop_kappa = weighted_kappa(pw)
    pop_agree = 100.0 * pop_agree_frac

    # Weighted net polarity shares (with vs without)
    w_tot = sum(w for _, _, w in pw)
    pop_dist_with = {c: 100.0 * sum(w for a, _, w in pw if a == c) / w_tot for c in LABELS}
    pop_dist_wo = {c: 100.0 * sum(w for _, b, w in pw if b == c) / w_tot for c in LABELS}

    # Valence shift & correlation
    vw = np.array(val_with)
    vwo = np.array(val_wo)
    w_arr = np.array([class_w[x["archived_label"]] for x in sample])
    mean_abs_dv_strat = float(np.mean(np.abs(vw - vwo)))
    mean_abs_dv_pop = float(np.average(np.abs(vw - vwo), weights=w_arr))
    r_val_strat = float(np.corrcoef(vw, vwo)[0, 1])

    # Subgroup checks: short (<100 clean chars) vs longer (>=100), bugs vs non-bugs
    subgroups = {}
    for name, mask in [
        ("short_lt_100", [x["clean_len"] < 100 for x in sample]),
        ("medium_100_499", [100 <= x["clean_len"] < 500 for x in sample]),
        ("long_ge_500", [x["clean_len"] >= 500 for x in sample]),
        ("bugs_only", [x["is_bug"] == 1 for x in sample]),
        ("nonbugs_only", [x["is_bug"] == 0 for x in sample]),
    ]:
        idx = [i for i, m in enumerate(mask) if m]
        y1 = [lab_with[i] for i in idx]
        y2 = [lab_wo[i] for i in idx]
        agree = 100.0 * sum(a == b for a, b in zip(y1, y2)) / len(idx) if idx else float("nan")
        kap = cohens_kappa(y1, y2) if idx else float("nan")
        # Also weighted agreement within subgroup
        pw_s = [(lab_with[i], lab_wo[i], class_w[sample[i]["archived_label"]]) for i in idx]
        pop_a_s, pop_k_s = weighted_kappa(pw_s) if idx else (float("nan"), float("nan"))
        subgroups[name] = {
            "n": len(idx),
            "strat_agree_pct": agree,
            "strat_kappa": kap,
            "pop_agree_pct": 100.0 * pop_a_s,
            "pop_kappa": pop_k_s,
        }

    # Collect example flipped issues for transparent inspection
    flips = []
    for x, a, b, sa, sb in zip(sample, lab_with, lab_wo, sc_with, sc_wo):
        if a != b:
            flips.append({
                "repo": x["repo"],
                "number": x["number"],
                "clean_len": x["clean_len"],
                "with_label": a,
                "with_score": round(sa, 4),
                "without_label": b,
                "without_score": round(sb, 4),
                "excerpt": x["body_without"][:160],
            })

    out = {
        "model": MODEL_NAME,
        "seed": 42,
        "n_sample": len(sample),
        "n_per_class": 500,
        "corpus_counts": corpus_counts,
        "reproduction_vs_archived_pct": repro_rate,
        "stratified_agreement_pct": strat_agree,
        "stratified_kappa": strat_kappa,
        "population_weighted_agreement_pct": pop_agree,
        "population_weighted_kappa": pop_kappa,
        "confusion_matrix_with_rows_without_cols": cm,
        "population_dist_with_pct": pop_dist_with,
        "population_dist_without_pct": pop_dist_wo,
        "valence_corr_strat": r_val_strat,
        "mean_abs_delta_valence_strat": mean_abs_dv_strat,
        "mean_abs_delta_valence_pop": mean_abs_dv_pop,
        "n_flips_total": len(flips),
        "subgroups": subgroups,
        "sample_flips": flips[:15],
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("\n=== UNDEFINED PREFIX ABLATION RESULTS ===")
    print(f"Reproduction (WITH undefined vs archived JSONL): {repro_rate:.2f}%")
    print(f"Stratified Agreement (N={len(sample)}):         {strat_agree:.2f}% (Cohen's kappa = {strat_kappa:.4f})")
    print(f"Population-Weighted Agreement:                   {pop_agree:.2f}% (Cohen's kappa = {pop_kappa:.4f})")
    print(f"Valence correlation r = {r_val_strat:.4f}, Mean |dV| = {mean_abs_dv_strat:.4f} (strat) / {mean_abs_dv_pop:.4f} (pop)")
    print(f"Pop. Dist WITH    undefined: { {k: round(v, 3) for k, v in pop_dist_with.items()} }")
    print(f"Pop. Dist WITHOUT undefined: { {k: round(v, 3) for k, v in pop_dist_wo.items()} }")
    print("Confusion Matrix (rows=WITH, cols=WITHOUT):")
    for r in LABELS:
        print(f"  {r:8s}: {cm[r]}")
    print("Subgroups:")
    for k, v in subgroups.items():
        print(f"  {k:16s} (n={v['n']:4d}): strat={v['strat_agree_pct']:5.2f}% (k={v['strat_kappa']:.3f}) | pop={v['pop_agree_pct']:5.2f}% (k={v['pop_kappa']:.3f})")
    print(f"Saved full results to {OUT_JSON}")


if __name__ == "__main__":
    main()
