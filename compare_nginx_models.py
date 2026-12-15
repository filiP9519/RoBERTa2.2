"""
compare_nginx_models.py — Qualitative Domain-Transfer Audit on nginx/nginx (n = 492)

Verifies archived StackOverflow-RoBERTa predictions and verbatim issue bodies on
`evaluated/evaluated_nginx_nginx_issues_V2.jsonl` (Table III of the paper), and
optionally re-runs live GPU/CPU inference comparing:
  - cardiffnlp/twitter-roberta-base-sentiment-latest
  - Cloudy1225/stackoverflow-roberta-base-sentiment
when `torch` and `transformers` are installed (`python compare_nginx_models.py --run-models`).
"""

import argparse
import json
import os
from collections import Counter

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
NGINX_EVAL = os.path.join(BASE_DIR, "evaluated", "evaluated_nginx_nginx_issues_V2.jsonl")
TABLE_ISSUES = [158, 166, 177, 192, 122, 285, 489, 509]


def strip_undefined(text: str) -> str:
    return text[9:].strip() if text.startswith("undefined") else text.strip()


def verify_archived():
    records = []
    by_num = {}
    with open(NGINX_EVAL, encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            records.append(obj)
            by_num[obj["number"]] = obj

    counts = Counter(str(r["sentiment_label"]).lower() for r in records)
    n = len(records)
    print(f"Loaded {n} nginx/nginx issues from {os.path.basename(NGINX_EVAL)}:")
    for cls in ("neutral", "positive", "negative"):
        print(f"  {cls.capitalize():8s}: {counts[cls]:3d} ({100.0 * counts[cls] / n:.1f}%)")

    print("\nTable III Verbatim Sanitized Bodies (archived SO-RoBERTa scores):")
    for num in TABLE_ISSUES:
        r = by_num[num]
        clean_body = strip_undefined(r.get("body", ""))
        print(f"  #{num:<4d} | SO-RoBERTa: {r['sentiment_label']:8s} ({r['sentiment_score']:.3f}) | {clean_body[:130]}...")


def run_live_models():
    from transformers import pipeline

    with open(NGINX_EVAL, encoding="utf-8") as f:
        records = [json.loads(line) for line in f]

    texts = [r.get("body", "") for r in records]
    tw_pipe = pipeline(
        "text-classification",
        model="cardiffnlp/twitter-roberta-base-sentiment-latest",
        truncation=True,
        max_length=512,
    )
    so_pipe = pipeline(
        "text-classification",
        model="Cloudy1225/stackoverflow-roberta-base-sentiment",
        truncation=True,
        max_length=512,
    )
    tw_preds = tw_pipe(texts, batch_size=16)
    so_preds = so_pipe(texts, batch_size=16)

    tw_counts = Counter(p["label"].lower() for p in tw_preds)
    so_counts = Counter(p["label"].lower() for p in so_preds)
    print("Twitter-RoBERTa distribution:", dict(tw_counts))
    print("StackOverflow-RoBERTa distribution:", dict(so_counts))

    idx_by_num = {r["number"]: i for i, r in enumerate(records)}
    for num in TABLE_ISSUES:
        i = idx_by_num[num]
        print(
            f"  #{num:<4d} | Twitter: {tw_preds[i]['label']} ({tw_preds[i]['score']:.3f}) "
            f"| SO: {so_preds[i]['label']} ({so_preds[i]['score']:.3f})"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-models", action="store_true", help="Run live HuggingFace inference")
    args = parser.parse_args()
    verify_archived()
    if args.run_models:
        run_live_models()
