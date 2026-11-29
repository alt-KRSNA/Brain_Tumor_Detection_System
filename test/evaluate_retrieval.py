"""Evaluate retrieval methods using completed human relevance annotations.

Primary relevance threshold is grade >= 1, matching the project's existing
precision/recall unit tests. nDCG uses graded gains 0/1/2.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS_FILE = ROOT / "test" / "reports" / "evaluation_benchmark" / "retrieval_results.csv"
ANNOTATIONS_FILE = ROOT / "test" / "reports" / "evaluation_benchmark" / "human_annotations.csv"
OUTPUT_DIR = ROOT / "test" / "reports" / "evaluation_benchmark"
QUESTION_METRICS_FILE = OUTPUT_DIR / "question_metrics.csv"
SUMMARY_FILE = OUTPUT_DIR / "method_summary.csv"


def dcg(grades):
    gains = np.asarray(grades, dtype=float)
    if len(gains) == 0:
        return 0.0
    discounts = np.log2(np.arange(2, len(gains) + 2))
    return float(np.sum((2 ** gains - 1) / discounts))


def metric_row(grades):
    grades = [int(x) for x in grades]
    relevant = [g >= 1 for g in grades]
    out = {}
    for k in (3, 5, 10):
        top = grades[:k]
        top_rel = sum(g >= 1 for g in top)
        out[f"Precision@{k}"] = top_rel / k
        ideal = sorted(grades, reverse=True)[:k]
        denom = dcg(ideal)
        out[f"nDCG@{k}"] = dcg(top) / denom if denom else 0.0
        out[f"AvgRelevance@{k}"] = sum(top) / k
    first = next((i for i, g in enumerate(grades, 1) if g >= 1), None)
    out["MRR"] = 1 / first if first else 0.0
    return out


def main():
    if not RESULTS_FILE.exists() or not ANNOTATIONS_FILE.exists():
        raise FileNotFoundError("Run benchmark and prepare_human_annotations.py first.")
    results = pd.read_csv(RESULTS_FILE, keep_default_na=False)
    annotations = pd.read_csv(ANNOTATIONS_FILE, keep_default_na=False)

    required = {"question_id", "passage_id", "text_hash", "verified_relevance_grade"}
    if not required.issubset(annotations.columns):
        raise ValueError(f"Annotation sheet must contain: {sorted(required)}")

    annotations["verified_relevance_grade"] = pd.to_numeric(
        annotations["verified_relevance_grade"], errors="coerce"
    )
    if annotations["verified_relevance_grade"].isna().any():
        pending = int(annotations["verified_relevance_grade"].isna().sum())
        raise ValueError(f"{pending} passages are still ungraded. Complete all grades (0, 1, 2) first.")
    if not annotations["verified_relevance_grade"].isin([0, 1, 2]).all():
        raise ValueError("Grades must be exactly 0, 1, or 2.")

    key = ["question_id", "passage_id", "text_hash"]
    if annotations.duplicated(key).any():
        raise ValueError("Duplicate question/passage identities in annotation sheet.")
    merged = results.merge(
        annotations[key + ["verified_relevance_grade"]],
        on=key, how="left", validate="many_to_one"
    )
    if merged["verified_relevance_grade"].isna().any():
        missing = merged[merged["verified_relevance_grade"].isna()][key].drop_duplicates()
        raise ValueError(
            f"{len(missing)} retrieved passage identities have no human grade. "
            "Regenerate the annotation sheet using the same benchmark results and complete it."
        )

    merged = merged.sort_values(["retrieval_method", "question_id", "rank"])
    question_rows = []
    for (method, qid), group in merged.groupby(["retrieval_method", "question_id"], sort=True):
        grades = group.sort_values("rank")["verified_relevance_grade"].astype(int).tolist()
        metrics = metric_row(grades)
        question_rows.append({
            "retrieval_method": method,
            "question_id": qid,
            "question": group.iloc[0]["question"],
            **metrics,
        })

    question_metrics = pd.DataFrame(question_rows)
    metric_columns = [
        "Precision@3", "Precision@5", "Precision@10",
        "MRR", "nDCG@3", "nDCG@5", "nDCG@10",
        "AvgRelevance@3", "AvgRelevance@5", "AvgRelevance@10",
    ]
    summary = question_metrics.groupby("retrieval_method")[metric_columns].mean().reset_index()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    question_metrics.to_csv(QUESTION_METRICS_FILE, index=False)
    summary.to_csv(SUMMARY_FILE, index=False)

    print("\nMEAN DEVELOPMENT-SET METRICS")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nPer-question metrics: {QUESTION_METRICS_FILE}")
    print(f"Method summary: {SUMMARY_FILE}")
    print("\nNote: these are development-set results, not held-out test results.")
    print("Recall is intentionally omitted because the judged pool is not the full corpus.")


if __name__ == "__main__":
    main()
