"""Generate a concise Markdown report from evaluation CSV outputs."""
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = ROOT / "test" / "reports" / "evaluation_benchmark"
SUMMARY_FILE = REPORT_DIR / "method_summary.csv"
QUESTIONS_FILE = ROOT / "test" / "evaluation_questions.json"
OUTPUT_FILE = REPORT_DIR / "development_evaluation_report.md"


def main():
    if not SUMMARY_FILE.exists():
        raise FileNotFoundError("Run test/evaluate_retrieval.py after completing human annotations.")
    summary = pd.read_csv(SUMMARY_FILE)
    qcount = None
    if QUESTIONS_FILE.exists():
        import json
        data = json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
        questions = data.get("questions", data) if isinstance(data, dict) else data
        qcount = sum(str(q.get("split", "dev")).lower() == "dev" for q in questions)

    lines = [
        "# RAG Retrieval Evaluation — Development Set",
        "",
        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
        "",
        f"Development questions in dataset: {qcount if qcount is not None else 'see evaluation_questions.json'}",
        "",
        "## Method comparison",
        "",
        summary.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Metric definitions",
        "",
        "- Precision@k: fraction of the top-k retrieved passages graded 1 or 2.",
        "- MRR: reciprocal rank of the first passage graded 1 or 2.",
        "- nDCG@k: ranking quality using graded relevance (0, 1, 2).",
        "- AvgRelevance@k: mean human relevance grade among the top-k positions.",
        "",
        "## Interpretation and limitations",
        "",
        "- Grades are human judgments: 0 = irrelevant, 1 = related but insufficient, 2 = directly useful.",
        "- Precision/MRR use grade >= 1 as relevant to stay consistent with the project's existing metric tests.",
        "- nDCG uses the full graded labels.",
        "- Recall is not reported because the judged retrieval pool is not the complete corpus of relevant passages.",
        "- These are development-set results. Do not use them as final generalization claims.",
        "- Keep the held-out questions untouched until retrieval choices and settings are frozen.",
        "- This benchmark compares retrieval over the existing experimental Chroma collection; it does not evaluate answer generation or clinical correctness.",
        "",
    ]
    OUTPUT_FILE.write_text("\n".join(lines), encoding="utf-8")
    print(f"Report saved: {OUTPUT_FILE}")
    print(OUTPUT_FILE.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
