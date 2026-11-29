"""Create a human-review sheet for question answerability against the indexed corpus.

This script gathers evidence from Dense, BM25, and Hybrid retrieval. It does NOT
automatically decide that a question is answerable; a reviewer must inspect the
passages and, when needed, the source PDF.
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------
# Project root and imports
# ---------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

# Ensure the project root is on Python's import path
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from genai.hybrid_retriever import HybridRetriever

QUESTIONS_FILE = ROOT / "test" / "evaluation_questions.json"

OUTPUT_DIR = ROOT / "test" / "reports" / "evaluation_benchmark"

OUTPUT_FILE = OUTPUT_DIR / "question_answerability_review.csv"


# ---------------------------------------------------------------------
# Load evaluation questions
# ---------------------------------------------------------------------

def load_questions(path: Path, split: str):

    # utf-8-sig handles JSON files created with a UTF-8 BOM
    data = json.loads(path.read_text(encoding="utf-8-sig"))

    questions = data.get("questions", data) if isinstance(data, dict) else data

    if not isinstance(questions, list):
        raise ValueError(
            "Expected a JSON list or an object containing a 'questions' list."
        )

    # Map CLI aliases to the actual dataset split names
    split_mapping = {
        "dev": "development",
        "development": "development",
        "test": "test",
    }

    actual_split = split_mapping.get(split.lower(), split.lower())

    selected = [
        q for q in questions
        if str(q.get("split", "")).lower() == actual_split
    ]

    if not selected:
        available_splits = sorted({
            str(q.get("split", ""))
            for q in questions
        })

        raise ValueError(
            f"No questions found for split={split!r}. "
            f"Mapped split={actual_split!r}. "
            f"Available splits: {available_splits}"
        )

    for q in selected:
        if not q.get("question_id") or not q.get("question"):
            raise ValueError(
                f"Question is missing question_id/question: {q}"
            )

    print(f"Loaded {len(selected)} questions for split '{actual_split}'.")

    return selected, actual_split


# ---------------------------------------------------------------------
# Main execution
# ---------------------------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Audit question answerability using retrieved evidence."
    )

    parser.add_argument(
        "--split",
        choices=["dev", "test"],
        default="dev",
        help="Dataset split. 'dev' maps to 'development'.",
    )

    parser.add_argument(
        "--allow-heldout",
        action="store_true",
        help="Required before reviewing held-out test questions.",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of passages to retrieve per method.",
    )

    args = parser.parse_args()

    # Protect the held-out test set
    if args.split == "test" and not args.allow_heldout:
        raise SystemExit(
            "Held-out set is protected. Add --allow-heldout only "
            "after development decisions are frozen."
        )

    if args.top_k < 1:
        raise SystemExit("--top-k must be >= 1.")

    # Load questions
    questions, actual_split = load_questions(
        QUESTIONS_FILE,
        args.split
    )

    # Initialize retriever using experimental collection
    retriever = HybridRetriever(
        dense_top_k=max(args.top_k, 10),
        bm25_top_k=max(args.top_k, 10),
        final_top_k=args.top_k,
    )

    rows = []

    # -----------------------------------------------------------------
    # Retrieve evidence for every question
    # -----------------------------------------------------------------

    for i, item in enumerate(questions, 1):

        qid = item["question_id"]
        question = item["question"]

        print(f"\n[{i}/{len(questions)}] {qid}: {question}")

        report = retriever.retrieve_with_details(
            question,
            final_top_k=args.top_k
        )

        evidence = {}

        methods = (
            ("dense", "dense_results"),
            ("bm25", "bm25_results"),
            ("hybrid", "hybrid_results"),
        )

        for method, result_key in methods:

            results = report.get(result_key, [])

            for rank, result in enumerate(results[:args.top_k], 1):

                pid = str(result.get("id", ""))

                if pid not in evidence:

                    metadata = result.get("metadata") or {}

                    evidence[pid] = {
                        "passage_id": pid,
                        "source_file": metadata.get("source", ""),
                        "page": metadata.get("page", ""),
                        "passage_text": result.get("text", ""),
                        "dense_rank": "",
                        "bm25_rank": "",
                        "hybrid_rank": "",
                    }

                evidence[pid][f"{method}_rank"] = rank

        # -------------------------------------------------------------
        # No evidence case
        # -------------------------------------------------------------

        if not evidence:

            rows.append({
                "question_id": qid,
                "question": question,
                "category": item.get("category", ""),
                "topic": item.get("topic", ""),
                "split": actual_split,
                "retrieved_evidence_count": 0,
                "evidence_summary": "",
                "answerability_status": "PENDING",
                "reviewer": "",
                "review_notes": "",
            })

            print("  No evidence retrieved.")

            continue

        # -------------------------------------------------------------
        # Format evidence for human inspection
        # -------------------------------------------------------------

        evidence_summary = []

        for entry in evidence.values():

            passage_text = " ".join(
                str(entry["passage_text"]).split()
            )

            summary = (
                f'{entry["passage_id"]} | '
                f'{entry["source_file"]} | '
                f'p.{entry["page"]} | '
                f'Dense:{entry["dense_rank"] or "-"} '
                f'BM25:{entry["bm25_rank"] or "-"} '
                f'Hybrid:{entry["hybrid_rank"] or "-"} | '
                f'{passage_text[:900]}'
            )

            evidence_summary.append(summary)

        # -------------------------------------------------------------
        # Save question review record
        # -------------------------------------------------------------

        rows.append({
            "question_id": qid,
            "question": question,
            "category": item.get("category", ""),
            "topic": item.get("topic", ""),
            "split": actual_split,
            "retrieved_evidence_count": len(evidence),
            "evidence_summary": "\n\n".join(evidence_summary),
            "answerability_status": "PENDING",
            "reviewer": "",
            "review_notes": "",
        })

        print(f"  Evidence passages: {len(evidence)}")

    # -----------------------------------------------------------------
    # Export CSV
    # -----------------------------------------------------------------

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    dataframe = pd.DataFrame(rows)

    dataframe.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 70)
    print("QUESTION ANSWERABILITY AUDIT COMPLETE")
    print("=" * 70)

    print(f"Split: {actual_split}")
    print(f"Questions reviewed: {len(rows)}")
    print(f"Output: {OUTPUT_FILE}")

    print("\nNext step:")
    print("Review the CSV and fill answerability_status with:")
    print("  ANSWERABLE")
    print("  NOT_ANSWERABLE")
    print("  AMBIGUOUS")

    print(
        "\nRetrieved evidence is only a starting point for review. "
        "It is not proof that the source corpus answers the question."
    )


if __name__ == "__main__":
    main()