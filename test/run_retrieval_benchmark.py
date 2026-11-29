"""Run Dense, BM25, and Hybrid retrieval over the question set.

All three methods use the same experimental Chroma collection through the
existing HybridRetriever implementation. The production collection is untouched.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import pandas as pd

from genai.hybrid_retriever import HybridRetriever

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS_FILE = ROOT / "test" / "evaluation_questions.json"
OUTPUT_DIR = ROOT / "test" / "reports" / "evaluation_benchmark"
OUTPUT_FILE = OUTPUT_DIR / "retrieval_results.csv"


def load_questions(path: Path, split: str):
    data = json.loads(path.read_text(encoding="utf-8"))
    questions = data.get("questions", data) if isinstance(data, dict) else data
    if not isinstance(questions, list):
        raise ValueError("Expected a JSON list or an object containing a 'questions' list.")
    selected = [q for q in questions if str(q.get("split", "dev")).lower() == split]
    if not selected:
        raise ValueError(f"No questions found for split={split!r}.")
    return selected


def text_hash(value):
    normalized = re.sub(r"\s+", " ", str(value or "").lower()).strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--allow-heldout", action="store_true",
                        help="Required to run on held-out questions.")
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args()

    if args.split == "test" and not args.allow_heldout:
        raise SystemExit("Held-out set is protected. Add --allow-heldout only after development decisions are frozen.")
    if args.top_k < 1:
        raise SystemExit("--top-k must be >= 1.")

    questions = load_questions(QUESTIONS_FILE, args.split)
    retriever = HybridRetriever(
        dense_top_k=args.top_k,
        bm25_top_k=args.top_k,
        final_top_k=args.top_k,
    )

    rows = []
    for i, item in enumerate(questions, 1):
        qid = item.get("question_id")
        question = item.get("question")
        if not qid or not question:
            raise ValueError(f"Invalid question record: {item}")
        print(f"[{i}/{len(questions)}] {qid}: {question}")
        report = retriever.retrieve_with_details(question, final_top_k=args.top_k)

        for method, key in (
            ("dense", "dense_results"),
            ("bm25", "bm25_results"),
            ("hybrid", "hybrid_results"),
        ):
            for rank, result in enumerate(report[key][:args.top_k], 1):
                metadata = result.get("metadata") or {}
                passage = result.get("text", "")
                rows.append({
                    "question_id": qid,
                    "question": question,
                    "category": item.get("category", ""),
                    "topic": item.get("topic", ""),
                    "split": args.split,
                    "retrieval_method": method,
                    "rank": rank,
                    "passage_id": str(result.get("id", "")),
                    "source_file": metadata.get("source", ""),
                    "page": metadata.get("page", ""),
                    "text_hash": text_hash(passage),
                    "passage_text": passage,
                    "dense_score_or_distance": result.get("dense_score", ""),
                    "bm25_score": result.get("bm25_score", ""),
                    "rrf_score": result.get("rrf_score", ""),
                })

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUT_FILE, index=False)
    print("\n" + "=" * 72)
    print(f"Questions: {len(questions)} | Methods: 3 | Top-k: {args.top_k}")
    print(f"Rows written: {len(df)}")
    print(f"Saved: {OUTPUT_FILE}")
    print("Production collection was not modified.")


if __name__ == "__main__":
    main()
