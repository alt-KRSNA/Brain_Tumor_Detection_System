"""Create a blinded human relevance sheet from retrieval_results.csv.

Each question/passage pair appears once even if multiple retrieval methods found it.
Method names and ranks are deliberately excluded from the reviewer sheet.
"""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE = ROOT / "test" / "reports" / "evaluation_benchmark" / "retrieval_results.csv"
OUTPUT_FILE = ROOT / "test" / "reports" / "evaluation_benchmark" / "human_annotations.csv"

OUTPUT_COLUMNS = [
    "question_id", "question", "category", "topic", "split",
    "passage_id", "source_file", "page", "text_hash", "passage_text",
    "verified_relevance_grade", "reviewer", "review_notes",
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--top-k", type=int, default=5,
                        help="Include passages ranked within this cutoff by any method.")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--allow-heldout", action="store_true")
    args = parser.parse_args()

    if args.split == "test" and not args.allow_heldout:
        raise SystemExit("Held-out set is protected. Add --allow-heldout only after development decisions are frozen.")
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Run the benchmark first: {INPUT_FILE}")

    df = pd.read_csv(INPUT_FILE, keep_default_na=False)
    required = set(OUTPUT_COLUMNS[:10] + ["retrieval_method", "rank"])
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Missing columns in retrieval results: {missing}")

    df = df[(df["split"] == args.split) & (pd.to_numeric(df["rank"]) <= args.top_k)].copy()
    if df.empty:
        raise ValueError("No rows match the requested split/top-k.")

    # Stable identity includes normalized text hash as a safeguard against reused IDs.
    unique = df.drop_duplicates(subset=["question_id", "passage_id", "text_hash"]).copy()
    output = unique[OUTPUT_COLUMNS[:10]].copy()
    output["verified_relevance_grade"] = ""
    output["reviewer"] = ""
    output["review_notes"] = ""
    output = output.sort_values(["question_id", "passage_id"]).reset_index(drop=True)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(OUTPUT_FILE, index=False)
    print(f"Unique question/passage pairs: {len(output)}")
    print(f"Saved blinded annotation sheet: {OUTPUT_FILE}")
    print("\nRubric:")
    print("0 = Irrelevant")
    print("1 = Related but insufficient to answer")
    print("2 = Directly useful to answer")
    print("Review each unique passage once. Do not infer relevance from rank or score.")


if __name__ == "__main__":
    main()
