# test/llm_assisted_annotation.py

import argparse
import hashlib
import json
import re
from pathlib import Path

import pandas as pd

from genai.llm_service import generate_response


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

REVIEW_FILE = (
    PROJECT_ROOT
    / "test"
    / "reports"
    / "query_strategy_experiment"
    / "query_strategy_review_completed.csv"
)

CALIBRATION_OUTPUT = (
    PROJECT_ROOT
    / "test"
    / "reports"
    / "query_strategy_experiment"
    / "llm_judge_calibration.csv"
)

PREDICTIONS_OUTPUT = (
    PROJECT_ROOT
    / "test"
    / "reports"
    / "query_strategy_experiment"
    / "llm_assisted_predictions.csv"
)


# ============================================================
# RELEVANCE RUBRIC — VERSION 3
# ============================================================

JUDGE_SYSTEM_PROMPT = """
You are a strict evaluator of passage relevance for a retrieval
evaluation dataset.

Evaluate how useful ONE passage is for answering ONE question.

Judge only the passage content and the question.

Do NOT use:
- Retrieval rank
- Retrieval score
- Filename alone
- Retrieval strategy
- Assumptions about other passages or documents

============================================================
RELEVANCE GRADES
============================================================

GRADE 0 — IRRELEVANT

The passage does not meaningfully help answer the question.

Examples:
- Discusses an unrelated disease or tumor.
- Contains unrelated navigation, webpage metadata,
  administrative information, or referral details.
- Mentions a topic without providing useful information
  relevant to the question.

GRADE 1 — RELATED BUT INSUFFICIENT

The passage is related to the question but provides limited,
indirect, peripheral, or insufficient evidence.

Examples:
- Risk factors alone when asked about tumor characteristics.
- Demographics, prevalence, or survival statistics alone
  when asked about clinical characteristics.
- Diagnostic procedures without explaining characteristics
  when asked about tumor characteristics.
- A narrow or minor detail without enough context.
- Background information that only weakly supports an answer.

GRADE 2 — DIRECTLY USEFUL

The passage provides meaningful, informative evidence that
directly answers a substantive aspect of the question.

A passage does NOT need to answer the entire question to
receive Grade 2.

One meaningful, sufficiently informative aspect can qualify.

============================================================
IMPORTANT: TUMOR CHARACTERISTICS
============================================================

Tumor characteristics can include:

- Origin
- Anatomical location
- Tumor type
- Grade
- Size
- Appearance
- Growth behavior
- Invasion or spread
- Hormone activity
- Symptoms
- Clinical effects
- Functional consequences

Do not restrict tumor characteristics only to origin,
location, grade, or behavior.

A passage describing meaningful symptoms or clinical effects
of a specific tumor can directly answer a question asking
about that tumor's characteristics.

A passage describing several meaningful characteristics
such as tumor type, size, hormone activity, visual effects,
or spread can qualify as Grade 2.

A passage containing a meaningful symptom description may
qualify as Grade 2 even if it does not describe tumor origin
or grade.

============================================================
PARTIAL-ANSWER RULE
============================================================

Do not assign Grade 2 merely because a passage contains
one minor fact related to the question.

However, do not downgrade meaningful evidence simply because
the passage covers only one aspect of a broad question.

Use this distinction:

Grade 1:
- Narrow, peripheral, or weakly informative fact.
- Risk factors alone.
- Demographic statistics alone.
- Survival statistics alone.
- Disease-specific diagnostic procedures that provide
  background but do not directly answer the question.
- A fragment with insufficient context.

Grade 2:
- Meaningful information directly answering one substantive
  aspect of the question.
- Informative clinical symptoms or effects.
- Useful characteristics of the disease or tumor.
- Focused evidence that meaningfully contributes to answering
  the question even if other aspects are missing.

============================================================
QUESTION-SPECIFIC GUIDANCE
============================================================

CHARACTERISTICS QUESTIONS:

Meaningful information about tumor type, size, origin,
location, appearance, grade, behavior, spread, hormone
activity, symptoms, or clinical effects can support Grade 2.

Risk factors, demographics, prevalence, survival statistics,
or diagnostic procedures alone generally support Grade 1
at most, unless the question explicitly asks about them.

A passage about a specific subtype may receive Grade 2 if
it provides meaningful and informative characteristics
directly relevant to the question.

SYMPTOMS QUESTIONS:

Actual symptoms and their effects can support Grade 2.

Tumor classification, risk factors, or diagnostic procedures
alone do not answer a symptoms question.

MRI USE QUESTIONS:

Actual diagnostic applications of MRI can support Grade 2.

Explaining MRI technology alone without describing its
diagnostic uses is generally Grade 1 or Grade 0 depending
on relevance.

DIAGNOSTIC QUESTIONS:

Disease-specific diagnostic tests and procedures can support
Grade 2 when they directly answer a question about diagnosis.

If the question asks about characteristics instead, diagnostic
procedures alone generally receive Grade 1 when relevant
and Grade 0 when unrelated.

============================================================
CONFIDENCE
============================================================

high:
Clear decision supported by strong evidence.

medium:
Some ambiguity between grades.

low:
Substantial ambiguity or insufficient context.

============================================================
OUTPUT FORMAT
============================================================

Return ONLY a valid JSON object. No markdown fences.

Use exactly these keys:

{
  "grade": 0,
  "confidence": "high",
  "reason": "Brief explanation grounded in the passage."
}

Requirements:
- grade must be an integer: 0, 1, or 2.
- confidence must be high, medium, or low.
- reason must be a non-empty string.
- Do not add other keys.
- Do not output text outside the JSON object.

When uncertain between grades, carefully consider whether the
passage provides meaningful evidence or only peripheral facts.
Do not automatically choose Grade 1 for a useful partial answer.
"""


RETRY_SYSTEM_PROMPT = """
You are a relevance evaluator.

Return ONLY a valid JSON object with exactly these keys:

{
  "grade": 0,
  "confidence": "high",
  "reason": "Brief evidence-based explanation."
}

Requirements:
- grade must be an integer: 0, 1, or 2.
- confidence must be high, medium, or low.
- reason must be a non-empty string.
- No markdown fences.
- No additional text.
- Judge only the provided question and passage.
- Do not use retrieval rank or retrieval score.
"""


# ============================================================
# QUESTIONS
# ============================================================

QUESTION_MAP = {
    "Q01": "What are the characteristics of glioma?",
    "Q02": "What are the characteristics of meningioma?",
    "Q03": "What are the characteristics of pituitary tumor?",
    "Q04": "What is a brain MRI used for?",
    "Q05": "What are common symptoms of brain tumors?",
}


# ============================================================
# UTILITIES
# ============================================================

def normalize_text(text):
    """Normalize text for stable passage identity hashing."""

    if pd.isna(text):
        return ""

    text = str(text).lower()
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def passage_text_hash(text):
    normalized = normalize_text(text)

    return hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()


def passage_identity(row):
    return (
        str(row.get("question_id", "")),
        str(row.get("passage_id", "")),
        str(row.get("source", "")),
        str(row.get("page", "")),
        passage_text_hash(row.get("passage_text", "")),
    )


def safe_value(value):
    if pd.isna(value):
        return ""

    return value


def parse_json_response(response):
    """
    Extract a JSON object from the response and validate it.
    """

    if not response or not str(response).strip():
        raise ValueError("Empty model response")

    text = str(response).strip()

    decoder = json.JSONDecoder()
    parsed = None

    for index, character in enumerate(text):

        if character != "{":
            continue

        try:
            parsed, _ = decoder.raw_decode(text[index:])
            break

        except json.JSONDecodeError:
            continue

    if not isinstance(parsed, dict):
        raise ValueError("No valid JSON object found")

    grade = parsed.get("grade")
    confidence = parsed.get("confidence")
    reason = parsed.get("reason")

    if isinstance(grade, bool) or not isinstance(grade, int):
        raise ValueError("Grade must be an integer")

    if grade not in (0, 1, 2):
        raise ValueError("Grade must be 0, 1, or 2")

    if confidence not in ("high", "medium", "low"):
        raise ValueError("Invalid confidence")

    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("Reason must be a non-empty string")

    return {
        "grade": grade,
        "confidence": confidence,
        "reason": reason.strip(),
    }


# ============================================================
# JUDGE PROMPT
# ============================================================

def build_judge_prompt(
    question,
    passage,
    attempt=1,
    previous_error=None,
):

    prompt = f"""
QUESTION:
{question}

PASSAGE:
{passage}

Evaluate the passage using the relevance rubric.

Return only the required JSON object.
"""

    if attempt > 1:

        prompt += f"""

Your previous response failed validation.

Previous failure:
{previous_error}

Please carefully follow the JSON output requirements.
Return only a valid JSON object.
"""

    return prompt


# ============================================================
# LLM JUDGE WITH RETRIES
# ============================================================

def judge_passage(
    question,
    passage,
    max_attempts=3,
):

    last_error = None

    for attempt in range(1, max_attempts + 1):

        system_prompt = (
            JUDGE_SYSTEM_PROMPT
            if attempt == 1
            else RETRY_SYSTEM_PROMPT
        )

        user_prompt = build_judge_prompt(
            question=question,
            passage=passage,
            attempt=attempt,
            previous_error=last_error,
        )

        try:

            response = generate_response(
                user_prompt=user_prompt,
                system_prompt=system_prompt,
                temperature=0,
                max_tokens=300,
            )

            prediction = parse_json_response(response)

            prediction["attempts"] = attempt

            return prediction

        except Exception as error:

            last_error = (
                f"{type(error).__name__}: {error}"
            )

            print(
                f"    Attempt {attempt}/{max_attempts} failed: "
                f"{last_error}"
            )

    raise RuntimeError(
        f"Judge failed after {max_attempts} attempts. "
        f"Last error: {last_error}"
    )


# ============================================================
# LOAD REVIEW DATA
# ============================================================

def load_review_data():

    if not REVIEW_FILE.exists():

        raise FileNotFoundError(
            f"Review file not found:\n{REVIEW_FILE}"
        )

    df = pd.read_csv(REVIEW_FILE)

    required_columns = [
        "question_id",
        "passage_id",
        "passage_text",
        "verified_relevance_grade",
    ]

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:

        raise ValueError(
            f"Missing required columns: {missing}"
        )

    return df


# ============================================================
# CALIBRATION
# ============================================================

def run_calibration():

    df = load_review_data()

    calibration = df[
        df["question_id"].isin(["Q01", "Q02", "Q03"])
        & df["verified_relevance_grade"].notna()
    ].copy()

    calibration = calibration.reset_index(drop=True)

    print("=" * 78)
    print("LLM JUDGE CALIBRATION — RUBRIC V3")
    print("=" * 78)

    print(
        f"Human-labeled passages: {len(calibration)}"
    )

    print()

    results = []

    for index, row in calibration.iterrows():

        question_id = row["question_id"]
        passage_id = row["passage_id"]

        question = QUESTION_MAP.get(
            question_id,
            str(row.get("question", "")),
        )

        passage = str(row["passage_text"])

        human_grade = int(
            row["verified_relevance_grade"]
        )

        print(
            f"[{index + 1}/{len(calibration)}] "
            f"{question_id} | {passage_id}"
        )

        result = {
            "question_id": question_id,
            "passage_id": passage_id,
            "source": safe_value(row.get("source", "")),
            "page": safe_value(row.get("page", "")),
            "human_grade": human_grade,
            "predicted_grade": None,
            "llm_confidence": None,
            "llm_reason": None,
            "attempts": None,
            "prediction_status": "FAILED",
            "error": None,
        }

        try:

            prediction = judge_passage(
                question=question,
                passage=passage,
            )

            result.update({
                "predicted_grade": prediction["grade"],
                "llm_confidence": prediction["confidence"],
                "llm_reason": prediction["reason"],
                "attempts": prediction["attempts"],
                "prediction_status": "SUCCESS",
                "error": None,
            })

            print(
                f"Human: {human_grade} | "
                f"LLM: {prediction['grade']} | "
                f"Confidence: {prediction['confidence']} | "
                f"Attempts: {prediction['attempts']}"
            )

        except Exception as error:

            result["error"] = str(error)

            print(
                f"Prediction failed: {error}"
            )

        results.append(result)

        # Incremental saving after every passage.
        pd.DataFrame(results).to_csv(
            CALIBRATION_OUTPUT,
            index=False,
        )

        print()

    results_df = pd.DataFrame(results)

    successful = results_df[
        results_df["prediction_status"] == "SUCCESS"
    ].copy()

    failed = results_df[
        results_df["prediction_status"] != "SUCCESS"
    ].copy()

    print("=" * 78)
    print("CALIBRATION RESULTS")
    print("=" * 78)

    print(f"Total passages: {len(results_df)}")
    print(f"Successful predictions: {len(successful)}")
    print(f"Failed predictions: {len(failed)}")

    if successful.empty:

        print(
            "\nNo successful predictions. "
            "Cannot calculate metrics."
        )

        print(f"\nSaved to:\n{CALIBRATION_OUTPUT}")

        return

    exact_agreement = (
        successful["human_grade"]
        == successful["predicted_grade"]
    ).mean()

    within_one = (
        (
            successful["human_grade"]
            - successful["predicted_grade"]
        ).abs()
        <= 1
    ).mean()

    print(
        f"Exact agreement: {exact_agreement:.2%}"
    )

    print(
        f"Within-one-grade agreement: {within_one:.2%}"
    )

    print("\nConfusion matrix:")

    confusion = pd.crosstab(
        successful["human_grade"],
        successful["predicted_grade"],
        rownames=["Human"],
        colnames=["LLM"],
    )

    confusion = confusion.reindex(
        index=[0, 1, 2],
        columns=[0, 1, 2],
        fill_value=0,
    )

    print(confusion)

    print("\nAgreement by human grade:")

    for grade in (0, 1, 2):

        subset = successful[
            successful["human_grade"] == grade
        ]

        if subset.empty:

            print(
                f"Grade {grade}: no successful examples"
            )

            continue

        agreement = (
            subset["human_grade"]
            == subset["predicted_grade"]
        ).mean()

        print(
            f"Grade {grade}: {agreement:.2%} "
            f"({len(subset)} passages)"
        )

    print("\nDisagreements:")

    disagreements = successful[
        successful["human_grade"]
        != successful["predicted_grade"]
    ]

    if disagreements.empty:

        print("None")

    else:

        columns = [
            "question_id",
            "passage_id",
            "human_grade",
            "predicted_grade",
            "llm_confidence",
            "llm_reason",
        ]

        print(
            disagreements[columns].to_string(index=False)
        )

    if not failed.empty:

        print("\nFailed predictions:")

        print(
            failed[
                ["question_id", "passage_id", "error"]
            ].to_string(index=False)
        )

    print(f"\nSaved to:\n{CALIBRATION_OUTPUT}")


# ============================================================
# PROVISIONAL PENDING ANNOTATION
# ============================================================

def run_pending_annotation():

    df = load_review_data()

    pending = df[
        df["question_id"].isin(["Q04", "Q05"])
        & df["verified_relevance_grade"].isna()
    ].copy()

    pending = pending.reset_index(drop=True)

    print("=" * 78)
    print("LLM-ASSISTED PROVISIONAL ANNOTATION")
    print("=" * 78)

    print(
        f"Pending passages: {len(pending)}"
    )

    if pending.empty:

        print("No pending passages to predict.")

        return

    # Resume previously successful predictions.
    if PREDICTIONS_OUTPUT.exists():

        previous = pd.read_csv(
            PREDICTIONS_OUTPUT
        )

        successful_previous = previous[
            previous["prediction_status"] == "SUCCESS"
        ]

        completed_identities = {
            (
                str(row["question_id"]),
                str(row["passage_id"]),
                str(row["source"]),
                str(row["page"]),
                str(row["passage_text_hash"]),
            )
            for _, row in successful_previous.iterrows()
        }

        print(
            "Previously successful predictions: "
            f"{len(completed_identities)}"
        )

    else:

        previous = pd.DataFrame()
        completed_identities = set()

    new_results = []

    for index, row in pending.iterrows():

        identity = passage_identity(row)

        if identity in completed_identities:

            print(
                f"[SKIP] {row['question_id']} | "
                f"{row['passage_id']} | Already predicted"
            )

            continue

        question_id = row["question_id"]
        passage_id = row["passage_id"]

        question = QUESTION_MAP[question_id]
        passage = str(row["passage_text"])

        print(
            f"\n[{index + 1}/{len(pending)}] "
            f"{question_id} | {passage_id}"
        )

        result = {
            "question_id": question_id,
            "question": question,
            "passage_id": passage_id,
            "source": safe_value(row.get("source", "")),
            "page": safe_value(row.get("page", "")),
            "passage_text": passage,
            "passage_text_hash": passage_text_hash(passage),
            "predicted_grade": None,
            "llm_confidence": None,
            "llm_reason": None,
            "attempts": None,
            "prediction_status": "FAILED",
            "human_review_status": "PENDING",
            "human_review_grade": None,
            "human_review_notes": None,
            "error": None,
        }

        try:

            prediction = judge_passage(
                question=question,
                passage=passage,
            )

            result.update({
                "predicted_grade": prediction["grade"],
                "llm_confidence": prediction["confidence"],
                "llm_reason": prediction["reason"],
                "attempts": prediction["attempts"],
                "prediction_status": "SUCCESS",
                "error": None,
            })

            print(
                f"LLM provisional grade: "
                f"{prediction['grade']} | "
                f"Confidence: {prediction['confidence']} | "
                f"Attempts: {prediction['attempts']}"
            )

            print(
                f"Reason: {prediction['reason']}"
            )

        except Exception as error:

            result["error"] = str(error)

            print(
                f"Prediction failed: {error}"
            )

        new_results.append(result)

        # Save progress after each passage.
        combined = pd.concat(
            [
                previous,
                pd.DataFrame(new_results),
            ],
            ignore_index=True,
        )

        combined.to_csv(
            PREDICTIONS_OUTPUT,
            index=False,
        )

    print("\n" + "=" * 78)
    print("PENDING ANNOTATION COMPLETE")
    print("=" * 78)

    print(
        f"New predictions attempted: {len(new_results)}"
    )

    successes = sum(
        result["prediction_status"] == "SUCCESS"
        for result in new_results
    )

    failures = len(new_results) - successes

    print(f"Successful: {successes}")
    print(f"Failed: {failures}")

    print(
        "\nIMPORTANT: Predictions are provisional "
        "and are NOT human ground truth."
    )

    print(f"\nSaved to:\n{PREDICTIONS_OUTPUT}")


# ============================================================
# CLI
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="LLM-assisted relevance annotation"
    )

    parser.add_argument(
        "--mode",
        choices=["calibrate", "pending"],
        required=True,
        help="calibrate against human labels or predict pending labels",
    )

    args = parser.parse_args()

    if args.mode == "calibrate":

        run_calibration()

    elif args.mode == "pending":

        run_pending_annotation()


if __name__ == "__main__":
    main()