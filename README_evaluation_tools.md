# Brain Tumor RAG — Evaluation Tools

These scripts reuse the existing `genai.hybrid_retriever.HybridRetriever`.
They do not change production retrieval code or rebuild any Chroma collection.

## Before starting

1. Copy the five Python files into your project's `test` folder.
2. Confirm `test/evaluation_questions.json` exists and validates:
   ```powershell
   python test/validate_evaluation_questions.py
   ```
3. Confirm the experimental collection `experiment_chunking_a` exists. The current
   `HybridRetriever` uses `vectorstore/experiments` and this collection by default.
4. Activate your existing virtual environment.

## Run in this order (development set only)

From `D:\Brain Tumor Detection`:

```powershell
python test/audit_question_answerability.py
python test/run_retrieval_benchmark.py
python test/prepare_human_annotations.py
```

### 1. Audit question answerability

Output:
`test/reports/evaluation_benchmark/question_answerability_review.csv`

Review each question against the retrieved passage evidence and, where necessary,
the actual source PDF. Fill `answerability_status` with:
- `ANSWERABLE`
- `NOT_ANSWERABLE`
- `AMBIGUOUS`

Do not treat a retrieval hit or a matching filename as proof of answerability.
Resolve or remove unanswerable questions before building the benchmark labels.

### 2. Run retrieval benchmark

Output:
`test/reports/evaluation_benchmark/retrieval_results.csv`

Runs Dense, BM25, and Hybrid on the same experimental corpus, for the 30
development questions, retrieving up to 10 passages per method.

### 3. Human annotation

Output:
`test/reports/evaluation_benchmark/human_annotations.csv`

Review each unique question/passage pair once:
- `0` = Irrelevant
- `1` = Related but insufficient to answer
- `2` = Directly useful to answer

The sheet intentionally hides retrieval method and rank from the reviewer.
Do not use retrieval rank, score, or method when assigning grades.

After grading, run:

```powershell
python test/evaluate_retrieval.py
python test/generate_evaluation_report.py
```

Outputs:
- `question_metrics.csv`
- `method_summary.csv`
- `development_evaluation_report.md`

## Important evaluation rules

- The benchmark runner defaults to `dev` and protects `test`.
- Do not tune chunking, query processing, retrieval weights, or top-k against the
  held-out questions.
- Only after development decisions are frozen, run held-out evaluation explicitly:
  ```powershell
  python test/run_retrieval_benchmark.py --split test --allow-heldout
  ```
  Then prepare and grade a separate held-out annotation sheet. Do not overwrite
  development annotations; copy the held-out CSV and adapt the evaluation input
  paths before evaluating it.
- The answerability audit is a human review aid, not an automatic medical/content
  verifier.
- This evaluates retrieval only. It does not establish answer correctness,
  medical safety, or clinical validity.

## Collection consistency warning

The inspected project has two stores:
- Production collection: `vectorstore/brain_tumor_knowledge`
- Experimental collection: `vectorstore/experiments/experiment_chunking_a`

The inspected HybridRetriever uses the experimental collection. Its `dense_retrieve`,
`bm25_retrieve`, and `retrieve_with_details` methods are used here so all three
methods are compared on the same corpus. The production retriever is not used.
