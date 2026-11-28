# Brain Tumor RAG Evaluation Dataset

## Files
- evaluation_questions.json: 40 questions.
- validate_evaluation_questions.py: dataset structure validator.
- human_annotation_template.csv: human relevance annotation template.

## Dataset split
- 30 development questions: retrieval experiments and tuning.
- 10 held-out test questions: final evaluation only.

## Relevance grades
- 0 = Irrelevant.
- 1 = Related but insufficient to answer.
- 2 = Directly useful evidence for answering.

## Important
This is a draft question set. Verify that each question is answerable
from the actual knowledge-base PDFs before assigning relevance grades.

Keep human verified grades separate from LLM predictions.
Do not tune the retriever using held-out test questions.

## Run validator
From the project root:

python test/validate_evaluation_questions.py
