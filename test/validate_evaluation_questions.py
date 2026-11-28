import json
from pathlib import Path
from collections import Counter

path = Path(__file__).with_name("evaluation_questions.json")
data = json.loads(path.read_text(encoding="utf-8-sig"))
questions = data["questions"]

ids = [q["question_id"] for q in questions]
counts = Counter(q["split"] for q in questions)

errors = []
if len(ids) != len(set(ids)):
    errors.append("Duplicate question IDs")
if len(questions) != 40:
    errors.append(f"Expected 40 questions, found {len(questions)}")
if counts["development"] != 30:
    errors.append(f"Expected 30 development questions, found {counts['development']}")
if counts["test"] != 10:
    errors.append(f"Expected 10 held-out questions, found {counts['test']}")

for q in questions:
    if not q.get("question", "").strip():
        errors.append(f"Empty question: {q.get('question_id')}")

print(f"Questions: {len(questions)}")
print(f"Development: {counts['development']}")
print(f"Held-out test: {counts['test']}")
print(f"Categories: {len(set(q['category'] for q in questions))}")
print(f"Topics: {len(set(q['topic'] for q in questions))}")

if errors:
    print("\nVALIDATION FAILED")
    for error in errors:
        print("-", error)
    raise SystemExit(1)

print("\nStructure validation passed.")
print("Reminder: question answerability against PDFs is NOT yet verified.")
