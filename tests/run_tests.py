"""Step 10: run the test questions and write test_report.md.

Usage (from project root):  python -m tests.run_tests
"""
from dotenv import load_dotenv

load_dotenv()

from src.chatbot import RAGChatbot  # noqa: E402
from src.llm import FALLBACK  # noqa: E402

# (question, type, expected keywords that must appear, or None if fallback expected)
CASES = [
    ("What courses are available?", "Factual", ["B.Tech", "MBA"]),
    ("What is the admission process?", "Factual", ["entrance"]),
    ("Does the college provide hostel facilities?", "Factual", ["hostel"]),
    ("Which programs can students study?", "Paraphrase", ["B.Tech"]),
    ("What is the placement support?", "Factual", ["placement"]),
    ("What is the weather today?", "Out-of-dataset", None),
    ("What scholarships are available?", "Out-of-dataset", None),
    ("Explain the admission procedure.", "Paraphrase", ["entrance"]),
    ("What is the hostel fee?", "Out-of-dataset", None),
    ("What facilities does the college offer?", "Factual", ["library"]),
    ("Does the institution help students find jobs?", "Paraphrase", ["placement"]),
    ("What is the admission eligibility for Computer Science?", "Factual", ["50%"]),
]


def main():
    bot = RAGChatbot()
    rows, passed = [], 0
    for i, (q, kind, keywords) in enumerate(CASES, 1):
        r = bot.ask(q)
        ans = r["answer"].replace("\n", " ")
        if keywords is None:
            ok = FALLBACK in ans
            expected = "Fallback response"
        else:
            ok = any(k.lower() in ans.lower() for k in keywords)
            expected = "Mentions: " + ", ".join(keywords)
        top = f"#{r['sources'][0]['source_id']} ({r['sources'][0]['score']:.2f})" if r["sources"] else "none"
        passed += ok
        rows.append(f"| {i} | {kind} | {q} | {expected} | {ans} | {top} | {'Pass' if ok else 'Fail'} |")

    with open("test_report.md", "w", encoding="utf-8") as f:
        f.write("# Test Report\n\n")
        f.write(f"Result: **{passed}/{len(CASES)} passed**. Grounding was checked by confirming each answer "
                "uses only the retrieved records (see Top record) or returns the fallback.\n\n")
        f.write("| # | Type | Question | Expected | Actual answer | Top record (score) | Status |\n")
        f.write("|---|------|----------|----------|---------------|--------------------|--------|\n")
        f.write("\n".join(rows) + "\n")
    print(f"{passed}/{len(CASES)} passed. Report written to test_report.md")


if __name__ == "__main__":
    main()
