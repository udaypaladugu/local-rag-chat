"""Measure retrieval and answer quality on the sample corpus. Needs Ollama running.

Run from the project folder:
  python -m evaluation.run
"""
import json
import os
import re

import rag_core

HERE = os.path.dirname(os.path.abspath(__file__))
CORPUS_DIR = os.path.join(HERE, "corpus")
QUESTIONS_FILE = os.path.join(HERE, "questions.json")
INDEX_FILE = os.path.join(HERE, "index.json")
RESULTS_FILE = os.path.join(HERE, "results.json")
CHAT_OPTIONS = {"temperature": 0, "seed": 1}  # keeps runs comparable

REFUSAL = re.compile(
    r"(don't|do not) know"
    r"|not (mentioned|provided|included|specified|stated|available|found|in the (provided )?context)"
    r"|no (information|mention)"
    r"|(doesn't|does not|don't|do not) (mention|say|provide|specify|contain|include)"
    r"|(cannot|can't) (be )?(determine|answer|find)",
    re.IGNORECASE,
)


def normalise(text):
    return " ".join(text.replace("’", "'").split()).lower()


def is_refusal(answer):
    return bool(REFUSAL.search(normalise(answer)))


def contains_term(answer, term):
    """Whole-word match, so "5" is not found inside "45" or "0.5"."""
    return re.search(rf"(?<![\w.]){re.escape(term.lower())}(?!\w|\.\d)", answer) is not None


def is_correct(case, answer):
    """Unanswerable cases must be refused. Others need one term from every expected group."""
    if not case.get("answerable", True):
        return is_refusal(answer)
    if is_refusal(answer):
        return False
    text = normalise(re.sub(r"\[[^\]]*\]", " ", answer))  # ignore numbers inside citations
    return all(any(contains_term(text, term) for term in group) for group in case["expected"])


def evidence_rank(case, hits):
    """Position (from 1) of the first retrieved chunk holding the evidence, or None."""
    for rank, (item, _) in enumerate(hits, start=1):
        if item["source"] == case["source"] and normalise(case["evidence"]) in normalise(item["text"]):
            return rank
    return None


def cites_source(case, hits, answer):
    """True if the answer quotes the label of a retrieved chunk from the right document."""
    return any(
        item["source"] == case["source"] and rag_core.label(item) in answer for item, _ in hits
    )


def invented_citations(hits, answer):
    """Citations in the answer that match none of the retrieved chunks."""
    labels = {rag_core.label(item) for item, _ in hits}
    return [c for c in re.findall(r"\[([^\[\]]*#\d+)\]", answer) if c not in labels]


def summarise(results):
    answerable = [r for r in results if r["answerable"]]
    unanswerable = [r for r in results if not r["answerable"]]

    def share(rows, test):
        return f"{sum(1 for r in rows if test(r))}/{len(rows)}"

    return {
        f"evidence in top {rag_core.TOP_K}": share(answerable, lambda r: r["rank"] is not None),
        "evidence ranked first": share(answerable, lambda r: r["rank"] == 1),
        "correct answers": share(answerable, lambda r: r["correct"]),
        "answers citing the right document": share(answerable, lambda r: r["cited"]),
        "unanswerable questions refused": share(unanswerable, lambda r: r["correct"]),
        "answers with an invented citation": share(results, lambda r: r["invented_citations"]),
    }


def main():
    with open(QUESTIONS_FILE, "r", encoding="utf-8") as f:
        cases = json.load(f)
    items, vectors = rag_core.build_index(CORPUS_DIR, INDEX_FILE)

    results = []
    for case in cases:
        answerable = case.get("answerable", True)
        hits = rag_core.retrieve(case["question"], items, vectors)
        answer = rag_core.answer(case["question"], hits, options=CHAT_OPTIONS)
        result = {
            "question": case["question"],
            "answerable": answerable,
            "answer": answer,
            "retrieved": [rag_core.label(item) for item, _ in hits],
            "top_score": round(hits[0][1], 3),
            "rank": evidence_rank(case, hits) if answerable else None,
            "correct": is_correct(case, answer),
            "cited": cites_source(case, hits, answer) if answerable else None,
            "invented_citations": invented_citations(hits, answer),
        }
        results.append(result)
        print(f"{'PASS' if result['correct'] else 'FAIL'}  {case['question']}")
        print(f"      rank={result['rank']} top={result['top_score']}  {' '.join(answer.split())}")

    summary = {"chunks": len(items), "questions": len(cases), **summarise(results)}
    with open(RESULTS_FILE, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "results": results}, f, indent=2)
    print()
    for name, value in summary.items():
        print(f"{name}: {value}")


if __name__ == "__main__":
    main()
