"""Answer a whole question set in one run — and keep the answers.

`ask` answers one question at a time; `check` re-answers a saved set
only to say whether anything moved. Neither gives you the answers
themselves as a document. Ask-batch fills that gap: it takes the same
question-set file `check` reads (``{"questions": [{"question": ...}]}``),
runs every question through the exact pipeline `ask` runs, and returns
the answers — on screen, as JSON for scripts, or as a Markdown report
with `-o` (an FAQ page you can hand to someone, generated from your
own documents, with a source line under every answer).

Each row is the answer `ask` would print for the same question: same
retriever, same answerer, same confidence — nothing re-implemented,
so a batch answer can never disagree with a one-off `ask`. A question
with no match gets the honest miss text, never a guess.

With `max_context` every question is answered from the same fitted
context budget `ask --max-context` applies — the same `fit_context`
call, per question — and each row carries its fit as `context`, exactly
as `ask --json` does. Without a budget `context` is None and the
answers come from the full top-k chunks, as before.
"""

from __future__ import annotations

from .answerer import answer
from .context import context_payload, fit_context
from .retriever import retrieve
from .vectorizer import tokenize, vectorize

DEFAULT_K = 3


def ask_one(index: dict, question: str, k: int = DEFAULT_K,
            max_context: int | None = None) -> dict:
    """One question through the exact pipeline `ask` runs.

    Returns an answer row: question, answer, doc, chunk_id,
    confidence, answered, context. A miss keeps the honest miss text
    from the answerer, with doc None and answered False. With
    `max_context` the answer is drawn only from the fitted context —
    the same budget `ask --max-context` applies — and `context` is
    the fit; without a budget `context` is None.
    """
    if max_context is not None and max_context < 1:
        raise ValueError("max-context must be at least 1")
    q_terms = tokenize(question)
    q_vec = vectorize(q_terms, index.get("idf", {}))
    ranked = retrieve(q_vec, index.get("vectors", []), k=k)
    fit = None
    if max_context is not None:
        fit = fit_context(ranked, index.get("chunks", []), max_context,
                          set(q_terms), index.get("idf", {}))
        fitted_chunks = [e["chunk"] for e in fit["entries"]]
        fitted_ranked = [(i, e["score"])
                         for i, e in enumerate(fit["entries"])]
        result = answer(set(q_terms), index.get("idf", {}), fitted_ranked,
                        fitted_chunks)
    else:
        result = answer(set(q_terms), index.get("idf", {}), ranked,
                        index.get("chunks", []))
    return {
        "question": question,
        "answer": result["text"],
        "doc": result["doc"],
        "chunk_id": result["chunk_id"],
        "confidence": result["confidence"],
        "answered": result["doc"] is not None,
        "context": context_payload(fit) if fit is not None else None,
    }


def ask_batch_payload(index: dict, questions: list[dict],
                      k: int = DEFAULT_K,
                      max_context: int | None = None) -> dict:
    """Answer every question in the set, in order.

    Payload: questions (answer rows), total, answered, missed,
    max_context. `questions` is the list `check.load_questions`
    returns, so a `check` file doubles as a batch file — no second
    format to learn. With `max_context` every row is answered from
    the same per-question budget; without one `max_context` is None.
    """
    rows = [ask_one(index, q["question"], k=k, max_context=max_context)
            for q in questions]
    answered = sum(1 for row in rows if row["answered"])
    return {
        "questions": rows,
        "total": len(rows),
        "answered": answered,
        "missed": len(rows) - answered,
        "max_context": max_context,
    }


def _summary(payload: dict) -> str:
    return (f"{payload['total']} question"
            f"{'s' if payload['total'] != 1 else ''} · "
            f"{payload['answered']} answered, "
            f"{payload['missed']} missed")


def _context_line(ctx: dict) -> str:
    return (f"{ctx['chars_in']} / {ctx['budget']} chars "
            f"({ctx['kept']} kept, {ctx['trimmed']} trimmed, "
            f"{ctx['dropped']} dropped)")


def format_ask_batch(payload: dict) -> str:
    """Plain-text view: one numbered Q/A block per question."""
    if not payload["questions"]:
        return "No questions to answer — the question set is empty."
    lines = [_summary(payload) + ":", ""]
    for i, row in enumerate(payload["questions"], start=1):
        lines.append(f"{i}. {row['question']}")
        lines.append(f"   A: {row['answer']}")
        if row["doc"]:
            lines.append(f"   ↳ {row['doc']} (chunk {row['chunk_id']}, "
                         f"confidence {row['confidence']})")
        if row.get("context") is not None:
            lines.append(f"   context: {_context_line(row['context'])}")
        lines.append("")
    return "\n".join(lines).rstrip("\n")


def ask_batch_markdown(payload: dict) -> str:
    """Markdown report: one section per question, source under each answer.

    Misses get an honest \"No answer found\" line instead of a section
    left blank — the report never hides a gap. With a budget, every
    section also carries its context line, so the report shows what
    each answer was drawn from.
    """
    lines = ["# TinyRAG answers", "", _summary(payload) + ".", ""]
    for i, row in enumerate(payload["questions"], start=1):
        lines.append(f"## {i}. {row['question']}")
        lines.append("")
        lines.append(row["answer"])
        lines.append("")
        if row["doc"]:
            lines.append(f"*Source: {row['doc']} (chunk {row['chunk_id']}, "
                         f"confidence {row['confidence']})*")
        else:
            lines.append("*No answer found in the indexed documents.*")
        if row.get("context") is not None:
            lines.append(f"*Context: {_context_line(row['context'])}*")
        lines.append("")
    return "\n".join(lines)
