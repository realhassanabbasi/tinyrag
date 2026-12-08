"""Agent skill export: package TinyRAG's offline RAG workflow.

Agent skills (Claude Code, Codex, Cursor) are small SKILL.md instruction
packs. This module renders one from TinyRAG's REAL pipeline — nothing
invented, nothing hardcoded twice.

The worked example is produced by a real ask over the bundled sample
docs at render time, so the skill always shows genuine output, never a
mockup. The command table is checked against the real CLI parser by
the test suite: every subcommand the parser knows must appear here.
"""

import os

from .ask_batch import ask_one
from .chunker import chunk_folder
from .store import build_index
from .vectorizer import build_idf, tokenize, vectorize

SKILL_NAME = "tinyrag"

# The worked example runs against the bundled sample docs at render
# time, through the exact pipeline `ask` runs.
EXAMPLE_QUESTION = "What is Retrieval-Augmented Generation?"
EXAMPLE_BUDGET = 200


def _sample_index():
    """An in-memory index of the bundled sample docs."""
    docs_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "data", "sample_docs")
    records = chunk_folder(docs_dir)
    toks = [tokenize(r["text"]) for r in records]
    idf = build_idf(toks)
    vectors = [vectorize(t, idf) for t in toks]
    return build_index(records, idf, vectors)


# (command, one-line description) — names must match the CLI parser
# exactly; the test suite enforces it.
COMMANDS = [
    ("index", "index a folder of .txt/.md files"),
    ("ask", "ask one question over the index"),
    ("ask-batch", "answer a whole question set in one run"),
    ("check", "re-answer a saved question set, flag answers that moved"),
    ("compare", "answer the same question set on two indexes"),
    ("search", "find the chunks that mention a word or phrase"),
    ("stats", "show what is in the index"),
    ("refresh", "re-index only files that changed"),
    ("merge", "combine two indexes into one searchable index"),
    ("diff", "show what content changed between two indexes"),
    ("serve", "ask your docs in the browser — a tiny local web UI"),
    ("skill", "export this workflow as an installable agent skill"),
]


def _commands_section():
    lines = ["## Commands", "",
             "Every step below maps to a `tinyrag` command. "
             "No API key, no internet, zero dependencies.",
             ""]
    for name, desc in COMMANDS:
        lines.append(f"- `tinyrag {name}` — {desc}")
    lines.append("")
    lines.append("Run `tinyrag --help` or `tinyrag <command> --help` "
                 "for the flags of any command.")
    return "\n".join(lines) + "\n"


def _workflow_section():
    return (
        "## The RAG loop\n\n"
        "Answering from documents is a loop, not a single query. "
        "Run every question set through it:\n\n"
        "1. **Index the source of truth** with `tinyrag index <folder>`. "
        "Only .txt/.md files are indexed, split into chunks; the index "
        "is a plain JSON file you can inspect, copy, and version.\n\n"
        "2. **Ask, then cite**: `tinyrag ask \"...\"` answers with a real "
        "sentence from your documents — never a generated paraphrase — "
        "and names the source document, chunk, and confidence. "
        "Quote that citation with the answer; an answer without a "
        "source is not an answer.\n\n"
        "3. **Budget the context**: pass `--max-context N` and the answer "
        "is drawn only from the best N characters of retrieved context. "
        "The fit is reported honestly — kept, trimmed, dropped — so you "
        "see exactly what the answer was allowed to use. A budget too "
        "small for any sentence is an honest miss, never a guess.\n\n"
        "4. **Guard the answers**: save a question set, record the "
        "expected top document with `check --record`, then re-run "
        "`check` after every doc edit. A changed answer is flagged, "
        "with `--fail-on-change` exiting 1 in CI. `compare` answers "
        "the same set on two indexes and shows what moved. Record and "
        "check under the same `--max-context` budget production uses — "
        "a baseline recorded without a budget cannot guard budgeted "
        "answers.\n\n"
        "5. **Serve it in the browser**: `tinyrag serve` puts the same "
        "ask pipeline behind a tiny local web UI (localhost only), "
        "with the same `--max-context` budget and a context line under "
        "every answer. The page has a budget box: type a number and "
        "that question answers from at most that many characters — a "
        "server budget is the ceiling, a bigger per-question budget "
        "is capped at it. `ask-batch` answers a whole question set "
        "at once "
        "and can write it as a Markdown FAQ with `-o`.\n\n"
        "6. **Refresh when docs change**: `tinyrag refresh <folder>` "
        "re-indexes only the files that changed, then re-run `check` — "
        "the loop starts again at step 4.\n\n"
        "The workflow above works without the tool too: chunk the docs, "
        "retrieve the most similar chunks (TF-IDF + cosine similarity), "
        "answer with a quoted sentence from the best chunk, and re-check "
        "the answers after every edit.\n"
    )


def _rules_section():
    return (
        "## The rules\n\n"
        "- **Extractive only.** The answer is always a real sentence from "
        "your documents. If the model would have to invent it, the "
        "answer is a miss instead.\n"
        "- **A miss is honest.** \"I couldn't find anything relevant in "
        "your documents.\" is a correct answer when nothing matches — "
        "never pad it, never guess, never answer from outside the docs.\n"
        "- **Cite everything.** Every answer carries its document, chunk "
        "id, and confidence. Low confidence means the match is weak: "
        "say so, or rephrase the question.\n"
        "- **Budget before you trust.** If the answer matters, ask with "
        "`--max-context` and read the context line (kept / trimmed / "
        "dropped). An answer drawn from trimmed context is weaker than "
        "one drawn whole.\n"
        "- **Re-check after edits.** Documents change; answers move. "
        "Run `check` after every edit and treat a flagged change as a "
        "regression until you have read both answers.\n"
    )


def _example_section():
    index = _sample_index()
    plain = ask_one(index, EXAMPLE_QUESTION)
    budgeted = ask_one(index, EXAMPLE_QUESTION,
                       max_context=EXAMPLE_BUDGET)
    fit = budgeted["context"]
    return (
        "## Worked example (real output)\n\n"
        "Indexed the three bundled sample docs, then asked one question "
        "twice — once plain, once with a 200-character context budget:\n\n"
        f'Q: "{EXAMPLE_QUESTION}"\n\n'
        f"A: {plain['answer']}\n\n"
        f"Source: {plain['doc']} (chunk {plain['chunk_id']}, "
        f"confidence {plain['confidence']})\n\n"
        "With `--max-context 200` the same question answers from the "
        "fitted context:\n\n"
        f"A: {budgeted['answer']}\n\n"
        f"Context: {fit['chars_in']} / {fit['budget']} chars "
        f"({fit['kept']} kept, {fit['trimmed']} trimmed, "
        f"{fit['dropped']} dropped)\n\n"
        "The budgeted answer agrees with the plain answer here because "
        "the best sentence fits inside the budget. When it does not, "
        "the answer changes or becomes an honest miss — and the "
        "context line says why.\n"
    )


def render_skill(name=SKILL_NAME):
    """Render the skill as SKILL.md markdown text."""
    frontmatter = (
        "---\n"
        f"name: {name}\n"
        "description: Answer questions over your own documents with tiny "
        "offline RAG — index, ask with citations, budget the context, "
        "guard the answers with check/compare — no API key, no internet, "
        "zero dependencies.\n"
        "---\n"
    )
    body = (
        "\n# TinyRAG — offline RAG skill\n\n"
        "Use this skill whenever you need answers grounded in a set of "
        "documents: notes, manuals, codebases, research papers. "
        "Index first, ask second, cite always.\n\n"
        + _workflow_section()
        + "\n"
        + _rules_section()
        + "\n"
        + _commands_section()
        + "\n"
        + _example_section()
        + "\n## Quickstart\n\n"
        "```\n"
        "tinyrag index docs/                 # index a folder\n"
        "tinyrag ask \"What is RAG?\"         # ask one question\n"
        "tinyrag ask \"What is RAG?\" --max-context 200 --show-context\n"
        "tinyrag check questions.json --record   # record expectations\n"
        "tinyrag check questions.json            # re-check after edits\n"
        "tinyrag serve                           # ask in the browser\n"
        "```\n"
    )
    return frontmatter + body


def write_skill(directory, name=SKILL_NAME, text=None):
    """Write <directory>/<name>/SKILL.md (the layout agent CLIs expect).

    `text` overrides the render. Returns the path of the written file.
    """
    skill_dir = os.path.join(os.path.expanduser(directory), name)
    os.makedirs(skill_dir, exist_ok=True)
    path = os.path.join(skill_dir, "SKILL.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write(render_skill(name) if text is None else text)
    return path
