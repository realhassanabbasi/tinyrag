"""Agent skill export: package TinyRAG's offline RAG workflow.

Agent skills (Claude Code, Codex, Cursor) are small SKILL.md instruction
packs. This module renders one from TinyRAG's REAL pipeline — nothing
invented, nothing hardcoded twice.

The worked example is produced by a real ask over the bundled sample
docs at render time, so the skill always shows genuine output, never a
mockup. It ends with a real serve round-trip: the skill starts the
actual web server on a free localhost port, asks the same question
through `POST /ask` with the page's budget box set, and quotes the
real HTTP response — including a second ask above the server budget
that proves the cap, because the reported budget is the server's.
The command table is checked against the real CLI parser by
the test suite: every subcommand the parser knows must appear here.

The frontmatter carries a `version:` stamp, and `diff_skill()`
compares an installed copy against the fresh export section by
section — a skill installed once goes stale as the tool moves on,
and the drift check names exactly what changed since the install.
"""

import json
import os
import threading
import urllib.error
import urllib.request

from . import __version__
from .ask_batch import ask_one
from .chunker import chunk_folder
from .serve import make_server
from .store import build_index
from .vectorizer import build_idf, tokenize, vectorize

SKILL_NAME = "tinyrag"

# The worked example runs against the bundled sample docs at render
# time, through the exact pipeline `ask` runs.
EXAMPLE_QUESTION = "What is Retrieval-Augmented Generation?"
EXAMPLE_BUDGET = 200
# The serve round-trip asks with a budget above the server's, so the
# example proves the cap: the server budget wins.
EXAMPLE_OVER_BUDGET = 500


def _serve_roundtrip(index, question, server_budget,
                     per_question_budget):
    """One real question through the real web server.

    Starts the actual `serve` handler on a free localhost port with
    `server_budget`, POSTs the question with `per_question_budget`
    in the budget box, and returns the parsed `POST /ask` response —
    the same JSON a browser gets. A non-200 response raises
    ValueError with the server's own error message, and any transport
    failure propagates: the skill never falls back to invented
    output, so a broken server breaks the render loudly instead of
    teaching a lie.
    """
    server = make_server(index, port=0, max_context=server_budget)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        body = json.dumps({"question": question,
                           "max_context": per_question_budget}
                          ).encode("utf-8")
        request = urllib.request.Request(
            f"http://{host}:{port}/ask", data=body,
            headers={"Content-Type": "application/json"},
            method="POST")
        try:
            with urllib.request.urlopen(request) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            payload = json.loads(e.read().decode("utf-8"))
            raise ValueError(payload.get("error", "serve request failed"))
    finally:
        server.shutdown()
        server.server_close()


def _context_line(fit):
    return (f"Context: {fit['chars_in']} / {fit['budget']} chars "
            f"({fit['kept']} kept, {fit['trimmed']} trimmed, "
            f"{fit['dropped']} dropped)")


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
    ("lint", "score knowledge-base files before indexing, exit 1 below --min"),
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
        "is capped at it. The worked example below shows the real "
        "round-trip — the same question asked through the page, "
        "with the cap proven by the reported budget. `ask-batch` answers a whole question set "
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
        "- **Keep this skill fresh.** It is stamped with the TinyRAG "
        "version that exported it. Run `tinyrag skill --diff "
        "<installed SKILL.md> --fail` in CI: a copy installed before "
        "a feature landed drifts, and the diff names the sections "
        "that changed. `tinyrag skill --gate` prints the ready-to-"
        "paste workflow and pre-commit hook that run that check on "
        "the vendored copy, and `tinyrag skill --gate --check` runs "
        "the same gate locally, right now, exiting 1 when a guarded "
        "copy is stale or missing, and `tinyrag skill --gate "
        "--check --fix` re-exports stale or missing guarded copies "
        "in place, then re-checks — add `--dry-run` to preview "
        "that repair first: every copy `--fix` would re-export is "
        "named, nothing is written. Add `--backup` to keep each "
        "overwritten copy as `<path>.bak` first, so hand edits "
        "survive the repair, and `tinyrag skill --gate --check "
        "--restore` undoes that repair byte-for-byte from each "
        "`.bak` (kept, preview with `--dry-run`) — a restored "
        "hand edit will drift again, and the gate says so.\n"
    )


def _example_section():
    index = _sample_index()
    plain = ask_one(index, EXAMPLE_QUESTION)
    budgeted = ask_one(index, EXAMPLE_QUESTION,
                       max_context=EXAMPLE_BUDGET)
    served = _serve_roundtrip(index, EXAMPLE_QUESTION,
                              EXAMPLE_BUDGET, EXAMPLE_BUDGET)
    capped = _serve_roundtrip(index, EXAMPLE_QUESTION,
                              EXAMPLE_BUDGET, EXAMPLE_OVER_BUDGET)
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
        f"{_context_line(budgeted['context'])}\n\n"
        "The budgeted answer agrees with the plain answer here because "
        "the best sentence fits inside the budget. When it does not, "
        "the answer changes or becomes an honest miss — and the "
        "context line says why.\n\n"
        "The same question through the browser: `tinyrag serve "
        "--max-context 200`, 200 typed in the page's budget box, "
        "`POST /ask` answered by the real server:\n\n"
        f"A: {served['answer']}\n\n"
        f"{_context_line(served['context'])}\n\n"
        "The browser answer is the CLI answer — same pipeline, same "
        "sentence, same fit. Typing 500 in the box instead does not "
        "buy more context: the server budget is the ceiling, so the "
        "reported budget stays 200:\n\n"
        f"{_context_line(capped['context'])}\n"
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
        f"version: {__version__}\n"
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
        "tinyrag lint docs/                      # score source files before indexing\n"
        "tinyrag serve --max-context 200         # ask in the browser, budgeted\n"
        "tinyrag serve --index-dir indexes/      # picker page over many indexes\n"
        "tinyrag skill --diff ~/.claude/skills/tinyrag/SKILL.md --fail\n"
        "tinyrag skill --gate                    # CI + pre-commit drift gate\n"
        "tinyrag skill --gate --check            # run that gate locally now\n"
        "tinyrag skill --gate --check --fix      # refresh stale copies in place\n"
        "tinyrag skill --gate --check --fix --dry-run  # preview that fix\n"
        "tinyrag skill --gate --check --fix --backup   # keep .bak copies\n"
        "tinyrag skill --gate --check --restore        # undo from .bak\n"
        "```\n"
    )
    return frontmatter + body


def _split_sections(text):
    """Map each `## ` heading to the text under it ("" = preamble)."""
    sections = {"": []}
    current = ""
    for line in text.splitlines():
        if line.startswith("## "):
            current = line[3:].strip()
            sections[current] = [line]
        else:
            sections[current].append(line)
    return {h: "\n".join(lines).strip() for h, lines in sections.items()}


def _without_version_line(text):
    """The text with its `version:` frontmatter line removed.

    The stamp is compared on its own — leaving it in the section
    text would report every version bump as a phantom change to
    the pre-heading section.
    """
    return "\n".join(
        line for line in text.splitlines()
        if not line.startswith("version:"))


def _installed_version(text):
    """The `version:` line from a skill's frontmatter, or None."""
    if not text.startswith("---\n"):
        return None
    frontmatter = text.split("---", 2)[1]
    for line in frontmatter.splitlines():
        if line.startswith("version:"):
            return line.split(":", 1)[1].strip() or None
    return None


def diff_skill(path, name=SKILL_NAME):
    """Diff an installed SKILL.md against the fresh export.

    Returns {"path", "installed_version", "current_version",
    "drifted", "added", "removed", "changed"} where added/removed/
    changed are sorted heading lists, from the fresh export's point
    of view (added = the export gained it since the install).
    Raises FileNotFoundError when the installed file is missing —
    a missing skill is not "in sync". A copy with no version stamp
    (exported before stamps existed) drifts honestly.
    """
    with open(path, encoding="utf-8") as f:
        installed = f.read()
    fresh = render_skill(name)
    installed_sections = _split_sections(_without_version_line(installed))
    fresh_sections = _split_sections(_without_version_line(fresh))
    added = sorted(h for h in fresh_sections
                   if h not in installed_sections)
    removed = sorted(h for h in installed_sections
                     if h not in fresh_sections)
    changed = sorted(
        h for h in fresh_sections
        if h in installed_sections
        and fresh_sections[h] != installed_sections[h])
    installed_version = _installed_version(installed)
    drifted = bool(added or removed or changed
                   or installed_version != __version__)
    return {
        "path": path,
        "installed_version": installed_version,
        "current_version": __version__,
        "drifted": drifted,
        "added": added,
        "removed": removed,
        "changed": changed,
    }


def skill_diff_payload(result):
    """Machine-readable envelope for a skill-drift result."""
    return {
        "path": result["path"],
        "installed_version": result["installed_version"],
        "current_version": result["current_version"],
        "drifted": result["drifted"],
        "added": result["added"],
        "removed": result["removed"],
        "changed": result["changed"],
    }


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
