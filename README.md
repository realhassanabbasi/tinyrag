# 🔍 TinyRAG

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)
![Tests](https://img.shields.io/badge/tests-303%20passing-brightgreen?style=flat-square)
![Deps](https://img.shields.io/badge/dependencies-zero-blue?style=flat-square)
[![Live demo](https://img.shields.io/badge/demo-live%20showcase-0D9488?style=flat-square)](https://realhassanabbasi.github.io/tinyrag/)

**Ask questions over your own documents. No API key, no internet, no dependencies.**

TinyRAG is a minimal Retrieval-Augmented Generation pipeline built **from scratch** in pure Python: chunking, TF-IDF vectorization, cosine retrieval, and extractive answering — no sklearn, no numpy, no LLM. Index a folder of `.txt`/`.md` files, ask questions, get answers quoted from your documents with source citations. When nothing matches, it says so honestly instead of hallucinating.

## ✨ Features

- **Zero-dependency RAG** — the whole pipeline (tokenizer, TF-IDF, retriever, answerer) written by hand
- **Extractive answers** — every answer is a real sentence from your documents, never generated text
- **Source citations** — each answer names the document, chunk, and retrieval confidence
- **Honest misses** — below-threshold queries get "I couldn't find anything" instead of a guess
- **Persistent index** — build once, save to JSON, ask anytime without re-indexing
- **Evidence view** — `ask --sources N` shows the ranked chunks behind an answer (doc, chunk, score, excerpt); `--json` prints the answer plus sources for scripts
- **Context budget** — `ask --max-context N` caps the context the answer is drawn from to N characters: whole chunks while they fit, then the best sentences of the next chunk (scored the same way the answerer scores them), the rest dropped — with `--show-context` printing the exact fitted context and a report of what was kept, trimmed, and dropped; `--json` carries the same as a `context` object. `serve --max-context N` applies the same budget in the browser: the page shows the context line under every answer and `/ask` carries the same `context` object; `ask-batch --max-context N` applies it to every question in a set, each answer carrying its own `context`; `check --max-context N` and `compare --max-context N` apply it to the regression check and the two-index comparison, so the guard rails judge the answers the budget actually gives
- **Incremental refresh** — `refresh` re-indexes only added/edited files, drops deleted ones, and leaves unchanged files alone (signature = mtime + size)
- **Index stats** — `stats` shows documents, chunks, vocabulary size, per-document word counts, and the most common terms, read straight from the saved index; `--json` prints the same numbers for scripts
- **Lint the source files** — `lint PATH...` scores each knowledge-base file 0–100 on retrievability (substance, vocabulary, structure, sentences, uniqueness — five checks, 20 each, using the real tokenizer/chunker) before you index it; empty, stub, and exact-duplicate files fail with the weakest check named, `--min N` moves the bar (default 70), `--json` for dashboards, exit 1 below the bar for CI
- **Regression check** — `check` re-answers a saved question set after a refresh and flags answers that moved to a different document (or vanished); `--record` builds the baseline, `--fail-on-change` exits 1 for CI; `--max-context N` records and checks under the same budget `ask` uses, so the check guards the answers the budget actually gives
- **Search the index** — `search` lists the chunks that mention a word or phrase (doc, chunk, score, excerpt) using the same retriever `ask` uses, so search results always agree with what `ask` would cite; `-k` caps the matches, `--json` prints them for scripts
- **Answer a whole question set** — `ask-batch` runs every question in a `check` file through the same `ask` pipeline and prints the answers with sources, or writes them as a Markdown FAQ with `-o`; `--max-context N` caps the context each answer is drawn from, with a context line under every answer; `--json` prints them for scripts
- **Compare two indexes** — `compare` answers the same question set on an old index and a new one and reports what changed: same, changed text, moved to another document, newly answered, lost, or still unanswered; `-o` writes the comparison as a Markdown report, `--json` prints it for scripts; `--max-context N` answers both sides from the same budget, with a context line under each side
- **Merge two indexes** — `merge` combines two indexes into one searchable index (notes + docs, v1 + v2) with IDF rebuilt over the merged corpus; exact duplicates are kept once, same-doc conflicts keep the first index's version and name the doc in the report, never silently dropped; `-o` sets the output file (default `merged.json`), `--force` overwrites it
- **Diff two indexes** — `diff` shows what content changed between two index files, doc by doc: only in A, only in B, identical, or changed (chunk counts plus added/removed/rewritten chunk ids); `--json` prints it for scripts — run it before a merge, since a changed doc is exactly the doc `merge` resolves first-wins
- **Ask in the browser** — `serve` starts a tiny local web UI on localhost (stdlib only, no files served from disk): type a question, get the same quoted answer the CLI gives, with its citation and evidence list; `GET /health` reports the loaded index, `POST /ask` answers JSON for scripts; `serve --index-dir DIR` serves every index in a folder with a picker in the page; `serve --max-context N` caps the context each browser answer is drawn from, the same budget `ask` uses — and the page has a budget box, so one question can use a tighter budget than the next, capped at the server's budget
- **Agent skill export** — `tinyrag skill` prints the whole workflow (index → ask with citations → budget the context → guard with check/compare → serve) as an installable `SKILL.md` for Claude Code, Codex, and Cursor; `skill --out DIR` writes `DIR/tinyrag/SKILL.md`, the layout agent CLIs expect. The worked example in the skill is produced by a real ask over the bundled sample docs at render time, never a mockup — and now ends with a real serve round-trip: the skill starts the actual web server, asks through `POST /ask` with the page's budget box set, and quotes the real response, including a 500-char ask capped at the server's 200. The test suite checks the skill's command table against the real CLI parser, the serve example against a live round-trip, and — since v1.19.0 — the exported skill carries a `version:` stamp: `skill --diff PATH` compares an installed copy against the fresh export section by section (`--fail` exits 1 on drift for CI, `--json` for dashboards), so a skill installed before a feature landed is caught instead of silently teaching the old workflow; since v1.20.0, `skill --gate` prints the ready-to-paste GitHub Actions workflow and pre-commit hook that run that drift check on the vendored copy (`--drift PATH` repeatable, `--no-drift` opts out); since v1.21.0, `skill --gate --check` runs that same gate locally right now — every guarded copy diffed, stale or missing copies named, exit 1 on FAIL (`--json` for dashboards) — so you can prove the vendored copy is fresh before you ever paste the workflow into CI; since v1.22.0, `--gate --check --fix` closes the loop: stale or missing guarded copies are re-exported in place at their exact paths, then the gate re-runs so the verdict describes the state after the fix; since v1.23.0, `--dry-run` previews that repair first — every copy `--fix` would re-export named, nothing written; since v1.24.0, `--backup` keeps each overwritten copy as `<path>.bak` first, so hand edits survive the repair; since v1.25.0, `--gate --check --restore` undoes that repair byte-for-byte from each `.bak` (kept, preview with `--dry-run`)
- **IDF-weighted sentence picking** — rare terms (backpropagation) outrank common ones

## 🚀 Quickstart

```bash
pip install git+https://github.com/realhassanabbasi/tinyrag.git

# index your documents
tinyrag index ./my-notes

# ask questions
tinyrag ask "what is backpropagation"

# same question, but the answer may only come from 200 characters of context
tinyrag ask "what is backpropagation" --max-context 200 --show-context

# add a document later, then refresh instead of re-indexing everything
tinyrag refresh ./my-notes

# see what is actually in the index
tinyrag stats

# find the chunks that mention a word, before you ask
tinyrag search "backpropagation"

# score the source files before indexing — exit 1 below the bar
tinyrag lint ./my-notes

# guard the answers: record a baseline, then check after every refresh
tinyrag check questions.json --record
tinyrag check questions.json

# answer the whole set at once, or write it out as an FAQ page
tinyrag ask-batch questions.json
tinyrag ask-batch questions.json -o answers.md

# after a docs update, compare the old index with the new one
tinyrag compare index-v1.json index-v2.json questions.json

# combine two indexes into one you can ask across
tinyrag merge notes.json docs.json -o combined.json

# before merging, see what actually changed between two indexes
tinyrag diff index-v1.json index-v2.json

# ask in the browser instead of the terminal
tinyrag serve

# one server for every index you have — pick in the page
tinyrag serve --index-dir indexes

# export the whole workflow as an installable agent skill
tinyrag skill
tinyrag skill --out ~/.claude/skills
tinyrag skill --diff ~/.claude/skills/tinyrag/SKILL.md --fail  # CI: catch a stale install
```

Or run the instant demo (no install needed):

```bash
git clone https://github.com/realhassanabbasi/tinyrag.git
cd tinyrag
python demo.py
```

## 🌐 Live demo

See TinyRAG run without installing anything — the interactive showcase walks through the full loop (index → ask → search → stats → check) on the bundled sample docs, with real terminal output from `tinyrag 1.5.0`, plus the `serve` section with real output from `tinyrag 1.11.0`:

**https://realhassanabbasi.github.io/tinyrag/**

Every transcript on the page was captured from the real CLI — no mockups. The page is a single self-contained file (`docs/index.html`), no external assets, no tracking.

## 💡 Example

```
>>> tinyrag ask "how does RAG reduce hallucinations?"

A: RAG reduces hallucinations because answers are grounded in real documents.

   ↳ rag-explained.txt (chunk 0, confidence 0.29)

>>> tinyrag ask "what is the capital of france?"

A: I couldn't find anything relevant in your documents.

   (tip: index more documents or rephrase the question)
```

## 🔎 Show the evidence

An answer is one sentence, but the retriever scores several chunks — the
rest used to be thrown away. `--sources N` prints the ranked chunks behind
the answer so you can check it against what the index actually returned.
Chunks that scored 0.0 are never shown: they matched nothing.

```bash
tinyrag ask "python machine learning" --sources 3
```

```
Q: python machine learning

A: Python for Machine Learning Python is the most popular language for machine learning.

   ↳ python-ml.txt (chunk 0, confidence 0.41)

Evidence:
  1. python-ml.txt (chunk 0, 0.41) — "Python for Machine Learning Python is the most popular language for machine learning. Its ecosystem includes NumPy for numerical computing, pandas for data manipulation, and scikit-learn for classical…"
  2. neural-networks.txt (chunk 0, 0.11) — "Neural Networks Basics A neural network is a machine learning model inspired by the human brain. It consists of layers of interconnected nodes called neurons. Each connection has a weight that adjusts…"
```

For scripts, `--json` prints the answer plus the same sources list as pure
JSON (`question`, `answer`, `doc`, `chunk_id`, `confidence`, `sources`).
On an honest miss there is no Evidence block — nothing matched, so there
is nothing to show.

## 🧠 Context budget

A real RAG pipeline hands the model a context window, not the whole index.
`ask` used to read the top-k chunks in full — with big documents that
context is unbounded. `--max-context N` caps it at N characters: chunks are
walked best-first and kept whole while they fit; a chunk that doesn't fit is
trimmed to its best sentences (scored by the same IDF weights the answerer
uses, reassembled in original order); a chunk where not even one sentence
fits is dropped. The answer is then drawn only from what survived, and the
report says exactly what was kept, trimmed, and dropped — never silently.

```bash
tinyrag ask "what is backpropagation" --max-context 200 --show-context
```

```
Q: what is backpropagation

A: Training uses backpropagation: the network compares its prediction to the true answer, computes the error, and updates weights using gradient descent.

   ↳ neural-networks.txt (chunk 0, confidence 0.09)
   context: 150 / 200 chars (1 kept, 1 trimmed, 0 dropped)

Context: 150 / 200 chars (1 kept, 1 trimmed, 0 dropped)
  [neural-networks.txt chunk 0, 0.09] (trimmed)
    Training uses backpropagation: the network compares its prediction to the true answer, computes the error, and updates weights using gradient descent.
```

The full 825-character chunk was trimmed to the one sentence that answers
the question — the answer is unchanged, and the context line proves it.
`--show-context` without a budget prints the retrieved chunks whole, so you
can see exactly what the answer was drawn from either way. `--json` carries
the same fit as a `context` object (`budget`, `chars_in`, `chars_out`,
`kept`, `trimmed`, `dropped`, `truncated`, `chunks`).

The same budget works in the browser — `serve --max-context N` answers
every question from the fitted context, shows the context line under each
answer on the page, and `/ask` carries the same `context` object scripts
get from `ask --json`. A budget too small for any sentence is the same
honest miss in the browser, with the context line showing 0 kept. The
page also has a budget box above the question field — type a number and
that question answers from at most that many characters, capped at the
server's budget; scripts send the same number as `max_context` in the
`/ask` body.

It works the same way for a whole question set — `ask-batch
--max-context N` gives every question its own budget of N characters,
so a batch report proves what each answer was drawn from, question by
question. The budget is per question, not shared across the set: a
long answer to question one never starves question two.

The guard rails use the same budget. `check --max-context N` records
and re-answers every question from the fitted context, so a baseline
recorded under a budget guards the answers the budget actually gives —
a doc edit that changes the budgeted answer is flagged even when the
full-context answer never moved. The summary names the budget, and
`--json` carries each row's fit as `context` alongside the verdict.
`compare --max-context N` answers both sides from the same budget and
prints a context line under each side, so a comparison judges the
budgeted answers production actually serves:

```bash
tinyrag check questions.json --record --max-context 200
```

```
recorded 3 expectation(s) in questions.json (budget 200 chars/question)
  what is backpropagation? → neural-networks.txt
  what is python used for in machine learning? → python-ml.txt
  how does RAG reduce hallucinations? → rag-explained.txt
```

```bash
tinyrag check questions.json --max-context 200
```

```
  ✓ what is backpropagation? — neural-networks.txt (0.09)
  ✓ what is python used for in machine learning? — python-ml.txt (0.41)
  ✓ how does RAG reduce hallucinations? — rag-explained.txt (0.29)

3 checked: 3 steady, 0 changed (budget 200 chars/question)
```

```bash
tinyrag serve --max-context 200
```

```
serving your docs at http://127.0.0.1:8000 — context budget 200 chars — Ctrl+C to stop
```

A budget too small for any sentence is an honest miss, not a guess:

```bash
tinyrag ask "what is backpropagation" --max-context 5
```

```
Q: what is backpropagation

A: I couldn't find anything relevant in your documents.

   (tip: nothing fit in 5 chars — raise --max-context)
```

All output above is real, captured from the installed package.

## 🔄 Refresh the index

An index is a snapshot — documents grow, get edited, get deleted.
`refresh` compares each file's signature (modification time + size)
against the signatures stored in the index and only re-chunks what
actually changed. Unchanged files keep their old chunks; deleted files
drop out. IDF is corpus-wide, so vectors are rebuilt over the full
record set every refresh — the saved work is the re-reading and
re-chunking, not the math.

```bash
tinyrag refresh ./my-notes
```

```
Added: 1 (deep-learning.txt)
Updated: 0
Removed: 0
Unchanged: 2 (neural-networks.txt, python-ml.txt)
index now: 3 documents, 3 chunks
```

The new document is searchable immediately — no full re-index needed:

```
>>> tinyrag ask "what is backpropagation"

A: Backpropagation computes gradients by applying the chain rule through every layer.

   ↳ deep-learning.txt (chunk 0, confidence 0.2)
```

A second refresh with nothing changed is a no-op that says so
(`Unchanged: 3`, `Added: 0`). An index built by v1.1.0 has no stored
signatures, so the first refresh after upgrading rebuilds all docs once
and says so honestly (`note: old index had no file signatures`). For
scripts, `--json` prints the report (`added`, `updated`, `removed`,
`unchanged`, `docs`, `chunks`, `legacy`) as pure JSON.

## 📊 Index stats

After indexing, `stats` answers the obvious question: what is actually
in this index? Everything is read from the saved index file — nothing
is re-indexed or re-scored. Document counts come from the chunk
records, vocabulary size from the stored IDF table, and the most common
terms are counted from the chunk texts (a term counts once per chunk it
appears in, so a word repeated fifty times in one chunk still counts
once).

```bash
tinyrag stats
```

```
Documents: 3
Chunks: 3
Vocabulary: 229 terms
Words: 438 (avg 146.0 per chunk)
Largest document: rag-explained.txt (1 chunk, 167 words)

Per document:
  neural-networks.txt — 1 chunk, 124 words
  python-ml.txt — 1 chunk, 147 words
  rag-explained.txt — 1 chunk, 167 words

Most common terms (by chunks they appear in):
  data — in 3 chunks
  model — in 3 chunks
  accuracy — in 2 chunks
  also — in 2 chunks
  answer — in 2 chunks
  api — in 2 chunks
  deep — in 2 chunks
  during — in 2 chunks
  language — in 2 chunks
  learn — in 2 chunks
```

The output above is the real output on the bundled sample docs. For
scripts, `--json` prints the same payload (`documents`, `chunks`,
`terms`, `total_words`, `avg_chunk_words`, `docs`, `largest_doc`,
`top_terms`, `has_data`) as pure JSON. With no index file it says
`no index found — run tinyrag index <folder> first`; an empty index
says so too instead of printing zeros as if they meant something.

## 🧹 Lint the source files

`check` guards the answers after indexing; `lint` guards the files
before it. Each `.md`/`.txt` file (folders walked recursively, hidden
folders skipped) is scored 0–100 on five retrievability checks —
substance, vocabulary, structure, sentences, uniqueness, 20 points
each — using the real tokenizer and chunker, so a low score means
retrieval really would struggle with that file. Exact duplicates
(same normalized content) fail every copy after the first. Real
output:

```bash
$ tinyrag lint kb
Linting 3 document file(s), minimum 70/100
  PASS  kb/refunds-copy.md  88/100 (117 words, 1 chunk(s))
  FAIL  kb/refunds.md  88/100  weakest: substance 12/20
        • Only 117 word(s) — thin documents retrieve poorly; add real content (200+ words scores full).
        • Only 62 distinct content term(s) — questions can only match words that are here (80+ scores full).
        • Exact duplicate of kb/refunds-copy.md — index one copy.
  FAIL  kb/stub.md  41/100  weakest: substance 0/20
        • Only 4 word(s) — thin documents retrieve poorly; add real content (200+ words scores full).
        • Only 3 distinct content term(s) — questions can only match words that are here (80+ scores full).
        • Little structure — headings and blank-line paragraphs give chunks topical boundaries.
        • Sentences are fragments or walls — answers quote whole sentences, so write complete ones (5-40 words each).
1/3 passed, average 72.3/100 — BELOW THE BAR
# exit code 1 — wire it into CI before the index step
```

`--min N` moves the bar (default 70), `--json` prints the same report
for dashboards, and a folder with no document files fails too — a
gate that checks nothing must not pass silently.

## ✅ Regression check

`stats` shows what is in the index; `check` shows whether the index
still answers the same way. A question set is a JSON file of questions
plus the document each one should be answered from:

```json
{
  "questions": [
    {"question": "what is backpropagation?", "expect": null},
    {"question": "what is python used for in machine learning?", "expect": null},
    {"question": "how does RAG reduce hallucinations?", "expect": null}
  ]
}
```

`--record` fills in each `expect` from the current index — the
baseline. A plain `check` re-answers every question against the
current index and reports steady / changed / unrecorded per question:

```bash
tinyrag check questions.json --record
```

```
recorded 3 expectation(s) in questions.json
  what is backpropagation? → neural-networks.txt
  what is python used for in machine learning? → python-ml.txt
  how does RAG reduce hallucinations? → rag-explained.txt
```

```bash
tinyrag check questions.json
```

```
  ✓ what is backpropagation? — neural-networks.txt (0.09)
  ✓ what is python used for in machine learning? — python-ml.txt (0.41)
  ✓ how does RAG reduce hallucinations? — rag-explained.txt (0.29)

3 checked: 3 steady, 0 changed
```

The point is what happens after a `refresh`. Edit a document, refresh,
check again — an answer that moved (or vanished) is flagged, not
silently changed:

```
  ✗ what is alpha beta — expected a.txt, now no answer (0.0)
  ✓ what is delta epsilon — b.txt (0.82)

2 checked: 1 steady, 1 changed
```

A question with no recorded expectation reports `?` and is never
counted as a failure — the check only judges what was actually
recorded. For scripts, `--json` prints the report (`results`,
`checked`, `steady`, `changed`, `unrecorded`) as pure JSON, and
`--fail-on-change` exits 1 when anything changed, so the check plugs
straight into CI. A missing question file or malformed JSON is refused
outright (exit 1) instead of running a half-check.

If you serve with a budget, check with the same one. `check
--max-context N` records and re-answers every question from the fitted
context — the same `ask --max-context` pipeline, per question — so the
baseline guards the answers the budget actually gives. The summary
names the budget (`3 checked: 3 steady, 0 changed (budget 200
chars/question)`), `--record` notes it when it writes the baseline,
and `--json` carries each row's fit as `context` plus a top-level
`max_context`. A budget too small for any sentence is flagged as a
change (the answer vanished under the budget), never silently passed.
Without a budget the check behaves exactly as before.

## 🔍 Search the index

`ask` answers one question with one sentence; `stats` counts what is
indexed. Neither shows you *where* a word lives. `search` lists the
matching chunks — doc, chunk, score, excerpt — so you can see what the
index knows before you ask, and debug a bad answer by checking what the
retriever actually returned. The rows come from the same evidence
function behind `ask --sources`, so a search result always agrees with
what `ask` would cite for the same words. Chunks that scored 0.0 are
never matches: they matched nothing.

```bash
tinyrag search "python machine learning"
```

```
2 matches for "python machine learning" (3 chunks searched):
  1. python-ml.txt (chunk 0, 0.41) — "Python for Machine Learning Python is the most popular language for machine learning. Its ecosystem includes NumPy for numerical computing, pandas for data manipulation, and scikit-learn for classical…"
  2. neural-networks.txt (chunk 0, 0.11) — "Neural Networks Basics A neural network is a machine learning model inspired by the human brain. It consists of layers of interconnected nodes called neurons. Each connection has a weight that adjusts…"
```

`-k` caps the matches (default 5); a query with no overlap says so
honestly instead of forcing a guess:

```bash
tinyrag search "neural network" -k 1
```

```
1 match for "neural network" (3 chunks searched):
  1. neural-networks.txt (chunk 0, 0.27) — "Neural Networks Basics A neural network is a machine learning model inspired by the human brain. It consists of layers of interconnected nodes called neurons. Each connection has a weight that adjusts…"
```

```bash
tinyrag search "quantum flux capacitor"
```

```
No matches for "quantum flux capacitor" — nothing in the index scored above 0. Try different words or index more documents.
```

For scripts, `--json` prints the report (`query`, `matches`,
`total`, `searched_chunks`) as pure JSON. With no index file it says
`no index found — run tinyrag index <folder> first`.

## 📄 Answer a whole question set

`ask` answers one question; `check` re-answers a saved set only to
say whether anything moved. Neither hands you the answers
themselves. `ask-batch` does: it takes the same question-set file
`check` reads (`{"questions": [{"question": "..."}]}`), runs every
question through the exact pipeline `ask` runs, and prints the
answers with their sources — so a batch answer can never disagree
with a one-off `ask` for the same question. A question with no match
gets the honest miss text, never a guess.

```bash
tinyrag ask-batch questions.json
```

```
3 questions · 2 answered, 1 missed:

1. What is backpropagation?
   A: Training uses backpropagation: the network compares its prediction to the true answer, computes the error, and updates weights using gradient descent.
   ↳ neural-networks.txt (chunk 0, confidence 0.09)

2. How does RAG reduce hallucinations?
   A: RAG reduces hallucinations because answers are grounded in real documents.
   ↳ rag-explained.txt (chunk 0, confidence 0.29)

3. What is the capital of France?
   A: I couldn't find anything relevant in your documents.
```

`-o FILE` writes the same answers as a Markdown report — one
section per question, source line under every answer, an honest
"No answer found" line under the misses — ready to hand to someone
as an FAQ page built from your own documents:

```bash
tinyrag ask-batch questions.json -o answers.md
```

```
wrote 2 answers (1 missed) to answers.md
```

`--max-context N` applies the same per-question budget `ask` uses:
every answer is drawn only from its fitted context, and each block
carries its own context line — the Markdown report carries one too, so
the FAQ page shows what every answer was drawn from:

```bash
tinyrag ask-batch questions.json --max-context 200
```

```
3 questions · 2 answered, 1 missed:

1. What is backpropagation?
   A: Training uses backpropagation: the network compares its prediction to the true answer, computes the error, and updates weights using gradient descent.
   ↳ neural-networks.txt (chunk 0, confidence 0.09)
   context: 150 / 200 chars (1 kept, 1 trimmed, 0 dropped)

2. How does RAG reduce hallucinations?
   A: RAG reduces hallucinations because answers are grounded in real documents.
   ↳ rag-explained.txt (chunk 0, confidence 0.29)
   context: 74 / 200 chars (1 kept, 1 trimmed, 0 dropped)

3. What is the capital of France?
   A: I couldn't find anything relevant in your documents.
   context: 0 / 200 chars (0 kept, 0 trimmed, 0 dropped)
```

For scripts, `--json` prints the report (`questions`, `total`,
`answered`, `missed`, `max_context`) as pure JSON, each row carrying
its own `context` object (or `null` without a budget). A missing file
exits 1, a malformed question set is refused outright (same as
`check`), a budget below 1 exits 1, and with no index file it says
`no index found — run tinyrag index <folder> first`.

## 🔀 Compare two indexes

`check` guards one index against a recorded baseline; it never shows
the old answer next to the new one, and it cannot compare two indexes
at all. `compare` does: give it the index before a docs update and
the index after, and the same question-set file, and it answers every
question on both sides and reports what changed — `same`, `changed`
(same document, different sentence), `moved` (answered from a
different document), `new-answer`, `lost-answer`, or `still-missed`.
Each side is the answer `ask` would print on that index, so a compare
row can never disagree with a one-off `ask` on either side.

```bash
tinyrag compare index-v1.json index-v2.json questions.json
```

```
3 questions · 1 same, 1 changed, 1 still-missed:

1. What is backpropagation? [same]
   A: Training uses backpropagation: the network compares its prediction to the true answer, computes the error, and updates weights using gradient descent.
      ↳ neural-networks.txt (confidence 0.44)
   B: Training uses backpropagation: the network compares its prediction to the true answer, computes the error, and updates weights using gradient descent.
      ↳ neural-networks.txt (confidence 0.44)

2. How does RAG reduce hallucinations? [changed]
   A: RAG reduces hallucinations because answers are grounded in real documents.
      ↳ rag-explained.txt (confidence 0.36)
   B: Hallucinations drop when RAG reduces guessing by grounding answers in retrieved text.
      ↳ rag-explained.txt (confidence 0.35)

3. What is the capital of France? [still-missed]
   A: I couldn't find anything relevant in your documents.
   B: I couldn't find anything relevant in your documents.
```

`-o FILE` writes the same comparison as a Markdown report — one
section per question, before/after answers with a source line under
each, an honest "No answer found" line where a side missed. `--json`
prints the comparison (`questions`, `total`, one count per status) as
pure JSON. A missing question file exits 1, a malformed question set
is refused outright, and a missing index file names which side is
missing (`no first index found at ...`).

The comparison can run under a budget too. `compare --max-context N`
answers both sides from the same per-question budget — the same
`ask --max-context` pipeline — and prints a context line under each
side, so the statuses judge the answers the budget actually gives:

```bash
tinyrag compare index-v1.json index-v2.json questions.json --max-context 200
```

```
3 questions · 2 same, 1 changed · budget 200 chars/question:

3. how does RAG reduce hallucinations? [changed]
   A: RAG reduces hallucinations because answers are grounded in real documents.
      ↳ rag-explained.txt (confidence 0.29)
      context: 74 / 200 chars (1 kept, 1 trimmed, 0 dropped)
   B: Hallucinations drop when RAG reduces guessing by grounding answers in retrieved text.
      ↳ rag-explained.txt (confidence 0.29)
      context: 85 / 200 chars (1 kept, 1 trimmed, 0 dropped)
```

The Markdown report carries the same context lines (`*Context: ...*`
under each side), and `--json` carries both sides' fits as
`context_a` / `context_b` plus a top-level `max_context`. A budget so
small that nothing fits on either side reports `still-missed`, never a
guessed comparison. Without a budget the comparison is unchanged.

## 🔀 Merge two indexes

`compare` looks at two indexes side by side; it never lets you ask
one question across both. `merge` does: give it two index files and
it builds a single index holding both sets of chunks, with IDF
rebuilt over the merged corpus — so the merged index answers exactly
like an index built from both folders at once.

```bash
tinyrag merge notes.json docs.json -o combined.json
```

```
merged 1 + 1 documents, 1 + 1 chunks → 2 documents, 2 chunks
wrote merged index to combined.json
```

The merged index answers from either side:

```bash
tinyrag ask "what is backpropagation" --index combined.json
```

```
Q: what is backpropagation

A: Training uses backpropagation: the network compares its prediction to the true answer, computes the error, and updates weights using gradient descent.

   ↳ neural-networks.txt (chunk 0, confidence 0.26)
```

Dedupe is honest: exact duplicates (same doc, chunk id and text —
the same folder indexed twice) are kept once and counted; conflicts
(same doc + chunk id, different text) keep the first index's chunk,
count the second's as skipped, and list the doc names in the report.
The output file defaults to `merged.json`; an existing output file is
refused unless you pass `--force`. `--json` prints the merge report
(`docs_a`, `chunks_a`, `docs_b`, `chunks_b`, totals, skipped counts,
conflicted docs) as pure JSON. A missing index file names which side
is missing (`no first index found at ...`).

## 🔍 Diff two indexes

`merge` only reports its conflicts after the fact. `diff` shows them
before you merge: give it two index files and it compares their
contents doc by doc — only in A, only in B, identical, or changed,
with chunk counts plus how many chunks were added, removed, or
rewritten. A changed doc is exactly the doc `merge` will resolve
first-wins, so diff is the pre-merge check; between two snapshots of
the same folder it answers "what did my docs actually change?".

```bash
tinyrag diff index-v1.json index-v2.json
```

```
A: 2 documents, 2 chunks
B: 3 documents, 3 chunks
Only in A: 0
Only in B: 1 (c.txt)
Identical: 1 (b.txt)
Changed: 1
  a.txt — 1 chunk → 1 chunk (0 added, 0 removed, 1 changed)
```

Here `a.txt` was rewritten between the two snapshots while `b.txt`
is untouched and `c.txt` is new — and merging these two indexes does
indeed report one conflict, on `a.txt`. Diff reads only the saved
chunk records: no re-indexing, no re-scoring. `--json` prints the
diff (`docs_a`, `chunks_a`, `docs_b`, `chunks_b`, `shared`, the doc
lists, one row per changed doc with added/removed/changed chunk ids)
as pure JSON. A missing index file names which side is missing
(`no first index found at ...`).

## 🌐 Ask in the browser

Every command so far is terminal-only, and the live demo page is static —
it can show the loop but it cannot answer your questions. `serve` closes
that gap: one command starts a tiny web UI over the index you already
built, on localhost only (default port 8000, `--port` to change it). The
index loads once; every question runs through the exact `ask` pipeline,
so a browser answer can never disagree with the terminal answer for the
same question. The page is one built-in string — no files are served from
disk, so there is nothing to traverse — and the server talks to nothing
but the index on disk.

```bash
tinyrag serve
```

```
serving your docs at http://127.0.0.1:8000 — Ctrl+C to stop
```

Open that address and ask away: the answer appears quoted from your
documents, with its source document, chunk, and confidence underneath,
plus the evidence list when more than one chunk matched. A question with
no match gets the same honest miss the CLI gives. For scripts, the same
endpoints answer JSON:

```bash
curl http://127.0.0.1:8000/health
```

```json
{"ok": true, "indexes": [{"name": "index", "docs": 3, "chunks": 3}], "max_context": null, "version": "1.22.0"}
```

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question": "what is backpropagation"}'
```

```json
{"question": "what is backpropagation", "answer": "Training uses backpropagation: the network compares its prediction to the true answer, computes the error, and updates weights using gradient descent.", "doc": "neural-networks.txt", "chunk_id": 0, "confidence": 0.09, "sources": [{"rank": 1, "doc": "neural-networks.txt", "chunk_id": 0, "score": 0.09, "excerpt": "Neural Networks Basics A neural network is a machine learning model inspired by the human brain. It consists of layers of interconnected nodes called neurons. Each connection has a weight that adjusts…"}], "context": null, "index": "index"}
```

The output above is real — captured from the installed package against
the bundled sample docs. An empty question gets a 400 with an honest
error, and any route other than `/`, `/health`, or `/ask` is a 404.
With no index file it says `no index found — run tinyrag index <folder>
first` instead of starting an empty server.

With a budget, the browser answers from the fitted context — the same
budget `ask` uses — and the page shows the context line under the
citation (`Context: 150 / 200 chars (1 kept, 1 trimmed, 0 dropped)`).
`/ask` carries the same fit as a `context` object, and `/health` reports
the budget:

```bash
tinyrag serve --max-context 200
```

```
serving your docs at http://127.0.0.1:8000 — context budget 200 chars — Ctrl+C to stop
```

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question": "what is backpropagation"}'
```

```json
{"question": "what is backpropagation", "answer": "Training uses backpropagation: the network compares its prediction to the true answer, computes the error, and updates weights using gradient descent.", "doc": "neural-networks.txt", "chunk_id": 0, "confidence": 0.09, "sources": [{"rank": 1, "doc": "neural-networks.txt", "chunk_id": 0, "score": 0.09, "excerpt": "Training uses backpropagation: the network compares its prediction to the true answer, computes the error, and updates weights using gradient descent."}], "context": {"budget": 200, "chars_in": 150, "chars_out": 825, "kept": 1, "trimmed": 1, "dropped": 0, "truncated": true, "chunks": [{"doc": "neural-networks.txt", "chunk_id": 0, "score": 0.09, "trimmed": true, "chars": 150, "text": "Training uses backpropagation: the network compares its prediction to the true answer, computes the error, and updates weights using gradient descent."}]}, "index": "index"}
```

The evidence excerpt is the trimmed sentence, not the full chunk — the
answer, sources, and context are identical to what
`ask --max-context 200 --json` prints for the same question (the test
suite asserts exactly that). A budget too small for any sentence is the
same honest miss in the browser, with the context line showing 0 kept.

## 🗂️ Serve several indexes

One index per subject is the natural way to keep notes apart — course
notes, project docs, reading lists — but restarting the server to switch
between them is friction. `serve --index-dir DIR` loads every `*.json`
index in a folder into one server: the page gets an index picker, the
counts under the heading follow the picker, and every question is
answered from the index you picked. The answer payload names its index,
so a script answer is never ambiguous about its source.

```bash
tinyrag serve --index-dir indexes
```

```
serving 2 indexes (course, plants) at http://127.0.0.1:8000 — Ctrl+C to stop
skipped 1 file(s) that are not indexes: stray.json
```

Files in the folder that are not valid indexes (bad JSON, or JSON
without the chunks/idf/vectors shape) are skipped and named — a stray
file never stops the server. The index name is the file stem
(`course.json` → `course`), and `--index` and `--index-dir` together
are refused with a plain message: one source, not both. For scripts,
`/health` lists every index and `/ask` takes an `"index"` name:

```bash
curl http://127.0.0.1:8000/health
```

```json
{"ok": true, "indexes": [{"name": "course", "docs": 3, "chunks": 3}, {"name": "plants", "docs": 1, "chunks": 1}], "max_context": null, "version": "1.22.0"}
```

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question": "what is photosynthesis", "index": "plants"}'
```

```json
{"question": "what is photosynthesis", "answer": "Photosynthesis Photosynthesis is the process by which green plants convert sunlight, water and carbon dioxide into oxygen and glucose.", "doc": "plants.txt", "chunk_id": 0, "confidence": 0.46, "sources": [{"rank": 1, "doc": "plants.txt", "chunk_id": 0, "score": 0.46, "excerpt": "Photosynthesis Photosynthesis is the process by which green plants convert sunlight, water and carbon dioxide into oxygen and glucose. Chlorophyll in the leaves captures light energy."}], "index": "plants"}
```

Ask without an `"index"` when several are loaded and the server refuses
instead of guessing — a question must never silently land on the wrong
documents:

```json
{"error": "pick an index", "indexes": ["course", "plants"]}
```

An unknown name gets the same treatment (`"unknown index 'nope'"` with
the list of real names). All output above is real, captured from the
installed package.

The picker page has a budget box above the question field, so one
question can use a tighter budget than the next without restarting the
server. It sends the number with the question as `max_context` —
scripts can do the same. With the server running at `--max-context
200`, asking with 150 in the box answers from 150 chars of context:

```bash
curl -X POST http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question": "what is backpropagation", "index": "course", "max_context": 150}'
```

```json
{"question": "what is backpropagation", "answer": "Training uses backpropagation: the network compares its prediction to the true answer, computes the error, and updates weights using gradient descent.", "doc": "neural-networks.txt", "chunk_id": 0, "confidence": 0.09, "sources": [{"rank": 1, "doc": "neural-networks.txt", "chunk_id": 0, "score": 0.09, "excerpt": "Training uses backpropagation: the network compares its prediction to the true answer, computes the error, and updates weights using gradient descent."}], "context": {"budget": 150, "chars_in": 150, "chars_out": 825, "kept": 1, "trimmed": 1, "dropped": 0, "truncated": true, "chunks": [{"doc": "neural-networks.txt", "chunk_id": 0, "score": 0.09, "trimmed": true, "chars": 150, "text": "Training uses backpropagation: the network compares its prediction to the true answer, computes the error, and updates weights using gradient descent."}]}, "index": "course"}
```

The server budget is the ceiling: asking with 500 in the box is capped
at 200, and the `context` object reports the budget actually used
(`"budget": 200, "chars_in": 150, "kept": 1, "trimmed": 1`), so a
capped answer never hides it. A bad budget — 0, a negative, a string,
a fraction — gets a 400 with `max_context must be a positive integer`.
When the server runs without a budget the box starts empty; with one,
it starts pre-filled with the server's budget.

## 🤖 Agent skill export

Agent skills are small instruction packs (a `SKILL.md`) that coding
agents install and follow. `tinyrag skill` exports TinyRAG's whole
workflow as one — the RAG loop (index → ask with citations → budget
the context → guard with check/compare → serve), the honest-answer
rules, and every command — so an agent answers from your documents
the same way the CLI does, instead of guessing from memory.

```bash
tinyrag skill                  # print the skill
tinyrag skill --out ~/.claude/skills   # install it: writes ~/.claude/skills/tinyrag/SKILL.md
```

The worked example inside the skill is produced by a real ask over
the bundled sample docs at render time — never a mockup:

```
## Worked example (real output)

Indexed the three bundled sample docs, then asked one question twice — once plain, once with a 200-character context budget:

Q: "What is Retrieval-Augmented Generation?"

A: What is Retrieval-Augmented Generation Retrieval-Augmented Generation, or RAG, is a technique that combines a retriever with a generator.

Source: rag-explained.txt (chunk 0, confidence 0.38)

With `--max-context 200` the same question answers from the fitted context:

A: What is Retrieval-Augmented Generation Retrieval-Augmented Generation, or RAG, is a technique that combines a retriever with a generator.

Context: 137 / 200 chars (1 kept, 1 trimmed, 0 dropped)
```

The example now ends with the same question through the browser —
`tinyrag serve --max-context 200`, 200 typed in the page's budget
box, `POST /ask` answered by the real server at render time:

```
The same question through the browser: `tinyrag serve --max-context 200`, 200 typed in the page's budget box, `POST /ask` answered by the real server:

A: What is Retrieval-Augmented Generation Retrieval-Augmented Generation, or RAG, is a technique that combines a retriever with a generator.

Context: 137 / 200 chars (1 kept, 1 trimmed, 0 dropped)

The browser answer is the CLI answer — same pipeline, same sentence, same fit. Typing 500 in the box instead does not buy more context: the server budget is the ceiling, so the reported budget stays 200:

Context: 137 / 200 chars (1 kept, 1 trimmed, 0 dropped)
```

A skill is installed once and goes stale as the tool moves on, so
the export is stamped with its version and can be diffed against
an installed copy — read-only, section by section:

```bash
tinyrag skill --diff ~/.claude/skills/tinyrag/SKILL.md          # report drift
tinyrag skill --diff ~/.claude/skills/tinyrag/SKILL.md --fail   # exit 1 on drift (CI)
tinyrag skill --diff ~/.claude/skills/tinyrag/SKILL.md --json   # machine-readable
```

Real output against a stale 1.17.0 install missing a section:

```
installed: 1.17.0  current: 1.22.0
+ added section: Quickstart
Drifted — re-export with `tinyrag skill --out DIR`.
```

The drift check only guards a copy if it runs in automation, so
`skill --gate` prints the wiring — a GitHub Actions workflow and a
pre-commit hook, both diffing the vendored copy by default:

```bash
tinyrag skill --gate                              # guard skills/tinyrag/SKILL.md
tinyrag skill --gate --drift path/to/SKILL.md     # guard another copy (repeatable)
tinyrag skill --gate --no-drift                   # gate with no drift check
tinyrag skill --gate --check                      # run the gate locally, now
tinyrag skill --gate --check --drift path/to/SKILL.md --json
tinyrag skill --gate --check --fix                # re-export stale copies in place
```

Real output:

```
GitHub Actions workflow:

# .github/workflows/tinyrag-skill.yml
name: tinyrag skill drift
on: [push, pull_request]
jobs:
  skill-drift:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: pip install tinyrag
      # fail if the vendored skill copy is stale
      - run: tinyrag skill --diff skills/tinyrag/SKILL.md --fail

pre-commit hook:

# .git/hooks/pre-commit  (chmod +x it)
#!/bin/sh
set -e
# fail if the vendored skill copy is stale
tinyrag skill --diff skills/tinyrag/SKILL.md --fail
```

Printing the gate only helps once it is pasted into CI, so
`--gate --check` runs the same check locally — every guarded copy
diffed against the fresh export, exit 1 when any copy is stale or
missing. `--fix` closes the loop — stale copies re-exported in
place at their exact guarded paths (missing copies created, parent
folders included), in-sync copies untouched, and the gate re-run so
the verdict describes the state after the fix — and `--dry-run`
previews that repair first, naming every copy `--fix` would
re-export and writing nothing — and `--backup` keeps each
overwritten copy as `<path>.bak` first (byte-for-byte, so even a
copy that is no longer valid UTF-8 is preserved exactly; if the
backup cannot be written, the original is left alone) — and
`--restore` undoes a `--fix --backup` byte-for-byte from each
`.bak` (the backup is kept, so the undo can be repeated or
inspected; preview it with `--dry-run`; a restored hand edit
drifts again and the gate says so). Real output against a
vendored 1.24.0 copy:

```
$ tinyrag skill --gate --check --fix --backup
fixed: skills/tinyrag/SKILL.md (re-exported 1.25.0)
backup kept: skills/tinyrag/SKILL.md.bak
Gate: PASS — every guarded copy is in sync. Commit the refreshed copies.
$ tinyrag skill --gate --check --restore --dry-run
would restore: skills/tinyrag/SKILL.md (from skills/tinyrag/SKILL.md.bak)
Dry run — nothing written. Re-run without --dry-run to apply the restore.
in sync: skills/tinyrag/SKILL.md (1.25.0)
Gate: PASS — every guarded copy is in sync.
$ tinyrag skill --gate --check --restore
restored: skills/tinyrag/SKILL.md (from skills/tinyrag/SKILL.md.bak, kept)
drifted: skills/tinyrag/SKILL.md (installed 1.24.0, current 1.25.0, 2 section(s) differ)
Gate: FAIL — re-export with `tinyrag skill --out DIR`, then commit the refreshed copy.
```

A fresh export diffs as `In sync`, a copy with no version stamp
(exported before stamps existed) drifts honestly, and a missing
file exits 1 — a missing skill is not "in sync". The skill's
Quickstart also teaches the budgeted browser surface
(`serve --max-context 200`) and the multi-index picker
(`serve --index-dir indexes/`).

The skill's command table is checked against the real CLI parser by
the test suite: every subcommand the parser knows must appear in the
skill, so the skill can never go stale as commands are added. All
output above is real, captured from the installed package.

## 🏗️ Architecture

```
                    ┌──────────┐
  ./my-notes ──────▶│ chunker  │  sliding window, 400 words / 80 overlap
                    └────┬─────┘
                         ▼
                    ┌──────────┐
                    │vectorizer│  TF-IDF from scratch, L2-normalized,
                    └────┬─────┘  english stopwords removed
                         ▼
  .tinyrag/index.json (chunks + idf + vectors, persisted)
                         │
  "your question" ──▶ tokenize ──▶ vectorize ──▶ ┌───────────┐
                                                 │ retriever │ cosine top-k
                                                 └─────┬─────┘
                                                       ▼
                                                 ┌───────────┐
                                                 │  context  │ fit top-k into
                                                 └─────┬─────┘ a char budget
                                                       ▼
                                                 ┌───────────┐
                                                 │ answerer  │ best sentence by
                                                 └───────────┘ IDF-weighted term
                                                               overlap + citation
```

**Design decisions:**
- **TF-IDF instead of embeddings** — runs anywhere, no model downloads, no API; the honest trade-off is keyword matching instead of semantic understanding.
- **Extractive instead of generative** — without an LLM there is nothing to generate with; quoting real sentences guarantees zero hallucination by construction.
- **IDF-weighted sentence scoring** — plain term-overlap lets two common words beat one rare, decisive term; weighting by IDF fixes that.
- **Stopword removal** — "what is the" matches every document; dropping ~100 common words is standard IR practice and cut false positives to zero in testing.
- **Context budget trims sentences, never words** — cutting mid-sentence would hand the answerer fragments; the budget keeps whole sentences, best-first, in original order, and reports what it cut.

## ⚠️ Honest limitations

- **English-only tokenizer** (`[a-z]+`) — other languages won't tokenize.
- **Keyword matching, not semantics** — "car" won't match "automobile"; no synonyms, no stemming.
- **Single-term queries on long docs score low** — TF-IDF cosine dilutes one rare term across a long document (measured: 0.09 on the demo corpus vs 0.29–0.30 for multi-term queries).
- **Naive sentence splitter** — abbreviations like "e.g." can split sentences early.
- **Small-scale design** — whole index lives in memory as JSON; fine for notes and docs, not for millions of pages.

## 🧪 Tests

```bash
python -m unittest discover -s tests   # 303 tests, all passing
```

Covers: chunking boundaries and overlap, TF-IDF normalization and IDF weighting, cosine sanity, retrieval ranking, IDF-weighted answer picking, honest-miss behavior, index save/load roundtrip, context budget (whole-chunk fit, best-first trim in original order, no-term sentences dropped, chunk dropped when nothing fits, zero-score chunks ignored, budget validation, payload schema, format output, `ask --max-context`/`--show-context`/--json CLI incl. tiny-budget honest miss and huge-budget no-op), evidence rows (shape, zero-score drop, excerpt truncation, --sources/--json CLI, miss shows no evidence), refresh (no-change no-op, edited/added/deleted files, legacy-index rebuild, missing index/folder, --json report), stats (aggregates, per-doc rows, top terms by chunk count, empty index, largest doc, text/--json CLI, missing index), lint (good doc passes, stub fails with weakest named, --min moves the bar, recursive/hidden/suffix rules, explicit-file + dedupe, missing path, empty + non-UTF-8, no-files not ok, bad minimum, exact duplicate fails second copy, repeated lines hurt uniqueness, CLI exit codes/JSON/missing path, exported skill teaches lint), check (record fills expectations, steady on no change, changed after edit+refresh incl. honest miss, unrecorded never a failure, malformed JSON refused, text/--json CLI, --fail-on-change exit codes, missing file exits 1; check budget: rows agree with `ask --max-context` incl. the context object, tiny-budget change flagged honestly, record under a budget guards budgeted answers, bad budget raises/exits 1, text/--json/--record name the budget), search (known-term match, best-first across docs, no-overlap empty result, -k cap, agreement with ask evidence, text/--json CLI, no-match message, missing index), ask-batch (known-question answer, honest miss, counts math, agreement with ask, Markdown report, text/--json CLI, -o writes file, missing/malformed file exit 1; batch budget: rows agree with `ask --max-context` incl. the context object, tiny-budget honest miss, huge-budget no-op, bad budget raises/exits 1, text/Markdown/--json carry the context line), compare (changed/same/moved/new-answer/lost-answer/still-missed, counts math, agreement with ask on both sides, Markdown report, text/--json CLI, -o writes file, missing index/file, malformed file exit 1; compare budget: rows agree with `ask --max-context` on both sides incl. both context objects, tiny-budget status flip to still-missed, bad budget raises/exits 1, text/Markdown/--json carry the context lines), merge (disjoint counts, answers from both sides, agreement with ask, IDF rebuilt over the merged corpus, exact duplicates skipped, conflict keeps first, meta merged, text/--json CLI, missing index, existing output refused without --force), diff (identical indexes, only-in-each-side, changed-doc chunk math incl. added/removed/changed ids, empty indexes, text/--json CLI, missing index, diff predicts merge conflicts), serve (browser answer agrees with the CLI, miss shape, page has the ask form and no external assets, GET / serves the page, /health schema, POST /ask round-trip incl. miss, empty-question and bad-JSON 400s, unknown-route 404, missing index message; multi-index: folder load skips junk, page has the picker, /health lists indexes, /ask routes by name, wrong-index miss, unknown/no-index 400s, payload names its index, --index-dir empty/missing/conflict messages; serve budget: browser answer with a budget agrees with `ask --max-context` incl. the context object, tiny-budget honest miss, huge-budget no-op, /health reports the budget, page renders the context line, bad budget exits 1), skill export (frontmatter incl. version stamp, workflow/rules/commands/example sections, command table matches the real CLI parser exactly, worked example quotes a real ask incl. the budgeted context line, `skill --out` writes `DIR/tinyrag/SKILL.md`, CLI print; skill drift: in-sync, stale-version-only with no phantom section, missing stamp, changed/added/removed section named, missing file raises/exits 1, payload schema, CLI text/JSON/--fail; skill gate: default/custom/empty drift paths, quoted paths, bad drift refused, exported skill documents --gate, CLI --gate/--drift/--no-drift and conflict exits; gate check: fresh/stale/missing/empty/dedupe, payload schema, CLI pass/stale-exit-1/JSON/conflicts; gate fix: stale refreshed in place, missing copy + parents created, fresh copy untouched, mixed copies, unwritable path is an error not a crash, payload names fixed/errors, CLI fix/JSON/conflicts; gate-fix backup: byte-for-byte .bak incl. non-UTF-8, missing/fresh get none, default fix writes no .bak, unwritable backup leaves the original alone, payload/preview/CLI text+JSON name backups, conflicts exit 1; gate-fix restore: byte-for-byte incl. non-UTF-8 + .bak kept, identical untouched, missing .bak error, missing copy recreated, honest FAIL after restore, preview/CLI text+JSON, missing .bak exits 1 even on Gate: PASS, conflicts exit 1), and a full end-to-end run over the sample docs.

## 📁 Project structure

```
tinyrag/
├── tinyrag/
│   ├── cli.py          # index / ask / refresh / stats / lint / check / search / ask-batch / compare / merge / diff / serve / skill commands
│   ├── lint.py         # lint knowledge-base files before indexing (5 retrievability checks, duplicates fail, --min/--json, exit 1)
│   ├── skill_gate.py   # skill --gate — prints the CI workflow + pre-commit hook, --check runs it locally, --fix refreshes stale copies, --restore undoes from .bak
│   ├── skills.py       # agent skill export — renders the RAG workflow as SKILL.md from the real pipeline (worked example is a real ask + a real serve round-trip; version-stamped, diff_skill reports drift)
│   ├── chunker.py      # sliding-window chunking
│   ├── vectorizer.py   # tokenizer + TF-IDF + cosine, from scratch
│   ├── retriever.py    # top-k cosine ranking
│   ├── answerer.py     # extractive answering with citations
│   ├── context.py      # context budget — fit top-k chunks into N chars (whole / best-sentence trim / drop, with report)
│   ├── evidence.py     # evidence rows behind an answer (--sources/--json)
│   ├── refresh.py      # incremental re-index (added/updated/removed/unchanged)
│   ├── stats.py        # index stats (docs/chunks/vocab/top terms)
│   ├── check.py        # regression check (saved question set, --record/--fail-on-change, --max-context)
│   ├── search.py       # search the index (matching chunks, -k/--json)
│   ├── ask_batch.py    # answer a whole question set (text/--json/-o Markdown, per-question --max-context)
│   ├── compare.py      # compare two indexes on one question set (text/--json/-o Markdown, --max-context)
│   ├── merge.py        # merge two indexes into one (dedupe + conflict rules, --json/--force)
│   ├── diff.py         # diff two indexes' contents (only/identical/changed docs, --json)
│   ├── serve.py        # local web UI (localhost-only, GET / + /health, POST /ask, same ask pipeline as the CLI; --index-dir serves many indexes with a picker; --max-context applies the context budget in the browser; the page has a per-question budget box, capped at the server budget)
│   ├── store.py        # index save/load (JSON)
│   └── data/sample_docs/  # 3 demo documents
├── tests/test_tinyrag.py
├── demo.py             # zero-arg end-to-end demo
└── pyproject.toml
```

## 👤 Author

**Hassan Abbasi** — AI Engineer building AI-powered products with excellent user experiences.
[GitHub](https://github.com/realhassanabbasi)
