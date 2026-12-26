"""Lint knowledge-base files before indexing: score each one, fail below a bar.

`check` guards the answers after indexing; `lint` guards the source
files before it, so CI can fail a pull request that adds an empty,
stub, or duplicated document the same way it fails one that breaks a
test. Scoring uses the real pipeline pieces (tokenize, chunk_text),
so a low score means retrieval really would struggle with the file.
"""

import hashlib
import os
import re

from .chunker import chunk_text
from .vectorizer import tokenize

DEFAULT_MIN = 70
DOC_SUFFIXES = (".md", ".txt")
_SENTENCE_RE = re.compile(r"[.!?]+(?:\s|$)")


def find_doc_files(paths):
    """Expand files/folders into a sorted, de-duplicated file list.

    Folders are walked recursively for .md/.txt files (the suffixes
    `index` reads); hidden folders (.git, .tinyrag, ...) are skipped.
    Explicit files are taken as given, whatever their suffix. Missing
    paths raise FileNotFoundError naming the path.
    """
    found = []
    seen = set()
    for path in paths:
        if os.path.isfile(path):
            candidates = [path]
        elif os.path.isdir(path):
            candidates = []
            for root, dirs, files in os.walk(path):
                dirs[:] = sorted(d for d in dirs if not d.startswith("."))
                for name in sorted(files):
                    if name.lower().endswith(DOC_SUFFIXES):
                        candidates.append(os.path.join(root, name))
        else:
            raise FileNotFoundError(path)
        for candidate in candidates:
            key = os.path.realpath(candidate)
            if key not in seen:
                seen.add(key)
                found.append(candidate)
    return found


def _score_text(text):
    """Score one document 0-100 on five retrievability checks (20 each)."""
    words = text.split()
    tokens = tokenize(text)
    unique = set(tokens)
    paragraphs = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    headings = [ln for ln in text.splitlines()
                if ln.lstrip().startswith("#")]
    sentences = [s for s in _SENTENCE_RE.split(text) if s.strip()]
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

    # substance: enough words to chunk and retrieve from
    substance = 20 if len(words) >= 200 else round(20 * len(words) / 200)
    # vocabulary: distinct content terms a question could match
    vocabulary = 20 if len(unique) >= 80 else round(20 * len(unique) / 80)
    # structure: headings/paragraphs give chunks topical boundaries
    structure = min(20, 8 * len(headings) + 4 * len(paragraphs))
    # sentences: extractive answers quote sentences; fragments quote badly
    avg_sentence = len(words) / len(sentences) if sentences else 0
    if not sentences:
        sentence_score = 0
    elif 5 <= avg_sentence <= 40:
        sentence_score = 20
    elif avg_sentence < 5:
        sentence_score = round(20 * avg_sentence / 5)
    else:
        sentence_score = max(0, 20 - round((avg_sentence - 40) / 10))
    # freshness of lines: repeated lines dilute TF-IDF with copies
    repeated = len(lines) - len(set(lines))
    repeat_ratio = repeated / len(lines) if lines else 0
    uniqueness = max(0, 20 - round(40 * repeat_ratio))

    breakdown = {
        "substance": substance,
        "vocabulary": vocabulary,
        "structure": structure,
        "sentences": sentence_score,
        "uniqueness": uniqueness,
    }
    feedback = []
    if substance < 20:
        feedback.append(
            f"Only {len(words)} word(s) — thin documents retrieve "
            "poorly; add real content (200+ words scores full).")
    if vocabulary < 20:
        feedback.append(
            f"Only {len(unique)} distinct content term(s) — questions "
            "can only match words that are here (80+ scores full).")
    if structure < 20:
        feedback.append(
            "Little structure — headings and blank-line paragraphs "
            "give chunks topical boundaries.")
    if sentence_score < 20:
        feedback.append(
            "Sentences are fragments or walls — answers quote whole "
            "sentences, so write complete ones (5-40 words each).")
    if uniqueness < 20:
        feedback.append(
            f"{repeated} repeated line(s) — duplicates dilute "
            "retrieval; keep one copy.")
    return breakdown, feedback, {
        "words": len(words),
        "terms": len(unique),
        "chunks": len(chunk_text(text)),
        "paragraphs": len(paragraphs),
        "headings": len(headings),
    }


def lint_file(path, minimum=DEFAULT_MIN):
    """Score one document file. Unreadable/empty files fail, never crash."""
    result = {"path": path, "min": minimum, "duplicate_of": None}
    try:
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
    except (OSError, UnicodeDecodeError) as exc:
        result.update(score=None, breakdown=None, feedback=[],
                      stats=None, passed=False,
                      error=f"unreadable: {exc.__class__.__name__}")
        return result
    if not text.strip():
        result.update(score=None, breakdown=None, stats=None,
                      feedback=["File is empty — there is nothing "
                                "to index."],
                      passed=False, error="empty")
        return result
    breakdown, feedback, stats = _score_text(text)
    total = sum(breakdown.values())
    weakest = min(breakdown, key=lambda k: breakdown[k])
    result.update(score=total, breakdown=breakdown, feedback=feedback,
                  stats=stats, weakest=weakest,
                  passed=total >= minimum, error=None,
                  _digest=hashlib.sha256(
                      " ".join(text.lower().split()).encode()).hexdigest())
    return result


def lint_paths(paths, minimum=DEFAULT_MIN):
    """Lint every document under paths. Returns a summary dict.

    Byte-different files with identical normalized content are exact
    duplicates: every copy after the first fails, naming the original,
    because indexing the same document twice only splits its votes.
    """
    if not 0 <= minimum <= 100:
        raise ValueError("minimum must be between 0 and 100")
    files = find_doc_files(paths)
    results = [lint_file(path, minimum) for path in files]
    seen = {}
    for r in results:
        digest = r.pop("_digest", None)
        if digest is None:
            continue
        if digest in seen:
            r["duplicate_of"] = seen[digest]
            r["passed"] = False
            r["feedback"] = r["feedback"] + [
                f"Exact duplicate of {seen[digest]} — index one copy."]
        else:
            seen[digest] = r["path"]
    scored = [r["score"] for r in results if r["score"] is not None]
    failed = [r for r in results if not r["passed"]]
    return {
        "min": minimum,
        "files": results,
        "total": len(results),
        "passed": len(results) - len(failed),
        "failed": len(failed),
        "average": round(sum(scored) / len(scored), 1) if scored else None,
        "ok": bool(results) and not failed,
    }


def lint_payload(summary):
    """JSON-ready payload (the summary already is; copy the top level)."""
    return dict(summary)


def format_lint(summary):
    """Plain-text report: one line per file, fixes under the failures."""
    lines = [f"Linting {summary['total']} document file(s), "
             f"minimum {summary['min']}/100"]
    for r in summary["files"]:
        if r["error"] and r["score"] is None:
            lines.append(f"  FAIL  {r['path']}  ({r['error']})")
        elif r["passed"]:
            lines.append(f"  PASS  {r['path']}  {r['score']}/100 "
                         f"({r['stats']['words']} words, "
                         f"{r['stats']['chunks']} chunk(s))")
        else:
            lines.append(f"  FAIL  {r['path']}  {r['score']}/100"
                         f"  weakest: {r['weakest']} "
                         f"{r['breakdown'][r['weakest']]}/20")
        if not r["passed"]:
            for fix in r["feedback"]:
                lines.append(f"        • {fix}")
    if summary["total"] == 0:
        lines.append("  No document files found (.md, .txt).")
    average = summary["average"]
    lines.append(f"{summary['passed']}/{summary['total']} passed"
                 + (f", average {average}/100" if average is not None else "")
                 + f" — {'OK' if summary['ok'] else 'BELOW THE BAR'}")
    return "\n".join(lines)
