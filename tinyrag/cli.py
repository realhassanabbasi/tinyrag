"""Command line: index a folder, ask questions, run the demo."""

from __future__ import annotations

import argparse
import json
import os
import sys

from . import __version__
from .answerer import answer
from .ask_batch import (ask_batch_markdown, ask_batch_payload,
                        format_ask_batch)
from .check import (check_payload, format_check, load_questions,
                    record_expectations, save_questions)
from .chunker import chunk_folder
from .compare import (compare_markdown, compare_payload, format_compare)
from .context import context_payload, fit_context, format_context
from .diff import diff_indexes, format_diff
from .evidence import evidence_payload, format_evidence
from .lint import DEFAULT_MIN, format_lint, lint_paths, lint_payload
from .merge import DEFAULT_OUT, format_merge, merge_indexes
from .refresh import format_refresh, refresh_index, scan_folder
from .retriever import retrieve
from .search import format_search, search_payload
from .serve import DEFAULT_PORT, serve
from .skill_gate import (check_gate, fix_gate, format_gate_check,
                         format_gate_fix, format_gate_preview,
                         format_gate_restore,
                         format_gate_restore_preview,
                         gate_check_payload, preview_fix_gate,
                         preview_restore_gate, render_gate,
                         restore_gate)
from .skills import (diff_skill, render_skill, skill_diff_payload,
                     write_skill)
from .stats import format_stats, stats_payload
from .store import build_index, load_index, save_index
from .vectorizer import build_idf, tokenize, vectorize

DEFAULT_INDEX = os.path.join(".tinyrag", "index.json")


def cmd_skill(out_path: str | None = None,
              diff_path: str | None = None,
              fail: bool = False, as_json: bool = False,
              gate: bool = False, drift: list | None = None,
              no_drift: bool = False, check: bool = False,
              fix: bool = False, dry_run: bool = False,
              backup: bool = False,
              restore: bool = False) -> None:
    if (drift or no_drift) and not gate:
        print("--drift/--no-drift only work with --gate")
        sys.exit(1)
    if check and not gate:
        print("--check only works with --gate")
        sys.exit(1)
    if fix and not (gate and check):
        print("--fix only works with --gate --check")
        sys.exit(1)
    if dry_run and not (gate and check and (fix or restore)):
        print("--dry-run only works with --gate --check "
              "--fix/--restore")
        sys.exit(1)
    if backup and not (gate and check and fix):
        print("--backup only works with --gate --check --fix")
        sys.exit(1)
    if restore and not (gate and check):
        print("--restore only works with --gate --check")
        sys.exit(1)
    if restore and (fix or backup):
        print("--restore cannot combine with --fix/--backup — "
              "restore first, review, then fix")
        sys.exit(1)
    if gate:
        if out_path or diff_path or (not check and (fail or as_json)):
            print("--gate cannot combine with --out/--diff"
                  + ("" if check else "/--fail/--json"))
            sys.exit(1)
        if drift and no_drift:
            print("--drift and --no-drift cannot combine")
            sys.exit(1)
        if check:
            paths = [] if no_drift else drift
            if restore and dry_run:
                result = preview_restore_gate(paths)
            elif restore:
                result = restore_gate(paths)
            elif fix and dry_run:
                result = preview_fix_gate(paths, backup=backup)
            elif fix:
                result = fix_gate(paths, backup=backup)
            else:
                result = check_gate(paths)
            if as_json:
                print(json.dumps(gate_check_payload(result)))
            elif restore and dry_run:
                print(format_gate_restore_preview(result), end="")
            elif restore:
                print(format_gate_restore(result), end="")
            elif dry_run:
                print(format_gate_preview(result), end="")
            elif fix:
                print(format_gate_fix(result), end="")
            else:
                print(format_gate_check(result), end="")
            if not result["ok"] or result.get("restore_errors"):
                sys.exit(1)
            return
        print(render_gate([] if no_drift else drift), end="")
        return
    if diff_path:
        try:
            result = diff_skill(diff_path)
        except FileNotFoundError:
            print(f"no such file: {diff_path}")
            sys.exit(1)
        if as_json:
            print(json.dumps(skill_diff_payload(result)))
        else:
            installed = result["installed_version"] or "unstamped"
            print(f"installed: {installed}  "
                  f"current: {result['current_version']}")
            for heading in result["added"]:
                print(f"+ added section: {heading or '(preamble)'}")
            for heading in result["removed"]:
                print(f"- removed section: {heading or '(preamble)'}")
            for heading in result["changed"]:
                print(f"~ changed section: {heading or '(preamble)'}")
            if result["drifted"]:
                print("Drifted — re-export with `tinyrag skill --out DIR`.")
            else:
                print("In sync — the installed skill matches this export.")
        if fail and result["drifted"]:
            sys.exit(1)
        return
    if out_path:
        path = write_skill(out_path)
        print(f"wrote {path}")
        return
    print(render_skill())


def cmd_index(folder: str, index_path: str = DEFAULT_INDEX) -> None:
    records = chunk_folder(folder)
    if not records:
        print(f"no .txt/.md files found in {folder}")
        return
    docs_tokens = [tokenize(r["text"]) for r in records]
    idf = build_idf(docs_tokens)
    vectors = [vectorize(t, idf) for t in docs_tokens]
    save_index(build_index(records, idf, vectors,
                           meta={"docs": scan_folder(folder)}), index_path)
    n_docs = len({r["doc"] for r in records})
    print(f"indexed {n_docs} documents → {len(records)} chunks → {index_path}")


def cmd_refresh(folder: str, index_path: str = DEFAULT_INDEX,
                as_json: bool = False) -> None:
    if not os.path.isdir(folder):
        print(f"no such folder: {folder}")
        return
    try:
        report = refresh_index(folder, index_path)
    except FileNotFoundError:
        print("no index found — run `tinyrag index <folder>` first")
        return
    if as_json:
        print(json.dumps(report, indent=2))
        return
    print(format_refresh(report))


def cmd_stats(index_path: str = DEFAULT_INDEX, as_json: bool = False) -> None:
    if not os.path.exists(index_path):
        print("no index found — run `tinyrag index <folder>` first")
        return
    payload = stats_payload(load_index(index_path))
    if as_json:
        print(json.dumps(payload, indent=2))
        return
    print(format_stats(payload))


def cmd_lint(paths: list, minimum: int = DEFAULT_MIN,
             as_json: bool = False) -> None:
    try:
        summary = lint_paths(paths, minimum)
    except FileNotFoundError as exc:
        print(f"no such file or folder: {exc.args[0]}")
        sys.exit(1)
    except ValueError as exc:
        print(str(exc))
        sys.exit(1)
    if as_json:
        print(json.dumps(lint_payload(summary), indent=2))
    else:
        print(format_lint(summary))
    if not summary["ok"]:
        sys.exit(1)


def cmd_check(questions_path: str, index_path: str = DEFAULT_INDEX,
              as_json: bool = False, record: bool = False,
              fail_on_change: bool = False,
              max_context: int | None = None) -> None:
    if max_context is not None and max_context < 1:
        print("max-context must be at least 1")
        sys.exit(1)
    if not os.path.exists(questions_path):
        print(f"no such file: {questions_path}")
        sys.exit(1)
    try:
        questions = load_questions(questions_path)
    except ValueError as exc:
        print(str(exc))
        sys.exit(1)
    if not os.path.exists(index_path):
        print("no index found — run `tinyrag index <folder>` first")
        return
    index = load_index(index_path)
    if record:
        recorded = record_expectations(index, questions,
                                       max_context=max_context)
        save_questions(questions_path, recorded)
        n = sum(1 for q in recorded if q["expect"] is not None)
        note = (f" (budget {max_context} chars/question)"
                if max_context is not None else "")
        print(f"recorded {n} expectation(s) in {questions_path}{note}")
        for q in recorded:
            expect = q["expect"] if q["expect"] is not None else "no answer"
            print(f"  {q['question']} → {expect}")
        return
    payload = check_payload(index, questions, max_context=max_context)
    if as_json:
        print(json.dumps(payload, indent=2))
    else:
        print(format_check(payload))
    if fail_on_change and payload["changed"] > 0:
        sys.exit(1)


def cmd_ask_batch(questions_path: str, index_path: str = DEFAULT_INDEX,
                  k: int = 3, out_path: str | None = None,
                  as_json: bool = False,
                  max_context: int | None = None) -> None:
    if max_context is not None and max_context < 1:
        print("max-context must be at least 1")
        sys.exit(1)
    if not os.path.exists(questions_path):
        print(f"no such file: {questions_path}")
        sys.exit(1)
    try:
        questions = load_questions(questions_path)
    except ValueError as exc:
        print(str(exc))
        sys.exit(1)
    if not os.path.exists(index_path):
        print("no index found — run `tinyrag index <folder>` first")
        return
    payload = ask_batch_payload(load_index(index_path), questions, k=k,
                                max_context=max_context)
    if as_json:
        print(json.dumps(payload, indent=2))
        return
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(ask_batch_markdown(payload))
        print(f"wrote {payload['answered']} answer"
              f"{'s' if payload['answered'] != 1 else ''} "
              f"({payload['missed']} missed) to {out_path}")
        return
    print(format_ask_batch(payload))


def cmd_compare(index_a_path: str, index_b_path: str, questions_path: str,
                k: int = 3, out_path: str | None = None,
                as_json: bool = False,
                max_context: int | None = None) -> None:
    if max_context is not None and max_context < 1:
        print("max-context must be at least 1")
        sys.exit(1)
    if not os.path.exists(questions_path):
        print(f"no such file: {questions_path}")
        sys.exit(1)
    try:
        questions = load_questions(questions_path)
    except ValueError as exc:
        print(str(exc))
        sys.exit(1)
    for label, path in (("first", index_a_path), ("second", index_b_path)):
        if not os.path.exists(path):
            print(f"no {label} index found at {path} — run "
                  "`tinyrag index <folder>` first")
            return
    payload = compare_payload(load_index(index_a_path),
                              load_index(index_b_path), questions, k=k,
                              max_context=max_context)
    if as_json:
        print(json.dumps(payload, indent=2))
        return
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(compare_markdown(payload))
        print(f"wrote comparison of {payload['total']} question"
              f"{'s' if payload['total'] != 1 else ''} to {out_path}")
        return
    print(format_compare(payload))


def cmd_diff(index_a_path: str, index_b_path: str,
             as_json: bool = False) -> None:
    for label, path in (("first", index_a_path), ("second", index_b_path)):
        if not os.path.exists(path):
            print(f"no {label} index found at {path} — run "
                  "`tinyrag index <folder>` first")
            return
    payload = diff_indexes(load_index(index_a_path),
                           load_index(index_b_path))
    if as_json:
        print(json.dumps(payload, indent=2))
        return
    print(format_diff(payload))


def cmd_merge(index_a_path: str, index_b_path: str,
              out_path: str = DEFAULT_OUT, as_json: bool = False,
              force: bool = False) -> None:
    for label, path in (("first", index_a_path), ("second", index_b_path)):
        if not os.path.exists(path):
            print(f"no {label} index found at {path} — run "
                  "`tinyrag index <folder>` first")
            return
    if not force and os.path.exists(out_path):
        print(f"{out_path} already exists — pass -o FILE or --force "
              "to overwrite")
        return
    report = merge_indexes(load_index(index_a_path),
                           load_index(index_b_path), out_path)
    if as_json:
        print(json.dumps(report, indent=2))
        return
    print(format_merge(report))


def cmd_search(query: str, index_path: str = DEFAULT_INDEX, k: int = 5,
               as_json: bool = False) -> None:
    if not os.path.exists(index_path):
        print("no index found — run `tinyrag index <folder>` first")
        return
    payload = search_payload(load_index(index_path), query, k=k)
    if as_json:
        print(json.dumps(payload, indent=2))
        return
    print(format_search(payload))


def cmd_serve(index_path: str | None = None, index_dir: str | None = None,
              port: int = DEFAULT_PORT, k: int = 3,
              max_context: int | None = None) -> None:
    if max_context is not None and max_context < 1:
        print("max-context must be at least 1")
        sys.exit(1)
    if index_path is not None and index_dir is not None:
        print("serve takes one index source — pick --index or "
              "--index-dir, not both")
        return
    if index_dir is not None:
        if not os.path.isdir(index_dir):
            print(f"no index folder {index_dir} — run "
                  "`tinyrag index <folder> --out "
                  f"{index_dir}/<name>.json` first")
            return
        serve(None, index_dir, port, k, max_context)
        return
    path = index_path or DEFAULT_INDEX
    if not os.path.exists(path):
        print("no index found — run `tinyrag index <folder>` first")
        return
    serve(path, None, port, k, max_context)


def cmd_ask(question: str, index_path: str = DEFAULT_INDEX, k: int = 3,
            sources: int = 0, as_json: bool = False,
            max_context: int | None = None,
            show_context: bool = False) -> None:
    if max_context is not None and max_context < 1:
        print("max-context must be at least 1")
        sys.exit(1)
    if not os.path.exists(index_path):
        print("no index found — run `tinyrag index <folder>` first")
        return
    index = load_index(index_path)
    q_terms = tokenize(question)
    q_vec = vectorize(q_terms, index["idf"])
    ranked = retrieve(q_vec, index["vectors"], k=k)
    fit = None
    if max_context is not None or show_context:
        # --show-context without a budget shows the retrieved chunks whole:
        # the budget is exactly their total length, so nothing is trimmed.
        budget = max_context
        if budget is None:
            budget = sum(len(index["chunks"][i]["text"])
                         for i, s in ranked if s > 0.0) or 1
        fit = fit_context(ranked, index["chunks"], budget,
                          set(q_terms), index["idf"])
        fitted_chunks = [e["chunk"] for e in fit["entries"]]
        fitted_ranked = [(i, e["score"])
                         for i, e in enumerate(fit["entries"])]
        result = answer(set(q_terms), index["idf"], fitted_ranked,
                        fitted_chunks)
        rows = evidence_payload(fitted_ranked, fitted_chunks, n=k)
    else:
        result = answer(set(q_terms), index["idf"], ranked, index["chunks"])
        rows = evidence_payload(ranked, index["chunks"], n=k)
    if as_json:
        payload = {
            "question": question,
            "answer": result["text"],
            "doc": result["doc"],
            "chunk_id": result["chunk_id"],
            "confidence": result["confidence"],
            "sources": rows,
            "context": context_payload(fit) if fit is not None else None,
        }
        print(json.dumps(payload, indent=2))
        return
    print(f"\nQ: {question}\n")
    print(f"A: {result['text']}")
    if result["doc"]:
        print(f"\n   ↳ {result['doc']} (chunk {result['chunk_id']}, "
              f"confidence {result['confidence']})")
        if max_context is not None and fit is not None:
            print(f"   context: {fit['chars_in']} / {fit['budget']} chars "
                  f"({fit['kept']} kept, {fit['trimmed']} trimmed, "
                  f"{fit['dropped']} dropped)")
        if show_context and fit is not None:
            print(f"\n{format_context(fit)}")
        if sources > 0 and rows:
            print(f"\n{format_evidence(rows[:sources])}")
    else:
        if fit is not None and not fit["entries"] and max_context is not None:
            print(f"\n   (tip: nothing fit in {max_context} chars — "
                  "raise --max-context)")
        else:
            print("\n   (tip: index more documents or rephrase the question)")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="tinyrag",
                                description="Ask questions over your own documents.")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    pi = sub.add_parser("index", help="index a folder of .txt/.md files")
    pi.add_argument("folder", help="folder with documents")
    pi.add_argument("--out", default=DEFAULT_INDEX, help="index file path")

    pa = sub.add_parser("ask", help="ask a question over the index")
    pa.add_argument("question", help="your question in quotes")
    pa.add_argument("--index", default=DEFAULT_INDEX, help="index file path")
    pa.add_argument("-k", type=int, default=3, help="chunks to consider")
    pa.add_argument("--sources", type=int, default=0,
                    help="show the top N retrieved chunks as evidence")
    pa.add_argument("--max-context", type=int, default=None,
                    help="cap the context the answer is drawn from, "
                    "in characters")
    pa.add_argument("--show-context", action="store_true",
                    help="print the exact context the answer was drawn from")
    pa.add_argument("--json", action="store_true",
                    help="print the answer + sources as JSON")

    pr = sub.add_parser("refresh", help="re-index only files that changed")
    pr.add_argument("folder", help="folder with documents")
    pr.add_argument("--index", default=DEFAULT_INDEX, help="index file path")
    pr.add_argument("--json", action="store_true",
                    help="print the refresh report as JSON")

    ps = sub.add_parser("stats", help="show what is in the index")
    ps.add_argument("--index", default=DEFAULT_INDEX, help="index file path")
    ps.add_argument("--json", action="store_true",
                    help="print the stats as JSON")

    ps = sub.add_parser("search", help="find the chunks that mention a "
                        "word or phrase")
    ps.add_argument("query", help="words to look for, in quotes")
    ps.add_argument("--index", default=DEFAULT_INDEX, help="index file path")
    ps.add_argument("-k", type=int, default=5,
                    help="matches to show (default 5)")
    ps.add_argument("--json", action="store_true",
                    help="print the matches as JSON")

    pc = sub.add_parser("ask-batch", help="answer a whole question set "
                        "in one run, optionally as a Markdown report")
    pc.add_argument("questions", help="JSON question-set file "
                    "(same format as check)")
    pc.add_argument("--index", default=DEFAULT_INDEX, help="index file path")
    pc.add_argument("-k", type=int, default=3,
                    help="chunks to consider per question")
    pc.add_argument("-o", default=None, metavar="FILE",
                    help="write the answers as a Markdown report")
    pc.add_argument("--json", action="store_true",
                    help="print the answers as JSON")
    pc.add_argument("--max-context", type=int, default=None,
                    help="cap the context each answer is drawn from, in "
                    "characters — same budget as ask --max-context; "
                    "each question gets its own budget")

    pc = sub.add_parser("compare", help="answer the same question set "
                        "on two indexes, show what changed")
    pc.add_argument("index_a", help="first (before) index file")
    pc.add_argument("index_b", help="second (after) index file")
    pc.add_argument("questions", help="JSON question-set file "
                    "(same format as check)")
    pc.add_argument("-k", type=int, default=3,
                    help="chunks to consider per question")
    pc.add_argument("-o", default=None, metavar="FILE",
                    help="write the comparison as a Markdown report")
    pc.add_argument("--json", action="store_true",
                    help="print the comparison as JSON")
    pc.add_argument("--max-context", type=int, default=None,
                    help="cap the context each answer is drawn from, in "
                    "characters — same budget as ask --max-context; "
                    "both sides answer from the same budget")

    pc = sub.add_parser("merge", help="combine two indexes into one "
                        "searchable index")
    pc.add_argument("index_a", help="first index file")
    pc.add_argument("index_b", help="second index file")
    pc.add_argument("-o", default=DEFAULT_OUT, metavar="FILE",
                    help="merged index file (default merged.json)")
    pc.add_argument("--json", action="store_true",
                    help="print the merge report as JSON")
    pc.add_argument("--force", action="store_true",
                    help="overwrite the output file if it exists")

    pc = sub.add_parser("diff", help="show what content changed "
                        "between two indexes")
    pc.add_argument("index_a", help="first index file")
    pc.add_argument("index_b", help="second index file")
    pc.add_argument("--json", action="store_true",
                    help="print the diff as JSON")

    pc = sub.add_parser("serve", help="ask your docs in the browser — "
                        "a tiny local web UI on localhost")
    pc.add_argument("--index", default=None, help="index file path")
    pc.add_argument("--index-dir", default=None,
                    help="folder of index files — serve them all with a "
                    "picker in the page (instead of --index)")
    pc.add_argument("--port", type=int, default=DEFAULT_PORT,
                    help="port to listen on (default 8000, localhost only)")
    pc.add_argument("-k", type=int, default=3,
                    help="chunks to consider per question")
    pc.add_argument("--max-context", type=int, default=None,
                    help="cap the context each answer is drawn from to N "
                    "characters — same budget as ask --max-context; "
                    "the page shows what was kept, trimmed, and dropped")

    pc = sub.add_parser("skill", help="export this workflow as an "
                        "installable agent skill (SKILL.md)")
    pc.add_argument("--out", default=None, metavar="DIR",
                    help="write DIR/tinyrag/SKILL.md instead of printing")
    pc.add_argument("--diff", default=None, metavar="PATH",
                    help="compare an installed SKILL.md against the "
                    "fresh export and report drift (read-only)")
    pc.add_argument("--fail", action="store_true",
                    help="with --diff or --gate --check, exit 1 when the installed "
                    "skill has drifted (for CI)")
    pc.add_argument("--json", action="store_true",
                    help="with --diff or --gate --check, print the report as JSON")
    pc.add_argument("--gate", action="store_true",
                    help="print a ready-to-paste CI workflow and "
                    "pre-commit hook that fail on a stale vendored "
                    "skill copy")
    pc.add_argument("--drift", action="append", default=None,
                    metavar="PATH",
                    help="with --gate, guard this installed skill "
                    "copy instead of the default (repeatable)")
    pc.add_argument("--no-drift", action="store_true",
                    help="with --gate, print the gate with no drift "
                    "check")
    pc.add_argument("--fix", action="store_true",
                    help="with --gate --check, re-export stale or "
                    "missing guarded copies in place, then re-check")
    pc.add_argument("--dry-run", action="store_true",
                    help="with --gate --check --fix/--restore, preview the "
                    "repair: name every copy --fix would re-export, "
                    "write nothing")
    pc.add_argument("--backup", action="store_true",
                    help="with --gate --check --fix, keep each "
                    "overwritten copy as <path>.bak first "
                    "(with --dry-run, preview the backups too)")
    pc.add_argument("--restore", action="store_true",
                    help="with --gate --check, undo a --fix "
                    "--backup: put each guarded copy back "
                    "byte-for-byte from its <path>.bak (kept), "
                    "then re-check; add --dry-run to preview")
    pc.add_argument("--check", action="store_true",
                    help="with --gate, run the gate locally now "
                    "instead of printing it; exits 1 when a guarded "
                    "copy is stale or missing (--json for dashboards)")

    pc = sub.add_parser("lint", help="score knowledge-base files "
                        "before indexing, exit 1 below --min")
    pc.add_argument("paths", nargs="+", metavar="PATH",
                    help="document files or folders (.md/.txt)")
    pc.add_argument("--min", type=int, default=DEFAULT_MIN, dest="minimum",
                    help="minimum score to pass (default 70)")
    pc.add_argument("--json", action="store_true",
                    help="print the lint report as JSON")

    pc = sub.add_parser("check", help="re-answer a saved question set, "
                        "flag answers that moved")
    pc.add_argument("questions", help="JSON question-set file")
    pc.add_argument("--index", default=DEFAULT_INDEX, help="index file path")
    pc.add_argument("--json", action="store_true",
                    help="print the check report as JSON")
    pc.add_argument("--record", action="store_true",
                    help="record the current top document as the "
                    "expectation for each question")
    pc.add_argument("--fail-on-change", action="store_true",
                    help="exit 1 if any answer changed (for CI)")
    pc.add_argument("--max-context", type=int, default=None,
                    help="cap the context each answer is drawn from, in "
                    "characters — same budget as ask --max-context; "
                    "record and check under the same budget production "
                    "uses")

    args = p.parse_args(argv)
    if args.cmd == "index":
        cmd_index(args.folder, args.out)
    elif args.cmd == "search":
        cmd_search(args.query, args.index, args.k, args.json)
    elif args.cmd == "ask":
        cmd_ask(args.question, args.index, args.k, args.sources, args.json,
                args.max_context, args.show_context)
    elif args.cmd == "refresh":
        cmd_refresh(args.folder, args.index, args.json)
    elif args.cmd == "stats":
        cmd_stats(args.index, args.json)
    elif args.cmd == "lint":
        cmd_lint(args.paths, args.minimum, args.json)
    elif args.cmd == "check":
        cmd_check(args.questions, args.index, args.json, args.record,
                  args.fail_on_change, args.max_context)
    elif args.cmd == "ask-batch":
        cmd_ask_batch(args.questions, args.index, args.k, args.o,
                      args.json, args.max_context)
    elif args.cmd == "compare":
        cmd_compare(args.index_a, args.index_b, args.questions, args.k,
                    args.o, args.json, args.max_context)
    elif args.cmd == "merge":
        cmd_merge(args.index_a, args.index_b, args.o, args.json,
                  args.force)
    elif args.cmd == "serve":
        cmd_serve(args.index, args.index_dir, args.port, args.k,
                  args.max_context)
    elif args.cmd == "diff":
        cmd_diff(args.index_a, args.index_b, args.json)
    elif args.cmd == "skill":
        cmd_skill(args.out, args.diff, args.fail, args.json,
                  args.gate, args.drift, args.no_drift, args.check,
                  args.fix, args.dry_run, args.backup,
                  args.restore)


if __name__ == "__main__":
    main()
