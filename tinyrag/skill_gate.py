"""Print a ready-to-paste CI / pre-commit gate for the exported skill.

The drift check (`skill --diff --fail`) only guards an installed copy
if somebody wires it into automation. This module renders that wiring:
a GitHub Actions workflow and a pre-commit hook that diff the vendored
skill copy against the fresh export and fail when it goes stale.
"""

from __future__ import annotations

import os
import shlex

from .skills import diff_skill, render_skill, skill_diff_payload

# Where `tinyrag skill --out skills/` installs the copy a repo vendors.
DEFAULT_DRIFT_PATHS = ["skills/tinyrag/SKILL.md"]


def _validate(drift):
    if drift is None:
        return list(DEFAULT_DRIFT_PATHS)
    if (not isinstance(drift, (list, tuple))
            or not all(isinstance(p, str) and p.strip() for p in drift)):
        raise ValueError(
            "drift must be a list of non-empty path strings")
    return list(drift)


def _diff_commands(drift):
    return [f"tinyrag skill --diff {shlex.quote(p)} --fail"
            for p in drift]


def render_workflow(drift=None):
    """GitHub Actions workflow that fails on a stale vendored skill."""
    paths = _validate(drift)
    lines = [
        "# .github/workflows/tinyrag-skill.yml",
        "name: tinyrag skill drift",
        "on: [push, pull_request]",
        "jobs:",
        "  skill-drift:",
        "    runs-on: ubuntu-latest",
        "    steps:",
        "      - uses: actions/checkout@v4",
        "      - uses: actions/setup-python@v5",
        "        with:",
        '          python-version: "3.12"',
        "      - run: pip install tinyrag",
    ]
    if paths:
        for cmd in _diff_commands(paths):
            lines.append(
                "      # fail if the vendored skill copy is stale")
            lines.append(f"      - run: {cmd}")
    else:
        lines.append(
            "      # no drift paths configured — nothing to check")
    return "\n".join(lines) + "\n"


def render_precommit_hook(drift=None):
    """Shell hook body that fails on a stale vendored skill."""
    paths = _validate(drift)
    lines = [
        "# .git/hooks/pre-commit  (chmod +x it)",
        "#!/bin/sh",
        "set -e",
    ]
    if paths:
        for cmd in _diff_commands(paths):
            lines.append(
                "# fail if the vendored skill copy is stale")
            lines.append(cmd)
    else:
        lines.append(
            "# no drift paths configured — nothing to check")
    return "\n".join(lines) + "\n"


def render_gate(drift=None):
    """Both gate texts, labelled, ready to paste."""
    return (
        "GitHub Actions workflow:\n\n"
        + render_workflow(drift)
        + "\npre-commit hook:\n\n"
        + render_precommit_hook(drift)
    )


def check_gate(drift=None):
    """Run the gate locally: diff every guarded copy, right now.

    Printing the workflow (render_gate) only helps once it is pasted
    into CI. This is the same check, executed: each guarded copy is
    diffed against the fresh export, a missing copy counts as
    drifted (never a crash), duplicates are checked once, and the
    result says plainly whether the gate passes.
    """
    paths = []
    for path in _validate(drift):
        if path not in paths:
            paths.append(path)
    results = []
    for path in paths:
        try:
            result = diff_skill(path)
            result["error"] = None
        except (OSError, UnicodeDecodeError) as exc:
            result = {"path": path, "installed_version": None,
                      "current_version": None, "added": [],
                      "removed": [], "changed": [], "drifted": True,
                      "error": ("no such file"
                                if isinstance(exc, FileNotFoundError)
                                else "not valid UTF-8 text"
                                if isinstance(exc, UnicodeDecodeError)
                                else str(exc))}
        results.append(result)
    drifted = [r["path"] for r in results if r["drifted"]]
    return {"paths": paths, "results": results,
            "drifted": drifted, "ok": not drifted}


def gate_check_payload(result):
    """Machine-readable envelope for a check_gate() result."""
    copies = []
    for r in result["results"]:
        entry = skill_diff_payload(r) if r["error"] is None else {
            "path": r["path"], "installed_version": None,
            "current_version": None, "added": [], "removed": [],
            "changed": [], "drifted": True}
        entry["error"] = r["error"]
        copies.append(entry)
    payload = {"ok": result["ok"], "paths": result["paths"],
               "drifted": result["drifted"], "copies": copies}
    if "fixed" in result:
        payload["fixed"] = result["fixed"]
        payload["fix_errors"] = result["fix_errors"]
    if "would_fix" in result:
        payload["would_fix"] = result["would_fix"]
        payload["dry_run"] = True
    if "backups" in result:
        payload["backups"] = result["backups"]
    if "would_backup" in result:
        payload["would_backup"] = result["would_backup"]
    return payload


def format_gate_check(result):
    """Human report for a check_gate() result, one line per copy."""
    if not result["paths"]:
        return ("No drift paths configured — nothing to check.\n"
                "Gate: PASS (nothing guarded)\n")
    lines = []
    for r in result["results"]:
        if r["error"] is not None:
            kind = ("missing" if r["error"] == "no such file"
                    else "unreadable")
            lines.append(f"{kind}: {r['path']} — {r['error']}")
        elif r["drifted"]:
            installed = r["installed_version"] or "unstamped"
            sections = (len(r["added"]) + len(r["removed"])
                        + len(r["changed"]))
            lines.append(
                f"drifted: {r['path']} "
                f"(installed {installed}, current "
                f"{r['current_version']}, {sections} section(s) differ)")
        else:
            lines.append(f"in sync: {r['path']} "
                         f"({r['current_version']})")
    if result["ok"]:
        lines.append("Gate: PASS — every guarded copy is in sync.")
    else:
        lines.append(
            "Gate: FAIL — re-export with `tinyrag skill --out DIR`, "
            "then commit the refreshed copy.")
    return "\n".join(lines) + "\n"


def fix_gate(drift=None, backup=False):
    """Re-export every stale or missing guarded copy in place.

    check_gate() names the drift; this closes the loop: each drifted
    copy is overwritten with the fresh export at its exact guarded
    path (parent folders created), then the gate re-runs so the
    verdict describes the state after the fix, never before it.
    A copy that cannot be written (e.g. the path is a folder) is
    reported in fix_errors and keeps the gate failing — never a
    crash, never a silent skip. In-sync copies are not touched.
    With backup, an existing copy is first copied byte-for-byte to
    `<path>.bak`, so hand edits survive the repair; if that backup
    cannot be written the original is left alone and the failure
    lands in fix_errors. A missing copy gets no backup — there is
    nothing to keep.
    """
    before = check_gate(drift)
    fresh = render_skill()
    fixed, fix_errors, backups = [], [], []
    for path in before["drifted"]:
        try:
            parent = os.path.dirname(os.path.abspath(path))
            os.makedirs(parent, exist_ok=True)
            if backup and os.path.isfile(path):
                with open(path, "rb") as f:
                    original = f.read()
                with open(path + ".bak", "wb") as f:
                    f.write(original)
                backups.append(path + ".bak")
            with open(path, "w", encoding="utf-8") as f:
                f.write(fresh)
            fixed.append(path)
        except OSError as exc:
            fix_errors.append({"path": path, "error": str(exc)})
    after = check_gate(before["paths"])
    after["fixed"] = fixed
    after["fix_errors"] = fix_errors
    if backup:
        after["backups"] = backups
    return after


def preview_fix_gate(drift=None, backup=False):
    """What --fix would repair, without writing a byte.

    The result describes the state as it stands — a stale or missing
    copy still fails the gate — plus `would_fix`, the exact copies
    `--fix` would re-export, so the repair can be reviewed before
    anything on disk changes.
    """
    result = check_gate(drift)
    result["would_fix"] = list(result["drifted"])
    result["dry_run"] = True
    if backup:
        result["would_backup"] = [path + ".bak"
                                  for path in result["would_fix"]
                                  if os.path.isfile(path)]
    return result


def format_gate_preview(result):
    """What --fix would repair, then the verdict as it stands."""
    if not result["paths"]:
        return ("No drift paths configured — nothing to fix.\n"
                "Gate: PASS (nothing guarded)\n")
    lines = [f"would fix: {path} (re-export the fresh skill)"
             for path in result["would_fix"]]
    lines += [f"would keep backup: {path}"
              for path in result.get("would_backup", [])]
    if lines:
        lines.append("Dry run — nothing written. Re-run without "
                     "--dry-run to apply the fix.")
    return "\n".join(lines + [format_gate_check(result).rstrip()]) + "\n"


def format_gate_fix(result):
    """Human report for a fix_gate() result, one line per copy."""
    if not result["paths"]:
        return ("No drift paths configured — nothing to fix.\n"
                "Gate: PASS (nothing guarded)\n")
    errors = {e["path"]: e["error"] for e in result["fix_errors"]}
    lines = []
    for r in result["results"]:
        path = r["path"]
        if path in errors:
            lines.append(f"could not fix: {path} — {errors[path]}")
        elif path in result["fixed"]:
            lines.append(
                f"fixed: {path} (re-exported {r['current_version']})")
        elif r["drifted"]:
            lines.append(f"drifted: {path} — still stale after fix")
        else:
            lines.append(f"in sync: {path} ({r['current_version']})")
    lines += [f"backup kept: {path}"
              for path in result.get("backups", [])]
    if result["ok"]:
        lines.append("Gate: PASS — every guarded copy is in sync. "
                     "Commit the refreshed copies.")
    else:
        lines.append("Gate: FAIL — a guarded copy could not be "
                     "refreshed; fix the error above, then re-run.")
    return "\n".join(lines) + "\n"
