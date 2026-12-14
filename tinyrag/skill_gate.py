"""Print a ready-to-paste CI / pre-commit gate for the exported skill.

The drift check (`skill --diff --fail`) only guards an installed copy
if somebody wires it into automation. This module renders that wiring:
a GitHub Actions workflow and a pre-commit hook that diff the vendored
skill copy against the fresh export and fail when it goes stale.
"""

from __future__ import annotations

import shlex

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
