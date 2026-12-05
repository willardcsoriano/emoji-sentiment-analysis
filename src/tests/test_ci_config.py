"""CI configuration that must stay in step with the rest of the repo.

The shared lint review takes its ruff version as a literal input, while
`make lint` installs ruff from requirements.txt. These tests turn a silent
drift between the two copies into a failing test.
"""

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
SHARED_REPO = "willardcsoriano/.github"


def _single_match(pattern: str, text: str, what: str) -> str:
    """Return the one capture of `pattern` in `text`; refuse zero or several."""
    matches = re.findall(pattern, text, flags=re.MULTILINE)
    if len(matches) != 1:
        pytest.fail(f"expected exactly one {what}, found {len(matches)}: {matches}")
    return matches[0]


def test_lint_review_ruff_version_matches_requirements():
    workflow = (WORKFLOWS / "lint-pr-review.yml").read_text()
    requirements = (REPO_ROOT / "requirements.txt").read_text()

    ci_version = _single_match(
        r"^\s*ruff-version:\s*[\"']?([^\"'\s#]+)", workflow, "ruff-version input"
    )
    pinned = _single_match(r"^ruff==(\S+)\s*$", requirements, "ruff pin in requirements.txt")

    assert ci_version == pinned, (
        f"lint-pr-review.yml lints with ruff {ci_version} but requirements.txt pins "
        f"ruff {pinned}; update the workflow's ruff-version input"
    )


def test_shared_workflow_callers_pin_one_release():
    """Every caller of the shared workflows pins the same exact release tag."""
    pins = []  # (file, ref) for every call, so two calls in one file are both checked
    for path in sorted([*WORKFLOWS.glob("*.yml"), *WORKFLOWS.glob("*.yaml")]):
        pattern = rf"uses:\s*[\"']?{re.escape(SHARED_REPO)}/[^@\s\"']+@([^\s\"'#]+)"
        pins += [(path.name, ref) for ref in re.findall(pattern, path.read_text())]

    assert pins, f"no workflow calls a shared workflow from {SHARED_REPO}"
    for name, ref in pins:
        assert re.fullmatch(r"v\d+\.\d+\.\d+", ref), (
            f"{name} pins {ref!r}, not an exact vX.Y.Z tag"
        )
    assert len({ref for _, ref in pins}) == 1, f"callers pin different releases: {pins}"
