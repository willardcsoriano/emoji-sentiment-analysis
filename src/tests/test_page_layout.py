"""Settled layout choices for the main page (#15).

The page is one narrow column: a single max-w-3xl container, with the R&D
pipeline and the sidebar stacked rather than side by side. These tests render
the real template and check the markup, so a later change cannot quietly
widen the page or bring the two-column split back.
"""

import re
from pathlib import Path

import pytest
from jinja2 import Environment, FileSystemLoader

TEMPLATES = Path(__file__).resolve().parents[2] / "templates"


@pytest.fixture(scope="module")
def page() -> str:
    env = Environment(loader=FileSystemLoader(TEMPLATES))
    # Mirrors the filter app.py registers on its Jinja2 environment.
    env.filters["uppercase"] = lambda s: str(s).upper()
    return env.get_template("index.html").render()


@pytest.fixture(scope="module")
def sources() -> dict[str, str]:
    """Every template's source, partials included: HTMX swaps some in at runtime,
    so the rendered index page alone does not contain them."""
    files = {str(p.relative_to(TEMPLATES)): p.read_text() for p in TEMPLATES.rglob("*.html")}
    assert files, f"no templates found under {TEMPLATES}"
    return files


def _class_of(html: str, pattern: str, what: str) -> str:
    matches = re.findall(pattern, html)
    if len(matches) != 1:
        pytest.fail(f"expected exactly one {what}, found {len(matches)}")
    return matches[0]


def test_page_container_is_the_narrow_column(page):
    classes = _class_of(page, r'<!-- Page container -->\s*<div class="([^"]*)"', "page container")
    assert "max-w-3xl" in classes.split()
    assert "mx-auto" in classes.split()


COLUMN_PX = 768  # max-w-3xl is 48rem


def _arbitrary_px(value: str) -> float:
    number = re.fullmatch(r"(\d+(?:\.\d+)?)(px|rem)", value)
    if not number:
        pytest.fail(f"cannot size arbitrary width {value!r}; extend this test")
    return float(number[1]) * (16 if number[2] == "rem" else 1)


def test_no_container_wider_than_the_column(sources):
    for name, text in sources.items():
        wider = re.findall(r"\bmax-w-(?:4xl|5xl|6xl|7xl|screen-\w+)\b", text)
        assert not wider, f"{name}: containers wider than the column: {sorted(set(wider))}"
        for cls, value in re.findall(r"\b((?:max-)?w-\[([^\]]+)\])", text):
            assert _arbitrary_px(value) <= COLUMN_PX, f"{name}: {cls} is wider than the column"


def test_no_multi_column_page_layout(sources):
    """No template lays sections out as spans of a multi-column grid."""
    for name, text in sources.items():
        spans = re.findall(r"\b(?:\w+:)?col-span-\d+\b", text)
        assert not spans, f"{name}: column spans from a multi-column layout: {sorted(set(spans))}"


def test_pipeline_and_sidebar_stack(page):
    main = _class_of(page, r'<main class="([^"]*)"', "<main>").split()
    # Any breakpoint variant of grid/flex/columns would put the two side by side.
    side_by_side = [
        c
        for c in main
        if re.fullmatch(r"(?:\w+:)?(?:grid|grid-cols-\S+|flex|flex-row|columns-\S+)", c)
    ]
    assert not side_by_side, f"<main> lays its children out side by side: {side_by_side}"

    pipeline = _class_of(page, r'aria-labelledby="rnd-heading"\s*class="([^"]*)"', "pipeline")
    sidebar = _class_of(page, r'<aside\s*class="([^"]*)"', "sidebar <aside>")
    for name, classes in (("pipeline", pipeline), ("sidebar", sidebar)):
        assert "col-span" not in classes, f"{name} still has a column span: {classes}"
    assert "sticky" not in sidebar
