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


def _class_of(html: str, pattern: str, what: str) -> str:
    matches = re.findall(pattern, html)
    if len(matches) != 1:
        pytest.fail(f"expected exactly one {what}, found {len(matches)}")
    return matches[0]


def test_page_container_is_the_narrow_column(page):
    classes = _class_of(page, r'<!-- Page container -->\s*<div class="([^"]*)"', "page container")
    assert "max-w-3xl" in classes.split()
    assert "mx-auto" in classes.split()


def test_no_container_wider_than_the_column(page):
    wider = re.findall(r"\bmax-w-(?:4xl|5xl|6xl|7xl|screen-\w+)\b", page)
    assert not wider, f"containers wider than the column: {sorted(set(wider))}"


def test_pipeline_and_sidebar_stack(page):
    main = _class_of(page, r'<main class="([^"]*)"', "<main>")
    assert "grid" not in main.split() and not any(c.endswith("grid-cols-12") for c in main.split())

    pipeline = _class_of(page, r'aria-labelledby="rnd-heading"\s*class="([^"]*)"', "pipeline")
    sidebar = _class_of(page, r'<aside\s*class="([^"]*)"', "sidebar <aside>")
    for name, classes in (("pipeline", pipeline), ("sidebar", sidebar)):
        assert "col-span" not in classes, f"{name} still has a column span: {classes}"
    assert "sticky" not in sidebar
