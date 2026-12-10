"""No tier imports another: training and interp share common/ and schemas/.

training changes a model; interp evaluates and inspects what was captured
from it. What one needs of the other crosses in files whose format a schema
describes (the organism work directory, the export manifest), never as an
import. An import across the boundary puts one tier's dependencies into the
other's image and makes a change in one a change in both, which is how the
interp image came to carry omegaconf for recipes it never declared.

Every absolute import is read from the source, at any nesting depth: a
deferred import still runs when its command does.
"""

from __future__ import annotations

import ast
import pathlib

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]

# tier -> the first-party packages it must not import
FORBIDDEN = {
    "interp": {"training"},
    "training": {"interp"},
    "common": {"training", "interp"},
}


def imported_roots(path: pathlib.Path) -> set[str]:
    roots = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            roots.add(node.module.split(".")[0])
    return roots


def offenders(tier: str) -> list[str]:
    found = []
    for path in sorted((REPO_ROOT / tier).rglob("*.py")):
        crossed = imported_roots(path) & FORBIDDEN[tier]
        if crossed:
            found.append(f"{path.relative_to(REPO_ROOT)}: {', '.join(sorted(crossed))}")
    return found


@pytest.mark.parametrize("tier", sorted(FORBIDDEN))
def test_tier_imports_no_other_tier(tier):
    found = offenders(tier)
    assert not found, (
        f"{tier}/ imports another tier:\n  "
        + "\n  ".join(found)
        + "\n\nMove what both need into common/, or pass it as a file with a "
        "schema under schemas/."
    )


def test_the_walk_reads_deferred_and_dotted_imports(tmp_path):
    # Not vacuous: an import inside a function, and a dotted from-import,
    # are both the forms the tiers used to reach each other.
    source = tmp_path / "m.py"
    source.write_text(
        "def f():\n"
        "    from training.recipes.loader import load_recipe\n"
        "    import interp.manifest\n"
    )
    assert imported_roots(source) == {"training", "interp"}
