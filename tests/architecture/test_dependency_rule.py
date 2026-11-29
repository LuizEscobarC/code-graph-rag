"""Dependency rule: a domain layer never imports outer layers.

The test walks every ``src/code_graph_rag/<context>/domain`` package with the stdlib
``ast`` module, so new contexts are covered without extra configuration. The shared
kernel is held to the same rule.
"""

import ast
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest

PACKAGE = "code_graph_rag"
PACKAGE_ROOT = Path(__file__).resolve().parents[2] / "src" / PACKAGE
OUTER_LAYERS = frozenset({"infrastructure", "interface", "application", "composition"})


@dataclass(frozen=True)
class Violation:
    module: str
    line: int
    target: str

    def __str__(self) -> str:
        return f"{self.module}:{self.line} imports {self.target}"


def module_name(path: Path) -> str:
    relative = path.relative_to(PACKAGE_ROOT.parent).with_suffix("")
    parts = list(relative.parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _resolve_relative(module: str, is_package: bool, level: int, target: str | None) -> str:
    base = module.split(".")
    if not is_package:
        base = base[:-1]
    if level > 1:
        base = base[: len(base) - (level - 1)]
    return ".".join([*base, target] if target else base)


def imported_modules(source: str, module: str, *, is_package: bool) -> Iterator[tuple[int, str]]:
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom):
            target = node.module
            if node.level:
                target = _resolve_relative(module, is_package, node.level, node.module)
            assert target is not None
            yield node.lineno, target
            for alias in node.names:
                yield node.lineno, f"{target}.{alias.name}"


def violations_in(source: str, module: str, *, is_package: bool) -> list[Violation]:
    found: list[Violation] = []
    for line, target in imported_modules(source, module, is_package=is_package):
        parts = target.split(".")
        if parts[0] == PACKAGE and OUTER_LAYERS.intersection(parts[1:]):
            found.append(Violation(module, line, target))
    return found


def guarded_files() -> list[Path]:
    domains = [p for p in PACKAGE_ROOT.glob("*/domain") if p.is_dir()]
    kernel = PACKAGE_ROOT / "shared_kernel"
    return sorted(f for root in [*domains, kernel] for f in root.rglob("*.py"))


def test_guarded_files_are_found() -> None:
    files = guarded_files()
    assert any("context_template/domain" in f.as_posix() for f in files)
    assert any("shared_kernel/ids.py" in f.as_posix() for f in files)


@pytest.mark.parametrize("path", guarded_files(), ids=lambda p: module_name(p))
def test_domain_does_not_import_outer_layers(path: Path) -> None:
    found = violations_in(
        path.read_text(encoding="utf-8"),
        module_name(path),
        is_package=path.name == "__init__.py",
    )
    assert not found, "dependency rule broken:\n" + "\n".join(map(str, found))


@pytest.mark.parametrize(
    "source",
    [
        "import code_graph_rag.search.infrastructure.pg",
        "from code_graph_rag.search.infrastructure import pg",
        "from code_graph_rag.search import infrastructure",
        "from ..infrastructure import pg",
        "from ..infrastructure.pg import Store",
        "from ... import composition",
        "def f():\n    from code_graph_rag.search.application import UseCase",
    ],
)
def test_checker_flags_violations(source: str) -> None:
    found = violations_in(source, "code_graph_rag.search.domain.model", is_package=False)
    assert found


@pytest.mark.parametrize(
    "source",
    [
        "import ast",
        "from code_graph_rag.shared_kernel import ProjectId",
        "from .entities import Chunk",
        "from . import entities",
        "from code_graph_rag.search.domain.ports import Index",
    ],
)
def test_checker_allows_inner_imports(source: str) -> None:
    assert violations_in(source, "code_graph_rag.search.domain.model", is_package=False) == []
