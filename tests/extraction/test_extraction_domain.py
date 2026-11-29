"""Unit tests of the extraction domain and application layers, on a fake parser.

The fake language ``toy`` has one statement per line:

- ``class Name`` / ``def name`` / ``const NAME`` / ``let name`` define a symbol;
  indentation by two spaces nests it in the previous class (methods);
- ``import module [as alias]`` imports a module;
- a line ``!!`` makes the fake parser fail.
"""

import logging
from dataclasses import dataclass

import pytest

from code_graph_rag.extraction.application.use_cases import (
    ExtractFile,
    ExtractFileRequest,
    LanguageExtractor,
    LanguageExtractorRegistry,
    ParseError,
    ParserPort,
    SyntaxTree,
)
from code_graph_rag.extraction.domain.model import (
    Extraction,
    ExtractionError,
    ImportSpec,
    Language,
    ParsedFile,
    SourceSpan,
    Symbol,
    SymbolKind,
)
from code_graph_rag.shared_kernel import DomainError, FilePath, SymbolId

TOY = Language("toy")
PATH = FilePath("pkg/mod.toy")
_KEYWORDS = {
    "class": SymbolKind.CLASS,
    "def": SymbolKind.FUNCTION,
    "const": SymbolKind.CONSTANT,
    "let": SymbolKind.ASSIGNMENT,
}


@dataclass(frozen=True)
class ToyLine:
    number: int
    indent: int
    words: tuple[str, ...]


class ToyTree(SyntaxTree):
    def __init__(self, source: bytes, lines: tuple[ToyLine, ...]) -> None:
        self._source = source
        self.lines = lines

    @property
    def language(self) -> Language:
        return TOY

    @property
    def source(self) -> bytes:
        return self._source


class FakeParser(ParserPort):
    def __init__(self, grammars: frozenset[Language] = frozenset({TOY})) -> None:
        self._grammars = grammars
        self.calls: list[Language] = []

    def supports(self, language: Language) -> bool:
        return language in self._grammars

    def parse(self, source: bytes, language: Language) -> SyntaxTree:
        self.calls.append(language)
        lines: list[ToyLine] = []
        for number, raw in enumerate(source.decode("utf-8").splitlines(), start=1):
            if raw.strip() == "!!":
                raise ParseError(f"syntax error at line {number}")
            if raw.strip():
                indent = len(raw) - len(raw.lstrip(" "))
                lines.append(ToyLine(number, indent, tuple(raw.split())))
        return ToyTree(source, tuple(lines))


class ToyExtractor(LanguageExtractor):
    @property
    def language(self) -> Language:
        return TOY

    @property
    def extensions(self) -> frozenset[str]:
        return frozenset({".toy", ".TOYX"})

    def extract(self, tree: SyntaxTree, path: FilePath) -> Extraction:
        assert isinstance(tree, ToyTree)
        symbols: list[Symbol] = []
        imports: list[ImportSpec] = []
        current_class: str | None = None
        for line in tree.lines:
            head, *rest = line.words
            if head == "import":
                alias = rest[2] if len(rest) == 3 and rest[1] == "as" else None
                imports.append(ImportSpec(rest[0], line.number, alias))
                continue
            kind = _KEYWORDS[head]
            name = rest[0]
            if line.indent and current_class:
                if kind is SymbolKind.FUNCTION:
                    kind = SymbolKind.METHOD
                name = f"{current_class}.{name}"
            elif kind is SymbolKind.CLASS:
                current_class = name
            else:
                current_class = None
            symbols.append(Symbol.at(path, name, kind, SourceSpan(line.number, line.number)))
        return Extraction(tuple(symbols), tuple(imports))


class OtherExtractor(LanguageExtractor):
    def __init__(self, name: str, extensions: frozenset[str]) -> None:
        self._language = Language(name)
        self._extensions = extensions

    @property
    def language(self) -> Language:
        return self._language

    @property
    def extensions(self) -> frozenset[str]:
        return self._extensions

    def extract(self, tree: SyntaxTree, path: FilePath) -> Extraction:
        return Extraction()


TOY_SOURCE = b"""import os.path as osp
import ./util
const VERSION
class Repo
  def load
  let cache
def main
"""


@pytest.fixture
def parser() -> FakeParser:
    return FakeParser()


@pytest.fixture
def use_case(parser: FakeParser) -> ExtractFile:
    return ExtractFile(parser, LanguageExtractorRegistry([ToyExtractor()]))


# --- domain: value objects and entities -------------------------------------------------


@pytest.mark.parametrize("name", ["python", "typescript", "c++", "objective-c", "php"])
def test_language_accepts_lowercase_names(name: str) -> None:
    assert str(Language(name)) == name


@pytest.mark.parametrize("name", ["", "Python", "1c", "type script", "-x"])
def test_language_rejects_other_shapes(name: str) -> None:
    with pytest.raises(ExtractionError):
        Language(name)


def test_extraction_error_is_a_domain_error() -> None:
    assert issubclass(ExtractionError, DomainError)
    assert issubclass(ParseError, ExtractionError)


def test_symbol_kinds_match_the_decision() -> None:
    assert {k.value for k in SymbolKind} == {
        "class",
        "function",
        "method",
        "constant",
        "assignment",
    }


@pytest.mark.parametrize(("start", "end"), [(0, 1), (3, 2), (-1, -1)])
def test_span_rejects_invalid_ranges(start: int, end: int) -> None:
    with pytest.raises(ExtractionError):
        SourceSpan(start, end)


def test_span_contains() -> None:
    outer = SourceSpan(1, 10)
    assert outer.contains(SourceSpan(2, 3))
    assert outer.contains(outer)
    assert not outer.contains(SourceSpan(9, 11))


def test_symbol_id_uses_path_hash_qualified_name() -> None:
    method = Symbol.at(PATH, "Repo.load", SymbolKind.METHOD, SourceSpan(4, 6))
    assert str(method.id) == "pkg/mod.toy#Repo.load"
    assert method.id == SymbolId.parse("pkg/mod.toy#Repo.load")
    assert method.name == "load"
    assert method.qualified_name == "Repo.load"
    assert method.parent_name == "Repo"
    assert method.file_path == PATH


def test_module_level_symbol_has_no_parent() -> None:
    func = Symbol.at(PATH, "main", SymbolKind.FUNCTION, SourceSpan(1, 1))
    assert func.parent_name is None
    assert func.name == "main"


def test_symbol_rejects_invalid_qualified_name() -> None:
    with pytest.raises(DomainError):
        Symbol.at(PATH, "Repo..load", SymbolKind.METHOD, SourceSpan(1, 1))


def test_import_spec_keeps_raw_module() -> None:
    spec = ImportSpec("App\\Models\\User", 3, "User")
    assert spec.module == "App\\Models\\User"
    assert spec.alias == "User"
    assert ImportSpec("./util", 1).alias is None


@pytest.mark.parametrize(
    ("module", "line", "alias"),
    [("", 1, None), (" os", 1, None), ("os", 0, None), ("os", 1, "a b"), ("os", 1, "")],
)
def test_import_spec_rejects_invalid_values(module: str, line: int, alias: str | None) -> None:
    with pytest.raises(ExtractionError):
        ImportSpec(module, line, alias)


def test_parsed_file_rejects_symbols_from_another_file() -> None:
    other = Symbol.at(FilePath("other.toy"), "x", SymbolKind.ASSIGNMENT, SourceSpan(1, 1))
    with pytest.raises(ExtractionError, match="do not belong"):
        ParsedFile(PATH, TOY, symbols=(other,))


def test_parsed_file_rejects_duplicate_symbol_ids() -> None:
    a = Symbol.at(PATH, "x", SymbolKind.ASSIGNMENT, SourceSpan(1, 1))
    b = Symbol.at(PATH, "x", SymbolKind.ASSIGNMENT, SourceSpan(2, 2))
    with pytest.raises(ExtractionError, match="duplicate"):
        ParsedFile(PATH, TOY, symbols=(a, b))


def test_parsed_file_without_language_cannot_carry_content() -> None:
    with pytest.raises(ExtractionError):
        ParsedFile(PATH, None, imports=(ImportSpec("os", 1),))


def test_path_only_parsed_file() -> None:
    parsed = ParsedFile.path_only(PATH, "unsupported")
    assert parsed.language is None
    assert parsed.symbols == ()
    assert parsed.imports == ()
    assert parsed.warnings == ("unsupported",)
    assert not parsed.is_extracted


# --- registry ---------------------------------------------------------------------------


def test_registry_resolves_language_by_extension_case_insensitively() -> None:
    registry = LanguageExtractorRegistry([ToyExtractor()])
    assert registry.language_for(FilePath("a/b.toy")) == TOY
    assert registry.language_for(FilePath("a/B.TOY")) == TOY
    assert registry.language_for(FilePath("a/b.toyx")) == TOY
    assert registry.language_for(FilePath("a/b.py")) is None
    assert registry.language_for(FilePath("Makefile")) is None
    assert registry.languages == frozenset({TOY})


def test_registry_is_open_for_new_languages() -> None:
    registry = LanguageExtractorRegistry([ToyExtractor()])
    python = OtherExtractor("python", frozenset({".py", ".pyi"}))
    registry.register(python)
    assert registry.language_for(FilePath("x.pyi")) == Language("python")
    assert registry.extractor_for(Language("python")) is python
    assert registry.languages == frozenset({TOY, Language("python")})


def test_registry_rejects_second_extractor_for_a_language() -> None:
    registry = LanguageExtractorRegistry([ToyExtractor()])
    with pytest.raises(ExtractionError, match="already has an extractor"):
        registry.register(OtherExtractor("toy", frozenset({".t2"})))


def test_registry_rejects_extension_owned_by_another_language() -> None:
    registry = LanguageExtractorRegistry([ToyExtractor()])
    with pytest.raises(ExtractionError, match="already registered"):
        registry.register(OtherExtractor("python", frozenset({".py", ".toy"})))
    assert registry.language_for(FilePath("x.py")) is None, "failed registration left state"


@pytest.mark.parametrize("extensions", [frozenset(), frozenset({"py"}), frozenset({"."})])
def test_registry_rejects_invalid_extensions(extensions: frozenset[str]) -> None:
    with pytest.raises(ExtractionError):
        LanguageExtractorRegistry([OtherExtractor("python", extensions)])


# --- ExtractFile use case ---------------------------------------------------------------


def test_extract_file_returns_typed_symbols_and_imports(use_case: ExtractFile) -> None:
    parsed = use_case.execute(ExtractFileRequest(PATH, TOY_SOURCE))

    assert parsed.path == PATH
    assert parsed.language == TOY
    assert parsed.warnings == ()
    assert parsed.is_extracted
    assert [(str(s.id), s.kind, s.span.start_line) for s in parsed.symbols] == [
        ("pkg/mod.toy#VERSION", SymbolKind.CONSTANT, 3),
        ("pkg/mod.toy#Repo", SymbolKind.CLASS, 4),
        ("pkg/mod.toy#Repo.load", SymbolKind.METHOD, 5),
        ("pkg/mod.toy#Repo.cache", SymbolKind.ASSIGNMENT, 6),
        ("pkg/mod.toy#main", SymbolKind.FUNCTION, 7),
    ]
    assert parsed.imports == (ImportSpec("os.path", 1, "osp"), ImportSpec("./util", 2))
    load = parsed.symbol("Repo.load")
    assert load is not None
    assert load.parent_name == "Repo"
    assert parsed.symbol("missing") is None


def test_extract_file_unknown_language_keeps_path_and_warns(
    use_case: ExtractFile, parser: FakeParser, caplog: pytest.LogCaptureFixture
) -> None:
    path = FilePath("scripts/run.rb")
    with caplog.at_level(logging.WARNING):
        parsed = use_case.execute(ExtractFileRequest(path, b"puts 1"))

    assert parsed == ParsedFile.path_only(path, parsed.warnings[0])
    assert "no extractor registered" in parsed.warnings[0]
    assert parser.calls == [], "parser must not run for an unregistered language"
    assert any("scripts/run.rb" in r.getMessage() for r in caplog.records)


def test_extract_file_file_without_extension_keeps_path(use_case: ExtractFile) -> None:
    parsed = use_case.execute(ExtractFileRequest(FilePath("Dockerfile"), b"FROM x"))
    assert parsed.language is None
    assert len(parsed.warnings) == 1


def test_extract_file_language_without_grammar_keeps_path() -> None:
    parser = FakeParser(grammars=frozenset())
    use_case = ExtractFile(parser, LanguageExtractorRegistry([ToyExtractor()]))
    parsed = use_case.execute(ExtractFileRequest(PATH, TOY_SOURCE))
    assert parsed.language is None
    assert "no grammar" in parsed.warnings[0]
    assert parser.calls == []


def test_extract_file_parse_error_keeps_path_and_language(
    use_case: ExtractFile, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        parsed = use_case.execute(ExtractFileRequest(PATH, b"class A\n!!\n"))

    assert parsed.language == TOY
    assert parsed.symbols == ()
    assert parsed.imports == ()
    assert "syntax error at line 2" in parsed.warnings[0]
    assert not parsed.is_extracted
    assert caplog.records


def test_extract_file_empty_source(use_case: ExtractFile) -> None:
    parsed = use_case.execute(ExtractFileRequest(PATH, b""))
    assert parsed == ParsedFile(PATH, TOY)
    assert parsed.is_extracted


def test_extract_file_is_deterministic(use_case: ExtractFile) -> None:
    request = ExtractFileRequest(PATH, TOY_SOURCE)
    assert use_case.execute(request) == use_case.execute(request)


def test_extractor_returning_foreign_symbols_is_rejected(parser: FakeParser) -> None:
    class Leaky(ToyExtractor):
        def extract(self, tree: SyntaxTree, path: FilePath) -> Extraction:
            return super().extract(tree, FilePath("elsewhere.toy"))

    use_case = ExtractFile(parser, LanguageExtractorRegistry([Leaky()]))
    with pytest.raises(ExtractionError, match="do not belong"):
        use_case.execute(ExtractFileRequest(PATH, b"def f\n"))
