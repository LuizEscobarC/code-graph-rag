"""Extraction context: parse a source file into symbols and imports.

Each language is a pluggable ``LanguageExtractor`` registered in a
``LanguageExtractorRegistry``. A file whose language is not registered yields a
path-only ``ParsedFile`` with a warning, never an error.
"""
