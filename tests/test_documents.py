import sys
import hashlib
from types import ModuleType, SimpleNamespace

import pytest

from mara_ai.core.config import Settings
from mara_ai.core.documents import (
    DocumentProcessor,
    DocumentTooLargeError,
    PdfSupportUnavailableError,
)


def make_processor(tmp_path, max_upload_mb=1):
    settings = Settings(
        _env_file=None,
        upload_dir=tmp_path / "uploads",
        max_upload_mb=max_upload_mb,
    )
    return DocumentProcessor(settings)


def test_process_text_file_extracts_and_saves_content(tmp_path):
    document = make_processor(tmp_path).process(
        "notes.md",
        b"\xef\xbb\xbf# MARA notes\nA useful document.",
    )

    assert document.filename == "notes.md"
    assert document.text == "# MARA notes\nA useful document."
    assert document.saved_path.suffix == ".md"
    assert document.saved_path.read_bytes().startswith(b"\xef\xbb\xbf")
    assert document.sha256 == hashlib.sha256(
        b"\xef\xbb\xbf# MARA notes\nA useful document."
    ).hexdigest()


def test_process_rejects_files_over_configured_limit(tmp_path):
    processor = make_processor(tmp_path, max_upload_mb=1)

    with pytest.raises(DocumentTooLargeError, match="1 MB"):
        processor.process("large.txt", b"a" * (1024 * 1024 + 1))


def test_process_extracts_pdf_text(tmp_path, monkeypatch):
    class FakePdfReader:
        def __init__(self, _file):
            self.pages = [
                SimpleNamespace(extract_text=lambda: "First page"),
                SimpleNamespace(extract_text=lambda: "Second page"),
            ]

    pypdf_module = ModuleType("pypdf")
    pypdf_module.PdfReader = FakePdfReader
    errors_module = ModuleType("pypdf.errors")
    errors_module.PdfReadError = type("PdfReadError", (Exception,), {})
    monkeypatch.setitem(sys.modules, "pypdf", pypdf_module)
    monkeypatch.setitem(sys.modules, "pypdf.errors", errors_module)

    document = make_processor(tmp_path).process("report.pdf", b"%PDF-mock")

    assert document.text == "First page\n\f\nSecond page"
    assert document.saved_path.suffix == ".pdf"


def test_process_explains_when_pdf_support_is_unavailable(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "pypdf", None)
    monkeypatch.setitem(sys.modules, "pypdf.errors", None)

    with pytest.raises(PdfSupportUnavailableError, match="Install the pypdf package"):
        make_processor(tmp_path).process("report.pdf", b"%PDF-mock")
