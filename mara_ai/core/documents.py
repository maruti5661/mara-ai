import hashlib
import io
import uuid
from dataclasses import dataclass
from pathlib import Path

from mara_ai.core.config import Settings, get_settings


class DocumentError(Exception):
    """Base error for document validation and extraction failures."""


class UnsupportedDocumentError(DocumentError):
    """The uploaded document type is not supported."""


class DocumentTooLargeError(DocumentError):
    """The uploaded document exceeds the configured size limit."""


class PdfSupportUnavailableError(DocumentError):
    """PDF extraction requires the optional pypdf dependency."""


class DocumentExtractionError(DocumentError):
    """Document text could not be extracted."""


@dataclass(frozen=True)
class ProcessedDocument:
    filename: str
    saved_path: Path
    text: str
    size_bytes: int
    sha256: str


class DocumentProcessor:
    SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    def process(self, filename: str, content: bytes) -> ProcessedDocument:
        safe_filename = filename.replace("\\", "/").rsplit("/", 1)[-1]
        if not safe_filename:
            raise DocumentExtractionError("Uploaded file must have a filename.")
        extension = Path(safe_filename).suffix.lower()
        if extension not in self.SUPPORTED_EXTENSIONS:
            raise UnsupportedDocumentError(
                "Unsupported file type. Upload a .txt, .md, or .pdf file."
            )

        max_bytes = self._settings.max_upload_mb * 1024 * 1024
        if len(content) > max_bytes:
            raise DocumentTooLargeError(
                f"File exceeds the {self._settings.max_upload_mb} MB upload limit."
            )
        if extension == ".pdf":
            text = self._extract_pdf(content)
        else:
            try:
                text = content.decode("utf-8-sig")
            except UnicodeDecodeError as exc:
                raise DocumentExtractionError(
                    "Text files must use UTF-8 encoding."
                ) from exc

        if not text.strip():
            raise DocumentExtractionError("No readable text was found in the file.")

        upload_dir = self._settings.upload_dir
        upload_dir.mkdir(parents=True, exist_ok=True)
        saved_path = upload_dir / f"{uuid.uuid4().hex}{extension}"
        saved_path.write_bytes(content)
        return ProcessedDocument(
            filename=safe_filename,
            saved_path=saved_path,
            text=text,
            size_bytes=len(content),
            sha256=hashlib.sha256(content).hexdigest(),
        )

    @staticmethod
    def _extract_pdf(content: bytes) -> str:
        try:
            from pypdf import PdfReader
            from pypdf.errors import PdfReadError
        except ImportError as exc:
            raise PdfSupportUnavailableError(
                "PDF support is unavailable. Install the pypdf package to upload PDFs."
            ) from exc

        try:
            reader = PdfReader(io.BytesIO(content))
            return "\n\f\n".join(page.extract_text() or "" for page in reader.pages)
        except (PdfReadError, OSError, ValueError) as exc:
            raise DocumentExtractionError("Could not read the uploaded PDF.") from exc
