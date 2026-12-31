"""File validation and text extraction for PDF and plain-text uploads.

All input is untrusted. Uploads are parsed from in-memory bytes and never
written to disk. Only text is read from PDFs: links, attachments, forms, and
embedded scripts are ignored. Extracted text is returned as inert data.
"""

import re
import threading
import unicodedata
from dataclasses import dataclass
from pathlib import PurePosixPath

import pymupdf

from app.documents.exceptions import (
    CorruptedDocumentError,
    DocumentTooLargeError,
    EmptyDocumentError,
    EncryptedDocumentError,
    UnsupportedFileTypeError,
)
from app.documents.schemas import DocumentType

_PDF_MAGIC = b"%PDF-"
_MAX_FILENAME_LENGTH = 255

_EXTENSIONS: dict[str, DocumentType] = {
    ".pdf": DocumentType.PDF,
    ".txt": DocumentType.TEXT,
}

# Clients often omit the type or send a generic one; content checks still apply.
_GENERIC_CONTENT_TYPES = frozenset({"", "application/octet-stream"})
_CONTENT_TYPES: dict[DocumentType, frozenset[str]] = {
    DocumentType.PDF: frozenset({"application/pdf", "application/x-pdf"}),
    DocumentType.TEXT: frozenset({"text/plain"}),
}

# Control characters (except tab and newline) and lone surrogates.
_UNSAFE_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\ud800-\udfff]")

# MuPDF does not support concurrent use from multiple threads, and its parser
# diagnostics may echo fragments of the uploaded file.
_PDF_LOCK = threading.Lock()
pymupdf.TOOLS.mupdf_display_errors(False)
pymupdf.TOOLS.mupdf_display_warnings(False)


@dataclass(frozen=True)
class ExtractedPage:
    """Text from one PDF page, or from a whole plain-text file."""

    page_number: int | None
    text: str


@dataclass(frozen=True)
class ExtractedDocument:
    """Result of text extraction. Blank pages are omitted from ``pages``."""

    pages: tuple[ExtractedPage, ...]
    page_count: int | None


def sanitize_filename(filename: str | None) -> str:
    """Reduce a client-supplied filename to a safe display name.

    Directory components (POSIX or Windows) and control/format characters are
    removed. The result is metadata only and is never used as a path.
    """
    name = (filename or "").replace("\\", "/").rsplit("/", 1)[-1]
    name = "".join(
        ch for ch in name if not unicodedata.category(ch).startswith("C")
    ).strip()
    if len(name) > _MAX_FILENAME_LENGTH:
        suffix = PurePosixPath(name).suffix[:16]
        name = name[: _MAX_FILENAME_LENGTH - len(suffix)] + suffix
    return name


def detect_document_type(filename: str, content_type: str | None) -> DocumentType:
    """Determine the document type from its extension and declared MIME type.

    Raises:
        UnsupportedFileTypeError: If the extension is unsupported or the
            declared content type contradicts it.
    """
    document_type = _EXTENSIONS.get(PurePosixPath(filename).suffix.lower())
    if document_type is None:
        raise UnsupportedFileTypeError(
            "Unsupported file type. Upload a .pdf or .txt file."
        )
    declared = (content_type or "").split(";", 1)[0].strip().lower()
    if declared not in _GENERIC_CONTENT_TYPES | _CONTENT_TYPES[document_type]:
        raise UnsupportedFileTypeError(
            "The declared content type does not match the file extension."
        )
    return document_type


def _clean_text(text: str) -> str:
    """Normalize newlines and drop control characters."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return _UNSAFE_CHARS.sub("", text).strip()


def extract_text(content: bytes, max_chars: int) -> ExtractedDocument:
    """Decode a UTF-8 plain-text upload."""
    if content.startswith(_PDF_MAGIC) or b"\x00" in content:
        raise CorruptedDocumentError("The file is not valid plain text.")
    try:
        decoded = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise CorruptedDocumentError(
            "The text file is not valid UTF-8."
        ) from None
    text = _clean_text(decoded)
    if not text:
        raise EmptyDocumentError("The document contains no text.")
    if len(text) > max_chars:
        raise DocumentTooLargeError("The document contains too much text.")
    return ExtractedDocument(
        pages=(ExtractedPage(page_number=None, text=text),), page_count=None
    )


def extract_pdf(content: bytes, max_pages: int, max_chars: int) -> ExtractedDocument:
    """Extract per-page text from a PDF held in memory."""
    if not content.startswith(_PDF_MAGIC):
        raise CorruptedDocumentError("The file is not a valid PDF.")

    pages: list[ExtractedPage] = []
    total_chars = 0
    with _PDF_LOCK:
        try:
            with pymupdf.open(stream=content, filetype="pdf") as pdf:
                if not pdf.is_pdf:
                    raise CorruptedDocumentError("The file is not a valid PDF.")
                if pdf.needs_pass:
                    raise EncryptedDocumentError(
                        "Password-protected PDFs are not supported."
                    )
                # MuPDF silently repairs truncated files and may drop pages.
                if pdf.is_repaired and b"%%EOF" not in content[-1024:]:
                    raise CorruptedDocumentError(
                        "The PDF is corrupted or truncated."
                    )
                page_count = pdf.page_count
                if page_count > max_pages:
                    raise DocumentTooLargeError(
                        f"The PDF exceeds the limit of {max_pages} pages."
                    )
                for index in range(page_count):
                    text = _clean_text(pdf[index].get_text("text"))
                    if not text:
                        continue
                    total_chars += len(text)
                    if total_chars > max_chars:
                        raise DocumentTooLargeError(
                            "The document contains too much text."
                        )
                    pages.append(ExtractedPage(page_number=index + 1, text=text))
                repaired = bool(pdf.is_repaired)
        except (CorruptedDocumentError, EncryptedDocumentError, DocumentTooLargeError):
            raise
        except Exception:  # noqa: BLE001 - any parser failure means bad input
            raise CorruptedDocumentError(
                "The PDF is corrupted or could not be read."
            ) from None

    if not pages:
        if repaired:
            raise CorruptedDocumentError("The PDF is corrupted or truncated.")
        raise EmptyDocumentError(
            "The PDF contains no extractable text. Scanned PDFs are not supported."
        )
    return ExtractedDocument(pages=tuple(pages), page_count=page_count)
