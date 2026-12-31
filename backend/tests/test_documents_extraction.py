"""Tests for file validation and text extraction."""

import pytest

from app.documents.exceptions import (
    CorruptedDocumentError,
    DocumentTooLargeError,
    EmptyDocumentError,
    EncryptedDocumentError,
    UnsupportedFileTypeError,
)
from app.documents.extractors import (
    detect_document_type,
    extract_pdf,
    extract_text,
    sanitize_filename,
)
from app.documents.schemas import DocumentType
from tests.conftest import make_pdf

MAX_CHARS = 10_000


def test_extract_text_normalizes_content() -> None:
    raw = "﻿Hello\r\nworld\x07 café".encode("utf-8")
    result = extract_text(raw, MAX_CHARS)
    assert result.page_count is None
    assert len(result.pages) == 1
    assert result.pages[0].page_number is None
    assert result.pages[0].text == "Hello\nworld café"


def test_extract_pdf_keeps_page_numbers_across_blank_pages() -> None:
    result = extract_pdf(make_pdf("First page", "", "Third page"), 10, MAX_CHARS)
    assert result.page_count == 3
    assert [(p.page_number, p.text) for p in result.pages] == [
        (1, "First page"),
        (3, "Third page"),
    ]


@pytest.mark.parametrize(
    ("name", "mime", "expected"),
    [
        ("a.pdf", "application/pdf", DocumentType.PDF),
        ("A.PDF", None, DocumentType.PDF),
        ("a.txt", "text/plain; charset=utf-8", DocumentType.TEXT),
        ("a.txt", "application/octet-stream", DocumentType.TEXT),
    ],
)
def test_detect_supported_types(
    name: str, mime: str | None, expected: DocumentType
) -> None:
    assert detect_document_type(name, mime) is expected


@pytest.mark.parametrize(
    ("name", "mime"),
    [
        ("a.docx", None),
        ("a.exe", "application/pdf"),
        ("noextension", "text/plain"),
        ("", None),
        ("a.pdf", "text/html"),
        ("a.txt", "application/pdf"),
    ],
)
def test_detect_rejects_unsupported_types(name: str, mime: str | None) -> None:
    with pytest.raises(UnsupportedFileTypeError):
        detect_document_type(name, mime)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("../../etc/passwd.txt", "passwd.txt"),
        ("C:\\Users\\me\\notes.txt", "notes.txt"),
        ("re\x00po\u202ert.pdf", "report.pdf"),
        (None, ""),
    ],
)
def test_sanitize_filename(raw: str | None, expected: str) -> None:
    assert sanitize_filename(raw) == expected


def test_long_filename_is_truncated_keeping_extension() -> None:
    name = sanitize_filename("a" * 500 + ".pdf")
    assert len(name) == 255
    assert name.endswith(".pdf")


def test_empty_inputs_are_rejected() -> None:
    with pytest.raises(EmptyDocumentError):
        extract_text(b"  \n\t ", MAX_CHARS)
    with pytest.raises(EmptyDocumentError):
        extract_pdf(make_pdf(""), 10, MAX_CHARS)


@pytest.mark.parametrize("raw", [b"\xff\xfe\xfa", b"abc\x00def", b"%PDF-1.7 text"])
def test_invalid_text_is_rejected(raw: bytes) -> None:
    with pytest.raises(CorruptedDocumentError):
        extract_text(raw, MAX_CHARS)


@pytest.mark.parametrize(
    "raw",
    [b"not a pdf", b"<html><body>hi</body></html>", b"%PDF-1.7\ngarbage"],
)
def test_invalid_pdf_is_rejected(raw: bytes) -> None:
    with pytest.raises(CorruptedDocumentError):
        extract_pdf(raw, 10, MAX_CHARS)


def test_truncated_pdf_is_rejected() -> None:
    pdf = make_pdf("one", "two", "three")
    with pytest.raises(CorruptedDocumentError):
        extract_pdf(pdf[: int(len(pdf) * 0.9)], 10, MAX_CHARS)


def test_encrypted_pdf_is_rejected() -> None:
    with pytest.raises(EncryptedDocumentError):
        extract_pdf(make_pdf("secret", password="pw"), 10, MAX_CHARS)


def test_extraction_limits() -> None:
    with pytest.raises(DocumentTooLargeError):
        extract_pdf(make_pdf("a", "b"), 1, MAX_CHARS)
    with pytest.raises(DocumentTooLargeError):
        extract_pdf(make_pdf("some text"), 10, 3)
    with pytest.raises(DocumentTooLargeError):
        extract_text(b"some text", 3)
