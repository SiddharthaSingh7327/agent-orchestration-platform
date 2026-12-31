"""Errors raised during document ingestion and storage.

Messages are fixed, generic strings. They never include uploaded content,
filenames, or parser internals, so they are safe to return to API clients.
"""


class DocumentError(Exception):
    """Base class for document-related errors."""


class UnsupportedFileTypeError(DocumentError):
    """The file extension or declared content type is not supported."""


class DocumentTooLargeError(DocumentError):
    """The upload, its page count, or its extracted text exceeds a limit."""


class EmptyDocumentError(DocumentError):
    """The upload has no bytes or no extractable text."""


class CorruptedDocumentError(DocumentError):
    """The upload cannot be parsed as its declared file type."""


class EncryptedDocumentError(DocumentError):
    """The PDF is password protected."""


class InvalidChunkingConfigError(DocumentError):
    """Chunk size or overlap is invalid."""


class DocumentNotFoundError(DocumentError):
    """No document (or chunk within that document) matches the given ID."""


class DuplicateDocumentError(DocumentError):
    """A document with the same ID is already stored."""


class DocumentIsolationError(DocumentError):
    """A chunk was offered for storage under a different document."""


class StorageLimitError(DocumentError):
    """Storing the document would exceed a total storage limit."""
