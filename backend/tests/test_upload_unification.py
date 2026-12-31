"""Unit tests for unified PDF upload validation, MIME resolution, and error messages."""

from app.services.file_storage import MAX_UPLOAD_SIZE
from app.services.file_upload import FileUploadService


def test_resolve_mime_type_infers_safe_extension_from_octet_stream():
    assert FileUploadService.resolve_mime_type("application/octet-stream", "report.pdf") == "application/pdf"
    assert FileUploadService.resolve_mime_type("", "notes.md") == "text/markdown"
    assert FileUploadService.resolve_mime_type("application/pdf; charset=binary", "a.pdf") == "application/pdf"
    # Disallowed extensions remain rejected!
    assert FileUploadService.resolve_mime_type("application/octet-stream", "malware.exe") == "application/octet-stream"


def test_validate_upload_enforces_shared_limits_and_types():
    ok, err = FileUploadService.validate_upload("application/pdf", 1024)
    assert ok is True and err is None

    ok_big, err_big = FileUploadService.validate_upload("application/pdf", MAX_UPLOAD_SIZE + 1)
    assert ok_big is False and "10MB" in (err_big or "")

    ok_empty, err_empty = FileUploadService.validate_upload("application/pdf", 0)
    assert ok_empty is False and "empty" in (err_empty or "").lower()

    ok_bad, err_bad = FileUploadService.validate_upload("application/octet-stream", 100)
    assert ok_bad is False and "not supported" in (err_bad or "").lower()
