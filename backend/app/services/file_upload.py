"""File upload service."""

import io
import logging
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import BadRequestError, NotFoundError
from app.db.models.chat_file import ChatFile
from app.repositories import chat_file as chat_file_repo
from app.services.file_storage import (
    ALLOWED_MIME_TYPES,
    MAX_UPLOAD_SIZE,
    classify_file,
    get_file_storage,
)

logger = logging.getLogger(__name__)


_EXT_MIME_FALLBACK: dict[str, str] = {
    "pdf": "application/pdf",
    "txt": "text/plain",
    "md": "text/markdown",
    "csv": "text/csv",
    "json": "application/json",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "gif": "image/gif",
    "webp": "image/webp",
}


class FileUploadService:
    """Service for file upload validation, parsing, and persistence."""

    ALLOWED_MIME_TYPES = ALLOWED_MIME_TYPES
    MAX_UPLOAD_SIZE = MAX_UPLOAD_SIZE

    def __init__(self, db: AsyncSession):
        self.db = db

    @staticmethod
    def resolve_mime_type(content_type: str | None, filename: str) -> str:
        """Normalize MIME type and infer safely from extension when browsers send octet-stream."""
        cleaned = (content_type or "").split(";", 1)[0].strip().lower()
        if cleaned and cleaned != "application/octet-stream":
            return cleaned
        ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
        return _EXT_MIME_FALLBACK.get(ext, cleaned or "application/octet-stream")

    @staticmethod
    def validate_upload(content_type: str | None, size: int) -> tuple[bool, str | None]:
        """Validate file type and size.

        Returns:
            Tuple of (is_valid, error_message).
        """
        cleaned = (content_type or "").split(";", 1)[0].strip().lower()
        if cleaned not in ALLOWED_MIME_TYPES:
            return (
                False,
                f"File type '{cleaned or 'unknown'}' is not supported. Allowed: PDF, DOCX, TXT, MD, CSV, JSON, PNG, JPG, GIF, WEBP.",
            )
        if size > MAX_UPLOAD_SIZE:
            return False, f"File too large. Maximum size is {MAX_UPLOAD_SIZE // (1024 * 1024)}MB."
        if size == 0:
            return False, "File is empty."
        return True, None

    @staticmethod
    def classify_file(mime_type: str, filename: str) -> str:
        """Classify file type based on MIME type and extension."""
        return classify_file(mime_type, filename)

    async def parse_content(
        self,
        data: bytes,
        file_type: str,
        mime_type: str = "",
    ) -> str | None:
        """Parse file content based on file type.

        Returns extracted text content or None if parsing fails.
        """
        if file_type == "text":
            return self._parse_text_content(data, mime_type)
        elif file_type == "pdf":
            return self._parse_pdf_content(data)
        elif file_type == "docx":
            return self._parse_docx_content(data)
        return None

    @staticmethod
    def _parse_text_content(data: bytes, mime_type: str) -> str | None:
        """Extract text content from text-based files."""
        try:
            return data.decode("utf-8")
        except (UnicodeDecodeError, ValueError):
            return None

    @staticmethod
    def _parse_pdf_content(data: bytes) -> str | None:
        """Extract text & tables from PDF using PyMuPDF, with unverified OCR fallback for scans."""
        try:
            import pymupdf

            doc: Any = pymupdf.open(stream=data, filetype="pdf")  # type: ignore[no-untyped-call,unused-ignore]
            texts: list[str] = []
            for page_idx, page in enumerate(doc):
                page_text_parts: list[str] = []
                blocks = page.get_text("blocks")
                for b in blocks:
                    if b[6] == 0:
                        text = b[4].strip()
                        if text:
                            page_text_parts.append(text)
                try:
                    tables = page.find_tables()
                    if tables and tables.tables:
                        for table in tables.tables:
                            rows = table.extract() or []
                            cleaned = [
                                [str(c).replace("\n", " ").strip() if c is not None else "" for c in row]
                                for row in rows
                            ]
                            cleaned = [r for r in cleaned if any(r)]
                            if len(cleaned) >= 2:
                                header = " | ".join(cleaned[0])
                                sep = " | ".join("---" for _ in cleaned[0])
                                body = "\n".join(" | ".join(r) for r in cleaned[1:])
                                page_text_parts.append(f"| {header} |\n| {sep} |\n" + "\n".join(f"| {ln} |" for ln in body.splitlines()))
                except Exception:
                    pass

                # If no embedded text exists on this page, run pytesseract OCR and label unverified.
                if not page_text_parts:
                    try:
                        from app.services.finance.pdf_parser import ocr_image_bytes

                        pix = page.get_pixmap(dpi=250)
                        ocr_txt = ocr_image_bytes(pix.tobytes("png"))
                        if ocr_txt:
                            page_text_parts.append(
                                f"[UNVERIFIED OCR — Page {page_idx + 1}, never use for SEC headline figures]\n{ocr_txt}"
                            )
                    except Exception as ocr_exc:
                        logger.warning("PDF OCR skipped on page %d: %s", page_idx + 1, ocr_exc)

                if page_text_parts:
                    texts.append("\n\n".join(page_text_parts))
            doc.close()
            return "\n\n".join(texts) if texts else None
        except Exception as e:
            logger.warning("PDF parsing failed: %s", e)
            return None

    @staticmethod
    def _parse_docx_content(data: bytes) -> str | None:
        """Extract text from DOCX."""
        try:
            from docx import Document as DOCXDocument

            doc: Any = DOCXDocument(io.BytesIO(data))
            return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        except Exception as e:
            logger.warning("DOCX parsing failed: %s", e)
            return None

    async def upload(
        self,
        *,
        user_id: Any,
        file_data: bytes,
        filename: str,
        content_type: str | None,
    ) -> ChatFile:
        """Validate, parse, persist, and record a chat file upload.

        Raises:
            BadRequestError: If file type or size is invalid.
        """
        resolved_mime = self.resolve_mime_type(content_type, filename)
        is_valid, error = self.validate_upload(resolved_mime, len(file_data))
        if not is_valid:
            raise BadRequestError(message=error or "Invalid file")

        file_type = self.classify_file(resolved_mime, filename)
        parsed_content = await self.parse_content(file_data, file_type, resolved_mime)

        storage = get_file_storage()
        storage_path = await storage.save(str(user_id), filename, file_data)

        return await self.create_chat_file(
            user_id=user_id,
            filename=filename,
            mime_type=resolved_mime,
            size=len(file_data),
            storage_path=storage_path,
            file_type=file_type,
            parsed_content=parsed_content,
        )

    def get_file_path(self, storage_path: str) -> str | None:
        """Resolve a storage path to an absolute filesystem path."""
        full_path = get_file_storage().get_full_path(storage_path)
        return str(full_path) if full_path is not None else None

    async def get_user_file(self, file_id: Any, user_id: Any) -> ChatFile:
        """Get a file by ID, verifying ownership.

        Raises:
            NotFoundError: If file does not exist or user has no access.
        """
        chat_file = await chat_file_repo.get_by_id(self.db, file_id)
        if not chat_file or str(chat_file.user_id) != str(user_id):
            raise NotFoundError(message="File not found")
        return chat_file

    async def create_chat_file(
        self,
        *,
        user_id: Any,
        filename: str,
        mime_type: str,
        size: int,
        storage_path: str,
        file_type: str,
        parsed_content: str | None = None,
    ) -> ChatFile:
        """Create a chat file record in the database."""
        return await chat_file_repo.create(
            self.db,
            user_id=user_id,
            filename=filename,
            mime_type=mime_type,
            size=size,
            storage_path=storage_path,
            file_type=file_type,
            parsed_content=parsed_content,
        )
