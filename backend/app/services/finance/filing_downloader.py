"""Cached downloader for primary SEC EDGAR filing documents with SHA-256 hashing."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

from app.core.config import settings
from app.services.finance.edgar_client import EdgarClient

logger = logging.getLogger(__name__)


class FilingDownloader:
    """Downloads and caches SEC filing documents on disk, returning content and SHA-256 hash."""

    def __init__(
        self,
        edgar_client: EdgarClient | None = None,
        cache_dir: Path | None = None,
    ) -> None:
        self.edgar_client = edgar_client or EdgarClient()
        self.cache_dir = Path(cache_dir) if cache_dir is not None else (settings.FINANCE_DATA_DIR / "filings")
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def compute_sha256(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    def download(
        self,
        *,
        cik: str,
        form: str,
        accession_number: str,
        source_url: str,
        primary_document_name: str,
    ) -> tuple[Path, bytes, str]:
        """Return ``(local_path, raw_bytes, sha256_hex)`` using disk cache when available."""
        clean_acc = accession_number.replace("-", "")
        safe_doc = Path(primary_document_name).name
        local_path = self.cache_dir / f"{cik.zfill(10)}_{form}_{clean_acc}_{safe_doc}"

        if local_path.exists():
            raw = local_path.read_bytes()
            logger.info("Using cached filing %s (%d bytes)", local_path.name, len(raw))
            return local_path, raw, self.compute_sha256(raw)

        logger.info("Downloading SEC filing: %s", source_url)
        resp = self.edgar_client._get(source_url, timeout=60.0)
        raw = resp.content
        tmp = local_path.with_suffix(local_path.suffix + ".tmp")
        tmp.write_bytes(raw)
        tmp.replace(local_path)
        return local_path, raw, self.compute_sha256(raw)
