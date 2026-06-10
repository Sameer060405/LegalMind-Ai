"""
utils.py

RESPONSIBILITY:
  Shared helper functions used by multiple backend modules.
  Keeps main.py and document_processor.py clean by extracting
  reusable validation and formatting logic.

WHY A SEPARATE FILE?
  Without utils.py, file validation would be copy-pasted into
  main.py AND document_processor.py. When the rules change
  (e.g., increase max size to 20 MB), you'd have to find and
  update every copy. DRY principle: one change, one place.
"""

import re
from pathlib import Path

# ── Constants ──────────────────────────────────────────────────────────────────

ALLOWED_MIME_TYPES: dict[str, str] = {
    "application/pdf": "pdf",
    "text/plain":      "txt",
}

MAX_FILE_BYTES: int = 10 * 1024 * 1024  # 10 MB


# ── File validation ────────────────────────────────────────────────────────────

def validate_file_type(content_type: str) -> str:
    """
    Checks that the uploaded file's MIME type is PDF or TXT.
    Returns our internal type name ('pdf' or 'txt') if valid.
    Raises ValueError with a clear message if not.

    WHY CHECK MIME TYPE AND NOT FILE EXTENSION?
      File extensions are user-controlled and unreliable.
      A user can rename 'malware.exe' to 'document.pdf'.
      content_type is set by the browser from the actual file
      format — harder to spoof at the HTTP level.

    NOTE: MIME type alone is not perfect security either.
      Production systems also inspect file magic bytes (the
      first few bytes of the binary). For a portfolio project,
      MIME type validation is sufficient.
    """
    if content_type not in ALLOWED_MIME_TYPES:
        raise ValueError(
            f"Unsupported file type '{content_type}'. "
            "Only PDF (.pdf) and plain text (.txt) files are accepted."
        )
    return ALLOWED_MIME_TYPES[content_type]


def validate_file_size(content: bytes) -> None:
    """
    Raises ValueError if the file is empty or exceeds 10 MB.

    WHY CHECK AFTER READING BYTES?
      The Content-Length header can be spoofed. Reading the
      actual bytes and checking len(content) is the reliable
      way to enforce size limits.
    """
    if len(content) == 0:
        raise ValueError("Uploaded file is empty.")

    if len(content) > MAX_FILE_BYTES:
        actual_mb = len(content) / (1024 * 1024)
        raise ValueError(
            f"File too large ({actual_mb:.1f} MB). "
            "Maximum allowed size is 10 MB."
        )


# ── Filename sanitization ──────────────────────────────────────────────────────

def sanitize_filename(filename: str) -> str:
    """
    Strips directory components and dangerous characters from filenames.

    WHY IS THIS NECESSARY?
      A malicious user could upload a file named:
        '../../etc/passwd.pdf'     ← path traversal attack
        '<script>alert(1)</script>.pdf'  ← XSS attempt

      Step 1: Path(filename).name
        Extracts only the final component, stripping all directory parts.
        '../../etc/passwd.pdf' → 'passwd.pdf'

      Step 2: re.sub(r'[^\w\s\-.]', '', name)
        Removes all characters except: letters, digits, underscore,
        spaces, hyphens, and dots. Keeps filenames filesystem-safe.

    Returns 'document' as fallback if sanitization produces empty string.
    """
    name = Path(filename).name
    name = re.sub(r"[^\w\s\-.]", "", name).strip()
    return name if name else "document"


# ── Formatting helpers ─────────────────────────────────────────────────────────

def format_file_size(size_bytes: int) -> str:
    """
    Converts raw byte count into human-readable string.
    Used in API responses for display in the frontend.

    Examples:
      10_485_760 → '10.0 MB'
      524_288    → '512.0 KB'
      800        → '800 B'
    """
    if size_bytes >= 1024 * 1024:
        return f"{size_bytes / (1024 * 1024):.1f} MB"
    if size_bytes >= 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes} B"
