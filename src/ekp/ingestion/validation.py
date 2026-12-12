"""Upload validation: extension allowlist, size limit, magic bytes, filename sanitising."""

from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass


class ValidationError(Exception):
    """The upload is rejected before any parsing happens."""


MEDIA_TYPES = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".txt": "text/plain",
    ".md": "text/markdown",
}


@dataclass(frozen=True)
class ValidatedFile:
    filename: str
    extension: str
    media_type: str
    size_bytes: int


def sanitize_filename(name: str) -> str:
    name = name.replace("\\", "/").rsplit("/", 1)[-1]  # drop any path component
    name = re.sub(r"[^A-Za-z0-9._ -]", "_", name).strip(" .")
    if not name:
        raise ValidationError("empty filename")
    return name[:200]


def validate_upload(data: bytes, filename: str, max_bytes: int, allowed: tuple[str, ...]) -> ValidatedFile:
    clean = sanitize_filename(filename)
    ext = "." + clean.rsplit(".", 1)[-1].lower() if "." in clean else ""
    if ext not in allowed or ext not in MEDIA_TYPES:
        raise ValidationError(f"extension {ext or '(none)'} not allowed; allowed: {', '.join(allowed)}")
    if not data:
        raise ValidationError("file is empty")
    if len(data) > max_bytes:
        raise ValidationError(f"file is {len(data)} bytes; limit is {max_bytes}")
    if ext == ".pdf" and not data.lstrip()[:5] == b"%PDF-":
        raise ValidationError("content is not a PDF (missing %PDF- header)")
    if ext == ".docx":
        if not data.startswith(b"PK\x03\x04"):
            raise ValidationError("content is not a DOCX (not a zip archive)")
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                names = set(zf.namelist())
                total = sum(i.file_size for i in zf.infolist())
        except zipfile.BadZipFile as exc:
            raise ValidationError("corrupt DOCX archive") from exc
        if "word/document.xml" not in names:
            raise ValidationError("zip archive is not a Word document")
        if total > max_bytes * 20:  # zip bomb guard
            raise ValidationError("DOCX expands to an unreasonable size")
    if ext in (".txt", ".md"):
        if b"\x00" in data[:4096]:
            raise ValidationError("text file contains NUL bytes (binary content?)")
        if ext == ".md":
            try:
                data.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValidationError("markdown must be UTF-8") from exc
    return ValidatedFile(filename=clean, extension=ext, media_type=MEDIA_TYPES[ext], size_bytes=len(data))
