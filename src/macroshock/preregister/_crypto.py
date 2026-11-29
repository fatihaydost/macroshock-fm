"""Canonical UTF-8 LF JSON serialization, SHA-256 sidecars, and atomic file persistence."""

from __future__ import annotations

import errno
import hashlib
import hmac
import json
import os
import re
import tempfile
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

from macroshock.market_panel.feeds import ensure_utc_datetime

LOCK_SCHEMA_VERSION: str = "1.0"
SCORECARD_SCHEMA_VERSION: str = "1.0"

_SAFE_SEGMENT_RE: re.Pattern[str] = re.compile(r"[^A-Za-z0-9_.-]+")
_SHA256_HEX_RE: re.Pattern[str] = re.compile(r"^[0-9a-fA-F]{64}$")


def format_utc_iso(dt: datetime) -> str:
    """Format a timezone-aware datetime as canonical ISO-8601 UTC with trailing 'Z'."""
    utc_dt = ensure_utc_datetime(dt, "dt")
    return utc_dt.isoformat().replace("+00:00", "Z")


def parse_utc_iso(value: Any, field_name: str) -> datetime:
    """Parse an ISO-8601 UTC timestamp string strictly into a timezone-aware UTC datetime."""
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field_name} must be a non-empty ISO-8601 UTC string")
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return ensure_utc_datetime(parsed, field_name)


def sanitize_lock_component(value: str, field_name: str) -> str:
    """Sanitize a lock_id component to filesystem-safe [A-Za-z0-9_.-]+ with no traversal."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty str, got {value!r}")
    cleaned = _SAFE_SEGMENT_RE.sub("_", value.strip())
    while ".." in cleaned:
        cleaned = cleaned.replace("..", "_")
    cleaned = cleaned.lstrip(".")
    if not cleaned or cleaned in (".", ".."):
        raise ValueError(f"{field_name} produced empty sanitized segment from {value!r}")
    return cleaned


def canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    """Serialize payload as canonical UTF-8 LF JSON (sort_keys=True, allow_nan=False)."""
    text = json.dumps(
        payload,
        sort_keys=True,
        indent=2,
        separators=(",", ": "),
        allow_nan=False,
        ensure_ascii=False,
    )
    return (text.replace("\r\n", "\n") + "\n").encode("utf-8")


def sha256_hex(data: bytes) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def format_sha256_sidecar(digest_hex: str, filename: str) -> bytes:
    """Format a GNU sha256sum-compatible sidecar line '<sha256>  <filename>\\n'."""
    if not _SHA256_HEX_RE.match(digest_hex):
        raise ValueError(f"digest_hex must be a 64-character hex string, got {digest_hex!r}")
    if not filename or "/" in filename or "\\" in filename or "\n" in filename or "\r" in filename:
        raise ValueError(f"Invalid sidecar filename: {filename!r}")
    return f"{digest_hex.lower()}  {filename}\n".encode()


def parse_sha256_sidecar(raw: bytes, *, expected_filename: str) -> str:
    """Parse and validate a '<sha256>  <filename>\\n' sidecar file."""
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("SHA-256 sidecar is not valid UTF-8") from exc

    lines = [line for line in text.splitlines() if line.strip()]
    if len(lines) != 1:
        raise ValueError(f"SHA-256 sidecar must contain exactly 1 entry, found {len(lines)}")

    line = lines[0]
    if "  " in line:
        digest_part, name_part = line.split("  ", 1)
    else:
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise ValueError("Malformed SHA-256 sidecar line")
        digest_part, name_part = parts

    if not _SHA256_HEX_RE.match(digest_part):
        raise ValueError("Invalid SHA-256 hex digest in sidecar")
    if name_part != expected_filename:
        raise ValueError(
            f"SHA-256 sidecar filename {name_part!r} does not match expected {expected_filename!r}"
        )
    return digest_part.lower()


def verify_lock_digest(lock_path: Path, digest_path: Path) -> tuple[bytes, str]:
    """Read lock_path bytes and verify canonical SHA-256 match against digest_path."""
    raw_bytes = lock_path.read_bytes()
    actual_digest = sha256_hex(raw_bytes)
    if not digest_path.exists():
        raise ValueError(f"Missing SHA-256 sidecar file: {digest_path}")
    sidecar_bytes = digest_path.read_bytes()
    expected_digest = parse_sha256_sidecar(sidecar_bytes, expected_filename=lock_path.name)
    if not hmac.compare_digest(actual_digest, expected_digest):
        raise ValueError(
            f"SHA-256 mismatch for {lock_path.name}: "
            f"actual={actual_digest} != expected={expected_digest}"
        )
    return raw_bytes, actual_digest


def atomic_write_bytes_replace(target_path: Path, payload: bytes) -> None:
    """Atomically write payload to target_path via temp file + fsync + os.replace."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target_path.parent,
            prefix=f".{target_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_bytes_exclusive(target_path: Path, payload: bytes) -> None:
    """Atomically create target_path without ever overwriting an existing file.

    Writes and fsyncs a sibling temp file, then publishes via os.link (which fails
    atomically with FileExistsError if target_path exists). Falls back to
    O_CREAT | O_EXCL only if hard links are unsupported by the underlying filesystem.
    """
    target_path.parent.mkdir(parents=True, exist_ok=True)
    if target_path.exists():
        raise FileExistsError(f"Target file already exists: {target_path}")

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target_path.parent,
            prefix=f".{target_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())

        try:
            os.link(tmp_path, target_path)
        except OSError as exc:
            if exc.errno not in (errno.EPERM, errno.EOPNOTSUPP, errno.EXDEV):
                raise
            fd = os.open(
                target_path,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                0o644,
            )
            try:
                with os.fdopen(fd, "wb") as out_handle:
                    out_handle.write(payload)
                    out_handle.flush()
                    os.fsync(out_handle.fileno())
            except Exception:
                target_path.unlink(missing_ok=True)
                raise
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
