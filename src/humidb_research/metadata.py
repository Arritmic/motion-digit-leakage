"""Parse HuMIdb's historical ``info.json`` key/value record format."""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any


class MetadataFormatError(ValueError):
    """Raised when a subject metadata record cannot be parsed safely."""


def load_subject_metadata(path: str | Path) -> dict[str, Any]:
    """Read ``info.json`` without incorrectly treating it as JSON.

    The distributed files contain braced ``key=value,`` lines. Quoted values are
    decoded with ``ast.literal_eval``; unquoted integers/floats are converted and
    other tokens remain strings. Original Spanish field names are preserved.
    """

    source = Path(path)
    if not source.is_file():
        raise MetadataFormatError(f"Metadata file does not exist: {source}")
    values: dict[str, Any] = {}
    for line_number, raw_line in enumerate(
        source.read_text(encoding="utf-8-sig").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line or line in {"{", "}"}:
            continue
        if line.endswith(","):
            line = line[:-1].rstrip()
        if "=" not in line:
            raise MetadataFormatError(f"Expected key=value at {source}:{line_number}")
        key, raw_value = (part.strip() for part in line.split("=", maxsplit=1))
        if not key or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key):
            raise MetadataFormatError(f"Invalid key at {source}:{line_number}: {key!r}")
        if key in values:
            raise MetadataFormatError(f"Duplicate key at {source}:{line_number}: {key}")
        values[key] = _parse_value(raw_value, source, line_number)
    if not values:
        raise MetadataFormatError(f"No key=value metadata found in {source}")
    return values


def _parse_value(raw_value: str, source: Path, line_number: int) -> Any:
    if not raw_value:
        return ""
    if raw_value[:1] in {"'", '"'}:
        try:
            value: Any = ast.literal_eval(raw_value)
        except (SyntaxError, ValueError) as exc:
            raise MetadataFormatError(f"Invalid quoted value at {source}:{line_number}") from exc
        if not isinstance(value, str):
            raise MetadataFormatError(f"Expected a string at {source}:{line_number}")
        return value
    if re.fullmatch(r"[-+]?\d+", raw_value):
        return int(raw_value)
    if re.fullmatch(r"[-+]?(?:\d+\.\d*|\d*\.\d+)(?:[eE][-+]?\d+)?", raw_value):
        return float(raw_value)
    return raw_value
