"""
File I/O helpers – mainly JSONL read/write.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_jsonl(records: list[dict[str, Any]], filepath: Path) -> None:
    """Write a list of dicts as a JSONL file (one JSON object per line).

    Args:
        records: List of serialisable dictionaries.
        filepath: Destination path.  Parent dirs are created automatically.
    """
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_jsonl(filepath: Path) -> list[dict[str, Any]]:
    """Read a JSONL file and return a list of dicts.

    Args:
        filepath: Source JSONL path.

    Returns:
        List of parsed dictionaries.
    """
    records: list[dict[str, Any]] = []
    with open(filepath, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records
