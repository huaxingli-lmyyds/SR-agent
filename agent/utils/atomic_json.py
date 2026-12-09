"""Publish complete JSON files with bounded retries for Windows sharing conflicts."""
import json
from pathlib import Path
from time import sleep
from typing import Any
from uuid import uuid4


def publish_path(temporary: Path, path: Path, *, replace: bool) -> None:
    """Allow short-lived Windows sharing locks to clear before publishing."""
    publish = temporary.replace if replace else temporary.rename
    for attempt in range(8):
        try:
            publish(path)
            return
        except PermissionError as exc:
            if getattr(exc, "winerror", None) not in {5, 32, 33} or attempt == 7:
                raise
            sleep(0.02 * 2**attempt)


def write_json_atomic(path: Path, value: Any, *, allow_nan: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=allow_nan), encoding="utf-8")
        publish_path(temporary, path, replace=True)
    finally:
        temporary.unlink(missing_ok=True)
