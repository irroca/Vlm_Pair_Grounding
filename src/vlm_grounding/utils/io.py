"""UTF-8 JSON files with strict decoding and streaming line reads."""

import json
import math
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any


def _unique(items: list[tuple[str, Any]]) -> dict:
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("Duplicate JSON key")
    return obj


def _finite(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("Non-finite JSON number")
    return value


def loads(raw: str) -> Any:
    return json.loads(raw, object_pairs_hook=_unique, parse_float=_finite, parse_constant=_finite)


def read_json(path: str | Path) -> Any:
    return loads(Path(path).read_text(encoding="utf-8"))


def read_jsonl(path: str | Path) -> Iterator[Any]:
    with Path(path).open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if line.strip():
                try:
                    yield loads(line)
                except ValueError as exc:
                    raise ValueError(f"{path}:{number}: {exc}") from exc


def write_json(path: str | Path, value: Any) -> None:
    text = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2)
    Path(path).write_text(text + "\n", encoding="utf-8", newline="\n")


def write_jsonl(path: str | Path, rows: Iterable[Any]) -> None:
    with Path(path).open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
