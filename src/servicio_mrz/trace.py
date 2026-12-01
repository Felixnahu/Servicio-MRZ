"""Traza de una lectura (POST /mrz/leer): por donde pasó, cuantas veces uso cada modelo y cuanto
costo cada paso. Sirve para optimizar sin adivinar: se lee desde `data/trazas.jsonl` o desde
GET /diagnostico/trazas.

NUNCA incluye valores del documento (nombres, numeros, fechas): solo tamanos, tiempos, contadores,
confianzas y decisiones. Una traza por peticion, una linea JSON.
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import threading
import time
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

MAX_BYTES = 2_000_000  # al pasar de aqui el archivo se rota (queda uno anterior)
_current: contextvars.ContextVar[Trace | None] = contextvars.ContextVar("trace", default=None)
_path: Path | None = None
_write_lock = threading.Lock()


class Trace:
    def __init__(self, rid: str) -> None:
        self.rid = rid
        self.started = time.monotonic()
        self.events: list[dict[str, Any]] = []
        self.counters: Counter[str] = Counter()
        self._lock = threading.Lock()

    def add(self, name: str, **data: Any) -> None:
        with self._lock:
            at = round((time.monotonic() - self.started) * 1000)
            self.events.append({"t": at, "e": name, **data})

    def count(self, key: str, n: int = 1) -> None:
        with self._lock:
            self.counters[key] += n


def configure(path: Path | None) -> None:
    """Archivo donde se guardan las trazas (None = no se guardan)."""
    global _path
    _path = path


def start(rid: str) -> contextvars.Token[Trace | None]:
    return _current.set(Trace(rid))


def current() -> Trace | None:
    return _current.get()


def add(name: str, **data: Any) -> None:
    trace = _current.get()
    if trace is not None:
        trace.add(name, **data)


def count(key: str, n: int = 1) -> None:
    trace = _current.get()
    if trace is not None:
        trace.count(key, n)


@contextlib.contextmanager
def span(name: str, **data: Any) -> Iterator[dict[str, Any]]:
    """Mide un paso: deja un evento con `ms`; el cuerpo puede anadir campos al diccionario."""
    extra: dict[str, Any] = {}
    started = time.monotonic()
    try:
        yield extra
    finally:
        add(name, ms=round((time.monotonic() - started) * 1000), **data, **extra)


def finish(token: contextvars.Token[Trace | None], **summary: Any) -> dict[str, Any]:
    trace = _current.get()
    _current.reset(token)
    if trace is None:
        return {}
    record = {
        "rid": trace.rid,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "total_ms": round((time.monotonic() - trace.started) * 1000),
        **summary,
        "contadores": dict(trace.counters),
        "eventos": trace.events,
    }
    _write(record)
    return record


def _write(record: dict[str, Any]) -> None:
    if _path is None:
        return
    try:
        with _write_lock:
            _path.parent.mkdir(parents=True, exist_ok=True)
            if _path.exists() and _path.stat().st_size > MAX_BYTES:
                _path.replace(_path.with_suffix(".anterior.jsonl"))
            with _path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
    except OSError:  # una traza nunca debe tumbar una lectura
        pass


def last(n: int = 20) -> list[dict[str, Any]]:
    """Las ultimas `n` trazas guardadas (las mas recientes al final)."""
    if _path is None or not _path.exists():
        return []
    lines = _path.read_text(encoding="utf-8").splitlines()[-n:]
    out = []
    for line in lines:
        with contextlib.suppress(ValueError):
            out.append(json.loads(line))
    return out
