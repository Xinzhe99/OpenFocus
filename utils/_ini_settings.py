"""Pure-Python INI settings backend used when desktop QSettings is not registered."""
from __future__ import annotations

import configparser
from enum import IntEnum
from pathlib import Path
import threading
from typing import Any


class IniSettings:
    """Minimal QSettings-compatible INI store for headless execution."""

    class Status(IntEnum):
        NoError = 0
        AccessError = 1

    NO_ERROR = Status.NoError
    ACCESS_ERROR = Status.AccessError

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        self._lock = threading.RLock()
        self._status = self.Status.NoError
        self._groups: list[str] = []
        self._data: dict[str, Any] = {}
        self._load()

    def fileName(self) -> str:
        return str(self._path)

    def status(self) -> int:
        return self._status

    def _full_key(self, key: str) -> str:
        clean = str(key).strip("/")
        if not self._groups:
            return clean
        return "/".join((*self._groups, clean)) if clean else "/".join(self._groups)

    def beginGroup(self, prefix: str) -> None:
        clean = str(prefix).strip("/")
        if clean:
            self._groups.append(clean)

    def endGroup(self) -> None:
        if self._groups:
            self._groups.pop()

    def _load(self) -> None:
        if not self._path.is_file():
            return
        parser = configparser.RawConfigParser()
        parser.optionxform = str  # type: ignore[assignment]
        try:
            parser.read(self._path, encoding="utf-8")
        except (OSError, configparser.Error):
            self._status = self.ACCESS_ERROR
            return
        for section in parser.sections():
            for opt, val in parser.items(section):
                full = opt if section == "General" else f"{section}/{opt}"
                self._data[full] = val

    def value(self, key: str, defaultValue: Any = None, type: Any = None) -> Any:  # noqa: A002
        with self._lock:
            full = self._full_key(key)
            if full not in self._data:
                return defaultValue
            raw = self._data[full]
        if type is bool:
            if isinstance(raw, bool):
                return raw
            return str(raw).strip().lower() in ("true", "1", "yes", "on")
        if type is not None:
            try:
                return type(raw)
            except (TypeError, ValueError):
                return defaultValue
        return raw

    def setValue(self, key: str, value: Any) -> None:
        with self._lock:
            self._data[self._full_key(key)] = value

    def remove(self, key: str) -> None:
        with self._lock:
            full = self._full_key(key)
            if not full:
                self._data.clear()
                return
            prefix = full + "/"
            for existing in [k for k in self._data if k == full or k.startswith(prefix)]:
                del self._data[existing]

    def contains(self, key: str) -> bool:
        with self._lock:
            return self._full_key(key) in self._data

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def allKeys(self) -> list[str]:
        with self._lock:
            if not self._groups:
                return sorted(self._data)
            prefix = "/".join(self._groups) + "/"
            return sorted(k[len(prefix):] for k in self._data if k.startswith(prefix))

    def childKeys(self) -> list[str]:
        return [k for k in self.allKeys() if "/" not in k]

    def childGroups(self) -> list[str]:
        return sorted({k.split("/", 1)[0] for k in self.allKeys() if "/" in k})

    def sync(self) -> None:
        with self._lock:
            parser = configparser.RawConfigParser()
            parser.optionxform = str  # type: ignore[assignment]
            for full, val in sorted(self._data.items()):
                if "/" in full:
                    section, opt = full.split("/", 1)
                else:
                    section, opt = "General", full
                if not parser.has_section(section):
                    parser.add_section(section)
                if isinstance(val, bool):
                    serialized = "true" if val else "false"
                elif val is None:
                    serialized = ""
                else:
                    serialized = str(val)
                parser.set(section, opt, serialized)
            try:
                self._path.parent.mkdir(parents=True, exist_ok=True)
                with self._path.open("w", encoding="utf-8") as fh:
                    parser.write(fh, space_around_delimiters=False)
                self._status = self.NO_ERROR
            except OSError:
                self._status = self.ACCESS_ERROR
