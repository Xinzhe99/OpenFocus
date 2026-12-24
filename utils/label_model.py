"""Label model: a set of independently editable captions."""
from __future__ import annotations

import copy
import uuid
from dataclasses import dataclass, field
from typing import Iterable, List, Optional

from utils.validators import LabelConfig, parse_label_range

TARGETS = ("input", "registered", "output")
_TARGET_ALIASES = {"input": "input", "source": "input", "registered": "registered", "output": "output", "result": "output", "fusion": "output"}
_TARGET_STACK = {"input": 0, "registered": 1, "output": 1}


def normalize_target(value) -> str:
    """Map a stored/legacy target onto one of TARGETS."""
    return _TARGET_ALIASES.get(str(value or "").strip().lower(), "registered")


@dataclass
class Label:
    """One caption with its own scope, style and frame range."""

    config: LabelConfig = field(default_factory=LabelConfig)
    label_id: str = ""

    def __post_init__(self) -> None:
        if not self.label_id:
            self.label_id = uuid.uuid4().hex
        self.config.label_id = self.label_id
        self.config.target = normalize_target(self.config.target)
        self.config.target_stack = _TARGET_STACK[self.config.target]

    @property
    def target(self) -> str:
        return self.config.target

    @property
    def enabled(self) -> bool:
        return bool(self.config.enabled)

    @enabled.setter
    def enabled(self, value: bool) -> None:
        self.config.enabled = bool(value)

    @property
    def range_valid(self) -> bool:
        return parse_label_range(self.config.range).valid

    @property
    def range_summary(self) -> str:
        parsed = parse_label_range(self.config.range)
        if not parsed.valid:
            return self.config.range or ""
        return "all" if parsed.all_frames else self.config.range

    def copy(self) -> "Label":
        return Label(copy.deepcopy(self.config), self.label_id)

    def to_dict(self) -> dict:
        return {
            **vars(self.config),
            "label_id": self.label_id, "target": self.config.target, "enabled": self.enabled,
            "extract_time_from_filename": bool(getattr(self.config, "extract_time_from_filename", True)),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Label":
        cfg = LabelConfig()
        cfg.update_config(data)
        cfg.extract_time_from_filename = bool(data.get("extract_time_from_filename", True))
        if not cfg.format.strip() and cfg.text:
            cfg.format = cfg.text
        cfg.text = ""
        if "target" not in data:
            cfg.target = "input" if int(data.get("target_stack", 1) or 0) == 0 else "registered"
        label = cls(cfg, str(data.get("label_id") or ""))
        label.enabled = bool(data.get("enabled", True))
        return label


class LabelSet:
    """Ordered labels plus target/range queries used by every render path."""

    def __init__(self, labels: Optional[Iterable[Label]] = None) -> None:
        self._labels: List[Label] = list(labels or [])

    def __iter__(self):
        return iter(self._labels)

    def __len__(self) -> int:
        return len(self._labels)

    def all(self) -> List[Label]:
        return list(self._labels)

    def get(self, label_id: str) -> Optional[Label]:
        return next((lbl for lbl in self._labels if lbl.label_id == label_id), None)

    def for_target(self, target: str) -> List[Label]:
        wanted = normalize_target(target)
        return [lbl for lbl in self._labels if lbl.enabled and lbl.target == wanted]

    def any_enabled(self, target: str) -> bool:
        return bool(self.for_target(target))

    def add(self, label: Label) -> Label:
        self._labels.append(label)
        return label

    def replace(self, label: Label) -> None:
        for i, existing in enumerate(self._labels):
            if existing.label_id == label.label_id:
                self._labels[i] = label
                return
        self._labels.append(label)

    def remove(self, label_id: str) -> bool:
        for i, existing in enumerate(self._labels):
            if existing.label_id == label_id:
                del self._labels[i]
                return True
        return False

    def set_enabled(self, target: str, enabled: bool) -> None:
        wanted = normalize_target(target)
        for lbl in self._labels:
            if lbl.target == wanted:
                lbl.enabled = bool(enabled)

    def remove_target(self, target: str) -> int:
        wanted = normalize_target(target)
        before = len(self._labels)
        self._labels = [lbl for lbl in self._labels if lbl.target != wanted]
        return before - len(self._labels)

    def clear(self) -> None:
        self._labels.clear()

    def to_dict(self) -> List[dict]:
        return [lbl.to_dict() for lbl in self._labels]

    @classmethod
    def from_dict(cls, data) -> "LabelSet":
        return cls(Label.from_dict(item) for item in (data or []) if isinstance(item, dict))

    def copy(self) -> "LabelSet":
        return LabelSet(lbl.copy() for lbl in self._labels)
