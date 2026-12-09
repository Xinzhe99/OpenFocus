"""User manuals stay readable for first-time, everyday users.

Every localized manual opens with a short plain-language quick start before
Chapter 1, and the English/Chinese manuals keep their front chapters free of
the academic phrasing users reported as unreadable, keep a "which method
should I pick" table, and keep a plain-English glossary appendix.
"""
import re
from pathlib import Path

DOCS = Path(__file__).resolve().parent.parent / "docs"
CODES = ("EN", "ZH", "JA", "ES", "DE", "FR", "RU", "KO", "PT", "IT", "NL", "PL")

# Academic phrasing that must not come back in the chapters a first-time
# reader actually reads. Technical detail belongs in the advanced sections
# and appendices, not in the introduction or quick start.
_BANNED = {
    "ZH": ("面向科研人员", "专业多焦点", "先进的配准与融合算法", "全景深的全清晰"),
    "EN": ("designed for researchers", "professional multi-focus",
           "advanced registration and fusion algorithms", "full depth of field."),
}
# A method-choice table and the glossary terms a new user needs first.
_MARKERS = {
    "ZH": ("该选哪个方法（普通用户版）", "帧", "堆栈 / 图像栈", "配准 / 对齐", "渲染"),
    "EN": ("Which method should I pick?", "frame", "alignment / registration", "rendering"),
}


def _text(code):
    return (DOCS / f"USER_MANUAL_{code}.md").read_text(encoding="utf-8")


def test_every_manual_opens_with_a_quick_start_before_chapter_1():
    for code in CODES:
        text = _text(code)
        head, sep, _ = text.partition("\n## 1.")
        assert sep, f"{code}: chapter 1 heading not found"
        # The inserted block is a real section (heading + steps), not a stub.
        assert head.count("\n## ") >= 2, f"{code}: no quick-start section before chapter 1"
        assert len(head) > 800, f"{code}: quick-start section before chapter 1 is too short"


def test_front_chapters_use_plain_language():
    for code, banned in _BANNED.items():
        text = _text(code)
        start = text.index("\n## 1.")
        end = text.index("\n## 3.", start)
        front = text[start:end]
        for phrase in banned:
            assert phrase not in front, f"{code}: academic phrasing returned: {phrase!r}"


def test_english_and_chinese_manuals_keep_choice_table_and_glossary():
    for code, markers in _MARKERS.items():
        text = _text(code)
        for marker in markers:
            assert marker in text, f"{code}: missing {marker!r}"


def test_numbered_chapters_stay_sequential():
    chapters = [int(n) for n in re.findall(r"^##\s+(\d+)\.\s+", _text("EN"), re.M)]
    assert chapters == list(range(1, 17))
