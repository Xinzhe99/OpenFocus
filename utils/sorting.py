"""Filename ordering shared by every stack loader."""
import os
import re

_DIGITS = re.compile(r"(\d+)")


def natural_sort_key(path: str):
    """Compare digit runs numerically and text naturally (numbered files first)."""
    name = os.path.basename(str(path))
    chunks, has_digit = [], False
    for part in (p for p in _DIGITS.split(name) if p):
        if part.isdigit():
            has_digit = True
            chunks.append((1, int(part)))
        else:
            chunks.append((0, part.lower()))
    return (0, tuple(chunks), name) if has_digit else (1, 0, name.lower(), name)
