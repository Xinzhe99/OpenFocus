"""Lightweight release-tag predicates without loading release notes or network code."""
import re

_BETA_RE = re.compile(r"-beta\.[1-9][0-9]*$")
_INTERNAL_BETA_RE = re.compile(r"\.999999999\.[1-9][0-9]*$")


def is_beta(tag: str) -> bool:
    return isinstance(tag, str) and bool(_BETA_RE.search(tag) or _INTERNAL_BETA_RE.search(tag))
