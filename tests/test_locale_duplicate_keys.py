"""Each locale table lists every key once.

Python keeps the last value of a repeated key in a dict literal without any
warning, so a repeated key hides one translation. The key-set parity tests
compare the resulting dicts and cannot see this.
"""
import ast
import json
from pathlib import Path

import pytest

LOCALES_DIR = Path(__file__).resolve().parent.parent / 'locales'
LOCALES = sorted(LOCALES_DIR.glob('*.py'))
CATALOG_JSONS = sorted((LOCALES_DIR / 'catalog').rglob('*.json'))


def _repeated_keys(path):
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    repeated = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Dict):
            continue
        first = {}
        for key in node.keys:
            if isinstance(key, ast.Constant) and isinstance(key.value, str):
                if key.value in first:
                    repeated.append((key.value, first[key.value], key.lineno))
                else:
                    first[key.value] = key.lineno
    return repeated


def _repeated_json_keys(path):
    repeated = []

    def check_pairs(pairs):
        seen = set()
        out = {}
        for key, value in pairs:
            if key in seen:
                repeated.append(key)
            seen.add(key)
            out[key] = value
        return out

    json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=check_pairs)
    return repeated


def test_locale_files_are_found():
    assert {'en.py', 'de.py', '_extra.py'} <= {path.name for path in LOCALES}
    assert CATALOG_JSONS


@pytest.mark.parametrize('path', LOCALES, ids=lambda path: path.name)
def test_locale_dicts_have_no_repeated_keys(path):
    assert _repeated_keys(path) == []


@pytest.mark.parametrize('path', CATALOG_JSONS, ids=lambda path: path.relative_to(LOCALES_DIR).as_posix())
def test_locale_catalog_jsons_have_no_repeated_keys(path):
    assert _repeated_json_keys(path) == []
