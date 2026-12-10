"""Localized website copy and shared links, independent of the desktop runtime."""

import json
import os
from pathlib import Path

SITE = Path(__file__).resolve().parent
LANGUAGES = json.loads((SITE / "languages.json").read_text(encoding="utf-8"))
REPO = "https://github.com/Xinzhe99/OpenFocus"
ACCOUNT = "https://account.openfocus.top"
MANUAL = {code: f"{REPO}/blob/main/docs/USER_MANUAL_{code.upper()}.md" for code in LANGUAGES}
ORIGIN = os.environ.get("SITE_ORIGIN", "").strip().rstrip("/") or "https://openfocus.top"
RELEASE = {
    "page": f"{REPO}/releases/latest",
    "windows_setup": f"{ORIGIN}/download/latest/windows-setup",
    "windows_zip": f"{ORIGIN}/download/latest/windows-zip",
    "macos_dmg": f"{ORIGIN}/download/latest/macos-dmg",
    "macos_zip": f"{ORIGIN}/download/latest/macos-zip",
    "macos_intel_dmg": f"{ORIGIN}/download/latest/macos-intel-dmg",
    "macos_intel_zip": f"{ORIGIN}/download/latest/macos-intel-zip",
    "pypi": "https://pypi.org/project/openfocus/",
}
DESKTOP_PACKAGES = (
    ("Windows 10/11 · x64", "installer", "windows-setup"),
    ("Windows 10/11 · x64", "zip", "windows-zip"),
    ("macOS Apple Silicon", "disk_image", "macos-dmg"),
    ("macOS Apple Silicon", "zip", "macos-zip"),
    ("macOS Intel (x86-64)", "disk_image", "macos-intel-dmg"),
    ("macOS Intel (x86-64)", "zip", "macos-intel-zip"),
)


def load_locale(code: str, language: dict) -> dict:
    copy = json.loads((SITE / "copy" / f"{code}.json").read_text(encoding="utf-8"))
    path = "" if code == "en" else f"{code}/"
    account_lang = "zh" if code == "zh" else "en"
    copy.update(code=code, html_lang=language["html"], og_locale=language["og"],
                path=path, switch_label=language["label"])
    copy["privacy"]["url"] = f"/{path}privacy/"
    nav = copy["nav"]
    nav.update(github="GitHub", account_url=f"{ACCOUNT}/account?lang={account_lang}")
    copy["cli"].update(install="pip install openfocus", lines=[
        "openfocus -i ./stack -o fused.png",
        "openfocus -i ./stackA ./stackB -d results -m openfocus_b",
        "openfocus -i ./stack -m dtcwt -a ecc --threads 8",
    ])
    formats = copy["download"]["formats"]
    copy["download"]["cards"] = [
        *({"os": os_name, "kind": formats[fmt], "kind_id": kind, "url": RELEASE[kind.replace("-", "_")]}
          for os_name, fmt, kind in DESKTOP_PACKAGES),
        {"os": "Windows / macOS / Linux", "kind": formats["cli"], "size": "PyPI", "url": RELEASE["pypi"]},
    ]
    footer = copy["footer"]
    footer["links"] = [
        (nav["github"], REPO), (nav["docs"], MANUAL[code]),
        (nav["contributors"], f"/{path}contributors/"), (footer["changelog"], f"{REPO}/blob/main/CHANGELOG.md"),
        (copy["community"]["title"], "#community"), (copy["privacy"]["title"], copy["privacy"]["url"]),
        (footer["terms"], f"{ACCOUNT}/terms?lang={account_lang}"), (footer["cite"], "https://doi.org/10.5281/zenodo.23050823"),
    ]
    return copy


LOCALES = {code: load_locale(code, language) for code, language in LANGUAGES.items()}
