"""Generate cpp/native_gui_i18n_catalog.inc from locales/catalog/base/*.json.

The native Qt6 GUI uses English UI strings as lookup keys.  Only strings with
an explicit mapping below are localized from the shipped catalog packs; every
other native string falls back to English.  Run with --check to verify the
checked-in include is in sync with the catalog.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
CATALOG_DIR = ROOT / "locales" / "catalog" / "base"
SOURCE = ROOT / "cpp" / "native_gui_i18n.cpp"
OUTPUT = ROOT / "cpp" / "native_gui_i18n_catalog.inc"
LANGUAGES = ("ja", "ko", "fr", "de", "es")

# Explicit native English string -> catalog key mapping.  A native string is
# localized only when it appears here; the catalog's English value must match
# the native string after whitespace/ellipsis/dash normalization.
NATIVE_CATALOG_KEYS = {
    "File": "menu_file",
    "Open Project...": "menu_open_project",
    "Language": "menu_language",
    "Theme": "menu_theme",
    "Light": "theme_light",
    "Dark": "theme_dark",
    "Neutral Gray": "theme_gray",
    "Cancel Render": "btn_cancel_render",
    "Density": "watermark_density",
    "Sparse": "watermark_density_sparse",
    "Standard": "watermark_density_standard",
    "Dense": "watermark_density_dense",
    "Angle": "watermark_angle",
    "Text": "watermark_text",
    "Position": "watermark_position",
    "Opacity": "watermark_opacity",
    "Font size": "menu_ui_font",
    "Color": "watermark_color",
    "White": "watermark_color_white",
    "Black": "watermark_color_black",
    "Bottom Right": "scalebar_pos_br",
    "Bottom Left": "scalebar_pos_bl",
    "Top Right": "scalebar_pos_tr",
    "Top Left": "scalebar_pos_tl",
    "Center": "watermark_pos_center",
    "Custom": "scalebar_pos_custom",
    "Labels": "menu_labels",
    "Enabled": "val_enabled",
    "Output": "panel_output",
    "Transparent background": "label_transparent_bg",
    "Scale Bar": "menu_scale_bar",
    "Bold": "scalebar_bold",
    "Auto": "video_codec_auto",
    "Fusion": "group_fusion",
    "Method": "batch_section_method",
    "Feather": "mosaic_feather",
    "Smoothing": "depth_3d_smoothing",
    "Cancel": "btn_cancel",
    "None": "val_none",
    "Off": "mosaic_off",
    "Undo": "menu_undo",
    "Apply": "mosaic_apply",
    "Delete": "action_delete",
    "Close": "dialog_close",
    "OK": "btn_ok",
    "Highlights": "retouch_tones_highlights",
    "Shadows": "retouch_tones_shadows",
    "Saturation": "retouch_tones_saturation",
    "Depth Map": "menu_depth_map",
    "Save Processing Template...": "menu_save_template",
    "Apply Processing Template...": "menu_open_template",
    "Export": "depth_export_tab",
    "Save Project": "menu_save_project",
    "Unavailable": "output_registration_device_unknown",
    "Queued": "compare_state_queued",
    "Rendering": "render_progress",
    "Done": "tour_btn_finish",
    "Failed": "alignment_report_failed",
    "Cancelled": "converter_status_cancelled",
}


def normalize(value: str) -> str:
    return re.sub(r"\s+", " ", value.replace("…", "...").replace("—", "-").replace("–", "-")).strip().lower()


def native_add_strings() -> set[str]:
    source = SOURCE.read_text(encoding="utf-8")
    start = source.index("const QHash<QString, QString>& translations()")
    end = source.index("QString strip_mnemonic")
    strings: set[str] = set()
    for match in re.finditer(r"add\((.*?)\);", source[start:end], re.S):
        literals = re.findall(r'"((?:[^"\\]|\\.)*)"', match.group(1))
        if literals:
            strings.add(literals[0])
    return strings


def load_packs() -> dict[str, dict[str, str]]:
    packs = {}
    for code in ("en", *LANGUAGES):
        path = CATALOG_DIR / f"{code}.json"
        packs[code] = json.loads(path.read_text(encoding="utf-8"))
    return packs


def c_string(text: str) -> str:
    escaped = (
        text.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )
    return f'"{escaped}"'


def render() -> str:
    packs = load_packs()
    native = native_add_strings()
    rows = []
    for english, key in NATIVE_CATALOG_KEYS.items():
        if english not in native:
            raise SystemExit(f"native English string missing from native_gui_i18n.cpp: {english!r}")
        for code, pack in packs.items():
            if key not in pack or not pack[key]:
                raise SystemExit(f"catalog key {key!r} missing or empty in {code}.json")
        if normalize(packs["en"][key]) != normalize(english):
            raise SystemExit(
                f"catalog key {key!r} English value {packs['en'][key]!r} does not match {english!r}"
            )
        rows.append((english, [packs[code][key] for code in LANGUAGES]))
    if len(rows) != len(set(NATIVE_CATALOG_KEYS)):
        raise SystemExit("duplicate native catalog mapping")
    lines = [
        "// Generated by tools/gen_native_gui_i18n_catalog.py from",
        "// locales/catalog/base/{en,ja,ko,fr,de,es}.json. Do not edit by hand.",
        f"// Explicit mapping coverage: {len(rows)} native English strings.",
    ]
    for english, values in rows:
        lines.append(
            "{" + ", ".join([c_string(english), *(c_string(value) for value in values)]) + "},"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify the include is up to date")
    args = parser.parse_args(argv)
    rendered = render()
    if args.check:
        current = OUTPUT.read_text(encoding="utf-8") if OUTPUT.is_file() else ""
        if current != rendered:
            print(f"{OUTPUT.relative_to(ROOT)} is out of date; run {Path(__file__).name}", file=sys.stderr)
            return 1
        return 0
    OUTPUT.write_text(rendered, encoding="utf-8", newline="\n")
    print(f"wrote {OUTPUT.relative_to(ROOT)} ({len(NATIVE_CATALOG_KEYS)} native strings x {len(LANGUAGES)} languages)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
