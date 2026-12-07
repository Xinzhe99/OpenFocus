"""Build the OpenFocus product site into site/dist."""
from __future__ import annotations

from datetime import date
import html
import json
from pathlib import Path
import re
import shutil
import sys

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SITE, DIST, ASSETS = ROOT / "site", ROOT / "site" / "dist", ROOT / "site" / "dist" / "assets"
sys.path.insert(0, str(SITE))
from site_content import LOCALES, MANUAL, ORIGIN, RELEASE, REPO  # noqa: E402

BENCH_LINK = f"{REPO}/blob/main/tools/synthetic_benchmark.py"
PAGE_TEMPLATES = {"": "home_template.html", "contributors/": "contributors_template.html", "privacy/": "privacy_template.html"}
TOKEN = re.compile(r"\{\{\s*([a-zA-Z0-9_.]+)\s*\}\}")


def esc(value: str) -> str:
    return html.escape(value, quote=True)


def esc_inline(value: str) -> str:
    return esc(value).replace("&lt;br&gt;", "<br>").replace("&lt;code&gt;", "<code>").replace("&lt;/code&gt;", "</code>")


def flatten(data: dict, prefix: str = "") -> dict:
    out = {}
    for key, val in data.items():
        name = f"{prefix}{key}"
        if isinstance(val, dict):
            out.update(flatten(val, f"{name}."))
        elif isinstance(val, str):
            out[name] = esc(val)
    return out


def render_features(features: list[dict]) -> str:
    return "".join(f"<div><h3>{esc(i['title'])}</h3><p>{esc_inline(i['body'])}</p></div>" for i in features)


def render_bullets(items: list[dict]) -> str:
    return "".join(f"<li><b>{esc(i['b'])}</b><span>{esc(i['t'])}</span></li>" for i in items)


def render_chips(chips: list[str]) -> str:
    return "".join(f"<li>{esc(c)}</li>" for c in chips)


def render_downloads(locale: dict) -> str:
    action = esc(locale["download"]["action"])
    return "".join(
        f'<a class="plat" href="{esc(c["url"])}"'
        + (f' data-kind="{esc(c["kind_id"])}"' if c.get("kind_id") else "")
        + f' rel="noopener"><b>{esc(c["os"])}</b><span>{esc(c["kind"])}'
        + (f" · {esc(c['size'])}" if c.get("size") else "") + f"</span><i>{action} →</i></a>"
        for c in locale["download"]["cards"]
    )


def render_lang_menu(current: dict, suffix: str = "") -> str:
    return "".join(
        f'<a href="{esc("/" + loc["path"] + suffix + "?lang=" + code)}" hreflang="{loc["html_lang"]}" lang="{loc["html_lang"]}"'
        + (' aria-current="page"' if code == current["code"] else "") + f">{esc(loc['switch_label'])}</a>"
        for code, loc in LOCALES.items()
    )


def render_alternates(current: dict, suffix: str = "") -> str:
    origin = esc(ORIGIN)
    return "\n".join([
        *(f'<link rel="alternate" hreflang="{loc["html_lang"]}" href="{origin}/{loc["path"]}{suffix}">' for loc in LOCALES.values()),
        f'<link rel="alternate" hreflang="x-default" href="{origin}/{suffix}">',
        *(f'<meta property="og:locale:alternate" content="{loc["og_locale"]}">' for c, loc in LOCALES.items() if c != current["code"]),
    ])


def render_footer_links(locale: dict, hash_prefix: str = "") -> str:
    rel = ' rel="noopener"'
    return "".join(
        f'<a href="{esc(href)}"{rel if href.startswith("http") else ""}>{esc(label)}</a>'
        for label, url in locale["footer"]["links"]
        for href in (f"{hash_prefix}{url}" if hash_prefix and url.startswith("#") else url,)
    )


def render_cli(lines: list[str]) -> str:
    return "\n".join(re.sub(r"(--[a-z-]+)", r'<span class="flag">\1</span>', esc(line)) for line in lines)


def _json_ld(data: dict) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")


def json_ld(locale: dict, canonical: str) -> str:
    return _json_ld({
        "@context": "https://schema.org", "@type": "SoftwareApplication", "name": "OpenFocus",
        "applicationCategory": "MultimediaApplication", "operatingSystem": "Windows 10, Windows 11, macOS 13+",
        "description": locale["desc"], "url": canonical, "downloadUrl": RELEASE["windows_setup"],
        "inLanguage": locale["html_lang"], "license": "https://www.apache.org/licenses/LICENSE-2.0",
        "offers": {"@type": "Offer", "price": "0", "priceCurrency": "USD"}, "sameAs": [REPO],
    })


def page_context(locale: dict, canonical: str, suffix: str = "") -> dict:
    home_anchor = f"/{locale['path']}" if suffix else ""
    return {
        **flatten(locale), "css": (SITE / "style.css").read_text(encoding="utf-8"),
        "js": (SITE / "app.js").read_text(encoding="utf-8"), "canonical": esc(canonical),
        "alternates": render_alternates(locale, suffix), "origin": esc(ORIGIN), "repo": REPO,
        "manual": MANUAL[locale["code"]], "dl_windows": esc(RELEASE["windows_setup"]),
        "dl_macos": esc(RELEASE["macos_dmg"]), "home_anchor": home_anchor,
        "contributors_current": ' aria-current="page"' if suffix == "contributors/" else "",
        "dl_linux": f"{home_anchor}#download", "footer_links": render_footer_links(locale, home_anchor),
        "lang_menu": render_lang_menu(locale, suffix),
    }


def context_for(locale: dict) -> dict:
    canonical = f"{ORIGIN}/{locale['path']}"
    return {
        **page_context(locale, canonical), "jsonld": json_ld(locale, canonical),
        "stable_release": RELEASE["page"], "bench_link": BENCH_LINK, "cli_link": MANUAL[locale["code"]],
        "hero.title": esc_inline(locale["hero"]["title"]), "cli.note": esc_inline(locale["cli"]["note"]),
        "chips": render_chips(locale["hero"]["chips"]), "features": render_features(locale["why"]["features"]),
        "workflow_bullets": render_bullets(locale["workflow"]["bullets"]),
        "detail_bullets": render_bullets(locale["detail"]["bullets"]),
        "depth_bullets": render_bullets(locale["depth_section"]["bullets"]),
        "download_cards": render_downloads(locale), "cli_lines": render_cli(locale["cli"]["lines"]),
    }


def render(template: str, ctx: dict, page: str) -> str:
    missing = set()

    def replace(match: re.Match) -> str:
        if (key := match.group(1)) not in ctx:
            missing.add(key)
            return match.group(0)
        if not isinstance(value := ctx[key], str):
            raise TypeError(f"{page}: {key} is {type(value).__name__}, expected str")
        return value

    out = TOKEN.sub(replace, template)
    if missing:
        raise KeyError(f"{page}: unresolved placeholders: {', '.join(sorted(missing))}")
    return out


def render_page(layout: str, main: str, ctx: dict, page: str) -> str:
    return render(layout, {**ctx, "main": render(main, ctx, page)}, page)


def cover(image: Image.Image, width: int, height: int) -> Image.Image:
    ratio = max(width / image.width, height / image.height)
    resized = image.resize((max(1, round(image.width * ratio)), max(1, round(image.height * ratio))), Image.Resampling.LANCZOS)
    left, top = (resized.width - width) // 2, (resized.height - height) // 2
    return resized.crop((left, top, left + width, top + height))


def save_webp(source: Path, target: Path, width: int, quality: int = 84) -> None:
    image = Image.open(source)
    if image.width > width:
        image = image.resize((width, round(image.height * width / image.width)), Image.Resampling.LANCZOS)
    if image.mode not in ("RGB", "RGBA"):
        image = image.convert("RGBA" if "A" in image.getbands() else "RGB")
    image.save(target, "WEBP", quality=quality, method=6)


def build_assets() -> list[Path]:
    ASSETS.mkdir(parents=True, exist_ok=True)
    icon = Image.open(ROOT / "assets/OpenFocus.png").convert("RGBA")
    made = [ASSETS / "icon-192.png", ASSETS / "apple-touch-icon.png", DIST / "favicon.ico"]
    for size, path in ((192, made[0]), (180, made[1])):
        icon.resize((size, size), Image.Resampling.LANCZOS).save(path, optimize=True)
    icon.save(made[2], sizes=[(16, 16), (32, 32), (48, 48)])
    for src, dst, w, q in (
        ("assets/ui.png", "ui.webp", 1600, 86),
        ("assets/readme/method-comparison_poster.jpg", "method-comparison.webp", 1200, 84),
        ("assets/readme/retouch_poster.jpg", "retouch.webp", 1200, 84),
        ("assets/readme/depth_poster.jpg", "depth.webp", 1200, 84),
    ):
        save_webp(ROOT / src, ASSETS / dst, w, q)
        made.append(ASSETS / dst)
    shutil.copyfile(ROOT / "assets/benchmark.png", ASSETS / "benchmark.png")
    cover(Image.open(ROOT / "assets/ui.png").convert("RGB"), 1200, 630).save(
        ASSETS / "og.jpg", "JPEG", quality=86, optimize=True, progressive=True)
    return [*made, ASSETS / "benchmark.png", ASSETS / "og.jpg"]


def not_found(locale: dict, css: str) -> str:
    copy, zh = locale["notfound"], LOCALES["zh"]["notfound"]
    zh_body = f'<p class="lede" lang="zh-CN" style="margin:0 auto 30px;color:var(--ink2)">{esc(zh["body"])}</p>' if locale["code"] == "en" else ""
    zh_home = f'<a class="btn ghost" href="/zh/" lang="zh-CN">{esc(zh["home"])}</a>' if locale["code"] == "en" else ""
    return (
        f'<!doctype html>\n<html lang="{locale["html_lang"]}">\n<head>\n<meta charset="utf-8">\n'
        f'<meta name="viewport" content="width=device-width, initial-scale=1">\n<title>404 — OpenFocus</title>\n'
        f'<meta name="robots" content="noindex">\n<style>{css}</style>\n</head>\n<body>\n'
        f'<main class="wrap" style="padding:96px 0 120px;text-align:center">\n<p class="eyebrow">404</p>\n'
        f'<h2>{esc(copy["title"])}</h2>\n<p class="sub" style="margin-inline:auto">{esc(copy["body"])}</p>\n{zh_body}\n'
        f'<div class="cta" style="justify-content:center">\n<a class="btn" href="/{locale["path"]}">{esc(copy["home"])}</a>\n'
        f'{zh_home}\n</div>\n</main>\n</body>\n</html>\n'
    )


def load_contributors() -> list[dict]:
    data = json.loads((SITE / "contributors.json").read_text(encoding="utf-8"))
    excluded = {item.strip().lower() for item in data.get("excluded_authors", [])}
    contributors, seen = data.get("contributors", []), set()
    for person in contributors:
        if not (handle := str(person.get("handle", "")).strip()):
            raise ValueError("contributors.json: empty handle")
        lowered = handle.lower()
        if lowered in excluded or lowered.endswith("[bot]"):
            raise ValueError(f"contributors.json: excluded contributor {handle!r}")
        if lowered in seen:
            raise ValueError(f"contributors.json: duplicate contributor {handle!r}")
        seen.add(lowered)
        if not (entries := person.get("contributions") or []):
            raise ValueError(f"contributors.json: {handle!r} has no contributions")
        for entry in entries:
            int(entry["issue"])
            for field in ("version", "date", "en", "zh"):
                if not str(entry.get(field, "")).strip():
                    raise ValueError(f"contributors.json: missing {field} on issue #{entry.get('issue')}")
    return contributors


def render_contributor_items(entries: list[dict], locale: dict) -> str:
    page, code = locale["contributors_page"], locale["code"]
    text_code = "zh" if code == "zh" else "en"
    lang_attr = ' lang="en"' if text_code != code else ""
    out = []
    for entry in entries:
        ver, issue = str(entry["version"]).strip(), int(entry["issue"])
        ver_label = page["next_version"] if ver == "next" else ver
        ver_href = f"{REPO}/commits/main" if ver == "next" else f"{REPO}/releases/tag/{ver}"
        ver_cls = "contrib-ver is-next" if ver == "next" else "contrib-ver"
        out.append(
            f'<li class="contrib-item"><a class="{ver_cls}" href="{esc(ver_href)}" rel="noopener">{esc(ver_label)}</a>'
            f'<span class="contrib-text"{lang_attr}>{esc(str(entry[text_code]).strip())}</span>'
            f'<a class="contrib-issue" href="{REPO}/issues/{issue}" rel="noopener">#{issue}</a></li>'
        )
    return "".join(out)


def render_contributor_rows(contributors: list[dict], locale: dict) -> str:
    page, rows = locale["contributors_page"], []
    for person in contributors:
        entries = person["contributions"]
        body = f'<ul class="contrib-items">{render_contributor_items(entries[:3], locale)}</ul>'
        if tail := entries[3:]:
            body += (f'<details class="contrib-more"><summary>{esc(page["more_fmt"].format(n=len(tail)))}</summary>'
                     f'<ul class="contrib-items">{render_contributor_items(tail, locale)}</ul></details>')
        rows.append(
            f'<div class="contrib-row"><div class="contrib-who"><a class="contrib-handle" href="{esc(person["url"].strip())}" '
            f'rel="noopener">@{esc(person["handle"].strip())}</a><span class="contrib-tag">{esc(person.get("platform", "GitHub").strip())}</span>'
            f'</div><div class="contrib-changes">{body}</div></div>'
        )
    return "".join(rows)


def subpage_context(locale: dict, suffix: str, title: str, desc: str) -> dict:
    canonical = f"{ORIGIN}/{locale['path']}{suffix}"
    return {
        **page_context(locale, canonical, suffix), "title": esc(title), "desc": esc(desc),
        "jsonld": _json_ld({"@context": "https://schema.org", "@type": "WebPage", "name": title, "description": desc,
                            "url": canonical, "inLanguage": locale["html_lang"],
                            "isPartOf": {"@type": "WebSite", "name": "OpenFocus", "url": f"{ORIGIN}/"}}),
    }


def contributors_context_for(locale: dict, contributors: list[dict]) -> dict:
    copy = locale["contributors_page"]
    return {
        **subpage_context(locale, "contributors/", copy["title"], copy["desc"]),
        "contributors_stats": esc(copy["stats_fmt"].format(people=len(contributors), changes=sum(len(p["contributions"]) for p in contributors))),
        "contributor_rows": render_contributor_rows(contributors, locale),
    }


def main() -> int:
    shutil.rmtree(DIST, ignore_errors=True)
    ASSETS.mkdir(parents=True, exist_ok=True)
    layout = (SITE / "template.html").read_text(encoding="utf-8")
    templates = {s: (SITE / n).read_text(encoding="utf-8") for s, n in PAGE_TEMPLATES.items()}
    contributors, pages = load_contributors(), []
    for code, locale in LOCALES.items():
        privacy = locale["privacy"]
        contexts = {
            "": context_for(locale),
            "contributors/": contributors_context_for(locale, contributors),
            "privacy/": subpage_context(locale, "privacy/", f"{privacy['policy']} — OpenFocus", privacy["summary"]),
        }
        for suffix, ctx in contexts.items():
            page = render_page(layout, templates[suffix], ctx, f"{code}/{suffix}")
            target = DIST / locale["path"] / suffix / "index.html"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(page, encoding="utf-8", newline="\n")
            pages.append((target, len(page.encode("utf-8"))))
        (DIST / locale["path"] / "404.html").write_text(not_found(locale, contexts[""]["css"]), encoding="utf-8", newline="\n")

    assets = build_assets()
    for installer in ("install.sh", "install.ps1"):
        (DIST / installer).write_text((SITE / installer).read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
    shutil.copyfile(ROOT / "llms.txt", DIST / "llms.txt")
    today = date.today().isoformat()
    urls = "\n".join(f"  <url><loc>{esc(ORIGIN + '/' + loc['path'] + s)}</loc><lastmod>{today}</lastmod></url>"
                     for loc in LOCALES.values() for s in PAGE_TEMPLATES)
    page_headers = "".join(
        f"/{loc['path']}{s}\n  Cache-Control: public, max-age=0, must-revalidate\n"
        + ("  Vary: Accept-Language, Cookie\n" if code == "en" and s != "404.html" else "") + "\n"
        for code, loc in LOCALES.items() for s in (*PAGE_TEMPLATES, "404.html")
    )
    plain = "\n".join(f"/{f}\n  Content-Type: text/plain; charset=utf-8\n  Cache-Control: public, max-age=300\n"
                      for f in ("llms.txt", "install.sh", "install.ps1"))
    for name, text in (
        ("robots.txt", f"User-agent: *\nAllow: /\n\nSitemap: {ORIGIN}/sitemap.xml\n"),
        ("sitemap.xml", f'<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n{urls}\n</urlset>\n'),
        ("_headers", f"/*\n  X-Content-Type-Options: nosniff\n  Referrer-Policy: strict-origin-when-cross-origin\n  X-Frame-Options: DENY\n\n{page_headers}{plain}\n/assets/*\n  Cache-Control: public, max-age=86400\n"),
    ):
        (DIST / name).write_text(text, encoding="utf-8", newline="\n")

    print(f"origin: {ORIGIN}")
    for target, size in pages:
        print(f"  {target.relative_to(ROOT)}  {size:,} bytes")
    print(f"  {len(assets)} assets, {sum(a.stat().st_size for a in assets):,} bytes\n  dist: {DIST.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
