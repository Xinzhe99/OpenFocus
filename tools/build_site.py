"""Build the OpenFocus product site into site/dist.

Zero dependencies beyond Pillow (already a runtime dependency of the app).

    python tools/build_site.py
    SITE_ORIGIN=http://127.0.0.1:8788 python tools/build_site.py   # local preview

The default origin is https://openfocus.top; set SITE_ORIGIN to override the
canonical URLs, sitemap, Open Graph tags and installer commands.

The output is plain static files: localized home, contributor, privacy and 404 pages,
inlined CSS and JavaScript, optimised images, llms.txt, robots.txt, sitemap.xml and
_headers. See docs/WEBSITE_OPERATIONS.md for the production deployment configuration.
"""

from __future__ import annotations

import html
import json
import re
import shutil
import sys
from datetime import date
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
DIST = SITE / "dist"
ASSETS = DIST / "assets"

sys.path.insert(0, str(SITE))
from site_content import LOCALES, ORIGIN, RELEASE, REPO, MANUAL  # noqa: E402

BENCH_LINK = f"{REPO}/blob/main/tools/synthetic_benchmark.py"
PAGE_TEMPLATES = {
    "": "home_template.html",
    "contributors/": "contributors_template.html",
    "privacy/": "privacy_template.html",
}


def flatten(data: dict, prefix: str = "") -> dict:
    out = {}
    for key, value in data.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(flatten(value, f"{name}."))
        elif isinstance(value, str):
            out[name] = esc(value)
    return out


def esc(value: str) -> str:
    return html.escape(value, quote=True)


def esc_inline(value: str) -> str:
    return esc(value).replace("&lt;br&gt;", "<br>").replace(
        "&lt;code&gt;", "<code>"
    ).replace("&lt;/code&gt;", "</code>")


def render_features(features: list[dict]) -> str:
    return "".join(
        f"<div><h3>{esc(item['title'])}</h3><p>{esc_inline(item['body'])}</p></div>"
        for item in features
    )


def render_bullets(items: list[dict]) -> str:
    return "".join(
        f"<li><b>{esc(item['b'])}</b><span>{esc(item['t'])}</span></li>"
        for item in items
    )


def render_chips(chips: list[str]) -> str:
    return "".join(f"<li>{esc(chip)}</li>" for chip in chips)


def render_downloads(locale: dict) -> str:
    action = esc(locale["download"]["action"])
    cards = []
    for card in locale["download"]["cards"]:
        kind = esc(card["kind"])
        size = f" · {esc(card['size'])}" if card.get("size") else ""
        kind_attr = f' data-kind="{esc(card["kind_id"])}"' if card.get("kind_id") else ""
        cards.append(
            '<a class="plat" href="{url}"{kind_attr} rel="noopener">'
            "<b>{os}</b><span>{kind}{size}</span><i>{action} →</i></a>".format(
                url=esc(card["url"]),
                kind_attr=kind_attr,
                os=esc(card["os"]),
                kind=kind,
                size=size,
                action=action,
            )
        )
    return "".join(cards)


def render_lang_menu(current: dict, suffix: str = "") -> str:
    links = []
    for code, locale in LOCALES.items():
        href = esc(f"/{locale['path']}{suffix}?lang={code}")
        current_attr = ' aria-current="page"' if code == current["code"] else ""
        links.append(
            f'<a href="{href}" hreflang="{locale["html_lang"]}" lang="{locale["html_lang"]}"'
            f"{current_attr}>{esc(locale['switch_label'])}</a>"
        )
    return "".join(links)


def render_alternates(current: dict, suffix: str = "") -> str:
    origin = esc(ORIGIN)
    rows = [
        f'<link rel="alternate" hreflang="{locale["html_lang"]}" '
        f'href="{origin}/{locale["path"]}{suffix}">'
        for locale in LOCALES.values()
    ]
    rows.append(f'<link rel="alternate" hreflang="x-default" href="{origin}/{suffix}">')
    rows.extend(
        f'<meta property="og:locale:alternate" content="{locale["og_locale"]}">'
        for code, locale in LOCALES.items()
        if code != current["code"]
    )
    return "\n".join(rows)


def render_footer_links(locale: dict, hash_prefix: str = "") -> str:
    out = []
    for label, url in locale["footer"]["links"]:
        href = f"{hash_prefix}{url}" if hash_prefix and url.startswith("#") else url
        attrs = ' rel="noopener"' if href.startswith("http") else ""
        out.append(f'<a href="{esc(href)}"{attrs}>{esc(label)}</a>')
    return "".join(out)


def render_cli(lines: list[str]) -> str:
    out = []
    for line in lines:
        text = esc(line)
        text = re.sub(r"(--[a-z-]+)", r'<span class="flag">\1</span>', text)
        out.append(text)
    return "\n".join(out)


def json_ld(locale: dict, canonical: str) -> str:
    data = {
        "@context": "https://schema.org",
        "@type": "SoftwareApplication",
        "name": "OpenFocus",
        "applicationCategory": "MultimediaApplication",
        "operatingSystem": "Windows 10, Windows 11, macOS 13+",
        "description": locale["desc"],
        "url": canonical,
        "downloadUrl": RELEASE["windows_setup"],
        "inLanguage": locale["html_lang"],
        "license": "https://www.apache.org/licenses/LICENSE-2.0",
        "offers": {"@type": "Offer", "price": "0", "priceCurrency": "USD"},
        "sameAs": [REPO],
    }
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")


def page_context(locale: dict, canonical: str, suffix: str = "") -> dict:
    home_anchor = f"/{locale['path']}" if suffix else ""
    ctx = flatten(locale)
    ctx.update(
        {
            "css": (SITE / "style.css").read_text(encoding="utf-8"),
            "js": (SITE / "app.js").read_text(encoding="utf-8"),
            "canonical": esc(canonical),
            "alternates": render_alternates(locale, suffix),
            "origin": esc(ORIGIN),
            "repo": REPO,
            "manual": MANUAL[locale["code"]],
            "dl_windows": esc(RELEASE["windows_setup"]),
            "dl_macos": esc(RELEASE["macos_dmg"]),
            "home_anchor": home_anchor,
            "contributors_current": ' aria-current="page"' if suffix == "contributors/" else "",
            "dl_linux": f"{home_anchor}#download",
            "footer_links": render_footer_links(locale, home_anchor),
            "lang_menu": render_lang_menu(locale, suffix),
        }
    )
    return ctx


def context_for(locale: dict) -> dict:
    canonical = f"{ORIGIN}/{locale['path']}"
    ctx = page_context(locale, canonical)
    ctx.update(
        {
            "jsonld": json_ld(locale, canonical),
            "stable_release": RELEASE["page"],
            "bench_link": BENCH_LINK,
            "cli_link": MANUAL[locale["code"]],
            "hero.title": esc_inline(locale["hero"]["title"]),
            "cli.note": esc_inline(locale["cli"]["note"]),
            "chips": render_chips(locale["hero"]["chips"]),
            "features": render_features(locale["why"]["features"]),
            "workflow_bullets": render_bullets(locale["workflow"]["bullets"]),
            "detail_bullets": render_bullets(locale["detail"]["bullets"]),
            "depth_bullets": render_bullets(locale["depth_section"]["bullets"]),
            "download_cards": render_downloads(locale),
            "cli_lines": render_cli(locale["cli"]["lines"]),
        }
    )
    return ctx


TOKEN = re.compile(r"\{\{\s*([a-zA-Z0-9_.]+)\s*\}\}")


def render(template: str, ctx: dict, page: str) -> str:
    missing = set()

    def replace(match: re.Match) -> str:
        key = match.group(1)
        if key not in ctx:
            missing.add(key)
            return match.group(0)
        value = ctx[key]
        if not isinstance(value, str):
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
    resized = image.resize(
        (max(1, round(image.width * ratio)), max(1, round(image.height * ratio))),
        Image.Resampling.LANCZOS,
    )
    left = (resized.width - width) // 2
    top = (resized.height - height) // 2
    return resized.crop((left, top, left + width, top + height))


def save_webp(source: Path, target: Path, width: int, quality: int = 84) -> None:
    image = Image.open(source)
    if image.width > width:
        height = round(image.height * width / image.width)
        image = image.resize((width, height), Image.Resampling.LANCZOS)
    if image.mode not in ("RGB", "RGBA"):
        image = image.convert("RGBA" if "A" in image.getbands() else "RGB")
    image.save(target, "WEBP", quality=quality, method=6)


def build_assets() -> list[Path]:
    ASSETS.mkdir(parents=True, exist_ok=True)
    made: list[Path] = []

    icon = Image.open(ROOT / "assets/OpenFocus.png").convert("RGBA")
    icon.resize((192, 192), Image.Resampling.LANCZOS).save(ASSETS / "icon-192.png", optimize=True)
    icon.resize((180, 180), Image.Resampling.LANCZOS).save(
        ASSETS / "apple-touch-icon.png", optimize=True
    )
    icon.save(DIST / "favicon.ico", sizes=[(16, 16), (32, 32), (48, 48)])
    made += [ASSETS / "icon-192.png", ASSETS / "apple-touch-icon.png", DIST / "favicon.ico"]

    save_webp(ROOT / "assets/ui.png", ASSETS / "ui.webp", 1600, 86)
    save_webp(ROOT / "assets/readme/method-comparison_poster.jpg",
              ASSETS / "method-comparison.webp", 1200)
    save_webp(ROOT / "assets/readme/retouch_poster.jpg", ASSETS / "retouch.webp", 1200)
    save_webp(ROOT / "assets/readme/depth_poster.jpg", ASSETS / "depth.webp", 1200)
    shutil.copyfile(ROOT / "assets/benchmark.png", ASSETS / "benchmark.png")
    made += [ASSETS / "ui.webp", ASSETS / "method-comparison.webp",
             ASSETS / "retouch.webp", ASSETS / "depth.webp", ASSETS / "benchmark.png"]

    og = cover(Image.open(ROOT / "assets/ui.png").convert("RGB"), 1200, 630)
    og.save(ASSETS / "og.jpg", "JPEG", quality=86, optimize=True, progressive=True)
    made.append(ASSETS / "og.jpg")
    return made


def not_found(locale: dict, css: str) -> str:
    copy = locale["notfound"]
    zh = LOCALES["zh"]["notfound"]
    chinese_body = chinese_home = ""
    if locale["code"] == "en":
        chinese_body = (
            '<p class="lede" lang="zh-CN" style="margin:0 auto 30px;color:var(--ink2)">'
            f"{esc(zh['body'])}</p>"
        )
        chinese_home = f'<a class="btn ghost" href="/zh/" lang="zh-CN">{esc(zh["home"])}</a>'
    return f"""<!doctype html>
<html lang="{locale['html_lang']}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>404 — OpenFocus</title>
<meta name="robots" content="noindex">
<style>{css}</style>
</head>
<body>
<main class="wrap" style="padding:96px 0 120px;text-align:center">
<p class="eyebrow">404</p>
<h2>{esc(copy['title'])}</h2>
<p class="sub" style="margin-inline:auto">{esc(copy['body'])}</p>
{chinese_body}
<div class="cta" style="justify-content:center">
<a class="btn" href="/{locale['path']}">{esc(copy['home'])}</a>
{chinese_home}
</div>
</main>
</body>
</html>
"""


def load_contributors() -> list[dict]:
    data = json.loads((SITE / "contributors.json").read_text(encoding="utf-8"))
    excluded = {item.strip().lower() for item in data.get("excluded_authors", [])}
    contributors = data.get("contributors", [])
    seen_handles = set()
    for person in contributors:
        handle = str(person.get("handle", "")).strip()
        if not handle:
            raise ValueError("contributors.json: empty handle")
        lowered = handle.lower()
        if lowered in excluded or lowered.endswith("[bot]"):
            raise ValueError(f"contributors.json: excluded contributor {handle!r}")
        if lowered in seen_handles:
            raise ValueError(f"contributors.json: duplicate contributor {handle!r}")
        seen_handles.add(lowered)
        entries = person.get("contributions") or []
        if not entries:
            raise ValueError(f"contributors.json: {handle!r} has no contributions")
        for entry in entries:
            int(entry["issue"])
            for field in ("version", "date", "en", "zh"):
                if not str(entry.get(field, "")).strip():
                    raise ValueError(f"contributors.json: missing {field} on issue #{entry.get('issue')}")
    return contributors


def render_contributor_items(entries: list[dict], locale: dict) -> str:
    page = locale["contributors_page"]
    code = locale["code"]
    text_code = "zh" if code == "zh" else "en"
    lang_attr = ' lang="en"' if text_code != code else ""
    out = []
    for entry in entries:
        ver = str(entry["version"]).strip()
        issue = int(entry["issue"])
        if ver == "next":
            ver_label = page["next_version"]
            ver_href = f"{REPO}/commits/main"
            ver_cls = "contrib-ver is-next"
        else:
            ver_label = ver
            ver_href = f"{REPO}/releases/tag/{ver}"
            ver_cls = "contrib-ver"
        text = str(entry[text_code]).strip()
        out.append(
            '<li class="contrib-item">'
            f'<a class="{ver_cls}" href="{esc(ver_href)}" rel="noopener">{esc(ver_label)}</a>'
            f'<span class="contrib-text"{lang_attr}>{esc(text)}</span>'
            f'<a class="contrib-issue" href="{REPO}/issues/{issue}" rel="noopener">#{issue}</a>'
            "</li>"
        )
    return "".join(out)


def render_contributor_rows(contributors: list[dict], locale: dict) -> str:
    page = locale["contributors_page"]
    rows = []
    for person in contributors:
        handle = esc(person["handle"].strip())
        platform = esc(person.get("platform", "GitHub").strip())
        profile = esc(person["url"].strip())
        entries = person["contributions"]
        head = entries[:3]
        tail = entries[3:]
        body = f'<ul class="contrib-items">{render_contributor_items(head, locale)}</ul>'
        if tail:
            more = esc(page["more_fmt"].format(n=len(tail)))
            body += (
                f'<details class="contrib-more"><summary>{more}</summary>'
                f'<ul class="contrib-items">{render_contributor_items(tail, locale)}</ul>'
                "</details>"
            )
        rows.append(
            '<div class="contrib-row">'
            '<div class="contrib-who">'
            f'<a class="contrib-handle" href="{profile}" rel="noopener">@{handle}</a>'
            f'<span class="contrib-tag">{platform}</span>'
            "</div>"
            f'<div class="contrib-changes">{body}</div>'
            "</div>"
        )
    return "".join(rows)


def subpage_context(locale: dict, suffix: str, title: str, desc: str) -> dict:
    canonical = f"{ORIGIN}/{locale['path']}{suffix}"
    data = {
        "@context": "https://schema.org",
        "@type": "WebPage",
        "name": title,
        "description": desc,
        "url": canonical,
        "inLanguage": locale["html_lang"],
        "isPartOf": {"@type": "WebSite", "name": "OpenFocus", "url": f"{ORIGIN}/"},
    }
    ctx = page_context(locale, canonical, suffix)
    ctx.update(
        title=esc(title),
        desc=esc(desc),
        jsonld=json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c"),
    )
    return ctx


def contributors_context_for(locale: dict, contributors: list[dict]) -> dict:
    copy = locale["contributors_page"]
    ctx = subpage_context(locale, "contributors/", copy["title"], copy["desc"])
    total_changes = sum(len(person["contributions"]) for person in contributors)
    ctx.update(
        {
            "contributors_stats": esc(
                locale["contributors_page"]["stats_fmt"].format(
                    people=len(contributors),
                    changes=total_changes,
                )
            ),
            "contributor_rows": render_contributor_rows(contributors, locale),
        }
    )
    return ctx


def main() -> int:
    shutil.rmtree(DIST, ignore_errors=True)
    ASSETS.mkdir(parents=True, exist_ok=True)
    layout = (SITE / "template.html").read_text(encoding="utf-8")
    templates = {
        suffix: (SITE / name).read_text(encoding="utf-8")
        for suffix, name in PAGE_TEMPLATES.items()
    }
    contributors = load_contributors()

    pages = []
    for code, locale in LOCALES.items():
        privacy = locale["privacy"]
        contexts = {
            "": context_for(locale),
            "contributors/": contributors_context_for(locale, contributors),
            "privacy/": subpage_context(
                locale, "privacy/", f"{privacy['policy']} — OpenFocus", privacy["summary"],
            ),
        }
        for suffix, ctx in contexts.items():
            page = render_page(layout, templates[suffix], ctx, f"{code}/{suffix}")
            target = DIST / locale["path"] / suffix / "index.html"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(page, encoding="utf-8", newline="\n")
            pages.append((target, len(page.encode("utf-8"))))

        (DIST / locale["path"] / "404.html").write_text(
            not_found(locale, contexts[""]["css"]), encoding="utf-8", newline="\n",
        )

    assets = build_assets()

    for installer in ("install.sh", "install.ps1"):
        text = (SITE / installer).read_text(encoding="utf-8")
        (DIST / installer).write_text(text, encoding="utf-8", newline="\n")

    shutil.copyfile(ROOT / "llms.txt", DIST / "llms.txt")

    (DIST / "robots.txt").write_text(
        f"User-agent: *\nAllow: /\n\nSitemap: {ORIGIN}/sitemap.xml\n",
        encoding="utf-8", newline="\n",
    )
    sitemap_entries = [
        f"{ORIGIN}/{locale['path']}{suffix}"
        for locale in LOCALES.values()
        for suffix in PAGE_TEMPLATES
    ]
    urls = "\n".join(
        f"  <url><loc>{esc(loc)}</loc>"
        f"<lastmod>{date.today().isoformat()}</lastmod></url>"
        for loc in sitemap_entries
    )
    (DIST / "sitemap.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        f"{urls}\n</urlset>\n",
        encoding="utf-8", newline="\n",
    )
    page_headers = "".join(
        f"/{locale['path']}{suffix}\n"
        "  Cache-Control: public, max-age=0, must-revalidate\n"
        + ("  Vary: Accept-Language, Cookie\n" if code == "en" and suffix != "404.html" else "")
        + "\n"
        for code, locale in LOCALES.items()
        for suffix in (*PAGE_TEMPLATES, "404.html")
    )
    (DIST / "_headers").write_text(
        "/*\n"
        "  X-Content-Type-Options: nosniff\n"
        "  Referrer-Policy: strict-origin-when-cross-origin\n"
        "  X-Frame-Options: DENY\n"
        "\n"
        f"{page_headers}"
        "/llms.txt\n"
        "  Content-Type: text/plain; charset=utf-8\n"
        "  Cache-Control: public, max-age=300\n"
        "\n"
        "/install.sh\n"
        "  Content-Type: text/plain; charset=utf-8\n"
        "  Cache-Control: public, max-age=300\n"
        "\n"
        "/install.ps1\n"
        "  Content-Type: text/plain; charset=utf-8\n"
        "  Cache-Control: public, max-age=300\n"
        "\n"
        "/assets/*\n"
        "  Cache-Control: public, max-age=86400\n",
        encoding="utf-8", newline="\n",
    )

    print(f"origin: {ORIGIN}")
    for target, size in pages:
        print(f"  {target.relative_to(ROOT)}  {size:,} bytes")
    print(f"  {len(assets)} assets, {sum(a.stat().st_size for a in assets):,} bytes")
    print(f"  dist: {DIST.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
