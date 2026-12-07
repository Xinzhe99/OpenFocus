"""Render the OpenFocus launch film entirely in code."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent.parent
SHOTS = ROOT / "assets" / "readme"
W, H, FPS = 1920, 1080, 30
BG, INK, MUTED = (8, 10, 14), (240, 244, 250), (136, 148, 166)
ACCENT, GOLD, GREEN = (47, 129, 247), (227, 179, 65), (63, 185, 80)
FONT_BOLD, FONT_REG = "C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/arial.ttf"
FONT_MONO, FONT_MONO_R = "C:/Windows/Fonts/consolab.ttf", "C:/Windows/Fonts/consola.ttf"
_fonts: dict[tuple[str, int], ImageFont.FreeTypeFont] = {}


def clamp(v, lo=0.0, hi=1.0):
    return lo if v < lo else hi if v > hi else v


def ease_out(t):
    return 1 - (1 - clamp(t)) ** 3


def ease_in_out(t):
    t = clamp(t)
    return 4 * t ** 3 if t < 0.5 else 1 - (-2 * t + 2) ** 3 / 2


def ease_out_expo(t):
    return 1.0 if (t := clamp(t)) >= 1 else 1 - 2 ** (-10 * t)


def smooth(t):
    return (t := clamp(t)) * t * (3 - 2 * t)


def mix(a, b, t):
    return a + (b - a) * t


def mixc(c1, c2, t):
    return tuple(int(round(mix(a, b, clamp(t)))) for a, b in zip(c1, c2))


def font(path: str, size: int):
    return _fonts.setdefault((path, size), ImageFont.truetype(path, size) if (path, size) not in _fonts else _fonts[(path, size)])


def with_alpha(img: Image.Image, factor: float) -> Image.Image:
    out = img.copy()
    out.putalpha(out.getchannel("A").point(lambda v: int(v * factor)))
    return out


def text_tracked(draw, xy, text, fnt, fill, tracking=0.0):
    x, y = xy
    for ch in text:
        draw.text((x, y), ch, font=fnt, fill=fill, anchor="lm")
        x += fnt.getlength(ch) + tracking
    return x - xy[0]


def text_width(fnt, text, tracking=0.0):
    return sum(fnt.getlength(c) for c in text) + tracking * max(0, len(text) - 1)


def _blank():
    return Image.new("RGBA", (W, H), (0, 0, 0, 0))


def radial_glow(size, color, radius_ratio=0.5, strength=1.0):
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt((xx - w / 2) ** 2 + (yy - h / 2) ** 2)
    sigma = max(1.0, min(w, h) * radius_ratio)
    edge = 0.5 * (1.0 + np.cos(np.pi * np.clip(r / (min(w, h) / 2.0), 0, 1)))
    alpha = (np.clip(np.exp(-(r ** 2) / (2 * sigma ** 2)) * strength * edge, 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(np.dstack([np.broadcast_to(np.array(color, np.uint8), (h, w, 3)), alpha]), "RGBA")


def rounded_panel(size, radius=18, fill=(18, 22, 30, 235), border=(255, 255, 255, 34), border_w=2):
    img = Image.new("RGBA", size, (0, 0, 0, 0))
    ImageDraw.Draw(img).rounded_rectangle([0, 0, size[0] - 1, size[1] - 1], radius=radius, fill=fill, outline=border, width=border_w)
    return img


def frame_card(frame: Image.Image, radius=18) -> Image.Image:
    card = rounded_panel((frame.width + 8, frame.height + 8), radius, fill=(16, 20, 28, 255), border=(255, 255, 255, 40))
    card.alpha_composite(frame.convert("RGBA"), (4, 4))
    return card


def vignette(size, strength=0.55):
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2) / math.sqrt(2)
    alpha = (np.clip((r ** 2.2) * strength, 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(np.dstack([np.zeros((h, w, 3), np.uint8), alpha]), "RGBA")


def make_grain(size, seed=7, amount=7):
    n = np.random.default_rng(seed).normal(0, amount, (size[1], size[0], 1)).repeat(3, axis=2)
    rgb = np.clip(np.full((size[1], size[0], 3), 128, np.float32) + n, 0, 255).astype(np.uint8)
    return Image.fromarray(np.dstack([rgb, np.full((size[1], size[0], 1), 26, np.uint8)]), "RGBA")


def paste_center(base, img, center):
    base.alpha_composite(img, (int(center[0] - img.width / 2), int(center[1] - img.height / 2)))


def fit(img: Image.Image, box_w: int, box_h: int) -> Image.Image:
    scale = min(box_w / img.width, box_h / img.height)
    return img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))), Image.LANCZOS)


def shadowed(img, blur=26, opacity=150, offset=(0, 18)):
    pad = blur * 2
    canvas = Image.new("RGBA", (img.width + pad * 2, img.height + pad * 2), (0, 0, 0, 0))
    sil = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    sil.paste((0, 0, 0, opacity), (pad + offset[0], pad + offset[1], pad + offset[0] + img.width, pad + offset[1] + img.height))
    canvas = Image.alpha_composite(canvas, sil.filter(ImageFilter.GaussianBlur(blur)))
    canvas.alpha_composite(img, (pad, pad))
    return canvas


def load_stack_frames(stack, width=1180):
    paths = sorted(stack.glob("*.jpg"), key=lambda p: (0, int(p.stem)) if p.stem.isdigit() else (1, p.name))
    if not paths:
        raise ValueError(f"No JPG source frames found in {stack}")
    return [fit(Image.open(p).convert("RGB"), width, int(width * 1.4)) for p in paths]


def sharpen_mask(img: Image.Image) -> np.ndarray:
    pad = np.pad(np.asarray(img.convert("L"), np.float32), 2, mode="edge")
    lap = -4 * pad[2:-2, 2:-2] + pad[1:-3, 2:-2] + pad[3:-1, 2:-2] + pad[2:-2, 1:-3] + pad[2:-2, 3:-1]
    k, (h, w) = 9, lap.shape
    cum = np.pad(np.cumsum(np.cumsum(np.abs(lap), axis=0), axis=1), ((1, 0), (1, 0)))
    ys, xs = np.arange(h), np.arange(w)
    y0, y1, x0, x1 = np.clip(ys - k // 2, 0, h), np.clip(ys + k // 2 + 1, 0, h), np.clip(xs - k // 2, 0, w), np.clip(xs + k // 2 + 1, 0, w)
    return (cum[np.ix_(y1, x1)] - cum[np.ix_(y0, x1)] - cum[np.ix_(y1, x0)] + cum[np.ix_(y0, x0)]) / ((y1 - y0)[:, None] * (x1 - x0)[None, :] + 1e-6)


def fuse_stack(frames):
    pick = np.stack([sharpen_mask(f) for f in frames]).argmax(axis=0)
    stack = np.stack([np.asarray(f.convert("RGB")) for f in frames])
    h, w = pick.shape
    return Image.fromarray(stack[pick, np.arange(h)[:, None], np.arange(w)[None, :]].astype(np.uint8))


def load_gif_frames(path, width, limit=None):
    im = Image.open(path)
    n = getattr(im, "n_frames", 1)
    step = max(1, n // limit) if limit and n > limit else 1
    out = []
    for i in range(0, n, step):
        im.seek(i)
        out.append(fit(im.convert("RGB"), width, width))
    return out


def synth_audio(duration, path):
    sr, n = 48000, int(duration * 48000)
    left, right = np.zeros(n, np.float32), np.zeros(n, np.float32)

    def note(freq, start, length, amp, detune=0.0, shape=0.0):
        if (i1 := min(n, int((start + length) * sr))) <= (i0 := int(start * sr)):
            return
        tt = np.arange(i1 - i0) / sr
        env = np.minimum(1.0, tt / 0.08) * np.exp(-tt / (length * 0.55)) * np.clip((length - tt) / 0.25, 0, 1)
        wl, wr = np.sin(2 * np.pi * freq * tt), np.sin(2 * np.pi * (freq * (1 + detune)) * tt)
        if shape:
            wl = wl + shape * np.sin(4 * np.pi * freq * tt) * 0.35
            wr = wr + shape * np.sin(4 * np.pi * (freq * (1 + detune)) * tt) * 0.35
        left[i0:i1] += amp * env * wl
        right[i0:i1] += amp * env * wr

    for start, length, freqs in (
        (0.0, 4.2, [110.0, 164.81, 220.0, 329.63]), (3.8, 4.4, [110.0, 164.81, 261.63, 329.63]),
        (7.6, 5.6, [98.0, 146.83, 196.0, 293.66]), (12.6, 6.2, [110.0, 164.81, 246.94, 329.63]),
        (18.2, 7.4, [87.31, 130.81, 174.61, 261.63]), (25.0, 5.0, [98.0, 146.83, 220.0, 293.66]),
        (29.4, 4.6, [110.0, 164.81, 246.94, 329.63]), (33.6, 4.0, [146.83, 220.0, 293.66, 440.0]),
    ):
        for k, f in enumerate(freqs):
            note(f, start, length, 0.075 / (1 + 0.35 * k), detune=0.0022 * (k + 1), shape=0.5 if k < 2 else 0.0)
    for beat_i in range(int(duration - 1)):
        note(55.0, float(beat_i), 0.42, 0.10, detune=0.004)
    rng = np.random.default_rng(3)
    for start in (3.4, 7.2, 12.2, 18.0, 24.8, 29.2, 33.4):
        if (i1 := min(n, int((start + 0.75) * sr))) <= (i0 := int(start * sr)):
            continue
        seg, alpha = rng.normal(0, 1, i1 - i0).astype(np.float32), np.linspace(0.55, 0.05, i1 - i0)
        out, prev = np.empty_like(seg), 0.0
        for i in range(seg.size):
            out[i] = prev = prev + alpha[i] * (seg[i] - prev)
        env = np.exp(-np.arange(i1 - i0) / (0.22 * sr))
        left[i0:i1] += 0.16 * env * out
        right[i0:i1] += 0.16 * env * out[::-1]
    for k, f in enumerate((587.33, 880.0, 1174.66)):
        note(f, duration - 3.4, 3.2, 0.045 / (1 + k), detune=0.003, shape=0.2)

    stacked = np.stack([left, right], axis=1)
    mixdown = stacked / (float(np.max(np.abs(stacked))) or 1.0) * 0.82
    fade = int(0.35 * sr)
    mixdown[:fade] *= np.linspace(0, 1, fade)[:, None]
    mixdown[-int(1.2 * sr):] *= np.linspace(1, 0, int(1.2 * sr))[:, None]
    with wave.open(str(path), "wb") as fh:
        fh.setnchannels(2)
        fh.setsampwidth(2)
        fh.setframerate(sr)
        fh.writeframes((mixdown * 32767).astype(np.int16).tobytes())


class Film:
    def __init__(self, stack):
        self.stack = load_stack_frames(stack, 1180)
        self.fused = fuse_stack(self.stack)
        self.logo = fit(Image.open(ROOT / "assets" / "OpenFocus.png").convert("RGBA"), 460, 460)
        self.glow = radial_glow((1900, 1900), (34, 74, 132), 0.34, 0.42)
        self.glow_gold = radial_glow((1900, 1900), (128, 104, 44), 0.30, 0.17)
        self.vig, self.grain = vignette((W, H), 0.62), [make_grain((W, H), seed=s) for s in (11, 12, 13)]
        for attr, fname, w, lim in (
            ("compare", "method-comparison.gif", 1180, 48), ("depth", "depth.gif", 760, 36),
            ("retouch", "retouch.gif", 900, 36), ("batch", "batch.gif", 760, 30),
            ("scalebar", "overlays.gif", 760, 30), ("wipe", "wipe.gif", 1100, 40),
        ):
            setattr(self, attr, load_gif_frames(SHOTS / fname, w, limit=lim))

    def background(self, t):
        base = Image.new("RGBA", (W, H), BG + (255,))
        d = ImageDraw.Draw(base)
        for i in range(3):
            cx, cy, r = W * (0.2 + 0.3 * i) + math.sin(t * 0.22 + i) * 120, H * (0.3 + 0.2 * i) + math.cos(t * 0.18 + i * 1.7) * 90, 620 - i * 120
            d.ellipse([cx - r, cy - r, cx + r, cy + r],
                      fill=(int(ACCENT[0] * 0.5), int(ACCENT[1] * 0.5), int(ACCENT[2] * 0.6), max(0, int(10 + 4 * math.sin(t * 0.5 + i)))))
        return base.filter(ImageFilter.GaussianBlur(70))

    def scene_logo(self, lt):
        img, p = _blank(), ease_out_expo(clamp(lt / 1.5))
        paste_center(img, with_alpha(self.glow, mix(0.45, 1.0, ease_out(clamp(lt / 1.4)))), (W / 2, H / 2 - 40))
        size = mix(0.72, 1.0, p)
        paste_center(img, with_alpha(self.logo.resize((int(self.logo.width * size), int(self.logo.height * size)), Image.LANCZOS),
                                     ease_out(clamp(lt / 1.1))), (W / 2, H / 2 - 40 - (1 - p) * 40))
        d = ImageDraw.Draw(img)
        for thr, dur, fnt, text, tr, y_off, col, amax in (
            (0.55, 1.1, font(FONT_BOLD, 92), "OpenFocus", None, 168, INK, 255),
            (1.5, 1.0, font(FONT_REG, 30), "OPEN-SOURCE  ·  MULTI-FOCUS  FUSION", 7, 246, MUTED, 230),
        ):
            if lt > thr:
                q = ease_out(clamp((lt - thr) / dur))
                track = mix(26, 3, q) if tr is None else tr
                text_tracked(d, (W / 2 - text_width(fnt, text, track) / 2, H / 2 + y_off), text, fnt, col + (int(amax * q),), track)
        return img

    def scene_tagline(self, lt):
        img, f, y0 = _blank(), font(FONT_BOLD, 74), H / 2 - 60
        d = ImageDraw.Draw(img)
        for delay, text, dy, col in ((0.0, "Every focus plane.", 0, INK), (0.42, "One all-in-focus image.", 96, mixc(MUTED, GOLD, 0.55))):
            if (q := ease_out(clamp((lt - delay) / 0.9))) > 0:
                d.text((W / 2, y0 + dy), text, font=f, fill=col + (int(255 * q),), anchor="mm")
        if (q3 := ease_out(clamp((lt - 0.9) / 0.7))) > 0:
            d.rectangle([W / 2 - 210 * q3, y0 + 168, W / 2 + 210 * q3, y0 + 171], fill=ACCENT + (int(190 * q3),))
        return img

    def scene_stack(self, lt):
        img, pw, ph = _blank(), 1120, 760
        px, py, idx_f = W / 2 - (pw + 8) / 2, H / 2 - (ph + 8) / 2 + 40, clamp(lt / 3.4) * (len(self.stack) - 1)
        i0 = int(math.floor(idx_f))
        a, b = self.stack[i0], self.stack[min(len(self.stack) - 1, i0 + 1)]
        frame = Image.blend(a, b, smooth(idx_f - i0)) if a.size == b.size else a
        if (wipe := clamp((lt - 3.4) / 2.0)) > 0:
            mask = Image.new("L", frame.size, 0)
            ImageDraw.Draw(mask).rectangle([int(frame.width * (1 - ease_in_out(wipe))), 0, frame.width, frame.height], fill=255)
            frame = Image.composite(self.fused.resize(frame.size, Image.LANCZOS), frame, mask)
        inner = frame.resize((pw, ph), Image.LANCZOS).convert("RGBA").filter(ImageFilter.GaussianBlur(0.3))
        img.alpha_composite(shadowed(frame_card(inner, 20), 34, 160, (0, 26)), (int(px), int(py)))
        d = ImageDraw.Draw(img)
        label, col = (f"FRAME {i0 + 1:02d} / 09", MUTED) if wipe < 0.5 else ("ALL-IN-FOCUS RESULT", mixc(MUTED, GREEN, clamp((wipe - 0.5) * 3)))
        d.text((px + 22, py + ph + 34), label, font=font(FONT_MONO, 24), fill=col + (235,))
        if wipe < 0.35:
            q, x0, span = clamp(lt / 3.4), px + 22, pw - 44
            d.rectangle([x0, py + ph + 74, x0 + span, py + ph + 76], fill=(255, 255, 255, 26))
            d.rectangle([x0, py + ph + 73, x0 + span * q, py + ph + 77], fill=ACCENT + (220,))
            d.ellipse([x0 + span * q - 6, py + ph + 69, x0 + span * q + 6, py + ph + 81], fill=INK + (240,))
        return img

    def scene_methods(self, lt):
        img, q = _blank(), ease_out(clamp(lt / 0.9))
        card = frame_card(fit(self.compare[int(clamp(lt / 5.0) * (len(self.compare) - 1))], 1620, 900))
        sc = mix(0.97, 1.0, q)
        card = card.resize((int(card.width * sc), int(card.height * sc)), Image.LANCZOS)
        paste_center(img, shadowed(with_alpha(card, q) if q < 1 else card, 32, 150, (0, 24)), (W / 2, H / 2 + 30))
        return img

    def scene_features(self, lt, total=7.4):
        img = _blank()
        items = ((self.depth, "DEPTH MAP & 3D", "focus position per pixel"),
                 (self.retouch, "SOURCE-LOCKED RETOUCH", "paint from the frames that made it"),
                 (self.batch, "BATCH PROCESSING", "one folder per stack"))
        per = total / len(items)
        for i, (frames, title, sub) in enumerate(items):
            if (local := lt - i * per) < 0 or local > per + 0.6:
                continue
            enter, exit_p = ease_out(clamp(local / 0.65)), ease_in_out(clamp((local - (per - 0.45)) / 0.6))
            if (alpha := enter * (1 - exit_p)) <= 0.01:
                continue
            card = with_alpha(frame_card(fit(frames[int(clamp(local / max(0.01, per - 0.5)) * (len(frames) - 1))], 880, 620)), alpha)
            paste_center(img, shadowed(card, 30, 140, (0, 22)), (W / 2 + 210 + (1 - enter - exit_p) * 90, H / 2 + 40))
            d, ta = ImageDraw.Draw(img), int(255 * alpha)
            d.text((150, H / 2 - 60), title, font=font(FONT_BOLD, 40), fill=INK + (ta,))
            d.text((150, H / 2 + 2), sub, font=font(FONT_REG, 28), fill=MUTED + (ta,))
            d.rectangle([150, H / 2 - 104, 204, H / 2 - 100], fill=ACCENT + (ta,))
        return img

    def scene_stats(self, lt):
        img, f_num, f_lab, span = _blank(), font(FONT_BOLD, 132), font(FONT_BOLD, 21), W - 300
        d = ImageDraw.Draw(img)
        stats = (("8", "FUSION METHODS"), ("16", "BIT END TO END"), ("12", "UI LANGUAGES"), ("0", "COST · MIT"))
        for i, (num, lab) in enumerate(stats):
            if (q := ease_out_expo(clamp((lt - (start := i * 0.34)) / 0.9))) <= 0:
                continue
            cx, rise, a = 150 + span * (i + 0.5) / len(stats), (1 - q) * 44, int(255 * clamp((lt - start) / 0.5))
            d.text((cx, H / 2 - 10 + rise), num, font=f_num, fill=INK + (a,), anchor="mm")
            text_tracked(d, (cx - text_width(f_lab, lab, 4) / 2, H / 2 + 92 + rise), lab, f_lab, MUTED + (a,), 4)
            if i < len(stats) - 1:
                x_div = 150 + span * (i + 1) / len(stats)
                d.rectangle([x_div - 1, H / 2 - 90, x_div, H / 2 + 110], fill=(255, 255, 255, int(26 * q)))
        return img

    def scene_cli(self, lt):
        img = _blank()
        card = rounded_panel((1180, 460), 16, fill=(13, 16, 22, 246), border=(255, 255, 255, 38))
        d = ImageDraw.Draw(card)
        for i, col in enumerate(((255, 95, 86), (255, 189, 46), (39, 201, 63))):
            d.ellipse([24 + i * 26, 22, 38 + i * 26, 36], fill=col + (230,))
        lines = (
            ("$ ", "pip install openfocus", 0.35),
            ("", "Installing collected packages: torch, opencv-python-headless, ...", 1.0),
            ("", "Successfully installed openfocus-1.68.1", 1.75),
            ("$ ", "openfocus -i ./stack -o fused.tif -m stackmffv3", 2.35),
            ("", "Aligning 9 frames (ECC) .......... done", 2.95),
            ("", "Fusing 1190x790  tiled 2/2 ....... done  5.7s", 3.3),
            ("", "Wrote fused.tif  (16-bit, 1200x797)", 3.6),
        )
        fm, y, caret_x = font(FONT_MONO_R, 25), 84, 44.0
        for prompt, body, start in lines:
            if (local := lt - start) < 0:
                break
            shown, x = body[:max(0, min(len(body), int(local / 0.014)))], 44.0
            if prompt:
                d.text((x, y), prompt, font=fm, fill=GREEN + (255,))
                x += fm.getlength(prompt)
            d.text((x, y), shown, font=fm, fill=(INK if prompt else MUTED) + (240,))
            caret_x, y = x + fm.getlength(shown), y + 46
        if int(lt * 2.2) % 2 == 0 and y > 84:
            d.rectangle([caret_x + 3, y - 74, caret_x + 15, y - 32], fill=INK + (200,))
        paste_center(img, shadowed(with_alpha(card, ease_out(clamp(lt / 0.7))), 30, 160, (0, 22)), (W / 2, H / 2 + 10))
        return img

    def scene_end(self, lt):
        img, q = _blank(), ease_out(clamp(lt / 0.9))
        paste_center(img, with_alpha(self.glow_gold, 190 * q / 255), (W / 2, H / 2 - 20))
        paste_center(img, with_alpha(self.logo.resize((190, 190), Image.LANCZOS), q), (W / 2, H / 2 - 190))
        d = ImageDraw.Draw(img)
        for delay, fnt, text, dy, col, amax in (
            (0.0, font(FONT_BOLD, 68), "OpenFocus", -40, INK, 255),
            (0.35, font(FONT_REG, 31), "Free. Open source. MIT.", 30, (206, 214, 226), 250),
            (0.7, font(FONT_BOLD, 34), "github.com/Xinzhe99/OpenFocus", 106, ACCENT, 255),
            (1.1, font(FONT_REG, 25), "Windows 10/11  ·  macOS Apple Silicon  ·  pip install openfocus", 168, (158, 170, 188), 250),
        ):
            if (p := ease_out(clamp((lt - delay) / (0.9 if delay == 0 else 0.8)))) > 0:
                d.text((W / 2, H / 2 + dy), text, font=fnt, fill=col + (int(amax * p),), anchor="mm")
        return img

    def frame(self, t):
        img = self.background(t)
        scenes = (
            (0.0, 4.0, self.scene_logo), (3.2, 3.6, self.scene_tagline), (6.2, 6.6, self.scene_stack),
            (12.2, 6.0, self.scene_methods), (17.8, 7.4, self.scene_features),
            (24.8, 4.8, self.scene_stats), (28.2, 6.2, self.scene_cli), (34.0, 4.0, self.scene_end),
        )
        for start, length, fn in scenes:
            if start <= t <= start + length and (layer := fn(local := t - start)) is not None:
                if (fade_out := clamp((length - local) / 0.45)) < 1.0:
                    layer = with_alpha(layer, fade_out)
                img.alpha_composite(layer)
        img.alpha_composite(self.vig)
        img.alpha_composite(self.grain[int(t * FPS) % len(self.grain)])
        return img.convert("RGB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stack", required=True, type=Path, help="directory containing the JPG source stack")
    ap.add_argument("--out", default=str(ROOT / "assets" / "launch.mp4"))
    ap.add_argument("--preview", type=int, default=0, help="render only N stills for inspection")
    args = ap.parse_args()

    film, total = Film(args.stack), 38.0
    if args.preview:
        out_dir = Path(tempfile.mkdtemp(prefix="of_film_"))
        for i in range(args.preview):
            film.frame(total * i / max(1, args.preview - 1)).save(out_dir / f"p{i:03d}.png")
        print("preview frames:", out_dir)
        return
    with tempfile.TemporaryDirectory(prefix="of_film_", ignore_cleanup_errors=True) as directory:
        out_dir, frames = Path(directory), int(total * FPS)
        print(f"rendering {frames} frames at {W}x{H}...")
        for i in range(frames):
            film.frame(i / FPS).save(out_dir / f"f{i:05d}.png")
            if i % 90 == 0:
                print(f"  {i}/{frames}", flush=True)
        synth_audio(total, audio := out_dir / "score.wav")
        if not (ffmpeg := shutil.which("ffmpeg")):
            raise RuntimeError("ffmpeg must be available on PATH")
        subprocess.run([
            ffmpeg, "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", str(out_dir / "f%05d.png"),
            "-i", str(audio), "-c:v", "libx264", "-preset", "slow", "-crf", "19", "-pix_fmt", "yuv420p",
            "-profile:v", "high", "-level", "4.1", "-c:a", "aac", "-b:a", "192k", "-shortest",
            "-movflags", "+faststart", args.out,
        ], check=True)
        print("wrote", args.out, Path(args.out).stat().st_size // 1024 // 1024, "MB")


if __name__ == "__main__":
    main()
