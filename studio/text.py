"""Devanagari typography: word-highlight captions, hook title, brand and end card."""
import os, functools
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

F = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets", "fonts")
W, H = 1080, 1920
CREAM, GOLD, SAFF = (255, 250, 238), (255, 205, 64), (255, 140, 26)


@functools.lru_cache(64)
def font(kind, size):
    f = {"bold": "Mukta-ExtraBold.ttf", "body": "Mukta-Medium.ttf", "title": "YatraOne-Regular.ttf"}[kind]
    return ImageFont.truetype(os.path.join(F, f), size, layout_engine=ImageFont.Layout.RAQM)


def width(s, f):
    return f.getlength(s)


def wrap(words, f, maxw):
    lines, cur = [], []
    sp = width(" ", f)
    x = 0
    for i, w in enumerate(words):
        q = width(w, f)
        if cur and x+sp+q > maxw:
            lines.append(cur)
            cur, x = [], 0
        x += (sp if cur else 0)+q
        cur.append(i)
    if cur:
        lines.append(cur)
    return lines


def _finish(layer, shadow, blur):
    sh = shadow.filter(ImageFilter.GaussianBlur(blur))
    out = Image.alpha_composite(sh, layer)
    a = np.asarray(out).astype(np.float32)/255
    a = a[..., [2, 1, 0, 3]].copy()
    a[..., :3] *= a[..., 3:]
    return a


@functools.lru_cache(256)
def caption(words, active, size=78):
    """Premultiplied BGRA strip, W wide."""
    f = font("bold", size)
    lines = wrap(words, f, W-170)
    lh = int(size*1.30)
    h = lh*len(lines)+70
    im, sh = Image.new("RGBA", (W, h), (0, 0, 0, 0)), Image.new("RGBA", (W, h), (0, 0, 0, 0))
    d, ds = ImageDraw.Draw(im), ImageDraw.Draw(sh)
    sp = width(" ", f)
    for li, idx in enumerate(lines):
        total = sum(width(words[i], f) for i in idx)+sp*(len(idx)-1)
        x, y = (W-total)/2, 22+li*lh
        for i in idx:
            c = GOLD if i == active else CREAM
            ds.text((x, y+6), words[i], font=f, fill=(0, 0, 0, 215), stroke_width=10, stroke_fill=(0, 0, 0, 215))
            d.text((x, y), words[i], font=f, fill=c, stroke_width=5, stroke_fill=(38, 14, 4, 255))
            x += width(words[i], f)+sp
    return _finish(im, sh, 9)


@functools.lru_cache(8)
def hook(text, size=104):
    f = font("title", size)
    while max(width(w, f) for w in text.split()) > W-150:
        size -= 6
        f = font("title", size)
    words = text.split()
    lines = wrap(words, f, W-150)
    lh = int(size*1.28)
    h = lh*len(lines)+110
    im, sh = Image.new("RGBA", (W, h), (0, 0, 0, 0)), Image.new("RGBA", (W, h), (0, 0, 0, 0))
    d, ds = ImageDraw.Draw(im), ImageDraw.Draw(sh)
    for li, idx in enumerate(lines):
        s = " ".join(words[i] for i in idx)
        x, y = (W-width(s, f))/2, 24+li*lh
        ds.text((x, y+7), s, font=f, fill=(20, 4, 0, 235), stroke_width=16, stroke_fill=(20, 4, 0, 235))
        d.text((x, y), s, font=f, fill=GOLD if li % 2 == 0 else CREAM, stroke_width=5, stroke_fill=(92, 18, 4, 255))
    return _finish(im, sh, 14)


@functools.lru_cache(4)
def brand(name, label):
    im, sh = Image.new("RGBA", (W, 110), (0, 0, 0, 0)), Image.new("RGBA", (W, 110), (0, 0, 0, 0))
    d, ds = ImageDraw.Draw(im), ImageDraw.Draw(sh)
    f, g = font("bold", 34), font("body", 27)
    half = max(width(name, f), width(label, g))/2+34          # soft dark plate keeps the AI label readable on any background
    ds.rounded_rectangle((W/2-half, 2, W/2+half, 98 if label else 60), 30, fill=(20, 10, 4, 118))
    for dr, dy, a in ((ds, 2, 200), (d, 0, 225)):
        c = (0, 0, 0, a) if dr is ds else (255, 246, 228, a)
        dr.text(((W-width(name, f))/2, 4+dy), name, font=f, fill=c)
        dr.text(((W-width(label, g))/2, 50+dy), label, font=g, fill=c if dr is ds else (255, 246, 228, 240))
    return _finish(im, sh, 5)


@functools.lru_cache(4)
def endcard(line1, line2, line3):
    im, sh = Image.new("RGBA", (W, 620), (0, 0, 0, 0)), Image.new("RGBA", (W, 620), (0, 0, 0, 0))
    d, ds = ImageDraw.Draw(im), ImageDraw.Draw(sh)
    y = 30
    for s, k, z, c in ((line1, "title", 118, GOLD), (line2, "bold", 60, CREAM), (line3, "body", 44, CREAM)):
        f = font(k, z)
        while width(s, f) > W-120:
            z -= 4
            f = font(k, z)
        x = (W-width(s, f))/2
        ds.text((x, y+6), s, font=f, fill=(0, 0, 0, 230), stroke_width=12, stroke_fill=(0, 0, 0, 230))
        d.text((x, y), s, font=f, fill=c, stroke_width=4, stroke_fill=(70, 16, 4, 255))
        y += int(z*1.55)
    return _finish(im, sh, 14)
