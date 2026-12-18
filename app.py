"""
app.py - AI Embroidery Digitizing Studio (Streamlit, single file)

Phase 1  AI drawing from text (Groq writes SVG), edit + undo, automatic background removal
Phase 2  Fabric / colour preview on dress, shawl or frame + price list
Phase 3  Digitizing -> DST (multi-head machines) + PES/JEF/EXP, machine sheet
Phase 4  Orders, Rs 100 file download (manual payment check), admin panel
"""
import datetime
import hashlib
import io
import math
import os
import tempfile
import json
import re
import sqlite3
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import pandas as pd
import pyembroidery
import streamlit as st
from PIL import Image, ImageChops, ImageDraw

# Optional AI background remover. Install rembg[cpu] for best results.
try:
    from rembg import remove as rembg_remove
except Exception:
    rembg_remove = None
from sklearn.cluster import KMeans


# ==========================================================================
# DIGITIZING ENGINE (image -> stitches -> DST/PES, previews, garment mock-ups)
# Units: pyembroidery uses 0.1 mm units (10 units = 1 mm).
# ==========================================================================
try:
    import cairosvg
except Exception:  # cairo library missing
    cairosvg = None

UNIT = 10.0          # 0.1 mm units per mm
MAX_STITCH = 110     # 11 mm  (DST limit is about 12.1 mm)
FILL_STITCH = 40     # 4 mm stitch length inside filled areas
RUN_STITCH = 25      # 2.5 mm for outlines
JUMP_LIMIT = 30      # gaps bigger than 3 mm get trim + jump

# fabric: (default row spacing in mm, texture strength)
FABRICS = {
    "Cotton": (0.40, 10),
    "Lawn": (0.45, 6),
    "Silk": (0.45, 3),
    "Velvet": (0.40, 14),
    "Chiffon": (0.50, 5),
    "Linen": (0.40, 16),
    "Khaddar": (0.42, 18),
}
EXTRA_FORMATS = ["pes", "jef", "exp"]


# --------------------------------------------------------------------------
# Image preparation
# --------------------------------------------------------------------------
def svg_to_image(svg_text, size=600):
    """Render SVG text to a transparent RGBA image (Cairo first, PyMuPDF as a fallback)."""
    errors = []
    if cairosvg is not None:
        try:
            png = cairosvg.svg2png(bytestring=svg_text.encode("utf-8"), output_width=size, output_height=size)
            return Image.open(io.BytesIO(png)).convert("RGBA")
        except Exception as e:
            errors.append("cairosvg: %s" % e)
    try:
        import fitz  # PyMuPDF: no system libraries needed

        svg = svg_text
        tag = re.match(r"<svg[^>]*>", svg, re.I)
        if tag and "width=" not in tag.group(0):
            svg = re.sub(r"<svg\b", '<svg width="600" height="600"', svg, count=1, flags=re.I)
        doc = fitz.open(stream=svg.encode("utf-8"), filetype="svg")
        page = doc[0]
        zoom = size / max(page.rect.width, page.rect.height)
        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=True)
        return Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGBA")
    except Exception as e:
        errors.append("PyMuPDF: %s" % e)
    raise RuntimeError("Could not render the SVG (%s)" % "; ".join(errors))


def remove_background(img, tol=40):
    """Remove an uploaded image background with rembg; use a simple fallback if unavailable."""
    img = img.convert("RGBA")
    if max(img.size) > 1600:
        ratio = 1600 / max(img.size)
        img = img.resize((int(img.width * ratio), int(img.height * ratio)), Image.LANCZOS)
    if rembg_remove is not None:
        try:
            source = io.BytesIO()
            img.save(source, format="PNG")
            result = rembg_remove(source.getvalue())
            return Image.open(io.BytesIO(result)).convert("RGBA")
        except Exception:
            st.session_state["background_removal_fallback_used"] = True
    else:
        st.session_state["background_removal_fallback_used"] = True
    a = np.array(img)
    if (a[..., 3] < 250).sum() > 0.02 * a[..., 3].size:
        return img
    rgb = a[..., :3].astype(int)
    corners = np.array([rgb[0, 0], rgb[0, -1], rgb[-1, 0], rgb[-1, -1]])
    bg = np.median(corners, axis=0)
    dist = np.linalg.norm(rgb - bg, axis=2)
    a[..., 3] = np.where(dist < tol, 0, 255)
    return Image.fromarray(a, "RGBA")


def crop_to_content(img, pad=8):
    img = img.convert("RGBA")
    box = img.getchannel("A").point(lambda v: 255 if v > 20 else 0).getbbox()
    if not box:
        return img
    l, t, r, b = box
    return img.crop((max(0, l - pad), max(0, t - pad), min(img.width, r + pad), min(img.height, b + pad)))


def _quantize(img, n_colors, work_w):
    img = img.convert("RGBA")
    h = max(1, int(round(img.height * work_w / img.width)))
    small = img.resize((work_w, h), Image.LANCZOS)
    arr = np.array(small)
    mask = arr[..., 3] > 128
    rgb = arr[..., :3][mask].astype(np.float32)
    if len(rgb) < 50:
        raise ValueError("The design is empty or too small to digitize.")
    k = int(min(n_colors, len(np.unique(rgb, axis=0))))
    if len(rgb) > 20000:
        sample = rgb[np.random.default_rng(0).choice(len(rgb), 20000, replace=False)]
    else:
        sample = rgb
    km = KMeans(n_clusters=k, n_init=3, random_state=0).fit(sample)
    labels = np.full(mask.shape, -1, dtype=np.int32)
    labels[mask] = km.predict(rgb)
    return labels, km.cluster_centers_.astype(int)


def _clean_mask(bool_mask, min_area=6):
    m = bool_mask.astype(np.uint8)
    count, comp, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros_like(m)
    for c in range(1, count):
        if stats[c, cv2.CC_STAT_AREA] >= min_area:
            keep[comp == c] = 1
    return keep


# --------------------------------------------------------------------------
# Stitch generation
# --------------------------------------------------------------------------
class _Pen:
    """Writes stitches into a pyembroidery pattern and splits long moves."""

    def __init__(self, pat):
        self.pat = pat
        self.x = 0
        self.y = 0
        self.stitches = 0

    def _add(self, cmd, x, y):
        x, y = int(round(x)), int(round(y))
        self.pat.add_stitch_absolute(cmd, x, y)
        self.x, self.y = x, y

    def _walk(self, x, y, cmd, step):
        sx, sy = self.x, self.y
        dist = math.hypot(x - sx, y - sy)
        if dist < 0.5:
            return
        n = max(1, int(math.ceil(dist / step)))
        for i in range(1, n + 1):
            self._add(cmd, sx + (x - sx) * i / n, sy + (y - sy) * i / n)
            if cmd == pyembroidery.STITCH:
                self.stitches += 1

    def stitch_to(self, x, y, step=FILL_STITCH):
        self._walk(x, y, pyembroidery.STITCH, step)

    def jump_to(self, x, y):
        self._walk(x, y, pyembroidery.JUMP, MAX_STITCH)

    def trim(self):
        if self.stitches:
            self._add(pyembroidery.TRIM, self.x, self.y)

    def color_change(self):
        self._add(pyembroidery.COLOR_CHANGE, self.x, self.y)

    def end(self):
        self._add(pyembroidery.END, self.x, self.y)


def _approach(pen, x, y, step):
    d = math.hypot(x - pen.x, y - pen.y)
    if d <= JUMP_LIMIT and pen.stitches:
        pen.stitch_to(x, y, step)
    else:
        pen.trim()
        pen.jump_to(x, y)


def _runs(line):
    padded = np.concatenate([[0], line.astype(np.int8), [0]])
    d = np.diff(padded)
    starts = np.where(d == 1)[0]
    ends = np.where(d == -1)[0] - 1
    return list(zip(starts, ends))


def _fill_component(pen, cm, scale, ox, oy, row_px):
    """Tatami-style fill: parallel rows, alternating direction."""
    rows = np.where(cm.any(axis=1))[0]
    y, y_end = float(rows.min()), float(rows.max())
    flip = False
    while y <= y_end:
        yi = int(round(y))
        runs = _runs(cm[yi])
        if runs:
            if flip:
                runs = [(b, a) for a, b in reversed(runs)]
            Y = (yi - oy) * scale
            for a, b in runs:
                _approach(pen, (a - ox) * scale, Y, FILL_STITCH)
                if a != b:
                    pen.stitch_to((b - ox) * scale, Y, FILL_STITCH)
            flip = not flip
        y += row_px


def _outline(pen, m, scale, ox, oy):
    """Running-stitch outline around a shape (also catches very thin shapes)."""
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for c in cnts:
        if len(c) < 8:
            continue
        c = cv2.approxPolyDP(c, 0.7, True)[:, 0, :]
        pts = [((x - ox) * scale, (y - oy) * scale) for x, y in c]
        pts.append(pts[0])
        _approach(pen, pts[0][0], pts[0][1], RUN_STITCH)
        for px, py in pts[1:]:
            pen.stitch_to(px, py, RUN_STITCH)


def build_pattern(img, n_colors=6, width_mm=100.0, row_mm=0.4):
    """
    Convert an RGBA design into an embroidery pattern.
    Returns dict: pattern, colors (hex list, in needle order), stats.
    """
    work_w = int(min(900, max(240, width_mm / row_mm)))
    labels, centers = _quantize(img, n_colors, work_w)
    h, w = labels.shape
    scale = width_mm * UNIT / w          # 0.1 mm units per pixel
    ox, oy = w / 2.0, h / 2.0            # centre design on (0, 0)
    row_px = max(1.0, row_mm * UNIT / scale)

    areas = sorted(((int((labels == i).sum()), i) for i in range(len(centers))), reverse=True)
    order = [i for a, i in areas if a > 0]   # big areas first, details last

    pat = pyembroidery.EmbPattern()
    pat.extras["name"] = "STUDIO"
    pen = _Pen(pat)
    colors = []
    for ci in order:
        mask = _clean_mask(labels == ci)
        count, comp, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if count <= 1:
            continue
        r, g, b = [int(v) for v in centers[ci]]
        thread = pyembroidery.EmbThread()
        thread.set_color(r, g, b)
        thread.description = "Needle %d" % (len(colors) + 1)
        pat.add_thread(thread)
        if colors:
            pen.color_change()
        colors.append("#%02x%02x%02x" % (r, g, b))
        comps = sorted(range(1, count), key=lambda c: (stats[c, cv2.CC_STAT_TOP], stats[c, cv2.CC_STAT_LEFT]))
        for c in comps:
            cm = comp == c
            _fill_component(pen, cm, scale, ox, oy, row_px)
            _outline(pen, cm.astype(np.uint8), scale, ox, oy)
    if not colors:
        raise ValueError("No stitchable shapes were found in this design.")
    pen.end()

    minutes = pen.stitches / 700.0 + 0.5 * (len(colors) - 1)   # about 700 stitches / min / head
    stats = {
        "stitches": pen.stitches,
        "color_changes": len(colors) - 1,
        "width_mm": round(width_mm, 1),
        "height_mm": round(h * scale / UNIT, 1),
        "minutes": round(minutes, 1),
    }
    return {"pattern": pat, "colors": colors, "stats": stats}


def export_bytes(pattern, fmt="dst"):
    """Write the pattern in the requested format and return the file bytes."""
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "design." + fmt)
        pyembroidery.write(pattern, path)
        with open(path, "rb") as f:
            return f.read()


# --------------------------------------------------------------------------
# Previews
# --------------------------------------------------------------------------
def _rgb(hex_color):
    h = hex_color.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def _lighten(rgb, f=0.35):
    return tuple(int(c + (255 - c) * f) for c in rgb)


def render_stitches(pattern, colors, px_width=700):
    """Draw the stitches as thread lines on a transparent background."""
    pts = [(s[0], s[1]) for s in pattern.stitches]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    minx, maxx, miny, maxy = min(xs), max(xs), min(ys), max(ys)
    wu, hu = max(1, maxx - minx), max(1, maxy - miny)
    ss = 2
    s = px_width * ss / wu
    margin = 10 * ss
    W, H = int(wu * s + 2 * margin), int(hu * s + 2 * margin)
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    lw = max(2, int(0.38 * UNIT * s))
    idx, prev = 0, None
    for x, y, cmd in pattern.stitches:
        c = cmd & 0xFF
        p = ((x - minx) * s + margin, (y - miny) * s + margin)
        if c == pyembroidery.COLOR_CHANGE:
            idx += 1
        elif c == pyembroidery.STITCH and prev is not None:
            col = _rgb(colors[min(idx, len(colors) - 1)])
            d.line([prev, p], fill=col + (255,), width=lw)
            d.line([prev, p], fill=_lighten(col) + (255,), width=max(1, lw // 3))
        prev = p
    return img.resize((W // ss, H // ss), Image.LANCZOS)


def fabric_image(size, hex_color, kind="Cotton"):
    w, h = size
    base = np.array(_rgb(hex_color), dtype=np.float32)
    strength = FABRICS.get(kind, (0.4, 8))[1]
    rng = np.random.default_rng(7)
    noise = rng.normal(0, strength, (h, w)).astype(np.float32)
    yy, xx = np.mgrid[0:h, 0:w]
    weave = (np.sin(xx * 1.7) + np.sin(yy * 1.7)) * strength * 0.3
    tex = noise + weave
    if kind == "Velvet":
        tex = cv2.GaussianBlur(noise, (0, 0), 1.2) * 2.2
    elif kind == "Silk":
        tex = tex * 0.4 + np.sin((xx + yy) / 45.0) * 10
    elif kind == "Chiffon":
        tex = tex * 0.6
    arr = np.clip(base + tex[..., None], 0, 255).astype(np.uint8)
    return Image.fromarray(arr, "RGB").convert("RGBA")


def on_fabric(art, hex_color, kind="Cotton", size=(640, 640)):
    """Show a design centred on a fabric swatch."""
    fab = fabric_image(size, hex_color, kind)
    a = art.copy()
    r = min(size[0] * 0.8 / a.width, size[1] * 0.8 / a.height)
    a = a.resize((max(1, int(a.width * r)), max(1, int(a.height * r))), Image.LANCZOS)
    fab.paste(a, ((size[0] - a.width) // 2, (size[1] - a.height) // 2), a)
    return fab.convert("RGB")


# --------------------------------------------------------------------------
# Garment mock-ups (dress / shawl / frame)
# --------------------------------------------------------------------------
GW, GH = 720, 860


def _tile(layer, art, cx, cy, width, angle=0):
    a = art.copy()
    r = width / a.width
    a = a.resize((max(1, int(a.width * r)), max(1, int(a.height * r))), Image.LANCZOS)
    if angle:
        a = a.rotate(angle, expand=True, resample=Image.BICUBIC)
    layer.paste(a, (int(cx - a.width / 2), int(cy - a.height / 2)), a)


def _tile_fit(layer, art, box):
    """Fit a complete embroidery layout into a garment panel."""
    x1, y1, x2, y2 = box
    a = art.copy().convert("RGBA")
    fitted = a.resize((x2 - x1, y2 - y1), Image.LANCZOS)
    layer.alpha_composite(fitted, (x1, y1))


def _flags(service):
    s = service.lower()
    full = "full" in s
    return {
        "sleeves": "sleeve" in s or full,
        "neck": "neck" in s or full,
        "border": "border" in s or full,
        "full": full,
        "four": "four" in s,
    }


def garment_preview(art, hex_color, kind, product, service):
    """Place the design on a dress, shawl or embroidery frame. Returns an RGB image."""
    f = _flags(service)
    mask = Image.new("L", (GW, GH), 0)
    md = ImageDraw.Draw(mask)
    layer = Image.new("RGBA", (GW, GH), (0, 0, 0, 0))

    if product == "Dress":
        md.polygon([(235, 110), (90, 330), (135, 385), (218, 305), (205, 810),
                    (515, 810), (502, 305), (585, 385), (630, 330), (485, 110)], fill=255)
        md.ellipse((300, 45, 420, 185), fill=0)
        full_layout = f["full"] or st.session_state.get("ai_placement") == "Full shirt"
        if full_layout:
            _tile_fit(layer, art, (225, 245, 495, 770))
        else:
            if f["neck"] or st.session_state.get("ai_placement") == "Neckline":
                _tile(layer, art, 360, 222, 130)
            if f["sleeves"] or st.session_state.get("ai_placement") == "Sleeves":
                _tile(layer, art, 150, 338, 100, 40)
                _tile(layer, art, 570, 338, 100, -40)
            if f["border"] or st.session_state.get("ai_placement") == "Daman":
                for x in (255, 360, 465):
                    _tile(layer, art, x, 775, 80)
            if st.session_state.get("ai_placement") == "Trousers":
                for y in (735, 765):
                    _tile(layer, art, 360, y, 220)
    elif product == "Shawl":
        md.rectangle((130, 90, 590, 790), fill=255)
        for x in range(180, 560, 95):
            _tile(layer, art, x, 128, 85)
            _tile(layer, art, x, 752, 85)
        if f["four"]:
            for y in range(215, 700, 95):
                _tile(layer, art, 168, y, 85, 90)
                _tile(layer, art, 552, y, 85, 90)
    else:  # Embroidery Frame
        md.ellipse((90, 150, 630, 690), fill=255)
        _tile(layer, art, 360, 420, 360)

    canvas = Image.new("RGBA", (GW, GH), (246, 241, 236, 255))
    canvas.paste(fabric_image((GW, GH), hex_color, kind), (0, 0), mask)
    layer.putalpha(ImageChops.multiply(layer.getchannel("A"), mask))
    canvas.alpha_composite(layer)
    if product not in ("Dress", "Shawl"):
        ImageDraw.Draw(canvas).ellipse((78, 138, 642, 702), outline=(150, 105, 60, 255), width=24)
    return canvas.convert("RGB")


# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------
MODEL = "openai/gpt-oss-120b"
STYLES = [
    "Floral", "Paisley", "Geometric", "Traditional Pakistani", "Modern",
    "Arabic", "Zari", "Mirror Work", "Phulkari", "All-over", "Border"
]
EMBROIDERY_PARTS = ["Neckline", "Sleeves", "Daman", "Trousers", "Shawl", "Full shirt"]
FABRIC_COLORS = {
    "White": "#FFFFFF", "Off-white": "#F5F0E6", "Cream": "#F5ECD7",
    "Black": "#111111", "Red": "#D71920", "Maroon": "#800020",
    "Burgundy": "#6D1237", "Pink": "#F4A6B8", "Hot pink": "#E6007E",
    "Rose": "#C08081", "Orange": "#F07818", "Mustard": "#D6A500",
    "Yellow": "#F4D21F", "Gold": "#C9A227", "Green": "#168447",
    "Dark green": "#075B35", "Mint": "#A8DCC5", "Teal": "#008C8C",
    "Turquoise": "#40E0D0", "Sky blue": "#87CEEB", "Blue": "#1769AA",
    "Navy blue": "#14264A", "Royal blue": "#4169E1", "Purple": "#7030A0",
    "Lavender": "#B7A1D8", "Grey": "#808080", "Silver": "#C0C0C0",
    "Brown": "#795548", "Beige": "#D8C3A5"
}
HOOPS = {
    "100 x 100 mm": (100, 100),
    "130 x 180 mm": (130, 180),
    "200 x 300 mm": (200, 300),
    "Long border / no limit": (99999, 99999),
}
DEFAULT_PRICES = {
    "Dress": {
        "Sleeves": 300,
        "Neck + sleeves": 600,
        "Neck + sleeves + border": 1000,
        "Full embroidery": 3000,
    },
    "Shawl": {"Shawl - two borders": 1500, "Shawl - four borders": 3000},
    "Embroidery Frame": {"Frame - centre motif": 1500},  # placeholder price, edit in Admin
}
DEFAULT_PAYMENT = "JazzCash / Easypaisa: 03XX-XXXXXXX (Account title: YOUR NAME). Edit this in the Admin panel."
DEFAULT_FEE = 100

SYSTEM_PROMPT = (
    "You are a professional Pakistani and South Asian embroidery designer and SVG artist. "
    "Return ONLY complete valid SVG code, with no explanation and no markdown. "
    "Use viewBox='0 0 600 600', a transparent background, and no background rectangle. "
    "Use only the exact thread colors supplied by the user. Keep all artwork inside a 35px margin. "
    "Create polished, balanced embroidery artwork with clean closed paths, smooth curves, "
    "clear separation between motifs, and carefully arranged details. "
    "Use realistic embroidery-inspired shapes: satin-style rounded strokes, tatami-style filled "
    "areas, and neat running-stitch details. Avoid messy overlaps, random marks, tiny noise, "
    "text, mock-up garments, and photographic effects. Use no more than 6 thread colors. "
    "For a full-shirt request, create a complete coordinated front-shirt embroidery layout, "
    "not one isolated logo: include a graceful neckline composition at the top, balanced motifs "
    "down the front, coordinated side details, and a rich but neat daman border at the bottom. "
    "Make the design vertically organized and visually connected, with sy
