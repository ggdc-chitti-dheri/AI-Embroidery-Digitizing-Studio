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
from PIL import Image, ImageChops, ImageDraw, ImageOps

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


def remove_background(img, tol=48):
    """Fast, memory-light removal of a plain/solid background connected to image edges.

    This intentionally avoids loading a large CPU AI segmentation model on Streamlit Cloud,
    which can cause long waits or container restarts on low-memory instances.
    """
    img = ImageOps.exif_transpose(img).convert("RGBA")
    # Work on a bounded image to keep upload processing predictable on cloud hosting.
    max_side = 1200
    if max(img.size) > max_side:
        ratio = max_side / float(max(img.size))
        img = img.resize((max(1, int(img.width * ratio)), max(1, int(img.height * ratio))), Image.Resampling.LANCZOS)

    rgba = np.asarray(img).copy()
    rgb = rgba[..., :3].astype(np.int16)
    h, w = rgb.shape[:2]
    # Estimate the background from several small corner patches rather than one pixel.
    patch = max(2, min(18, min(h, w) // 20))
    corners = np.concatenate((
        rgb[:patch, :patch].reshape(-1, 3),
        rgb[:patch, -patch:].reshape(-1, 3),
        rgb[-patch:, :patch].reshape(-1, 3),
        rgb[-patch:, -patch:].reshape(-1, 3),
    ), axis=0)
    bg = np.median(corners, axis=0)
    distance = np.sqrt(np.sum((rgb - bg) ** 2, axis=2))
    candidate = (distance <= tol).astype(np.uint8)

    # Only remove background-coloured pixels connected to an image edge. Similar colours
    # inside the object (e.g. white embroidery) are therefore less likely to disappear.
    count, labels = cv2.connectedComponents(candidate, connectivity=8)
    edge_labels = np.unique(np.concatenate((labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1])))
    background = np.isin(labels, edge_labels[edge_labels != 0])
    alpha = rgba[..., 3].copy()
    alpha[background] = 0

    # Slightly soften the alpha edge to reduce jagged cut-outs.
    alpha = cv2.GaussianBlur(alpha, (3, 3), 0.6)
    rgba[..., 3] = alpha
    return Image.fromarray(rgba, "RGBA")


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
    "Make the design vertically organized and visually connected, with symmetry where suitable. "
    "For sleeves, create a long cuff/border composition; for daman or trousers, create a repeatable "
    "border; for shawl, create coordinated border/corner motifs; for neckline, create a centered "
    "neck-opening-inspired ornamental arrangement. The SVG must contain embroidery artwork only, "
    "not a drawing of the shirt or fabric."
)

st.set_page_config(page_title="Embroidery Digitizing Studio", page_icon="🧵", layout="wide")
st.markdown(
    """
<style>
h1, h2, h3 { color: #800020; }
.stButton > button { background: #800020; color: #fff; border: 1px solid #C9A227; border-radius: 8px; }
.stButton > button:hover { background: #a3223d; color: #fff; border-color: #C9A227; }
.stDownloadButton > button { background: #C9A227; color: #3b0010; border: 1px solid #800020; border-radius: 8px; }
.swatch { display:inline-block; width:18px; height:18px; border-radius:4px; border:1px solid #888; vertical-align:middle; margin-right:6px; }
</style>
""",
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------
# Helpers: secrets + database
# --------------------------------------------------------------------------
def secret(name, default=""):
    try:
        return st.secrets[name]
    except Exception:
        return default


@st.cache_resource
def db():
    con = sqlite3.connect("studio.db", check_same_thread=False)
    con.execute("CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, value TEXT)")
    con.execute(
        """CREATE TABLE IF NOT EXISTS orders(
        id INTEGER PRIMARY KEY AUTOINCREMENT, created TEXT, name TEXT, phone TEXT,
        product TEXT, fabric TEXT, fabric_color TEXT, service TEXT, price INTEGER,
        txn_id TEXT, status TEXT, design_json TEXT, svg TEXT, fmt TEXT,
        preview BLOB, dst BLOB, extra BLOB, screenshot BLOB)"""
    )
    con.commit()
    return con


def get_setting(key, default):
    row = db().execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
    return row[0] if row else default


def set_setting(key, value):
    db().execute("INSERT OR REPLACE INTO settings VALUES(?,?)", (key, value))
    db().commit()


def get_prices():
    try:
        return json.loads(get_setting("prices", json.dumps(DEFAULT_PRICES)))
    except Exception:
        return DEFAULT_PRICES


def get_fee():
    try:
        return int(get_setting("fee", str(DEFAULT_FEE)))
    except Exception:
        return DEFAULT_FEE


def png_bytes(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# --------------------------------------------------------------------------
# Groq AI (writes SVG)
# --------------------------------------------------------------------------
def ask_groq(key, messages):
    from groq import Groq

    try:
        r = Groq(api_key=key).chat.completions.create(
            model=MODEL, messages=messages, temperature=0.7, max_tokens=4000
        )
        return r.choices[0].message.content
    except Exception as e:
        msg = str(e).lower()
        if "401" in msg or "invalid api key" in msg or "invalid_api_key" in msg:
            raise RuntimeError("Your Groq API key looks invalid. Please check it.")
        if "429" in msg or "rate limit" in msg:
            raise RuntimeError("Groq rate limit reached. Please wait a minute and try again.")
        raise RuntimeError("Groq error: %s" % e)


def clean_svg(text):
    m = re.search(r"<svg.*?</svg>", text, re.S | re.I)
    if not m:
        raise ValueError("The AI did not return an SVG drawing.")
    svg = m.group(0)
    if "xmlns=" not in svg[:300]:
        svg = svg.replace("<svg", '<svg xmlns="http://www.w3.org/2000/svg"', 1)
    ET.fromstring(svg)  # validate XML
    return svg


def reset_results():
    for k in ("build", "stitch_img", "dst", "extra", "extra_fmt"):
        st.session_state.pop(k, None)


def set_design(svg=None, img=None):
    if svg is not None:
        img = crop_to_content(svg_to_image(svg))
    st.session_state.svg = svg
    st.session_state.design = img
    reset_results()


def run_ai(user_msg, previous_svg=None, design_system_prompt=None):
    key = secret("GROQ_API_KEY") or st.session_state.get("api_key", "")
    if not key:
        st.error("Please enter your Groq API key in the sidebar (Configuration).")
        return
    msgs = [{"role": "system", "content": design_system_prompt or SYSTEM_PROMPT}]
    if previous_svg:
        msgs.append({
            "role": "user",
            "content": "Here is the current SVG:\n%s\n\nApply this change and return the full updated SVG only: %s"
            % (previous_svg, user_msg),
        })
    else:
        msgs.append({"role": "user", "content": user_msg})
    with st.spinner("Drawing your embroidery..."):
        try:
            svg = clean_svg(ask_groq(key, msgs))
            set_design(svg=svg)
        except Exception as e:
            st.error("The drawing failed: %s. Please press the button again." % e)
            return
    st.session_state.history.append(svg)
    st.session_state.history = st.session_state.history[-5:]


# --------------------------------------------------------------------------
# Sidebar: navigation, configuration, choices
# --------------------------------------------------------------------------
st.session_state.setdefault("history", [])
st.title("🧵 AI Embroidery Digitizing Studio")

page = st.sidebar.radio("Menu", ["Studio", "Admin"], horizontal=True)
st.sidebar.header("⚙️ Configuration")
st.sidebar.text_input("Groq API key", type="password", key="api_key",
                      help="Free key from console.groq.com. Kept only in this session.")

PRICES = get_prices()
if page == "Studio":
    st.sidebar.header("🧵 Your choices")
    product = st.sidebar.selectbox("Product / پروڈکٹ", list(PRICES.keys()))
    fabric = st.sidebar.selectbox("Fabric / کپڑا", list(FABRICS.keys()))
    fabric_color_name = st.sidebar.selectbox("Fabric color / کپڑے کا رنگ", list(FABRIC_COLORS.keys()) + ["Custom"])
    if fabric_color_name == "Custom":
        fabric_hex = st.sidebar.color_picker("Choose any fabric color", "#800020")
    else:
        fabric_hex = FABRIC_COLORS[fabric_color_name]
        st.sidebar.markdown(
            '<span class="swatch" style="background:%s"></span> %s' % (fabric_hex, fabric_color_name),
            unsafe_allow_html=True
        )
    services = PRICES[product]
    if st.session_state.get("service_sel") not in services:
        st.session_state.service_sel = list(services.keys())[0]
    service = st.sidebar.selectbox(
        "Embroidery service", list(services.keys()), key="service_sel",
        format_func=lambda s: "%s - Rs %s" % (s, format(services[s], ",")),
    )
    price = int(services[service])
    FEE = get_fee()
    fabric = st.session_state.get("fabric", fabric)
    fabric_hex = st.session_state.get("fabric_hex", fabric_hex)


# --------------------------------------------------------------------------
# STUDIO
# --------------------------------------------------------------------------
def tab_design():
    t_ai, t_up = st.tabs(["✨ Describe with AI", "📤 Upload image"])

    with t_ai:
        st.markdown("Choose the fabric, colour, embroidery style and the part where you want the embroidery.")
        c1, c2, c3 = st.columns(3)
        ai_fabric = c1.selectbox("Fabric type", list(FABRICS.keys()), index=list(FABRICS.keys()).index(fabric),
                                 key="ai_fabric")
        ai_color_name = c2.selectbox("Fabric colour", list(FABRIC_COLORS.keys()) + ["Custom"], key="ai_color_name")
        if ai_color_name == "Custom":
            ai_fabric_hex = c2.color_picker("Custom fabric colour", "#800020", key="ai_custom_fabric_color")
        else:
            ai_fabric_hex = FABRIC_COLORS[ai_color_name]
            c2.markdown('<span class="swatch" style="background:%s"></span> %s' %
                        (ai_fabric_hex, ai_color_name), unsafe_allow_html=True)
        ai_style = c3.selectbox("Embroidery style", STYLES, key="ai_style")

        c4, c5 = st.columns(2)
        placement = c4.selectbox("Embroidery on which part?", EMBROIDERY_PARTS, key="ai_placement")
        detail_level = c5.select_slider("Design detail", options=["Simple", "Balanced", "Rich / Detailed"],
                                        value="Rich / Detailed", key="ai_detail")

        desc = st.text_area(
            "Describe your design (English / اردو)",
            placeholder="مثلاً گلے کے لیے سنہری پھولوں والی نفیس کڑھائی، دونوں طرف ایک جیسی بیل اور نیچے خوبصورت بارڈر",
            key="ai_description"
        )
        st.caption("Select up to three thread colours. The fabric colour is separate from thread colours.")
        c = st.columns(3)
        t1 = c[0].color_picker("Thread 1", "#C9A227", key="thread_1")
        t2 = c[1].color_picker("Thread 2", "#F5ECD7", key="thread_2")
        t3 = c[2].color_picker("Thread 3", "#2E7D32", key="thread_3")

        if st.button("✨ Draw Embroidery", key="draw_embroidery"):
            if not desc.strip():
                st.warning("Please describe a design first.")
            else:
                st.session_state.fabric = ai_fabric
                st.session_state.fabric_hex = ai_fabric_hex
                colors = [t1, t2, t3]
                detailed_prompt = (
                    SYSTEM_PROMPT
                    + "\\nSelected fabric: %s. Fabric colour: %s. Embroidery style: %s. "
                      "Embroidery placement: %s. Detail level: %s. "
                      "Description from customer: %s. "
                      "Thread palette (use only these exact colours): %s. "
                      "Make the result attractive, culturally appropriate, production-minded, "
                      "with clean connected embroidery shapes and enough spacing for machine stitching."
                    % (ai_fabric, ai_color_name if ai_color_name != "Custom" else ai_fabric_hex,
                       ai_style, placement, detail_level, desc, ", ".join(colors))
                )
                user_request = (
                    "Create the requested embroidery artwork. Customer description: %s. "
                    "Style: %s. Placement: %s. Fabric: %s (%s). Thread colours: %s."
                    % (desc, ai_style, placement, ai_fabric, ai_fabric_hex, ", ".join(colors))
                )
                run_ai(user_request, design_system_prompt=detailed_prompt)

        if st.session_state.get("svg"):
            edit = st.text_input("Change something (e.g. make flowers larger, add a gold border)", key="edit_text")
            b1, b2 = st.columns(2)
            if b1.button("Apply edit"):
                if edit.strip():
                    run_ai(edit, st.session_state.svg)
                else:
                    st.warning("Type the change you want first.")
            if b2.button("↩ Undo"):
                if len(st.session_state.history) > 1:
                    st.session_state.history.pop()
                    try:
                        set_design(svg=st.session_state.history[-1])
                    except Exception as e:
                        st.error("Could not restore the previous drawing: %s" % e)
                else:
                    st.info("Nothing to undo.")

    with t_up:
        up = st.file_uploader("Upload a design or logo (PNG / JPG)", type=["png", "jpg", "jpeg"],
                              key="design_upload")
        if up is not None:
            try:
                raw = up.getvalue()
                upload_hash = hashlib.sha256(raw).hexdigest()
                if st.session_state.get("upload_processed_hash") != upload_hash:
                    with st.spinner("Preparing image and removing its plain background..."):
                        with Image.open(io.BytesIO(raw)) as opened:
                            if getattr(opened, "width", 0) * getattr(opened, "height", 0) > 25000000:
                                raise ValueError("This image is very large. Please upload an image under 25 megapixels.")
                            uploaded_img = ImageOps.exif_transpose(opened).convert("RGBA")
                            uploaded_img.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
                        transparent_img = crop_to_content(remove_background(uploaded_img))
                        st.session_state.history = []
                        set_design(svg=None, img=transparent_img)
                        st.session_state.upload_processed_hash = upload_hash
                    st.success("Image uploaded and background cleanup completed.")
                st.image(st.session_state.design, caption="Image preview with transparent background",
                         use_container_width=True)
                st.caption("Fast background cleanup works best with a plain or solid-colour background. Busy backgrounds may need manual editing.")
            except Exception as e:
                st.error("Could not process this image: %s" % e)

    design = st.session_state.get("design")
    if design is None:
        st.info("Describe a design or upload an image to begin.")
        return
    st.image(on_fabric(design, fabric_hex, fabric), caption="Your design on the chosen fabric", width=420)
    if st.session_state.get("svg"):
        st.download_button("⬇ Download SVG", st.session_state.svg, "design.svg", "image/svg+xml")


def current_art():
    art = st.session_state.get("stitch_img")
    return art if art is not None else st.session_state.get("design")


def garment_png():
    art = current_art()
    return png_bytes(garment_preview(art, fabric_hex, fabric, product, service))


def pick_service(name):
    st.session_state.service_sel = name


def tab_preview():
    art = current_art()
    if art is None:
        st.info("Create a design first (tab 1).")
        return
    st.success("Selected: %s - %s | %s %s | Rs %s" % (product, service, fabric, fabric_hex, format(price, ",")))
    st.image(garment_preview(art, fabric_hex, fabric, product, service), width=460)
    if st.session_state.get("stitch_img") is None:
        st.caption("Showing the drawing. Digitize it (tab 3) to see real stitch texture here.")
    st.caption("Previews are FREE for every placement. Only the machine files cost Rs %s." % FEE)

    st.subheader("Try every placement (free)")
    cols = st.columns(2)
    for i, (name, p) in enumerate(PRICES[product].items()):
        with cols[i % 2]:
            st.image(garment_preview(art, fabric_hex, fabric, product, name),
                     caption="%s - Rs %s" % (name, format(p, ",")), use_container_width=True)
            st.button("Selected" if name == service else "Choose this", key="pick_%s_%s" % (product, name),
                      on_click=pick_service, args=(name,), disabled=(name == service))


def tab_digitize():
    design = st.session_state.get("design")
    if design is None:
        st.info("Create a design first (tab 1).")
        return
    c1, c2, c3 = st.columns(3)
    n_colors = c1.slider("Thread colors (needles)", 2, 9, 6)
    width_mm = c2.number_input("Design width (mm)", 20, 600, 100, step=10)
    hoop = c3.selectbox("Hoop / field", list(HOOPS.keys()))
    extra_fmt = st.selectbox("Extra file format (DST is always included)", EXTRA_FORMATS)
    row_mm = FABRICS[fabric][0]
    st.caption("Stitch density for %s: row spacing %.2f mm." % (fabric, row_mm))

    if st.button("🧵 Digitize design"):
        with st.spinner("Generating stitches..."):
            try:
                build = build_pattern(design, n_colors, float(width_mm), row_mm)
                pat = build["pattern"]
                st.session_state.build = build
                st.session_state.stitch_img = render_stitches(pat, build["colors"])
                st.session_state.dst = export_bytes(pat, "dst")
                st.session_state.extra = export_bytes(pat, extra_fmt)
                st.session_state.extra_fmt = extra_fmt
            except Exception as e:
                st.error("Digitizing failed: %s" % e)

    build = st.session_state.get("build")
    if not build:
        return
    s = build["stats"]
    st.image(st.session_state.stitch_img, caption="Stitch preview (thread view)", width=460)
    hw, hh = HOOPS[hoop]
    fits = (s["width_mm"] <= hw and s["height_mm"] <= hh) or (s["width_mm"] <= hh and s["height_mm"] <= hw)
    if not fits:
        st.warning("Design is %s x %s mm, which is larger than the %s hoop." % (s["width_mm"], s["height_mm"], hoop))
    m = st.columns(4)
    m[0].metric("Stitches", format(s["stitches"], ","))
    m[1].metric("Size (mm)", "%s x %s" % (s["width_mm"], s["height_mm"]))
    m[2].metric("Color changes", s["color_changes"])
    m[3].metric("Est. time (1 head)", "%s min" % s["minutes"])
    st.subheader("Machine sheet: color to needle")
    for i, col in enumerate(build["colors"], 1):
        st.markdown('<span class="swatch" style="background:%s"></span> **Needle %d** - %s'
                    % (col, i, col), unsafe_allow_html=True)
    st.caption("Complex designs should be checked in embroidery software before machine sewing. "
               "DST holds no thread colors: the operator assigns each color stop to a needle.")
    st.info("Machine files unlock after payment approval (tab 4).")


def tab_order():
    if st.session_state.get("build") is None:
        st.info("Digitize your design first (tab 3).")
    st.subheader("Order summary")
    st.write("**Product:** %s | **Fabric:** %s (%s) | **Service:** %s"
             % (product, fabric, fabric_hex, service))
    st.write("**Embroidery price:** Rs %s (paid at the shop)" % format(price, ","))
    st.write("**Machine files (DST + extra format):** Rs %s (pay now to unlock the download)" % FEE)
    st.info(get_setting("payment", DEFAULT_PAYMENT))

    with st.form("order_form"):
        name = st.text_input("Your name")
        phone = st.text_input("Phone number")
        txn = st.text_input("Transaction ID (JazzCash / Easypaisa / bank)")
        shot = st.file_uploader("Payment screenshot (optional if you enter the ID)", type=["png", "jpg", "jpeg"])
        ok = st.form_submit_button("Place order")
    if ok:
        if st.session_state.get("build") is None:
            st.error("Please digitize your design first.")
        elif not name.strip() or not phone.strip():
            st.error("Name and phone are required.")
        elif not txn.strip() and shot is None:
            st.error("Enter the transaction ID or upload a payment screenshot.")
        else:
            cur = db().execute(
                """INSERT INTO orders(created,name,phone,product,fabric,fabric_color,service,price,txn_id,
                status,design_json,svg,fmt,preview,dst,extra,screenshot) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (datetime.datetime.now().isoformat(timespec="seconds"), name.strip(), phone.strip(),
                 product, fabric, fabric_hex, service, price, txn.strip(), "Pending",
                 json.dumps({"colors": st.session_state.build["colors"], "stats": st.session_state.build["stats"]}),
                 st.session_state.get("svg") or "", st.session_state.get("extra_fmt", ""),
                 garment_png(), st.session_state.dst, st.session_state.extra,
                 shot.getvalue() if shot else None),
            )
            db().commit()
            st.success("Order placed! Your Order ID is **%d**. Save it with your phone number. "
                       "We will approve your payment shortly." % cur.lastrowid)

    st.divider()
    st.subheader("Check my order / download files")
    c1, c2 = st.columns(2)
    oid = c1.number_input("Order ID", min_value=1, step=1, key="chk_id")
    ph = c2.text_input("Phone used in the order", key="chk_phone")
    if st.button("Check order"):
        st.session_state.checked = (int(oid), ph.strip())
    chk = st.session_state.get("checked")
    if chk:
        row = db().execute("SELECT status, dst, extra, fmt, preview, svg FROM orders WHERE id=? AND phone=?", chk).fetchone()
        if not row:
            st.error("No order found with this ID and phone.")
        else:
            status, dst, extra, fmt, preview, svg = row
            st.write("Status: **%s**" % status)
            if status == "Approved":
                st.download_button("⬇ Download DST", dst, "order_%d.dst" % chk[0])
                if extra and fmt:
                    st.download_button("⬇ Download %s" % fmt.upper(), extra, "order_%d.%s" % (chk[0], fmt))
                st.download_button("⬇ Download preview PNG", preview, "order_%d.png" % chk[0], "image/png")
            elif status == "Rejected":
                st.error("Payment could not be verified. Please contact the shop.")
            else:
                st.info("Payment is pending verification.")


def studio():
    t1, t2, t3, t4 = st.tabs(["1 Design / ڈیزائن", "2 Preview / پری ویو", "3 Digitize / ڈیجیٹائز", "4 Order & Pay / آرڈر"])
    with t1:
        tab_design()
    with t2:
        tab_preview()
    with t3:
        tab_digitize()
    with t4:
        tab_order()


# --------------------------------------------------------------------------
# ADMIN
# --------------------------------------------------------------------------
def admin():
    pw = secret("ADMIN_PASSWORD", "admin123")
    entered = st.text_input("Admin password", type="password")
    if entered != pw:
        if entered:
            st.error("Wrong password.")
        if pw == "admin123":
            st.caption("Tip: set ADMIN_PASSWORD in Streamlit Secrets to replace the default password.")
        return

    t1, t2, t3 = st.tabs(["Orders", "Prices", "Payment details"])
    with t1:
        df = pd.read_sql_query(
            "SELECT id, created, name, phone, product, service, price, txn_id, status FROM orders ORDER BY id DESC",
            db())
        st.dataframe(df, use_container_width=True)
        if len(df):
            oid = st.selectbox("Open order", df["id"].tolist())
            row = db().execute("SELECT status, screenshot, preview, dst, extra, fmt, txn_id FROM orders WHERE id=?",
                               (oid,)).fetchone()
            status, shot, preview, dst, extra, fmt, txn = row
            st.write("Status: **%s** | Transaction ID: %s" % (status, txn or "-"))
            c1, c2 = st.columns(2)
            if shot:
                c1.image(shot, caption="Payment screenshot")
            c2.image(preview, caption="Preview")
            b = st.columns(4)
            if b[0].button("✅ Approve"):
                db().execute("UPDATE orders SET status='Approved' WHERE id=?", (oid,))
                db().commit()
                st.rerun()
            if b[1].button("❌ Reject"):
                db().execute("UPDATE orders SET status='Rejected' WHERE id=?", (oid,))
                db().commit()
                st.rerun()
            b[2].download_button("DST", dst, "order_%d.dst" % oid)
            if extra and fmt:
                b[3].download_button(fmt.upper(), extra, "order_%d.%s" % (oid, fmt))
    with t2:
        rows = [{"Product": p, "Service": s, "Price (Rs)": v} for p, d in PRICES.items() for s, v in d.items()]
        edited = st.data_editor(pd.DataFrame(rows), num_rows="dynamic", use_container_width=True)
        fee = st.number_input("File download fee (Rs)", 0, 10000, get_fee(), step=10)
        if st.button("Save prices"):
            new = {}
            for _, r in edited.dropna().iterrows():
                new.setdefault(str(r["Product"]), {})[str(r["Service"])] = int(r["Price (Rs)"])
            if new:
                set_setting("prices", json.dumps(new))
                set_setting("fee", str(int(fee)))
                st.success("Saved.")
                st.rerun()
    with t3:
        txt = st.text_area("Payment details shown to customers", get_setting("payment", DEFAULT_PAYMENT))
        if st.button("Save payment details"):
            set_setting("payment", txt)
            st.success("Saved.")


if page == "Studio":
    studio()
else:
    admin()
