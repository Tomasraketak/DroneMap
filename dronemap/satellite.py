"""Dorovnání mozaiky podle volně dostupných leteckých a satelitních snímků."""
import cmath
import math
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from . import geo, render
from .mosaic import _ratio_match, _similarity

CUZK = "https://ags.cuzk.cz/arcgis1/rest/services/ORTOFOTO_WM/MapServer/tile/{z}/{y}/{x}"
ESRI = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"


def _tile(url):
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "DroneMap/1.0"})
        with urllib.request.urlopen(req, timeout=20) as r:
            return cv2.imdecode(np.frombuffer(r.read(), np.uint8), cv2.IMREAD_COLOR)
    except (OSError, cv2.error):
        return None


def fetch(url, x0, y0, x1, y1, zoom):
    """Složí dlaždice pokrývající obdélník. Vrací (obraz, roh v mercatoru, m/px) nebo None."""
    res = geo.tile_res(zoom)
    span = res * 256
    tx0, ty0 = math.floor((x0 + geo.HALF) / span), math.floor((y0 + geo.HALF) / span)
    tx1, ty1 = math.floor((x1 + geo.HALF) / span), math.floor((y1 + geo.HALF) / span)
    xy = [(x, y) for y in range(ty0, ty1 + 1) for x in range(tx0, tx1 + 1)]
    with ThreadPoolExecutor(8) as pool:
        imgs = list(pool.map(lambda t: _tile(url.format(z=zoom, x=t[0], y=t[1])), xy))
    good = [i for i in imgs if i is not None and i.shape[:2] == (256, 256) and i.std() > 3]
    if len(good) < 0.7 * len(xy):
        return None
    out = np.zeros(((ty1 - ty0 + 1) * 256, (tx1 - tx0 + 1) * 256, 3), np.uint8)
    for (x, y), img in zip(xy, imgs):
        if img is not None and img.shape[:2] == (256, 256):
            out[(y - ty0) * 256:(y - ty0 + 1) * 256, (x - tx0) * 256:(x - tx0 + 1) * 256] = img
    return out, complex(tx0 * span - geo.HALF, ty0 * span - geo.HALF), res


def _features(gray, mask=None):
    gray = cv2.createCLAHE(3.0, (8, 8)).apply(gray)
    kp, d = cv2.SIFT_create(nfeatures=12000, contrastThreshold=0.02).detectAndCompute(gray, mask)
    if d is None:
        return np.empty(0, complex), np.empty((0, 128), np.float32)
    d = np.sqrt(d / np.maximum(d.sum(1, keepdims=True), 1e-6))  # RootSIFT
    return np.array([complex(*k.pt) for k in kp]), d


def _edges(gray):
    g = cv2.GaussianBlur(gray, (0, 0), 1.5).astype(np.float32)
    m = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    return m / (cv2.GaussianBlur(m, (0, 0), 25) + 4)


def _by_features(img, mask, sat, reach):
    """SIFT: přesné, nevadí ani úplně špatné natočení."""
    p, dp = _features(img, mask)
    q, dq = _features(sat)
    m = _ratio_match(cv2.BFMatcher(cv2.NORM_L2), dp, dq, 0.82)
    if not len(m):
        return None
    p, q = p[m[:, 0]], q[m[:, 1]]
    near = np.abs(p - q) < reach
    fit = _similarity(p[near], q[near], 5.0, 14)
    return (fit[0], fit[1], int(fit[2].sum())) if fit else None


def _by_edges(img, mask, sat, reach):
    """Korelace hran přes malá otočení a měřítka; zachytí i jinou roční dobu."""
    s = min(1.0, 900 / max(img.shape))
    small = lambda x: cv2.resize(x, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    a, b, m = _edges(small(img)), _edges(small(sat)), (small(mask) > 200).astype(np.uint8)
    m = cv2.erode(m, np.ones((9, 9), np.uint8), borderValue=0)
    if m.sum() < 2000:
        return None
    h, w = a.shape
    pad = int(min(reach * s, 250))
    b = cv2.copyMakeBorder(b, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=float(b.mean()))
    centre = complex(w / 2, h / 2)

    def score(rot, scale):
        k = scale * cmath.exp(1j * math.radians(rot))
        M = geo.affine(k, centre - k * centre)
        ww = cv2.warpAffine(m, M, (w, h)).astype(np.float32)
        aa = cv2.warpAffine(a, M, (w, h))
        n = ww.sum()
        aa = (aa - (aa * ww).sum() / n) * ww
        num = cv2.matchTemplate(b, aa, cv2.TM_CCORR)
        mean = cv2.matchTemplate(b, ww, cv2.TM_CCORR) / n
        var = cv2.matchTemplate(b * b, ww, cv2.TM_CCORR) / n - mean**2
        r = num / np.sqrt(np.maximum(var, 1e-3) * n * float((aa**2).sum()) + 1e-6)
        _, top, _, loc = cv2.minMaxLoc(r)
        return top, (top - float(r.mean())) / float(r.std() + 1e-6), k, complex(loc[0] - pad, loc[1] - pad)

    grid = [(rot, sc) for rot in range(-12, 13, 2) for sc in (0.9, 0.95, 1.0, 1.05, 1.1)]
    with ThreadPoolExecutor(4) as pool:
        best = max(zip(pool.map(lambda g: score(*g), grid), grid), key=lambda r: r[0][0])
        fine = [(best[1][0] + dr, best[1][1] * ds) for dr in (-1.3, -.7, 0, .7, 1.3) for ds in (.975, .988, 1, 1.012, 1.025)]
        best = max(zip(pool.map(lambda g: score(*g), fine), fine), key=lambda r: r[0][0])
    top, z, k, shift = best[0]
    if top < 0.16 or z < 6.5:
        return None
    return k, (centre - k * centre + shift) / s, 0


def align(folder, m, place, margin=60.0):
    """Najde lepší umístění. Vrací (umístění, popis podkladu, posun v m) nebo None."""
    lat = place["lat"]
    cos = math.cos(math.radians(lat))
    x0, y0, x1, y1 = render.bounds(m, place)
    pad = margin / cos
    x0, y0, x1, y1 = x0 - pad, y0 - pad, x1 + pad, y1 + pad
    size = max(x1 - x0, y1 - y0)
    zoom = min(19, math.floor(math.log2(2 * geo.HALF / 256 / (size / 3600))))
    sources = [("Esri", ESRI)]
    if 48.5 < lat < 51.1 and 12.0 < place["lon"] < 18.9:
        sources.insert(0, ("ČÚZK", CUZK))
    for method in (_by_features, _by_edges):
        for name, url in sources:
            got = fetch(url, x0, y0, x1, y1, zoom)
            if not got:
                continue
            sat, origin, res = got
            mine = render.read_map(folder, m, place, origin, res, sat.shape[1], sat.shape[0])
            if mine is None:
                return None
            fit = method(cv2.cvtColor(mine[..., :3], cv2.COLOR_BGR2GRAY), mine[..., 3],
                         cv2.cvtColor(sat, cv2.COLOR_BGR2GRAY), (margin + 40) / cos / res)
            if not fit:
                continue
            k, shift, _ = fit
            if not 0.6 < abs(k) < 1.7:
                continue
            old = geo.to_merc(place["lat"], place["lon"])
            new = origin + res * (k * (old - origin) / res + shift)
            if abs(new - old) * cos > margin + 40:
                continue
            la, lo = geo.from_merc(new)
            rot = (place["rotation"] + math.degrees(cmath.phase(k)) + 180) % 360 - 180
            better = {"lat": la, "lon": lo, "scale": place["scale"] * abs(k), "rotation": rot}
            return better, name, abs(new - old) * cos
    return None
