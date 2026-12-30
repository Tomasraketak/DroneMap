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


def _features(gray, mask=None, nfeatures=12000):
    gray = cv2.createCLAHE(3.0, (8, 8)).apply(gray)
    kp, d = cv2.SIFT_create(nfeatures=nfeatures, contrastThreshold=0.02).detectAndCompute(gray, mask)
    if d is None:
        return np.empty(0, complex), np.empty((0, 128), np.float32)
    d = np.sqrt(d / np.maximum(d.sum(1, keepdims=True), 1e-6))  # RootSIFT
    return np.array([complex(*k.pt) for k in kp]), d


def _edges(gray):
    g = cv2.GaussianBlur(gray, (0, 0), 1.5).astype(np.float32)
    m = cv2.magnitude(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    return m / (cv2.GaussianBlur(m, (0, 0), 25) + 4)


def _ncc(b, b2, a, ww, n):
    """Maskovaná normalizovaná křížová korelace."""
    aa = (a - float((a * ww).sum()) / n) * ww
    aa_norm = float((aa * aa).sum())
    if aa_norm < 1e-6:
        return None
    num = cv2.matchTemplate(b, aa, cv2.TM_CCORR)
    mean = cv2.matchTemplate(b, ww, cv2.TM_CCORR) / n
    var = cv2.matchTemplate(b2, ww, cv2.TM_CCORR) / n - mean * mean
    return num / np.sqrt(np.maximum(var, 1e-3) * n * aa_norm + 1e-6)


def _by_features(img, mask, sat, reach=None, min_inliers=14):
    """SIFT: přesné, nevadí ani úplně špatné natočení."""
    p, dp = _features(img, mask, nfeatures=8000)
    q, dq = _features(sat, nfeatures=10000)
    m = _ratio_match(cv2.BFMatcher(cv2.NORM_L2), dp, dq, 0.82)
    if not len(m):
        return None
    p, q = p[m[:, 0]], q[m[:, 1]]
    if reach is not None:
        near = np.abs(p - q) < reach
        fit = _similarity(p[near], q[near], 5.0, min_inliers)
        if fit:
            return fit[0], fit[1], int(fit[2].sum())
    fit = _similarity(p, q, 5.0, min_inliers)
    if not fit:
        return None
    a, b, ok = fit
    # Shodné body nesmí být všechny v jednom malém rohu.
    if max(np.ptp(p[ok].real), np.ptp(p[ok].imag)) < 0.1 * max(img.shape):
        return None
    return a, b, int(ok.sum())


def _by_edges(img, mask, sat, reach):
    """Korelace hran a jasu přes malá otočení a měřítka; zachytí i jinou roční dobu."""
    s = min(1.0, 850 / max(img.shape))
    small = lambda x: cv2.resize(x, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    mg, sg = small(img), small(sat)
    m = cv2.erode((small(mask) > 200).astype(np.uint8), np.ones((7, 7), np.uint8), borderValue=0)
    if m.sum() < 1500:
        return None
    ae, ag = _edges(mg), cv2.GaussianBlur(mg.astype(np.float32), (0, 0), 3.0)
    be, bg = _edges(sg), cv2.GaussianBlur(sg.astype(np.float32), (0, 0), 3.0)
    h, w = ae.shape
    pad = int(min(reach * s, 220))
    be = cv2.copyMakeBorder(be, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=float(be.mean()))
    bg = cv2.copyMakeBorder(bg, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=float(bg.mean()))
    be2, bg2 = be * be, bg * bg
    centre = complex(w / 2, h / 2)

    def score(rot, scale):
        k = scale * cmath.exp(1j * math.radians(rot))
        M = geo.affine(k, centre - k * centre)
        ww = cv2.warpAffine(m, M, (w, h)).astype(np.float32)
        n = float(ww.sum())
        if n < 500:
            return -1.0, 0.0, k, 0j
        re = _ncc(be, be2, cv2.warpAffine(ae, M, (w, h)), ww, n)
        rg = _ncc(bg, bg2, cv2.warpAffine(ag, M, (w, h)), ww, n)
        if re is None or rg is None:
            return -1.0, 0.0, k, 0j
        r = 0.6 * re + 0.4 * rg
        _, top, _, loc = cv2.minMaxLoc(r)
        return float(top), (float(top) - float(r.mean())) / float(r.std() + 1e-6), k, complex(loc[0] - pad, loc[1] - pad)

    grid = [(rot, sc) for rot in range(-12, 13, 2) for sc in (0.88, 0.94, 1.0, 1.06, 1.12)]
    with ThreadPoolExecutor(4) as pool:
        best = max(zip(pool.map(lambda g: score(*g), grid), grid), key=lambda r: r[0][0])
        fine = [(best[1][0] + dr, best[1][1] * ds) for dr in (-1.3, -0.7, 0, 0.7, 1.3)
                for ds in (0.97, 0.985, 1.0, 1.015, 1.03)]
        best = max(zip(pool.map(lambda g: score(*g), fine), fine), key=lambda r: r[0][0])
    top, z, k, shift = best[0]
    if top < 0.22 or z < 2.2:
        return None
    return k, (centre - k * centre + shift) / s, top


def _sources(lat, lon):
    sources = [("Esri", ESRI)]
    if 48.5 < lat < 51.1 and 12.0 < lon < 18.9:
        sources.insert(0, ("ČÚZK", CUZK))
    return sources


def _align_local(folder, m, place, margin=60.0):
    """Přesné dorovnání v blízkém okolí stávající polohy."""
    lat = place["lat"]
    cos = math.cos(math.radians(lat))
    x0, y0, x1, y1 = render.bounds(m, place)
    pad = margin / cos
    x0, y0, x1, y1 = x0 - pad, y0 - pad, x1 + pad, y1 + pad
    size = max(x1 - x0, y1 - y0)
    zoom = min(19, math.floor(math.log2(2 * geo.HALF / 256 / (size / 3600))))
    sources = _sources(lat, place["lon"])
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


def _align_global(folder, m, place):
    """Plně automatické hledání přes 360°, měřítka a širší okolí (bez znalosti natočení a výšky)."""
    lat, lon = place["lat"], place["lon"]
    cos = math.cos(math.radians(lat))
    z0 = geo.to_merc(lat, lon)
    diag_m = math.hypot(m["width"], m["height"]) * m["gsd"] * place["scale"]
    radius = max(450.0, min(800.0, 0.8 * diag_m))
    pad = radius / cos
    zoom = 17 if radius <= 750 else 16

    prev = render.preview(folder, m, side=1200)
    prev_m_per_px = m["gsd"] * place["scale"] * (m["width"] / prev.shape[1])
    mine_gray = cv2.cvtColor(prev[..., :3], cv2.COLOR_BGR2GRAY)
    mine_mask = cv2.erode((prev[..., 3] > 200).astype(np.uint8), np.ones((7, 7), np.uint8), borderValue=0)
    if mine_mask.sum() < 400:
        return None

    for name, url in _sources(lat, lon):
        got = fetch(url, z0.real - pad, z0.imag - pad, z0.real + pad, z0.imag + pad, zoom)
        if not got:
            continue
        sat, origin, res = got
        sat_gray = cv2.cvtColor(sat, cv2.COLOR_BGR2GRAY)
        sat_m_per_px = res * cos

        # 1. Rychlý SIFT přes celé okolí (zvládne libovolné natočení i měřítko ve stejné sezóně).
        fit = _by_features(mine_gray, mine_mask * 255, sat_gray, reach=None, min_inliers=16)
        if fit:
            a, b, _ = fit
            s_prev = prev.shape[1] / m["width"]
            A_merc = res * a * s_prev
            sc_rel = abs(A_merc) * cos / (m["gsd"] * place["scale"])
            if 0.2 < sc_rel < 4.0:
                B_merc = origin + res * b
                cm = A_merc * complex(m["width"] / 2, m["height"] / 2) + B_merc
                la, lo = geo.from_merc(cm)
                rot = (math.degrees(cmath.phase(A_merc)) + 180) % 360 - 180
                cand = {"lat": la, "lon": lo, "scale": place["scale"] * sc_rel, "rotation": rot}
                refined = _align_local(folder, m, cand, margin=80.0)
                final = refined[0] if refined else cand
                moved = abs(geo.to_merc(final["lat"], final["lon"]) - z0) * cos
                return final, name, moved

        # 2. Hrubé hledání přes 360° a měřítka (hrany + jas funguje i mezi zimou a létem).
        coarse_res = max(1.5, min(3.2, (2 * radius) / 430))
        s_sat = sat_m_per_px / coarse_res
        sat_small = cv2.resize(sat_gray, None, fx=s_sat, fy=s_sat, interpolation=cv2.INTER_AREA)
        be = _edges(sat_small)
        bg = cv2.GaussianBlur(sat_small.astype(np.float32), (0, 0), 2.5)
        be2, bg2 = be * be, bg * bg

        scales = [0.25, 0.32, 0.40, 0.50, 0.63, 0.78, 0.98, 1.22, 1.55]
        rots = list(range(0, 360, 6))
        scaled = {}
        for sc in scales:
            f = prev_m_per_px * sc / coarse_res
            tw, th = max(8, round(prev.shape[1] * f)), max(8, round(prev.shape[0] * f))
            if max(tw, th) >= min(be.shape) - 10:
                continue
            mg = cv2.resize(mine_gray, (tw, th), interpolation=cv2.INTER_AREA)
            mm = (cv2.resize(mine_mask, (tw, th), interpolation=cv2.INTER_AREA) > 0.5).astype(np.uint8)
            mm = cv2.erode(mm, np.ones((3, 3), np.uint8), borderValue=0)
            if mm.sum() < 80:
                continue
            scaled[sc] = (_edges(mg), cv2.GaussianBlur(mg.astype(np.float32), (0, 0), 2.5), mm)
        if not scaled:
            continue

        def eval_one(args):
            sc, rot = args
            me, mgl, mm = scaled[sc]
            h, w = me.shape
            rad = math.radians(rot)
            c, s = math.cos(rad), math.sin(rad)
            nw = int(math.ceil(abs(w * c) + abs(h * s))) + 2
            nh = int(math.ceil(abs(w * s) + abs(h * c))) + 2
            if nw >= be.shape[1] - 4 or nh >= be.shape[0] - 4:
                return -1.0, 0.0, sc, rot, (0, 0), (nw, nh)
            M = np.array([[c, -s, nw / 2 - (c * w / 2 - s * h / 2)],
                          [s, c, nh / 2 - (s * w / 2 + c * h / 2)]], np.float64)
            ww = cv2.warpAffine(mm, M, (nw, nh), flags=cv2.INTER_NEAREST).astype(np.float32)
            n = float(ww.sum())
            if n < 80:
                return -1.0, 0.0, sc, rot, (0, 0), (nw, nh)
            re = _ncc(be, be2, cv2.warpAffine(me, M, (nw, nh), flags=cv2.INTER_LINEAR), ww, n)
            rg = _ncc(bg, bg2, cv2.warpAffine(mgl, M, (nw, nh), flags=cv2.INTER_LINEAR), ww, n)
            if re is None or rg is None:
                return -1.0, 0.0, sc, rot, (0, 0), (nw, nh)
            r = 0.5 * re + 0.5 * rg
            _, top, _, loc = cv2.minMaxLoc(r)
            z = (float(top) - float(r.mean())) / float(r.std() + 1e-6)
            return float(top), z, sc, rot, loc, (nw, nh)

        grid = [(sc, rot) for sc in scaled for rot in rots]
        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(eval_one, grid))

        # Vybereme několik nejlepších odlišných kandidátů podle z-skóre a ověříme je jemněji.
        results.sort(key=lambda x: x[1], reverse=True)
        cands = []
        for top, z, sc, rot, loc, (nw, nh) in results:
            if top < 0.15 or z < 2.5:
                continue
            cm = origin + res * complex((loc[0] + nw / 2) / s_sat, (loc[1] + nh / 2) / s_sat)
            if all(abs(cm - c[0]) * cos > 40 or abs(((rot - c[2] + 180) % 360) - 180) > 18 for c in cands):
                cands.append((cm, sc, rot, top, z))
            if len(cands) >= 5:
                break

        best_hit = None
        for cm, sc, rot, _, _ in cands:
            la, lo = geo.from_merc(cm)
            cand = {"lat": la, "lon": lo, "scale": place["scale"] * sc, "rotation": (rot + 180) % 360 - 180}
            # Ověření na detailnějším snímku přes _by_edges.
            x0c, y0c, x1c, y1c = render.bounds(m, cand)
            p2 = 90.0 / cos
            z_fine = min(18, math.floor(math.log2(2 * geo.HALF / 256 / (max(x1c - x0c, y1c - y0c) / 2800))))
            got2 = fetch(url, x0c - p2, y0c - p2, x1c + p2, y1c + p2, z_fine)
            if not got2:
                continue
            sat2, org2, res2 = got2
            mine2 = render.read_map(folder, m, cand, org2, res2, sat2.shape[1], sat2.shape[0])
            if mine2 is None:
                continue
            fit2 = _by_edges(cv2.cvtColor(mine2[..., :3], cv2.COLOR_BGR2GRAY), mine2[..., 3],
                             cv2.cvtColor(sat2, cv2.COLOR_BGR2GRAY), 110.0 / cos / res2)
            if not fit2:
                continue
            k, shift, score_val = fit2
            if not 0.7 < abs(k) < 1.45:
                continue
            old = geo.to_merc(cand["lat"], cand["lon"])
            new = org2 + res2 * (k * (old - org2) / res2 + shift)
            la2, lo2 = geo.from_merc(new)
            rot2 = (cand["rotation"] + math.degrees(cmath.phase(k)) + 180) % 360 - 180
            refined = {"lat": la2, "lon": lo2, "scale": cand["scale"] * abs(k), "rotation": rot2}
            if best_hit is None or score_val > best_hit[0]:
                best_hit = (score_val, refined)

        if best_hit is not None and best_hit[0] >= 0.28:
            final = best_hit[1]
            moved = abs(geo.to_merc(final["lat"], final["lon"]) - z0) * cos
            return final, name, moved
    return None


def align(folder, m, place, margin=60.0, rough=False):
    """Najde lepší umístění. Vrací (umístění, popis podkladu, posun v m) nebo None."""
    if not rough:
        hit = _align_local(folder, m, place, margin=margin)
        if hit:
            return hit
    return _align_global(folder, m, place)
