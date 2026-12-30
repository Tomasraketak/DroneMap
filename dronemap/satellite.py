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


def _align_global(folder, m, place, start_offset=None):
    """Plně automatické hledání přes 360°, měřítka a širší okolí (bez znalosti natočení a výšky)."""
    lat, lon = place["lat"], place["lon"]
    cos = math.cos(math.radians(lat))
    z0 = geo.to_merc(lat, lon)
    diag_m = math.hypot(m["width"], m["height"]) * m["gsd"] * place["scale"]
    radius = max(550.0, min(850.0, 0.85 * diag_m))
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

        scales = [0.25, 0.32, 0.40, 0.50, 0.63, 0.78, 0.98, 1.22, 1.55, 1.95, 2.45]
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

        z0_px = (z0 - origin) / res * s_sat
        max_start_px = 180.0 / coarse_res

        def run_coarse(use_start):
            def eval_one(args):
                sc, rot = args
                me, mgl, mm = scaled[sc]
                h, w = me.shape
                rad = math.radians(rot)
                c, s = math.cos(rad), math.sin(rad)
                nw = int(math.ceil(abs(w * c) + abs(h * s))) + 2
                nh = int(math.ceil(abs(w * s) + abs(h * c))) + 2
                if nw >= be.shape[1] - 4 or nh >= be.shape[0] - 4:
                    return -1.0, 0.0, 0.0, sc, rot, (0, 0), (nw, nh)
                M = np.array([[c, -s, nw / 2 - (c * w / 2 - s * h / 2)],
                              [s, c, nh / 2 - (s * w / 2 + c * h / 2)]], np.float64)
                ww = cv2.warpAffine(mm, M, (nw, nh), flags=cv2.INTER_NEAREST).astype(np.float32)
                n = float(ww.sum())
                if n < 80:
                    return -1.0, 0.0, 0.0, sc, rot, (0, 0), (nw, nh)
                re = _ncc(be, be2, cv2.warpAffine(me, M, (nw, nh), flags=cv2.INTER_LINEAR), ww, n)
                rg = _ncc(bg, bg2, cv2.warpAffine(mgl, M, (nw, nh), flags=cv2.INTER_LINEAR), ww, n)
                if re is None or rg is None:
                    return -1.0, 0.0, 0.0, sc, rot, (0, 0), (nw, nh)
                r = 0.5 * re + 0.5 * rg
                rmean, rstd = float(r.mean()), float(r.std() + 1e-6)
                if use_start:
                    exp_loc = z0_px - complex(nw / 2, nh / 2) - start_offset * place["scale"] * sc * cmath.exp(1j * rad) / coarse_res
                    x0r = max(0, int(math.floor(exp_loc.real - max_start_px)))
                    y0r = max(0, int(math.floor(exp_loc.imag - max_start_px)))
                    x1r = min(r.shape[1], int(math.ceil(exp_loc.real + max_start_px)))
                    y1r = min(r.shape[0], int(math.ceil(exp_loc.imag + max_start_px)))
                    if x1r <= x0r or y1r <= y0r:
                        return -1.0, 0.0, 0.0, sc, rot, (0, 0), (nw, nh)
                    _, top, _, loc_sub = cv2.minMaxLoc(r[y0r:y1r, x0r:x1r])
                    loc = (loc_sub[0] + x0r, loc_sub[1] + y0r)
                else:
                    _, top, _, loc = cv2.minMaxLoc(r)
                z = (float(top) - rmean) / rstd
                # Váha podle odmocniny měřítka (n^0.25), aby malá měřítka nepřebíjela správnou velikost.
                snr = float(top) * (n ** 0.25)
                return float(top), z, snr, sc, rot, loc, (nw, nh)

            grid = [(sc, rot) for sc in scaled for rot in rots]
            with ThreadPoolExecutor(4) as pool:
                return list(pool.map(eval_one, grid))

        results = run_coarse(use_start=start_offset is not None)
        if start_offset is not None and not any(t >= 0.20 and z >= 2.0 for t, z, *_ in results):
            results = run_coarse(use_start=False)

        # Vybereme špičkové kandidáty podle SNR (top * n^0.25) i podle z-skóre.
        cands = []
        for key_fn, limit in ((lambda x: x[2], 8), (lambda x: x[1], 12)):
            for top, z, snr, sc, rot, loc, (nw, nh) in sorted(results, key=key_fn, reverse=True):
                if top < 0.15 or z < 2.0:
                    continue
                cm = origin + res * complex((loc[0] + nw / 2) / s_sat, (loc[1] + nh / 2) / s_sat)
                if all(abs(cm - c[0]) * cos > 40 or abs(((rot - c[2] + 180) % 360) - 180) > 18 for c in cands):
                    cands.append((cm, sc, rot, top, z))
                if len(cands) >= limit:
                    break

        # 3. Rychlé ověření všech kandidátů přímo na staženém snímku (bez dalších dotazů).
        fe = _edges(sat_gray)
        fg = cv2.GaussianBlur(sat_gray.astype(np.float32), (0, 0), 3.0)
        fe2, fg2 = fe * fe, fg * fg
        verified = []
        for cm, sc, rot, _, _ in cands:
            la, lo = geo.from_merc(cm)
            cand = {"lat": la, "lon": lo, "scale": place["scale"] * sc, "rotation": (rot + 180) % 360 - 180}
            f = prev_m_per_px * sc / sat_m_per_px
            tw, th = max(8, round(prev.shape[1] * f)), max(8, round(prev.shape[0] * f))
            rad = math.radians(rot)
            c, s = math.cos(rad), math.sin(rad)
            nw, nh = int(math.ceil(abs(tw * c) + abs(th * s))) + 2, int(math.ceil(abs(tw * s) + abs(th * c))) + 2
            cx_s, cy_s = int((cm.real - origin.real) / res), int((cm.imag - origin.imag) / res)
            mp = int(45.0 / sat_m_per_px)
            x0c, y0c = max(0, cx_s - nw // 2 - mp), max(0, cy_s - nh // 2 - mp)
            x1c, y1c = min(sat.shape[1], cx_s + nw // 2 + mp), min(sat.shape[0], cy_s + nh // 2 + mp)
            if x1c - x0c <= nw + 2 or y1c - y0c <= nh + 2:
                continue
            mg = cv2.resize(mine_gray, (tw, th), interpolation=cv2.INTER_AREA)
            mm = cv2.erode((cv2.resize(mine_mask, (tw, th), interpolation=cv2.INTER_AREA) > 0.5).astype(np.uint8),
                           np.ones((5, 5), np.uint8), borderValue=0)
            me, mgl = _edges(mg), cv2.GaussianBlur(mg.astype(np.float32), (0, 0), 3.0)
            M = np.array([[c, -s, nw / 2 - (c * tw / 2 - s * th / 2)],
                          [s, c, nh / 2 - (s * tw / 2 + c * th / 2)]], np.float64)
            ww = cv2.warpAffine(mm, M, (nw, nh), flags=cv2.INTER_NEAREST).astype(np.float32)
            cnt = float(ww.sum())
            if cnt < 300:
                continue
            re = _ncc(fe[y0c:y1c, x0c:x1c], fe2[y0c:y1c, x0c:x1c], cv2.warpAffine(me, M, (nw, nh), flags=cv2.INTER_LINEAR), ww, cnt)
            rg = _ncc(fg[y0c:y1c, x0c:x1c], fg2[y0c:y1c, x0c:x1c], cv2.warpAffine(mgl, M, (nw, nh), flags=cv2.INTER_LINEAR), ww, cnt)
            if re is None or rg is None:
                continue
            rm = 0.65 * re + 0.35 * rg
            _, top, _, loc = cv2.minMaxLoc(rm)
            cm_ref = origin + res * complex(x0c + loc[0] + nw / 2, y0c + loc[1] + nh / 2)
            la_r, lo_r = geo.from_merc(cm_ref)
            cand_ref = {"lat": la_r, "lon": lo_r, "scale": cand["scale"], "rotation": cand["rotation"]}
            verified.append((float(top) * (cnt ** 0.25), float(top), cand_ref))

        verified.sort(key=lambda x: x[0], reverse=True)

        # 4. Detailní doladění nejlepších 2 ověřených kandidátů na zoom 18.
        best_hit = None
        for snr_v, _, cand in verified[:2]:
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
            rank = score_val * math.sqrt(max(refined["scale"], 0.1))
            if best_hit is None or rank > best_hit[0]:
                best_hit = (rank, score_val, refined)

        if best_hit is not None and best_hit[1] >= 0.28:
            final = best_hit[2]
            moved = abs(geo.to_merc(final["lat"], final["lon"]) - z0) * cos
            return final, name, moved
    return None


def align(folder, m, place, margin=60.0, rough=False, start_offset=None):
    """Najde lepší umístění. Vrací (umístění, popis podkladu, posun v m) nebo None."""
    if not rough:
        hit = _align_local(folder, m, place, margin=margin)
        if hit:
            return hit
    return _align_global(folder, m, place, start_offset=start_offset)


def _filter_anchors(hits, B_cur, max_dev):
    """Vyřadí lokální kotevní body, jejichž posun nesedí s okolními body."""
    if len(hits) < 3:
        return hits
    idxs = np.array([h[0] for h in hits])
    pos = B_cur[idxs]
    shifts = np.array([h[1] - B_cur[h[0]] for h in hits])
    keep = []
    for k, h in enumerate(hits):
        dists = np.abs(pos - pos[k])
        order = np.argsort(dists)
        nbrs = [j for j in order if dists[j] < 250.0][:6]
        if len(nbrs) < 3:
            nbrs = list(order[: min(5, len(hits))])
        med = complex(float(np.median(shifts[nbrs].real)), float(np.median(shifts[nbrs].imag)))
        if abs(shifts[k] - med) <= max_dev:
            keep.append(h)
    return keep


def refine_solution(sol, m, place, source=None):
    """Najde desítky lokálních kotevních bodů ze satelitu a společně vyrovná všechny snímky.

    Používá čistou korelaci hran (odolnou proti zimním stínům stromů, které jinak tahají jasovou
    korelaci stranou) ve dvou průchodech (hrubý ±65 m na zoom 18 a jemný ±25 m na zoom 19).
    Při úspěchu aktualizuje sol.A, sol.B, sol.anchor, sol.fitted a vrátí počet použitých bodů.
    """
    from . import mosaic

    n = len(sol.frames)
    if n < 3 or not sol.edges:
        return 0
    lat0, lon0 = place["lat"], place["lon"]
    cos = math.cos(math.radians(lat0))
    merc0 = geo.to_merc(lat0, lon0)
    m_centre = complex(*m["centre"])
    rot_c = place["scale"] * cmath.exp(1j * math.radians(place["rotation"]))
    A_w0 = sol.A * rot_c
    B_w0 = (sol.B - m_centre) * rot_c

    fw, fh = sol.size
    corners = np.array([complex(sx * fw / 2, sy * fh / 2) for sx in (-1, 1) for sy in (-1, 1)])
    ext_w = A_w0[:, None] * corners + B_w0[:, None]
    span_m = max(ext_w.real.max() - ext_w.real.min(), ext_w.imag.max() - ext_w.imag.min())
    pad = 110.0 / cos
    sources = _sources(lat0, lon0)
    if source:
        sources = sorted(sources, key=lambda s: s[0] != source)

    def load_sat(zoom):
        for _, url in sources:
            got = fetch(
                url,
                merc0.real + ext_w.real.min() / cos - pad,
                merc0.imag + ext_w.imag.min() / cos - pad,
                merc0.real + ext_w.real.max() / cos + pad,
                merc0.imag + ext_w.imag.max() / cos + pad,
                zoom,
            )
            if got:
                sat_img, org, r_val = got
                sg = cv2.cvtColor(sat_img, cv2.COLOR_BGR2GRAY)
                be_img = _edges(sg)
                return sat_img, sg, be_img, be_img * be_img, org, r_val
        return None

    z_coarse = 18 if span_m < 1400 else 17
    sat_c = load_sat(z_coarse)
    if not sat_c:
        return 0
    sat_f = load_sat(19) if span_m < 950 else None
    frame_cache = render.LRU(40, lambda i: mosaic.imread(sol.frames[i].path))

    def match_one(idx, A_cur, B_cur, sat_pack, search_m, patch_r, rot_range, sc_range, min_r, min_z, try_sift):
        sat, sat_gray, be, be2, origin, res = sat_pack
        sat_m_per_px = res * cos
        lo, hi = max(0, idx - patch_r), min(n, idx + patch_r + 1)
        sub = list(range(lo, hi))
        sub_ext = A_cur[sub, None] * corners + B_cur[sub, None]
        px_ext = (merc0 + sub_ext / cos - origin) / res
        x0p = max(0, int(math.floor(px_ext.real.min())) - 4)
        y0p = max(0, int(math.floor(px_ext.imag.min())) - 4)
        x1p = min(sat.shape[1], int(math.ceil(px_ext.real.max())) + 4)
        y1p = min(sat.shape[0], int(math.ceil(px_ext.imag.max())) + 4)
        pw, ph = x1p - x0p, y1p - y0p
        if pw < 36 or ph < 36:
            return None
        acc = np.zeros((ph, pw, 3), np.float32)
        wsum = np.zeros((ph, pw), np.float32)
        ones = np.ones((fh, fw), np.float32)
        for j in sub:
            img = frame_cache.get(j)
            step_px = res * cos / A_cur[j]
            off_px = ((origin + res * complex(x0p, y0p) - merc0) * cos - B_cur[j]) / A_cur[j] + complex(fw / 2, fh / 2)
            M = geo.affine(step_px, off_px)
            w_m = cv2.warpAffine(ones, M, (pw, ph), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            acc += cv2.warpAffine(img, M, (pw, ph), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP) * w_m[..., None]
            wsum += w_m
        ok = wsum > 0.5
        if ok.sum() < 1200:
            return None
        patch = np.zeros((ph, pw, 3), np.uint8)
        patch[ok] = np.clip(acc[ok] / wsum[ok][:, None], 0, 255).astype(np.uint8)
        mg = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        mm = cv2.erode(ok.astype(np.uint8), np.ones((5, 5), np.uint8), borderValue=0)
        if mm.sum() < 600:
            return None

        sp = int(search_m / sat_m_per_px)
        sx0, sy0 = max(0, x0p - sp), max(0, y0p - sp)
        sx1, sy1 = min(sat.shape[1], x1p + sp), min(sat.shape[0], y1p + sp)
        b_px = (merc0 + B_cur[idx] / cos - origin) / res

        if try_sift:
            p, dp = _features(mg, mm * 255, nfeatures=2000)
            q, dq = _features(sat_gray[sy0:sy1, sx0:sx1], nfeatures=3000)
            mt = _ratio_match(cv2.BFMatcher(cv2.NORM_L2), dp, dq, 0.80)
            if len(mt) >= 10:
                fit = _similarity(p[mt[:, 0]], q[mt[:, 1]], 4.0, 10)
                if fit:
                    ka, kb, mask_ok = fit
                    if 0.65 < abs(ka) < 1.5 and abs(cmath.phase(ka)) < math.radians(15):
                        b_px_new = complex(sx0, sy0) + ka * (b_px - complex(x0p, y0p)) + kb
                        b_world_new = (origin + res * b_px_new - merc0) * cos
                        if abs(b_world_new - B_cur[idx]) <= search_m:
                            return idx, b_world_new, 1.0, float(mask_ok.sum())

        s = min(1.0, 450 / max(pw, ph))
        if s < 0.95:
            mg_s = cv2.resize(mg, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            mm_s = (cv2.resize(mm, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) > 0.5).astype(np.uint8)
            s_crop = cv2.resize(sat_gray[sy0:sy1, sx0:sx1], (max(1, round((sx1 - sx0) * s)), max(1, round((sy1 - sy0) * s))),
                                interpolation=cv2.INTER_AREA)
            be_c = _edges(s_crop)
            be2_c = be_c * be_c
        else:
            s = 1.0
            mg_s, mm_s = mg, mm
            be_c, be2_c = be[sy0:sy1, sx0:sx1], be2[sy0:sy1, sx0:sx1]
        h0, w0 = mg_s.shape
        if h0 >= be_c.shape[0] - 2 or w0 >= be_c.shape[1] - 2:
            return None
        centre_p = complex(w0 / 2, h0 / 2)
        best = (-1.0, 0.0, 0.0, 0.0, 1 + 0j, (0, 0), (w0, h0))
        r_mask = max(6, int(round(14.0 / sat_m_per_px * s)))
        for sc in sc_range:
            tw, th = max(8, round(w0 * sc)), max(8, round(h0 * sc))
            mg_sc = mg_s if abs(sc - 1.0) < 1e-3 else cv2.resize(mg_s, (tw, th), interpolation=cv2.INTER_AREA)
            mm_sc = mm_s if abs(sc - 1.0) < 1e-3 else (cv2.resize(mm_s, (tw, th), interpolation=cv2.INTER_AREA) > 0.5).astype(np.uint8)
            ae_sc = _edges(mg_sc)
            for rot in range(*rot_range):
                rad = math.radians(rot)
                c_r, s_r = math.cos(rad), math.sin(rad)
                nw = int(math.ceil(abs(tw * c_r) + abs(th * s_r))) + 2
                nh = int(math.ceil(abs(tw * s_r) + abs(th * c_r))) + 2
                if nw >= be_c.shape[1] - 2 or nh >= be_c.shape[0] - 2:
                    continue
                M = np.array([[c_r, -s_r, nw / 2 - (c_r * tw / 2 - s_r * th / 2)],
                              [s_r, c_r, nh / 2 - (s_r * tw / 2 + c_r * th / 2)]], np.float64)
                ww = cv2.warpAffine(mm_sc, M, (nw, nh), flags=cv2.INTER_NEAREST).astype(np.float32)
                cnt = float(ww.sum())
                if cnt < 350:
                    continue
                re = _ncc(be_c, be2_c, cv2.warpAffine(ae_sc, M, (nw, nh), flags=cv2.INTER_LINEAR), ww, cnt)
                if re is None:
                    continue
                _, top, _, loc = cv2.minMaxLoc(re)
                rmean, rstd = float(re.mean()), float(re.std() + 1e-6)
                z = (float(top) - rmean) / rstd
                score_val = float(top) * (cnt ** 0.15)
                if score_val > best[0] and z >= min_z:
                    # Test 2D ostrosti maxima mimo 14 m okolí (vyřadí plochý hřeben na rovné cestě/poli).
                    re_out = re.copy()
                    cv2.circle(re_out, loc, r_mask, -1.0, -1)
                    _, top2, _, _ = cv2.minMaxLoc(re_out)
                    margin_z = (float(top) - float(top2)) / rstd
                    if margin_z >= 0.35:
                        kk = sc * cmath.exp(1j * rad)
                        best = (score_val, float(top), z, margin_z, kk, loc, (nw, nh))
        _, top, z, margin_z, kk, loc, (nw, nh) = best
        if top < min_r or z < min_z or margin_z < 0.35:
            return None
        p_local = (b_px - complex(x0p, y0p)) * s
        p_rot = kk * (p_local - centre_p) + complex(nw / 2, nh / 2)
        b_px_new = complex(sx0, sy0) + (complex(loc[0], loc[1]) + p_rot) / s
        b_world_new = (origin + res * b_px_new - merc0) * cos
        return idx, b_world_new, top, z

    A_cur, B_cur = A_w0.copy(), B_w0.copy()
    used_anchors = 0
    passes = [
        # (sat_pack, max_samples, search_m, patch_r, rot_range, sc_range, min_r, min_z, max_dev, sigma, try_sift)
        (sat_c, 32, 42.0, 1, (-12, 13, 3), (0.72, 0.82, 0.92, 1.0, 1.10, 1.22), 0.10, 3.6, 18.0, 3.0, False),
        (sat_f or sat_c, 45, 32.0, 0, (-10, 11, 2), (0.70, 0.80, 0.90, 1.0, 1.10), 0.10, 3.6, 14.0, 1.2, True),
    ]
    for sat_pack, max_s, search_m, patch_r, rot_range, sc_range, min_r, min_z, max_dev, sigma, try_sift in passes:
        step = max(1, n // max_s)
        idxs = list(range(0, n, step))
        if (n - 1) not in idxs:
            idxs.append(n - 1)
        with ThreadPoolExecutor(4) as pool:
            hits = [h for h in pool.map(
                lambda i: match_one(i, A_cur, B_cur, sat_pack, search_m, patch_r, rot_range, sc_range, min_r, min_z, try_sift),
                idxs,
            ) if h]
        good = _filter_anchors(hits, B_cur, max_dev)
        if len(good) < 3:
            continue
        prior = np.full(n, np.nan + 0j)
        for idx, b_new, _, _ in good:
            prior[idx] = b_new
        A_try, B_try = mosaic.refine(sol, A_cur, B_cur, prior, sigma=sigma)
        if not (np.all(np.isfinite(A_try)) and np.all(np.isfinite(B_try))):
            continue
        ratio_med = float(np.median(np.abs(A_try))) / max(float(np.median(np.abs(A_w0))), 1e-9)
        if 0.4 < ratio_med < 2.5:
            A_cur, B_cur = A_try, B_try
            used_anchors = len(good)

    if used_anchors < 3:
        return 0
    sol.A, sol.B, sol.anchor, sol.fitted = A_cur, B_cur, (lat0, lon0), True
    return used_anchors
