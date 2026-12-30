"""Z videa na polohy snímků: výběr snímků, párování a společné vyrovnání.

Každý snímek i má podobnost z -> A[i]*z + B[i], která převádí pixely (počátek ve
středu snímku) na lokální metry. Kamera mířící kolmo dolů na gimbalu jiný model
nepotřebuje a soustava rovnic pro A, B je díky tomu lineární.
"""
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from . import geo

WORK_W = 1600  # šířka obrazu pro hledání bodů
SAMPLE_HZ = 4
STEP = 0.12  # nový snímek po posunu o 12 % šířky (cca 80% podélný překryv)
FOV = 36 / 24  # šířka záběru / výška letu; objektiv Mini 2 SE odpovídá 24 mm
PIXEL_SIGMA = 2.5  # px; náklon gimbalu a nerovný terén
GPS_SIGMA = 6.0  # m; titulky mívají jen 4 desetinná místa


class MosaicError(Exception):
    """Chyba srozumitelná uživateli."""


@dataclass
class Frame:
    path: Path
    pts: np.ndarray  # komplexní, pracovní pixely od středu
    desc: np.ndarray
    small: np.ndarray
    gps: tuple | None
    height: float


@dataclass
class Edge:
    i: int
    j: int
    a: complex  # z_i = a*z_j + b
    b: complex
    p: np.ndarray
    q: np.ndarray
    ratio: np.ndarray  # log poměr jasu i/j po kanálech


@dataclass
class Solution:
    frames: list
    A: np.ndarray
    B: np.ndarray
    gains: np.ndarray
    size: tuple  # (w, h) uložených snímků
    k: float  # uložený pixel / pracovní pixel
    anchor: tuple | None  # lat, lon lokálního počátku; None bez GPS
    warnings: list = field(default_factory=list)
    fitted: bool = False
    edges: list = field(default_factory=list)


def imwrite(path, img, params=()):
    """cv2.imwrite na Windows neumí diakritiku v cestě."""
    ok, buf = cv2.imencode(Path(path).suffix, img, list(params))
    if not ok:
        raise OSError(f"Nelze zapsat {path}")
    Path(path).write_bytes(buf.tobytes())


def imread(path, flags=cv2.IMREAD_COLOR):
    return cv2.imdecode(np.fromfile(str(path), np.uint8), flags)


def open_video(path):
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise MosaicError(f"Video {Path(path).name} se nepodařilo otevřít.")
    return cap


def probe(path):
    cap = open_video(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if n <= 0 or w <= 0:
        raise MosaicError(f"Video {Path(path).name} je prázdné nebo poškozené.")
    return {"fps": fps, "duration": n / fps, "width": w, "height": h}


def _similarity(src, dst, thr, min_inliers):
    """RANSAC podobnost src -> dst. Vrací (a, b, maska) nebo None."""
    if len(src) < min_inliers:
        return None
    xy = lambda z: np.stack([z.real, z.imag], 1).astype(np.float32)
    M, mask = cv2.estimateAffinePartial2D(xy(src), xy(dst), method=cv2.RANSAC, ransacReprojThreshold=thr,
                                          maxIters=3000, confidence=0.999, refineIters=15)
    if M is None or mask.sum() < min_inliers:
        return None
    a = complex(M[0, 0], M[1, 0])
    if abs(a) < 1e-6:
        return None
    return a, complex(M[0, 2], M[1, 2]), mask.ravel().astype(bool)


def _ratio_match(matcher, d1, d2, ratio):
    if len(d1) < 2 or len(d2) < 2:
        return np.empty((0, 2), int)
    good = [(m[0].queryIdx, m[0].trainIdx) for m in matcher.knnMatch(d1, d2, k=2)
            if len(m) == 2 and m[0].distance < ratio * m[1].distance]
    return np.array(good, int).reshape(-1, 2)


def _match(fi, fj, i, j):
    m = _ratio_match(cv2.BFMatcher(cv2.NORM_L2), fi.desc.astype(np.float32), fj.desc.astype(np.float32), 0.75)
    p, q = fi.pts[m[:, 0]], fj.pts[m[:, 1]]
    fit = _similarity(q, p, 3.0, 20)
    if not fit:
        return None
    a, b, ok = fit
    if not 0.2 < abs(a) < 5.0 or ok.mean() < 0.2:
        return None
    p, q = p[ok], q[ok]
    # Hustý a rovnoměrně rozprostřený vzorek bodů v obou snímcích (důležité při změně výšky).
    cell_p = (p.real // 100).astype(int) * 1000 + (p.imag // 100).astype(int)
    cell_q = (q.real // 100).astype(int) * 1000 + (q.imag // 100).astype(int)
    keep = np.union1d(np.unique(cell_p, return_index=True)[1], np.unique(cell_q, return_index=True)[1])
    h, w = fi.small.shape[:2]
    s = w / WORK_W

    def colour(f, z):
        x = np.clip((z.real * s + w / 2).astype(int), 0, w - 1)
        y = np.clip((z.imag * s + h / 2).astype(int), 0, h - 1)
        return f.small[y, x].astype(float) + 4

    ratio = np.median(np.log(colour(fi, p) / colour(fj, q)), axis=0)
    return Edge(i, j, a, b, p[keep], q[keep], ratio)


def extract_frames(videos, tracks, out_dir, detail=1.0, progress=lambda f: None):
    """Projde videa a uloží jen snímky, které přinášejí nový kus terénu.

    videos: [{"path", "start", "end"}] v pořadí, v jakém vznikala.
    """
    sift = cv2.SIFT_create(nfeatures=5000, contrastThreshold=0.015)
    orb = cv2.ORB_create(nfeatures=800, fastThreshold=8)
    hamming = cv2.BFMatcher(cv2.NORM_HAMMING)
    heights = np.concatenate([t.height for t in tracks]) if tracks else np.array([])
    heights = heights[np.isfinite(heights)]
    # Vzlet a přistání: těsně nad zemí nesedí měřítko, ale proměnlivá výška za letu je v pořádku.
    min_h = min(15.0, 0.5 * float(np.percentile(heights, 75))) if len(heights) else 0.0

    infos = [probe(v["path"]) for v in videos]
    if len({(i["width"], i["height"]) for i in infos}) > 1:
        raise MosaicError("Videa v jednom letu musí mít stejné rozlišení. Přidejte je jako samostatné lety.")
    spans = [max(0.0, min(v.get("end") or i["duration"], i["duration"]) - (v.get("start") or 0))
             for v, i in zip(videos, infos)]
    total, done = sum(spans) or 1, 0.0
    W, H = infos[0]["width"], infos[0]["height"]
    size = (round(W * detail), round(H * detail))
    work = (WORK_W, round(H * WORK_W / W))
    centre = complex(work[0] / 2, work[1] / 2)
    frames, last = [], None

    for v, track, info, span in zip(videos, tracks, infos, spans):
        cap = open_video(v["path"])
        step = max(1, round(info["fps"] / SAMPLE_HZ))
        start = v.get("start") or 0.0
        n = int(start * info["fps"])
        if n:
            cap.set(cv2.CAP_PROP_POS_FRAMES, n)
        while n / info["fps"] <= start + span and cap.grab():
            t, use = n / info["fps"], n % step == 0
            n += 1
            if not use:
                continue
            progress((done + t - start) / total)
            gps = track.at(t)
            if gps and gps[2] < min_h:
                continue
            ok, img = cap.retrieve()
            if not ok:
                continue
            gray = cv2.cvtColor(cv2.resize(img, work, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            half = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            kp, desc = orb.detectAndCompute(half, None)
            pts = np.array([complex(*k.pt) for k in kp]) * 2 - centre if kp else np.empty(0, complex)
            if last is not None and desc is not None and last[1] is not None:
                m = _ratio_match(hamming, last[1], desc, 0.8)
                fit = _similarity(pts[m[:, 1]], last[0][m[:, 0]], 6.0, 25)
                if fit and abs(fit[1]) < STEP * WORK_W and abs(math.log(abs(fit[0]))) < 0.08 \
                        and abs(math.atan2(fit[0].imag, fit[0].real)) < 0.2:
                    continue
            last = (pts, desc)
            kp, desc = sift.detectAndCompute(gray, None)
            if desc is None:
                continue
            path = Path(out_dir) / f"{len(frames):05d}.jpg"
            stored = img if detail == 1 else cv2.resize(img, size, interpolation=cv2.INTER_AREA)
            imwrite(path, stored, (cv2.IMWRITE_JPEG_QUALITY, 93))
            small = cv2.blur(cv2.resize(img, (160, round(160 * H / W)), interpolation=cv2.INTER_AREA), (3, 3))
            # Body hned u kraje obrazu bývají zkreslené.
            z = np.array([complex(*k.pt) for k in kp]) - centre
            keep = (abs(z.real) < work[0] * 0.48) & (abs(z.imag) < work[1] * 0.48)
            frames.append(Frame(path, z[keep], desc[keep].astype(np.uint8), small,
                                gps[:2] if gps else None, gps[2] if gps else math.nan))
        cap.release()
        done += span
    if len(frames) < 2:
        raise MosaicError("Ve videu není dost pohybu nad terénem. Zkontrolujte ořez začátku a konce.")
    return frames, size, size[0] / WORK_W


def _lsq(rows, cols, vals, rhs, weights, n):
    """Vážené nejmenší čtverce přes normální rovnice (i komplexní)."""
    w = np.sqrt(weights)
    m = coo_matrix((vals * w[rows], (rows, cols)), shape=(len(rhs), n)).tocsc()
    mh = m.conj().T
    return np.atleast_1d(spsolve((mh @ m).tocsc(), mh @ (rhs * w)))


def _robust(res):
    s = max(1.5 * float(np.median(np.abs(res))), 1e-9)
    return 1 / (1 + (np.abs(res) / (2 * s)) ** 2)


def _components(n, edges):
    root = list(range(n))

    def find(x):
        while root[x] != x:
            root[x] = root[root[x]]
            x = root[x]
        return x

    for e in edges:
        root[find(e.i)] = find(e.j)
    groups = {}
    for x in range(n):
        groups.setdefault(find(x), []).append(x)
    return sorted(groups.values(), key=len, reverse=True)


def _average(n, edges):
    """Relativní polohy složit do jedné soustavy: nejdřív otočení a měřítko, pak posun."""
    logA = np.full(n, np.nan + 0j)
    nbr = [[] for _ in range(n)]
    for k, e in enumerate(edges):
        nbr[e.i].append((e.j, np.log(e.a), k))
        nbr[e.j].append((e.i, -np.log(e.a), k))
    seeds = []
    for s in range(n):  # kostra: počáteční odhad řeší přetečení úhlu přes 360°
        if not np.isnan(logA[s].real):
            continue
        logA[s] = 0
        seeds.append(s)
        stack = [s]
        while stack:
            x = stack.pop()
            for y, d, _ in nbr[x]:
                if np.isnan(logA[y].real):
                    logA[y] = logA[x] + d
                    stack.append(y)
    ei, ej = np.array([e.i for e in edges]), np.array([e.j for e in edges])
    ea, eb = np.array([e.a for e in edges]), np.array([e.b for e in edges])
    m, r = len(edges), np.arange(len(edges))
    rows = np.concatenate([r, r, m + np.arange(len(seeds))])
    cols = np.concatenate([ej, ei, seeds])
    vals = np.concatenate([np.ones(m), -np.ones(m), np.ones(len(seeds))])

    def solve(rhs):
        full, w = np.concatenate([rhs, np.zeros(len(seeds))]), np.ones(m + len(seeds))
        for _ in range(8):
            x = _lsq(rows, cols, vals, full, w, n)
            w[:m] = _robust(x[ej] - x[ei] - rhs)
        return x

    diff = np.log(ea)
    turns = np.round((logA[ej] - logA[ei] - diff).imag / (2 * math.pi))
    A = np.exp(solve(diff + 2j * math.pi * turns))
    return A, solve(A[ei] * eb)


def _joint(A, B, edges, prior, sigma):
    """Společné vyrovnání všech bodů a GPS; prior je cílová poloha středu (nebo nan).

    Gauss-Newton v log(A) s odchylkou měřenou v pixelech snímku i. Kdyby se měřila
    v metrech, vyplatilo by se řešení celou mapu smrštit do bodu.
    """
    n = len(A)
    i = np.concatenate([np.full(len(e.p), e.i) for e in edges])
    j = np.concatenate([np.full(len(e.p), e.j) for e in edges])
    p, q = np.concatenate([e.p for e in edges]), np.concatenate([e.q for e in edges])
    m, r = len(p), np.arange(len(p))
    g = np.flatnonzero(~np.isnan(prior.real))
    rows = np.concatenate([r, r, r, r, m + np.arange(len(g))])
    cols = np.concatenate([i, j, n + i, n + j, n + g])
    for _ in range(12):
        shift, rq = (B[i] - B[j]) / A[i], A[j] / A[i] * q
        res = p + shift - rq
        gap = B[g] - prior[g]
        vals = np.concatenate([rq - shift, -rq, 1 / A[i], -1 / A[i], np.ones(len(g))])
        w = np.concatenate([_robust(res) / PIXEL_SIGMA**2, 1 / sigma**2 / (1 + (np.abs(gap) / (3 * sigma)) ** 2)])
        x = _lsq(rows, cols, vals, -np.concatenate([res, gap]), w, 2 * n)
        A, B = A * np.exp(x[:n]), B + x[n:]
        if np.abs(x[:n]).max() < 1e-6:
            break
    return A, B


def refine(sol, A_world, B_world, prior, sigma=3.0, A_prior=None):
    """Doladí polohy a měřítka snímků podle kotevních bodů ze satelitu (GCP)."""
    if not sol.edges:
        return A_world, B_world
    A, B = A_world * sol.k, B_world.copy()
    n = len(A)
    i = np.concatenate([np.full(len(e.p), e.i) for e in sol.edges])
    j = np.concatenate([np.full(len(e.p), e.j) for e in sol.edges])
    p, q = np.concatenate([e.p for e in sol.edges]), np.concatenate([e.q for e in sol.edges])
    m, r = len(p), np.arange(len(p))
    g = np.flatnonzero(~np.isnan(prior.real))
    if not len(g):
        return A_world, B_world
    has_a = A_prior is not None and np.any(~np.isnan(A_prior.real))
    ga = np.flatnonzero(~np.isnan(A_prior.real)) if has_a else np.empty(0, int)
    rows = np.concatenate([r, r, r, r, m + np.arange(len(g)), m + len(g) + np.arange(len(ga))])
    cols = np.concatenate([i, j, n + i, n + j, n + g, ga])
    # Husté snímkové body mají tisíce rovnic; Huberova váha udrží kotevní body silné i při větším počátečním posunu.
    gcp_boost = max(4.0, len(p) / max(n * 8.0, 1.0))
    for _ in range(15):
        shift, rq = (B[i] - B[j]) / A[i], A[j] / A[i] * q
        res = p + shift - rq
        gap = B[g] - prior[g]
        gap_a = np.log(A[ga] / (A_prior[ga] * sol.k)) if len(ga) else np.empty(0, complex)
        vals = np.concatenate([rq - shift, -rq, 1 / A[i], -1 / A[i], np.ones(len(g)), np.ones(len(ga))])
        w_gcp = gcp_boost / sigma**2 / np.maximum(1.0, np.abs(gap) / (3 * sigma))
        # Měřítko a natočení z lokálního přichycení v jednotkách odpovídajících pixelovým rovnicím (|rq| ~ 0.2*WORK_W).
        a_scale = (0.2 * WORK_W / PIXEL_SIGMA) ** 2
        w_a = (gcp_boost * 0.25 * a_scale) / np.maximum(1.0, np.abs(gap_a) / 0.25) if len(ga) else np.empty(0, float)
        w = np.concatenate([_robust(res) / PIXEL_SIGMA**2, w_gcp, w_a])
        x = _lsq(rows, cols, vals, -np.concatenate([res, gap, gap_a]), w, 2 * n)
        A, B = A * np.exp(x[:n]), B + x[n:]
        if np.abs(x[:n]).max() < 1e-6:
            break
    return A / sol.k, B


def _fit_gps(z, g):
    """Robustní podobnost z -> g (nejmenší čtverce s převažováním)."""
    w = np.ones(len(z))
    for _ in range(10):
        zc, gc = np.average(z, weights=w), np.average(g, weights=w)
        a = np.sum(w * (g - gc) * np.conj(z - zc)) / np.sum(w * np.abs(z - zc) ** 2)
        b = gc - a * zc
        w = 1 / (1 + (np.abs(a * z + b - g) / 10) ** 2)
    return a, b


def _extent(z):
    return max(np.ptp(z.real), np.ptp(z.imag)) if len(z) else 0.0


def solve(frames, size, k, height=None, progress=lambda f: None):
    """Najde polohu všech snímků. height = výška letu zadaná uživatelem (m)."""
    n = len(frames)
    warnings = []
    with ThreadPoolExecutor() as pool:
        edges = [e for e in pool.map(lambda i: _match(frames[i], frames[i + 1], i, i + 1), range(n - 1)) if e]
        progress(0.3)
        if not edges:
            raise MosaicError("Snímky na sebe nenavazují. Pomůže letět pomaleji nebo výš a mít kameru kolmo dolů.")
        gps = np.array([geo.to_merc(*f.gps) if f.gps else complex(math.nan, math.nan) for f in frames])
        has = ~np.isnan(gps.real)
        anchor = None
        if has.sum() >= 3:
            anchor = geo.from_merc(complex(np.median(gps[has].real), np.median(gps[has].imag)))
            gps = (gps - geo.to_merc(*anchor)) * math.cos(math.radians(anchor[0]))

        heights = np.array([f.height for f in frames])
        known = heights[np.isfinite(heights) & (heights > 5)]
        alt = height or (float(np.median(known)) if len(known) else 100.0)
        px = alt * FOV / WORK_W  # metry na pracovní pixel podle výšky letu

        def alt_scale(c, A_arr):
            h_c = heights[c]
            ok_h = np.isfinite(h_c) & (h_c > 5)
            if ok_h.any() and height is None:
                return float(np.median((h_c[ok_h] * FOV / WORK_W) / np.abs(A_arr[c[ok_h]]))) + 0j
            return px / np.median(np.abs(A_arr[c])) + 0j

        tried = {(e.i, e.j) for e in edges}
        for rnd in range(3):
            A, B = _average(n, edges)
            pos, scale = np.full(n, np.nan + 0j), np.ones(n)
            for comp in _components(n, edges):
                c = np.array(comp)
                gc = c[has[c]]
                if anchor and len(gc) >= 3 and _extent(gps[gc]) > 60 and _extent(B[gc]) > 0:
                    a, b = _fit_gps(B[gc], gps[gc])
                elif anchor:
                    a = alt_scale(c, A)
                    b = np.median((gps[gc] - a * B[gc]).real) + 1j * np.median((gps[gc] - a * B[gc]).imag) \
                        if len(gc) else complex(math.nan, math.nan)
                else:
                    a, b = alt_scale(c, A), 0j
                pos[c], scale[c] = a * B[c] + b, np.abs(a * A[c])
                A[c], B[c] = a * A[c], pos[c]
            # Snímky, které by se podle odhadu měly překrývat (vedlejší řada, návrat, jiná výška).
            main = np.zeros(n, bool)
            main[_components(n, edges)[0]] = True
            pairs = set()
            for i in range(n):
                if np.isnan(pos[i].real) or (not anchor and not main[i]):
                    continue
                span = 0.5 * (scale + scale[i]) * WORK_W
                d = np.abs(pos - pos[i]) / np.maximum(span, 1e-6)
                ratio = np.maximum(scale / max(scale[i], 1e-9), scale[i] / np.maximum(scale, 1e-9))
                d = np.where(ratio < 5.0, d, np.inf)
                if not anchor:
                    d[~main] = np.inf
                near = [j for j in np.argsort(np.where(np.isnan(d), np.inf, d))[:60] if d[j] < 0.90]
                fwd = [j for j in near if j > i + 1][:10]
                back = [j for j in near if j < i - 1][:10]
                pairs |= {(i, j) for j in fwd} | {(j, i) for j in back}
            if rnd == 0 and not anchor:  # bez GPS mohou části navazovat kdekoliv
                comps = _components(n, edges)
                for c in comps[1:]:
                    ends = (c[0], c[-1])
                    pairs |= {tuple(sorted((x, y))) for x in ends for y in comps[0][:: max(1, len(comps[0]) // 60)]}
            pairs = sorted(pairs - tried)
            tried |= set(pairs)
            found = [e for e in pool.map(lambda ij: _match(frames[ij[0]], frames[ij[1]], *ij), pairs) if e]
            edges += found
            progress(0.3 + 0.2 * (rnd + 1))
            if not found:
                break

    # Ponechané části: s GPS každá dost dlouhá, bez GPS jen největší.
    comps = _components(n, edges)
    keep = [c for c in comps if len(c) >= 3 and has[c].sum() >= 3 and _extent(gps[c][has[c]]) > 60] if anchor else []
    keep = keep or comps[:1]
    idx = np.array(sorted(x for c in keep for x in c))
    if len(idx) < 0.9 * n:
        warnings.append(f"Do mapy se podařilo zapojit {len(idx)} z {n} snímků. Zbytek nenavazoval.")
    new = {int(o): m for m, o in enumerate(idx)}
    edges = [Edge(new[e.i], new[e.j], e.a, e.b, e.p, e.q, e.ratio) for e in edges if e.i in new and e.j in new]
    frames, gps, has, heights, n = [frames[x] for x in idx], gps[idx], has[idx], heights[idx], len(idx)

    for attempt in range(2):
        A, B = _average(n, edges)
        fitted = True
        for comp in _components(n, edges):
            c = np.array(comp)
            gc = c[has[c]]
            if anchor and len(gc) >= 3 and _extent(gps[gc]) > 60:
                a, b = _fit_gps(B[gc], gps[gc])
            else:
                fitted = False
                a = alt_scale(c, A)
                b = np.mean(gps[gc] - a * B[gc]) if len(gc) else -a * np.mean(B[c])
            A[c], B[c] = a * A[c], a * B[c] + b
        prior = np.where(has, gps, np.nan + 0j) if anchor and fitted else B.copy()
        sigma = GPS_SIGMA if anchor and fitted else max(_extent(B) * 0.2, 1.0)
        A, B = _joint(A, B, edges, prior, sigma)
        # Falešné shody (opakující se pole, střechy) poznáme podle velké odchylky v pixelech.
        edge_px = np.array([0.5 * (abs(A[e.i]) + abs(A[e.j])) for e in edges])
        err = np.array([np.median(np.abs(A[e.i] * e.p + B[e.i] - A[e.j] * e.q - B[e.j])) for e in edges]) / np.maximum(edge_px, 1e-9)
        good = err < max(0.03 * WORK_W, 4 * float(np.median(err)))
        pruned = [e for e, ok in zip(edges, good) if ok]
        if attempt or good.all() or len(_components(n, pruned)) != len(_components(n, edges)):
            break
        edges = pruned
    if anchor and not fitted:
        warnings.append("Let je krátký, natočení mapy z GPS nejde určit. Dorovnejte ho podle satelitu nebo ručně.")
    if not anchor:
        warnings.append("Video neobsahuje GPS. Mapu umístěte ručně a pak ji nechte dorovnat podle satelitu.")

    # Vyrovnání expozice mezi snímky.
    m, r = len(edges), np.arange(len(edges))
    rows = np.concatenate([r, r, m + np.arange(n)])
    cols = np.concatenate([[e.i for e in edges], [e.j for e in edges], np.arange(n)])
    vals = np.concatenate([np.ones(m), -np.ones(m), np.full(n, 0.1)])
    gains = np.stack([_lsq(rows, cols, vals, np.concatenate([[-e.ratio[ch] for e in edges], np.zeros(n)]),
                           np.ones(m + n), n) for ch in range(3)], 1)
    progress(1.0)
    return Solution(frames, A / k, B, np.exp(np.clip(gains, -0.7, 0.7)), size, k, anchor, warnings,
                    bool(anchor and fitted), edges)
