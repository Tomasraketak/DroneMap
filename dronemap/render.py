"""Vykreslení mozaiky do pyramidy dlaždic a čtení libovolného výřezu v mapě."""
import json
import math
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from . import geo
from .mosaic import MosaicError, imread

TILE = 512
SHARP = 60  # čím víc, tím užší přechod mezi snímky
MAX_SIDE = 120_000


class LRU:
    def __init__(self, size, load):
        self.size, self.load, self.data, self.lock = size, load, OrderedDict(), threading.Lock()

    def get(self, key):
        with self.lock:
            if key in self.data:
                self.data.move_to_end(key)
                return self.data[key]
        value = self.load(key)
        with self.lock:
            self.data[key] = value
            while len(self.data) > self.size:
                self.data.popitem(last=False)
        return value


def _save(path, rgba):
    ok, buf = cv2.imencode(".webp", rgba, [cv2.IMWRITE_WEBP_QUALITY, 90])
    path.write_bytes(buf.tobytes())


def _load_tile(path):
    if not Path(path).exists():
        return None
    img = imread(path, cv2.IMREAD_UNCHANGED)
    # Plně krycí WebP se načte bez průhlednosti.
    return img if img.shape[2] == 4 else cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)


def _shrink(img, w, h):
    """Zmenšení s průhledností, aby okraje netmavly."""
    f = img.astype(np.float32)
    f[..., :3] *= f[..., 3:] / 255
    return _unpremultiply(cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA))


def _unpremultiply(f):
    alpha = f[..., 3:]
    f[..., :3] *= 255 / np.maximum(alpha, 1)
    return np.clip(f + 0.5, 0, 255).astype(np.uint8)


def render(sol, out_dir, progress=lambda f: None):
    """Zapíše dlaždice a vrátí popis mozaiky (rozměry, m/px, střed v lokálních metrech)."""
    out_dir = Path(out_dir)
    A, B = sol.A, sol.B
    fw, fh = sol.size
    gsd = float(np.median(np.abs(A)))
    corners = np.array([complex(sx * fw / 2, sy * fh / 2) for sx in (-1, 1) for sy in (-1, 1)])
    ext = A[:, None] * corners + B[:, None]
    x0, y0 = ext.real.min(), ext.imag.min()
    width = math.ceil((ext.real.max() - x0) / gsd)
    height = math.ceil((ext.imag.max() - y0) / gsd)
    if max(width, height) > MAX_SIDE:
        raise MosaicError("Mozaika vychází nesmyslně velká, snímky se nepodařilo spolehlivě spojit.")
    bx0, bx1 = ext.real.min(1), ext.real.max(1)
    by0, by1 = ext.imag.min(1), ext.imag.max(1)
    scale_a = np.abs(A)
    diag_px = math.hypot(fw, fh)
    # Při proměnlivé výšce letu preferujeme ostřejší (nižší) snímky, ale okraje se plynule prolínají.
    res_pen = 0.15 * np.log(np.maximum(scale_a / gsd, 1e-3))
    cache = LRU(28, lambda i: imread(sol.frames[i].path))
    base = out_dir / "0"
    base.mkdir(parents=True, exist_ok=True)

    def one(tile):
        tx, ty = tile
        ox, oy, side = x0 + tx * TILE * gsd, y0 + ty * TILE * gsd, TILE * gsd
        cand = np.flatnonzero((bx0 < ox + side) & (bx1 > ox) & (by0 < oy + side) & (by1 > oy))
        if not len(cand):
            return
        g = np.linspace(0, side, 17)
        grid = (ox + g)[None, :] + 1j * (oy + g)[:, None]
        z = (grid[None] - B[cand, None, None]) / A[cand, None, None]
        # tolerance o jeden dílek mřížky v pixelech každého snímku, ať nezmizí nízko letící snímky
        pad_px = (TILE / 12) * gsd / np.maximum(scale_a[cand, None, None], 1e-9)
        inside = (np.abs(z.real) < fw / 2 + pad_px) & (np.abs(z.imag) < fh / 2 + pad_px)
        cost = np.where(inside, np.abs(z) / diag_px + res_pen[cand, None, None], np.inf)
        best = cost.min(0)
        near = cost < best + 6 / SHARP
        # Snímek blízko středu může mít v dlaždici okraj, proto ponechat i zálohu pod ním.
        order = np.argsort(np.where(np.isfinite(cost), cost, 1e18), axis=0)[:3]
        use = near.any((1, 2))
        for layer in order:
            use[np.unique(layer)] = True
        use &= inside.any((1, 2))

        px = ox + (np.arange(TILE) + 0.5) * gsd
        py = oy + (np.arange(TILE) + 0.5) * gsd
        Z = px[None, :] + 1j * py[:, None]
        acc, wsum = np.zeros((TILE, TILE, 3), np.float32), np.zeros((TILE, TILE), np.float32)
        nearest = np.interp(np.arange(TILE), np.linspace(0, TILE, 17), np.arange(17))
        nearest = cv2.remap(np.where(np.isfinite(best), best, 0).astype(np.float32),
                            np.tile(nearest.astype(np.float32), (TILE, 1)),
                            np.tile(nearest.astype(np.float32)[:, None], (1, TILE)), cv2.INTER_LINEAR)
        for i in cand[use]:
            zz = (Z - B[i]) / A[i]
            edge = np.minimum(fw / 2 - np.abs(zz.real), fh / 2 - np.abs(zz.imag)).astype(np.float32)
            if edge.max() <= 1:
                continue
            d = (np.abs(zz).astype(np.float32) / diag_px + float(res_pen[i])) - nearest
            w = np.clip((edge - 1) / (0.05 * fh), 0, 1) * np.exp(np.clip(-SHARP * d, -25, 25))
            inv = geo.affine(gsd / A[i], (complex(px[0], py[0]) - B[i]) / A[i] + complex(fw / 2 - 0.5, fh / 2 - 0.5))
            img = cv2.warpAffine(cache.get(i), inv, (TILE, TILE), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                 borderMode=cv2.BORDER_REPLICATE)
            acc += img * (sol.gains[i].astype(np.float32) * w[..., None])
            wsum += w
        ok = wsum > 1e-9
        if not ok.any():
            return
        acc[ok] /= wsum[ok][:, None]
        rgba = np.dstack([np.clip(acc + 0.5, 0, 255), ok * np.float32(255)]).astype(np.uint8)
        _save(base / f"{tx}_{ty}.webp", rgba)

    nx, ny = math.ceil(width / TILE), math.ceil(height / TILE)
    # hadovité pořadí = sousední dlaždice sdílejí načtené snímky
    tiles = [(x if y % 2 == 0 else nx - 1 - x, y) for y in range(ny) for x in range(nx)]
    with ThreadPoolExecutor(4) as pool:
        for k, _ in enumerate(pool.map(one, tiles)):
            progress(0.9 * (k + 1) / len(tiles))

    levels = 1
    while max(width, height) / 2 ** (levels - 1) > 1024:
        _build_level(out_dir, levels)
        levels += 1
    area = sum(int((_load_tile(f)[..., 3] > 0).sum())
               for f in (out_dir / str(levels - 1)).glob("*.webp")) * (gsd * 2 ** (levels - 1)) ** 2
    progress(1.0)
    return {"width": width, "height": height, "gsd": gsd, "levels": levels, "area": area,
            "centre": [x0 + width * gsd / 2, y0 + height * gsd / 2]}


def _build_level(out_dir, level):
    src, dst = out_dir / str(level - 1), out_dir / str(level)
    dst.mkdir(exist_ok=True)
    parents = {tuple(int(v) // 2 for v in f.stem.split("_")) for f in src.glob("*.webp")}

    def one(t):
        big = np.zeros((TILE * 2, TILE * 2, 4), np.uint8)
        for dy in (0, 1):
            for dx in (0, 1):
                f = src / f"{t[0] * 2 + dx}_{t[1] * 2 + dy}.webp"
                if f.exists():
                    big[dy * TILE:(dy + 1) * TILE, dx * TILE:(dx + 1) * TILE] = _load_tile(f)
        _save(dst / f"{t[0]}_{t[1]}.webp", _shrink(big, TILE, TILE))

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(one, parents))




_tiles = LRU(256, _load_tile)


def forget(folder):
    """Zapomene dlaždice letu, který se smazal nebo přepočítal."""
    with _tiles.lock:
        for key in [k for k in _tiles.data if k.startswith(str(folder))]:
            del _tiles.data[key]


def read_level(folder, level, x0, y0, w, h):
    out = np.zeros((h, w, 4), np.uint8)
    for ty in range(max(0, y0 // TILE), (y0 + h - 1) // TILE + 1):
        for tx in range(max(0, x0 // TILE), (x0 + w - 1) // TILE + 1):
            tile = _tiles.get(str(Path(folder) / str(level) / f"{tx}_{ty}.webp"))
            if tile is None:
                continue
            ax, ay = tx * TILE - x0, ty * TILE - y0
            sx, sy = max(0, -ax), max(0, -ay)
            ex, ey = min(TILE, w - ax), min(TILE, h - ay)
            if ex > sx and ey > sy:
                out[ay + sy:ay + ey, ax + sx:ax + ex] = tile[sy:ey, sx:ex]
    return out


def read_map(folder, m, place, origin, res, w, h):
    """Výřez mapy na sever: origin = levý horní roh v mercatoru, res = m/px. BGRA, nebo None mimo let."""
    a, b = geo.placement_transform(place, m["width"], m["height"], m["gsd"])
    ia, ib = geo.invert(a, b)
    level = min(m["levels"] - 1, max(0, math.floor(math.log2(res * abs(ia)) + 0.01)))
    f = 2**level
    c = [((origin + res * complex(x, y)) * ia + ib) / f for x in (0, w) for y in (0, h)]
    x0, x1 = math.floor(min(z.real for z in c)) - 2, math.ceil(max(z.real for z in c)) + 2
    y0, y1 = math.floor(min(z.imag for z in c)) - 2, math.ceil(max(z.imag for z in c)) + 2
    x0, y0 = max(x0, -2), max(y0, -2)
    x1, y1 = min(x1, math.ceil(m["width"] / f) + 2), min(y1, math.ceil(m["height"] / f) + 2)
    if x1 <= x0 or y1 <= y0:
        return None
    src = read_level(folder, level, x0, y0, x1 - x0, y1 - y0)
    if not src[..., 3].any():
        return None
    src = src.astype(np.float32)
    src[..., :3] *= src[..., 3:] / 255
    half = complex(0.5, 0.5)
    M = geo.affine(res * ia / f, ((origin + res * half) * ia + ib) / f - complex(x0, y0) - half)
    if res * abs(ia) / f > 2.5:  # hodně oddálená mapa: předem zmenšit, ať to nezrní
        src = cv2.blur(src, (int(res * abs(ia) / f),) * 2)
    out = cv2.warpAffine(src, M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    return _unpremultiply(out)


def bounds(m, place):
    """(x0, y0, x1, y1) v mercatoru s osou y dolů."""
    a, b = geo.placement_transform(place, m["width"], m["height"], m["gsd"])
    c = [a * complex(x, y) + b for x in (0, m["width"]) for y in (0, m["height"])]
    return min(z.real for z in c), min(z.imag for z in c), max(z.real for z in c), max(z.imag for z in c)


def preview(folder, m, side=2048):
    level = m["levels"] - 1
    while level and max(m["width"], m["height"]) / 2**level < side / 2:
        level -= 1
    w, h = max(1, round(m["width"] / 2**level)), max(1, round(m["height"] / 2**level))
    img = read_level(folder, level, 0, 0, w, h)
    s = min(1, side / max(w, h))
    return _shrink(img, max(1, round(w * s)), max(1, round(h * s))) if s < 1 else img


def write_meta(path, data):
    tmp = Path(path).with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), "utf-8")
    tmp.replace(path)
