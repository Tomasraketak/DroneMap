"""Převody souřadnic.

Rovinné body jsou komplexní čísla x + iy, kde y míří dolů (jako v obrázku) –
podobnostní transformace je pak prosté z -> a*z + b.
Mercator zde znamená EPSG:3857 s obráceným znaménkem osy y.
"""
import cmath
import math

R = 6378137.0
HALF = math.pi * R


def to_merc(lat, lon):
    return complex(R * math.radians(lon), -R * math.log(math.tan(math.pi / 4 + math.radians(lat) / 2)))


def from_merc(z):
    lat = math.degrees(2 * math.atan(math.exp(-z.imag / R)) - math.pi / 2)
    return lat, math.degrees(z.real / R)


def tile_res(zoom, size=256):
    """Velikost pixelu dlaždice v mercatorových metrech."""
    return 2 * HALF / size / 2**zoom


def placement_transform(p, width, height, gsd):
    """Vrátí (a, b): pixel mozaiky -> mercator pro dané umístění letu."""
    a = p["scale"] * gsd / math.cos(math.radians(p["lat"])) * cmath.exp(1j * math.radians(p["rotation"]))
    return a, to_merc(p["lat"], p["lon"]) - a * complex(width / 2, height / 2)


def affine(a, b):
    """Komplexní podobnost jako matice 2x3 pro OpenCV."""
    import numpy as np

    return np.array([[a.real, -a.imag, b.real], [a.imag, a.real, b.imag]], np.float64)


def invert(a, b):
    return 1 / a, -b / a
