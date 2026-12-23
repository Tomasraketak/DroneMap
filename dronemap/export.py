"""Exporty: GeoTIFF pro QGIS, PNG se souřadnicemi, KMZ pro Google Earth."""
import io
import math
import zipfile

import cv2
import numpy as np
import tifffile

from . import geo, render


def _grid(m, place, max_side):
    x0, y0, x1, y1 = render.bounds(m, place)
    res = m["gsd"] * place["scale"] / math.cos(math.radians(place["lat"]))
    res = max(res, max(x1 - x0, y1 - y0) / max_side)
    return complex(x0, y0), res, math.ceil((x1 - x0) / res), math.ceil((y1 - y0) / res)


def geotiff(folder, m, place, out):
    origin, res, w, h = _grid(m, place, 100_000)
    side = 512

    def tiles():
        for y in range(0, h, side):
            for x in range(0, w, side):
                img = render.read_map(folder, m, place, origin + res * complex(x, y), res, side, side)
                yield np.zeros((side, side, 4), np.uint8) if img is None else cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)

    keys = (1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, 3857)
    with tifffile.TiffWriter(out, bigtiff=w * h * 4 > 3_000_000_000) as t:
        t.write(tiles(), shape=(h, w, 4), dtype=np.uint8, tile=(side, side), photometric="rgb",
                extrasamples=["unassalpha"], compression="zlib", metadata=None, extratags=[
                    (33550, "d", 3, (res, res, 0.0), True),
                    (33922, "d", 6, (0.0, 0.0, 0.0, origin.real, -origin.imag, 0.0), True),
                    (34735, "H", len(keys), keys, True)])


def _whole(folder, m, place, max_side):
    origin, res, w, h = _grid(m, place, max_side)
    img = render.read_map(folder, m, place, origin, res, w, h)
    return cv2.imencode(".png", img)[1].tobytes(), origin, res, w, h


def png(folder, m, place, out):
    """ZIP: obrázek, world file a definice souřadnic."""
    data, origin, res, _, _ = _whole(folder, m, place, 12_000)
    with zipfile.ZipFile(out, "w") as z:
        z.writestr("mapa.png", data)
        z.writestr("mapa.pgw", f"{res}\n0\n0\n{-res}\n{origin.real + res / 2}\n{-origin.imag - res / 2}\n")
        z.writestr("mapa.txt", "Souřadnicový systém: EPSG:3857 (Web Mercator)\n")


def kmz(folder, m, place, out):
    data, origin, res, w, h = _whole(folder, m, place, 8_000)
    north, west = geo.from_merc(origin)
    south, east = geo.from_merc(origin + res * complex(w, h))
    kml = io.StringIO()
    kml.write('<?xml version="1.0" encoding="UTF-8"?><kml xmlns="http://www.opengis.net/kml/2.2"><GroundOverlay>'
              "<name>DroneMap</name><Icon><href>mapa.png</href></Icon><LatLonBox>"
              f"<north>{north}</north><south>{south}</south><east>{east}</east><west>{west}</west>"
              "</LatLonBox></GroundOverlay></kml>")
    with zipfile.ZipFile(out, "w") as z:
        z.writestr("doc.kml", kml.getvalue())
        z.writestr("mapa.png", data)


FORMATS = {"geotiff": (geotiff, ".tif"), "png": (png, ".zip"), "kmz": (kmz, ".kmz")}
