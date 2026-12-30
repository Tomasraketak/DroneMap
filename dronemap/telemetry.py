"""Čtení GPS a výšky z titulků DJI (soubor .SRT vedle videa nebo stopa uvnitř MP4)."""
import re
import subprocess
from pathlib import Path

import numpy as np

_TIME = re.compile(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->")
_NUM = r"\s*(-?\d+(?:\.\d+)?)"
# Starší styl (Mavic Mini, Mini 2, Mini 2 SE): GPS (lon, lat, počet družic nebo výška)
_GPS_OLD = re.compile(r"GPS\s*\(" + _NUM + r"\s*," + _NUM)
_H_OLD = re.compile(r"(?<![\w.])H" + _NUM + r"\s*m")
# Novější styl: [latitude: 50.1] [longitude: 14.2] [rel_alt: 80.1 abs_alt: 300]
_LAT = re.compile(r"latitude\s*:" + _NUM)
_LON = re.compile(r"long?t?itude\s*:" + _NUM)
_REL = re.compile(r"rel_alt\s*:" + _NUM)
_ALT = re.compile(r"\[altitude\s*:" + _NUM)
_LOC = re.compile(r"^location=([+-]\d+(?:\.\d+)?)([+-]\d+(?:\.\d+)?)", re.MULTILINE)


class Track:
    """Časová řada polohy; výška je NaN, pokud v titulcích chybí."""

    def __init__(self, rows):
        a = np.array(sorted(rows), float).reshape(-1, 4)
        self.t, self.lat, self.lon, self.height = a.T

    def __len__(self):
        return len(self.t)

    def at(self, t):
        """(lat, lon, výška) v čase t, nebo None daleko mimo záznam."""
        if not len(self) or t < self.t[0] - 2 or t > self.t[-1] + 2:
            return None
        return tuple(float(np.interp(t, self.t, v)) for v in (self.lat, self.lon, self.height))


def parse_srt(text):
    rows = []
    for block in re.split(r"\r?\n\s*\r?\n", text):
        time = _TIME.search(block)
        if not time:
            continue
        h, m, s, ms = time.groups()
        t = int(h) * 3600 + int(m) * 60 + int(s) + float("0." + ms)
        height = None
        if (la := _LAT.search(block)) and (lo := _LON.search(block)):
            lat, lon = float(la[1]), float(lo[1])
            height = _REL.search(block) or _ALT.search(block)
        elif g := _GPS_OLD.search(block):
            lon, lat = float(g[1]), float(g[2])
            height = _H_OLD.search(block)
        else:
            continue
        if (abs(lat) < 0.01 and abs(lon) < 0.01) or abs(lat) > 85 or abs(lon) > 180:
            continue  # dron ještě neměl GPS fix
        rows.append((t, lat, lon, float(height[1]) if height else np.nan))
    return Track(rows)


def parse_location(text):
    """Přečte souřadnice z ISO 6709 metadat MP4 (např. location=+48.9901+14.7590)."""
    m = _LOC.search(text)
    if not m:
        return None
    lat, lon = float(m[1]), float(m[2])
    if (abs(lat) < 0.01 and abs(lon) < 0.01) or abs(lat) > 85 or abs(lon) > 180:
        return None
    return (lat, lon)


def read_location(video):
    """Přečte přibližnou polohu z metadat kontejneru videa, nebo vrátí None."""
    try:
        import imageio_ffmpeg

        out = subprocess.run(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(video), "-f", "ffmetadata", "-"],
            capture_output=True, stdin=subprocess.DEVNULL, timeout=30,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).stdout
    except (OSError, RuntimeError, subprocess.TimeoutExpired):
        return None
    return parse_location(out.decode("utf-8", "replace"))


def read_track(video):
    """Najde telemetrii k videu. Vrací prázdnou Track, když žádná není."""
    video = Path(video)
    for ext in (".SRT", ".srt", ".Srt"):
        side = video.with_suffix(ext)
        if side.exists():
            track = parse_srt(side.read_text("utf-8", errors="replace"))
            if len(track):
                return track
    try:
        import imageio_ffmpeg

        out = subprocess.run(
            [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(video), "-map", "0:s:0", "-f", "srt", "-"],
            capture_output=True, stdin=subprocess.DEVNULL, timeout=600,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        ).stdout
    except (OSError, RuntimeError, subprocess.TimeoutExpired):
        return Track([])
    return parse_srt(out.decode("utf-8", "replace"))
