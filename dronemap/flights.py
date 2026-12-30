"""Uložené lety a fronta zpracování."""
import json
import logging
import math
import os
import queue
import shutil
import sys
import threading
import time
import uuid
from pathlib import Path

from . import geo, mosaic, render, satellite, telemetry

log = logging.getLogger("dronemap")


def data_dir():
    if os.environ.get("DRONEMAP_DATA"):
        return Path(os.environ["DRONEMAP_DATA"])
    if sys.platform == "win32":
        return Path(os.environ["LOCALAPPDATA"]) / "DroneMap" / "data"
    return Path.home() / ".local/share/dronemap"


class Cancelled(Exception):
    pass


class Store:
    def __init__(self, root):
        self.root = Path(root) / "flights"
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.flights = {}
        self.cancelled = set()
        self.queue = queue.Queue()
        for meta in self.root.glob("*/meta.json"):
            try:
                f = json.loads(meta.read_text("utf-8"))
            except ValueError:
                log.exception("Poškozený záznam %s", meta)
                continue
            self.flights[f["id"]] = f
            if f["state"] in ("queued", "processing"):
                f.update(state="error", error="Zpracování přerušilo zavření programu. Spusťte ho znovu.")
                shutil.rmtree(self.dir(f["id"]) / "frames", ignore_errors=True)
                self.save(f)
        threading.Thread(target=self._work, daemon=True).start()

    def dir(self, fid):
        return self.root / fid

    def tiles(self, f):
        return self.dir(f["id"]) / f["mosaic"]["dir"]

    def save(self, f):
        with self.lock:
            if f["id"] in self.flights:
                render.write_meta(self.dir(f["id"]) / "meta.json", f)

    def list(self):
        with self.lock:
            return json.loads(json.dumps(sorted(self.flights.values(), key=lambda f: f["created"])))

    @property
    def busy(self):
        with self.lock:
            return any(f["state"] in ("queued", "processing") for f in self.flights.values())

    def add(self, name, videos, detail, height, centre):
        f = {"id": uuid.uuid4().hex[:12], "name": name, "created": time.time(), "videos": videos, "detail": detail,
             "height": height, "centre": centre}
        with self.lock:
            self.flights[f["id"]] = f
            self.dir(f["id"]).mkdir()
        self.enqueue(f)
        return f

    def enqueue(self, f):
        self.cancelled.discard(f["id"])
        f.update(state="queued", stage="Čeká ve frontě", progress=0, error=None, warnings=[])
        self.save(f)
        self.queue.put(f["id"])

    def delete(self, fid):
        with self.lock:
            self.cancelled.add(fid)
            self.flights.pop(fid)
        render.forget(self.dir(fid))
        shutil.rmtree(self.dir(fid), ignore_errors=True)

    def _work(self):
        while True:
            fid = self.queue.get()
            f = self.flights.get(fid)
            if not f or f["state"] != "queued":
                continue
            f["state"] = "processing"
            try:
                self._process(f)
                f.update(state="done", stage="Hotovo", progress=1)
            except Cancelled:
                f.update(state="error", error="Zpracování jste zrušili.")
            except mosaic.MosaicError as e:
                f.update(state="error", error=str(e))
            except Exception as e:  # noqa: BLE001 – fronta musí běžet dál
                log.exception("Zpracování letu selhalo")
                full = isinstance(e, OSError) and e.errno == 28
                f.update(state="error", error="Na disku došlo místo." if full else f"Neočekávaná chyba: {e}")
            finally:
                shutil.rmtree(self.dir(fid) / "frames", ignore_errors=True)
                if fid in self.flights:
                    self.save(f)
                else:
                    shutil.rmtree(self.dir(fid), ignore_errors=True)

    def _process(self, f):
        fid = f["id"]

        def stage(name, lo, hi):
            f.update(stage=name, progress=lo)

            def report(x):
                if fid in self.cancelled:
                    raise Cancelled
                f["progress"] = round(lo + (hi - lo) * min(1, x), 4)
            report(0)
            return report

        frames_dir = self.dir(fid) / "frames"
        shutil.rmtree(frames_dir, ignore_errors=True)
        frames_dir.mkdir(parents=True)
        for v in f["videos"]:
            if not Path(v["path"]).exists():
                raise mosaic.MosaicError(f"Video {v['path']} už na disku není.")
        stage("Čtení GPS z videa", 0, 0.01)
        tracks = [telemetry.read_track(v["path"]) for v in f["videos"]]
        loc = None
        if not any(len(t) for t in tracks):
            for v in f["videos"]:
                loc = telemetry.read_location(v["path"])
                if loc:
                    break
        step = stage("Výběr snímků z videa", 0.01, 0.5)
        frames, size, k = mosaic.extract_frames(f["videos"], tracks, frames_dir, f["detail"], step)
        step = stage("Skládání snímků k sobě", 0.5, 0.7)
        sol = mosaic.solve(frames, size, k, f["height"], step)
        step = stage("Kreslení mapy", 0.7, 0.94)
        name = f"tiles-{int(time.time())}"
        m = render.render(sol, self.dir(fid) / name, step)
        old, m["dir"] = f.get("mosaic"), name
        lat, lon = sol.anchor or loc or f["centre"]
        centre = geo.to_merc(lat, lon)
        if sol.anchor:
            centre += complex(*m["centre"]) / math.cos(math.radians(lat))
        lat, lon = geo.from_merc(centre)
        place = {"lat": lat, "lon": lon, "scale": 1.0, "rotation": 0.0}
        warnings, note = list(sol.warnings), None
        stage("Dorovnání podle satelitu", 0.92, 0.95)
        start_offset = (sol.B[0] - complex(*m["centre"])) if (not sol.anchor and loc and len(sol.B)) else None
        try:
            hit = satellite.align(self.dir(fid) / name, m, place, rough=not sol.fitted, start_offset=start_offset)
        except Exception:  # noqa: BLE001 – jen vylepšení, mapa platí i bez něj
            log.exception("Dorovnání selhalo")
            hit = None
        if hit:
            place, source, moved = hit
            stage("Přesné ukotvení podle satelitu", 0.95, 0.98)
            try:
                n_gcps = satellite.refine_solution(sol, m, place, source=source)
            except Exception:  # noqa: BLE001 – hrubé dorovnání stále platí
                log.exception("Vícekotevní dorovnání selhalo")
                n_gcps = 0
            if n_gcps >= 3:
                name2 = f"tiles-{int(time.time())}-gcp"
                m = render.render(sol, self.dir(fid) / name2, stage("Překreslení dorovnané mapy", 0.98, 1))
                m["dir"] = name2
                render.forget(self.dir(fid) / name)
                shutil.rmtree(self.dir(fid) / name, ignore_errors=True)
                centre = geo.to_merc(*sol.anchor) + complex(*m["centre"]) / math.cos(math.radians(sol.anchor[0]))
                lat, lon = geo.from_merc(centre)
                place = {"lat": lat, "lon": lon, "scale": 1.0, "rotation": 0.0}
                note = f"Dorovnáno podle {source} ({n_gcps} kotevních bodů)"
            elif sol.anchor:
                note = f"Dorovnáno podle {source} (posun {moved:.0f} m)"
            else:
                note = f"Automaticky umístěno podle {source}"
            warnings = [w for w in warnings if "Video neobsahuje GPS" not in w and "natočení mapy z GPS" not in w]
        elif sol.anchor:
            warnings.append("Polohu určuje jen GPS, může být o několik metrů vedle. Zkuste ji dorovnat.")
        f.update(mosaic=m, place=place, gps=bool(sol.anchor), frames=len(sol.frames), warnings=warnings, note=note)
        if old:
            render.forget(self.dir(fid) / old["dir"])
            shutil.rmtree(self.dir(fid) / old["dir"], ignore_errors=True)
