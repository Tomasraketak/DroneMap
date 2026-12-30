"""Lokální webový server. Naslouchá jen na 127.0.0.1."""
import json
import logging
import subprocess
import sys
import threading
import time
import unicodedata
from pathlib import Path

import cv2
from flask import Flask, Response, abort, jsonify, request, send_file

from . import export, geo, mosaic, render, satellite, telemetry

WEB = Path(__file__).parent / "web"
PICKER = """
import json, sys, tkinter
from tkinter import filedialog
r = tkinter.Tk(); r.withdraw(); r.attributes("-topmost", True)
p = filedialog.askopenfilenames(parent=r, title="Vyberte videa z jednoho letu",
    filetypes=[("Video", "*.mp4 *.MP4 *.mov *.MOV"), ("Vše", "*.*")])
sys.stdout.buffer.write(json.dumps(list(p)).encode())
"""


def create_app(store, version="", on_quit=lambda: None):
    app = Flask(__name__, static_folder=str(WEB), static_url_path="/static")
    app.last_seen = time.time()
    picking = threading.Lock()

    @app.before_request
    def guard():
        # Cizí web v prohlížeči nesmí na lokální server sáhnout (DNS rebinding, CSRF).
        if request.host.split(":")[0] not in ("127.0.0.1", "localhost"):
            abort(403)
        if request.method != "GET" and request.headers.get("X-DroneMap") != "1":
            abort(403)
        app.last_seen = time.time()

    @app.errorhandler(mosaic.MosaicError)
    def known(e):
        return jsonify(error=str(e)), 400

    def flight(fid, ready=False):
        f = store.flights.get(fid)
        if not f or (ready and not f.get("mosaic")):
            abort(404)
        return f

    def number(value, lo, hi):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not lo <= value <= hi:
            raise mosaic.MosaicError(f"Hodnota musí být číslo od {lo} do {hi}.")
        return float(value)

    @app.get("/")
    def index():
        return send_file(WEB / "index.html", max_age=0)

    @app.get("/api/state")
    def state():
        return jsonify(app="dronemap", version=version, busy=store.busy, flights=store.list())

    @app.post("/api/pick")
    def pick():
        if not picking.acquire(blocking=False):
            raise mosaic.MosaicError("Okno pro výběr souborů už je otevřené.")
        try:
            r = subprocess.run([sys.executable, "-c", PICKER], capture_output=True, stdin=subprocess.DEVNULL,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if r.returncode:
                logging.getLogger("dronemap").error("Výběr souborů: %s", r.stderr.decode(errors="replace"))
                raise mosaic.MosaicError("Okno pro výběr se nepodařilo otevřít. Vložte cestu k videu ručně.")
            return jsonify(paths=json.loads(r.stdout or b"[]"))
        finally:
            picking.release()

    @app.post("/api/probe")
    def probe():
        out = []
        for p in sorted(request.json["paths"]):
            p = str(p).strip().strip('"')
            if not Path(p).is_file():
                raise mosaic.MosaicError(f"Soubor {p} neexistuje.")
            info, track = mosaic.probe(p), telemetry.read_track(p)
            h = track.height[track.height > 5] if len(track) else []
            loc = None if len(track) else telemetry.read_location(p)
            out.append({"path": p, "name": Path(p).name, "gps": len(track),
                        "location": list(loc) if loc else None,
                        "altitude": float(sorted(h)[len(h) // 2]) if len(h) else None, **info})
        return jsonify(videos=out)

    @app.get("/api/frame")
    def frame():
        cap = mosaic.open_video(request.args["path"])
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, request.args.get("t", 0, float)) * 1000)
        ok, img = cap.read()
        cap.release()
        if not ok:
            abort(404)
        h, w = img.shape[:2]
        img = cv2.resize(img, (480, round(480 * h / w)), interpolation=cv2.INTER_AREA)
        return Response(cv2.imencode(".jpg", img)[1].tobytes(), mimetype="image/jpeg")

    @app.post("/api/flights")
    def create():
        d = request.json
        videos = []
        for v in d["videos"]:
            info = mosaic.probe(v["path"])
            start = number(v.get("start") or 0, 0, 1e6)
            end = min(number(v.get("end") or info["duration"], 0, 1e6), info["duration"])
            if end - start < 1:
                raise mosaic.MosaicError(f"Po ořezu nezbylo z videa {Path(v['path']).name} nic.")
            videos.append({"path": v["path"], "start": start, "end": end})
        if not videos:
            raise mosaic.MosaicError("Vyberte aspoň jedno video.")
        height = number(d["height"], 5, 1000) if d.get("height") else None
        name = str(d.get("name") or "").strip()[:80] or Path(videos[0]["path"]).stem
        centre = [number(d["centre"][0], -85, 85), number(d["centre"][1], -180, 180)]
        return jsonify(store.add(name, videos, number(d.get("detail", 1), 0.25, 1), height, centre))

    @app.post("/api/flights/<fid>/retry")
    def retry(fid):
        f = flight(fid)
        if f["state"] in ("queued", "processing"):
            raise mosaic.MosaicError("Let se už zpracovává.")
        store.enqueue(f)
        return jsonify(ok=True)

    @app.post("/api/flights/<fid>/cancel")
    def cancel(fid):
        f = flight(fid)
        store.cancelled.add(fid)
        if f["state"] == "queued":
            f.update(state="error", error="Zpracování jste zrušili.")
            store.save(f)
        return jsonify(ok=True)

    @app.patch("/api/flights/<fid>")
    def change(fid):
        f, d = flight(fid), request.json
        if "name" in d:
            f["name"] = str(d["name"]).strip()[:80] or f["name"]
        if "place" in d:
            p = d["place"]
            f["place"] = {"lat": number(p["lat"], -85, 85), "lon": number(p["lon"], -180, 180),
                          "scale": number(p["scale"], 0.01, 100), "rotation": number(p["rotation"], -360, 360)}
            f["note"], f["warnings"] = "Umístěno ručně", []
        store.save(f)
        return jsonify(f)

    @app.delete("/api/flights/<fid>")
    def delete(fid):
        flight(fid)
        store.delete(fid)
        return jsonify(ok=True)

    @app.post("/api/flights/<fid>/align")
    def align(fid):
        f = flight(fid, True)
        hit = satellite.align(store.tiles(f), f["mosaic"], f["place"])
        if not hit:
            raise mosaic.MosaicError("Shodu se satelitem se nepodařilo najít. Posuňte mapu ručně blíž a zkuste to znovu.")
        f["place"], source, moved = hit
        f["note"], f["warnings"] = f"Dorovnáno podle {source} (posun {moved:.0f} m)", []
        store.save(f)
        return jsonify(f)

    @app.get("/api/flights/<fid>/tiles/<int:z>/<int:x>/<int:y>.png")
    def tile(fid, z, x, y):
        f = flight(fid, True)
        res = geo.tile_res(z)
        origin = complex(x * 256 * res - geo.HALF, y * 256 * res - geo.HALF)
        img = render.read_map(store.tiles(f), f["mosaic"], f["place"], origin, res, 256, 256)
        if img is None:
            return Response(status=204)
        data = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tobytes()
        return Response(data, mimetype="image/png", headers={"Cache-Control": "max-age=86400"})

    @app.get("/api/flights/<fid>/preview.webp")
    def preview(fid):
        f = flight(fid, True)
        img = render.preview(store.tiles(f), f["mosaic"])
        return Response(cv2.imencode(".webp", img)[1].tobytes(), mimetype="image/webp")

    @app.get("/api/flights/<fid>/export/<fmt>")
    def download(fid, fmt):
        f = flight(fid, True)
        if fmt not in export.FORMATS:
            abort(404)
        write, ext = export.FORMATS[fmt]
        out = store.dir(fid) / f"export{ext}"
        write(store.tiles(f), f["mosaic"], f["place"], out)
        plain = unicodedata.normalize("NFKD", f["name"]).encode("ascii", "ignore").decode()
        plain = "".join(c if c.isalnum() or c in "-_" else "_" for c in plain).strip("_") or "mapa"
        return send_file(out, as_attachment=True, download_name=plain + ext, mimetype="application/octet-stream", max_age=0)

    @app.post("/api/quit")
    def quit_app():
        if store.busy:
            raise mosaic.MosaicError("Právě se zpracovává let.")
        threading.Timer(0.3, on_quit).start()
        return jsonify(ok=True)

    return app
