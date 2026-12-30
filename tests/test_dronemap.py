import io
import math
import time
import zipfile

import cv2
import numpy as np
import pytest
import tifffile

import simulate
from dronemap import export, geo, mosaic, render, satellite, telemetry
from dronemap.flights import Store
from dronemap.server import create_app

LAT, LON = 49.05, 14.8
SIDE, RES = 2600, 0.12
HEADERS = {"X-DroneMap": "1"}

OLD = """1
00:00:00,000 --> 00:00:01,000
F/2.8, SS 206.14, ISO 100, EV 0, DZOOM 1.000, GPS (14.8000, 49.0500, 17), D 12.96m, H 81.50m, H.S 0.00m/s, V.S 0.00m/s

2
00:00:01,000 --> 00:00:02,000
F/2.8, SS 206.14, ISO 100, EV 0, DZOOM 1.000, GPS (0.0000, 0.0000, 0), D 0.00m, H 0.00m, H.S 0.00m/s, V.S 0.00m/s
"""
NEW = """1
00:01:02,500 --> 00:01:02,533
<font size="28">[iso: 100] [shutter: 1/800.0] [latitude: 49.050012] [longitude: 14.800034] [rel_alt: 80.100 abs_alt: 511.450] </font>
"""


def test_srt_formats():
    old = telemetry.parse_srt(OLD)
    assert len(old) == 1  # řádek bez GPS fixu se zahodí
    assert old.at(0) == (49.05, 14.8, 81.5)
    assert old.at(60) is None
    assert telemetry.parse_srt(NEW).at(62.5) == (49.050012, 14.800034, 80.1)
    assert len(telemetry.parse_srt("nesmysl")) == 0


def test_mercator_roundtrip():
    lat, lon = geo.from_merc(geo.to_merc(LAT, LON))
    assert (lat, lon) == pytest.approx((LAT, LON))


@pytest.fixture(scope="module")
def ground():
    return simulate.terrain(SIDE)


def wait(store, fid, limit=240):
    end = time.time() + limit
    while store.flights[fid]["state"] in ("queued", "processing"):
        assert time.time() < end
        time.sleep(0.2)
    return store.flights[fid]


def make(tmp_path, ground, **kw):
    # diakritika v cestě: cv2.imread/imwrite by na Windows selhaly
    folder = tmp_path / "Tomáš let"
    folder.mkdir()
    pos = simulate.lawnmower(170, 80, 34, speed=10, hz=5, yaw=kw.get("heading", 0))
    simulate.fly(ground, RES, pos, folder / "DJI_0001.MP4", LAT, LON, hz=5, **kw)
    store = Store(tmp_path / "data")
    client = create_app(store).test_client()
    return folder / "DJI_0001.MP4", store, client


def compare(store, f, ground, similarity=False):
    """Medián odchylky mozaiky od skutečného terénu v metrech."""
    cos = math.cos(math.radians(LAT))
    res = RES * 2 / cos
    origin = geo.to_merc(LAT, LON) - RES / cos * complex(SIDE / 2, SIDE / 2)
    mine = render.read_map(store.tiles(f), f["mosaic"], f["place"], origin, res, SIDE // 2, SIDE // 2)
    truth = cv2.resize(ground, (SIDE // 2, SIDE // 2), interpolation=cv2.INTER_AREA)
    p, dp = satellite._features(cv2.cvtColor(mine[..., :3], cv2.COLOR_BGR2GRAY), mine[..., 3])
    q, dq = satellite._features(cv2.cvtColor(truth, cv2.COLOR_BGR2GRAY))
    m = mosaic._ratio_match(cv2.BFMatcher(), dp, dq, 0.7)
    a, b, ok = mosaic._similarity(p[m[:, 0]], q[m[:, 1]], 12, 50)
    p, q = p[m[:, 0]][ok], q[m[:, 1]][ok]
    return float(np.median(np.abs((a * p + b if similarity else p) - q))) * RES * 2, a


def test_gps_flight_end_to_end(tmp_path, ground, monkeypatch):
    monkeypatch.setattr(satellite, "align", lambda *a, **kw: None)  # test běží bez internetu
    video, store, client = make(tmp_path, ground, takeoff=20)
    info = client.post("/api/probe", json={"paths": [str(video)]}, headers=HEADERS).json["videos"][0]
    assert info["gps"] > 10 and info["altitude"] == pytest.approx(80, abs=5)
    r = client.post("/api/flights", json={"videos": [{"path": str(video)}], "centre": [0, 0], "height": 80}, headers=HEADERS)
    f = wait(store, r.json["id"])
    assert f["state"] == "done", f["error"]
    assert f["gps"] and f["mosaic"]["area"] > 20_000
    inner, a = compare(store, f, ground, similarity=True)
    assert inner < 0.4
    assert abs(a) == pytest.approx(1, abs=0.03) and abs(np.angle(a)) < math.radians(3)
    assert compare(store, f, ground)[0] < 8  # samotná GPS se 4 desetinnými místy

    # dlaždice uprostřed letu
    z, n = 19, 2**19
    x, y = int((LON + 180) / 360 * n), int((1 - math.asinh(math.tan(math.radians(LAT))) / math.pi) / 2 * n)
    tile = client.get(f"/api/flights/{f['id']}/tiles/{z}/{x}/{y}.png")
    assert cv2.imdecode(np.frombuffer(tile.data, np.uint8), -1)[..., 3].mean() > 200
    assert client.get(f"/api/flights/{f['id']}/tiles/{z}/0/0.png").status_code == 204

    # exporty se souřadnicemi
    with tifffile.TiffFile(io.BytesIO(client.get(f"/api/flights/{f['id']}/export/geotiff").data)) as t:
        page = t.pages[0]
        assert page.tags[33550].value[0] == pytest.approx(f["mosaic"]["gsd"] / math.cos(math.radians(LAT)), rel=0.01)
        assert page.asarray()[..., 3].any()
    for fmt, name in (("kmz", "doc.kml"), ("png", "mapa.pgw")):
        assert name in zipfile.ZipFile(io.BytesIO(client.get(f"/api/flights/{f['id']}/export/{fmt}").data)).namelist()

    # uložení přežije restart, mazání uklidí disk
    assert Store(tmp_path / "data").flights[f["id"]]["state"] == "done"
    assert client.delete(f"/api/flights/{f['id']}", headers=HEADERS).status_code == 200
    assert not store.dir(f["id"]).exists()


def test_location_parsing():
    assert telemetry.parse_location("location=+48.9901+14.7590\n") == pytest.approx((48.9901, 14.7590))
    assert telemetry.parse_location("foo=1\nlocation=+49.0500-14.8000+450.5/\n") == pytest.approx((49.05, -14.8))
    assert telemetry.parse_location("location=+0.0000+0.0000\n") is None
    assert telemetry.parse_location("bez polohy") is None


def test_flight_without_gps(tmp_path, ground, monkeypatch):
    monkeypatch.setattr(satellite, "align", lambda *a, **kw: None)  # test běží bez internetu
    video, store, client = make(tmp_path, ground, gps=False, heading=25)
    r = client.post("/api/flights", json={"videos": [{"path": str(video)}], "centre": [LAT, LON], "height": 80}, headers=HEADERS)
    f = wait(store, r.json["id"])
    assert f["state"] == "done", f["error"]
    assert not f["gps"] and f["place"]["lat"] == pytest.approx(LAT)
    inner, a = compare(store, f, ground, similarity=True)
    assert inner < 0.4 and abs(a) == pytest.approx(1, abs=0.05)


def test_variable_altitude_flight(tmp_path, ground, monkeypatch):
    monkeypatch.setattr(satellite, "align", lambda *a, **kw: None)  # test běží bez internetu
    video, store, client = make(tmp_path, ground, alt_range=(45.0, 110.0), takeoff=10)
    r = client.post("/api/flights", json={"videos": [{"path": str(video)}], "centre": [0, 0]}, headers=HEADERS)
    f = wait(store, r.json["id"])
    assert f["state"] == "done", f["error"]
    assert f["gps"] and f["mosaic"]["area"] > 18_000
    inner, a = compare(store, f, ground, similarity=True)
    assert inner < 0.5
    assert abs(a) == pytest.approx(1, abs=0.05)


def test_auto_satellite_align_rough(tmp_path, ground, monkeypatch):
    """Plně automatické dorovnání bez znalosti natočení, měřítka a přesné polohy."""
    cos = math.cos(math.radians(LAT))
    merc0 = geo.to_merc(LAT, LON)
    origin_g = merc0 - RES / cos * complex(SIDE / 2, SIDE / 2)

    def fake_fetch(url, x0, y0, x1, y1, zoom):
        res = geo.tile_res(zoom)
        w = max(64, int(round((x1 - x0) / res)))
        h = max(64, int(round((y1 - y0) / res)))
        # Zobrazíme umělý terén na požadovaný obdélník v mercatoru.
        M = np.array([[res * cos / RES, 0.0, (x0 - origin_g.real) * cos / RES],
                      [0.0, res * cos / RES, (y0 - origin_g.imag) * cos / RES]], np.float64)
        sat = cv2.warpAffine(ground, M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        return sat, complex(x0, y0), res

    monkeypatch.setattr(satellite, "fetch", fake_fetch)
    video, store, client = make(tmp_path, ground, gps=False, heading=135)
    # Záměrně posunutý střed o ~60 m a chybná výška (120 m místo 80 m -> měřítko 1.5x mimo) + neznámé natočení 135°.
    la0, lo0 = geo.from_merc(merc0 + complex(50, -40) / cos)
    r = client.post("/api/flights", json={"videos": [{"path": str(video)}], "centre": [la0, lo0], "height": 120}, headers=HEADERS)
    f = wait(store, r.json["id"])
    assert f["state"] == "done", f["error"]
    assert f["note"] and ("Automaticky umístěno" in f["note"] or "kotevních bodů" in f["note"])
    err, _ = compare(store, f, ground, similarity=False)
    assert err < 2.0


def test_guard_and_validation(tmp_path):
    client = create_app(Store(tmp_path)).test_client()
    assert client.get("/api/state", headers={"Host": "evil.example"}).status_code == 403
    assert client.post("/api/quit").status_code == 403
    r = client.post("/api/probe", json={"paths": ["neni.mp4"]}, headers=HEADERS)
    assert r.status_code == 400 and "neexistuje" in r.json["error"]
    assert client.get("/api/flights/nic/preview.webp").status_code == 404
