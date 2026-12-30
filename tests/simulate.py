"""Simulace letu: z obrázku terénu vyrobí video a titulky ve formátu DJI."""
import cmath
import math
import subprocess

import cv2
import imageio_ffmpeg
import numpy as np

from dronemap import geo


def lawnmower(w, h, gap, speed=8.0, hz=10, yaw=0.0):
    """Řady tam a zpět nad obdélníkem w x h metrů se středem v nule; vrací polohy a směr letu."""
    pts, y, k = [], -h / 2, 0
    while y <= h / 2 + 1e-6:
        pts += [complex(-w / 2, y), complex(w / 2, y)][:: 1 if k % 2 == 0 else -1]
        y, k = y + gap, k + 1
    pos = []
    for a, b in zip(pts, pts[1:]):
        n = max(1, int(abs(b - a) / speed * hz))
        pos += [a + (b - a) * i / n for i in range(n)]
    pos = np.array(pos)
    ker = np.ones(9) / 9  # zatáčky nejsou ostré
    pos = np.convolve(np.pad(pos, 4, mode="edge"), ker, "valid")
    return pos * cmath.exp(1j * math.radians(yaw))


def fly(ground, res, pos, out, lat0, lon0, height=80.0, size=(1280, 720), hz=10, heading=0.0, seed=0, gps=True,
        bias=3 + 2j, takeoff=0, alt_range=None):
    """ground: obraz terénu na sever, res m/px, střed = lat0/lon0. Vrací skutečné polohy (čas, poloha, natočení, výška)."""
    rng = np.random.default_rng(seed)
    w, h = size
    n = len(pos)
    smooth = lambda s, k=25: np.convolve(rng.normal(size=n + k - 1), np.ones(k) / math.sqrt(k), "valid") * s
    yaw = np.radians(heading + smooth(1.5) + np.cumsum(smooth(0.03)))
    if alt_range is not None:
        alt = np.linspace(alt_range[0], alt_range[1], n) + smooth(1.0)
    else:
        alt = height + smooth(1.0)
    if takeoff:
        alt[:takeoff] = np.linspace(3, alt[takeoff], takeoff)
    pitch, roll, light = np.radians(smooth(0.3)), np.radians(smooth(0.3)), 1 + smooth(0.06)
    gc = np.array([ground.shape[1] / 2, ground.shape[0] / 2])
    srt = out.with_suffix(".tmp.srt")
    ff = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
          "-s", f"{w}x{h}", "-r", str(hz), "-i", "-"]
    stamp = lambda s: f"{int(s // 3600):02}:{int(s // 60 % 60):02}:{int(s % 60):02},000"
    if gps:
        merc0, cos = geo.to_merc(lat0, lon0), math.cos(math.radians(lat0))
        rows = []
        for s in range(math.ceil(n / hz)):
            i = min(n - 1, s * hz)
            la, lo = geo.from_merc(merc0 + (pos[i] + bias) / cos)
            rows.append(f"{s + 1}\n{stamp(s)} --> {stamp(s + 1)}\nF/2.8, SS 500.0, ISO 100, EV 0, DZOOM 1.000, "
                        f"GPS ({lo:.4f}, {la:.4f}, 17), D 12.96m, H {alt[i]:.2f}m, H.S 8.00m/s, V.S 0.00m/s\n\n")
        srt.write_text("".join(rows))
        ff += ["-i", str(srt), "-c:s", "mov_text"]
    ff += ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", "-pix_fmt", "yuv420p", str(out)]
    proc = subprocess.Popen(ff, stdin=subprocess.PIPE)
    noise = rng.normal(0, 2, (h + 64, w + 64, 3)).astype(np.float32)
    for i in range(n):
        f = height * w / (height * 1.5)
        K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
        rx = cv2.Rodrigues(np.array([pitch[i], 0, 0]))[0] @ cv2.Rodrigues(np.array([0, roll[i], 0]))[0]
        rz = cv2.Rodrigues(np.array([0, 0, -yaw[i]]))[0]
        x, y = pos[i].real, pos[i].imag
        # rovina terénu (metry) -> kamera ve výšce alt mířící dolů -> obraz
        P = K @ rx @ rz @ np.array([[1, 0, -x], [0, 1, -y], [0, 0, alt[i]]])
        G = np.array([[1 / res, 0, gc[0]], [0, 1 / res, gc[1]], [0, 0, 1]])
        img = cv2.warpPerspective(ground, P @ np.linalg.inv(G), size, flags=cv2.INTER_LINEAR)
        nx, ny = rng.integers(0, 64, 2)
        img = cv2.convertScaleAbs(cv2.scaleAdd(img.astype(np.float32), float(light[i]), noise[ny:ny + h, nx:nx + w]))
        proc.stdin.write(img.tobytes())
    proc.stdin.close()
    assert proc.wait() == 0
    srt.unlink(missing_ok=True)
    return pos, yaw, alt


def terrain(side, seed=1):
    """Umělý terén: pole, cesty a domy, bez stažených dat."""
    rng = np.random.default_rng(seed)
    img = np.zeros((side, side, 3), np.float32)
    for s in (4, 16, 64, 256):
        noise = rng.normal(size=(side // s + 2, side // s + 2, 3)).astype(np.float32)
        img += cv2.resize(noise, (side, side), interpolation=cv2.INTER_CUBIC) * (6 + s / 16)
    img += (70, 110, 95)
    for _ in range(side * side // 6000):
        c = tuple(int(v) for v in rng.integers(0, side, 2))
        box = cv2.boxPoints((c, tuple(rng.uniform(8, 60, 2).tolist()), float(rng.uniform(0, 90))))
        cv2.fillPoly(img, [box.astype(int)], rng.uniform(30, 220, 3).tolist())
    return np.clip(img, 0, 255).astype(np.uint8)
