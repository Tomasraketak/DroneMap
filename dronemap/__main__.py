import argparse
import json
import logging
import os
import threading
import time
import urllib.request
import webbrowser
from logging.handlers import RotatingFileHandler

import waitress

from .flights import Store, data_dir
from .server import create_app

IDLE = 30 * 60  # po zavření okna se program sám ukončí


def running(url):
    try:
        with urllib.request.urlopen(url + "/api/state", timeout=2) as r:
            return json.load(r).get("app") == "dronemap"
    except (OSError, ValueError):
        return False


def main():
    ap = argparse.ArgumentParser(prog="dronemap")
    ap.add_argument("--port", type=int, default=8737)
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--version-label", default="")
    args = ap.parse_args()
    url = f"http://127.0.0.1:{args.port}"
    if running(url):
        if not args.no_browser:
            webbrowser.open(url)
        return

    root = data_dir()
    root.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[RotatingFileHandler(root / "dronemap.log", maxBytes=1_000_000, backupCount=2,
                                                      encoding="utf-8")])
    store = Store(root)
    app = create_app(store, args.version_label, on_quit=lambda: os._exit(0))

    def watchdog():
        while True:
            time.sleep(30)
            if not store.busy and time.time() - app.last_seen > IDLE:
                os._exit(0)

    threading.Thread(target=watchdog, daemon=True).start()
    if not args.no_browser:
        threading.Timer(0.8, webbrowser.open, [url]).start()
    waitress.serve(app, host="127.0.0.1", port=args.port, threads=12)


if __name__ == "__main__":
    main()
