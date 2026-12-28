"""Ex4 Unified RC Car Application — HTTP backend for SIM/MOCK/REAL operation.

Based on the friend's working web application architecture.
One website, one backend, one Engine, one coherent driving pipeline.

SIM mode:   Engine -> SimEngineBridge -> UnifiedSimulator (realistic physics, FPV camera, track geometry)
MOCK mode:  Engine -> MockCarLink (hardware interface, no physical actuation)
REAL mode:  Engine -> CarLink (real car, UDP drive packets + RTSP camera, requires arming)

Keyboard MANUAL control is supported via POST /keyboard.

Static files: page.html served from project root.
"""
from __future__ import annotations

import json
import socket
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional

from engine import Engine
from sim.tracks_library import list_tracks

PAGE = Path(__file__).with_name("page.html")

# Single shared engine instance
engine = Engine(use_realistic_sim=True)

# Available tracks for SIM mode
AVAILABLE_TRACKS = list_tracks(include_unavailable=False)

VALID_MODES = ("SIM", "MOCK", "REAL")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _reply(self, body: bytes, kind="application/json", code=200):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            self._reply(PAGE.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/status":
            engine.last_poll = time.time()
            self._reply(json.dumps(engine.status()).encode())
        elif self.path == "/modes":
            self._reply(json.dumps({"modes": VALID_MODES}).encode())
        elif self.path == "/tracks":
            self._reply(json.dumps({"tracks": AVAILABLE_TRACKS}).encode())
        elif self.path.startswith("/frame.jpg"):
            if engine.jpeg:
                self._reply(engine.jpeg, "image/jpeg")
            else:
                self._reply(b"", "text/plain", 404)
        else:
            self._reply(b"not found", "text/plain", 404)

    def do_POST(self):
        # The custom header stops other web sites from driving the car.
        if self.headers.get("X-Car") != "1":
            return self._reply(b"{}", code=403)
        length = int(self.headers.get("Content-Length") or 0)
        try:
            data = json.loads(self.rfile.read(length) or b"{}")
            if self.path == "/config":
                engine.configure(data)
            elif self.path == "/mode":
                mode = data.get("mode", "").upper()
                if mode not in VALID_MODES:
                    return self._reply(json.dumps({"error": f"Invalid mode '{mode}'"}).encode(), code=400)
                engine.cfg["mode"] = mode
                if mode == "REAL":
                    engine.cfg["record"] = True
                else:
                    engine.cfg["record"] = False
            elif self.path == "/connect":
                source = data.get("source")
                engine.connect(source)
            elif self.path == "/start":
                engine.start()
            elif self.path == "/stop":
                engine.stop()
            elif self.path == "/wiggle":
                threading.Thread(target=engine.wiggle, daemon=True).start()
            elif self.path == "/disconnect":
                engine.disconnect()
            else:
                return self._reply(b"{}", code=404)
        except (ValueError, TypeError, AttributeError) as exc:
            return self._reply(json.dumps({"error": str(exc)}).encode(), code=400)
        self._reply(b"{}")


def local_addresses():
    found = set()
    for target in ("172.16.11.1", "8.8.8.8"):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect((target, 80))
            found.add(s.getsockname()[0])
        except OSError:
            pass
        finally:
            s.close()
    return sorted(found)


def main():
    server = ThreadingHTTPServer(("0.0.0.0", 8000), Handler)
    engine.thread.start()
    print("Ex4 Unified RC Car Application is running.")
    print("  On this laptop:  http://localhost:8000")
    for ip in local_addresses():
        print(f"  On a phone (same Wi-Fi):  http://{ip}:8000")
    print(f"  Brain: {engine.brain_message}")
    print(f"  Available modes: {VALID_MODES}")
    print(f"  Available tracks: {AVAILABLE_TRACKS}")
    print("Close this window to quit.")
    threading.Timer(1.0, webbrowser.open, ["http://localhost:8000"]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()