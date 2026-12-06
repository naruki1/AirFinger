"""Local FAH-S inference bridge for AirFinger. Bind only to loopback.

Use a trusted local model installation. Android: adb reverse tcp:8765 tcp:8765,
then open http://localhost:8765 on the phone. No frames are saved.
"""
import argparse
import json
import math
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
MAX_BODY = 2 * 1024 * 1024
MAX_PIXELS = 1280 * 1280

def serialize_hand(h, np):
    j2 = np.asarray(h["joints2d"], dtype=float)
    j3 = np.asarray(h["joints3d"], dtype=float)
    if j2.shape != (21, 2) or j3.shape != (21, 3) or not np.isfinite(j2).all() or not np.isfinite(j3).all():
        return None
    out = {"is_right": bool(h["is_right"]), "joints2d": j2.tolist(), "joints3d": j3.tolist()}
    score = float(h.get("score", 0))
    out["score"] = score if math.isfinite(score) else 0
    tid = h.get("track_id")
    if tid is not None:
        out["track_id"] = str(tid)
    # These are hand-object contact diagnostics, NOT self-contact labels.
    for key in ("contact_score", "contact_score_video"):
        if h.get(key) is not None:
            v = float(h[key])
            if math.isfinite(v):
                out[key] = v
    if h.get("contact_fingers") is not None:
        v = np.asarray(h["contact_fingers"], dtype=float)
        if v.shape == (6,) and np.isfinite(v).all():
            out["contact_fingers"] = v.tolist()
    return out

class Bridge:
    def __init__(self, model, cv2, np, args):
        self.model, self.cv2, self.np, self.args = model, cv2, np, args
        self.lock = threading.Lock()
        self.session = None
        self.last = None

    def infer(self, body, session):
        image = self.cv2.imdecode(self.np.frombuffer(body, dtype=self.np.uint8), self.cv2.IMREAD_COLOR)
        if image is None or image.shape[0] * image.shape[1] > MAX_PIXELS:
            raise ValueError("Invalid JPEG or image too large")
        if not self.lock.acquire(blocking=False):
            raise BlockingIOError("Inference already running")
        try:
            start = time.monotonic()
            if session != self.session or self.last is None or start - self.last > 1.5:
                self.model.reset()
            self.session, self.last = session, start
            K = None
            if self.args.fov is not None:
                # Horizontal field of view in degrees; default FAH intrinsics otherwise.
                h, w = image.shape[:2]
                f = w / (2 * math.tan(math.radians(self.args.fov) / 2))
                K = self.np.array([[f, 0, w/2], [0, f, h/2], [0, 0, 1]], dtype=self.np.float32)
            try:
                hands = self.model(image, K=K)
                result = [x for h in hands if (x := serialize_hand(h, self.np)) is not None]
            except Exception:
                self.session, self.last = None, None
                raise
            return {"width": image.shape[1], "height": image.shape[0], "hands": result,
                    "inference_ms": round((time.monotonic() - start) * 1000, 1),
                    "model": self.args.model, "mode": self.args.mode, "contact": self.args.contact}
        finally:
            self.lock.release()

def handler(bridge, port):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass
        def response(self, status, data, kind="application/json; charset=utf-8"):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            try:
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError):
                pass
        def send_json(self, status, obj):
            self.response(status, json.dumps(obj, allow_nan=False).encode())
        def valid_host(self):
            return self.headers.get("Host") in (f"localhost:{port}", f"127.0.0.1:{port}")
        def do_GET(self):
            if not self.valid_host():
                self.send_json(403, {"error": "Loopback host required"})
                return
            path = urlsplit(self.path).path
            if path in ("/", "/index.html"):
                self.response(200, (ROOT/"index.html").read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/fah/status":
                self.send_json(200, {"ready": True, "model": bridge.args.model, "mode": bridge.args.mode,
                                     "contact": bridge.args.contact})
            else:
                self.send_json(404, {"error": "Not found"})
        def do_POST(self):
            if not self.valid_host() or self.headers.get("Origin") != "http://" + self.headers.get("Host", ""):
                self.send_json(403, {"error": "Same-origin request required"})
                return
            if urlsplit(self.path).path != "/api/fah/infer":
                self.send_json(404, {"error": "Not found"})
                return
            sid = self.headers.get("X-AirFinger-Session", "")
            if not sid or len(sid) > 100 or self.headers.get("Content-Type") != "image/jpeg":
                self.send_json(400, {"error": "JPEG and session required"})
                return
            try:
                n = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                n = 0
            if not 0 < n <= MAX_BODY:
                self.send_json(413, {"error": "Invalid body size"})
                return
            self.connection.settimeout(5)
            try:
                body = self.rfile.read(n)
                if len(body) != n:
                    raise ValueError("Incomplete frame")
                self.send_json(200, bridge.infer(body, sid))
            except BlockingIOError as e:
                self.send_json(429, {"error": str(e)})
            except (ValueError, TimeoutError) as e:
                self.send_json(400, {"error": str(e)})
            except Exception as e:
                print("Inference error:", repr(e), flush=True)
                self.send_json(500, {"error": "FAH inference failed; check PC terminal"})
    return Handler

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--model", choices=["fah-s", "fah-b", "fah", "fah-h"], default="fah-s")
    p.add_argument("--mode", choices=["image", "video"], default="video")
    p.add_argument("--device", choices=["auto", "cuda", "cpu", "mps"], default="cuda")
    p.add_argument("--mesh", choices=["none", "mano"], default="none")
    p.add_argument("--fps", type=float, default=15)
    p.add_argument("--contact", action="store_true")
    p.add_argument("--fov", type=float)
    p.add_argument("--weights")
    p.add_argument("--sam3d")
    p.add_argument("--mano-dir")
    a = p.parse_args()
    if not 1 <= a.port <= 65535 or not 1 <= a.fps <= 60 or (a.fov is not None and not 10 < a.fov < 170):
        p.error("Invalid port, FPS or horizontal FOV")
    import cv2
    import numpy as np
    import fah
    kwargs = dict(mode=a.mode, device=a.device, mesh=a.mesh, contact=a.contact, fps=a.fps)
    for key in ("weights", "sam3d", "mano_dir"):
        if getattr(a,key):
            kwargs[key] = getattr(a,key)
    print("Loading", a.model, kwargs, flush=True)
    model = fah.load(a.model, **kwargs)
    bridge = Bridge(model, cv2, np, a)
    server = ThreadingHTTPServer(("127.0.0.1", a.port), handler(bridge, a.port))
    print(f"AirFinger: http://localhost:{a.port}  (loopback only)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()

if __name__ == "__main__":
    main()
