"""
PadelIQ LAN portal: the live broadcast HUD, exactly as the desktop window shows it, streamed to every browser on
the local network from inside the live engine - no second process, no account, no plug-in.

    http://<LAN-IP>:8000/            clean full-screen page (click = full screen, auto-reconnect, status chip)
    http://<LAN-IP>:8000/stream.mjpg the raw MJPEG stream (OBS / VLC / another HUD can embed it)
    http://<LAN-IP>:8000/snapshot.jpg the newest frame as one JPEG
    http://<LAN-IP>:8000/api/state   {"fps", "viewers", "frame_id", "width", "height", "encode_ms"}

Design for a 200-seat presentation:
  * The display loop costs one frame copy (`publish`, ~0.4 ms, rate-limited to PORTAL_FPS). JPEG encoding runs
    in the portal's own thread, once per frame, whatever the number of viewers.
  * Every viewer has its own thread that always sends the NEWEST encoded frame and skips the ones it missed:
    a slow laptop on weak Wi-Fi never holds the stream back for anybody else and never builds up delay.
  * Motion JPEG over plain HTTP/1.1: zero buffering in the browser (an <img>), ~1 frame of latency on a LAN,
    works in every browser, VLC and OBS without certificates or JavaScript frameworks.
  * If the port is taken the next free one is used; the engine logs and toasts the final URL.
"""
import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

PORTAL_PORT = 8000
PORTAL_FPS = 30.0
JPEG_QUALITY = 78
BOUNDARY = b"padeliqframe"

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>PadelIQ LIVE</title>
<style>
html,body{margin:0;height:100%;background:#000;overflow:hidden;font-family:"Segoe UI",Arial,sans-serif;color:#fff}
#v{position:fixed;inset:0;width:100%;height:100%;object-fit:contain;background:#000}
#chip{position:fixed;left:14px;bottom:14px;display:flex;gap:10px;align-items:center;padding:7px 12px;
      background:rgba(10,10,12,.62);border:1px solid rgba(255,255,255,.12);border-radius:10px;font-size:13px;
      letter-spacing:.3px;backdrop-filter:blur(6px);transition:opacity .6s}
#chip.hide{opacity:0}
.dot{width:9px;height:9px;border-radius:50%;background:#2ecc71;box-shadow:0 0 10px #2ecc71}
.dot.off{background:#e74c3c;box-shadow:none}
#hint{position:fixed;right:14px;bottom:14px;font-size:12px;opacity:.55}
#off{position:fixed;inset:0;display:none;align-items:center;justify-content:center;background:#000;font-size:20px;letter-spacing:.5px}
</style></head><body>
<img id="v" alt="PadelIQ live">
<div id="off">PadelIQ LIVE - waiting for the engine ...</div>
<div id="chip"><span class="dot" id="d"></span><b>PadelIQ LIVE</b><span id="s">connecting ...</span></div>
<div id="hint">click = full screen</div>
<script>
var v=document.getElementById('v'),s=document.getElementById('s'),d=document.getElementById('d'),
    chip=document.getElementById('chip'),off=document.getElementById('off');
var tries=0,lastId=-1,stall=0;
function connect(){v.src='/stream.mjpg?t='+Date.now();}
v.onload=function(){tries=0;d.classList.remove('off');off.style.display='none';};
v.onerror=function(){d.classList.add('off');s.textContent='reconnecting ...';
  setTimeout(connect,Math.min(3000,400*(++tries)));};
connect();
function poll(){
  fetch('/api/state',{cache:'no-store'}).then(function(r){return r.json();}).then(function(j){
    s.textContent=j.fps.toFixed(0)+' fps | '+j.viewers+(j.viewers==1?' viewer':' viewers')+' | '+j.width+'x'+j.height;
    d.classList.remove('off');off.style.display='none';
    if(j.frame_id===lastId){if(++stall>=3){stall=0;connect();}}else{stall=0;}
    lastId=j.frame_id;
  }).catch(function(){d.classList.add('off');s.textContent='engine offline - retrying';off.style.display='flex';
    setTimeout(connect,1500);}).then(function(){setTimeout(poll,2000);});
}
poll();
document.body.addEventListener('click',function(){
  var de=document.documentElement;
  if(!document.fullscreenElement){if(de.requestFullscreen)de.requestFullscreen();}
  else if(document.exitFullscreen){document.exitFullscreen();}
});
var hideT;function wake(){chip.classList.remove('hide');clearTimeout(hideT);hideT=setTimeout(function(){chip.classList.add('hide');},4000);}
document.addEventListener('mousemove',wake);document.addEventListener('touchstart',wake);wake();
</script></body></html>
"""


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "PadelIQ-portal/1.0"

    def log_message(self, fmt, *args):          # quiet: the engine log stays readable
        pass

    def _send(self, code, ctype, body, extra=None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("Access-Control-Allow-Origin", "*")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def do_HEAD(self):
        self.do_GET(head=True)

    def do_GET(self, head=False):
        p = self.server.portal
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            return self._send(200, "text/html; charset=utf-8", b"" if head else PAGE.encode("utf-8"))
        if path == "/health":
            return self._send(200, "text/plain", b"ok")
        if path == "/api/state":
            return self._send(200, "application/json", json.dumps(p.state()).encode("ascii"))
        if path == "/snapshot.jpg":
            data = p.latest_jpeg(timeout=1.0)
            if data is None:
                return self._send(503, "text/plain", b"no frame yet")
            return self._send(200, "image/jpeg", b"" if head else data)
        if path == "/stream.mjpg":
            return self._stream()
        return self._send(404, "text/plain", b"not found")

    def _stream(self):
        p = self.server.portal
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=" + BOUNDARY.decode("ascii"))
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        self.send_header("Pragma", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        p.viewer_joined()
        last = -1
        try:
            while p.running:
                data, fid = p.wait_frame(last, timeout=0.5)
                if data is None:
                    continue                           # nothing new yet (engine between frames)
                last = fid
                self.wfile.write(b"--" + BOUNDARY + b"\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                 + str(len(data)).encode("ascii") + b"\r\n\r\n" + data + b"\r\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError, ValueError):
            pass
        finally:
            p.viewer_left()


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 64


class _Server6(_Server):
    """Dual-stack listener: one socket on [::] that also accepts IPv4 (IPV6_V6ONLY off), so the portal answers
    on http://<ip>:port/ AND on http://<computer-name>.local:port/ (mDNS often resolves to the IPv6 address)."""
    address_family = socket.AF_INET6

    def server_bind(self):
        try:
            self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        except (OSError, AttributeError):
            pass
        super().server_bind()


class NameAnnouncer:
    """Tiny built-in mDNS responder (no library): answers multicast-DNS "A" queries for a friendly name such as
    `ovanya.local` with this PC's LAN IP, so the portal has a link that never changes with the Wi-Fi IP. Every
    phone / laptop on the LAN resolves <name>.local by multicast DNS (Windows 10+, macOS, iOS, Android, Linux).
    Runs in a daemon thread; silently off when multicast is unavailable (the IP link always works)."""
    GROUP, PORT, TTL = "224.0.0.251", 5353, 120

    def __init__(self, name, ip, port, log_fn=None, start=True):
        self.name = str(name).strip().lower().replace(" ", "-").rstrip(".")
        if self.name.endswith(".local"):
            self.name = self.name[:-6]
        self.host = f"{self.name}.local"
        self.url = f"http://{self.host}:{port}/"
        self.ip, self.log_fn = ip, log_fn
        self.answered = 0
        self.ok = False
        self.running = True
        self._sock = None
        try:
            sk = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
            sk.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sk.bind(("", self.PORT))
            mreq = socket.inet_aton(self.GROUP) + socket.inet_aton(ip)
            sk.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, mreq)
            sk.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_IF, socket.inet_aton(ip))
            sk.setsockopt(socket.IPPROTO_IP, socket.IP_MULTICAST_TTL, 255)
            sk.settimeout(0.5)
            self._sock = sk
            self.ok = True
            if start:
                threading.Thread(target=self._loop, name="PadelIQ-mdns", daemon=True).start()
        except OSError as exc:
            if log_fn:
                log_fn(f"LAN portal name {self.host} not announced ({exc}) - the IP link still works")

    # ---- DNS wire helpers
    @staticmethod
    def _read_name(data, off):
        labels = []
        while True:
            if off >= len(data):
                return None, off
            n = data[off]
            if n == 0:
                return ".".join(labels), off + 1
            if n & 0xC0:                                   # compression pointer: not used in queries we serve
                return ".".join(labels), off + 2
            labels.append(data[off + 1:off + 1 + n].decode("ascii", "ignore"))
            off += 1 + n

    def _encode_name(self):
        out = b""
        for lab in self.host.split("."):
            out += bytes([len(lab)]) + lab.encode("ascii")
        return out + b"\x00"

    def _answer(self, tid, unicast):
        """One A record with the cache-flush bit; multicast answers carry id 0 (RFC 6762), legacy unicast keeps it."""
        import struct
        header = struct.pack(">HHHHHH", tid if unicast else 0, 0x8400, 0, 1, 0, 0)
        rr = self._encode_name() + struct.pack(">HHIH", 1, 0x8001, self.TTL, 4) + socket.inet_aton(self.ip)
        return header + rr

    def handle(self, data, addr):
        """Parse one packet; returns the reply bytes + destination, or None. Pure function for tests."""
        import struct
        if len(data) < 12:
            return None
        tid, flags, qd = struct.unpack(">HHH", data[:6])
        if flags & 0x8000 or qd == 0:
            return None                                    # a response, or nothing asked
        off = 12
        for _ in range(qd):
            qname, off = self._read_name(data, off)
            if qname is None or off + 4 > len(data):
                return None
            qtype, qclass = struct.unpack(">HH", data[off:off + 4])
            off += 4
            if qname.lower().rstrip(".") == self.host and qtype in (1, 255) and (qclass & 0x7FFF) in (1, 255):
                unicast = addr[1] != self.PORT or bool(qclass & 0x8000)
                dest = addr if unicast else (self.GROUP, self.PORT)
                return self._answer(tid, unicast), dest
        return None

    def _loop(self):
        while self.running and self._sock is not None:
            try:
                data, addr = self._sock.recvfrom(2048)
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                res = self.handle(data, addr)
                if res is not None:
                    self._sock.sendto(res[0], res[1])
                    self.answered += 1
            except OSError:
                pass

    def close(self):
        self.running = False
        try:
            if self._sock is not None:
                self._sock.close()
        except OSError:
            pass


class HudPortal:
    """Serve the live HUD on the LAN. `publish(frame)` from the display loop; everything else is background."""

    def __init__(self, port=PORTAL_PORT, host="0.0.0.0", fps=PORTAL_FPS, quality=JPEG_QUALITY, lan_ip=None,
                 log_fn=None, start=True, name=None):
        self.log_fn = log_fn
        self.name = None                       # NameAnnouncer for http://<name>.local:port/ (optional)
        self.period = 1.0 / float(fps) if fps and fps > 0 else 0.0
        self.quality = int(quality)
        self.running = True
        self._slot = None                      # newest HUD frame handed in by the display loop
        self._slot_id = 0
        self._slot_cond = threading.Condition()
        self._jpeg = None                      # newest encoded frame
        self._jpeg_id = 0
        self._jpeg_cond = threading.Condition()
        self._last_pub = -1e9
        self._next_due = -1e9
        self._viewers = 0
        self._vlock = threading.Lock()
        self.frames = 0
        self.encode_ms = 0.0
        self.fps = 0.0
        self._fps_n, self._fps_t0 = 0, time.time()
        self.size = (0, 0)
        self.server, self.port = self._bind(host, int(port))
        self.server.portal = self
        self.lan_ip = lan_ip or self._guess_ip()
        self.url = f"http://{self.lan_ip}:{self.port}/"
        self.name_url = None
        if name and start:
            self.name = NameAnnouncer(name, self.lan_ip, self.port, log_fn=log_fn)
            self.name_url = self.name.url if self.name.ok else None
        self._threads = []
        if start:
            for name, fn in (("PadelIQ-portal-http", self.server.serve_forever), ("PadelIQ-portal-enc", self._encode_loop)):
                t = threading.Thread(target=fn, name=name, daemon=True)
                t.start()
                self._threads.append(t)

    # ------------------------------------------------------------------ setup
    @staticmethod
    def _bind(host, port):
        """Bind `port`, else the next free one of the following nine (another PadelIQ instance may hold 8000)."""
        candidates = [port] if port == 0 else [port + i for i in range(10)]
        last_exc = None
        for p in candidates:
            if host in ("0.0.0.0", "", "::"):
                try:                                       # dual-stack first (IPv4 + IPv6 on one socket) ...
                    srv = _Server6(("::", p), _Handler)
                    return srv, srv.server_address[1]
                except OSError as exc:
                    last_exc = exc
            try:                                           # ... else plain IPv4
                srv = _Server((host if host != "::" else "0.0.0.0", p), _Handler)
                return srv, srv.server_address[1]
            except OSError as exc:
                last_exc = exc
        raise OSError(f"LAN portal: no free port in {candidates[0]}..{candidates[-1]} ({last_exc})")

    @staticmethod
    def _guess_ip():
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            s.connect(("8.8.8.8", 80))
            ip = s.getsockname()[0]
            s.close()
            return ip
        except OSError:
            return "127.0.0.1"

    # ------------------------------------------------------------------ live side
    def publish(self, frame, force=False):
        """Display loop: hand in the newest HUD frame (BGR). Returns True when it was taken (rate-limited)."""
        if not self.running or frame is None or frame.ndim != 3:
            return False
        now = time.perf_counter()
        # Deadline accumulator, not "time since the last publish": the display loop ticks with jitter (16-50 ms),
        # and a since-last gate would drop every tick that lands a little early, leaving 20-23 fps. The next
        # deadline advances by one period from the previous deadline, so the average rate is exactly `fps`.
        if not force and now < self._next_due:
            return False
        nd = self._next_due + self.period                  # keep the cadence through jitter ...
        if nd < now:                                        # ... but never burst after a gap: restart the clock
            nd = now + self.period
        self._next_due = nd
        self._last_pub = now
        with self._slot_cond:
            self._slot = frame.copy()          # one copy: the caller may reuse its buffer at once
            self._slot_id += 1
            self._slot_cond.notify()
        return True

    def state(self):
        h, w = self.size
        return {"fps": round(self.fps, 1), "viewers": self._viewers, "frame_id": self._jpeg_id, "frames": self.frames,
                "width": w, "height": h, "encode_ms": round(self.encode_ms, 1), "url": self.url, "port": self.port,
                "name_url": self.name_url}

    def stop(self):
        self.running = False
        if self.name is not None:
            self.name.close()
        with self._slot_cond:
            self._slot_cond.notify_all()
        with self._jpeg_cond:
            self._jpeg_cond.notify_all()
        try:
            self.server.shutdown()
            self.server.server_close()
        except Exception:
            pass

    # ------------------------------------------------------------------ viewers
    def viewer_joined(self):
        with self._vlock:
            self._viewers += 1
            n = self._viewers
        if self.log_fn and n in (1, 5, 10, 25, 50, 100):
            self.log_fn(f"LAN portal: {n} viewer{'s' if n != 1 else ''} connected")

    def viewer_left(self):
        with self._vlock:
            self._viewers = max(0, self._viewers - 1)

    def latest_jpeg(self, timeout=0.0):
        with self._jpeg_cond:
            if self._jpeg is None and timeout > 0:
                self._jpeg_cond.wait(timeout)
            return self._jpeg

    def wait_frame(self, last_id, timeout=0.5):
        """(jpeg bytes, id) of the newest frame newer than `last_id`, or (None, last_id) after `timeout`."""
        with self._jpeg_cond:
            if self._jpeg_id == last_id or self._jpeg is None:
                self._jpeg_cond.wait(timeout)
            if self._jpeg is None or self._jpeg_id == last_id:
                return None, last_id
            return self._jpeg, self._jpeg_id

    # ------------------------------------------------------------------ encoder thread
    def _encode_loop(self):
        seen = 0
        params = [int(cv2.IMWRITE_JPEG_QUALITY), self.quality]
        while self.running:
            with self._slot_cond:
                if self._slot_id == seen:
                    self._slot_cond.wait(0.5)
                if self._slot_id == seen or self._slot is None:
                    continue
                frame, seen = self._slot, self._slot_id
            t0 = time.perf_counter()
            ok, buf = cv2.imencode(".jpg", frame, params)
            if not ok:
                continue
            data = buf.tobytes()
            ms = (time.perf_counter() - t0) * 1000.0
            self.encode_ms = ms if not self.encode_ms else 0.9 * self.encode_ms + 0.1 * ms
            self.size = (int(frame.shape[0]), int(frame.shape[1]))
            with self._jpeg_cond:
                self._jpeg, self._jpeg_id = data, self._jpeg_id + 1
                self._jpeg_cond.notify_all()
            self.frames += 1
            self._fps_n += 1
            now = time.time()
            if now - self._fps_t0 >= 1.0:
                self.fps = self._fps_n / (now - self._fps_t0)
                self._fps_n, self._fps_t0 = 0, now
