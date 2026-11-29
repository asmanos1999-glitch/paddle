# -*- coding: utf-8 -*-
"""
PadelIQ Real-Time Live Camera Engine
====================================

Sources supported:
  * ESP32-CAM MJPEG streams   (http://<ip>:81/stream)
  * RTSP / HTTP IP cameras    (rtsp://user:pass@host:554/...)
  * USB / built-in webcams    (0, 1, ... — DirectShow fallback on Windows)
  * YouTube videos / lives    (https://www.youtube.com/watch?v=... resolved with `yt-dlp -g`)
  * Local video files         (looped at native FPS = "simulated live stream")
  * auto (default)            ESP32 / PADELIQ_STREAM_URL -> webcam 0/1 -> local .mp4

Keys while streaming:
  [C] calibrate the 4 court floor corners   [R] reset stats
  [S] start/stop MP4 recording              [Q]/[Esc] quit

Smoke test (headless, exits 0 on success):
  python padeliq_live_stream.py --source sim --test-run 100

Automatic court calibration from the court lines (saved per source type):
  python padeliq_live_stream.py --source sim --auto-calibrate
"""
import os

# Must be set before cv2 is imported: quieter logs + much faster MSMF webcam open on Windows.
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")
# RTSP over TCP is far more reliable than UDP on Wi-Fi networks.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

import sys
import glob
import json
import math
import time
import queue
import socket
import shutil
import subprocess
import threading
import argparse
import traceback
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from datetime import datetime
from urllib.parse import urlparse

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

import court_geometry_ai as CG
import padeliq_ai_analyst as AN
import padeliq_hardware as HW
import padeliq_obstruction as OB
import padeliq_orientation as ORI
import padeliq_reid as REID
import padeliq_score as SC
import padeliq_portal as PORTAL

# Never crash on console encoding (Windows cp1252 consoles, redirected output).
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# =====================================================================
# 1. Court standard, file locations and HUD colours
# =====================================================================
APP_DIR = os.path.dirname(os.path.abspath(__file__))

COURT_WIDTH_M = 10.0
COURT_LENGTH_M = 20.0
NET_Y_M = COURT_LENGTH_M / 2.0
SERVICE_LINE_OFFSET_M = 6.95                       # from the net, per padel rules
SERVICE_LINE_NEAR_M = NET_Y_M - SERVICE_LINE_OFFSET_M   # 3.05 m
SERVICE_LINE_FAR_M = NET_Y_M + SERVICE_LINE_OFFSET_M    # 16.95 m

LIVE_CALIBRATION_FILE = os.path.join(APP_DIR, "live_court_calibration.json")
SIM_CALIBRATION_FILE = os.path.join(APP_DIR, "sim_court_calibration.json")
WEBCAM_SOURCE_NAMES = ("webcam", "brio", "camera", "usb", "cam")
MOBILE_CALIBRATION_FILE = os.path.join(APP_DIR, "mobile_court_calibration.json")
MOBILE_SOURCE_NAMES = ("mobile", "phone", "qr", "mobile-qr", "mobile_qr")
# Ranked name hints for the external colour webcam (DirectShow friendly names). IR / depth sensors are skipped.
PREFERRED_CAMERA_HINTS = ("brio", "logitech", "c920", "c922", "c930", "streamcam", "elgato", "obsbot", "insta360")
IR_CAMERA_HINTS = (" ir ", "infrared", "ir camera", "depth", "windows hello")
LEGACY_VIDEO_CALIBRATION_FILE = os.path.join(APP_DIR, "court_calibration.json")
VERIFY_SCREENSHOT = os.path.join(APP_DIR, "live_hud_verified.jpg")
PREFERRED_SIM_VIDEOS = ("clean_padel_match.mp4", "padel_input.mp4")

KCONF = CG.KCONF                # pose keypoint confidence threshold
STALL_TIMEOUT_S = 2.5           # watchdog: no frames for this long -> reconnect
WEBCAM_PROFILE_FILE = os.path.join(APP_DIR, "webcam_profiles.json")   # negotiated mode per webcam index
DEFAULT_CAM_SIZE = (1280, 720)
DEFAULT_CAM_FPS = 60            # request the max; the driver clamps to what the sensor/USB mode delivers
DEFAULT_IMGSZ = 480             # YOLO input for the PyTorch fallback (the OpenVINO export is a fixed 288x480 = 16:9)
WEBCAM_STALL_S = 0.4            # USB camera: no frame for 0.4 s -> hold the last frame and re-initialise in the background
WEBCAM_READ_FAIL_S = 0.12       # ... or failed reads for this long (unplugged / USB glitch): do not wait for the watchdog
AF_SETTLE_S = 2.5               # autofocus gets this long after connecting, then the lens position is locked
CTRL_GRACE_S = 5.0              # a driver property call (exposure / focus) may block this long before it counts as a stall
CONNECT_GRACE_S = 2.0           # right after (re)opening a webcam the relaxed stall limit applies (driver start-up) ...
CONNECT_GRACE_FRAMES = 8        # ... until it has delivered this many frames
EXPOSURE_GUARD_RATIO = 0.6      # auto exposure: frame rate below this share of the camera's normal rate ...
EXPOSURE_GUARD_S = 2.0          # ... for this long = the driver stretched the shutter in dim light -> cap it
EXPOSURE_MODES = ("auto", "sport")
EXPOSURE_LABELS = {"auto": "Auto Exposure", "sport": "Fast Sport Shutter (Max FPS)"}
SPORT_EXPOSURE = -5             # DirectShow/MSMF log2 seconds: -5 = 1/32 s (-6 = 1/64 s for 60 fps in bright halls)
DARK_LUMA = 65                  # sport mode: lift gain (then software gamma) while the mean frame luminance is below this
F12_KEYS = (0x7B0000, 65481)    # cv2.waitKeyEx code of F12 on Windows / GTK
F11_KEYS = (0x7A0000, 65480)    # cv2.waitKeyEx code of F11 on Windows / GTK (full screen toggle, like [F])
MAX_PLAYER_SPEED_MS = 8.5       # physical cap for sprinting padel players
HEAT_CELL_M = 0.5               # heatmap resolution (20 x 40 cells over the 10 x 20 m court)
FOOT_PIXEL_SIGMA = 10.0         # foot-point jitter (px; far feet are often cut by the net band) -> metres via local homography scale
KF_ACCEL_SIGMA = 2.0            # m/s^2 process noise of the constant-velocity Kalman filter
MOVE_SPEED_MS = 0.45            # below this filtered speed a player counts as standing (no distance)
BASE_HUD_HEIGHT = 720.0         # HUD is designed at 720p and scaled from there

ATTACK_ZONE_M = 4.5             # net attack zone: within this distance of the net
HIT_REACH_M = 2.6               # a shot is credited to the nearest player within this court distance of the ball
HIT_FLASH_S = 0.45              # box + ground ring flash after a shot

# Broadcast team colours (BGR). Team A = far-court pair P1 / P2, Team B = near-court pair P3 / P4.
TEAM_COLOR = {"A": (28, 159, 255), "B": (255, 212, 0)}        # #FF9F1C warm orange, #00D4FF electric cyan
HIT_COLOR = (48, 59, 255)                                     # #FF3B30 shot-impact coral
SLOT_TEAM = {1: "A", 2: "A", 3: "B", 4: "B"}
SLOT_COLORS = {sid: TEAM_COLOR[team] for sid, team in SLOT_TEAM.items()}
FONT = cv2.FONT_HERSHEY_SIMPLEX


def log(msg):
    print(f"[PadelIQ {datetime.now():%H:%M:%S}] {msg}", flush=True)


# =====================================================================
# 2. Source resolution (auto / sim / webcam / ESP32 / RTSP / file)
# =====================================================================
@dataclass
class SourceSpec:
    source: object                 # int (webcam index) or str (URL / file path)
    kind: str                      # "webcam" | "stream" | "file" | "youtube" | "mobile" (QR-paired phone)
    label: str = ""
    api_candidates: list = field(default_factory=lambda: [cv2.CAP_ANY])
    page_url: str = ""             # YouTube page URL (re-resolved with yt-dlp on reconnect)
    is_live: bool = True
    fps_hint: float = 0.0
    webcam_profile: dict = None    # negotiated webcam mode (backend / MJPG / size), reused on reconnect
    device_name: str = ""          # DirectShow friendly name (e.g. "Logitech BRIO") when known


STREAM_SCHEMES = ("http://", "https://", "rtsp://", "rtsps://", "rtmp://", "udp://", "tcp://")


def webcam_backends(preference="auto"):
    """Default backend first, DirectShow fallback on Windows (as requested)."""
    pref = (preference or "auto").lower()
    if pref == "dshow":
        return [cv2.CAP_DSHOW]
    if pref == "msmf":
        return [cv2.CAP_MSMF]
    if pref == "any":
        return [cv2.CAP_ANY]
    if os.name == "nt":
        # DirectShow first: it is the only Windows backend where FOURCC=MJPG is honoured (Logitech BRIO & co.);
        # MSMF next (negotiates compressed modes internally), then whatever OpenCV picks.
        return [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    return [cv2.CAP_ANY]


def normalize_esp32_url(value):
    """'192.168.1.50' -> 'http://192.168.1.50:81/stream'. Full URLs pass through."""
    value = (value or "").strip().strip('"')
    if not value:
        return ""
    if value.lower().startswith(STREAM_SCHEMES):
        return value
    host = value.split("/")[0]
    if ":" not in host:
        host += ":81"
    return f"http://{host}/stream"


def is_url_reachable(url, timeout=1.5):
    """Cheap TCP probe of the stream host:port (no full HTTP/RTSP handshake)."""
    try:
        u = urlparse(url)
        default_ports = {"http": 80, "https": 443, "rtsp": 554, "rtsps": 322, "rtmp": 1935}
        port = u.port or default_ports.get(u.scheme, 80)
        if not u.hostname:
            return False
        with socket.create_connection((u.hostname, port), timeout=timeout):
            return True
    except Exception:
        return False


YOUTUBE_HOSTS = ("youtube.com", "youtu.be", "youtube-nocookie.com")
# H.264 first (decodes everywhere), never AV1 (often unsupported by OpenCV's FFmpeg), <= 720p for CPU budget.
YOUTUBE_FORMAT = "bv*[height<=720][vcodec^=avc1]/bv*[height<=720][vcodec!^=av01]/b[height<=720]/bv*/b"


def is_youtube_url(value):
    try:
        host = (urlparse(str(value).strip()).hostname or "").lower()
        return any(host == h or host.endswith("." + h) for h in YOUTUBE_HOSTS)
    except Exception:
        return False


def ytdlp_base_command():
    exe = shutil.which("yt-dlp")
    return [exe] if exe else [sys.executable, "-m", "yt_dlp"]


def resolve_youtube(page_url, timeout=90):
    """
    Resolve a YouTube video / live URL to a direct media URL with `yt-dlp -g`.
    Returns (direct_url, is_live, fps). Raises RuntimeError with a readable reason.
    """
    base = ytdlp_base_command()
    args = ["--no-warnings", "--no-playlist", "-f", YOUTUBE_FORMAT,
            "-O", "%(is_live)s|%(fps)s|%(width)sx%(height)s", "-g", page_url]
    attempts = []
    if shutil.which("node") or shutil.which("deno"):
        rt = "node" if shutil.which("node") else "deno"
        attempts.append(base + ["--js-runtimes", rt] + args)
    attempts.append(base + args)
    last_err = "yt-dlp is not installed (pip install yt-dlp)"
    for cmd in attempts:
        try:
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                                 encoding="utf-8", errors="replace", creationflags=flags)
        except FileNotFoundError:
            continue
        except subprocess.TimeoutExpired:
            last_err = "yt-dlp timed out"
            continue
        lines = [ln.strip() for ln in (res.stdout or "").splitlines() if ln.strip()]
        urls = [ln for ln in lines if ln.startswith("http")]
        meta = next((ln for ln in lines if "|" in ln and not ln.startswith("http")), "")
        if res.returncode == 0 and urls:
            parts = (meta.split("|") + ["", "", ""])[:3]
            is_live = parts[0].strip().lower() == "true"
            try:
                fps = float(parts[1])
            except ValueError:
                fps = 0.0
            return urls[0], is_live, fps
        err_lines = [ln for ln in (res.stderr or "").splitlines() if ln.strip()]
        last_err = err_lines[-1] if err_lines else f"yt-dlp exit code {res.returncode}"
        if "no such option" not in last_err.lower():
            break
    raise RuntimeError(last_err)


def find_simulation_video(explicit=None):
    if explicit:
        path = explicit if os.path.isabs(explicit) else os.path.join(APP_DIR, explicit)
        if os.path.isfile(path):
            return path
        if os.path.isfile(explicit):
            return os.path.abspath(explicit)
        log(f"WARNING: --video '{explicit}' not found, searching the project folder instead.")
    for name in PREFERRED_SIM_VIDEOS:
        preferred = os.path.join(APP_DIR, name)
        if os.path.isfile(preferred):
            return preferred
    for path in sorted(glob.glob(os.path.join(APP_DIR, "*.mp4"))):
        name = os.path.basename(path).lower()
        if "recording" in name or "__tmp__" in name:
            continue
        cap = cv2.VideoCapture(path)
        ok = cap.isOpened() and cap.read()[0]
        cap.release()
        if ok:
            return path
    return None


def open_capture(source, api, timeout_s, params=None, require_frame=True, configure=None):
    """
    Open cv2.VideoCapture in a helper thread so a hanging driver / dead host can
    never freeze the caller. Returns (cap, first_frame) or (None, None).
    """
    result = {}

    def worker():
        cap = None
        try:
            cap = cv2.VideoCapture(source, api, params) if params else cv2.VideoCapture(source, api)
            if cap is not None and cap.isOpened():
                try:
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)        # never let the driver queue stale frames
                except Exception:
                    pass
                if configure is not None:
                    configure(cap)                            # FOURCC/size/FPS must be set before the first read
                if require_frame:
                    frame = None
                    for _ in range(5):          # some webcams return a few empty frames first
                        ok, frame = cap.read()
                        if ok and frame is not None and frame.size > 0:
                            result["frame"] = frame
                            break
                        time.sleep(0.05)
        except Exception as exc:
            result["error"] = exc
        result["cap"] = cap

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    t.join(timeout_s)
    if t.is_alive():
        # Abandon it; release the handle in the background once the driver returns.
        def reaper():
            t.join()
            c = result.get("cap")
            if c is not None:
                c.release()
        threading.Thread(target=reaper, daemon=True).start()
        return None, None

    cap = result.get("cap")
    if cap is None or not cap.isOpened() or (require_frame and "frame" not in result):
        if cap is not None:
            cap.release()
        return None, None
    return cap, result.get("frame")


def fourcc_str(cap):
    v = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
    s = "".join(chr((v >> (8 * i)) & 0xFF) for i in range(4))
    return s if s.isprintable() and s.strip() else f"0x{v:08x}"


def _load_webcam_profiles():
    try:
        with open(WEBCAM_PROFILE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def save_webcam_profile(index, profile):
    data = _load_webcam_profiles()
    data[str(index)] = profile
    try:
        with open(WEBCAM_PROFILE_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    except OSError:
        pass


def webcam_configurer(width, height, fps, mjpg=True):
    """Order matters on Windows: FOURCC=MJPG *before* width/height/FPS, otherwise DirectShow keeps raw YUY2
    (5-10 fps at 720p and a saturated USB bus)."""
    def configure(cap):
        if mjpg:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
        cap.set(cv2.CAP_PROP_FPS, float(fps))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return configure


def list_dshow_cameras():
    """DirectShow video-input names in the same order as OpenCV CAP_DSHOW indices (Windows + pygrabber).
    Returns [] when unavailable - callers then fall back to probing indices."""
    if os.name != "nt":
        return []
    try:
        try:                                # the camera supervisor thread calls this too: COM is per thread
            import comtypes
            comtypes.CoInitialize()
        except Exception:
            pass
        from pygrabber.dshow_graph import FilterGraph
        return [str(n) for n in FilterGraph().get_input_devices()]
    except Exception:
        return []


def _is_ir_name(name):
    n = f" {name.lower()} "
    return any(k in n for k in IR_CAMERA_HINTS)


def _frame_is_colour(frame):
    """IR / monochrome sensors deliver R == G == B."""
    if frame is None or frame.ndim < 3 or frame.shape[2] < 3:
        return False
    sm = frame[::8, ::8].astype(np.int16)
    return float(np.mean(np.abs(sm[..., 0] - sm[..., 1])) + np.mean(np.abs(sm[..., 1] - sm[..., 2]))) > 3.0


def find_best_webcam(backends=None, max_probe=4):
    """-> (index, name, api_candidates) of the best colour webcam, or (None, None, None).
    Order: names matching PREFERRED_CAMERA_HINTS (Logitech BRIO first), then other cameras; IR sensors skipped
    by name and by a monochrome-frame check. With several cameras only DirectShow is used, because its index
    order is the one pygrabber reports (MSMF may number devices differently)."""
    backends = list(backends or webcam_backends("auto"))
    names = list_dshow_cameras()
    if names:
        def rank(i):
            low = names[i].lower()
            pref = next((k for k, h in enumerate(PREFERRED_CAMERA_HINTS) if h in low), len(PREFERRED_CAMERA_HINTS))
            return (_is_ir_name(names[i]), pref, i)
        order = sorted(range(len(names)), key=rank)
        log("Cameras: " + ", ".join(f"[{i}] {n}" for i, n in enumerate(names)))
    else:
        order = list(range(max_probe))
    multi = len(names) > 1
    probe_api = cv2.CAP_DSHOW if os.name == "nt" else backends[0]
    for idx in order:
        name = names[idx] if idx < len(names) else f"camera {idx}"
        if names and _is_ir_name(name):
            log(f"Skipping IR/depth sensor [{idx}] {name}")
            continue
        cap, frame = open_capture(idx, probe_api, timeout_s=6.0)
        if cap is None:
            continue
        cap.release()
        if not _frame_is_colour(frame):
            log(f"Skipping monochrome/IR camera [{idx}] {name}")
            continue
        apis = [cv2.CAP_DSHOW] if (multi and os.name == "nt") else backends
        log(f"Selected webcam [{idx}] {name}")
        return idx, name, apis
    return None, None, None


def probe_webcam(index, backends, timeout_s=4.0):
    for api in backends:
        cap, frame = open_capture(index, api, timeout_s)
        if cap is not None:
            cap.release()
            return api
    return None


def resolve_source(source_arg, esp32_ip=None, video=None, backend="auto"):
    """Turn the --source argument into a SourceSpec. Returns None if nothing usable."""
    s = (str(source_arg) if source_arg is not None else "auto").strip().strip('"')
    low = s.lower()
    backends = webcam_backends(backend)

    def file_spec():
        path = find_simulation_video(video)
        if not path:
            return None
        return SourceSpec(path, "file", f"SIM LOOP: {os.path.basename(path)}")

    if low == "auto":
        candidates = []
        if esp32_ip:
            candidates.append(("ESP32-CAM", normalize_esp32_url(esp32_ip)))
        env_url = os.environ.get("PADELIQ_STREAM_URL", "").strip()
        if env_url:
            candidates.append(("PADELIQ_STREAM_URL", normalize_esp32_url(env_url)))
        for name, url in candidates:
            log(f"[auto] probing {name}: {url}")
            if is_youtube_url(url):
                return SourceSpec(url, "youtube", f"YOUTUBE: {url}", page_url=url)
            if is_url_reachable(url):
                log(f"[auto] -> using network stream {url}")
                return SourceSpec(url, "stream", f"{name}: {url}")
            log(f"[auto]    {name} not reachable.")
        log("[auto] looking for a colour webcam (Logitech BRIO preferred) ...")
        idx, name, apis = find_best_webcam(backends)
        if idx is not None:
            log(f"[auto] -> using webcam [{idx}] {name}")
            return SourceSpec(idx, "webcam", f"WEBCAM {idx}: {name}", apis, device_name=name)
        log("[auto] no camera attached -> falling back to the simulated live stream (local .mp4)")
        return file_spec()

    if low in ("sim", "simulate", "simulated", "test", "file", "video"):
        return file_spec()
    if low in MOBILE_SOURCE_NAMES:
        # Frames are pushed by the phone over WSS (padeliq_mobile_bridge.MobileCamera) - nothing to open here.
        return SourceSpec("mobile", "mobile", "MOBILE QR CAMERA")
    if low in WEBCAM_SOURCE_NAMES:
        idx, name, apis = find_best_webcam(backends)
        if idx is None:
            log("No colour webcam found.")
            return None
        return SourceSpec(idx, "webcam", f"WEBCAM {idx}: {name}", apis, device_name=name)
    if s.isdigit():
        return SourceSpec(int(s), "webcam", f"WEBCAM {s}", backends)
    if is_youtube_url(s):
        return SourceSpec(s, "youtube", f"YOUTUBE: {s}", page_url=s)
    if low.startswith(STREAM_SCHEMES):
        return SourceSpec(s, "stream", _redact_url(s))
    for candidate in (s, os.path.join(APP_DIR, s)):
        if os.path.isfile(candidate):
            return SourceSpec(os.path.abspath(candidate), "file", f"FILE LOOP: {os.path.basename(candidate)}")
    # Bare IP / host[:port] => assume ESP32-CAM
    host = s.split("/")[0].split(":")[0]
    if host.replace(".", "").isdigit() and host.count(".") == 3:
        url = normalize_esp32_url(s)
        return SourceSpec(url, "stream", f"ESP32-CAM: {url}")
    return None


def _redact_url(url):
    try:
        u = urlparse(url)
        if u.password:
            return url.replace(f":{u.password}@", ":****@")
    except Exception:
        pass
    return url


def api_name(api):
    names = {cv2.CAP_ANY: "default", cv2.CAP_DSHOW: "DirectShow", cv2.CAP_MSMF: "MSMF", cv2.CAP_FFMPEG: "FFMPEG"}
    return names.get(api, str(api))


# =====================================================================
# 3. Zero-latency threaded camera with auto-reconnect watchdog
# =====================================================================
class ThreadedLiveCamera:
    """
    Continuously reads the newest frame in the background so the buffer never fills.

    * `_update()` is the supervisor / watchdog: it (re)connects, starts a reader for
      each connection "generation", and if no frame arrives for `stall_timeout`
      seconds it abandons that generation and re-opens cv2.VideoCapture(self.source).
      A reader stuck inside a blocking cap.read() (dead ESP32 / RTSP host) cannot
      freeze anything: it simply notices it is stale when the call returns and
      releases its own handle.
    * Webcams: default backend first, cv2.CAP_DSHOW fallback (Windows) if the default
      fails or takes too long.
    * Files: played at native FPS and looped seamlessly (simulated live stream).
    """

    def __init__(self, source, stall_timeout=STALL_TIMEOUT_S, open_timeout=6.0,
                 cam_width=None, cam_height=None, cam_fps=None, exposure="auto", sport_exposure=SPORT_EXPOSURE,
                 focus_lock=True, exposure_guard=True):
        if isinstance(source, SourceSpec):
            spec = source
        else:
            spec = resolve_source(source)
            if spec is None:
                raise ValueError(f"Unrecognised video source: {source!r}")
        self.spec = spec
        self.source = spec.source
        self.kind = spec.kind
        self.stall_timeout = float(stall_timeout)
        if self.kind == "webcam":
            self.stall_timeout = min(self.stall_timeout, WEBCAM_STALL_S)
        self.open_timeout = float(open_timeout)
        # Exposure control (webcams). Applied by the reader thread right after (re)connecting and on every toggle.
        self.exposure_mode = exposure if exposure in EXPOSURE_MODES else "auto"
        self.sport_exposure = float(sport_exposure)
        self.exposure_info = {"mode": self.exposure_mode, "label": EXPOSURE_LABELS[self.exposure_mode]}
        self._exp_dirty = True
        self._exp_saved = None
        self._gain_maxed = False
        self._gamma_lut = None
        self._last_luma_t = 0.0
        self._settings_req = False
        self.cam_width, self.cam_height = cam_width, cam_height
        self.cam_fps = cam_fps
        self.mode = ""                      # negotiated webcam mode, e.g. "DirectShow MJPG 1280x720@60"
        # Drift safeguards (webcams): lock the lens once autofocus settled, cap the shutter when the driver's
        # auto exposure stretches it in dim light (motion blur on the ball).
        self.focus_lock = bool(focus_lock)
        self.exposure_guard = bool(exposure_guard)
        self.exposure_guarded = False       # the guard switched auto exposure to the capped sport shutter
        self.exposure_locked = False        # match lock: the guard never changes the shutter on its own again
        self._focus_saved = None            # lens position held across reconnects
        self._focus_locked = False
        self._connected_at = 0.0
        self.measured_fps = 0.0             # real delivered frame rate (1 s window)
        self._fps_n, self._fps_t0 = 0, 0.0
        self._fps_base = 0.0                # the camera's normal rate in auto exposure
        self._slow_since = None
        # Glitch / hot-plug bookkeeping
        self.outages = 0                    # reconnects that actually interrupted the picture
        self.last_outage_s = None           # last frame before the drop -> first frame after it
        self.last_reinit_delay_s = None     # last frame before the drop -> re-initialisation started
        self._drop_t = None
        self._refocus_req = False
        self._ctrl_since = None             # reader is inside a (possibly slow) driver property call since
        self._frames_conn = 0               # frames delivered by the current connection

        # Single-slot "latest frame" (no queue): publish() overwrites, consumers wake on the condition.
        self.lock = threading.Condition()
        self.frame = None
        self.ret = False
        self.frame_id = 0
        self.last_frame_time = 0.0
        self.status = "connecting"          # connecting | live | reconnecting
        self.reconnect_count = 0
        self.active_api = None
        self.native_fps = 0.0
        self.last_error = ""

        self._gen = 0
        self._last_ok = time.time()
        self.running = True
        self.thread = threading.Thread(target=self._update, name="PadelIQCamera", daemon=True)
        self.thread.start()

    # ------------------------------------------------------------------ connect
    def _connect(self):
        """Blocking (with timeouts) attempt to open the source. Returns (cap, first_frame)."""
        if self.kind == "webcam":
            return self._connect_webcam()

        if self.kind == "youtube":
            try:
                log(f"Resolving YouTube stream with yt-dlp -g: {self.spec.page_url}")
                url, is_live, fps = resolve_youtube(self.spec.page_url)
            except Exception as exc:
                log(f"YouTube resolve failed: {exc}")
                self.last_error = f"yt-dlp: {exc}"
                return None, None
            self.spec.is_live = is_live
            self.source = url
            self.native_fps = fps if 1.0 <= fps <= 240.0 else 30.0
            log(f"YouTube {'LIVE' if is_live else 'video'} resolved ({self.native_fps:.0f} fps)")

        if self.kind in ("stream", "youtube"):
            params = []
            for name, val in (("CAP_PROP_OPEN_TIMEOUT_MSEC", 5000), ("CAP_PROP_READ_TIMEOUT_MSEC", 3000)):
                prop = getattr(cv2, name, None)
                if prop is not None:
                    params += [prop, val]
            cap, frame = open_capture(self.source, cv2.CAP_FFMPEG, self.open_timeout + 2.0, params or None)
            if cap is None:
                cap, frame = open_capture(self.source, cv2.CAP_ANY, self.open_timeout)
            if cap is None:
                self.last_error = "could not open stream"
            return cap, frame

        # file
        cap, frame = open_capture(self.source, cv2.CAP_ANY, self.open_timeout)
        if cap is not None:
            fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
            self.native_fps = fps if 1.0 <= fps <= 240.0 else 30.0
        return cap, frame

    def _connect_webcam(self):
        """Negotiate the fastest mode: DirectShow + MJPG (accepted only if the driver really switched to MJPG),
        then MSMF at the requested size, then whatever opens. The winner is cached per webcam index."""
        w = int(self.cam_width or DEFAULT_CAM_SIZE[0])
        h = int(self.cam_height or DEFAULT_CAM_SIZE[1])
        fps = float(self.cam_fps or DEFAULT_CAM_FPS)
        key = f"{self.source}|{self.spec.device_name}" if self.spec.device_name else str(self.source)
        cached = getattr(self.spec, "webcam_profile", None) or _load_webcam_profiles().get(key)
        attempts = []
        if cached and cached.get("api") in (self.spec.api_candidates + [cv2.CAP_ANY]) \
                and cached.get("size") == [w, h]:
            attempts.append((int(cached["api"]), bool(cached.get("mjpg", True)), "any"))
        for api in self.spec.api_candidates:
            attempts.append((api, True, "mjpg" if api == cv2.CAP_DSHOW else "size"))
        attempts.append((self.spec.api_candidates[0], False, "any"))
        seen = set()
        for api, mjpg, accept in attempts:
            if not self.running:
                return None, None
            if (api, mjpg, accept) in seen:
                continue
            seen.add((api, mjpg, accept))
            t0 = time.time()
            cap, frame = open_capture(self.source, api, timeout_s=max(self.open_timeout, 10.0),
                                      configure=webcam_configurer(w, h, fps, mjpg))
            if cap is None:
                log(f"Webcam {self.source}: {api_name(api)}{' MJPG' if mjpg else ''} failed or timed out.")
                continue
            fcc = fourcc_str(cap)
            fh, fw = frame.shape[:2]
            got_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
            ok = (accept == "any" or (accept == "mjpg" and fcc == "MJPG" and (fw, fh) == (w, h))
                  or (accept == "size" and (fw, fh) == (w, h)))
            if not ok:
                log(f"Webcam {self.source}: {api_name(api)} gave {fw}x{fh} {fcc} (no MJPG {w}x{h}) - trying next mode")
                cap.release()
                continue
            self.mode = f"{api_name(api)} {fcc} {fw}x{fh}@{got_fps:.0f}"
            self.native_fps = got_fps if 1.0 <= got_fps <= 240.0 else 30.0
            if self.active_api != api or not cached:
                log(f"Webcam {self.source} opened: {self.mode} (requested MJPG {w}x{h}@{fps:.0f}, "
                    f"{time.time() - t0:.1f}s)")
            self.active_api = api
            self.spec.api_candidates = [api] + [a for a in self.spec.api_candidates if a != api]
            profile = {"api": int(api), "mjpg": bool(mjpg), "size": [w, h], "mode": self.mode}
            self.spec.webcam_profile = profile
            if profile != cached:
                save_webcam_profile(key, profile)
            self._exp_dirty = True                        # re-apply the exposure mode on every (re)connect
            self._focus_locked = False                    # ... and the focus lock
            self._connected_at = time.time()
            self._frames_conn = 0
            self._fps_n, self._fps_t0, self._slow_since = 0, 0.0, None
            return cap, frame
        return None, None

    def _relocate_webcam(self):
        """Hot-plug: after re-plugging, Windows may list the camera under another index. Find it by name."""
        name = self.spec.device_name
        if not name or os.name != "nt":
            return False
        names = list_dshow_cameras()
        idx = next((i for i, n in enumerate(names) if n == name), None)
        if idx is None or idx == self.source:
            return False
        log(f"Webcam '{name}' moved from index {self.source} to {idx} after re-plugging.")
        self.source = self.spec.source = idx
        return True

    # ---------------------------------------------------------------- focus / exposure drift safeguards
    def refocus(self):
        """Run autofocus again, then lock the lens once it settled (operator key [O])."""
        self._focus_saved = None
        self._focus_locked = False
        self._refocus_req = True
        self._connected_at = time.time()

    def _focus_tick(self, cap):
        """Reader thread. Autofocus hunts whenever the lighting or the scene changes - on a fixed court camera
        that only ever blurs the ball. Let it settle once, then hold the lens position (restored instantly
        after a reconnect). Cameras without focus control simply report 'unsupported'."""
        if not self.focus_lock or self._focus_locked:
            return
        if self._refocus_req:
            self._refocus_req = False
            cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
        now = time.time()
        if self._focus_saved is not None:
            ok = bool(cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)) and bool(cap.set(cv2.CAP_PROP_FOCUS, self._focus_saved))
            self._focus_locked = True
            self.exposure_info["focus"] = {"locked": ok, "value": self._focus_saved, "restored": True}
        elif now - self._connected_at >= AF_SETTLE_S:
            val = cap.get(cv2.CAP_PROP_FOCUS)
            ok = bool(cap.set(cv2.CAP_PROP_AUTOFOCUS, 0))
            if ok and val is not None and math.isfinite(val) and val >= 0:
                self._focus_saved = float(val)
                cap.set(cv2.CAP_PROP_FOCUS, self._focus_saved)
            self._focus_locked = True
            self.exposure_info["focus"] = {"locked": ok, "value": self._focus_saved}
            log("Camera focus " + (f"locked at {self._focus_saved:.0f} (autofocus off: no hunting during play)"
                                   if ok and self._focus_saved is not None else
                                   "lock is not supported by this camera / backend (fixed-focus lens?)"))
        else:
            return
        self._last_ok = time.time()                   # slow driver property calls are not a stall

    def _guard_tick(self, now):
        """Auto exposure only: a frame rate that collapses and stays down means the driver lengthened the shutter
        for dim light. Switch to the capped sport shutter (hardware gain, then software gamma, keep the picture
        bright) so the ball stays sharp; the operator can return to auto exposure with [E]."""
        if self.exposure_locked or \
                not (self.kind == "webcam" and self.exposure_guard and self.exposure_mode == "auto"):
            self._slow_since = None
            return
        fps = self.measured_fps
        if now - self._connected_at < 3.0 or fps <= 0:
            self._fps_base = max(self._fps_base, fps)
            return
        if self._fps_base >= 20.0 and fps < EXPOSURE_GUARD_RATIO * self._fps_base:
            if self._slow_since is None:
                self._slow_since = now
            elif now - self._slow_since >= EXPOSURE_GUARD_S:
                log(f"Exposure guard: frame rate fell {self._fps_base:.0f} -> {fps:.0f} fps in auto exposure "
                    f"(dim light, long shutter) -> capped sport shutter so the ball stays sharp.")
                self.exposure_guarded = True
                self.exposure_mode = "sport"
                self._exp_dirty = True
                self._slow_since = None
        else:
            self._slow_since = None
            self._fps_base = max(self._fps_base, fps)

    # ---------------------------------------------------------------- exposure
    def lock_exposure(self, why=""):
        """Freeze the exposure mode for the match: the automatic exposure guard is switched off, so the shutter
        never changes (and the picture never steps) in the middle of play. [E] (an operator choice) still works."""
        if self.exposure_locked:
            return
        self.exposure_locked = True
        self._slow_since = None
        log(f"Camera exposure locked: {self.exposure_label}{' (' + why + ')' if why else ''} - "
            f"no automatic shutter changes until [E]")

    def set_exposure_mode(self, mode):
        """'auto' | 'sport' - switched live by the reader thread, no camera restart."""
        if mode not in EXPOSURE_MODES:
            raise ValueError(f"exposure mode must be one of {EXPOSURE_MODES}")
        self.exposure_mode = mode
        self.exposure_guarded = False                     # an operator choice always wins over the guard
        self._slow_since = None
        self._exp_dirty = True
        return mode

    def toggle_exposure(self):
        return self.set_exposure_mode("sport" if self.exposure_mode == "auto" else "auto")

    def open_driver_settings(self):
        """DirectShow property sheet of the camera (Power Line Frequency 50/60 Hz, white balance, ...)."""
        self._settings_req = True

    @property
    def exposure_label(self):
        return EXPOSURE_LABELS[self.exposure_mode]

    def _auto_exposure_values(self):
        """(manual, auto) values of CAP_PROP_AUTO_EXPOSURE for the active backend."""
        if self.active_api == getattr(cv2, "CAP_V4L2", -1):
            return 1.0, 3.0                               # V4L2_EXPOSURE_MANUAL / APERTURE_PRIORITY
        return 0.0, 1.0                                   # DirectShow / MSMF: 1 = auto, anything else = manual

    def _apply_exposure(self, cap):
        P = cv2
        manual, auto = self._auto_exposure_values()
        res = {}
        try:
            if self.exposure_mode == "sport":
                if self._exp_saved is None:
                    self._exp_saved = {"gain": cap.get(P.CAP_PROP_GAIN), "backlight": cap.get(P.CAP_PROP_BACKLIGHT),
                                       "exposure": cap.get(P.CAP_PROP_EXPOSURE)}
                res["auto_exposure_off"] = bool(cap.set(P.CAP_PROP_AUTO_EXPOSURE, manual))
                res["exposure"] = bool(cap.set(P.CAP_PROP_EXPOSURE, self.sport_exposure))
                res["backlight_off"] = bool(cap.set(P.CAP_PROP_BACKLIGHT, 0))
                self._gain_maxed = False
                self._last_luma_t = 0.0
            else:
                res["auto_exposure_on"] = bool(cap.set(P.CAP_PROP_AUTO_EXPOSURE, auto))
                sv = self._exp_saved or {}
                for k, prop in (("gain", P.CAP_PROP_GAIN), ("backlight", P.CAP_PROP_BACKLIGHT)):
                    if sv.get(k) not in (None, -1.0):
                        res[f"{k}_restored"] = bool(cap.set(prop, sv[k]))
                self._gamma_lut = None
        except cv2.error as exc:
            res["error"] = str(exc)
        self.exposure_info = {"mode": self.exposure_mode, "label": self.exposure_label, "applied": res,
                              "exposure": round(float(cap.get(P.CAP_PROP_EXPOSURE)), 2),
                              "gain": round(float(cap.get(P.CAP_PROP_GAIN)), 2), "software_gamma": False,
                              "guard": bool(self.exposure_guarded),
                              "focus": self.exposure_info.get("focus")}
        log(f"Camera exposure -> {self.exposure_label} ("
            + ", ".join(f"{k}={'ok' if v is True else ('unsupported' if v is False else v)}" for k, v in res.items()) + ")")

    def _auto_gain(self, cap, frame):
        """Sport shutter in a dark hall: step the hardware gain up; if the driver refuses, lift with a gamma LUT."""
        sm = frame[::16, ::16]
        luma = float(0.114 * sm[..., 0].mean() + 0.587 * sm[..., 1].mean() + 0.299 * sm[..., 2].mean())
        self.exposure_info["luma"] = round(luma, 1)
        if luma < DARK_LUMA:
            if not self._gain_maxed:
                g = cap.get(cv2.CAP_PROP_GAIN)
                ok = cap.set(cv2.CAP_PROP_GAIN, g + 16)
                g2 = cap.get(cv2.CAP_PROP_GAIN)
                if ok and g2 > g:
                    self.exposure_info["gain"] = round(float(g2), 2)
                    return
                self._gain_maxed = True
            if self._gamma_lut is None:
                self._gamma_lut = np.array([((i / 255.0) ** (1 / 1.6)) * 255 for i in range(256)], np.uint8)
                self.exposure_info["software_gamma"] = True
                log(f"Sport shutter: frame luminance {luma:.0f} < {DARK_LUMA} and no more hardware gain -> software gamma lift")
        elif luma > DARK_LUMA + 45 and self._gamma_lut is not None:
            self._gamma_lut = None
            self.exposure_info["software_gamma"] = False

    # ---------------------------------------------------------------- publish
    def _publish(self, frame):
        now = time.time()
        with self.lock:
            self.frame = frame
            self.ret = True
            self.frame_id += 1
            self.last_frame_time = now
            self.lock.notify_all()
        self._last_ok = now
        self._frames_conn += 1
        self._fps_n += 1
        if self._fps_t0 == 0.0:
            self._fps_n, self._fps_t0 = 0, now
        elif now - self._fps_t0 >= 1.0:
            self.measured_fps = self._fps_n / (now - self._fps_t0)
            self._fps_n, self._fps_t0 = 0, now
            self._guard_tick(now)
        if self.status != "live":
            if self.status == "reconnecting":
                if self._drop_t is not None:
                    self.last_outage_s = now - self._drop_t
                    self._drop_t = None
                    log(f"Live stream restored after {self.last_outage_s:.2f}s.")
                else:
                    log("Live stream restored.")
            self.status = "live"

    # ---------------------------------------------------------------- reader
    def _reader_loop(self, cap, gen):
        try:
            period = 1.0 / self.native_fps if (self.loopable and self.native_fps) else 0.0
            next_t = time.perf_counter() + period
            fails = 0
            fail_since = 0.0
            webcam = self.kind == "webcam"
            while self.running and self._gen == gen:
                if webcam:
                    # Driver property calls (exposure, focus, settings dialog) can block for hundreds of
                    # milliseconds on real USB cameras: flag them so the watchdog never mistakes one for a stall.
                    if self._exp_dirty or self._settings_req or (self.focus_lock and not self._focus_locked):
                        self._ctrl_since = time.time()
                        try:
                            if self._exp_dirty:
                                self._exp_dirty = False
                                self._apply_exposure(cap)
                            if self._settings_req:
                                self._settings_req = False
                                ok_dlg = bool(cap.set(cv2.CAP_PROP_SETTINGS, 1))
                                log("Camera driver settings dialog " + (
                                    "opened (set Power Line Frequency to 50 Hz here)" if ok_dlg
                                    else "is not supported by this backend"))
                            self._focus_tick(cap)
                        finally:
                            if time.time() - self._ctrl_since > 0.05:
                                self._last_ok = time.time()   # the time spent inside the driver is not a stall
                            self._ctrl_since = None
                ok, frame = cap.read()
                if self._gen != gen or not self.running:
                    break
                if ok and frame is not None and frame.size > 0:
                    fails = 0
                    if webcam and self.exposure_mode == "sport":
                        now = time.time()
                        if now - self._last_luma_t > 0.5:
                            self._last_luma_t = now
                            self._auto_gain(cap, frame)
                        if self._gamma_lut is not None:
                            frame = cv2.LUT(frame, self._gamma_lut)
                    self._publish(frame)
                    if period:
                        delay = next_t - time.perf_counter()
                        if delay > 0:
                            time.sleep(delay)
                            next_t += period
                        else:
                            next_t = time.perf_counter() + period   # fell behind: resync
                    continue

                fails += 1
                if fails == 1:
                    fail_since = time.time()
                if self.loopable:
                    # End of file / VOD -> loop seamlessly. Break out (=> reopen) if seeking fails.
                    if fails > 3 or not cap.set(cv2.CAP_PROP_POS_FRAMES, 0):
                        break
                    next_t = time.perf_counter()
                    continue
                if not cap.isOpened():
                    break
                if webcam and fails >= 3 and time.time() - fail_since >= WEBCAM_READ_FAIL_S:
                    break           # USB glitch / unplugged: re-initialise the handle now (a lone bad frame is skipped)
                time.sleep(0.005)   # stream hiccup: the watchdog decides when to reconnect
        except Exception as exc:
            log(f"Camera reader error: {exc!r}")
        finally:
            try:
                cap.release()
            except Exception:
                pass

    # ------------------------------------------------------------- supervisor
    def _update(self):
        webcam = self.kind == "webcam"
        # USB cameras come back within a fraction of a second after a glitch: retry fast and often.
        first_backoff, max_backoff, grow = (0.25, 1.0, 1.5) if webcam else (0.5, 3.0, 1.7)
        backoff, failed = first_backoff, 0
        while self.running:
            gen = self._gen
            try:
                cap, first = self._connect()
            except Exception as exc:
                log(f"Camera connect error: {exc!r}")
                cap, first = None, None
            if not self.running:
                if cap is not None:
                    cap.release()
                break
            if cap is None:
                if self.status == "live":
                    self.status = "reconnecting"
                elif self.status == "connecting" and self.frame_id > 0:
                    self.status = "reconnecting"
                failed += 1
                if webcam and failed % 3 == 2:
                    try:
                        self._relocate_webcam()
                    except Exception:
                        pass
                self._sleep(backoff)
                backoff = min(max_backoff, backoff * grow)
                continue

            backoff, failed = first_backoff, 0
            if first is not None:
                self._publish(first)
            self._last_ok = time.time()
            reader = threading.Thread(target=self._reader_loop, args=(cap, gen),
                                      name=f"PadelIQReader-{gen}", daemon=True)
            reader.start()

            # Watchdog
            poll = 0.04 if webcam else 0.1
            stalled = False
            while self.running and reader.is_alive():
                time.sleep(poll)
                if self.kind == "file":
                    continue
                now = time.time()
                ctrl = self._ctrl_since
                if ctrl is not None and now - ctrl < CTRL_GRACE_S:
                    continue                                 # the reader is inside a driver property call
                # a camera that legitimately runs slow (dim hall, long exposure) is not stalled between frames
                limit = self.stall_timeout if self.measured_fps <= 0 else max(self.stall_timeout,
                                                                             3.0 / self.measured_fps)
                if webcam and self._frames_conn < CONNECT_GRACE_FRAMES and now - self._connected_at < CONNECT_GRACE_S:
                    limit = max(limit, STALL_TIMEOUT_S)      # a freshly opened camera may take a moment to stream
                if now - self._last_ok > limit:
                    stalled = True
                    break

            self._gen += 1   # invalidate the current reader (it releases its own cap)
            if not self.running:
                break
            if self.kind != "file":
                now = time.time()
                self.status = "reconnecting"
                self.reconnect_count += 1
                if self.frame_id > 0:
                    self.outages += 1
                    self._drop_t = self._last_ok
                    self.last_reinit_delay_s = now - self._last_ok
                log(f"{'No frames' if stalled else 'Camera read failed'} for {now - self._last_ok:.2f}s -> "
                    f"re-initialising {self.spec.label} in the background (HUD, score and calibration stay live) ...")
            reader.join(timeout=0.05 if webcam else 0.2)

    @property
    def loopable(self):
        """Recorded media (local file or YouTube VOD): paced at native FPS and looped."""
        return self.kind == "file" or (self.kind == "youtube" and not self.spec.is_live)

    def _sleep(self, seconds):
        end = time.time() + seconds
        while self.running and time.time() < end:
            time.sleep(0.05)

    # ------------------------------------------------------------- public API
    def read(self):
        with self.lock:
            if self.frame is None:
                return False, None
            return self.ret, self.frame.copy()

    def read_latest(self):
        """(frame, frame_id, capture_timestamp) or (None, 0, 0.0). Frame is a private copy."""
        with self.lock:
            if self.frame is None:
                return None, 0, 0.0
            return self.frame.copy(), self.frame_id, self.last_frame_time

    def wait_latest(self, last_id, timeout=0.05):
        """Block until a frame newer than last_id is published (or timeout), then return the newest one.
        Consumers never see a queue: if they were slow, intermediate frames are simply skipped."""
        return wait_latest_frame(self, last_id, timeout)

    def read_with_id(self):
        with self.lock:
            if self.frame is None:
                return False, None, 0
            return True, self.frame.copy(), self.frame_id

    @property
    def seconds_since_frame(self):
        return float("inf") if self.last_frame_time == 0 else time.time() - self.last_frame_time

    @property
    def is_degraded(self):
        return self.status != "live" or self.seconds_since_frame > self.stall_timeout

    def release(self):
        self.running = False
        self._gen += 1
        self.thread.join(timeout=2.0)


def wait_latest_frame(cam, last_id, timeout=0.05):
    """Shared by every camera type exposing `lock` (threading.Condition), `frame`, `frame_id`, `last_frame_time`."""
    with cam.lock:
        if cam.frame is None or cam.frame_id == last_id:
            cam.lock.wait(timeout)
        if cam.frame is None:
            return None, 0, 0.0
        return cam.frame.copy(), cam.frame_id, cam.last_frame_time


def cam_wait_latest(cam, last_id, timeout=0.05):
    fn = getattr(cam, "wait_latest", None)
    if fn is not None:
        return fn(last_id, timeout)
    frame, fid, ts = cam.read_latest()
    if frame is None or fid == last_id:
        time.sleep(min(timeout, 0.004))
        frame, fid, ts = cam.read_latest()
    return frame, fid, ts


# =====================================================================
# 4. Court calibration (True AI floor segmentation & 2-VP homography)
# =====================================================================
_SHARED_COURT_AI = None
_SHARED_COURT_AI_LOCK = threading.Lock()


def get_court_ai(pose_detector=None):
    global _SHARED_COURT_AI
    with _SHARED_COURT_AI_LOCK:
        if _SHARED_COURT_AI is None:
            _SHARED_COURT_AI = CG.CourtGeometryAI(pose_detector=pose_detector, app_dir=APP_DIR)
        elif pose_detector is not None and _SHARED_COURT_AI.pose is not pose_detector:
            _SHARED_COURT_AI.pose = pose_detector
        return _SHARED_COURT_AI


def calibration_files_for(kind):
    """(save_path, [load candidates]) — the simulated video and live cameras keep separate calibrations."""
    if kind == "file":
        return SIM_CALIBRATION_FILE, [SIM_CALIBRATION_FILE]   # court_calibration.json belonged to the old annotated clip
    if kind == "mobile":
        return MOBILE_CALIBRATION_FILE, [MOBILE_CALIBRATION_FILE]
    return LIVE_CALIBRATION_FILE, [LIVE_CALIBRATION_FILE]


def load_calibration(path, frame_shape, source_label=None):
    """source_label: when given, the file is only used if it was saved for that exact source."""
    h, w = frame_shape[:2]
    if not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            if source_label is not None and data.get("source_label") != source_label:
                return None
            pts = np.array(data.get("corners", []), dtype=np.float32)
            size = data.get("frame_size")
            if pts.shape == (4, 2) and size and size[0] > 0 and size[1] > 0:
                pts[:, 0] *= w / float(size[0])
                pts[:, 1] *= h / float(size[1])
        else:
            pts = np.array(data, dtype=np.float32)
        return pts if corners_plausible(pts, frame_shape) else None
    except Exception as exc:
        log(f"Ignoring unreadable calibration {os.path.basename(path)}: {exc}")
        return None


def corners_plausible(pts, frame_shape):
    """
    Full-court corners may lie far outside the image (e.g. a camera behind the near
    baseline only sees the far half), but at least 2 must be near the frame and the
    homography must be valid.
    """
    h, w = frame_shape[:2]
    pts = np.asarray(pts, dtype=np.float32)
    if pts.shape != (4, 2) or not np.all(np.isfinite(pts)):
        return False
    if np.abs(pts).max() > 60.0 * max(w, h):
        return False
    inside = ((pts[:, 0] >= -0.15 * w) & (pts[:, 0] <= 1.15 * w) &
              (pts[:, 1] >= -0.15 * h) & (pts[:, 1] <= 1.15 * h)).sum()
    return inside >= 2 and compute_homography(pts) is not None


# Calibration references: which 4 court points the user clicks (TL, TR, BR, BL in court metres).
CALIBRATION_REFERENCES = {
    "full": [(0, 0), (COURT_WIDTH_M, 0), (COURT_WIDTH_M, COURT_LENGTH_M), (0, COURT_LENGTH_M)],
    "far_half": [(0, 0), (COURT_WIDTH_M, 0), (COURT_WIDTH_M, NET_Y_M), (0, NET_Y_M)],
    "near_half": [(0, NET_Y_M), (COURT_WIDTH_M, NET_Y_M), (COURT_WIDTH_M, COURT_LENGTH_M), (0, COURT_LENGTH_M)],
}
CALIBRATION_REFERENCE_LABELS = {
    "full": "full court: far-L, far-R, near-R, near-L corners",
    "far_half": "far half: far-L, far-R corners, then net-R, net-L (floor at net)",
    "near_half": "near half: net-L, net-R (floor at net), then near-R, near-L corners",
}


def corners_from_reference(img_pts, reference="full"):
    """Convert 4 clicked image points for a calibration reference into full-court image corners."""
    ref = CALIBRATION_REFERENCES.get(reference)
    if ref is None:
        return None
    try:
        img = np.asarray(img_pts, dtype=np.float32).reshape(4, 2)
        if abs(cv2.contourArea(img)) < 100.0 or not cv2.isContourConvex(img.reshape(-1, 1, 2)):
            return None
        H_c2i = cv2.getPerspectiveTransform(np.array(ref, dtype=np.float32), img)
        full = np.array([CALIBRATION_REFERENCES["full"]], dtype=np.float32)
        corners = cv2.perspectiveTransform(full, H_c2i)[0]
        return corners.astype(np.float32) if compute_homography(corners) is not None else None
    except Exception:
        return None


def save_calibration(path, corners, frame_shape, extra=None):
    h, w = frame_shape[:2]
    try:
        data = {"frame_size": [int(w), int(h)],
                "corners": [[float(x), float(y)] for x, y in corners]}
        if extra:
            data.update(extra)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, path)          # atomic: never leaves a half-written calibration
        log(f"Calibration saved -> {os.path.basename(path)}")
    except Exception as exc:
        log(f"WARNING: could not save calibration: {exc}")


COURT_DST_PTS = np.array([[0, 0], [COURT_WIDTH_M, 0], [COURT_WIDTH_M, COURT_LENGTH_M], [0, COURT_LENGTH_M]],
                         dtype=np.float32)


def compute_homography(corners):
    return CG.compute_homography(corners)


# ---------------------------------------------------------------------------
# Automatic court calibration from padel line geometry
# ---------------------------------------------------------------------------
def _cluster_horizontal(lines, tol=10):
    """Group near-horizontal segments by height -> [[total_len, y_mean, [segments]]]."""
    clusters = []
    for x1, y1, x2, y2 in sorted(lines, key=lambda l: (l[1] + l[3]) / 2):
        ym = (y1 + y2) / 2.0
        length = float(np.hypot(x2 - x1, y2 - y1))
        for c in clusters:
            if abs(c[1] - ym) <= tol:
                c[2].append((x1, y1, x2, y2))
                c[0] += length
                c[1] = float(np.mean([(a[1] + a[3]) / 2 for a in c[2]]))
                break
        else:
            clusters.append([length, ym, [(x1, y1, x2, y2)]])
    return clusters


def _fit_line(segments):
    """Least-squares y = m*x + b through segment endpoints."""
    xs = np.array([v for sg in segments for v in (sg[0], sg[2])], dtype=np.float64)
    ys = np.array([v for sg in segments for v in (sg[1], sg[3])], dtype=np.float64)
    if np.ptp(xs) < 1:
        return 0.0, float(ys.mean())
    m, b = np.polyfit(xs, ys, 1)
    return float(m), float(b)


def _intersect(l1, l2):
    (m1, b1), (m2, b2) = l1, l2
    if abs(m1 - m2) < 1e-9:
        return None
    x = (b2 - b1) / (m1 - m2)
    return float(x), float(m1 * x + b1)


def auto_calibrate_court(frames):
    """
    Detect the court from padel line geometry (works even when the near corners are off-screen):
      * near service line (white, 6.95 m from the net)  -> court Y = 16.95
      * net floor line (bottom edge of the net mesh)     -> court Y = 10
      * side-wall/floor boundaries in the far half       -> court X = 0 and X = 10
    Their 4 intersections define the homography; all 4 full-court corners are then projected.
    Returns (corners, info) or (None, reason).
    """
    try:
        frames = [f for f in frames if f is not None and getattr(f, "size", 0) > 0]
        if not frames:
            return None, "no frames"
        h, w = frames[0].shape[:2]
        frames = [f for f in frames if f.shape[:2] == (h, w)][:40]
        # Temporal median removes players, ball and compression noise.
        bg = np.median(np.stack(frames), axis=0).astype(np.uint8) if len(frames) > 2 else frames[0]
        hsv = cv2.cvtColor(bg, cv2.COLOR_BGR2HSV)
        S, V = hsv[:, :, 1], hsv[:, :, 2]

        # 1) white line segments
        white = ((V > 175) & (S < 60)).astype(np.uint8) * 255
        segs = cv2.HoughLinesP(white, 1, np.pi / 360, 80, minLineLength=int(0.09 * w), maxLineGap=12)
        segs = [] if segs is None else [tuple(int(v) for v in l) for l in segs.reshape(-1, 4)]
        horiz = [l for l in segs if abs(l[3] - l[1]) <= 0.07 * max(1, abs(l[2] - l[0]))]
        vert = [l for l in segs if abs(l[2] - l[0]) <= 0.12 * max(1, abs(l[3] - l[1]))]
        clusters = _cluster_horizontal(horiz)

        low = [c for c in clusters if c[1] > 0.55 * h and c[0] > 0.25 * w]
        if not low:
            return None, "near service line not found"
        service = max(low, key=lambda c: c[0])
        service_line = _fit_line(service[2])

        mid = [c for c in clusters if 0.25 * h < c[1] < service[1] - 0.12 * h and c[0] > 0.3 * w]
        if not mid:
            return None, "net band not found"
        band_y = max(mid, key=lambda c: c[0])[1]

        centre = [l for l in vert if 0.25 * w < (l[0] + l[2]) / 2 < 0.75 * w and max(l[1], l[3]) > band_y]
        x_c = float(np.median([(l[0] + l[2]) / 2 for l in centre])) if centre else w / 2.0
        centre_fit = None
        if centre:
            near = [l for l in centre if abs((l[0] + l[2]) / 2 - x_c) < 0.02 * w]
            ys_ = np.array([v for l in near for v in (l[1], l[3])], dtype=np.float64)
            xs_ = np.array([v for l in near for v in (l[0], l[2])], dtype=np.float64)
            if len(ys_) >= 2 and np.ptp(ys_) > 0.1 * h:
                centre_fit = tuple(float(v) for v in np.polyfit(ys_, xs_, 1))   # x = a*y + c

        # 2) net floor = strongest dark->bright step below the band (net mesh -> clean floor)
        y0, y1 = int(band_y + 8), int(min(h - 2, service[1] - 0.05 * h))
        cols = slice(int(0.2 * w), int(0.8 * w))
        prof = np.array([np.median(V[y, cols]) for y in range(y0, y1)], dtype=np.float64)
        if len(prof) < 12:
            return None, "net floor search window too small"
        prof = np.convolve(prof, np.ones(3) / 3, mode="same")
        step = prof[3:] - prof[:-3]
        y_net = float(y0 + int(np.argmax(step[2:-2])) + 4)
        net_line = (0.0, y_net)

        # 3) side-wall / floor boundaries between the band and the net floor (far half).
        #    Collect candidates per side, then pick the PAIR that is geometrically consistent:
        #    vanishing point on the centre line, mirror-symmetric slopes, long segments.
        ra, rb = int(band_y + 4), int(y_net - 2)
        if rb - ra < 10:
            return None, "side-wall search window too small"
        cands = {"left": [], "right": []}
        for chan in (S, V):
            edges = cv2.Canny(cv2.GaussianBlur(chan, (5, 5), 0), 15, 45)
            for side, sign in (("left", -1), ("right", 1)):
                xa, xb = (0, int(x_c - 0.12 * w)) if side == "left" else (int(x_c + 0.12 * w), w)
                if xb - xa < 20:
                    continue
                roi = np.zeros_like(edges)
                roi[ra:rb, xa:xb] = edges[ra:rb, xa:xb]
                lines = cv2.HoughLinesP(roi, 1, np.pi / 720, 25, minLineLength=int(0.035 * w), maxLineGap=10)
                for x1_, y1_, x2_, y2_ in ([] if lines is None else lines.reshape(-1, 4)):
                    if x2_ == x1_:
                        continue
                    slope = (y2_ - y1_) / float(x2_ - x1_)
                    if not (0.15 < abs(slope) < 1.5) or np.sign(slope) != sign:
                        continue
                    line = _fit_line([(int(x1_), int(y1_), int(x2_), int(y2_))])
                    x_at_net = (y_net - line[1]) / line[0]
                    if not (-0.05 * w <= x_at_net <= 1.05 * w):     # wall must meet the net inside the image
                        continue
                    cands[side].append((float(np.hypot(x2_ - x1_, y2_ - y1_)), line))
        if not cands["left"] or not cands["right"]:
            return None, "side-wall lines not found"
        best = None
        for side in cands:
            cands[side] = sorted(cands[side], key=lambda c: -c[0])[:25]
        for len_l, line_l in cands["left"]:
            for len_r, line_r in cands["right"]:
                vp_ = _intersect(line_l, line_r)
                if vp_ is None or vp_[1] > band_y:
                    continue
                vp_err = abs(vp_[0] - x_c) / w
                sym_err = abs(abs(line_l[0]) - abs(line_r[0])) / max(abs(line_l[0]), abs(line_r[0]))
                score = (len_l + len_r) / w - 8.0 * vp_err - 2.0 * sym_err
                if best is None or score > best[0]:
                    best = (score, line_l, line_r, vp_err, sym_err)
        if best is None:
            return None, "no consistent side-wall pair"
        walls = {"left": best[1], "right": best[2]}

        vp = _intersect(walls["left"], walls["right"])
        if vp is None or abs(vp[0] - x_c) > 0.05 * w or best[4] > 0.35:
            return None, f"side walls inconsistent (vanishing point {vp}, centre line x={x_c:.0f})"

        pts = [_intersect(walls["left"], net_line), _intersect(walls["right"], net_line),
               _intersect(walls["right"], service_line), _intersect(walls["left"], service_line)]
        if any(p is None for p in pts):
            return None, "degenerate line intersections"
        court_ref = [(0, NET_Y_M), (COURT_WIDTH_M, NET_Y_M),
                     (COURT_WIDTH_M, SERVICE_LINE_FAR_M), (0, SERVICE_LINE_FAR_M)]
        img_ref = list(pts)
        if centre_fit is not None:
            # Centre service line adds 2 more correspondences -> least squares absorbs camera roll.
            a_, c_ = centre_fit
            m_s, b_s = service_line
            y_cs = (m_s * c_ + b_s) / (1.0 - m_s * a_) if abs(1.0 - m_s * a_) > 1e-9 else None
            if y_cs is not None:
                court_ref += [(COURT_WIDTH_M / 2, NET_Y_M), (COURT_WIDTH_M / 2, SERVICE_LINE_FAR_M)]
                img_ref += [(a_ * y_net + c_, y_net), (a_ * y_cs + c_, y_cs)]
        H_c2i, _ = cv2.findHomography(np.array(court_ref, dtype=np.float32), np.array(img_ref, dtype=np.float32), 0)
        if H_c2i is None:
            return None, "homography solve failed"
        reproj = cv2.perspectiveTransform(np.array([court_ref], dtype=np.float32), H_c2i)[0]
        reproj_err = float(np.max(np.linalg.norm(reproj - np.array(img_ref, dtype=np.float32), axis=1)))
        corners = cv2.perspectiveTransform(np.array([CALIBRATION_REFERENCES["full"]], dtype=np.float32), H_c2i)[0]
        if not corners_plausible(corners, bg.shape):
            return None, "computed corners implausible"
        info = {"method": "auto_court_lines",
                "service_line_y": round(float(np.mean([sg[1] for sg in service[2]])), 1),
                "net_band_y": round(float(band_y), 1), "net_floor_y": round(y_net, 1),
                "centre_line_x": round(x_c, 1), "vanishing_point": [round(vp[0], 1), round(vp[1], 1)],
                "reference": "net floor + near service line x side walls + centre line",
                "correspondences": len(img_ref), "max_reprojection_error_px": round(reproj_err, 2),
                "reference_image_points": [[round(p[0], 1), round(p[1], 1)] for p in pts],
                "frames_used": len(frames)}
        return corners.astype(np.float32), info
    except Exception as exc:
        return None, f"auto-calibration error: {exc!r}"


def draw_calibration_preview(frame, corners):
    """Project the real padel lines through a calibration so it can be checked visually."""
    out = frame.copy()
    H = compute_homography(corners)
    if H is None:
        return out
    Hi = CG.invert_homography_c2i(H)
    if Hi is None:
        return out

    def seg(a, b, color, th=2):
        pts = CG.sample_clipped_segment(Hi, a, b, out.shape)
        if pts is not None:
            cv2.polylines(out, [pts.astype(np.int32)], False, color, th, cv2.LINE_AA)

    W, L = COURT_WIDTH_M, COURT_LENGTH_M
    for a, b in (((0, 0), (W, 0)), ((W, 0), (W, L)), ((W, L), (0, L)), ((0, L), (0, 0))):
        seg(a, b, (0, 255, 0), 3)
    seg((0, NET_Y_M), (W, NET_Y_M), (255, 255, 255), 3)
    for y in (SERVICE_LINE_NEAR_M, SERVICE_LINE_FAR_M):
        seg((0, y), (W, y), (0, 255, 255), 2)
    seg((W / 2, SERVICE_LINE_NEAR_M), (W / 2, SERVICE_LINE_FAR_M), (255, 0, 255), 2)
    return out


def collect_calibration_frames(spec, count=18, max_seconds=1.6, start_frame=0):
    """Collect 15-20 contiguous/near-contiguous frames from the active scene (~1.0-1.6s),
    stopping early if a scene cut occurs so multi-angle compilations never mix two courts."""
    frames = []
    cut_det = CG.SceneCutDetector(confirm_frames=1)
    if spec.kind == "file":
        cap = cv2.VideoCapture(spec.source)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        span = min(max(count, int(round(fps * 1.6))), max(1, n - int(start_frame) - 1)) if n > 0 else count * 2
        idxs = np.linspace(int(start_frame), int(start_frame) + span, count).astype(int) if n > 0 else range(count)
        for idx in idxs:
            if n > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, f = cap.read()
            if ok and f is not None:
                triggered, _ = cut_det.update(f)
                if triggered and len(frames) >= 6:
                    break
                frames.append(f)
        cap.release()
        return frames
    cam = ThreadedLiveCamera(spec)
    try:
        end, last = time.time() + max_seconds + 6.0, -1
        t_started = None
        while time.time() < end and len(frames) < count:
            f, fid, _ = cam.read_latest()
            if f is not None and fid != last:
                if t_started is None:
                    t_started = time.time()
                last = fid
                triggered, _ = cut_det.update(f)
                if triggered and len(frames) >= 6:
                    break
                frames.append(f)
                if time.time() - t_started >= max_seconds and len(frames) >= 10:
                    break
                time.sleep(max_seconds / max(1, count))
            else:
                time.sleep(0.015)
    finally:
        cam.release()
    return frames


def interactive_live_calibration(current_frame):
    """Click 4 floor reference points. [H] cycles full court / far half / near half. [C] confirm, [R] reset, [Esc] cancel."""
    clicked = []
    win_name = "LIVE CALIBRATION: Click 4 Floor Corners (TL, TR, BR, BL) -> Press 'C' to Save"
    h, w = current_frame.shape[:2]
    s = hud_scale(current_frame)

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicked) < 4:
            clicked.append([float(np.clip(x, 0, w - 1)), float(np.clip(y, 0, h - 1))])

    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win_name, on_mouse)
    labels = ["1: Top-Left", "2: Top-Right", "3: Bottom-Right", "4: Bottom-Left"]
    result = None
    shown_once = False
    ref_modes = ["full", "far_half", "near_half"]
    ref_idx = 0

    while True:
        disp = current_frame.copy()
        msg = ("Select Corner: " + labels[len(clicked)]) if len(clicked) < 4 else "Press 'C' to Confirm or 'R' to Reset"
        draw_glass_box(disp, 10 * s, 10 * s, min(w - 10, 10 * s + 700 * s), 10 * s + 74 * s, alpha=0.75)
        put_text(disp, msg, (22 * s, 42 * s), 0.75 * s, (0, 255, 255), 2, s)
        put_text(disp, fit_text(f"[H] {CALIBRATION_REFERENCE_LABELS[ref_modes[ref_idx]]}  [Esc] cancel",
                                0.45 * s, 1, 680 * s), (22 * s, 70 * s), 0.45 * s, (200, 200, 200), 1, s)

        for i, pt in enumerate(clicked):
            px, py = int(pt[0]), int(pt[1])
            cv2.circle(disp, (px, py), max(4, int(7 * s)), (0, 255, 0), -1, cv2.LINE_AA)
            put_text(disp, labels[i], (px + 10 * s, py - 10 * s), 0.55 * s, (0, 255, 0), 2, s)
            if i > 0:
                cv2.line(disp, (int(clicked[i - 1][0]), int(clicked[i - 1][1])), (px, py), (0, 255, 255), 2, cv2.LINE_AA)
        if len(clicked) == 4:
            cv2.line(disp, (int(clicked[3][0]), int(clicked[3][1])), (int(clicked[0][0]), int(clicked[0][1])),
                     (0, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow(win_name, disp)
        k = cv2.waitKey(20) & 0xFF
        if shown_once and cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
            break   # user closed the window
        shown_once = True
        if k in (ord('r'), ord('R')):
            clicked.clear()
        elif k in (ord('h'), ord('H')):
            ref_idx = (ref_idx + 1) % len(ref_modes)
            clicked.clear()
        elif k in (ord('c'), ord('C')) and len(clicked) == 4:
            pts = corners_from_reference(clicked, ref_modes[ref_idx])
            if pts is None:
                log("Those 4 points do not form a valid court (must be convex, in TL,TR,BR,BL order). Try again.")
                clicked.clear()
                continue
            result = pts
            break
        elif k == 27:
            break

    try:
        cv2.destroyWindow(win_name)
    except cv2.error:
        pass
    return result



# =====================================================================
# 4b. Auto-calibration review (fast 15-30 frame convergence -> 3s lock / 6-handle drag)
# =====================================================================
REVIEW_AUTO_CONFIRM_S = 3.0


def run_court_autocalibration(frames, fast_single=False):
    """True Multi-Angle AI Court Geometry & Keypoint Homography Engine (`CourtGeometryAI`).
    Works on straight-on, low-baseline, elevated, and 30-45 deg oblique/diagonal angles."""
    frames = [f for f in frames if f is not None and getattr(f, "size", 0) > 0]
    if not frames:
        return None, "no frames"
    ai = get_court_ai()
    return ai.calibrate(frames, fast_single=fast_single)


def court_handles(H_i2c, frame_shape):
    """6 named high-visibility draggable handles: `TL, TR, BR, BL, NET-L, NET-R`."""
    court_pts, img_pts, _ = CG.build_six_handles(H_i2c, frame_shape)
    return court_pts, img_pts


def aspect_changed(old_shape, new_shape, tol=0.08):
    """True when width/height ratio changed by more than tol (portrait <-> landscape, 4:3 <-> 16:9 lens)."""
    try:
        a0 = old_shape[1] / float(old_shape[0])
        a1 = new_shape[1] / float(new_shape[0])
        return abs(a1 / a0 - 1.0) > tol
    except (ZeroDivisionError, IndexError, TypeError):
        return False


class CalibrationReview:
    """idle -> detecting (<= 1.5s) -> review --(Enter/Y or 3 s idle)--> confirmed
                                             \\--(C/M)--> manual (drag 6 handles TL,TR,BR,BL,NET-L,NET-R | [N] click 4) --(Enter/C)--> confirmed
       [A] re-scans from any state."""

    def __init__(self, auto_confirm_s=REVIEW_AUTO_CONFIRM_S):
        self.auto_confirm_s = auto_confirm_s
        self.state = "idle"
        self.corners = None
        self.info = {}
        self.error = ""
        self.review_since = 0.0
        self.touched = False
        self.version = 0                    # bumps whenever self.corners changes
        self.generation = 0
        self.frame_shape = None
        self.manual_mode = "drag"           # drag | click
        self.handles_court = None
        self.handles_img = None
        self.handle_labels = list(CG.HANDLE_LABELS)
        self.drag_idx = None
        self.clicked = []
        self.ref_idx = 0
        self.confirmed_by = None
        self.lock = threading.RLock()

    # ---------------------------------------------------------------- detection
    def start(self, frames_fn, frame_shape=None, seed_frame=None):
        with self.lock:
            self.generation += 1
            gen = self.generation
            self.state, self.error, self.touched = "detecting", "", False
            self.confirmed_by = None
            if frame_shape is not None:
                self.frame_shape = tuple(frame_shape[:2])

        def work():
            t0 = time.time()
            if seed_frame is not None:
                try:
                    c_seed, info_seed = run_court_autocalibration([seed_frame], fast_single=True)
                    with self.lock:
                        if gen == self.generation and c_seed is not None and self.corners is None:
                            self.frame_shape = tuple(seed_frame.shape[:2])
                            self._set_corners(c_seed)
                            self.info = dict(info_seed, provisional=True)
                except Exception:
                    pass

            try:
                frames = frames_fn() if callable(frames_fn) else frames_fn
                corners, info = run_court_autocalibration(frames, fast_single=False)
                shape = frames[0].shape[:2] if frames else None
            except Exception as exc:
                corners, info, shape = None, f"auto-calibration error: {exc!r}", None
            with self.lock:
                if gen != self.generation:
                    return                              # superseded by a newer source / scene cut / re-run
                if corners is None:
                    self.state, self.error = "failed", str(info)
                    self.corners = None
                    log(f"Auto-calibration waiting for visible court ({info}) - press [C] to calibrate or [A] to re-scan")
                    return
                if shape is not None:
                    self.frame_shape = tuple(shape)
                info = dict(info)
                info["detection_s"] = round(time.time() - t0, 2)
                self._set_corners(corners)
                self.info = info
                self.state, self.review_since = "review", time.time()
                log(f"COURT LOCKED (Confidence: {info.get('confidence_pct')}% | Angle: {info.get('angle', 'Baseline')}) "
                    f"in {info['detection_s']}s - [ENTER] Confirm | [C] Drag Corners | [A] Re-Scan")

        threading.Thread(target=work, name="PadelIQ-autocalib", daemon=True).start()

    def reset(self):
        """Back to idle (cancels a running detection) - e.g. the phone was rotated to a new aspect ratio."""
        with self.lock:
            self.generation += 1
            self.state, self.corners, self.info, self.error = "idle", None, {}, ""
            self.handles_img = self.handles_court = None
            self.touched, self.drag_idx, self.confirmed_by = False, None, None
            self.version += 1

    def restore(self, corners, info, frame_shape):
        """Re-instate a previously confirmed calibration (F12 source swap back to this camera)."""
        with self.lock:
            self.generation += 1
            self.frame_shape = frame_shape
            self._set_corners(corners)
            self.info = dict(info or {})
            self.state, self.error = "confirmed", ""
            self.touched, self.drag_idx = False, None
            self.confirmed_by = self.info.get("confirmed_by", "restored")

    def _set_corners(self, corners):
        self.corners = np.asarray(corners, dtype=np.float32)
        self.version += 1
        H = compute_homography(self.corners)
        if H is not None and self.frame_shape is not None:
            self.handles_court, self.handles_img, self.handle_labels = CG.build_six_handles(H, self.frame_shape)

    # ----------------------------------------------------------------- decisions
    def tick(self, now=None):
        """Auto-confirm after auto_confirm_s (3s) without user interaction. -> True when it just confirmed."""
        now = time.time() if now is None else now
        with self.lock:
            if self.state == "review" and not self.touched and now - self.review_since >= self.auto_confirm_s:
                return self.confirm("auto (no input for %.0f s)" % self.auto_confirm_s)
        return False

    def confirm(self, by="user"):
        with self.lock:
            if self.corners is None or self.state not in ("review", "manual"):
                return False
            if self.state == "manual":
                self.info = dict(self.info, method="manual_adjusted",
                                 base_method=self.info.get("base_method", self.info.get("method")))
            self.state, self.confirmed_by = "confirmed", by
            self.info = dict(self.info, confirmed_by=by, confirmed_at=datetime.now().isoformat(timespec="seconds"))
            log(f"Court calibration confirmed ({by}).")
            return True

    def seconds_left(self, now=None):
        now = time.time() if now is None else now
        return max(0.0, self.auto_confirm_s - (now - self.review_since)) if self.state == "review" else None

    def enter_manual(self, fallback_corners=None, frame_shape=None):
        with self.lock:
            if frame_shape is not None:
                self.frame_shape = tuple(frame_shape[:2])
            self.generation += 1                      # cancels a running detection
            if self.corners is None and fallback_corners is not None:
                self._set_corners(fallback_corners)
            elif self.corners is not None:
                self._set_corners(self.corners)
            self.touched = True
            self.state = "manual"
            self.manual_mode = "drag" if self.handles_img is not None else "click"
            self.clicked = []
            if "base_method" not in self.info:
                self.info = dict(self.info, base_method=self.info.get("method"))

    def toggle_click_mode(self):
        with self.lock:
            if self.state == "manual":
                self.manual_mode = "click" if self.manual_mode == "drag" or self.handles_img is None else "drag"
                self.clicked = []

    def cycle_reference(self):
        with self.lock:
            self.ref_idx = (self.ref_idx + 1) % len(CALIBRATION_REFERENCES)
            self.clicked = []

    @property
    def reference(self):
        return list(CALIBRATION_REFERENCES)[self.ref_idx]

    def set_from_handles(self, court_pts, img_pts, dragged_idx=None):
        """Homography from 4-6 court<->image handle pairs (`TL, TR, BR, BL, NET-L, NET-R`)."""
        corners, court_clean, img_clean = CG.homography_from_handles(
            court_pts, img_pts, dragged_idx=dragged_idx, frame_shape=self.frame_shape
        )
        with self.lock:
            self.corners = corners
            self.version += 1
            self.handles_court, self.handles_img = court_clean, img_clean
            if len(court_clean) == len(CG.HANDLE_LABELS):
                self.handle_labels = list(CG.HANDLE_LABELS)
            else:
                self.handle_labels = [f"P{i+1}" for i in range(len(court_clean))]
            self.touched = True
            if self.state != "manual":
                self.state = "manual"
        return self.corners

    def set_manual_corners(self, corners, info=None):
        with self.lock:
            self.generation += 1
            self._set_corners(corners)
            self.info = dict(info or {}, method=(info or {}).get("method", "manual"))
            self.touched = True
            self.state = "manual"

    # ------------------------------------------------------------------- mouse
    def on_mouse(self, event, x, y):
        with self.lock:
            if self.state != "manual":
                return
            if self.manual_mode == "drag" and self.handles_img is not None:
                if event == cv2.EVENT_LBUTTONDOWN:
                    d = np.linalg.norm(self.handles_img - np.array([x, y], np.float32), axis=1)
                    k = int(np.argmin(d))
                    self.drag_idx = k if d[k] < 44 else None
                elif event == cv2.EVENT_MOUSEMOVE and self.drag_idx is not None:
                    img = self.handles_img.copy()
                    img[self.drag_idx] = (x, y)
                    try:
                        self.set_from_handles(self.handles_court, img, dragged_idx=self.drag_idx)
                    except ValueError:
                        pass
                elif event == cv2.EVENT_LBUTTONUP:
                    self.drag_idx = None
            elif self.manual_mode == "click" and event == cv2.EVENT_LBUTTONDOWN and len(self.clicked) < 4:
                self.clicked.append([float(x), float(y)])
                if len(self.clicked) == 4:
                    pts = corners_from_reference(self.clicked, self.reference)
                    if pts is None:
                        log("Those 4 points are not a valid court (convex, TL,TR,BR,BL order) - click again.")
                    else:
                        self._set_corners(pts)
                        self.info = dict(self.info, method="manual_clicked", reference=self.reference)
                        self.manual_mode = "drag" if self.handles_img is not None else "click"
                    self.clicked = []

    def banner_text(self):
        with self.lock:
            if self.state == "detecting":
                return "AI COURT RECOGNITION - scanning floor surface & vanishing lines ..."
            if self.state in ("review", "confirmed"):
                conf = self.info.get("confidence_pct")
                cs = f"{conf:.0f}%" if conf is not None else "n/a"
                ang = self.info.get("angle") or "Baseline"
                return f"COURT LOCKED (Confidence: {cs} | Angle: {ang}) — [ENTER] Confirm | [C] Drag Corners | [A] Re-Scan"
            if self.state == "manual":
                return "MANUAL FINE-TUNING — Drag TL/TR/BR/BL/NET-L/NET-R or [N] 4 Fresh Corners | [ENTER/C] Lock"
            return "Waiting for visible court floor — [A] Re-Scan | [C] Manual Corners"

    def status(self):
        with self.lock:
            return {"state": self.state, "confidence_pct": self.info.get("confidence_pct"),
                    "angle": self.info.get("angle") or "Baseline",
                    "method": self.info.get("method"), "error": self.error,
                    "banner": self.banner_text(),
                    "auto_confirm_in_s": None if self.seconds_left() is None or self.touched else round(self.seconds_left(), 1),
                    "manual_mode": self.manual_mode if self.state == "manual" else None,
                    "reference": self.reference, "confirmed_by": self.confirmed_by,
                    "handles": None if self.handles_img is None else {
                        "labels": list(self.handle_labels),
                        "court_m": np.round(self.handles_court, 3).tolist(),
                        "image_px": np.round(self.handles_img, 1).tolist()}}


# =====================================================================
# 5. Real-time tracking & analytics
# =====================================================================
class OneEuroFilter:
    """One-Euro filter (Casiez et al. 2012) on a vector: strong smoothing while still (no jitter on the big screen),
    the cutoff rises with speed so fast movement keeps a low lag."""

    def __init__(self, min_cutoff=1.2, beta=0.012, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = None
        self.dx = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self):
        self.x = self.dx = None

    def __call__(self, x, dt):
        x = np.asarray(x, dtype=np.float32)
        if self.x is None:
            self.x, self.dx = x.copy(), np.zeros_like(x)
            return self.x.copy()
        dt = max(1e-3, float(dt))
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = a_d * (x - self.x) / dt + (1 - a_d) * self.dx
        a = self._alpha(self.min_cutoff + self.beta * np.abs(self.dx), dt)
        self.x = a * x + (1 - a) * self.x
        return self.x.copy()


class LivePlayerState:
    def __init__(self, slot_id, default_pos_m):
        self.slot_id = slot_id
        self.last_pos_m = np.array(default_pos_m, dtype=np.float32)
        self.smoothed_pos_m = None
        self.bbox = None
        self.last_seen_time = 0.0
        self.last_update_time = time.time()

        self.pixel_trail = deque(maxlen=30)
        self.meter_trail = deque(maxlen=40)

        self.distance_m = 0.0
        self.instant_speed_ms = 0.0
        self.avg_speed_ms = 0.0
        self.speed_history = deque(maxlen=60)
        self.active_seconds_total = 0.0
        self.tracked_seconds_total = 0.0
        self.visited_grid_cells = set()
        self.aspect_ratios = deque(maxlen=25)
        self.stability_pct = 92.0
        self.bbox_vel = np.zeros(4, dtype=np.float32)      # px/s, for render-time prediction
        self.bbox_filter = OneEuroFilter()
        self.kf_x = None                                    # Kalman state [x, y, vx, vy] in metres
        self.kf_P = None
        self.last_seen_prev = 0.0
        self.heat = np.zeros((int(COURT_LENGTH_M / HEAT_CELL_M), int(COURT_WIDTH_M / HEAT_CELL_M)),
                             dtype=np.float32)              # seconds spent per cell
        self.max_speed_ms = 0.0
        self._recent_speed = deque(maxlen=12)
        self.hits = 0                                       # shots credited to this player
        self.hit_until = 0.0                                # HIT! flash end time
        self.attack_seconds_total = 0.0                     # tracked time inside the net attack zone
        self.foot_off = None                                # ground contact point relative to the box bottom centre
        self.sig = None                                     # last appearance signature (Re-ID)
        self.coast_s = 0.8                                  # how long the graphics hold through a detection gap
        self.static_since = None                            # the box has shown only old background since (or None)
        # Strict 2v2 topology: P1 / P2 never leave the far half, P3 / P4 never the near half (nobody crosses the net).
        # The real white net line is the hard equator: far feet live in [0.3, 9.7] m, near feet in [10.3, 19.7] m.
        self.y_lim = (HALF_MARGIN_M, NET_Y_M - HALF_MARGIN_M) if slot_id in (1, 2) else \
            (NET_Y_M + HALF_MARGIN_M, COURT_LENGTH_M - HALF_MARGIN_M)
        self.meas_pos_m = None                              # last raw (unclamped) court measurement: kit audit

    @property
    def team(self):
        return SLOT_TEAM[self.slot_id]

    @property
    def attack_pct(self):
        if self.tracked_seconds_total <= 0.1:
            return 0.0
        return float(min(100.0, 100.0 * self.attack_seconds_total / self.tracked_seconds_total))

    def predict_pos(self, now, max_ahead=0.5):
        """Kalman velocity-predicted court position at `now` (the momentum term of the Re-ID cost)."""
        if self.kf_x is None:
            return np.asarray(self.last_pos_m, np.float64)
        ahead = float(np.clip(now - self.last_seen_time, 0.0, max_ahead))
        return self.kf_x[:2] + self.kf_x[2:] * ahead

    def display_foot(self, now):
        """Ground contact point (px) that follows the predicted display box."""
        b = self.display_bbox(now)
        if b is None:
            return None
        off = self.foot_off if self.foot_off is not None else (0.0, 0.0)
        return float((b[0] + b[2]) / 2.0 + off[0]), float(b[3] + off[1])

    def register_hit(self, now):
        self.hits += 1
        self.hit_until = now + HIT_FLASH_S

    def _kalman_step(self, z, sigma, dt):
        """Constant-velocity Kalman filter; measurement noise scales with distance from the camera."""
        R = np.diag([sigma[0] ** 2, sigma[1] ** 2])
        if self.kf_x is None:
            self.kf_x = np.array([z[0], float(np.clip(z[1], *self.y_lim)), 0.0, 0.0])
            self.kf_P = np.diag([R[0, 0], R[1, 1], 4.0, 4.0])
            return
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        q = KF_ACCEL_SIGMA ** 2
        G = np.array([[0.5 * dt * dt, 0], [0, 0.5 * dt * dt], [dt, 0], [0, dt]])
        Q = G @ G.T * q
        x = F @ self.kf_x
        P = F @ self.kf_P @ F.T + Q
        Hm = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
        y = np.asarray(z, dtype=np.float64) - Hm @ x
        S = Hm @ P @ Hm.T + R
        K = P @ Hm.T @ np.linalg.inv(S)
        x = x + K @ y
        P = (np.eye(4) - K @ Hm) @ P
        v = np.hypot(x[2], x[3])
        if v > MAX_PLAYER_SPEED_MS:                      # physical cap
            x[2:] *= MAX_PLAYER_SPEED_MS / v
        # Padel is enclosed by walls: positions cannot leave the 10 x 20 m court (small margin for doors).
        x[0] = np.clip(x[0], -0.3, COURT_WIDTH_M + 0.3)
        x[1] = np.clip(x[1], *self.y_lim)                # ... and the net: a player stays in his own half
        self.kf_x, self.kf_P = x, P

    def update(self, bbox, foot_px, pos_m, now, meas_sigma=None):
        dt = max(0.016, min(0.5, now - self.last_update_time))
        self.last_update_time = now

        self.last_seen_prev = self.last_seen_time
        bbox_arr = np.array(bbox, dtype=np.float32)
        hold = max(1.2, self.coast_s)                    # behind the fence beam the track coasts longer
        if self.bbox is None or (now - self.last_seen_time) > hold:
            self.bbox_filter.reset()
            self.bbox = self.bbox_filter(bbox_arr, dt)
            self.bbox_vel[:] = 0.0
            self.pixel_trail.clear()
        else:
            new_bbox = self.bbox_filter(bbox_arr, dt)
            vel = (new_bbox - self.bbox) / dt
            self.bbox_vel = 0.5 * self.bbox_vel + 0.5 * np.clip(vel, -2500.0, 2500.0)
            self.bbox = new_bbox

        self.last_seen_time = now
        self.tracked_seconds_total += dt

        sb = self.bbox
        if foot_px is not None:
            self.pixel_trail.append((int(foot_px[0]), int(foot_px[1])))
            off = np.array([foot_px[0] - (bbox_arr[0] + bbox_arr[2]) / 2.0, foot_px[1] - bbox_arr[3]], np.float32)
            self.foot_off = off if self.foot_off is None else 0.7 * self.foot_off + 0.3 * off
        else:
            self.pixel_trail.append((int((sb[0] + sb[2]) / 2), int(sb[3])))

        raw_m = np.array(pos_m, dtype=np.float64)
        self.meas_pos_m = raw_m
        sigma = meas_sigma if meas_sigma is not None else (0.15, 0.15)
        reacquired = self.kf_x is not None and (now - self.last_seen_prev) > hold
        if reacquired:
            self.kf_x = None                       # long gap: restart the filter, no teleport distance
        prev = None if self.kf_x is None else self.kf_x[:2].copy()
        self._kalman_step(raw_m, sigma, dt)
        new_pos = self.kf_x[:2].astype(np.float32)
        speed = float(np.hypot(self.kf_x[2], self.kf_x[3]))
        if prev is not None:
            self.instant_speed_ms = 0.6 * self.instant_speed_ms + 0.4 * speed
            if self.instant_speed_ms > MOVE_SPEED_MS:
                step_dist = float(np.linalg.norm(new_pos - prev))
                self.distance_m += min(step_dist, MAX_PLAYER_SPEED_MS * dt)
                self.active_seconds_total += dt
            self.speed_history.append(self.instant_speed_ms)
        self.smoothed_pos_m = new_pos

        self.last_pos_m = self.smoothed_pos_m.copy()
        self.meter_trail.append(self.smoothed_pos_m.copy())
        self._recent_speed.append(self.instant_speed_ms)
        if len(self._recent_speed) >= 6:          # top speed = peak of a ~1 s rolling median (spike-proof)
            self.max_speed_ms = max(self.max_speed_ms, float(np.median(self._recent_speed)))
        hy = int(np.clip(self.smoothed_pos_m[1] / HEAT_CELL_M, 0, self.heat.shape[0] - 1))
        hx = int(np.clip(self.smoothed_pos_m[0] / HEAT_CELL_M, 0, self.heat.shape[1] - 1))
        self.heat[hy, hx] += dt
        if abs(float(self.smoothed_pos_m[1]) - NET_Y_M) <= ATTACK_ZONE_M:
            self.attack_seconds_total += dt
        if self.tracked_seconds_total > 0.5:
            self.avg_speed_ms = self.distance_m / self.tracked_seconds_total

        gx = int(np.clip(self.smoothed_pos_m[0], 0, 9.99))
        half_y = self.smoothed_pos_m[1] if self.slot_id in FAR_SLOTS else (self.smoothed_pos_m[1] - 10.0)
        gy = int(np.clip(half_y, 0, 9.99))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if 0 <= gx + dx < 10 and 0 <= gy + dy < 10:
                    self.visited_grid_cells.add((gx + dx, gy + dy))

        w = max(1.0, float(sb[2] - sb[0]))
        h = max(1.0, float(sb[3] - sb[1]))
        self.aspect_ratios.append(h / w)
        if len(self.aspect_ratios) >= 5:
            ar_std = float(np.std(self.aspect_ratios))
            raw_stab = 98.0 - (ar_std * 40.0) - (max(0.0, self.instant_speed_ms - 3.0) * 4.0)
            self.stability_pct = 0.9 * self.stability_pct + 0.1 * float(np.clip(raw_stab, 55.0, 98.0))

    @property
    def coverage_pct(self):
        return min(100.0, float(len(self.visited_grid_cells)))

    @property
    def active_pct(self):
        if self.tracked_seconds_total <= 0.1:
            return 0
        return int(round(min(100.0, (self.active_seconds_total / self.tracked_seconds_total) * 100.0)))

    COAST_TAU_S = 0.35                                      # velocity decay of a coasting box (e-folding time)

    def display_bbox(self, now):
        """Velocity-predicted box between detections -> smooth 60 fps graphics. The velocity decays
        exponentially (tau 0.35 s): a box the mesh dropped drifts at most tau * v and then holds its place
        smoothly through the whole coast instead of running off the player."""
        if self.bbox is None:
            return None
        gap = float(np.clip(now - self.last_seen_time, 0.0, 6.0))
        ahead = self.COAST_TAU_S * (1.0 - math.exp(-gap / self.COAST_TAU_S))
        return self.bbox + self.bbox_vel * ahead

    def is_active(self, now, window=1.5):
        return self.smoothed_pos_m is not None and (now - self.last_seen_time) < window


HALF_MARGIN_M = 0.3                 # a foot never projects closer than this to the net line (hard equator)
FAR_SLOTS = (1, 2)                  # Team A: P1 far-left,  P2 far-right  (court y <  10 m)
LEFT_SLOTS = (1, 3)                 # canonical sides: P1 / P3 left (x < 5 m), P2 / P4 right (x > 5 m)
NEAR_SLOTS = (3, 4)                 # Team B: P3 near-left, P4 near-right (court y >= 10 m, camera side)
TEAM_SLOTS = {"A": FAR_SLOTS, "B": NEAR_SLOTS}
TEAMMATE = {1: 2, 2: 1, 3: 4, 4: 3}


class LiveSlotManager:
    """Strict 4-player court lock: at most two players per half (far pair P1 / P2 = Team A, near pair P3 / P4 =
    Team B), identities held by a joint Kalman-position + clothing Re-ID + stature assignment."""
    FULL_FRAME_AFTER_S = 1.5        # fewer than 4 court players for this long -> periodic full-frame passes
    FULL_FRAME_EVERY_S = 1.0
    NET_BAND_M = 0.7                # a foot this close to the net line may belong to either half (pose jitter)
    CROSS_HOLD_S = 0.8              # crossing protection stays on this long after the teammates separate
    MAX_COST = 0.85                 # joint cost above this is not this player
    NEW_SLOT_COST = 0.30            # a slot that has never been seen takes any leftover player of its half
    DUPLICATE_CONTAINMENT = 0.72    # share of a box inside a larger same-half box that makes it a duplicate
    CROSS_NET_AREA = 0.5            # ... across the net only when the smaller box has at least this share of the area
    GATE_SIGMAS = 2.5               # measurement noise (sigmas) forgiven by the out-of-reach gate
    LIVE_S = 0.6                    # a slot seen within this time still owns its box in the image
    SAME_BOX_IOU = 0.30             # overlap with that (motion-predicted) box that makes a detection "the same box"
    LOST_AFTER_S = 0.3              # a slot unseen for longer than this starts paying the continuity prior
    LOST_PRIOR = 0.5                # extra position cost of a slot lost for >= LOST_AFTER_S + 1 s
    BLOCKED = 1e6
    COAST_S = 0.8                   # a slot unseen for longer than this is no longer drawn ...
    FENCE_COAST_S = 1.5             # ... unless its player went behind the foreground fence beam: coast this long
    ACQUIRE_X_M = 0.35              # a NEW track only starts with the foot on the court itself (+- this margin)
    REACQUIRE_S = 1.5               # a slot unseen for longer than this is acquired like a new one
    FENCE_BAR_SHARE = 0.70          # a static box with this share of its height inside the fence beam is the beam
    ZONE_STATIC_FRAC = 0.5          # static share that makes a detection in a reported obstruction zone the obstruction
    ZONE_TTL_S = 180.0              # obstruction zones reported by the scene supervisor are remembered this long
    EVICT_IOU = 0.5                 # overlap of a rejected obstruction with a slot's box that takes the slot off it
    SHIRT_ANCHOR_W = 0.15           # cost added to a detection whose shirt is clearly not the slot's verified colour
    SHIRT_ANCHOR_TTL_S = 180.0
    WATCH_AFTER_S = 2.0             # a slot missing / frozen for longer than this is worth a scene audit
    # Strict 2v2 presence: once all four players have been on court together, a slot the wire mesh drops keeps
    # its ring / dot (velocity-decayed) for PRESENCE_COAST_S and is re-associated greedily in its half.
    PRESENCE_COAST_S = 4.5
    PRESENCE_WINDOW_S = 3.0
    # Canonical slots: a fresh (re)acquisition binds by side; tracked teammates only swap labels when they
    # really crossed by > SIDE_SWAP_M AND the torso colour signatures confirm the swap.
    SIDE_SWAP_M = 1.8
    SWAP_PENALTY = 0.35
    KIT_CONFIRM_D = 0.35            # own-bank clothing distance below this ...
    KIT_CONFIRM_MARGIN = 0.12       # ... and this much nearer than the teammate's bank = colour confirms
    # Far-court motion rescue (mesh-occluded player YOLO missed): frame-difference blob under the coasting box.
    # Strict foreground-court isolation: the raw box bottom-centre must be ON our court (never behind the back
    # glass, where the adjacent court's players walk), and the box must have the pixel height a person has at
    # that row of OUR court (background players are far smaller).
    FOOT_BEHIND_GLASS_M = 0.12      # zero upward tolerance beyond the far baseline (1-2 px of box jitter)
    FOOT_SIDE_M = 0.35              # feet may stand this far outside the sidelines (box centre vs real foot)
    MIN_H_FAR_PX, MIN_H_NEAR_PX = 42.0, 95.0      # at 720p: smallest box of a player on our court per half
    PERSON_H_M = 1.75
    SCALE_LO, SCALE_HI = 0.45, 1.7  # accepted box height as a share of the perspective height at that row
    RESCUE_DIFF_T = 20
    RESCUE_MIN_FRAC = 0.04
    RESCUE_MAX_GAP_S = 0.5

    def __init__(self, homography_matrix, use_reid=True):
        self._presence_until = 0.0          # all four slots were live until this time (+ window)
        self._far_prev = None               # (de-meshed far-band gray, top row, t) for the motion rescue
        self.rescued = 0                    # far-court players rescued from the motion blob fallback
        self.H = homography_matrix
        self.floor_mask = None
        self.floor_top_y = None
        self.occluder_y = None              # top / bottom row of a foreground railing (balcony cameras)
        self.occluder_bottom_y = None
        self.turf_lab = None                # court turf colour (LAB) masked out of the clothing signatures
        self.scene = OB.StaticSceneModel()  # static background fingerprint: posts / pillars / wall signs
        self.frame_shape = None             # (h, w) of the last frame the detections came from
        self.fence_band = None              # (top, bottom) rows of a foreground fence beam crossing the court view
        self.fence_source = None            # "local" | "gemini"
        self.zones = []                     # [((x1, y1, x2, y2), until, label)] obstructions from the scene supervisor
        self.shirt_anchor = {}              # slot -> (colour word, until): verified shirt colour of that player
        self.rejects = {"static": 0, "fence_bar": 0, "zone": 0, "background": 0, "scale": 0}
        self.evictions = deque(maxlen=16)   # (t, slot, reason)
        self._marks = {}                    # slots sitting on a rejected obstruction (prepare -> commit)
        self._protect = []                  # boxes of the validated players (never learned as background)
        self.use_reid = bool(use_reid)
        self.reid = REID.PlayerAppearanceReID()
        self.last_candidates = 0
        self._short_since = None
        self._last_full = 0.0
        self._hit_seq = 0                   # last ball hit event already credited
        self.last_hit = None                # {"slot", "team", "t"} of the newest shot
        self.reset_players()

    def reset_players(self):
        # Team A = far half (P1 far-left, P2 far-right), Team B = near half (P3 near-left, P4 near-right).
        # Left / right only seeds the first assignment; the joint Re-ID assignment then keeps each identity.
        self.anchors = {1: (2.5, 4.5), 2: (7.5, 4.5), 3: (2.5, 15.5), 4: (7.5, 15.5)}
        self.players = {sid: LivePlayerState(sid, self.anchors[sid]) for sid in (1, 2, 3, 4)}
        self.reid.reset()
        self.team_hits = {"A": 0, "B": 0}
        self.crossing = {"A": False, "B": False}
        self._cross_until = {"A": 0.0, "B": 0.0}
        self.last_hit = None
        self.zones = []
        self.shirt_anchor = {}
        self._marks = {}

    def set_homography(self, H, floor_mask=None, floor_top_y=None, floor_bottom_y=None, occluder_bottom_y=None,
                       turf_lab=None):
        self.H = H
        if H is None:
            self.fence_band = self.fence_source = None
        if floor_mask is not None:
            self.floor_mask = floor_mask
            self.occluder_y, self.occluder_bottom_y = floor_bottom_y, occluder_bottom_y
        if floor_top_y is not None:
            self.floor_top_y = floor_top_y
        if turf_lab is not None:
            self.turf_lab = np.asarray(turf_lab, np.float32)

    # ------------------------------------------------------------------ physical obstructions
    def _is_net_band(self, band, frame_shape):
        """True when the band is the court net itself (between the white tape and the net's floor line, world
        y = 10 m): the black fence beam is never taken for the net, nor the net for the beam."""
        cam = CG.court_camera(self.H, frame_shape) if self.H is not None else None
        if cam is None:
            return False
        cx = 0.5 * frame_shape[1]
        tape, floor = cam.net_tape_y(cx), cam.net_floor_y(cx)
        if tape is None or floor is None:
            return False
        pad = 0.015 * frame_shape[0]
        return band[0] >= min(tape, floor) - pad and band[1] <= max(tape, floor) + pad

    def set_fence_band(self, band, source="local", frame_shape=None):
        """(top, bottom) image rows of the foreground fence beam / railing that crosses the court view, or None
        to clear it. Implausible bands and the court net itself are refused. A pixel-measured local band is kept
        when the cloud's (approximate) band merely confirms it. Returns the band in use."""
        if band is None:
            self.fence_band = self.fence_source = None
            return None
        shape = frame_shape if frame_shape is not None else self.frame_shape
        if shape is None:
            return self.fence_band
        b = OB.valid_band(band, shape[0])
        if b is None or self._is_net_band(b, shape):
            return self.fence_band
        cur = self.fence_band
        if cur is not None and source == "gemini":
            overlap = min(cur[1], b[1]) - max(cur[0], b[0])
            if self.fence_source == "local" and overlap > 0:
                return cur                                   # confirmed: the measured rows are the exact ones
            if self.fence_source == "gemini" and overlap > 0:
                b = (0.5 * (cur[0] + b[0]), 0.5 * (cur[1] + b[1]))      # successive cloud reads are averaged
        self.fence_band, self.fence_source = (float(b[0]), float(b[1])), source
        return self.fence_band

    def _obstruction_reason(self, c, now):
        """Why a candidate is a physical camera obstruction and not a player, or None.
        static     its interior is long-term background (fence post, glass pillar, wall sign, empty turf)
        fence_bar  it lies inside the foreground fence beam and nothing in it moves
        zone       it sits in an obstruction zone reported by the scene supervisor and nothing in it moves"""
        box = c["box"]
        if self.scene.is_obstruction(box, c.get("skel")):
            return "static"
        quick = None
        if self.fence_band is not None and not c.get("stitched") and \
                OB.band_overlap(box, self.fence_band) >= self.FENCE_BAR_SHARE:
            quick = "fence_bar"
        elif self.zones:
            cx, cy = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
            if any((now is None or now < until) and z[0] <= cx <= z[2] and z[1] <= cy <= z[3]
                   for z, until, _ in self.zones):
                quick = "zone"
        if quick is not None:
            frac = self.scene.still_fraction(box, 1.0)
            if frac is not None and frac >= self.ZONE_STATIC_FRAC:
                return quick
        return None

    def _drop_obstructions(self, cands, now):
        """Player validation: a candidate must show a human silhouette or motion. Static structure is dropped,
        and a slot that is sitting on it (same box, itself showing only background) is marked for eviction."""
        self._marks = {}
        if not self.scene.ready:
            return cands
        keep = []
        for c in cands:
            why = self._obstruction_reason(c, now)
            if why is None:
                keep.append(c)
                continue
            self.rejects[why] = self.rejects.get(why, 0) + 1
            for sid, pl in self.players.items():
                if pl.bbox is None or REID.box_iou(c["box"], pl.bbox) < self.EVICT_IOU:
                    continue
                frac = self.scene.still_fraction(pl.bbox, 1.0)
                if frac is not None and frac >= self.ZONE_STATIC_FRAC:
                    self._marks[sid] = why
        return keep

    def evict(self, sid, now=None, reason="obstruction"):
        """Take a slot off whatever it is sitting on. The track, its motion state and the clothing bank it
        learned there are dropped (match statistics are kept), so the real player of that half is acquired
        like a new one. Returns True when the slot was holding something."""
        pl = self.players.get(sid)
        if pl is None or (pl.bbox is None and pl.smoothed_pos_m is None):
            return False
        pl.smoothed_pos_m = pl.bbox = pl.kf_x = pl.kf_P = None
        pl.last_seen_time = pl.last_seen_prev = 0.0
        pl.bbox_vel[:] = 0.0
        pl.bbox_filter.reset()
        pl.pixel_trail.clear()
        pl.meter_trail.clear()
        pl.foot_off = pl.sig = pl.static_since = pl.meas_pos_m = None
        pl.coast_s = self.COAST_S
        pl.last_pos_m = np.array(self.anchors[sid], dtype=np.float32)
        self.reid.reset((sid,))
        self.evictions.append((time.time() if now is None else float(now), sid, str(reason)))
        return True

    def watch(self, now, after=None):
        """Slots worth a scene audit: {"missing": [...], "static": [...]} - not tracked / frozen for > `after` s."""
        after = self.WATCH_AFTER_S if after is None else after
        if self.H is None:
            return {"missing": [], "static": []}
        return {"missing": [sid for sid, pl in self.players.items() if now - pl.last_seen_time > after],
                "static": [sid for sid, pl in self.players.items()
                           if pl.static_since is not None and now - pl.static_since > after
                           and pl.is_active(now, 1.0)]}

    def apply_scene_feedback(self, fb, frame_shape=None, now=None):
        """Feed one scene audit of the background supervisor back into the tracker (session lock held; a few
        microseconds). `fb` holds image-normalised coordinates (see `padeliq_ai_analyst.parse_scene_reply`) and
        `slot_boxes` = {slot: box} at the moment the audited frame was taken.
          fence_band    -> the across-fence stitcher / coasting band
          obstructions  -> remembered as zones; a slot that sat on one in the audited frame and has not moved
                           since is evicted at once (a slot that walked on is a player and is left alone)
          players       -> the verified shirt colour anchors its slot; an untagged real player seeds the
                           position of a free slot of his half
        Returns {"evicted": [...], "fence_band": ..., "zones": n, "anchors": {slot: colour}}."""
        now = time.time() if now is None else float(now)
        shape = frame_shape if frame_shape is not None else self.frame_shape
        out = {"evicted": [], "fence_band": self.fence_band, "zones": 0, "anchors": {}}
        if not fb or shape is None:
            return out
        h, w = int(shape[0]), int(shape[1])
        if fb.get("fence_band") is not None:
            y0, y1 = fb["fence_band"]
            self.set_fence_band((y0 * h, y1 * h), "gemini", (h, w))
        out["fence_band"] = self.fence_band
        snap = fb.get("slot_boxes") or {}

        def snap_box(sid):
            b = snap.get(sid, snap.get(str(sid)))
            return None if b is None else [float(v) for v in b[:4]]

        def still_there(sid):
            pl, b0 = self.players[sid], snap_box(sid)
            if pl.bbox is None or b0 is None:
                return False
            bw = max(8.0, float(pl.bbox[2] - pl.bbox[0]))
            return math.hypot(0.5 * (pl.bbox[0] + pl.bbox[2]) - 0.5 * (b0[0] + b0[2]),
                              0.5 * (pl.bbox[1] + pl.bbox[3]) - 0.5 * (b0[1] + b0[3])) <= max(0.6 * bw, 0.02 * w)

        self.zones = [z for z in self.zones if z[1] > now]
        for ob in fb.get("obstructions") or ():
            x1, y1, x2, y2 = ob["box"]
            if (x2 - x1) * (y2 - y1) > 0.30:
                continue                                     # "the whole fence": not an object a tag can sit on
            zone = (x1 * w, y1 * h, x2 * w, y2 * h)
            label = str(ob.get("label") or "obstruction")[:40]
            self.zones.append((zone, now + self.ZONE_TTL_S, label))
            out["zones"] += 1
            mx, my = 0.15 * (zone[2] - zone[0]), 0.15 * (zone[3] - zone[1])
            for sid in self.players:
                b0 = snap_box(sid)
                if b0 is None or sid in out["evicted"]:
                    continue
                cx, cy = 0.5 * (b0[0] + b0[2]), 0.5 * (b0[1] + b0[3])
                on_it = zone[0] - mx <= cx <= zone[2] + mx and zone[1] - my <= cy <= zone[3] + my
                if (on_it or ob.get("slot") == sid) and still_there(sid):
                    if not on_it:
                        self.zones.append((tuple(b0), now + self.ZONE_TTL_S, label))
                    if self.evict(sid, now, "scene audit: " + label):
                        out["evicted"].append(sid)
        self.zones = self.zones[-12:]

        seeded = set()
        for vp in (fb.get("players") or ())[:4]:
            color = OB.normalize_color(vp.get("shirt"))
            cx, cy = vp["center"][0] * w, vp["center"][1] * h
            sid = vp.get("slot")
            if sid in self.players:
                b0 = snap_box(sid)
                if b0 is None or color is None or sid in out["evicted"]:
                    continue
                bw, bh = b0[2] - b0[0], b0[3] - b0[1]
                if b0[0] - 0.25 * bw <= cx <= b0[2] + 0.25 * bw and b0[1] - 0.15 * bh <= cy <= b0[3] + 0.15 * bh:
                    self.shirt_anchor[sid] = (color, now + self.SHIRT_ANCHOR_TTL_S)
                    out["anchors"][sid] = color
                continue
            # An untagged real player: seed a free slot of his half (left / right by the court position).
            pos = self.pixel_to_meters((cx, cy))
            if not np.all(np.isfinite(pos)):
                continue
            far = vp.get("half") == "far" if vp.get("half") in ("far", "near") else bool(pos[1] < NET_Y_M)
            free = [s for s in (FAR_SLOTS if far else NEAR_SLOTS)
                    if s not in seeded and not self.players[s].is_active(now, 1.0)]
            if not free:
                continue
            xm = float(np.clip(pos[0], 0.5, COURT_WIDTH_M - 0.5))
            ym = float(np.clip(pos[1], 1.0, NET_Y_M - 1.0) if far
                       else np.clip(pos[1], NET_Y_M + 1.0, COURT_LENGTH_M - 1.0))
            s_free = min(free, key=lambda s: abs(self.anchors[s][0] - xm))
            seeded.add(s_free)
            self.anchors[s_free] = (xm, ym)
            if self.players[s_free].smoothed_pos_m is None:
                self.players[s_free].last_pos_m = np.array((xm, ym), dtype=np.float32)
            if color is not None:
                self.shirt_anchor[s_free] = (color, now + self.SHIRT_ANCHOR_TTL_S)
                out["anchors"][s_free] = color
        return out

    def _anchor_cost(self, sid, cand, now):
        """Small extra cost of a detection whose shirt is clearly not the colour the scene supervisor verified
        for this slot (e.g. yellow shirt = near player P3)."""
        a = self.shirt_anchor.get(sid)
        if a is None or now >= a[1]:
            return 0.0
        mm = OB.shirt_mismatch(cand.get("sig"), a[0])
        return 0.0 if mm is None else self.SHIRT_ANCHOR_W * mm

    def wants_full_frame(self, now):
        """True when the court-ROI detector has been short of the 4 players for a while: the next inference
        should look at the whole frame once (a wrong / stale ROI can never blind the tracker for long)."""
        if self.H is None or self._short_since is None:
            return False
        if now - self._short_since < self.FULL_FRAME_AFTER_S or now - self._last_full < self.FULL_FRAME_EVERY_S:
            return False
        self._last_full = now
        return True

    def pixel_to_meters(self, px_pt):
        if self.H is None:
            return np.array([np.nan, np.nan], dtype=np.float32)
        return CG.project_pts(self.H, [[float(px_pt[0]), float(px_pt[1])]])[0]

    def net_y_px(self, x_px):
        """Image row of the net floor line (court y = 10 m) at image column x_px."""
        H_c2i = CG.invert_homography_c2i(self.H)
        if H_c2i is None:
            return None
        pts = CG.project_pts(H_c2i, [[0.0, NET_Y_M], [COURT_WIDTH_M, NET_Y_M]])
        if not np.all(np.isfinite(pts)):
            return None
        a, b = pts[0], pts[1]
        if abs(b[0] - a[0]) < 1e-6:
            return float((a[1] + b[1]) / 2)
        return float(a[1] + (x_px - a[0]) * (b[1] - a[1]) / (b[0] - a[0]))

    # ------------------------------------------------------------------ real white net line = world y 10 m
    def net_rows(self, x_px, frame_shape=None):
        """(model_row, real_row) of the net floor line (world y = 10 m) at image column x: the model row comes
        from the 4-corner homography, the real one is the model row shifted by the offset at which the white
        net tape was actually found in the picture (`CourtCamera.locate_net_tape`)."""
        if self.H is None:
            return None, None
        shape = frame_shape or self.frame_shape
        cam = CG.court_camera(self.H, shape) if shape is not None else None
        if cam is None:
            y = self.net_y_px(x_px)
            return y, y
        y = cam.net_floor_y(x_px)
        if y is None:
            return None, None
        return y, y + (float(cam.tape_offset_px) if cam.tape_found else 0.0)

    def net_row_real(self, x_px, frame_shape=None):
        return self.net_rows(x_px, frame_shape)[1]

    def far_zone(self, frame_shape=None):
        """(top_row, ((0, y_left), (w, y_right))) of the far half in the image: far baseline row .. real net
        line, for the detector's de-mesh / high-sensitivity zone. None without geometry."""
        shape = frame_shape or self.frame_shape
        if self.H is None or shape is None:
            return None
        w = int(shape[1])
        y0, y1 = self.net_row_real(0.0, shape), self.net_row_real(float(w), shape)
        if y0 is None or y1 is None or not (np.isfinite(y0) and np.isfinite(y1)):
            return None
        top = self.floor_top_y
        if top is None:
            H_c2i = CG.invert_homography_c2i(self.H)
            pts = CG.project_pts(H_c2i, [[0.0, 0.0], [COURT_WIDTH_M, 0.0]]) if H_c2i is not None else None
            if pts is not None and np.all(np.isfinite(pts)):
                top = float(min(pts[0][1], pts[1][1]))
        return top, ((0.0, float(y0)), (float(w), float(y1)))

    def anchored_pos_m(self, foot_px):
        """Court position of a foot point with the image rows re-anchored so that the REAL white net line is
        exactly world y = 10 m: rows between the far baseline and the real net row are mapped onto the model's
        far half, rows between the real net row and the near baseline onto the near half (piecewise linear in
        the image, then the exact homography). Returns (pos_m, far) with far decided by the image row against
        the real net line and y clamped to [0.3, 9.7] / [10.3, 19.7] - the hard 2v2 equator."""
        fx, fy = float(foot_px[0]), float(foot_px[1])
        pos = np.asarray(self.pixel_to_meters((fx, fy)), np.float64)
        ym, yr = self.net_rows(fx)
        if ym is None or yr is None or not np.all(np.isfinite(pos)):
            far = bool(pos[1] < NET_Y_M) if np.all(np.isfinite(pos)) else None
            return pos.astype(np.float32), far
        far = fy < yr
        if abs(yr - ym) >= 0.5:
            H_c2i = CG.invert_homography_c2i(self.H)
            xw = float(np.clip(pos[0], 0.0, COURT_WIDTH_M))
            base = CG.project_pts(H_c2i, [[xw, 0.0 if far else COURT_LENGTH_M]])[0] if H_c2i is not None else None
            if base is not None and np.all(np.isfinite(base)):
                b = float(base[1])
                span_real, span_model = (yr - b, ym - b) if far else (b - yr, b - ym)
                if span_real > 5.0 and span_model > 5.0:
                    fy2 = b + (fy - b) * span_model / span_real if far else ym + (fy - yr) * span_model / span_real
                    p2 = np.asarray(self.pixel_to_meters((fx, fy2)), np.float64)
                    if np.all(np.isfinite(p2)):
                        pos = p2
        lo, hi = (HALF_MARGIN_M, NET_Y_M - HALF_MARGIN_M) if far else (NET_Y_M + HALF_MARGIN_M,
                                                                        COURT_LENGTH_M - HALF_MARGIN_M)
        pos[1] = float(np.clip(pos[1], lo, hi))
        return pos.astype(np.float32), far

    # ------------------------------------------------------------------ far-court motion rescue
    def _rescue_far_players(self, frame, boxes, keypoints, now):
        """Lightweight motion-blob fallback for the two far quadrants: a far slot that is coasting (seen within
        PRESENCE_COAST_S) and that no YOLO box covers is looked for as a moving blob under its velocity-predicted
        box in the de-meshed far band. A hit becomes a synthetic person box that goes through the normal
        court filter and assignment, so the tracker is fused, not bypassed."""
        if frame is None or frame.ndim != 3 or self.H is None:
            return boxes, keypoints
        h, w = frame.shape[:2]
        net = self.net_row_real(0.5 * w)
        if net is None or not np.isfinite(net):
            return boxes, keypoints
        r1 = int(min(h, net + 2))
        r0 = int(max(0, (0.10 * h if self.floor_top_y is None else self.floor_top_y) - 0.03 * h))
        if r1 - r0 < 16:
            return boxes, keypoints
        gray = cv2.cvtColor(frame[r0:r1], cv2.COLOR_BGR2GRAY)
        gray = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, PadelBallTracker._K3)
        prev, self._far_prev = self._far_prev, (gray, r0, now)
        if prev is None or prev[0].shape != gray.shape or prev[1] != r0 or now - prev[2] > self.RESCUE_MAX_GAP_S:
            return boxes, keypoints
        arr = np.asarray(boxes, np.float32).reshape(-1, 4) if boxes is not None else np.zeros((0, 4), np.float32)
        missing = []
        for sid in FAR_SLOTS:
            pl = self.players[sid]
            if pl.bbox is None or pl.smoothed_pos_m is None:
                continue
            gap = now - pl.last_seen_time
            if not (0.0 < gap <= self.PRESENCE_COAST_S):
                continue
            pb = pl.display_bbox(now)
            if any(REID.box_iou(pb, b) > 0.2 for b in arr):
                continue                                     # YOLO has him this frame
            missing.append((sid, pb))
        if not missing:
            return boxes, keypoints
        mv = cv2.threshold(cv2.absdiff(gray, prev[0]), self.RESCUE_DIFF_T, 255, cv2.THRESH_BINARY)[1]
        mv = cv2.dilate(mv, PadelBallTracker._K3)
        added = []
        for sid, pb in missing:
            bw, bh = max(4.0, pb[2] - pb[0]), max(4.0, pb[3] - pb[1])
            x1, x2 = int(max(0, pb[0] - 0.4 * bw)), int(min(w, pb[2] + 0.4 * bw))
            y1, y2 = int(max(r0, pb[1] - 0.25 * bh)) - r0, int(min(r1, pb[3] + 0.15 * bh)) - r0
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue
            win = mv[y1:y2, x1:x2]
            if cv2.countNonZero(win) < self.RESCUE_MIN_FRAC * bw * bh:
                continue
            ys, xs = np.nonzero(win)
            top, bot = np.percentile(ys, 5), np.percentile(ys, 95)
            if bot - top < 0.4 * bh:
                continue                                     # a flicker, not a body
            cx, cy = x1 + float(xs.mean()), r0 + y1 + 0.5 * float(top + bot)
            dx = float(np.clip(cx - 0.5 * (pb[0] + pb[2]), -0.5 * bw, 0.5 * bw))
            dy = float(np.clip(cy - 0.5 * (pb[1] + pb[3]), -0.3 * bh, 0.3 * bh))
            added.append([pb[0] + dx, pb[1] + dy, pb[2] + dx, pb[3] + dy])
        if not added:
            return boxes, keypoints
        self.rescued += len(added)
        new_boxes = np.vstack([arr, np.asarray(added, np.float32)])
        if keypoints is not None:
            keypoints = list(keypoints) + [None] * len(added)
        return new_boxes, keypoints

    # ------------------------------------------------------------------ strict foreground-court isolation
    def _on_our_court(self, item, frame_shape):
        """(ok, reason). Hard cut: the raw box bottom-centre projects onto OUR court floor (y >= -0.12 m: not
        behind the back glass, x within the sidelines + 0.35 m) and the head-to-feet box height matches the
        perspective scale of our court at that row (and the per-half absolute minimum)."""
        box = item["box"]
        bc = (0.5 * (float(box[0]) + float(box[2])), float(box[3]))
        pm = self.pixel_to_meters(bc)
        if not np.all(np.isfinite(pm)):
            return False, "background"
        xm, ym = float(pm[0]), float(pm[1])
        if ym < -self.FOOT_BEHIND_GLASS_M or ym > COURT_LENGTH_M + 0.6 or \
                xm < -self.FOOT_SIDE_M or xm > COURT_WIDTH_M + self.FOOT_SIDE_M:
            return False, "background"
        fb = item.get("full_box") or box
        bh = float(fb[3] - fb[1])
        h = float(frame_shape[0])
        s = h / 720.0
        min_abs = (self.MIN_H_FAR_PX if ym < NET_Y_M else self.MIN_H_NEAR_PX) * s
        if bh < min_abs:
            return False, "scale"
        cam = CG.court_camera(self.H, frame_shape)
        if cam is not None:
            xw = float(np.clip(xm, 0.0, COURT_WIDTH_M))
            yw = float(np.clip(ym, 0.0, COURT_LENGTH_M))
            a, b = cam.project(xw, yw, 0.0), cam.project(xw, yw, self.PERSON_H_M)
            if a is not None and b is not None:
                h_exp = abs(a[1] - b[1])
                if h_exp > 8.0 and not (self.SCALE_LO * h_exp <= bh <= self.SCALE_HI * h_exp + 10.0 * s):
                    return False, "scale"
        return True, ""

    # ------------------------------------------------------------------ candidates
    def _candidates(self, boxes, keypoints, frame_shape, now=None):
        """Main-court player candidates (dicts) after the hard court-envelope filter."""
        cands = []
        if frame_shape is not None:
            tracked = []
            if now is not None:                              # boxes of the players being followed right now
                tracked = [pl.display_bbox(now) for pl in self.players.values()
                           if pl.bbox is not None and pl.smoothed_pos_m is not None
                           and now - pl.last_seen_time < self.LIVE_S]
            # A player cut in two by the foreground fence beam is put back together before anything judges him.
            band, stitched = self.fence_band, None
            if band is not None:
                boxes, keypoints, stitched = OB.stitch_across_band(boxes, keypoints, band, frame_shape)
            for item in CG.CourtGeometryAI.filter_main_court_players(
                    boxes, keypoints, self.H, frame_shape,
                    floor_mask=self.floor_mask, floor_top_y=self.floor_top_y,
                    occluder_y=self.occluder_y, occluder_bottom_y=self.occluder_bottom_y, tracked_boxes=tracked,
                    fence_band=band):
                ok, why = self._on_our_court(item, frame_shape)
                if not ok:
                    self.rejects[why] += 1                       # adjacent-court player behind the back glass / wrong scale
                    continue
                fx, fy = item["foot_px"]
                idx = item.get("idx")
                pos_m, far = self.anchored_pos_m((fx, fy))      # real white net line = hard world-y 10 m equator
                if far is None or not np.all(np.isfinite(pos_m)):
                    pos_m, far = item["pos_m"], item["far_side"]
                cands.append({"box": item["box"], "foot_px": (int(round(fx)), int(round(fy))),
                              "pos_m": pos_m, "sigma": item["sigma_m"], "far": far,
                              "kps": item.get("kps"), "clipped": bool(item.get("clipped")),
                              "full_box": item.get("full_box") or item["box"], "method": item.get("method"),
                              "skel": item.get("skel"),
                              "stitched": bool(stitched is not None and idx is not None and stitched[idx])})
            return self._drop_duplicates(self._drop_obstructions(cands, now), now)
        for box in boxes:
            x1, y1, x2, y2 = [float(v) for v in box[:4]]
            foot_px = (int((x1 + x2) / 2), int(y2))
            pos_m = self.pixel_to_meters(foot_px)
            if not np.all(np.isfinite(pos_m)):
                continue
            if -0.65 <= pos_m[0] <= COURT_WIDTH_M + 0.65 and -0.65 <= pos_m[1] <= COURT_LENGTH_M + 1.15:
                dx = self.pixel_to_meters((foot_px[0] + FOOT_PIXEL_SIGMA, foot_px[1])) - pos_m
                dy = self.pixel_to_meters((foot_px[0], foot_px[1] + FOOT_PIXEL_SIGMA)) - pos_m
                sx = float(np.clip(np.hypot(*dx), 0.03, 1.5)) if np.all(np.isfinite(dx)) else 0.25
                sy = float(np.clip(np.hypot(*dy), 0.03, 1.5)) if np.all(np.isfinite(dy)) else 0.25
                cands.append({"box": (x1, y1, x2, y2), "foot_px": foot_px, "pos_m": pos_m, "sigma": (sx, sy),
                              "far": bool(pos_m[1] < NET_Y_M), "kps": None})
        return self._drop_duplicates(cands, now)

    def _drop_duplicates(self, cands, now=None):
        """One person, one candidate: the detector sometimes adds a second, nested box for the same player
        (legs only, torso only, the part inside the frame edge). A box that lies almost entirely inside a
        larger one of the same half is that duplicate and is dropped, so the two teammate slots can never
        both lock onto one player. Two real players only nest like this when one fully hides the other, and
        that case is the merged-detection crossing the Re-ID assignment already handles.
        Across the net the two boxes must also be of similar size (a near player always towers over a far
        one): then it is one person whose two box bottoms fall on either side of the net line, and the box
        that continues a tracked player of its own half is kept."""
        if len(cands) < 2:
            return cands

        def area(c):
            return max(0.0, c["box"][2] - c["box"][0]) * max(0.0, c["box"][3] - c["box"][1])

        def continuity(c):
            if now is None:
                return 0.0
            return max(self._box_overlap(s, c, now) for s in (FAR_SLOTS if c["far"] else NEAR_SLOTS))
        keep = []
        for c in sorted(cands, key=area, reverse=True):         # larger (full-body) boxes win
            a, dup = area(c), False
            for i, k in enumerate(keep):
                if a <= 0:
                    break
                ix = max(0.0, min(c["box"][2], k["box"][2]) - max(c["box"][0], k["box"][0]))
                iy = max(0.0, min(c["box"][3], k["box"][3]) - max(c["box"][1], k["box"][1]))
                if ix * iy < self.DUPLICATE_CONTAINMENT * a:
                    continue
                if k["far"] == c["far"]:
                    dup = True
                elif a >= self.CROSS_NET_AREA * area(k):
                    dup = True
                    if continuity(c) > continuity(k):
                        keep[i] = c
                if dup:
                    break
            if not dup:
                keep.append(c)
        return [c for c in cands if any(c is k for k in keep)]   # original order

    def _half_allowed(self, sid, cand, now):
        """Detections are partitioned by the net line first: a far-half detection can only be P1 / P2 and a
        near-half one only P3 / P4. Only a foot inside the net band may stay with a player of the other half
        who was standing at the net a moment ago, and a detection that is still this player's own box in the
        image stays his wherever its foot point lands (pose jitter never hands a player to the other team)."""
        if (sid in FAR_SLOTS) == cand["far"]:
            return True
        if self._box_overlap(sid, cand, now) >= self.SAME_BOX_IOU:
            return True
        if abs(float(cand["pos_m"][1]) - NET_Y_M) > self.NET_BAND_M:
            return False
        pl = self.players[sid]
        return (pl.smoothed_pos_m is not None and now - pl.last_seen_time < 1.0
                and abs(float(pl.smoothed_pos_m[1]) - NET_Y_M) < 1.5)

    def _update_crossing(self, team, cands, now):
        """Occlusion / crossing protection for one pair: teammates within CROSS_M, overlapping boxes, or one
        merged detection where two players were. Held for CROSS_HOLD_S after they separate, so the first
        frames after the crossing are still decided by the clothing."""
        a, b = (self.players[s] for s in TEAM_SLOTS[team])
        hit = False
        mine = [c for c in cands if c["far"] == (team == "A")]
        fresh = [p for p in (a, b) if p.smoothed_pos_m is not None and now - p.last_seen_time < 2.0]
        if len(fresh) == 2:
            d = float(np.linalg.norm(a.predict_pos(now) - b.predict_pos(now)))
            ba, bb = a.display_bbox(now), b.display_bbox(now)
            if d < self.reid.CROSS_M or (ba is not None and bb is not None and
                                         REID.box_iou(ba, bb) > self.reid.CROSS_IOU):
                hit = True
            if len(mine) == 1 and d < 2.2 and all(now - p.last_seen_time < 0.6 for p in fresh):
                hit = True                                   # two players, one (merged) detection
        for i in range(len(mine)):
            for j in range(i + 1, len(mine)):
                if (REID.box_iou(mine[i]["box"], mine[j]["box"]) > self.reid.CROSS_IOU
                        or float(np.linalg.norm(mine[i]["pos_m"] - mine[j]["pos_m"])) < self.reid.CROSS_M):
                    hit = True
        if hit:
            self._cross_until[team] = now + self.CROSS_HOLD_S
        self.crossing[team] = now < self._cross_until[team]
        return self.crossing[team]

    def _box_overlap(self, sid, cand, now):
        """IoU of a detection with the motion-predicted image box of a slot seen within LIVE_S (else 0)."""
        pl = self.players[sid]
        if pl.bbox is None or now - pl.last_seen_time >= self.LIVE_S:
            return 0.0
        return REID.box_iou(cand["box"], pl.display_bbox(now))

    def _pair_cost(self, sid, cand, now, crossing):
        """Joint cost in [0, 1] (or BLOCKED) of one detection for one slot:
        45 % Kalman velocity-predicted court position + 45 % shirt / shorts clothing signature + 10 % stature,
        re-weighted to 75 % clothing while the pair is crossing."""
        pl = self.players[sid]
        if not self._half_allowed(sid, cand, now):
            return self.BLOCKED
        pos = np.asarray(cand["pos_m"], np.float64)
        # Foot-contact rule: a track only STARTS with the foot on the court itself. A player being followed may
        # step out through a side opening; a fence pillar or somebody outside the glass never gets a slot.
        if (pl.smoothed_pos_m is None or now - pl.last_seen_time > self.REACQUIRE_S) and \
                not (-self.ACQUIRE_X_M <= pos[0] <= COURT_WIDTH_M + self.ACQUIRE_X_M):
            return self.BLOCKED
        side_pen = self._side_cost(sid, cand, pos, now)
        if side_pen >= self.BLOCKED:
            return self.BLOCKED
        if pl.smoothed_pos_m is None:                        # never seen: left / right seeds the slot
            d = float(np.linalg.norm(pos - np.asarray(self.anchors[sid])))
            return self.NEW_SLOT_COST + 0.05 * min(1.0, d / 10.0) + self._anchor_cost(sid, cand, now) + side_pen
        since = max(0.0, now - pl.last_seen_time)
        # The foot point of a far player is only known to a few pixels, which is metres of court depth: the
        # measurement noise (sigma of this detection, per court axis) is taken off the distance, so depth
        # jitter never reads as a teleport and never hands the player to the other slot.
        delta = np.abs(pos - pl.predict_pos(now))
        sx, sy = [float(v) for v in (cand.get("sigma") or (0.15, 0.15))]
        g = self.GATE_SIGMAS
        # ... and a detection that still sits on the player's own (motion-predicted) box in the image is that
        # player, whatever the projected foot point says.
        iou = self._box_overlap(sid, cand, now)
        same_box = iou >= self.SAME_BOX_IOU
        if not same_box and since < max(1.2, pl.coast_s) and \
                math.hypot(max(0.0, delta[0] - g * sx), max(0.0, delta[1] - g * sy)) > \
                MAX_PLAYER_SPEED_MS * max(since, 0.05) + 1.0:
            return self.BLOCKED                              # physically out of reach since the last sighting
        dist = math.hypot(max(0.0, delta[0] - sx), max(0.0, delta[1] - sy))
        # a player lost for a while may re-emerge anywhere in the half: the distance stops mattering and the
        # clothing decides - but an unseen slot is never a cheaper match than the teammate who is being tracked
        # (continuity prior added on top of the distance; it is the same for every detection, so it cancels
        # out whenever both teammates compete for two detections and nearer still beats farther).
        pos_cost = min(1.0, dist / (2.5 + MAX_PLAYER_SPEED_MS * min(since, 1.5)))
        if same_box:
            pos_cost = min(pos_cost, 1.0 - iou)
        pos_cost = min(1.0, pos_cost + self.LOST_PRIOR * float(np.clip(since - self.LOST_AFTER_S, 0.0, 1.0)))
        if not self.use_reid:
            return pos_cost + side_pen
        cost = self.reid.joint_cost(sid, cand.get("sig"), pos_cost, crossing=crossing, mate=TEAMMATE[sid])
        return cost + self._anchor_cost(sid, cand, now) + side_pen if cost < self.MAX_COST else cost

    def _kit_confirms(self, sid, cand):
        """True when the detection's torso / clothing signature clearly belongs to slot `sid` (close to its
        locked bank and clearly nearer than the teammate's bank)."""
        sig = cand.get("sig")
        if sig is None or not self.use_reid:
            return False
        d_self = self.reid.appearance_cost(sid, sig)
        if d_self is None or d_self > self.KIT_CONFIRM_D:
            return False
        d_mate = self.reid.appearance_cost(TEAMMATE[sid], sig)
        return d_mate is None or d_mate > d_self + self.KIT_CONFIRM_MARGIN

    def _side_cost(self, sid, cand, pos, now):
        """Canonical-slot hysteresis. P1 / P3 are the LEFT players (x < 5 m), P2 / P4 the RIGHT ones.
          * A fresh (re)acquisition binds by side: one far player freshly detected at x > 5 m is P2, never P1 -
            unless the clothing bank confirms the other slot, or the teammate is already tracked on that side.
          * Tracked teammates keep their labels unless they crossed by more than SIDE_SWAP_M in world x AND the
            torso colour confirms the swap (SWAP_PENALTY otherwise)."""
        pl, mate = self.players[sid], self.players[TEAMMATE[sid]]
        left = sid in LEFT_SLOTS
        mid = 0.5 * COURT_WIDTH_M
        mate_live = mate.smoothed_pos_m is not None and now - mate.last_seen_time < self.PRESENCE_WINDOW_S
        fresh = pl.smoothed_pos_m is None or now - pl.last_seen_time > self.REACQUIRE_S
        if fresh:
            wrong = pos[0] > mid + 0.3 if left else pos[0] < mid - 0.3
            if not wrong:
                return 0.0
            if mate_live:
                mx = float(mate.predict_pos(now)[0])
                if (mx > mid) if left else (mx < mid):      # the teammate stands on that side too: it can be him
                    return 0.0 if self._kit_confirms(sid, cand) else self.SWAP_PENALTY
            return 0.0 if self._kit_confirms(sid, cand) else self.BLOCKED
        if not mate_live:
            return 0.0
        mx = float(mate.predict_pos(now)[0])
        crossed = (pos[0] - mx) if left else (mx - pos[0])   # > 0: this detection is on the teammate's far side
        if crossed <= 0.2:
            return 0.0
        if crossed >= self.SIDE_SWAP_M and self._kit_confirms(sid, cand):
            return 0.0
        return self.SWAP_PENALTY

    def update_detections(self, boxes, now=None, keypoints=None, frame_shape=None, frame=None):
        """Strict main-court pose-ankle player filtering + net partition + joint Re-ID assignment:
          - Rejects bystanders, wall posters, seated spectators, balcony posts, walkway spectators in front of a
            railing, and adjacent-court players (`CourtGeometryAI.filter_main_court_players`).
          - Team A `P1, P2` = far half (`y_m < 10.0m`), Team B `P3, P4` = near half, strictly through the 3D
            homography `H`; at most two players per half.
          - `frame` (the image the boxes were detected on) enables the clothing / body appearance Re-ID."""
        return self.commit_detections(self.prepare_detections(boxes, now, keypoints, frame_shape, frame))

    def prepare_detections(self, boxes, now=None, keypoints=None, frame_shape=None, frame=None):
        """The heavy, read-only half of a tracker update: court-envelope filter, clip-aware foot points and the
        clothing signatures of every candidate. It changes no tracker state, so the AI thread runs it WITHOUT the
        session lock - the display loop is never held up by it. Returns the package for `commit_detections`."""
        now = time.time() if now is None else float(now)
        H = self.H
        prep = {"H": H, "now": now, "cands": [], "reid": False, "empty_input": True, "evict": {}}
        if frame_shape is not None:
            self.frame_shape = tuple(int(v) for v in frame_shape[:2])
        if frame is not None:
            self.scene.observe(frame, now, protect=self._protect)    # static background fingerprint (AI thread)
        if H is None or boxes is None or len(boxes) == 0:
            return prep
        prep["empty_input"] = False
        if frame is not None and frame_shape is not None:
            cam = CG.court_camera(H, frame_shape)
            if cam is not None and not cam.tape_located:     # once per calibration: find the real net tape
                if cam.locate_net_tape(frame):
                    log(f"Net lock: white tape found {cam.tape_offset_px:+.1f} px from the model -> "
                        f"world y = 10 m anchored to the real net line")
            boxes, keypoints = self._rescue_far_players(frame, boxes, keypoints, now)
        cands = self._candidates(boxes, keypoints, frame_shape, now)
        reid_on = self.use_reid and frame is not None
        for c in cands:
            # A net-clipped player is described on the full head -> feet box, so the shirt zone is the same
            # part of the body as when the whole player is visible; the legs behind the mesh are left out.
            sig = REID.extract_signature(frame, c.get("full_box") or c["box"], c.get("kps"), H, c["foot_px"],
                                         self.turf_lab) if reid_on else None
            if sig is not None and c.get("clipped"):
                sig["legs_hs"] = sig["legs_lab"] = sig["shorts_lab"] = sig["contrast"] = None
            c["sig"] = sig
            c["static_frac"] = self.scene.static_fraction(c["box"], 1.0)
        prep["cands"], prep["reid"], prep["evict"] = cands, reid_on, dict(self._marks)
        self._protect = [c["box"] for c in cands]
        return prep

    def commit_detections(self, prep):
        """The short half (session lock held): identity assignment and the player state updates. A package
        prepared for an older calibration is dropped. Returns True when it was applied."""
        now, cands, reid_on = prep["now"], prep["cands"], prep["reid"]
        if prep["H"] is not self.H:
            return False                                     # re-calibrated while the package was prepared
        for sid, why in (prep.get("evict") or {}).items():   # a slot sitting on a fence post / wall sign
            self.evict(sid, now, why)
        if prep["empty_input"]:
            self._note_candidates(0, now)
            for team in TEAM_SLOTS:
                self.crossing[team] = now < self._cross_until[team]
            return True
        self._note_candidates(len(cands), now)
        cross = {team: self._update_crossing(team, cands, now) for team in TEAM_SLOTS}
        if not cands:
            return True

        # Pass 1: the players that have an identity (position + clothing bank) are matched jointly.
        # Pass 2: a slot that has never been seen only takes a detection nobody else claimed, so it can never
        #         take over the teammate's player (left / right anchors seed the two slots of a half).
        assigned, taken = {}, set()
        for known in (True, False):
            slot_ids = [sid for sid in (1, 2, 3, 4) if (self.players[sid].smoothed_pos_m is not None) == known]
            cols = [c for c in range(len(cands)) if c not in taken]
            if not slot_ids or not cols:
                continue
            cost = np.full((len(slot_ids), len(cols)), self.BLOCKED, dtype=np.float64)
            for r, sid in enumerate(slot_ids):
                for k, c in enumerate(cols):
                    if not known and any(self._box_overlap(o, cands[c], now) >= self.SAME_BOX_IOU
                                         for o in self.players if o != sid):
                        continue                             # a tracked player's own box: not a new player
                    cost[r, k] = self._pair_cost(sid, cands[c], now, cross[SLOT_TEAM[sid]])
            for r, k in zip(*linear_sum_assignment(cost)):
                if cost[r, k] < self.MAX_COST:
                    assigned[slot_ids[r]] = cands[cols[k]]
                    taken.add(cols[k])
        band = self.fence_band
        pad = 0.06 * self.frame_shape[0] if self.frame_shape is not None else 0.0
        for sid, cand in assigned.items():
            pl = self.players[sid]
            pl.update(cand["box"], cand["foot_px"], cand["pos_m"], now, meas_sigma=cand["sigma"])
            pl.sig = cand.get("sig")
            # A player at the fence beam may disappear behind it: his slot then coasts FENCE_COAST_S.
            at_fence = band is not None and cand["box"][3] >= band[0] - pad and cand["box"][1] <= band[1] + pad
            pl.coast_s = self.FENCE_COAST_S if at_fence else self.COAST_S
            frac = cand.get("static_frac")
            if frac is not None and frac >= self.scene.STATIC_FRAC:
                pl.static_since = pl.static_since or now
            else:
                pl.static_since = None
        # Strict 2v2 presence: all four on court together -> every slot coasts PRESENCE_COAST_S through the
        # mesh / fence drop-outs (rings, dots and cards never fall below 4 for a momentary miss).
        if all(p.smoothed_pos_m is not None and now - p.last_seen_time < self.PRESENCE_WINDOW_S
               for p in self.players.values()):
            self._presence_until = now + self.PRESENCE_WINDOW_S
        if now < self._presence_until:
            for p in self.players.values():
                p.coast_s = max(p.coast_s, self.PRESENCE_COAST_S)
        if not reid_on:
            return True
        # The bank learns only from isolated players: > ISOLATION_M from the teammate, no crossing protection
        # active, and the box not overlapping any other detection.
        for sid, cand in assigned.items():
            team, mate = SLOT_TEAM[sid], TEAMMATE[sid]
            if cross[team] or cand.get("sig") is None:
                continue
            mp = assigned[mate]["pos_m"] if mate in assigned else (
                self.players[mate].smoothed_pos_m if self.players[mate].is_active(now, 1.0) else None)
            if mp is not None and \
                    float(np.linalg.norm(np.asarray(cand["pos_m"]) - np.asarray(mp))) <= self.reid.ISOLATION_M:
                continue
            if any(o is not cand and REID.box_iou(cand["box"], o["box"]) > 0.05 for o in cands):
                continue
            self.reid.update(sid, cand["sig"], isolated=True, mate=mate)
        return True

    def _note_candidates(self, n, now):
        self.last_candidates = n
        if n >= 4:
            self._short_since = None
        elif self._short_since is None:
            self._short_since = now

    # ------------------------------------------------------------------ shots / team statistics
    def credit_hit(self, x, y, now):
        """Credit a shot at image point (x, y) to the nearest tracked player within HIT_REACH_M. The ball's
        height is unknown, so its court position is taken at each candidate player's own depth (ball column,
        player's foot row) and the ball must sit in that player's vertical band. Returns the slot or None."""
        if self.H is None:
            return None
        best = None
        for sid, p in self.players.items():
            b = p.display_bbox(now)
            if b is None or p.smoothed_pos_m is None or now - p.last_seen_time > 1.0:
                continue
            bh = max(1.0, float(b[3] - b[1]))
            if not (b[1] - 0.6 * bh <= y <= b[3] + 0.15 * bh):
                continue
            foot = p.display_foot(now)
            g = self.pixel_to_meters((x, foot[1]))
            if not np.all(np.isfinite(g)):
                continue
            d = abs(float(g[0]) - float(p.smoothed_pos_m[0]))
            if d <= HIT_REACH_M and (best is None or d < best[0]):
                best = (d, sid)
        if best is None:
            return None
        sid = best[1]
        self.players[sid].register_hit(now)
        return sid

    def consume_ball_hits(self, ball, now=None):
        """Credit the ball tracker's new shot events (`ball.hit_log`) to players / teams. Returns the team of the
        newest credited shot (for the score engine) or None."""
        now = time.time() if now is None else float(now)
        team = None
        for ev in list(getattr(ball, "hit_log", ())):
            if ev["seq"] <= self._hit_seq:
                continue
            self._hit_seq = ev["seq"]
            sid = self.credit_hit(ev["x"], ev["y"], now)
            if sid is not None:
                team = SLOT_TEAM[sid]
            else:                                            # nobody in reach: at least the half is known
                cy = ev.get("court_y")
                team = None if cy is None else ("A" if cy < NET_Y_M else "B")
            if team is not None:
                self.team_hits[team] += 1
                self.last_hit = {"slot": sid, "team": team, "t": now}
        return team

    def teammate_distance(self, team, now, window=None):
        """Real-world separation (m) of a pair while both are tracked (or coasting), else None."""
        a, b = (self.players[s] for s in TEAM_SLOTS[team])
        if window is None:
            window = max(0.8, a.coast_s, b.coast_s)
        if not (a.is_active(now, window) and b.is_active(now, window)):
            return None
        return float(np.linalg.norm(a.smoothed_pos_m - b.smoothed_pos_m))

    def team_stats(self):
        """Per team: shots hit, metres run and the share of tracked time inside the net attack zone."""
        out = {}
        for team, slots in TEAM_SLOTS.items():
            ps = [self.players[s] for s in slots]
            tracked = sum(p.tracked_seconds_total for p in ps)
            attack = sum(p.attack_seconds_total for p in ps)
            out[team] = {"hits": int(self.team_hits[team]),
                         "distance_m": round(float(sum(p.distance_m for p in ps)), 1),
                         "attack_pct": round(100.0 * attack / tracked, 1) if tracked > 0.1 else 0.0}
        return out


# =====================================================================
# 5b. Hybrid padel ball tracker
# =====================================================================
class _BallCand:
    """One ball candidate of one frame (see `PadelBallTracker._extract`)."""
    __slots__ = ("x", "y", "area", "elong", "ux", "uy", "q", "inbox", "shoe", "zone", "box", "used", "far")

    def __init__(self, x, y, area, elong=1.0, ux=1.0, uy=0.0, q=0.0, inbox=False, shoe=False, zone=False, box=None,
                 far=False):
        self.x, self.y, self.area, self.elong, self.ux, self.uy = x, y, area, elong, ux, uy
        self.q, self.inbox, self.shoe, self.zone, self.box, self.used = q, inbox, shoe, zone, box, False
        self.far = far                     # above the net line (far half, seen through the wire mesh)


class PadelBallTracker:
    """Padel-ball detector + trajectory tracker for an elevated camera that looks through glass and a wire-mesh
    fence. BallWorker runs it on EVERY camera frame (60 fps), independent of the person detector, inside the
    court polygon plus LOB_HEADROOM_PX of air above it.

    Detection - a 3-stage micro-ball extractor (about 2 ms at 1280 x 720, preallocated 8-bit buffers):
      1. "Pop" channel  P = Y + POP_K * 0.185 * (R - B)  (luminance + blue-opponent, saturated to 8 bit): a
         yellow / white ball is near 255, blue turf clips to 0 (its sensor noise disappears with it), the dark
         wall and the black mesh stay low. A pixel is a candidate when it rose by POP_T against EITHER of the two
         previous frames  max(P_t - P_t-1, P_t - P_t-2)  - directional, so the place the ball just left is not
         a candidate - AND against the running background of P (static yellow signs, lines, a dead ball at the
         glass and flicker on bright surfaces never pass).
      2. Mesh bridging: a 3 x 3 morphological closing fuses a ball that a 2 px fence wire cut into fragments
         back into one blob (over the whole ROI by default - the mesh is rarely only where the beam is; set
         MESH_CLOSE_EVERYWHERE = False to close the `fence_band` rows only).
      3. Blob acceptance: AREA_MIN .. AREA_MAX px (pixel count), round dots and motion-blur streaks up to
         MAX_ELONG : 1 (orientation from the minimum-area rectangle). A streak has to lie along its direction
         of travel when it is linked; nothing is rejected for low circularity.
    Players: only the torso core of every person box (inner CORE_W x CORE_H - where the shirt is) is cut out
    of the search. Limbs, the racket swing zone and the space around head and feet stay visible, so the ball
    is seen at the racket. Blobs inside a box are "body clutter": they may extend a track that is predicted
    there, but can never confirm a new one on their own.

    Tracking - multi-hypothesis tracklet linker instead of a single-frame best guess:
      * the TOP_K best candidates of a frame that the confirmed track did not take feed up to MAX_TRACKLETS
        tentative tracklets. A link must move (> LAUNCH_PX_S), keep constant x velocity and a smooth y curve
        (floor / glass reversal allowed), keep the blob size and - for streaks - the streak direction.
      * a tracklet becomes THE track after 3 hits at ball speed on a straight path outside the players (4
        when the third was only loosely on the prediction), or at once on its SECOND observation when it was born in a player's racket zone and leaves
        him faster than LAUNCH_PX_S (serve, smash, volley: one frame after it first appears - a velocity needs
        two points). Promotion seeds the Kalman filter with the tracklet's velocity and its points.
      * the confirmed track is a constant-acceleration cv2.KalmanFilter(6, 2) [x, y, vx, vy, ax, ay] with a
        parabola fit, bounce hypotheses and a gravity bound on the acceleration (`_gravity_clamp`); impacts
        re-open the velocity covariance. Behind the fence beam or a player's body it coasts on the predicted
        parabola for up to BRIDGE_FRAMES (0.30 s) and stays visible (hollow comet head, radar dot), elsewhere
        for COAST_FRAMES.
    Speed is measured on the court plane (homography, ground scale at the nearest player's depth), clamped to
    15-140 km/h and EMA-smoothed. Shots = a sharp change of the velocity vector (reversal or speed jump) at a
    player, or a net crossing right after the ball approached a player; elsewhere bounce / glass. Every shot is
    appended to `hit_log` (seq, ts, x, y) for the slot manager to credit to a player."""
    POP_K = 4.0                    # weight of the blue-opponent term in the pop channel (P = 5 Y - 4 Y_swapped)
    POP_T = 18                     # rise of the pop channel (vs previous frames AND background) that marks a pixel
    BG_ALPHA, BG_EVERY = 0.06, 4   # running background of the pop channel: time constant ~1 s at 60 fps
    AREA_MIN, AREA_MAX = 5, 150    # px (pixel count): a 3 x 3 ball seen from a balcony .. a 25 px blur streak
    BLOB_MAX_SIDE = 48             # larger bounding boxes are limbs / shirts, never the ball
    STREAK_ELONG = 2.2             # longer than this = a motion-blur streak (must lie along its direction of travel)
    MAX_ELONG = 4.5
    MESH_CLOSE_EVERYWHERE = True
    CORE_W, CORE_H, CORE_TOP = 0.75, 1.11, -0.06   # masked body core: inner 75 % of the width, head (-6 %) -> 105 % down
    ANKLE_PAD = 0.12               # radius (share of the box height) masked around each ankle (white shoes, socks)
    FOOT_STRIP = (0.18, 0.06)      # no skeleton: rows (bottom - 18 % h .. bottom + 6 % h) masked full width + 8 %
    INBOX_HIDE_FRAMES = 2          # measured inside a player box this many frames in a row -> not a ball in flight
    YELLOW_KIT_T = 55.0            # shirt core min(R, G) - B above this = a yellow kit: the whole box is masked
    SHIRT_ROWS = (0.15, 0.50)      # rows of a player box (share of its height) sampled for the shirt colour
    KIT_PAD = (0.35, 0.10)         # ... widened by 35 % of the width / 10 % of the height (sleeves, racket reach)
    KIT_INBOX_W = 0.45             # a blob within this share of the width of a yellow-kit box still counts as body
    HOT_ALPHA, HOT_FRAC = 0.02, 0.15   # pixels popping in > 15 % of the last ~50 frames are static flicker (lamps, signs)
    FAR_CONFIRM_HITS = 5           # a far-court (above the net line) hypothesis needs 5 points before it is the ball
    FAR_BIRTH_MARGIN_PX = 10.0     # hypotheses never start higher than this above the far baseline row (a lob
                                   # rising from the court continues up there, a background player does not start)
    FAR_KIT_PAD = (0.35, 0.25)     # far players (tiny, behind the mesh): the whole box is masked, padded this much
    FAR_BODY_REACH = (0.5, 0.4)    # ... and a blob within this (x, y) share of the box height of one is body
    NEAR_NET_PX, FAR_NET_PX = 20.0, 30.0   # net displacement a hypothesis must show (near / far half) = a flight
    NO_BALL_R, NO_BALL_TTL_S = 36.0, 30.0  # vision referee: radius / lifetime of a "not the ball" spot
    BALL_CHROMA_MIN = 16.0         # mean(G) - mean(B) of a blob's own pixels: a padel ball is yellow-green, a white
                                   # shoe / sock / cap, a grey fence wire and the blue floor are not
    TOP_K = 6                      # candidates per frame handed to the tracklet linker
    MAX_TRACKLETS = 6
    LAUNCH_PX_S = 140.0            # slower than this is not a ball leaving a racket (nor a link at all)
    BOX_PAD_PX = 14.0              # every player box is masked 100 % plus this margin on all sides (at 720p)
    OPEN_RUN_MIN = 3               # consecutive frames completely outside all padded boxes before a track is shown
    TURN_MAX_DEG = 28.0            # direction change per frame a free-flying ball may show (unless it bounces)
    ISO_MARGIN = 20                # pop-channel contrast between a blob and the 3 px ring around it = isolated
    FIRST_LINK_PX_S = 2600.0       # fastest image speed a brand-new tracklet may link over
    BOUNCE_KEEP = 0.7              # speed kept by the reversed velocity component of a bounce hypothesis
    BRIDGE_FRAMES = 18             # frames (at 60 fps) a track is carried behind the fence beam / a player's body
    BRIDGE_S = BRIDGE_FRAMES / 60.0
    LOB_HEADROOM_PX = 140          # air above the court polygon inside the ROI (at 720p)
    GRAVITY_MS2 = 9.81
    TRAIL_LEN = 14                 # smoothed (x, y, t) positions of the comet trail
    COAST_FRAMES = 6
    MANEUVER_PX = 14.0             # innovation beyond this (and 35 % of the gate) = impact -> covariance reset
    SPEED_MIN_KMH, SPEED_MAX_KMH = 15.0, 140.0
    SPEED_EMA = 0.35
    EVENT_TTL = 0.45
    FAST_PX_S = 300.0
    CONFIRM_PX_S = 250.0           # a track is shown only once it has moved at ball speed
    BALL_TO_PLAYER = 0.10          # max ball diameter / height of the nearest player (ball 6.5 cm vs ~1.8 m)
    _K3 = np.ones((3, 3), np.uint8)

    def __init__(self):
        self.reset()

    def reset(self):
        """Full reset including court geometry (new calibration / new scene)."""
        self.H = None
        self.net_row = None                # image row of the net floor line at mid-court (far / near split)
        self.far_row = None                # image row of the far baseline at mid-court: nothing is born above it
        # Vision referee (Gemini / OpenAI): spots the cloud ruled "not the ball" are skipped for NO_BALL_TTL_S.
        self.no_ball_zones = []            # (x, y, radius, until_ts, label)
        self.ai_verdict = None             # {"ok", "what", "source", "t", "track_id"} newest cloud verdict
        self.ai_rejects = self.ai_confirms = 0
        self.chroma_rejects = 0            # blobs dropped by the yellow-green colour gate
        self.iso_rejects = 0               # blobs attached to something bright (arm, racket, shoe, sign)
        self._reject_req = None            # (label, source) set by the display loop, applied by the ball thread
        self.track_id = 0                  # bumps on every promotion: the referee audits each track once
        self.track_since = 0.0
        self.roi = None
        self.roi_rect = None
        self.frames = 0
        self.frames_visible = 0
        self.frames_measured = 0
        self.total_shots = 0
        self.hit_log = deque(maxlen=64)    # {"seq", "ts", "x", "y", "court_y"} per counted shot
        self._hit_seq = getattr(self, "_hit_seq", 0)       # monotonic across resets (consumers keep their place)
        self._buf = None                   # preallocated work images of the ROI crop (pop ring, masks, background)
        self._ri, self._rn = 0, 0          # ring index of the newest pop image / number of valid ones
        self._roi_crop = None
        self.fence_band = None             # (top, bottom) rows of the foreground fence beam (set by the session)
        self.update_ms = 0.0               # EMA of the time one update() takes
        self.reset_track()

    def reset_track(self):
        """Forget the current ball track and motion history, keep the court geometry and session counters."""
        self.kf = None
        self._rn = 0                       # motion history is void (the background model is kept)
        self._tracklets = []               # tentative hypotheses (dicts, see _link)
        self.last_ts = None
        self.hits = 0
        self.misses = 0
        self.last_seen = 0.0
        self.pos = None
        self.court_pos = None
        self.trail = deque(maxlen=self.TRAIL_LEN)
        self.court_trail = deque(maxlen=25)
        self.speed_kmh = 0.0
        self._spd = deque(maxlen=5)
        self._spd_ema = None
        self.vel = (0.0, 0.0)
        self.shots = 0
        self._last_shot = 0.0
        self.visible = False
        self.coasting = False
        self._hidden = False               # coasting behind the fence beam / a player box right now
        self._inbox_run = 0                # consecutive measurements inside a player box (body clutter guard)
        self._meas_inbox = False
        self.slow_since = None
        self.suppress = []                 # (x, y, until_ts) spots where slow false tracks were dropped
        self._hist = deque(maxlen=12)      # measured (ts, x, y) of the current track
        self._last_event_t = 0.0
        self._track_end = None             # (ts, x, y, vx, vy) when the previous track was dropped
        self.events = deque(maxlen=8)      # (x, y, ts, kind) kind = hit | bounce | wall
        self.hitter = None
        self._vmax = 0.0
        self._approach = None              # (ts, x, y, half) last time the ball was at a player's racket
        self._half = None                  # confirmed court half of the ball: "far" | "near"
        self._half_cand, self._half_n = None, 0

    # ------------------------------------------------------------------ geometry
    def set_geometry(self, H_i2c, frame_shape):
        """Court-volume ROI: the court polygon plus the space above it (lobs / smashes)."""
        self.H = H_i2c
        h, w = frame_shape[:2]
        self.roi = None
        self.roi_rect = None
        self._roi_crop = None
        self._buf = None
        self._rn = 0
        self._tracklets = []
        if H_i2c is None:
            return
        try:
            H_c2i = CG.invert_homography_c2i(H_i2c)
            if H_c2i is not None:
                nl = CG.project_pts(H_c2i, [[0.0, NET_Y_M], [COURT_WIDTH_M, NET_Y_M]])
                self.net_row = float(np.mean(nl[:, 1])) if np.all(np.isfinite(nl)) else None
                bl = CG.project_pts(H_c2i, [[0.0, 0.0], [COURT_WIDTH_M, 0.0]])
                self.far_row = float(np.min(bl[:, 1])) if np.all(np.isfinite(bl)) else None
            if H_c2i is None:
                return
            pts_list = []
            for a, b in (((0.0, 0.0), (10.0, 0.0)), ((10.0, 0.0), (10.0, 20.0)),
                         ((10.0, 20.0), (0.0, 20.0)), ((0.0, 20.0), (0.0, 0.0))):
                seg = CG.sample_clipped_segment(H_c2i, a, b, frame_shape, steps=24)
                if seg is not None:
                    pts_list.append(seg)
            if not pts_list:
                return
            pts = np.vstack(pts_list)
            pts[:, 0] = np.clip(pts[:, 0], 0.01 * w, 0.99 * w)
            pts[:, 1] = np.clip(pts[:, 1], 0.0, 1.05 * h)
            up = pts.copy()
            up[:, 1] -= self.LOB_HEADROOM_PX * h / 720.0  # lob headroom above the court polygon
            hull = cv2.convexHull(np.vstack([pts, up]).astype(np.int32))
            roi = np.zeros((h, w), np.uint8)
            cv2.fillConvexPoly(roi, hull, 255)
            x, y, bw, bh = cv2.boundingRect(hull)
            x, y = max(0, x), max(0, y)
            self.roi = roi
            self.roi_rect = (x, y, min(w, x + bw), min(h, y + bh))
            self._roi_crop = np.ascontiguousarray(roi[y:min(h, y + bh), x:min(w, x + bw)])
        except Exception:
            self.roi = None
            self.roi_rect = None
            self._roi_crop = None

    def _px_to_m_scale(self, x, y):
        if self.H is None:
            return None
        try:
            a, b = cv2.perspectiveTransform(np.array([[[x, y], [x + 1.0, y]]], np.float32), self.H)[0]
            return float(np.linalg.norm(b - a))
        except cv2.error:
            return None

    # ------------------------------------------------------------------ filters
    def _kf_new(self, x, y):
        """Constant-acceleration filter [x, y, vx, vy, ax, ay]: gravity and perspective bend the image path,
        so the acceleration state keeps the predicted arc on the ball while it coasts through an occlusion."""
        kf = cv2.KalmanFilter(6, 2)
        kf.measurementMatrix = np.array([[1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0]], np.float32)
        kf.processNoiseCov = np.diag([2.0, 2.0, 900.0, 900.0, 6.4e5, 6.4e5]).astype(np.float32)
        kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 2.0
        kf.errorCovPost = np.diag([4.0, 4.0, 1e5, 1e5, 1e6, 1e6]).astype(np.float32)
        kf.statePost = np.array([[x], [y], [0], [0], [0], [0]], np.float32)
        kf.statePre = kf.statePost.copy()                 # correct() right after init needs a valid prior
        kf.errorCovPre = kf.errorCovPost.copy()
        return kf

    @staticmethod
    def _kf_transition(dt):
        h = 0.5 * dt * dt
        return np.array([[1, 0, dt, 0, h, 0], [0, 1, 0, dt, 0, h], [0, 0, 1, 0, dt, 0],
                         [0, 0, 0, 1, 0, dt], [0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 1]], np.float32)

    def _kf_maneuver(self, meas, ts):
        """Impact (racket / floor / glass): the old velocity + acceleration are void. Restart them from the
        last measured step so the filter leaves in the new direction on this very frame."""
        sp = self.kf.statePre.copy()
        if self._hist and 0.0 < ts - self._hist[-1][0] < 0.12:
            t0, x0, y0 = self._hist[-1]
            sp[2, 0] = (meas[0] - x0) / (ts - t0)
            sp[3, 0] = (meas[1] - y0) / (ts - t0)
        sp[4:, 0] = 0.0
        self.kf.statePre = sp
        P = self.kf.errorCovPre.copy()
        P[2:, :] = 0.0
        P[:, 2:] = 0.0
        P[2:, 2:] = np.diag([9e4, 9e4, 1e6, 1e6]).astype(np.float32)
        self.kf.errorCovPre = P

    def _parabola_pred(self, ts):
        """Ballistic prediction: x(t) linear, y(t) quadratic over the last <= 8 measurements (<= 0.3 s)."""
        pts = [p for p in self._hist if ts - p[0] < 0.3][-8:]
        if len(pts) < 5:
            return None
        a = np.array(pts, np.float64)
        t = a[:, 0] - a[-1, 0]
        try:
            px = np.polyfit(t, a[:, 1], 1)
            py = np.polyfit(t, a[:, 2], 2)
        except (np.linalg.LinAlgError, ValueError):
            return None
        res = np.sqrt(np.mean((np.polyval(px, t) - a[:, 1]) ** 2 + (np.polyval(py, t) - a[:, 2]) ** 2))
        if res > 6.0:
            return None                                   # not a clean flight (bounce / hit inside the window)
        tq = ts - a[-1, 0]
        return float(np.polyval(px, tq)), float(np.polyval(py, tq))

    def _gravity_clamp(self):
        """Gravity constraint of the flight model. Between impacts the only force on the ball is gravity, which
        in the image is a downward acceleration of at most g x (pixels per metre at the ball's depth); the
        constant-acceleration state is kept inside generous bounds around that, so a short track cannot
        extrapolate into an impossible curve while it coasts."""
        if self.kf is None or self.H is None:
            return
        st = self.kf.statePost
        scale = self._px_to_m_scale(float(st[0, 0]), float(st[1, 0]))
        if scale is None or not np.isfinite(scale) or scale <= 1e-6:
            return
        g_px = float(np.clip(self.GRAVITY_MS2 / scale, 150.0, 6000.0))
        ax, ay = float(st[4, 0]), float(st[5, 0])
        cax, cay = float(np.clip(ax, -g_px, g_px)), float(np.clip(ay, -g_px, 3.0 * g_px))
        if cax != ax or cay != ay:
            sp = st.copy()
            sp[4, 0], sp[5, 0] = cax, cay
            self.kf.statePost = sp

    def _hidden_budget(self, x, y, boxes):
        """Seconds a track may be carried on its predicted parabola at (x, y): BRIDGE_S behind the fence beam or
        a player's body, else 0 (then the short COAST_FRAMES budget applies)."""
        fb = self.fence_band
        if fb is not None and fb[0] - 4.0 <= y <= fb[1] + 4.0:
            return self.BRIDGE_S
        if any(b[0] - 10.0 <= x <= b[2] + 10.0 and b[1] - 10.0 <= y <= b[3] + 10.0 for b in boxes):
            return self.BRIDGE_S
        return 0.0

    @classmethod
    def _core_rect(cls, b):
        """Body core of a person box (x1, y1, x2, y2): the inner CORE_W of the width from CORE_TOP down to
        CORE_TOP + CORE_H (= 105 %: torso, legs, socks and shoes). Only the upper-outer arm / racket swing zone
        and the air above the head stay visible to the ball search."""
        bw, bh = float(b[2] - b[0]), float(b[3] - b[1])
        cx = 0.5 * float(b[0] + b[2])
        y1 = float(b[1]) + cls.CORE_TOP * bh
        return cx - 0.5 * cls.CORE_W * bw, y1, cx + 0.5 * cls.CORE_W * bw, y1 + cls.CORE_H * bh

    @classmethod
    def _yellow_kit(cls, crop, x0, y0, pb, cx1, cx2, bh):
        """True when the shirt core of this player box is ball-yellow (mean min(R, G) - B > YELLOW_KIT_T)."""
        ch, cw = crop.shape[:2]
        sy1 = int(max(0, pb[1] + cls.SHIRT_ROWS[0] * bh - y0))         # shirt rows, independent of the mask top
        sy2 = int(min(ch, pb[1] + cls.SHIRT_ROWS[1] * bh - y0))
        sx1, sx2 = int(max(0, cx1 - x0)), int(min(cw, cx2 - x0))
        if sy2 - sy1 < 3 or sx2 - sx1 < 3:
            return False
        sub = crop[sy1:sy2:2, sx1:sx2:2]
        rg = np.minimum(sub[..., 2], sub[..., 1]).astype(np.float32)
        return float(rg.mean() - sub[..., 0].astype(np.float32).mean()) > cls.YELLOW_KIT_T

    def _buffers(self, ch, cw):
        b = self._buf
        if b is None or b["shape"] != (ch, cw):
            def z():
                return np.zeros((ch, cw), np.uint8)
            b = {"shape": (ch, cw), "ring": [z(), z(), z()], "y": z(), "y2": z(), "d": z(), "k": z(), "m": z(),
                 "mc": z(), "bg": None, "bg8": z(), "hot": None, "hotm": z()}
            self._buf, self._ri, self._rn = b, 0, 0
        return b

    @staticmethod
    def _turn_deg(vx, vy, dx, dy):
        """Angle (degrees) between the velocity (vx, vy) and the step (dx, dy)."""
        n = math.hypot(vx, vy) * math.hypot(dx, dy)
        if n < 1e-9:
            return 0.0
        return math.degrees(math.acos(max(-1.0, min(1.0, (vx * dx + vy * dy) / n))))

    @staticmethod
    def _misalign(c, dx, dy):
        """|sin| of the angle between a streak's long axis and the direction (dx, dy); 0 for a short step."""
        n = math.hypot(dx, dy)
        return 0.0 if n < 2.0 else abs(c.ux * dy - c.uy * dx) / n

    # ------------------------------------------------------------------ player logic
    @staticmethod
    def _kp(kps, i, j):
        if kps is None or i >= len(kps) or kps[i] is None:
            return None
        k = kps[i]
        if len(k) <= j or k[j, 2] < KCONF:
            return None
        return float(k[j, 0]), float(k[j, 1])

    def _near_wrist(self, x, y, boxes, kps, frac=0.45):
        for i, b in enumerate(boxes):
            bh = max(1.0, b[3] - b[1])
            for j in (9, 10):
                p = self._kp(kps, i, j)
                if p is not None and math.hypot(x - p[0], y - p[1]) < min(frac * bh, 140.0):
                    return True
        return False

    def _near_player(self, x, y, boxes, kps):
        """Ball at a racket: near a wrist keypoint, or (no keypoints) in the upper part of a widened player box."""
        if self._near_wrist(x, y, boxes, kps, 0.55):
            return True
        for i, b in enumerate(boxes):
            if kps is not None and i < len(kps) and kps[i] is not None:
                continue
            bw, bh = b[2] - b[0], b[3] - b[1]
            if b[0] - 0.4 * bw <= x <= b[2] + 0.4 * bw and b[1] - 0.35 * bh <= y <= b[1] + 0.75 * bh:
                return True
        return False

    def _in_racket_zone(self, x, y, i, b, kps):
        """Upper body / racket swing zone of player i: around a wrist keypoint, or the widened upper 3/4 of the box."""
        bw, bh = max(1.0, b[2] - b[0]), max(1.0, b[3] - b[1])
        for j in (9, 10):
            p = self._kp(kps, i, j)
            if p is not None and math.hypot(x - p[0], y - p[1]) < min(0.55 * bh, 140.0):
                return True
        return b[0] - 0.45 * bw <= x <= b[2] + 0.45 * bw and b[1] - 0.40 * bh <= y <= b[1] + 0.75 * bh

    # ------------------------------------------------------------------ stage 1-3: micro-ball extractor
    def _extract(self, frame, roi_ok, boxes, kps, outsiders, ts, pred_dist, gate, fast):
        """Ball candidates of this frame (list of _BallCand, image coordinates). See the class docstring."""
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = self.roi_rect if roi_ok else (0, 0, w, h)
        crop = frame[y0:y1, x0:x1]
        ch, cw = crop.shape[:2]
        b = self._buffers(ch, cw)
        # ---- stage 1: pop channel, directional 3-frame difference AND background subtraction
        self._ri = (self._ri + 1) % 3
        pop = b["ring"][self._ri]
        ya = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY, dst=b["y"])
        yb = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY, dst=b["y2"])           # the same weights on swapped R / B
        cv2.addWeighted(ya, 1.0 + self.POP_K, yb, -self.POP_K, 0.0, dst=pop)
        if b["bg"] is None:
            b["bg"] = pop.astype(np.float32)
            np.copyto(b["bg8"], pop)
        elif self.frames % self.BG_EVERY == 0:
            cv2.accumulateWeighted(pop, b["bg"], self.BG_ALPHA)
            cv2.convertScaleAbs(b["bg"], dst=b["bg8"])
        self._rn = min(3, self._rn + 1)
        if self._rn < 3:
            return []
        p1, p2 = b["ring"][(self._ri - 1) % 3], b["ring"][(self._ri - 2) % 3]
        d = cv2.min(p1, p2, dst=b["d"])
        cv2.subtract(pop, d, dst=d)                       # max(P_t - P_t-1, P_t - P_t-2), rises only
        k = cv2.subtract(pop, b["bg8"], dst=b["k"])       # rise over the background
        cv2.min(d, k, dst=d)                              # strength image
        m = cv2.threshold(d, self.POP_T, 255, cv2.THRESH_BINARY, dst=b["m"])[1]
        if roi_ok and self._roi_crop is not None and self._roi_crop.shape == m.shape:
            cv2.bitwise_and(m, self._roi_crop, dst=m)
        # ---- static flicker suppression: LED lamps, the lit "-4" signs and glass highlights seen through the
        # mesh pop again and again at the same spot; a ball never does. Pixels that popped in more than
        # HOT_FRAC of the last ~1 / HOT_ALPHA frames are masked (dilated), permanently while they keep flickering.
        if b["hot"] is None:
            b["hot"] = np.zeros((ch, cw), np.float32)
        cv2.accumulateWeighted(m, b["hot"], self.HOT_ALPHA)
        hot = cv2.threshold(b["hot"], 255.0 * self.HOT_FRAC, 255.0, cv2.THRESH_BINARY_INV)[1]
        cv2.convertScaleAbs(hot, dst=b["hotm"])
        cv2.erode(b["hotm"], self._K3, dst=b["hotm"], iterations=2)      # = dilate the hot spots by 2 px
        cv2.bitwise_and(m, b["hotm"], dst=m)
        info = []
        for i, pb in enumerate(boxes):                    # body cores + feet out; only the racket swing zone stays
            cx1, cy1, cx2, cy2 = self._core_rect(pb)
            bw, bh = max(1.0, float(pb[2] - pb[0])), max(1.0, float(pb[3] - pb[1]))
            yellow = self._yellow_kit(crop, x0, y0, pb, cx1, cx2, bh)
            farbox = self.net_row is not None and float(pb[3]) < self.net_row + 0.1 * bh
            # 100 % of every player box plus BOX_PAD_PX on all sides (head, hands, swinging arms, torso, legs,
            # shoes). A far player (tiny behind the mesh) and a yellow kit (the ball's own colour) get wider pads.
            pad = self.BOX_PAD_PX * (h / 720.0)
            px_pad, py_pad = pad, pad
            if farbox:
                px_pad, py_pad = max(pad, self.FAR_KIT_PAD[0] * bw), max(pad, self.FAR_KIT_PAD[1] * bh)
            elif yellow:
                px_pad, py_pad = max(pad, self.KIT_PAD[0] * bw), max(pad, self.KIT_PAD[1] * bh)
            cv2.rectangle(m, (int(pb[0] - px_pad - x0), int(pb[1] - py_pad - y0)),
                          (int(pb[2] + px_pad - x0), int(pb[3] + py_pad - y0)), 0, -1)
            ankles = [p for p in (self._kp(kps, i, 15), self._kp(kps, i, 16)) if p is not None]
            if ankles:                                    # padded discs on both feet: white shoes / socks
                r = int(max(8.0, self.ANKLE_PAD * bh))
                for ax, ay in ankles:
                    cv2.circle(m, (int(ax - x0), int(ay - y0)), r, 0, -1)
            else:                                         # no skeleton: the whole foot strip, a little wider than the box
                up, down = self.FOOT_STRIP
                cv2.rectangle(m, (int(pb[0] - 0.08 * bw - x0), int(pb[3] - up * bh - y0)),
                              (int(pb[2] + 0.08 * bw - x0), int(pb[3] + down * bh - y0)), 0, -1)
            info.append((float(pb[0]), float(pb[1]), float(pb[2]), float(pb[3]), bw, bh, ankles, yellow, farbox,
                         px_pad, py_pad))
        # ---- stage 2: fence-mesh bridging
        fb = self.fence_band
        if self.MESH_CLOSE_EVERYWHERE or fb is None:
            m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, self._K3, dst=b["mc"])
        else:
            r0, r1 = max(0, int(fb[0]) - 8 - y0), min(ch, int(fb[1]) + 9 - y0)
            if r1 - r0 >= 3:
                m[r0:r1] = cv2.morphologyEx(m[r0:r1], cv2.MORPH_CLOSE, self._K3)
        # ---- stage 3: micro blobs and motion streaks
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(cnts) > 300:
            return []                                     # exposure step / camera bump: no usable frame
        out = []
        side = self.BLOB_MAX_SIDE
        for c in cnts:
            bx, by, bw, bh = cv2.boundingRect(c)
            if bw > side or bh > side:
                continue
            area = cv2.countNonZero(m[by:by + bh, bx:bx + bw])
            if area < self.AREA_MIN or area > self.AREA_MAX:
                continue
            ux, uy = (1.0, 0.0) if bw >= bh else (0.0, 1.0)
            long_s, short_s = float(max(bw, bh)), float(min(bw, bh))
            if long_s >= 6.0 and len(c) >= 4:             # a diagonal streak: measure it along its own axis
                pts4 = cv2.boxPoints(cv2.minAreaRect(c))
                e1, e2 = pts4[1] - pts4[0], pts4[2] - pts4[1]
                l1, l2 = float(math.hypot(e1[0], e1[1])), float(math.hypot(e2[0], e2[1]))
                ax, la, lb = (e1, l1, l2) if l1 >= l2 else (e2, l2, l1)
                if la > 1e-3:
                    long_s, short_s, ux, uy = la + 1.0, lb + 1.0, float(ax[0]) / la, float(ax[1]) / la
            elong = long_s / max(1.0, short_s)
            if elong > self.MAX_ELONG + 0.4 or area < 0.38 * long_s * short_s:
                continue                                  # too thin (a moving edge) / ragged (limb, clothing)
            on = m[by:by + bh, bx:bx + bw] > 0
            # Colour gate on compact blobs only: a motion-blurred streak is mostly floor colour per pixel, a
            # compact blob (slow ball, shoe, cap, wire glint) shows its own colour.
            if elong <= self.STREAK_ELONG and on.any():
                px = crop[by:by + bh, bx:bx + bw][on]
                if float(px[:, 1].mean()) - float(px[:, 0].mean()) < self.BALL_CHROMA_MIN:
                    self.chroma_rejects += 1
                    continue                              # white / grey / blue: shoe, sock, cap, wire, floor
            if on.any():
                # Isolation ring: a free ball sits in an empty dark / blue surround; a blob attached to an arm,
                # a racket, a shoe or a lit sign has a bright ring (pop channel) right around it.
                rx1, ry1, rx2, ry2 = max(0, bx - 3), max(0, by - 3), min(cw, bx + bw + 3), min(ch, by + bh + 3)
                roi = pop[ry1:ry2, rx1:rx2]
                blob = pop[by:by + bh, bx:bx + bw][on]
                ring_n = roi.size - int(on.sum())
                if ring_n > 0:
                    ring_mean = (float(roi.sum()) - float(blob.sum())) / ring_n
                    if ring_mean > float(blob.mean()) - self.ISO_MARGIN:
                        self.iso_rejects += 1
                        continue
            cx, cy = x0 + bx + bw / 2.0, y0 + by + bh / 2.0
            near = pred_dist(cx, cy) < gate
            if any(o[0] - 6 <= cx <= o[2] + 6 and o[1] - 6 <= cy <= o[3] + 6 for o in outsiders):
                continue                                  # spectator / neighbouring-court player
            if self.suppress and not (near and fast) and \
                    any(math.hypot(cx - zx, cy - zy) < 28 and ts < zt for zx, zy, zt in self.suppress):
                continue                                  # learned static / slow false-positive spot
            if self.no_ball_zones and \
                    any(math.hypot(cx - zx, cy - zy) < zr and ts < zt for zx, zy, zr, zt, _ in self.no_ball_zones):
                continue                                  # the vision referee ruled this spot is not the ball
            inbox = shoe = zone = False
            box = None
            skip = False
            for i, (px1, py1, px2, py2, pw, ph, ankles, yellow, farbox, px_pad, py_pad) in enumerate(info):
                dx = max(px1 - cx, 0.0, cx - px2)
                dy = max(py1 - cy, 0.0, cy - py2)
                if dx <= px_pad + 2.0 and dy <= py_pad + 2.0:
                    inbox = True                          # inside or within 14 px of a player box = body
                if dx > 0.5 * ph or dy > 0.5 * ph:
                    continue
                if elong <= self.STREAK_ELONG and math.sqrt(4.0 * area / math.pi) > max(7.0, self.BALL_TO_PLAYER * ph):
                    skip = True                           # too big for a ball at this player's depth (head, hand)
                    break
                mx = self.KIT_INBOX_W if yellow else 0.1  # a yellow sleeve / racket arm is body, not a ball
                if px1 - mx * pw <= cx <= px2 + mx * pw and py1 - 0.05 * ph <= cy <= py2 + 0.05 * ph:
                    inbox = True
                if farbox and dx < self.FAR_BODY_REACH[0] * ph and dy < self.FAR_BODY_REACH[1] * ph:
                    inbox = True                          # within half a body height of a far player = body
                if ankles:
                    if any(math.hypot(cx - p[0], cy - p[1]) < max(10.0, 0.11 * ph) for p in ankles):
                        shoe = True
                elif px1 - 10 <= cx <= px2 + 10 and py2 - 0.22 * ph <= cy <= py2 + 10:
                    shoe = True
                if not zone and self._in_racket_zone(cx, cy, i, boxes[i], kps):
                    zone, box = True, (px1, py1, px2, py2)
            if skip:
                continue
            q = float(d[by:by + bh, bx:bx + bw].max()) / 255.0 + (0.0 if inbox else 0.6) + 0.2 / elong
            out.append(_BallCand(cx, cy, float(area), elong, ux, uy, q, inbox, shoe, zone, box,
                                 far=self.net_row is not None and cy < self.net_row))
        return out

    def _rescue(self, pred, r, boxes):
        """Slow ball near the apex of a lob: it barely moves from frame to frame, but it still stands out from
        the background. The blob nearest to the predicted point inside a small window, or None."""
        b = self._buf
        if b is None or self._rn < 3:
            return None
        x0, y0 = (self.roi_rect[0], self.roi_rect[1]) if self._roi_crop is not None and \
            self._roi_crop.shape == b["shape"] else (0, 0)
        ch, cw = b["shape"]
        wx1, wy1 = int(max(0, pred[0] - x0 - r)), int(max(0, pred[1] - y0 - r))
        wx2, wy2 = int(min(cw, pred[0] - x0 + r)), int(min(ch, pred[1] - y0 + r))
        if wx2 - wx1 < 5 or wy2 - wy1 < 5:
            return None
        win = cv2.threshold(b["k"][wy1:wy2, wx1:wx2], self.POP_T, 255, cv2.THRESH_BINARY)[1]
        if self._roi_crop is not None and self._roi_crop.shape == b["shape"]:
            win = cv2.bitwise_and(win, self._roi_crop[wy1:wy2, wx1:wx2])
        cnts, _ = cv2.findContours(win, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best = None
        for c in cnts[:40]:
            bx, by, bw, bh = cv2.boundingRect(c)
            area = cv2.countNonZero(win[by:by + bh, bx:bx + bw])
            if not (self.AREA_MIN <= area <= self.AREA_MAX) or max(bw, bh) > 3.0 * min(bw, bh) + 1:
                continue
            cx, cy = x0 + wx1 + bx + bw / 2.0, y0 + wy1 + by + bh / 2.0
            if any(pb[0] <= cx <= pb[2] and pb[1] <= cy <= pb[3] for pb in boxes):
                continue                                  # on a player: not a rescue, that is his body
            dist = math.hypot(cx - pred[0], cy - pred[1])
            if dist < r and (best is None or dist < best[0]):
                best = (dist, cx, cy)
        return None if best is None else (best[1], best[2])

    # ------------------------------------------------------------------ association: confirmed track
    def _associate(self, cands, pred_dist, gate, fast):
        """The candidate that best continues the confirmed track (kinematic distance to the Kalman / parabola /
        bounce predictions, streak direction, body clutter penalty), or None."""
        best = None
        last = self.pos
        for c in cands:
            dist = pred_dist(c.x, c.y)
            if dist >= gate:
                continue
            if c.shoe and not (fast and dist < 0.5 * gate):
                continue
            if c.inbox and not fast and dist > 0.6 * gate:
                continue                                  # body clutter only right on the predicted path
            cost = dist / gate + (0.15 if c.inbox else 0.0)
            if c.elong > self.STREAK_ELONG and last is not None:
                mis = self._misalign(c, c.x - last[0], c.y - last[1])
                if mis > 0.8 and c.elong > 3.0:
                    continue                              # a streak across the direction of flight is not the ball
                cost += 0.4 * mis
            if best is None or cost < best[0]:
                best = (cost, c)
        if best is None:
            return None
        best[1].used = True
        self._meas_inbox = bool(best[1].inbox)
        return best[1].x, best[1].y

    # ------------------------------------------------------------------ multi-hypothesis tracklet linker
    def _link(self, cands, ts):
        """Advance the tentative tracklets with the TOP_K best candidates the confirmed track did not take, and
        start new ones. A tracklet is a dict: pts [(ts, x, y)], vx, vy, hits, misses, vmax, area, axis of its
        last streak, inbox (last point inside a player box), zone_box (player box whose racket zone it was born
        in) and boost (racket launch recognised)."""
        free = sorted((c for c in cands if not c.used), key=lambda c: -c.q)[:self.TOP_K]
        trs = self._tracklets
        trs.sort(key=lambda t: -t["hits"])
        for tr in trs:
            t_l, x_l, y_l = tr["pts"][-1]
            dtt = ts - t_l
            if dtt <= 0:
                continue
            best = None
            for c in free:
                if c.used:
                    continue
                dx, dy = c.x - x_l, c.y - y_l
                dist = math.hypot(dx, dy)
                if dist < self.LAUNCH_PX_S * dtt or dist > self.FIRST_LINK_PX_S * dtt + 6.0:
                    continue                              # a ball in play moves, and does not teleport
                if not (0.2 * tr["area"] <= c.area <= 5.0 * tr["area"]):
                    continue
                if tr["hits"] >= 2 and dist > 4.0 and math.hypot(tr["vx"], tr["vy"]) > 1e-6:
                    vx0, vy0 = tr["vx"], tr["vy"]
                    turn = min(self._turn_deg(vx0, vy0, dx, dy),             # straight on ...
                               self._turn_deg(vx0, -vy0, dx, dy),            # ... or a floor bounce ...
                               self._turn_deg(-vx0, vy0, dx, dy))            # ... or a glass bounce
                    if turn > self.TURN_MAX_DEG:
                        continue                          # a ball does not zig-zag: an arm or a racket does
                cost, tight = 0.0, False
                if c.elong > self.STREAK_ELONG:           # a streak points along its own flight
                    mis = self._misalign(c, dx, dy)
                    if mis > 0.8 and c.elong > 3.0:
                        continue
                    cost += 0.4 * mis
                if tr["hits"] == 1:
                    cost += 0.3 * dist / (self.FIRST_LINK_PX_S * dtt + 6.0)
                else:
                    vx, vy = tr["vx"], tr["vy"]
                    g = max(8.0, 0.35 * math.hypot(vx, vy) * dtt + 5.0)
                    # constant x velocity + smooth y curve (gravity bends it by a fraction of a pixel per frame)
                    e = math.hypot(c.x - (x_l + vx * dtt), c.y - (y_l + vy * dtt))
                    tight = e <= max(3.0, 0.15 * dist)    # right on the ballistic prediction
                    if tr["hits"] >= 3:                   # a supported hypothesis may also bounce: floor / glass
                        eb = min(math.hypot(c.x - (x_l + vx * dtt), c.y - (y_l - self.BOUNCE_KEEP * vy * dtt)),
                                 math.hypot(c.x - (x_l - self.BOUNCE_KEEP * vx * dtt), c.y - (y_l + vy * dtt)))
                        e = min(e, eb + 0.3 * g)
                    if e > g:
                        continue
                    cost += e / g
                if best is None or cost < best[0]:
                    best = (cost, c, dx / dtt, dy / dtt, tight)
            if best is None:
                tr["misses"] += 1
                continue
            _, c, nvx, nvy, tr["tight"] = best
            c.used = True
            if tr["hits"] >= 2:
                nvx, nvy = 0.5 * (nvx + tr["vx"]), 0.5 * (nvy + tr["vy"])
            tr["vx"], tr["vy"] = nvx, nvy
            tr["pts"].append((ts, c.x, c.y))
            tr["hits"] += 1
            tr["misses"] = 0
            tr["area"] = 0.5 * (tr["area"] + c.area)
            tr["inbox"] = c.inbox
            tr["inbox_run"] = tr.get("inbox_run", 0) + 1 if c.inbox else 0
            tr["open"] = tr.get("open", 0) + (0 if c.inbox else 1)
            tr["open_run"] = 0 if c.inbox else tr.get("open_run", 0) + 1
            tr["vmax"] = max(tr["vmax"], math.hypot(nvx, nvy))
            self._launch_check(tr)
        trs = [t for t in trs if t["misses"] <= (1 if t["hits"] < 3 else 3)]
        for c in free:
            if c.used or c.shoe or (c.far and c.inbox):
                continue                                  # far half: a hypothesis only starts clear of the bodies
            if self.far_row is not None and c.y < self.far_row - self.FAR_BIRTH_MARGIN_PX:
                continue                                  # above the far baseline = the adjacent court / spectators
            if len(trs) >= self.MAX_TRACKLETS:
                weak = min(range(len(trs)), key=lambda i: (trs[i]["hits"], -trs[i]["misses"]))
                if trs[weak]["hits"] > 1:
                    break                                 # every hypothesis already has support: keep them
                trs.pop(weak)
            trs.append({"pts": [(ts, c.x, c.y)], "vx": 0.0, "vy": 0.0, "hits": 1, "misses": 0, "vmax": 0.0,
                        "area": c.area, "inbox": c.inbox, "zone_box": c.box if c.zone else None, "boost": False,
                        "tight": False, "inbox_run": 1 if c.inbox else 0, "open": 0 if c.inbox else 1,
                        "open_run": 0 if c.inbox else 1})
        self._tracklets = trs

    def _launch_check(self, tr):
        """Racket launch / hit boost: a tracklet born in a player's racket zone that leaves that player faster
        than LAUNCH_PX_S is a serve, smash or volley - it is confirmed on this (its second) observation."""
        zb = tr["zone_box"]
        if tr["boost"] or zb is None or tr["hits"] < 2:
            return
        vx, vy = tr["vx"], tr["vy"]
        sp = math.hypot(vx, vy)
        if sp < self.LAUNCH_PX_S:
            return
        pcx, pcy = 0.5 * (zb[0] + zb[2]), 0.5 * (zb[1] + zb[3])
        _, xb, yb = tr["pts"][0]
        _, x, y = tr["pts"][-1]
        r0, r1 = math.hypot(xb - pcx, yb - pcy), math.hypot(x - pcx, y - pcy)
        away = ((x - pcx) * vx + (y - pcy) * vy) / max(1.0, r1)
        # Clear of every body box as the players stand NOW (a blob riding on a moving player stays inside his
        # box and is a limb, however fast it "moves"), and farther from the hitter than where it was born.
        if not tr["inbox"] and r1 > r0 + max(3.0, 0.08 * (zb[2] - zb[0])) and away > 0.5 * sp:
            tr["boost"] = True

    def _best_tracklet(self, dt):
        """The tracklet that deserves to be THE track right now, or None. `dt` = current frame period."""
        best = None
        for tr in self._tracklets:
            if tr["misses"]:
                continue                                  # must have been seen on this very frame
            # Open-court flight requirement: a hypothesis that stays inside a player's box for 2+ frames is a
            # limb / shoe, and a ball has to be seen out in the open (twice; once right after a racket launch).
            if tr.get("inbox_run", 0) >= self.INBOX_HIDE_FRAMES or tr.get("open", 0) < (1 if tr["boost"] else 2):
                continue
            if tr.get("open_run", 0) < self.OPEN_RUN_MIN:
                continue                                  # free-flight proof: 3 consecutive frames clear of every body
            if not tr["boost"]:
                far = self.net_row is not None and tr["pts"][-1][2] < self.net_row
                need = self.FAR_CONFIRM_HITS if far else 3
                if tr["hits"] < need or tr["vmax"] < self.CONFIRM_PX_S or tr["inbox"]:
                    continue                              # (behind the mesh 5 points rule out grid / body flicker)
                if tr["hits"] == 3 and not tr["tight"]:
                    continue                              # a loose third point needs a fourth (random clutter)
                pts = tr["pts"]
                n = min(len(pts), 4)
                if pts[-1][0] - pts[-n][0] > (n - 1) * 1.3 * dt + 1e-4:
                    continue                              # the deciding points must be on consecutive frames
                path = sum(math.hypot(pts[i][1] - pts[i - 1][1], pts[i][2] - pts[i - 1][2]) for i in range(1, len(pts)))
                net = math.hypot(pts[-1][1] - pts[0][1], pts[-1][2] - pts[0][2])
                if net < (self.FAR_NET_PX if far else self.NEAR_NET_PX) or net < 0.8 * path:
                    continue                              # jitter on the spot, not a flight
            key = (tr["boost"], tr["hits"], tr["vmax"])
            if best is None or key > best[0]:
                best = (key, tr)
        return None if best is None else best[1]

    def _promote(self, tr, ts, boxes):
        """A tracklet becomes the confirmed track: the Kalman filter starts with its position AND velocity, the
        comet trail and the event history with its points - the ball is on screen on this very frame."""
        if self.kf is not None and self.hits >= 3:
            self._end_track(ts)
        self._tracklets = [t for t in self._tracklets if t is not tr]
        _, x, y = tr["pts"][-1]
        vx, vy = tr["vx"], tr["vy"]
        kf = self._kf_new(x, y)
        kf.statePost = np.array([[x], [y], [vx], [vy], [0], [0]], np.float32)
        kf.statePre = kf.statePost.copy()
        kf.errorCovPost = np.diag([4.0, 4.0, 2.5e4, 2.5e4, 1e6, 1e6]).astype(np.float32)
        kf.errorCovPre = kf.errorCovPost.copy()
        self.kf, self.hits, self.misses = kf, 3, 0
        self.track_id += 1
        self.track_since = ts
        self.trail.clear()
        self.court_trail.clear()
        self._hist.clear()
        for t, px, py in tr["pts"][-self.TRAIL_LEN:]:
            self.trail.append((px, py, t))
            self._hist.append((t, px, py))
        self.slow_since = None
        self._vmax = max(tr["vmax"], self.CONFIRM_PX_S if tr["boost"] else 0.0)
        self._inbox_run = int(tr.get("inbox_run", 0))
        self.coasting = self._hidden = False
        self.last_seen = ts
        self.pos = (x, y)
        self.vel = (vx, vy)
        self.frames_measured += 1
        self._update_speed(self.pos, vx, vy, boxes)
        self._update_court(self.pos, boxes)
        self._update_half(ts)

    # ------------------------------------------------------------------ main step
    # ------------------------------------------------------------------ vision referee hooks
    def request_reject(self, label, source="AI"):
        """Display loop: the cloud referee ruled the current track is not the ball (applied on the next step)."""
        self._reject_req = (str(label or "not a ball")[:40], str(source))

    def confirm_track(self, label, source="AI", ts=None):
        self.ai_confirms += 1
        self.ai_verdict = {"ok": True, "what": str(label or "ball")[:40], "source": source,
                           "t": time.time() if ts is None else ts, "track_id": self.track_id}

    def _apply_reject(self, ts, label, source):
        """Forget the track, remember its spot (and its last trail points) as a no-ball zone."""
        pts = []
        if self.pos is not None:
            pts.append(self.pos)
        pts += [(x, y) for x, y, _ in list(self.trail)[-6::2]]
        for x, y in pts[:4]:
            self.no_ball_zones.append((float(x), float(y), self.NO_BALL_R, ts + self.NO_BALL_TTL_S, label))
        self.no_ball_zones = [z for z in self.no_ball_zones if z[3] > ts][-24:]
        self.ai_rejects += 1
        self.ai_verdict = {"ok": False, "what": label, "source": source, "t": ts, "track_id": self.track_id}
        if self.kf is not None:
            self._end_track(ts)
        self.kf, self.hits, self.misses = None, 0, 0
        self._tracklets = []
        self.trail.clear()
        self._hist.clear()
        self.visible = self.coasting = self._hidden = False

    def update(self, frame, ts, player_boxes=(), yolo_balls=(), keypoints=None, det_ts=None):
        t_start = time.perf_counter()
        self.frames += 1
        req = self._reject_req
        if req is not None:
            self._reject_req = None
            self._apply_reject(ts, *req)
        h, w = frame.shape[:2]
        boxes = [np.asarray(b, np.float32) for b in (player_boxes if player_boxes is not None else [])]
        kps = keypoints if keypoints is not None and len(keypoints) == len(boxes) else None
        roi_ok = self.roi_rect is not None and self.roi is not None and self.roi.shape == (h, w)
        dt = 1 / 30.0 if self.last_ts is None else float(np.clip(ts - self.last_ts, 1 / 240.0, 0.5))
        self.last_ts = ts

        tracking = self.kf is not None
        preds = []
        if tracking:
            s0 = self.kf.statePost
            lx, ly, lvx, lvy = float(s0[0, 0]), float(s0[1, 0]), float(s0[2, 0]), float(s0[3, 0])
            self.kf.transitionMatrix = self._kf_transition(dt)
            p = self.kf.predict()
            preds.append((float(p[0, 0]), float(p[1, 0])))
            par = self._parabola_pred(ts)
            if par is not None:
                preds.append(par)
            main_pred = preds[-1]
            if self.hits >= 3 and math.hypot(lvx, lvy) > self.LAUNCH_PX_S:
                # bounce reversal: the floor (or a racket) turns vy around, the back / side glass turns vx
                preds.append((lx + lvx * dt, ly - self.BOUNCE_KEEP * lvy * dt))
                preds.append((lx - self.BOUNCE_KEEP * lvx * dt, ly + lvy * dt))
        gate_base = min(260.0, 30.0 + 1600.0 * dt)
        gate = gate_base * (1.0 + 0.35 * min(self.misses, 8))
        fast = self._track_speed() > self.FAST_PX_S

        def pred_dist(cx, cy):
            return min((math.hypot(cx - px, cy - py) for px, py in preds), default=1e9)

        outsiders = []
        if self.H is not None and boxes:
            try:
                feet = np.array([[[(b[0] + b[2]) / 2.0, b[3]] for b in boxes]], np.float32)
                for b, g in zip(boxes, cv2.perspectiveTransform(feet, self.H)[0]):
                    if not (-0.6 <= g[0] <= COURT_WIDTH_M + 0.6 and -0.6 <= g[1] <= COURT_LENGTH_M + 0.6):
                        outsiders.append(b)
            except cv2.error:
                pass

        cands = self._extract(frame, roi_ok, boxes, kps, outsiders, ts, pred_dist, gate, fast)
        if det_ts is None or abs(ts - det_ts) < 0.02:
            for b in (yolo_balls if yolo_balls is not None else []):
                cx, cy = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
                if self.roi is not None and self.roi.shape == (h, w) and \
                        not (0 <= int(cy) < h and 0 <= int(cx) < w and self.roi[int(cy), int(cx)]):
                    continue                              # sports ball outside the 3D court volume
                cands.append(_BallCand(float(cx), float(cy), 40.0, q=2.0))

        # ---------------------------------------------------------- association
        meas = None
        self._meas_inbox = False
        if tracking:
            meas = self._associate(cands, pred_dist, gate, fast)
            if meas is None and self.hits >= 3:           # slow ball near the apex: background contrast only
                meas = self._rescue(main_pred, 0.6 * gate + 6.0, boxes)
        self._link(cands, ts)
        promoted = False
        if meas is None:
            tr = self._best_tracklet(dt)
            if tr is not None and (self.kf is None or self.hits < 3 or self.misses >= 1 or tr["boost"]):
                self._promote(tr, ts, boxes)
                promoted = True

        if promoted:
            pass
        elif meas is not None:
            if self.hits >= 4:
                pre = self.kf.statePre
                if math.hypot(meas[0] - float(pre[0, 0]), meas[1] - float(pre[1, 0])) > \
                        max(self.MANEUVER_PX, 0.35 * gate_base):
                    self._kf_maneuver(meas, ts)           # bounce / hit: snap to the new direction
            st = self.kf.correct(np.array([[meas[0]], [meas[1]]], np.float32))
            self.hits += 1
            self.misses = 0
            self.coasting = False
            self._hidden = False
            self._inbox_run = self._inbox_run + 1 if self._meas_inbox else 0
            if self.hits >= 4:
                self._gravity_clamp()
            self.last_seen = ts
            self.pos = meas
            self.frames_measured += 1
            vx, vy = float(st[2, 0]), float(st[3, 0])
            self.vel = (vx, vy)
            self._hist.append((ts, meas[0], meas[1]))
            if self.hits >= 3:
                self._vmax = max(self._vmax, math.hypot(vx, vy))
            # a padel ball in play is never slow for long: drop tracks that crawl (shoes, debris, resting ball)
            if self.hits >= 3 and math.hypot(vx, vy) < 150:
                self.slow_since = self.slow_since or ts
            else:
                self.slow_since = None
            if self.slow_since and ts - self.slow_since > 0.4:
                self.suppress = [z for z in self.suppress if z[2] > ts][-30:] + [(meas[0], meas[1], ts + 10.0)]
                self.kf, self.hits, self.slow_since = None, 0, None
                self.trail.clear()
                self._hist.clear()
                self.visible = False
                return False
            if self._inbox_run < self.INBOX_HIDE_FRAMES:  # a comet is never drawn across a body / shoe
                self.trail.append((float(st[0, 0]), float(st[1, 0]), ts))     # Kalman-smoothed comet point
            self._update_speed(meas, vx, vy, boxes)
            self._update_court(meas, boxes)
            self._update_half(ts)
            if self._near_player(meas[0], meas[1], boxes, kps):
                self._approach = (ts, meas[0], meas[1], self._half)
            if self.hits == 4:
                self._new_track_event(ts, boxes, kps)
            self._detect_event(ts, boxes, kps)
        elif self.kf is not None:
            self.misses += 1
            sp0 = self.kf.statePost
            budget = self._hidden_budget(float(sp0[0, 0]), float(sp0[1, 0]), boxes) if self.hits >= 3 else 0.0
            # A coast that began behind the beam / a body keeps the bridge budget until the ball is seen again:
            # the predicted parabola may drift a few pixels out of the band while nothing is measured.
            self._hidden = self.hits >= 3 and (budget > 0.0 or (self._hidden and self.misses > 1))
            if self.hits < 3 or (ts - self.last_seen > self.BRIDGE_S if self._hidden else
                                 (self.misses > self.COAST_FRAMES or ts - self.last_seen > 0.35)):
                self._end_track(ts)
            else:                                         # carried on the predicted parabola through the occlusion
                st = self.kf.statePost
                self.pos = (float(st[0, 0]), float(st[1, 0]))
                self.coasting = True
                px, py = int(self.pos[0]), int(self.pos[1])
                inside = 0 <= px < w and 0 <= py < h
                if inside and self.roi is not None and self.roi.shape == (h, w) and not self.roi[py, px] \
                        and float(st[3, 0]) > 0:
                    # Falling out of the court volume while hidden = the floor: reflect the vertical velocity.
                    sp = st.copy()
                    sp[3, 0] *= -0.7
                    self.kf.statePost = sp
                if inside:
                    self.trail.append((self.pos[0], self.pos[1], ts))
                    self._update_court(self.pos, boxes)
                else:
                    self._end_track(ts)
        if ts - self.last_seen > 4.0 and self.shots:
            self.shots = 0                                # ball gone for a while -> next rally
        self.visible = (self.kf is not None and self.hits >= 3
                        and (self.misses <= self.COAST_FRAMES or self._hidden)
                        and self.slow_since is None and self._vmax >= self.CONFIRM_PX_S
                        and self._inbox_run < self.INBOX_HIDE_FRAMES)
        if self.visible:
            self.frames_visible += 1
        elif ts - self.last_seen > 0.5:
            self.trail.clear()
            self.coasting = False
        used = (time.perf_counter() - t_start) * 1000.0
        self.update_ms = used if not self.update_ms else 0.9 * self.update_ms + 0.1 * used
        return self.visible

    # ------------------------------------------------------------------ events / metrics
    def _end_track(self, ts):
        if self.kf is not None and self.hits >= 3 and self.pos is not None:
            self._track_end = (ts, self.pos[0], self.pos[1], self.vel[0], self.vel[1])
        self.kf, self.hits, self.misses = None, 0, 0
        self.coasting = False
        self._hidden = False
        self._hist.clear()

    def _classify(self, x, y, v_in, v_out, boxes, kps):
        if self._near_player(x, y, boxes, kps):
            return "hit"
        return "bounce" if v_in[1] > 0 > v_out[1] else "wall"

    def _add_event(self, x, y, ts, kind):
        if ts - self._last_event_t < 0.25:
            return
        self._last_event_t = ts
        self.events.append((float(x), float(y), ts, kind))
        if kind == "hit":
            self._register_shot(ts, x, y)

    def _detect_event(self, ts, boxes, kps):
        """Sharp change of the velocity vector inside one track (the dv peak of an impact): a reversal /
        > ~70 deg turn anywhere, or a speed jump (ball leaves much faster than it arrived) at a player."""
        if len(self._hist) < 7:
            return
        a = np.array(list(self._hist)[-7:], np.float64)
        dt1, dt2 = a[3, 0] - a[0, 0], a[6, 0] - a[3, 0]
        if dt1 <= 0 or dt2 <= 0:
            return
        v1, v2 = (a[3, 1:] - a[0, 1:]) / dt1, (a[6, 1:] - a[3, 1:]) / dt2
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        x, y = a[3, 1], a[3, 2]
        if min(n1, n2) >= 120 and float(np.dot(v1, v2)) / (n1 * n2) <= 0.35:
            kind = self._classify(x, y, v1, v2, boxes, kps)
        elif n2 > 380 and n2 > 2.2 * max(n1, 60.0) and self._near_player(x, y, boxes, kps):
            kind = "hit"                                  # serve / smash / volley along the line of flight
        else:
            return
        self._add_event(x, y, ts, kind)
        for _ in range(3):                                # don't re-detect the same turn
            self._hist.popleft()

    def _update_half(self, ts):
        """Confirmed court half of the ball (3 samples outside a +-0.5 m net band). A net crossing right after
        the ball was at a player's racket, with no shot counted for that contact, is that player's shot."""
        if self.court_pos is None:
            return
        y = self.court_pos[1]
        h = "far" if y < NET_Y_M - 0.5 else ("near" if y > NET_Y_M + 0.5 else None)
        if h is None:
            return
        if h == self._half_cand:
            self._half_n += 1
        else:
            self._half_cand, self._half_n = h, 1
        if self._half_n < 3 or h == self._half:
            return
        prev, self._half = self._half, h
        ap = self._approach
        if prev is None or ap is None:
            return
        if 0.0 <= ts - ap[0] < 1.2 and ap[0] - self._last_shot > 0.6 and ap[3] in (None, prev):
            self.events.append((float(ap[1]), float(ap[2]), ts, "hit"))
            self._register_shot(ts, ap[1], ap[2])
            self._approach = None

    def _new_track_event(self, ts, boxes, kps):
        """Tracks usually break at racket contact: a new track leaving the old end point the other way = impact."""
        te = self._track_end
        if te is None or ts - te[0] > 0.6 or len(self._hist) < 2:
            return
        t0, x0, y0 = self._hist[0]
        if math.hypot(x0 - te[1], y0 - te[2]) > 180:
            return
        v_in = np.array([te[3], te[4]])
        v_out = np.array(self.vel)
        n1, n2 = np.linalg.norm(v_in), np.linalg.norm(v_out)
        if min(n1, n2) < 120 or float(np.dot(v_in, v_out)) / (n1 * n2) > 0.35:
            return
        self._add_event(x0, y0, ts, self._classify(x0, y0, v_in, v_out, boxes, kps))
        self._track_end = None

    def _nearest_box(self, pt, boxes):
        best = None
        for b in boxes:
            dx = max(b[0] - pt[0], 0, pt[0] - b[2])
            dy = max(b[1] - pt[1], 0, pt[1] - b[3])
            d = math.hypot(dx, dy)
            if best is None or d < best[0]:
                best = (d, b)
        return best

    def _update_speed(self, pt, vx, vy, boxes):
        # Ball height is unknown with one camera: use the ground-plane scale (m/px) at the depth of the nearest
        # player (the ball is almost always between / near players) -> perspective-correct court speed.
        if self.hits < 3:
            return
        nb = self._nearest_box(pt, boxes)
        row = nb[1][3] if nb is not None else pt[1]
        scale = self._px_to_m_scale(pt[0], row)
        if scale is None:
            return
        kmh = math.hypot(vx, vy) * scale * 3.6
        if kmh > 200:
            return                                        # Kalman transient right after an impact
        self._spd.append(kmh)
        med = float(np.median(self._spd))
        self._spd_ema = med if self._spd_ema is None else self.SPEED_EMA * med + (1 - self.SPEED_EMA) * self._spd_ema
        self.speed_kmh = float(np.clip(self._spd_ema, self.SPEED_MIN_KMH, self.SPEED_MAX_KMH))

    def _update_court(self, pt, boxes):
        if self.H is None:
            return
        try:
            g = cv2.perspectiveTransform(np.array([[[pt[0], pt[1]]]], np.float32), self.H)[0][0]
            if not (0 <= g[0] <= COURT_WIDTH_M and 0 <= g[1] <= COURT_LENGTH_M):
                nb = self._nearest_box(pt, boxes)       # in the air: lateral position at the hitter's depth
                if nb is None:
                    return
                g = cv2.perspectiveTransform(np.array([[[pt[0], nb[1][3]]]], np.float32), self.H)[0][0]
            new = (float(np.clip(g[0], 0, COURT_WIDTH_M)), float(np.clip(g[1], 0, COURT_LENGTH_M)))
            if self.court_trail and self.court_pos is not None:   # EMA: the in-air depth guess must not zig-zag
                new = (0.5 * new[0] + 0.5 * self.court_pos[0], 0.5 * new[1] + 0.5 * self.court_pos[1])
            self.court_pos = new
            self.court_trail.append(self.court_pos)
        except cv2.error:
            pass

    def _track_speed(self):
        return math.hypot(*self.vel) if self.kf is not None else 0.0

    def _register_shot(self, ts, x=None, y=None):
        """rally_shots += 1 (0.4 s refractory) and one `hit_log` entry for the player attribution."""
        if ts - self._last_shot <= 0.4:
            return False
        self.shots += 1
        self.total_shots += 1
        self._last_shot = ts
        if x is None or y is None:
            x, y = self.pos if self.pos is not None else (0.0, 0.0)
        self._hit_seq += 1
        self.hit_log.append({"seq": self._hit_seq, "ts": ts, "x": float(x), "y": float(y),
                             "court_y": None if self.court_pos is None else float(self.court_pos[1])})
        return True

    def recent_events(self, now):
        return [e for e in self.events if 0 <= now - e[2] < self.EVENT_TTL]

    def state(self, now=None):
        return {"visible": bool(self.visible), "coasting": bool(self.coasting and self.visible),
                "image_px": None if self.pos is None or not self.visible else [round(self.pos[0], 1), round(self.pos[1], 1)],
                "court_m": None if self.court_pos is None or not self.visible else [round(self.court_pos[0], 2), round(self.court_pos[1], 2)],
                "court_trail_m": [[round(x, 2), round(y, 2)] for x, y in list(self.court_trail)[-15:]] if self.visible else [],
                "speed_kmh": round(self.speed_kmh, 1), "rally_shots": self.shots, "total_shots": self.total_shots,
                "visibility_pct": round(100.0 * self.frames_visible / max(1, self.frames), 1),
                "ai_verdict": self.ai_verdict, "ai_rejects": self.ai_rejects, "ai_confirms": self.ai_confirms,
                "no_ball_zones": len([z for z in self.no_ball_zones if z[3] > (now or time.time())])}


class BallWorker:
    """Runs the ball tracker on every captured frame (up to max_fps) in its own thread, independent of the
    slower person detector, so fast balls keep a dense trajectory. boxes_getter() -> (boxes, yolo_balls[,
    keypoints[, detection_capture_ts]])."""

    def __init__(self, cam_getter, ball, boxes_getter, min_height=720, max_fps=60.0, rotation_getter=None):
        self.cam_getter, self.ball, self.boxes_getter = cam_getter, ball, boxes_getter
        self.min_height, self.period = min_height, 1.0 / max_fps
        self.rotation_getter = rotation_getter or (lambda: 0)
        self.running = True
        self.rate = 0.0
        self.update_ms = 0.0
        self.errors = 0
        self.thread = threading.Thread(target=self._loop, name="PadelIQ-ball", daemon=True)
        self.thread.start()

    def _loop(self):
        last_fid, last_cam, n, t0 = -1, None, 0, time.time()
        while self.running:
            try:
                cam = self.cam_getter()
                if cam is None:
                    time.sleep(0.05)
                    continue
                if cam is not last_cam:
                    last_cam, last_fid = cam, -1
                    self.ball.reset_track()               # keep the court geometry (restored on F12 swaps)
                frame, fid, ts = cam_wait_latest(cam, last_fid, 0.05)
                if frame is None or fid == last_fid:
                    continue
                last_fid = fid
                t_tick = time.perf_counter()
                canvas = prepare_canvas(frame, self.min_height, self.rotation_getter())
                got = self.boxes_getter()
                boxes, yolo_balls = got[0], got[1]
                kps = got[2] if len(got) > 2 else None
                det_ts = got[3] if len(got) > 3 else None
                self.ball.update(canvas, ts, boxes, yolo_balls, keypoints=kps, det_ts=det_ts)
                n += 1
                used = time.perf_counter() - t_tick
                self.update_ms = used * 1000.0 if not self.update_ms else 0.9 * self.update_ms + 0.1 * used * 1000.0
                if time.time() - t0 >= 2.0:
                    self.rate, n, t0 = n / (time.time() - t0), 0, time.time()
                # Cap at max_fps counting the time the update itself took (a fixed sleep after every update
                # halved the tracker to ~30 Hz on a 60 fps camera); the next frame wakes the loop directly.
                time.sleep(max(0.0, self.period - 0.002 - used))
            except Exception as exc:
                self.errors += 1
                if self.errors <= 3:
                    log(f"Ball tracker error (recovered): {exc!r}")
                time.sleep(0.05)

    def stop(self):
        self.running = False


class SceneLink:
    """Display-loop glue between the tracker and the background scene supervisor (`AN.SceneSupervisor`).

    `tick()` runs once per display tick with the session lock held and costs a few attribute reads:
      * on a new confirmed calibration it measures the foreground fence beam on the clean frame (~1 ms, once)
        and asks the supervisor for a first audit,
      * twice a second it reports slots that went missing / froze for > 2 s (only when a NEW slot joins that
        list, so a court with fewer than four players does not keep asking),
      * when an audit result arrived it is applied to the slot manager (fence band, evictions, shirt anchors).
    `meta()` is handed to `analyst.offer_frame`: the slot boxes at the instant the audited frame is taken."""

    def __init__(self, slot_mgr, ball, analyst, log_fn=None):
        self.slot_mgr, self.ball, self.analyst, self.log_fn = slot_mgr, ball, analyst, log_fn
        self._calib_key = None
        self._watch = frozenset()
        self._watch_t = 0.0
        self.applied = 0
        self.last = None                    # result of the newest applied audit

    def meta(self):
        now = time.time()
        boxes = {sid: [round(float(v), 1) for v in pl.bbox] for sid, pl in self.slot_mgr.players.items()
                 if pl.bbox is not None and now - pl.last_seen_time < 2.0}
        return {"slot_boxes": boxes, "tags": [f"P{sid}" for sid in sorted(boxes)]}

    def tick(self, canvas, calib_key, confirmed, corners=None, now=None):
        sm, ball = self.slot_mgr, self.ball
        ball.fence_band = sm.fence_band
        if not confirmed or canvas is None:
            return None
        now = time.time() if now is None else now
        sc = getattr(self.analyst, "scene", None)
        if calib_key != self._calib_key:
            self._calib_key = calib_key
            self._watch = frozenset()
            sm.frame_shape = tuple(int(v) for v in canvas.shape[:2])
            span = None
            if corners is not None:
                xs = np.asarray(corners, np.float32).reshape(-1, 2)[:, 0]
                span = (float(xs.min()), float(xs.max()))
            sm.set_fence_band(None)                          # a new calibration never inherits an old view's beam
            sm.set_fence_band(OB.detect_fence_band(canvas, x_span=span), "local", canvas.shape)
            if sm.fence_band is not None and self.log_fn is not None:
                self.log_fn(f"Foreground fence beam at rows {sm.fence_band[0]:.0f}-{sm.fence_band[1]:.0f}: "
                            f"players are stitched across it and coast {sm.FENCE_COAST_S:.1f} s behind it.")
            ball.fence_band = sm.fence_band
            if sc is not None:
                sc.request("calibration lock")
        if sc is None:
            return None
        if now - self._watch_t >= 0.5:
            self._watch_t = now
            w = sm.watch(now)
            cur = frozenset([("missing", s) for s in w["missing"]] + [("static", s) for s in w["static"]])
            new = cur - self._watch
            self._watch = cur
            if new:
                sc.request("slot check: " + ", ".join(f"P{s} {kind}" for kind, s in sorted(new, key=lambda v: v[1])))
        fb = sc.take()
        if fb is None:
            return None
        out = sm.apply_scene_feedback(fb, canvas.shape, now)
        ball.fence_band = sm.fence_band
        self.applied += 1
        prev, self.last = self.last, out
        if self.log_fn is not None and (out["evicted"] or prev is None or out["anchors"] != prev.get("anchors")
                                        or out["fence_band"] != prev.get("fence_band")):
            band = out["fence_band"]
            self.log_fn(
                f"Scene supervisor ({fb.get('trigger')}): "
                + (f"fence beam rows {band[0]:.0f}-{band[1]:.0f} ({sm.fence_source})" if band else "no fence beam")
                + f", {out['zones']} obstruction(s)"
                + (", evicted " + ", ".join(f"P{s}" for s in out["evicted"]) if out["evicted"] else "")
                + (", shirts " + ", ".join(f"P{s} {c}" for s, c in sorted(out["anchors"].items()))
                   if out["anchors"] else ""))
        return out


BALL_PROMPT = (
    "You are the ball referee of a padel tracking camera. You receive a square crop of ONE frame from a fixed, "
    "elevated camera that may look through glass and a dark wire-mesh fence, plus a facts JSON. A MAGENTA circle "
    "marks a small object the tracker believes is THE padel ball in play (a small yellow-green felt ball, often a "
    "short blur when fast); the magenta line is its recent path. Reply with ONE JSON object and nothing else: "
    '{"ball_in_play": true, "what": "...", "ball_probability": 0.0}. '
    "ball_in_play = true only when the circled object is a padel ball in flight or bouncing on the court between "
    "the players. false for: a ball lying still on the floor or outside the court / behind the glass, a lamp or a "
    "light reflection, a sign or logo, part of a player (shoe, sock, hand, racket, head, shirt), the fence, the "
    "mesh, the net tape, or nothing visible in the circle. what = at most 40 characters naming what the circle "
    "sits on. ball_probability = the probability from 0 to 1 that the circled object is the padel ball in play: "
    "0.0 for a shoe, hand, racket, lamp, floor or fence, 1.0 for a clear ball in flight.")


class BallAudit:
    """Cloud vision referee for the ball track (Gemini when it is healthy, else OpenAI gpt-4o-mini): every new
    confirmed track is shown ONCE to the model as a crop with the tracked spot circled. A verdict of "not the
    ball" ends the track and marks the spot as a no-ball zone for the tracker (lamps, signs, dead balls at the
    glass, shoes). Never blocks the live loop: `offer()` copies one small crop, the HTTPS call runs in this
    object's own daemon thread, `apply()` reads one attribute."""
    MIN_TRACK_AGE_S = 0.20          # the track must have lived this long (one-frame flickers are gone by then)
    MIN_GAP_S = 2.5                 # at most one audit every ... seconds
    CROP_PX, OUT_PX = 240, 480      # crop around the ball, upscaled for the model
    TIMEOUT_S = 8.0
    REJECT_P = 0.35                 # ball probability at or below this = not the ball (track dropped, spot masked)
    CONCRETE = ("shoe", "sock", "foot", "feet", "hand", "racket", "racquet", "cap", "hat", "head", "hair", "shirt",
                "body", "player", "arm", "leg", "knee", "fence", "mesh", "wire", "lamp", "light", "sign", "logo",
                "glass", "post", "pole", "net", "wall", "reflection", "lying", "floor ball", "still", "resting",
                "outside", "spectator", "bag", "bottle", "line")
    CONFIRM_P = 0.5                 # ... at or above this = ball in play (badge); in between: no action
    MAGENTA = (255, 0, 255)

    def __init__(self, analyst, ball, log_fn=None, start=True):
        self.an, self.ball, self.log_fn = analyst, ball, log_fn
        self._job = None                # (crop, facts, track_id)
        self.on_reject = None           # optional callback(verdict) when a track is ruled not the ball
        self._busy = False
        self._fresh = None
        self._last = -1e9
        self._audited = -1
        self.stats = {"requests": 0, "ok": 0, "failed": 0, "rejected": 0, "confirmed": 0, "last_ms": None,
                      "last_source": None}
        self._evt = threading.Event()
        self.running = True
        self.thread = None
        if start:
            self.thread = threading.Thread(target=self._loop, name="PadelIQ-ball-referee", daemon=True)
            self.thread.start()

    # ------------------------------------------------------------------ live side
    def enabled(self, now):
        an = self.an
        if an is None or not getattr(an, "enabled", False) or not getattr(an, "vision_enabled", False):
            return False
        return any(p is not None and p.available(now) for p in (getattr(an, "gemini", None), getattr(an, "openai", None)))

    def offer(self, canvas, ball, now, players=None):
        """Display loop (lock held): hand the referee one crop of the current track when an audit is due."""
        if canvas is None or self._busy or not ball.visible or ball.pos is None:
            return False
        if ball.track_id == self._audited or now - ball.track_since < self.MIN_TRACK_AGE_S \
                or now - self._last < self.MIN_GAP_S or not self.enabled(now):
            return False
        h, w = canvas.shape[:2]
        half = self.CROP_PX // 2
        cx, cy = int(round(ball.pos[0])), int(round(ball.pos[1]))
        x0, y0 = int(np.clip(cx - half, 0, max(0, w - self.CROP_PX))), int(np.clip(cy - half, 0, max(0, h - self.CROP_PX)))
        crop = canvas[y0:y0 + self.CROP_PX, x0:x0 + self.CROP_PX].copy()
        if crop.size == 0:
            return False
        pts = [(int(round(x)) - x0, int(round(y)) - y0) for x, y, _ in list(ball.trail)[-8:]]
        if len(pts) >= 2:
            cv2.polylines(crop, [np.array(pts, np.int32)], False, self.MAGENTA, 1, cv2.LINE_AA)
        cv2.circle(crop, (cx - x0, cy - y0), 14, self.MAGENTA, 2, cv2.LINE_AA)
        facts = {"marked": "magenta circle = tracked object, magenta line = its path over the last frames",
                 "speed_kmh": round(float(ball.speed_kmh), 1), "half": ball._half,
                 "court_xy_m": None if ball.court_pos is None else [round(float(v), 1) for v in ball.court_pos],
                 "track_age_s": round(now - ball.track_since, 2),
                 "players_xy_m": players or {}, "_pos": (float(cx), float(cy))}
        self._audited, self._last, self._busy = ball.track_id, now, True
        self._job = (crop, facts, ball.track_id)
        self._evt.set()
        return True

    def take(self):
        res, self._fresh = self._fresh, None
        return res

    def apply(self, ball, now=None):
        """Display loop: act on a verdict that arrived (reject -> no-ball zone + track ended; confirm -> badge)."""
        v = self.take()
        if v is None:
            return None
        now = time.time() if now is None else now
        if v["track_id"] != ball.track_id and v["ok"]:
            return v                                     # the track is already gone: nothing to confirm
        what_l = str(v["what"]).lower()
        concrete = any(k in what_l for k in self.CONCRETE)
        if v["conf"] <= self.REJECT_P and not concrete:
            # "floor" / "nothing" / "blur": the model could not see a 4 px ball in the crop - no evidence either way
            self.stats["unclear"] = self.stats.get("unclear", 0) + 1
            return v
        if v["conf"] <= self.REJECT_P:
            self.stats["rejected"] += 1
            if v["track_id"] == ball.track_id:
                ball.request_reject(v["what"], v["source"])
            else:                                        # ended meanwhile: still remember the spot
                x, y = v["pos"]
                ball.no_ball_zones.append((x, y, ball.NO_BALL_R, now + ball.NO_BALL_TTL_S, v["what"]))
            if self.log_fn:
                self.log_fn(f"Ball referee ({v['source']}): NOT the ball -> '{v['what']}' "
                            f"({v['conf']:.2f}) at {v['pos'][0]:.0f},{v['pos'][1]:.0f} px: track dropped, spot masked")
            if self.on_reject is not None:
                try:
                    self.on_reject(v)
                except Exception as exc:
                    if self.log_fn:
                        self.log_fn(f"Ball referee: on_reject error {exc!r}")
        elif v["conf"] >= self.CONFIRM_P:
            self.stats["confirmed"] += 1
            ball.confirm_track(v["what"], v["source"], now)
            if self.log_fn and self.stats["confirmed"] <= 3:
                self.log_fn(f"Ball referee ({v['source']}): ball in play confirmed ('{v['what']}', {v['conf']:.2f})")
        return v

    def state(self):
        return dict(self.stats, busy=self._busy)

    def stop(self):
        self.running = False
        self._evt.set()

    # ------------------------------------------------------------------ worker side
    def _ask(self, facts, jpeg, now):
        """(source, parsed JSON) from the first healthy cloud, or (None, None)."""
        an = self.an
        for prov in (getattr(an, "gemini", None), getattr(an, "openai", None)):
            if prov is None or not prov.available(now):
                continue
            t0 = time.perf_counter()
            prov.stats["requests"] += 1
            try:
                if prov.name == "OPENAI":
                    text = AN.openai_request(prov.key, facts, self.TIMEOUT_S, model=prov.model, http=prov.http,
                                             system=BALL_PROMPT, jpeg=jpeg, max_tokens=90)
                else:
                    import base64
                    b64 = base64.b64encode(jpeg).decode("ascii")
                    text = prov._generate(lambda m: {
                        "systemInstruction": {"parts": [{"text": BALL_PROMPT}]},
                        "contents": [{"role": "user", "parts": [
                            {"text": json.dumps(facts, separators=(",", ":"))},
                            {"inlineData": {"mimeType": "image/jpeg", "data": b64}}]}],
                        "generationConfig": prov._config(m, 90, 0.1, as_json=True)}, self.TIMEOUT_S)
                data = AN._json_object(text)
                prov.note_ok((time.perf_counter() - t0) * 1000.0)
                return prov.name, data
            except AN.AnalystError as exc:
                prov.note_fail(exc, time.time(), 10.0)
            except Exception as exc:                       # transport hiccup: this cloud sits out a moment
                prov.off_until = max(prov.off_until, time.time() + 15.0)
                if self.log_fn:
                    self.log_fn(f"Ball referee: {prov.name} error {exc!r}")
        return None, None

    @staticmethod
    def parse(data):
        """-> (is_ball, what, ball_probability) from the model's JSON, tolerant to strings / missing fields.
        A legacy "confidence" is read as the certainty of the flag (so false + 0.9 = probability 0.1)."""
        ok = data.get("ball_in_play")
        if isinstance(ok, str):
            ok = ok.strip().lower() in ("true", "yes", "1")
        ok = bool(ok)
        try:
            if data.get("ball_probability") is not None:
                p = float(data.get("ball_probability"))
            else:
                c = float(data.get("confidence", 0.5))
                p = c if ok else min(c, 1.0 - c)
        except (TypeError, ValueError):
            p = 0.5
        p = float(np.clip(p, 0.0, 1.0))
        if data.get("ball_probability") is not None:
            ok = p >= 0.5                                # the probability is the authoritative answer
        what = AN.clean_insight(str(data.get("what") or ""), 40) or ("ball" if ok else "not a ball")
        return ok, what, p

    def _work_once(self):
        job, self._job = self._job, None
        if job is None:
            return
        crop, facts, track_id = job
        t0 = time.perf_counter()
        try:
            big = cv2.resize(crop, (self.OUT_PX, self.OUT_PX), interpolation=cv2.INTER_CUBIC)
            ok, buf = cv2.imencode(".jpg", big, [int(cv2.IMWRITE_JPEG_QUALITY), 72])
            if not ok:
                return
            self.stats["requests"] += 1
            source, data = self._ask(facts, buf.tobytes(), time.time())
            if data is None:
                self.stats["failed"] += 1
                return
            is_ball, what, conf = self.parse(data)
            self.stats["ok"] += 1
            self.stats["last_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
            self.stats["last_source"] = source
            pos = (float(crop.shape[1] // 2), float(crop.shape[0] // 2))
            self._fresh = {"track_id": track_id, "ok": is_ball, "what": what, "conf": conf, "source": source,
                           "pos": facts.get("_pos", pos)}
        except Exception as exc:
            self.stats["failed"] += 1
            if self.log_fn:
                self.log_fn(f"Ball referee error: {exc!r}")
        finally:
            self._busy = False

    def _loop(self):
        while self.running:
            self._evt.wait(0.5)
            self._evt.clear()
            if self.running:
                self._work_once()


def kit_audit_local(slot_mgr, now=None):
    """Deterministic 4-player kit check from the tracker itself: (ok, note). Every live far slot (P1 / P2,
    orange) on the far side, every live near slot (P3 / P4, cyan) on the near side, everybody inside the court
    and no two slots sitting on the same image box. The cloud vision audit answers the same question from the
    picture; this is its instant local stand-in."""
    now = time.time() if now is None else now
    live = {sid: pl for sid, pl in slot_mgr.players.items() if pl.is_active(now, 1.0)}
    problems = []
    for sid, pl in live.items():
        x, y = float(pl.smoothed_pos_m[0]), float(pl.smoothed_pos_m[1])
        # The tracked position is clamped to the slot's own half, so the audit looks at where the player was
        # actually MEASURED: a tag whose detections land across the net is still reported.
        meas = getattr(pl, "meas_pos_m", None)
        if meas is not None and np.all(np.isfinite(meas)):
            y = float(meas[1])
        if (sid in FAR_SLOTS and y > NET_Y_M + 1.0) or (sid in NEAR_SLOTS and y < NET_Y_M - 1.0):
            problems.append(f"P{sid} on the wrong side")
        elif not (-0.6 <= x <= COURT_WIDTH_M + 0.6):
            problems.append(f"P{sid} outside the court")
    ids = sorted(live)
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            ba, bb = live[a].display_bbox(now), live[b].display_bbox(now)
            if ba is not None and bb is not None and REID.box_iou(ba, bb) > 0.7:
                problems.append(f"P{a} and P{b} on one box")
    if problems:
        return False, "; ".join(problems)[:60]
    return True, f"{len(live)} of 4 players tracked, sides correct"


def build_analyst_context(slot_mgr, ball, now=None):
    """Live facts for the analyst (plain reads, no I/O): team statistics, which tags are on screen, the local
    kit check and where the last shot was struck from."""
    now = time.time() if now is None else now
    ok, note = kit_audit_local(slot_mgr, now)
    ctx = {"teams": slot_mgr.team_stats(), "ball_kmh": round(float(ball.speed_kmh), 1),
           "players_live": [f"P{sid}" for sid, pl in sorted(slot_mgr.players.items()) if pl.is_active(now, 1.0)],
           "kit_local_ok": ok, "kit_local_note": note}
    lh = slot_mgr.last_hit
    if lh and lh.get("slot") and now - lh["t"] < 8.0:
        pl = slot_mgr.players[lh["slot"]]
        if pl.smoothed_pos_m is not None:
            d = abs(float(pl.smoothed_pos_m[1]) - NET_Y_M)
            ctx["last_shot"] = {"by": AN.TEAM_LABEL[lh["team"]], "player": f"P{lh['slot']}",
                                "zone": "net" if d <= ATTACK_ZONE_M else ("back" if d >= 7.0 else "mid")}
    return ctx


def analyst_banner(an):
    """One start-up log line describing how the analyst is wired."""
    if not an.enabled:
        return "AI analyst: off (--no-analyst)"
    g, o = an.gemini_configured, an.openai_configured
    if g and o:
        how = (f"GEMINI + OPENAI (Gemini {AN.GEMINI_MODELS[0]} vision audits, OpenAI {AN.OPENAI_MODEL} ticker; "
               f"each covers for the other, local fallback armed)")
    elif o:
        how = f"OPENAI ({AN.OPENAI_MODEL} vision + ticker; no GEMINI_API_KEY; local fallback armed)"
    elif g:
        how = f"GEMINI ({AN.GEMINI_MODELS[0]} vision + ticker; no OPENAI_API_KEY; local fallback armed)"
    else:
        how = "LOCAL (no API keys in .env - rule-based insights)"
    scene = " | Gemini scene & obstruction supervisor on" if (g and an.vision_enabled and
                                                               getattr(an, "scene", None) is not None) else ""
    return "AI analyst: " + how + scene + ("" if an.vision_enabled or not (g or o) else " | snapshot audits off")


def update_match(slot_mgr, ball, score, now=None):
    """One display tick of the match logic (lock held): credit the ball tracker's new shots to the nearest
    player / team, then advance the rally and the automatic score. Returns the point event or None."""
    hitter = slot_mgr.consume_ball_hits(ball, now)
    return score.update_from_ball(ball, now=now, hitter=hitter)


# =====================================================================
# 6. AI coach — 2 rotating tactical suggestions per active player
# =====================================================================
COACH_ROTATE_S = 3.0


def coach_tip_pool(p):
    """Ordered (most important first) list of tips derived from live metrics + court position."""
    tips = []
    x, y = (float(p.smoothed_pos_m[0]), float(p.smoothed_pos_m[1])) if p.smoothed_pos_m is not None else (5.0, 5.0)
    dist_to_net = abs(y - NET_Y_M)

    if p.stability_pct < 75:
        tips.append("Widen base & split-step before changing direction")
    elif p.stability_pct < 85:
        tips.append("Flex knees more - stay low for balance")
    else:
        tips.append("Solid balance - keep compact ready stance")

    if p.instant_speed_ms > 4.0:
        tips.append("Explosive move - reset to ready position fast")
    elif p.instant_speed_ms < 0.6:
        tips.append("Stay on toes - add small adjustment steps")
    else:
        tips.append("Good tempo - shadow the ball with your partner")

    if p.coverage_pct < 25:
        tips.append("Expand lateral coverage - cheat toward middle")
    elif p.coverage_pct > 60:
        tips.append("High coverage - save energy between points")

    if dist_to_net < 3.5:
        tips.append("At net: paddle up, punch volleys deep")
    elif dist_to_net > 7.5:
        tips.append("Back court: use the glass, lob to retake net")
    else:
        tips.append("No-man's-land: close to net or drop to glass")

    if x < 1.5 or x > COURT_WIDTH_M - 1.5:
        tips.append("Too wide - recover toward the centre line")
    else:
        tips.append("Call middle balls early with your partner")
    return tips


def coach_suggestions(p, now):
    pool = coach_tip_pool(p)
    k = int(now // COACH_ROTATE_S) + p.slot_id
    n = len(pool)
    return [pool[(2 * k) % n], pool[(2 * k + 1) % n]]


# =====================================================================
# 7. Live HUD rendering (resolution independent)
# =====================================================================
def hud_scale(frame):
    h, w = frame.shape[:2]
    return max(0.5, min(h / BASE_HUD_HEIGHT, w / 960.0))


def put_text(frame, text, org, scale, color, thickness=1, s=1.0):
    th = max(1, int(round(thickness * max(1.0, s * 0.9))))
    cv2.putText(frame, text, (int(org[0]), int(org[1])), FONT, scale, color, th, cv2.LINE_AA)


def text_width(text, scale, thickness=1):
    return cv2.getTextSize(text, FONT, scale, thickness)[0][0]


def fit_text(text, scale, thickness, max_w):
    if text_width(text, scale, thickness) <= max_w:
        return text
    while len(text) > 4 and text_width(text + "...", scale, thickness) > max_w:
        text = text[:-1]
    return text.rstrip() + "..."


# ---------------------------------------------------------------- HUD compositing primitives
# Translucency is only ever blended on the small ROI slice under a panel / glow (never a full 1280x720 copy),
# and panel chrome + text are pre-rendered patches: re-rendered only when their (10 Hz-throttled) content changes,
# while boxes, skeleton trails, minimap dots and the ball comet are drawn fresh on every frame.
HUD_TEXT_HZ = 10.0
_HUD_SLOW = {}                      # key -> (t, value)
_HUD_PATCH = {}                     # key -> (signature, img, mask, bg_img)


def hud_slow(key, now, fn, hz=HUD_TEXT_HZ):
    """fn() re-evaluated at most `hz` times per second (readable numbers, far fewer text renders)."""
    ent = _HUD_SLOW.get(key)
    if ent is None or now - ent[0] >= 1.0 / hz or now < ent[0]:
        ent = (now, fn())
        _HUD_SLOW[key] = ent
    return ent[1]


def hud_patch(key, sig, size, draw, bg, border=None):
    """Pre-rendered opaque panel content: draw(img) paints on a solid `bg` canvas of `size` (w, h).
    Cached until `sig` / size / colours change. Returns (img, mask_of_content, solid_bg)."""
    w, h = max(1, int(size[0])), max(1, int(size[1]))
    full_sig = (sig, w, h, tuple(bg), None if border is None else tuple(border))
    ent = _HUD_PATCH.get(key)
    if ent is not None and ent[0] == full_sig:
        return ent[1:]
    img = np.empty((h, w, 3), np.uint8)
    img[:] = bg
    draw(img)
    if border is not None:
        cv2.rectangle(img, (0, 0), (w - 1, h - 1), border, 1, cv2.LINE_AA)
    bg_img = np.empty_like(img)
    bg_img[:] = bg
    mask = (cv2.absdiff(img, bg_img).max(axis=2) > 0)[:, :, None]
    _HUD_PATCH[key] = (full_sig, img, mask, bg_img)
    return img, mask, bg_img


def composite_patch(frame, x1, y1, patch, alpha):
    """roi = alpha * bg + (1 - alpha) * roi on the panel slice only, then the opaque text / line pixels."""
    img, mask, bg_img = patch
    ph, pw = img.shape[:2]
    H, W = frame.shape[:2]
    x1, y1 = int(x1), int(y1)
    fx1, fy1, fx2, fy2 = max(0, x1), max(0, y1), min(W, x1 + pw), min(H, y1 + ph)
    if fx2 <= fx1 or fy2 <= fy1:
        return
    sx1, sy1 = fx1 - x1, fy1 - y1
    sx2, sy2 = sx1 + (fx2 - fx1), sy1 + (fy2 - fy1)
    roi = frame[fy1:fy2, fx1:fx2]
    cv2.addWeighted(roi, 1.0 - alpha, bg_img[sy1:sy2, sx1:sx2], alpha, 0, dst=roi)
    np.copyto(roi, img[sy1:sy2, sx1:sx2], where=mask[sy1:sy2, sx1:sx2])


# Reusable overlay scratch buffers: every translucent effect borrows a view of a per-thread buffer that only ever
# grows (in 64 px steps), so a steady-state HUD frame allocates no image memory at all - nothing for the
# allocator to fragment over a multi-hour broadcast, and no full-frame copies anywhere in the renderer.
_SCRATCH = threading.local()


def scratch(name, h, w, channels=0):
    """uint8 view of shape (h, w[, channels]) on this thread's reusable buffer `name` (contents undefined)."""
    store = getattr(_SCRATCH, "bufs", None)
    if store is None:
        store = _SCRATCH.bufs = {}
    key = (name, channels)
    buf = store.get(key)
    if buf is None or buf.shape[0] < h or buf.shape[1] < w:
        bh = max(h, 0 if buf is None else buf.shape[0])
        bw = max(w, 0 if buf is None else buf.shape[1])
        bh, bw = -(-bh // 64) * 64, -(-bw // 64) * 64
        buf = np.empty((bh, bw, channels) if channels else (bh, bw), np.uint8)
        store[key] = buf
    return buf[:h, :w]


def scratch_bytes():
    """Total size of this thread's scratch buffers (endurance diagnostics / tests)."""
    return int(sum(b.nbytes for b in getattr(_SCRATCH, "bufs", {}).values()))


def _clampf(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def blend_roi(frame, rect, alpha, draw):
    """Translucent effect on a cropped slice: draw(layer, ox, oy) paints on a scratch copy of frame[rect] using
    frame coordinates minus (ox, oy); the slice is then blended back in place (cv2.addWeighted on the ROI)."""
    H, W = frame.shape[:2]
    x1, y1 = max(0, int(rect[0])), max(0, int(rect[1]))
    x2, y2 = min(W, int(rect[2])), min(H, int(rect[3]))
    if x2 <= x1 or y2 <= y1:
        return
    roi = frame[y1:y2, x1:x2]
    layer = scratch("blend", y2 - y1, x2 - x1, 3)
    np.copyto(layer, roi)
    draw(layer, x1, y1)
    cv2.addWeighted(layer, alpha, roi, 1.0 - alpha, 0, dst=roi)


def draw_glass_box(frame, x1, y1, x2, y2, bg=(18, 18, 18), alpha=0.68, border=None):
    h, w = frame.shape[:2]
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    x2, y2 = min(w, int(x2)), min(h, int(y2))
    if x2 <= x1 or y2 <= y1:
        return
    roi = frame[y1:y2, x1:x2]
    overlay = scratch("glass", y2 - y1, x2 - x1, 3)
    overlay[:] = bg
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0, dst=roi)
    if border is not None:
        cv2.rectangle(frame, (x1, y1), (x2 - 1, y2 - 1), border, 1, cv2.LINE_AA)


def _rects_overlap(a, b):
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def _overlap_area(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


# ---------------------------------------------------------------- broadcast widgets (per-pixel alpha patches)
# A widget is rendered once per content signature into a premultiplied 8-bit image + inverse alpha, then
# composited on its own ROI every frame with two in-place SIMD passes (roi = roi * (1 - a) + premultiplied):
# rounded glass panels, opaque text and accent bars, nothing blended full-frame and nothing allocated.
_HUD_WIDGET = {}                    # key -> (signature, premultiplied uint8 BGR, (255 - alpha) uint8 x 3)
GLASS = (22, 18, 16)                # dark glass panel (BGR)
WHITE = (255, 255, 255)
MUTED = (198, 198, 198)
GOLD = (40, 200, 255)
BALL_YELLOW = (70, 240, 250)
COURT_BLUE = (186, 98, 30)          # TOP VIEW court surface
COMET_GLOW = np.array((20, 175, 255), np.float32)     # soft yellow-orange halo
COMET_CORE = np.array((40, 240, 255), np.float32)     # bright yellow core
COMET_HEAD = (205, 255, 255)                          # white-yellow head highlight
COMET_MAX_AGE_S = 0.45


def rounded_rect(img, x1, y1, x2, y2, r, color):
    """Filled anti-aliased rounded rectangle (inclusive corners) on a BGR image or a single-channel mask."""
    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
    r = int(max(0, min(r, (x2 - x1) // 2, (y2 - y1) // 2)))
    if r <= 0:
        cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
        return
    cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
    cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
    for cx, cy in ((x1 + r, y1 + r), (x2 - r, y1 + r), (x1 + r, y2 - r), (x2 - r, y2 - r)):
        cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)


class _Canvas:
    """Drawing surface of one cached widget: BGR image + per-pixel alpha. Panels are translucent; everything
    drawn after seal() (text, bars, icons) is opaque."""

    def __init__(self, w, h):
        self.img = np.zeros((h, w, 3), np.uint8)
        self.alpha = np.zeros((h, w), np.uint8)
        self.base = None

    def panel(self, x1, y1, x2, y2, r=0, bg=GLASS, alpha=0.72):
        rounded_rect(self.img, x1, y1, x2, y2, r, bg)
        rounded_rect(self.alpha, x1, y1, x2, y2, r, int(round(255 * alpha)))

    def seal(self):
        self.base = self.img.copy()


def hud_widget(key, sig, size, draw):
    """draw(canvas) paints a widget of `size` (w, h); cached until `sig` / size change."""
    w, h = max(1, int(size[0])), max(1, int(size[1]))
    full_sig = (sig, w, h)
    ent = _HUD_WIDGET.get(key)
    if ent is not None and ent[0] == full_sig:
        return ent[1], ent[2]
    c = _Canvas(w, h)
    draw(c)
    base = c.base if c.base is not None else np.zeros_like(c.img)
    c.alpha[cv2.absdiff(c.img, base).max(axis=2) > 0] = 255
    af = (c.alpha.astype(np.float32) / 255.0)[:, :, None]
    pre = np.ascontiguousarray(np.rint(c.img.astype(np.float32) * af).astype(np.uint8))
    inv = np.ascontiguousarray(cv2.merge([255 - c.alpha] * 3))
    _HUD_WIDGET[key] = (full_sig, pre, inv)
    return pre, inv


def composite_widget(frame, x1, y1, widget):
    """roi = roi * (255 - alpha) / 255 + premultiplied, in place on the widget's own ROI."""
    pre, inv = widget
    ph, pw = pre.shape[:2]
    H, W = frame.shape[:2]
    x1, y1 = int(x1), int(y1)
    fx1, fy1, fx2, fy2 = max(0, x1), max(0, y1), min(W, x1 + pw), min(H, y1 + ph)
    if fx2 <= fx1 or fy2 <= fy1:
        return
    sx1, sy1 = fx1 - x1, fy1 - y1
    sx2, sy2 = sx1 + (fx2 - fx1), sy1 + (fy2 - fy1)
    roi = frame[fy1:fy2, fx1:fx2]
    cv2.multiply(roi, inv[sy1:sy2, sx1:sx2], dst=roi, scale=1.0 / 255.0)
    cv2.add(roi, pre[sy1:sy2, sx1:sx2], dst=roi)


def text_centered(img, text, cx, baseline, scale, color, thickness=1, s=1.0):
    put_text(img, text, (int(cx - text_width(text, scale, thickness) / 2), baseline), scale, color, thickness, s)


def dashed_line(img, p0, p1, color, thickness, dash, gap):
    x0, y0, x1, y1 = float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1])
    length = math.hypot(x1 - x0, y1 - y0)
    if length < 1.0:
        return
    dx, dy = (x1 - x0) / length, (y1 - y0) / length
    t = 0.0
    while t < length:
        e = min(length, t + dash)
        cv2.line(img, (int(x0 + dx * t), int(y0 + dy * t)), (int(x0 + dx * e), int(y0 + dy * e)), color, thickness,
                 cv2.LINE_AA)
        t += dash + gap


# ---------------------------------------------------------------- ball: neon comet
def _smooth_trail(pts, sub=3):
    """Catmull-Rom spline through the comet points: a smooth arc instead of a jagged polyline."""
    p = np.asarray(pts, np.float32)
    if len(p) < 3:
        return p
    ext = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    p0, p1, p2, p3 = ext[:-3, None], ext[1:-2, None], ext[2:-1, None], ext[3:, None]      # (n - 1, 1, 2) each
    t = np.linspace(0.0, 1.0, sub, endpoint=False, dtype=np.float32)[None, :, None]       # (1, sub, 1)
    seg = 0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * (t * t)
                 + (3 * p1 - p0 - 3 * p2 + p3) * (t * t * t))                               # (n - 1, sub, 2)
    return np.vstack([seg.reshape(-1, 2), p[-1:]])


COMET_LEAD_MAX_S = 0.06             # the comet head is extrapolated at most this far to the displayed frame


def draw_ball_comet(frame, ball, now, s, frame_ts=None):
    """Neon yellow-gold comet over the last 14 smoothed ball positions, tail -> head: soft yellow-orange outer
    glow (alpha 0.25, 14 -> 22 px), bright yellow core (alpha 0.65, 6 -> 12 px) and a white-yellow head
    highlight (4 px). Strokes go into small 8-bit alpha masks on reusable scratch buffers and are blended once
    on the trail's ROI. `frame_ts` (capture time of the frame being drawn): the head is carried forward with
    the ball's Kalman velocity to that instant, so the comet sits on the ball even when the display thread is a
    frame ahead of the ball tracker."""
    if ball is None or not ball.visible or ball.pos is None:
        return
    tr = list(ball.trail)
    if not tr:
        return
    t_head = tr[-1][2]
    pts = [(x, y) for x, y, t in tr if t_head - t <= COMET_MAX_AGE_S]
    if frame_ts is not None and not getattr(ball, "coasting", False):
        lead = float(frame_ts) - t_head
        vx, vy = getattr(ball, "vel", (0.0, 0.0))
        if 0.002 < lead <= COMET_LEAD_MAX_S and (vx or vy):
            pts.append((pts[-1][0] + vx * lead, pts[-1][1] + vy * lead))
    hx, hy = pts[-1]
    H, W = frame.shape[:2]
    if len(pts) >= 2:
        sm = _smooth_trail(pts)
        n = len(sm)
        pad = int(13 * s) + 6
        x1, y1 = int(max(0, sm[:, 0].min() - pad)), int(max(0, sm[:, 1].min() - pad))
        x2, y2 = int(min(W, sm[:, 0].max() + pad + 1)), int(min(H, sm[:, 1].max() + pad + 1))
        if x2 - x1 > 2 and y2 - y1 > 2:
            ip = np.round(sm - np.array([x1, y1], np.float32)).astype(np.int32).tolist()
            hh, ww = y2 - y1, x2 - x1
            glow, core = scratch("comet_glow", hh, ww), scratch("comet_core", hh, ww)
            glow[:] = 0
            core[:] = 0
            for i in range(1, n):                                 # tail -> head: brighter strokes overwrite
                a = i / float(n - 1)
                p0, p1 = tuple(ip[i - 1]), tuple(ip[i])
                cv2.line(glow, p0, p1, int(255 * 0.25 * (0.20 + 0.80 * a)), max(2, int(round((14 + 8 * a) * s))))
                cv2.line(core, p0, p1, int(255 * 0.65 * (0.25 + 0.75 * a)), max(1, int(round((6 + 6 * a) * s))))
            kg = max(3, int(7 * s)) | 1
            cv2.GaussianBlur(glow, (kg, kg), 0, dst=glow)
            cv2.GaussianBlur(core, (3, 3), 0, dst=core)
            # out = roi * (1 - ag)(1 - ac) + GLOW * ag (1 - ac) + CORE * ac, all in 8-bit fixed point:
            wbg = scratch("comet_w", hh, ww)
            cv2.bitwise_not(core, dst=wbg)                        # 255 - ac
            cv2.multiply(glow, wbg, dst=glow, scale=1.0 / 255.0)  # glow := ag (1 - ac)
            cv2.subtract(wbg, glow, dst=wbg)                      # background weight (1 - ag)(1 - ac)
            w3 = scratch("comet_w3", hh, ww, 3)
            cv2.cvtColor(wbg, cv2.COLOR_GRAY2BGR, dst=w3)
            roi = frame[y1:y2, x1:x2]
            cv2.multiply(roi, w3, dst=roi, scale=1.0 / 255.0)
            planes = []
            for ch in range(3):
                pl = scratch(f"comet_p{ch}", hh, ww)
                cv2.addWeighted(glow, float(COMET_GLOW[ch]) / 255.0, core, float(COMET_CORE[ch]) / 255.0, 0, dst=pl)
                planes.append(pl)
            cv2.merge(planes, dst=w3)
            cv2.add(roi, w3, dst=roi)
            k0 = max(1, int(n * 0.6))
            for i in range(k0, n):                                # white-yellow highlight along the head
                a = (i - k0 + 1) / float(n - k0)
                cv2.line(frame, (int(sm[i - 1, 0]), int(sm[i - 1, 1])), (int(sm[i, 0]), int(sm[i, 1])),
                         COMET_HEAD, max(1, int(round((1 + 3 * a) * s))), cv2.LINE_AA)
    r = max(3, int(round(4.5 * s)))
    if getattr(ball, "coasting", False):                          # predicted through an occlusion: hollow head
        cv2.circle(frame, (int(hx), int(hy)), r, COMET_HEAD, max(1, int(round(1.5 * s))), cv2.LINE_AA)
    else:
        cv2.circle(frame, (int(hx), int(hy)), r, COMET_HEAD, -1, cv2.LINE_AA)
        cv2.circle(frame, (int(hx), int(hy)), r + 1, (40, 220, 255), max(1, int(round(s))), cv2.LINE_AA)


# ---------------------------------------------------------------- calibration review
def draw_calibration_review(frame, review, now, s, web=False):
    """Calibration banner, and ONLY in manual calibration mode ([C]) the green court grid + the 6 draggable
    handles (TL, TR, BR, BL, NET-L, NET-R). Once the court is detected / confirmed / locked nothing is drawn
    on the turf."""
    if review is None or review.state in ("idle", "confirmed"):
        return
    h, w = frame.shape[:2]
    with review.lock:
        state, corners = review.state, None if review.corners is None else review.corners.copy()
        conf = review.info.get("confidence_pct")
        ang = review.info.get("angle") or "Baseline"
        left = review.seconds_left(now)
        touched, mode = review.touched, review.manual_mode
        handles = None if review.handles_img is None else review.handles_img.copy()
        hlabels = list(getattr(review, "handle_labels", CG.HANDLE_LABELS))
        clicked = list(review.clicked)
        ref = review.reference
    if state == "manual":
        H = compute_homography(corners) if corners is not None else None
        H_c2i = CG.invert_homography_c2i(H) if H is not None else None
        if H_c2i is not None:
            segs = [[(0, 0), (10, 0)], [(10, 0), (10, 20)], [(10, 20), (0, 20)], [(0, 20), (0, 0)],
                    [(0, NET_Y_M), (10, NET_Y_M)], [(0, SERVICE_LINE_NEAR_M), (10, SERVICE_LINE_NEAR_M)],
                    [(0, SERVICE_LINE_FAR_M), (10, SERVICE_LINE_FAR_M)],
                    [(5, SERVICE_LINE_NEAR_M), (5, SERVICE_LINE_FAR_M)]]
            polys = []
            for idx_s, (a, b) in enumerate(segs):
                pts = CG.sample_clipped_segment(H_c2i, a, b, frame.shape, steps=44)
                if pts is not None:
                    polys.append((idx_s, pts.astype(np.int32)))
            if polys:
                allp = np.vstack([p for _, p in polys])
                gw = max(4, int(9 * s))
                (gx1, gy1), (gx2, gy2) = allp.min(axis=0) - gw, allp.max(axis=0) + gw + 1

                def glow(L, ox, oy):
                    off = np.array([ox, oy], np.int32)
                    for _, ipts in polys:
                        cv2.polylines(L, [ipts - off], False, (255, 255, 0), gw, cv2.LINE_AA)
                blend_roi(frame, (gx1, gy1, gx2, gy2), 0.35, glow)
            for idx_s, ipts in polys:
                col = (255, 255, 255) if idx_s == 4 else ((80, 255, 80) if idx_s < 4 else (255, 255, 0))
                cv2.polylines(frame, [ipts], False, col, max(1, int(2 * s)), cv2.LINE_AA)
        if mode == "drag" and handles is not None:
            for i, (x, y) in enumerate(handles):
                lbl = hlabels[i] if i < len(hlabels) else str(i + 1)
                is_net = lbl.startswith("NET")
                hcol = (255, 255, 255) if is_net else (0, 255, 255)
                rad = max(9, int(12 * s))
                cv2.circle(frame, (int(x), int(y)), rad, (12, 12, 12), -1, cv2.LINE_AA)
                cv2.circle(frame, (int(x), int(y)), rad, hcol, max(2, int(2.5 * s)), cv2.LINE_AA)
                tx = int(np.clip(x + rad + 5 * s, 6, w - 72 * s))
                ty = int(np.clip(y + 5 * s, 20 * s, h - 8))
                draw_glass_box(frame, tx - int(4 * s), ty - int(15 * s), tx + int(56 * s), ty + int(5 * s),
                               bg=(8, 8, 8), alpha=0.82, border=hcol)
                put_text(frame, lbl, (tx, ty), 0.44 * s, hcol, 1, s)
        for i, (x, y) in enumerate(clicked):
            cv2.circle(frame, (int(x), int(y)), max(5, int(7 * s)), (0, 255, 0), -1, cv2.LINE_AA)

    if state == "detecting":
        l1, l2, col = "Detecting court floor & vanishing geometry ...", "", (0, 255, 255)
    elif state == "review":
        cs = f"{conf:.0f}%" if conf is not None else "n/a"
        l1 = f"COURT LOCKED (Confidence: {cs} | Angle: {ang}) -- [ENTER] Confirm | [C] Drag Corners | [A] Re-Scan"
        l2 = "Confirm or drag handles in the dashboard" if web else "Live perspective lock verified on floor plane"
        if left is not None and not touched:
            l2 += f"   (auto-confirm in {left:.1f}s)"
        col = (80, 255, 140)
    elif state == "manual":
        l1 = "MANUAL CALIBRATION -- " + (
            "Drag TL, TR, BR, BL, NET-L, NET-R handles (live grid preview)"
            if mode == "drag" else f"Click 4 fresh corners TL, TR, BR, BL ({CALIBRATION_REFERENCE_LABELS[ref]})"
        )
        l2 = ("Drag handles on video, [N] 4 fresh clicks, or Confirm" if web else
              "[ENTER / C] Lock Court   [N] Click 4 Fresh Corners / Drag   [H] Reference   [A] Re-Scan   [Esc] Back")
        col = (0, 215, 255)
    else:
        l1 = "Waiting for visible Padel court floor in camera view ..."
        l2 = ("Scene-cut detector active -- or click 'Calibrate' to set corners" if web else
              "Scene-cut detector active -- press [C] for manual handles or [A] to Re-Scan")
        col = (60, 160, 255)
    fs1, fs2 = 0.56 * s, 0.44 * s
    bw = w - int(28 * s)
    l1 = fit_text(l1, fs1, 2, bw - int(32 * s))
    l2 = fit_text(l2, fs2, 1, bw - int(32 * s))
    bh = int((62 if l2 else 40) * s)

    def paint(im):
        put_text(im, l1, (int(14 * s), int(26 * s)), fs1, col, 2, s)
        if l2:
            put_text(im, l2, (int(14 * s), int(50 * s)), fs2, (235, 235, 235), 1, s)
    composite_patch(frame, int(14 * s), int(10 * s),
                    hud_patch("calib_banner", (l1, l2, col), (bw, bh), paint, (10, 10, 10), col), 0.88)


# ---------------------------------------------------------------- players: rings, brackets, tags, pair lines
_H_ROWS = {"key": None, "rows": None}


def _h_rows(H):
    """The homography as 9 Python floats (cached per calibration): per-frame HUD maths without NumPy overhead."""
    if H is None:
        return None
    key = H.tobytes() if isinstance(H, np.ndarray) else None
    if key is None or _H_ROWS["key"] != key:
        rows = [float(v) for v in np.asarray(H, np.float64).reshape(-1)[:9]]
        if key is None:
            return rows
        _H_ROWS["key"], _H_ROWS["rows"] = key, rows
    return _H_ROWS["rows"]


def _ground_ring_axes(H, foot, box_w, s):
    """Semi-axes (px) of a 0.55 m ground circle seen in perspective at the foot point: the local homography
    scale gives the flattening, so near rings are wider and rounder than far ones."""
    rx = _clampf(0.62 * box_w, 12 * s, 150 * s)
    ratio = 0.30
    h = _h_rows(H)
    if h is not None:
        def gp(x, y):
            w = h[6] * x + h[7] * y + h[8]
            if abs(w) < 1e-12:
                return None
            return (h[0] * x + h[1] * y + h[2]) / w, (h[3] * x + h[4] * y + h[5]) / w
        fx, fy = float(foot[0]), float(foot[1])
        g0, g1, g2 = gp(fx, fy), gp(fx + 1.0, fy), gp(fx, fy + 1.0)
        if g0 is not None and g1 is not None and g2 is not None:
            mx, my = math.hypot(g1[0] - g0[0], g1[1] - g0[1]), math.hypot(g2[0] - g0[0], g2[1] - g0[1])
            if math.isfinite(mx) and math.isfinite(my) and mx > 1e-6 and my > 1e-6:
                ratio = _clampf(mx / my, 0.16, 0.55)                   # ry / rx = (r / my) / (r / mx)
                rx = _clampf(0.55 / mx, 0.45 * box_w, 1.10 * box_w)
                rx = _clampf(rx, 12 * s, 150 * s)
    return int(round(rx)), max(3, int(round(rx * ratio)))


_RING_CACHE = OrderedDict()         # (rx, ry, colour, strong, scale) -> premultiplied ring sprite (bounded LRU)
RING_CACHE_MAX = 48


def _ring_sprite(rx, ry, color, s, strong):
    """Ground ring as a premultiplied sprite: translucent disc + opaque anti-aliased outline + inner ring.
    A standing or slowly moving player re-uses the same sprite frame after frame; the cache is a small LRU."""
    key = (rx, ry, tuple(int(c) for c in color), bool(strong), round(s, 3))
    spr = _RING_CACHE.get(key)
    if spr is not None:
        _RING_CACHE.move_to_end(key)
        return spr
    th = max(2, int(round(2 * s)))
    pad = th + 2
    cx, cy = rx + pad, ry + pad
    alpha = np.zeros((2 * cy + 1, 2 * cx + 1), np.uint8)
    cv2.ellipse(alpha, (cx, cy), (rx, ry), 0, 0, 360, int(round(255 * (0.38 if strong else 0.22))), -1, cv2.LINE_AA)
    cv2.ellipse(alpha, (cx, cy), (rx, ry), 0, 0, 360, 255, th, cv2.LINE_AA)
    cv2.ellipse(alpha, (cx, cy), (max(2, int(rx * 0.62)), max(1, int(ry * 0.62))), 0, 0, 360, 255,
                max(1, int(round(s))), cv2.LINE_AA)
    af = alpha.astype(np.float32)[:, :, None] / 255.0
    pre = np.ascontiguousarray(np.rint(af * np.array(key[2], np.float32)).astype(np.uint8))
    inv = np.ascontiguousarray(cv2.merge([255 - alpha] * 3))
    spr = (pre, inv, pad)
    _RING_CACHE[key] = spr
    while len(_RING_CACHE) > RING_CACHE_MAX:
        _RING_CACHE.popitem(last=False)
    return spr


def _draw_ground_ring(frame, foot, axes, color, s, strong=False):
    cx, cy = int(foot[0]), int(foot[1])
    rx, ry = axes
    if rx > 48:                                           # big near-camera rings: 2 px steps keep the cache small
        rx, ry = rx - (rx & 1), max(3, ry - (ry & 1))
    pre, inv, pad = _ring_sprite(int(rx), int(ry), color, s, strong)
    composite_widget(frame, cx - rx - pad, cy - ry - pad, (pre, inv))


def _draw_corner_brackets(frame, box, color, s, strong=False):
    """Only the 4 corners (18 % of the box width / height) + a subtle tick at the middle of each side."""
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    if bw < 6 or bh < 6:
        return
    lx, ly = max(4, int(0.18 * bw)), max(4, int(0.18 * bh))
    th = max(2, int(round((3 if strong else 2) * s)))
    for cx, cy, dx, dy in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
        cv2.line(frame, (cx, cy), (cx + dx * lx, cy), color, th, cv2.LINE_AA)
        cv2.line(frame, (cx, cy), (cx, cy + dy * ly), color, th, cv2.LINE_AA)
    tk = max(3, int(0.05 * min(bw, bh)))
    mx, my = (x1 + x2) // 2, (y1 + y2) // 2
    for p0, p1 in (((mx, y1), (mx, y1 + tk)), ((mx, y2), (mx, y2 - tk)),
                   ((x1, my), (x1 + tk, my)), ((x2, my), (x2 - tk, my))):
        cv2.line(frame, p0, p1, color, 1, cv2.LINE_AA)


def _place_far_tag(box, tw, th, frame_shape, s, placed):
    """Far pair (P1 / P2): the card sits above the top corner brackets (`y_top - card_h - 6`), nudged up when it
    would cover the other far player's card."""
    h, w = frame_shape[:2]
    x1, y1, x2, y2 = box
    bx = int(_clampf((x1 + x2) // 2 - tw // 2, 2, max(2, w - tw - 2)))
    by = max(2, y1 - th - int(6 * s))
    for _ in range(4):
        r = (bx, by, bx + tw, by + th)
        if not any(_rects_overlap(r, o) for o in placed):
            break
        if by > th + 4:
            by = by - th - 2                                  # stack above the other card
        else:                                                 # no room above: slide sideways along the top edge
            bx = int(_clampf(bx + (tw + 4) * (1 if bx + tw // 2 < w // 2 else -1), 2, max(2, w - tw - 2)))
    return bx, by


def _place_near_tag(box, foot, ring, tw, th, frame_shape, s, placed, reserved, min_top):
    """Near pair (P3 / P4): the card never goes above `min_top` (the net / the lower half of the frame), so it
    cannot land on the far court. In order of preference: under the cyan foot ring (`ring bottom + 14`), beside
    the body on the outer side, beside it on the inner side; the best remaining spot when all are blocked. It
    keeps clear of the MATCH STATS card, the bottom status row and the other cards."""
    h, w = frame_shape[:2]
    x1, y1, x2, y2 = box
    cx, cy = foot
    rx, ry = ring
    gap, side_gap = int(14 * s), int(10 * s)
    max_bottom = h - int(42 * s)                              # bottom row: status chip + analyst ticker
    lo_y, hi_y = int(min_top), max(int(min_top), max_bottom - th)
    obstacles = list(reserved) + list(placed)

    def clamp_x(x):
        return int(_clampf(x, 2, max(2, w - tw - 2)))
    under = (clamp_x(cx - tw / 2.0), int(max(y2, cy + ry + max(2, int(round(2 * s)))) + gap))
    side_y = int(_clampf(y1 + 0.25 * (y2 - y1), lo_y, hi_y))
    right, left = (x2 + side_gap, side_y), (x1 - tw - side_gap, side_y)
    outer_right = 0.5 * (x1 + x2) >= 0.5 * w
    cands = [under] + ([right, left] if outer_right else [left, right])
    for x, y in cands:
        r = (x, y, x + tw, y + th)
        if x >= 2 and x + tw <= w - 2 and lo_y <= y <= hi_y and not any(_rects_overlap(r, o) for o in obstacles):
            return int(x), int(y)
    # every preferred spot is blocked or off-frame: the clamped candidate that covers the least
    best, best_cost = None, None
    for i, (x, y) in enumerate(cands + [(under[0], hi_y), (clamp_x(x2 + side_gap), hi_y), (clamp_x(x1 - tw - side_gap), hi_y)]):
        x, y = clamp_x(x), int(_clampf(y, lo_y, hi_y))
        r = (x, y, x + tw, y + th)
        cost = sum(_overlap_area(r, o) for o in obstacles) + 0.25 * _overlap_area(r, (x1, y1, x2, y2)) + i
        if best is None or cost < best_cost:
            best, best_cost = (x, y), cost
    return best


def _draw_player_tag(frame, sid, p, box, now, s, placed, foot=None, ring=(0, 0), reserved=(), min_top=None):
    """Compact dark-glass info card: `P1 | TEAM A` (or HIT!) and `11 hits   2.1 km/h`. Far pair above the box,
    near pair below the foot ring / beside the body (see `_place_far_tag`, `_place_near_tag`). Returns its
    rectangle."""
    h, w = frame.shape[:2]
    team = SLOT_TEAM[sid]
    hit = now < p.hit_until
    color = TEAM_COLOR[team]
    hits, kmh = hud_slow(("tag", sid), now, lambda: (int(p.hits), round(p.instant_speed_ms * 3.6, 1)))
    row2 = f"{hits} hits   {kmh:.1f} km/h"
    right = "HIT!" if hit else f"TEAM {team}"
    fs1, fs2, fsr = 0.50 * s, 0.36 * s, 0.36 * s
    bar = max(3, int(4 * s))
    padx = int(8 * s)
    tw = max(int(124 * s), bar + 2 * padx + text_width(row2, fs2, 1) + int(4 * s))
    th = int(40 * s)
    if sid in FAR_SLOTS:
        bx, by = _place_far_tag(box, tw, th, frame.shape, s, placed)
    else:
        if foot is None:
            foot = (0.5 * (box[0] + box[2]), box[3])
        bx, by = _place_near_tag(box, foot, ring, tw, th, frame.shape, s, placed, reserved,
                                 h // 2 if min_top is None else min_top)
    rect = (bx, by, bx + tw, by + th)
    placed.append(rect)

    def paint(c):
        c.panel(0, 0, tw - 1, th - 1, r=int(5 * s), bg=GLASS, alpha=0.72)
        c.seal()
        cv2.rectangle(c.img, (int(3 * s), int(5 * s)), (int(3 * s) + bar - 1, th - int(5 * s) - 1),
                      HIT_COLOR if hit else color, -1)
        tx = int(3 * s) + bar + padx
        put_text(c.img, f"P{sid}", (tx, int(17 * s)), fs1, color, 2, s)
        rw = text_width(right, fsr, 2 if hit else 1)
        put_text(c.img, right, (tw - padx - rw, int(16 * s)), fsr, HIT_COLOR if hit else MUTED, 2 if hit else 1, s)
        put_text(c.img, row2, (tx, int(33 * s)), fs2, (236, 236, 236), 1, s)
    composite_widget(frame, bx, by, hud_widget(("tag", sid), (row2, right, round(s, 3), tw), (tw, th), paint))
    return rect


def _draw_pair_line(frame, team, feet, dist_m, s):
    """Dashed tactical line between two teammates' ground rings + a dark pill with their separation in metres."""
    a, b = feet
    if math.hypot(a[0] - b[0], a[1] - b[1]) < 26 * s:
        return
    color = TEAM_COLOR[team]
    dashed_line(frame, a, b, color, max(1, int(round(1.5 * s))), 9 * s, 7 * s)
    text = f"{dist_m:.1f} m"
    fs = 0.38 * s
    tw = text_width(text, fs, 1)
    pw, ph = tw + int(16 * s), int(19 * s)
    mx, my = int((a[0] + b[0]) / 2), int((a[1] + b[1]) / 2)

    def paint(c):
        c.panel(0, 0, pw - 1, ph - 1, r=ph // 2, bg=(14, 12, 10), alpha=0.84)
        c.seal()
        put_text(c.img, text, (int(8 * s), ph - int(6 * s)), fs, WHITE, 1, s)
    composite_widget(frame, mx - pw // 2, my - ph // 2, hud_widget(("pair", team), (text, round(s, 3)), (pw, ph), paint))


FAR_RING_TAPE_GAP = 3.0             # px (at 720p) of turf kept visible between the net tape and a far ring


def far_ring_floor_y(cam, foot, ry, s):
    """Row for the centre of a far player's ground ring. On a low camera the white net tape runs across the
    far court only a few pixels above the far players' feet, so a ring drawn exactly at the foot point of a
    player near the back glass sits ON the tape. The ring is therefore kept completely below the tape (its top
    edge clear of the stripe by a small gap) - on the turf seen through the net - and never in front of the net's
    floor line. Elevated cameras see the tape far above the feet: the foot row is returned unchanged."""
    fx, fy = float(foot[0]), float(foot[1])
    if cam is None:
        return fy
    edge, floor = cam.tape_bottom_y(fx), cam.net_floor_y(fx)
    if edge is None or floor is None or floor <= edge or fy >= floor:
        return fy                                             # no usable tape, or the player is not behind the net
    tape_top = edge - float(cam.tape_thickness_px)
    if fy < tape_top - FAR_RING_TAPE_GAP * s:
        # Elevated camera: the foot is seen OVER the net (its row lies above the tape), i.e. the player stands
        # well behind the net on open turf - the ring belongs exactly under his feet, not down at the net line.
        return fy
    lowest = edge + ry + max(2, int(round(2 * s))) + FAR_RING_TAPE_GAP * s   # feet inside the net band: keep the
    return max(fy, min(lowest, floor - 1.0))                                  # ring clear of the white stripe


def draw_player_graphics(frame, slot_mgr, now, s, frame_ts=None, reserved=()):
    """Broadcast tracking graphics of the 4 court players: perspective ground ring under the feet, corner
    brackets, floating info card and the teammate distance line. Team A (P1 / P2) orange, Team B (P3 / P4)
    cyan; a player who just hit the ball flashes coral for HIT_FLASH_S.
    `frame_ts` = capture time of the frame being drawn: boxes and rings are motion-predicted to exactly that
    instant, so between two AI ticks the graphics move with every camera frame and stay locked to the picture.
    Far rings are kept below the net tape (`far_ring_floor_y`); far cards sit above the box, near cards below
    the foot ring or beside the body, never above the net (`reserved` = rectangles they must not cover).
    Returns {"tags": {slot: rect}, "rings": {slot: (cx, cy, rx, ry)}}."""
    layout = {"tags": {}, "rings": {}}
    geo_t = now if frame_ts is None else float(frame_ts)
    h, w = frame.shape[:2]
    cam = CG.court_camera(slot_mgr.H, frame.shape) if slot_mgr.H is not None else None
    vis = {}
    for sid, p in slot_mgr.players.items():
        if p.bbox is None or (now - p.last_seen_time) >= getattr(p, "coast_s", 0.8):
            continue
        box = tuple(int(v) for v in p.display_bbox(geo_t))
        foot = p.display_foot(geo_t)
        axes = _ground_ring_axes(slot_mgr.H, foot, box[2] - box[0], s)
        if sid in FAR_SLOTS:
            fy = far_ring_floor_y(cam, foot, axes[1], s)
            if fy != foot[1]:
                foot = (foot[0], fy)
                axes = _ground_ring_axes(slot_mgr.H, foot, box[2] - box[0], s)
        vis[sid] = (p, box, foot, axes)
    if not vis:
        return layout
    for sid, (p, box, foot, axes) in vis.items():                 # 1. ground rings (under everything)
        hit = now < p.hit_until
        _draw_ground_ring(frame, foot, axes, HIT_COLOR if hit else SLOT_COLORS[sid], s, strong=hit)
        layout["rings"][sid] = (int(foot[0]), int(foot[1]), int(axes[0]), int(axes[1]))
    for team, slots in TEAM_SLOTS.items():                        # 2. teammate tactical distance
        if all(sid in vis for sid in slots):
            d = slot_mgr.teammate_distance(team, now)
            if d is not None:
                d = hud_slow(("pairdist", team), now, lambda d=d: d)
                _draw_pair_line(frame, team, (vis[slots[0]][2], vis[slots[1]][2]), d, s)
    for sid, (p, box, foot, axes) in vis.items():                 # 3. corner brackets
        hit = now < p.hit_until
        _draw_corner_brackets(frame, box, HIT_COLOR if hit else SLOT_COLORS[sid], s, strong=hit)
    # 4. info cards. Near cards stay below the net: its floor line where known, the lower half otherwise.
    net_row = cam.net_floor_y(0.5 * w) if cam is not None else None
    min_top = max(h // 2, int(net_row) + 4) if net_row is not None and 0 < net_row < h else h // 2
    obstacles = list(reserved) + [v[1] for k, v in vis.items() if k in NEAR_SLOTS]
    placed = []
    for sid, (p, box, foot, axes) in sorted(vis.items()):
        others = [o for o in obstacles if o != box]
        layout["tags"][sid] = _draw_player_tag(frame, sid, p, box, now, s, placed, foot=foot, ring=axes,
                                                reserved=others, min_top=min_top)
    return layout


# ---------------------------------------------------------------- widget 1: top-left TV scorebug
def _draw_serve_ball(img, cx, cy, r):
    cv2.circle(img, (cx, cy), r, BALL_YELLOW, -1, cv2.LINE_AA)
    cv2.ellipse(img, (cx - r, cy), (r, r), 0, -50, 50, (250, 250, 250), 1, cv2.LINE_AA)


def draw_scorebug(frame, st, s):
    """Dark broadcast table at (24, 24): TEAM A (P1 / P2) | serve | [sets] games | points (gold box), the same
    for TEAM B, and a white strip (BREAKPOINT / GOLDEN POINT / SET POINT / GAME TEAM X) when one applies."""
    x0, y0 = int(24 * s), int(24 * s)
    row_h = int(30 * s)
    bar_w = max(3, int(5 * s))
    pad = int(10 * s)
    fs_name, fs_num = 0.44 * s, 0.56 * s
    names = {t: f"{SC.TEAM_LABEL[t]} ({SC.TEAM_PLAYERS[t]})" for t in SC.TEAMS}
    name_w = max(text_width(names[t], fs_name, 1) for t in SC.TEAMS)
    serve_w, col_w, games_w, pts_w = int(22 * s), int(24 * s), int(32 * s), int(48 * s)
    sets = [tuple(x) for x in st.get("set_history", [])][-2:]
    w = bar_w + pad + name_w + serve_w + len(sets) * col_w + games_w + pts_w + int(4 * s)
    badge = st.get("badge")
    gap, strip_h = int(5 * s), int(21 * s)
    h = 2 * row_h + ((gap + strip_h) if badge else 0)
    sig = (tuple(st["points"].values()), tuple(st["games"].values()), tuple(sets), st.get("server"), badge,
           round(s, 3))

    def paint(c):
        c.panel(0, 0, w - 1, 2 * row_h - 1, r=int(6 * s), bg=(24, 20, 18), alpha=0.88)
        c.seal()
        cv2.line(c.img, (bar_w + pad // 2, row_h), (w - pad // 2, row_h), (70, 66, 62), 1)
        for i, t in enumerate(SC.TEAMS):
            y = i * row_h
            base = y + int(row_h * 0.5 + 5.5 * s)
            cv2.rectangle(c.img, (0, y + int(4 * s)), (bar_w - 1, y + row_h - int(4 * s) - 1), TEAM_COLOR[t], -1)
            put_text(c.img, names[t], (bar_w + pad, base), fs_name, WHITE, 1, s)
            x = bar_w + pad + name_w
            if st.get("server") == t:
                _draw_serve_ball(c.img, x + serve_w // 2, y + row_h // 2, max(3, int(4.5 * s)))
            x += serve_w
            for sa, sb in sets:
                text_centered(c.img, str(sa if t == "A" else sb), x + col_w // 2, base, 0.46 * s, MUTED, 1, s)
                x += col_w
            rounded_rect(c.img, x + 1, y + int(4 * s), x + games_w - 2, y + row_h - int(4 * s) - 1, int(3 * s),
                         (58, 52, 48))
            text_centered(c.img, str(st["games"][t]), x + games_w // 2, base, fs_num, WHITE, 2, s)
            x += games_w
            rounded_rect(c.img, x + 1, y + int(4 * s), x + pts_w - 2, y + row_h - int(4 * s) - 1, int(3 * s),
                         (44, 178, 236))
            text_centered(c.img, str(st["points"][t]), x + pts_w // 2, base, fs_num, (18, 18, 18), 2, s)
        if badge:
            bw = text_width(badge, 0.42 * s, 2) + int(22 * s)
            ys = 2 * row_h + gap
            rounded_rect(c.img, 0, ys, bw, ys + strip_h - 1, strip_h // 2, (250, 250, 250))
            put_text(c.img, badge, (int(11 * s), ys + strip_h - int(6.5 * s)), 0.42 * s, (24, 24, 24), 2, s)
    composite_widget(frame, x0, y0, hud_widget("scorebug", sig, (w, h), paint))
    return (x0, y0, x0 + w, y0 + h)


# ---------------------------------------------------------------- widget 2: top-centre rally pill
def _draw_trophy(im, x, y, size, color):
    """Small trophy pictogram (cup, handles, stem, base) - OpenCV fonts have no emoji."""
    r = size / 2.0
    t = max(1, int(round(size / 9)))
    cv2.ellipse(im, (int(x + r), int(y + 0.30 * size)), (int(0.34 * size), int(0.30 * size)), 0, 0, 180, color, -1, cv2.LINE_AA)
    cv2.rectangle(im, (int(x + 0.16 * size), int(y)), (int(x + 0.84 * size), int(y + 0.32 * size)), color, -1)
    for sx in (-1, 1):
        cv2.ellipse(im, (int(x + r + sx * 0.36 * size), int(y + 0.22 * size)), (int(0.14 * size), int(0.14 * size)),
                    0, -90 if sx > 0 else 90, 90 if sx > 0 else 270, color, t, cv2.LINE_AA)
    cv2.rectangle(im, (int(x + 0.44 * size), int(y + 0.56 * size)), (int(x + 0.56 * size), int(y + 0.80 * size)), color, -1)
    cv2.rectangle(im, (int(x + 0.24 * size), int(y + 0.80 * size)), (int(x + 0.76 * size), int(y + 0.95 * size)), color, -1)


def draw_rally_pill(frame, st, s, x_lo=None, x_hi=None):
    """Rounded dark pill at the top centre (y = 20): green dot + `RALLY #2   22 SHOTS   34.0 s` during a rally,
    `WAITING FOR THE SERVE` between points, trophy + `POINT TEAM A / B` for 2.5 s after a point."""
    h, w = frame.shape[:2]
    phase = st.get("phase", "waiting")
    fs = 0.46 * s
    if phase == "rally":
        r = st["rally"]
        parts = [(f"RALLY #{r['number']}", WHITE, 2), (f"{r['shots']} SHOTS", WHITE, 1),
                 (f"{r['seconds']:.1f} s", MUTED, 1)]
        icon = ("dot", (90, 225, 70))
    elif phase == "point" and st.get("last_point"):
        parts = [(f"POINT {SC.TEAM_LABEL[st['last_point']['team']]}", GOLD, 2)]
        icon = ("trophy", GOLD)
    else:
        parts = [("WAITING FOR THE SERVE", (228, 228, 228), 1)]
        icon = ("dot", (236, 236, 236))
    ph = int(30 * s)
    pad, gap, icon_w = int(14 * s), int(16 * s), int(20 * s)
    widths = [text_width(t, fs, th) for t, _, th in parts]
    pw = pad + icon_w + sum(widths) + gap * (len(parts) - 1) + pad
    x_lo = int(12 * s) if x_lo is None else int(x_lo)
    x_hi = w - int(12 * s) if x_hi is None else int(x_hi)
    x = (w - pw) // 2
    if x < x_lo:
        x = x_lo
    if x + pw > x_hi:
        x = max(0, x_hi - pw)
    y = int(20 * s)
    if x < x_lo:                                          # no room beside the scorebug: drop below the top row
        x, y = max(0, (w - pw) // 2), int(96 * s)

    def paint(c):
        c.panel(0, 0, pw - 1, ph - 1, r=ph // 2, bg=(20, 17, 15), alpha=0.82)
        c.seal()
        if icon[0] == "dot":
            cv2.circle(c.img, (pad + int(5 * s), ph // 2), max(3, int(5 * s)), icon[1], -1, cv2.LINE_AA)
        else:
            sz = int(15 * s)
            _draw_trophy(c.img, pad - int(2 * s), (ph - sz) // 2, sz, icon[1])
        tx = pad + icon_w
        for (text, col, th), tw in zip(parts, widths):
            put_text(c.img, text, (tx, ph // 2 + int(5.5 * s)), fs, col, th, s)
            tx += tw + gap
    sig = (tuple(p[0] for p in parts), phase, round(s, 3))
    composite_widget(frame, x, y, hud_widget("rally_pill", sig, (pw, ph), paint))
    return (x, y, x + pw, y + ph)


# ---------------------------------------------------------------- widget 3: top-right TOP VIEW radar
def draw_radar(frame, slot_mgr, now, s, ball=None):
    """Vertical blue court minimap titled TOP VIEW: only the 4 player dots (team colour, white border, label)
    and the live yellow ball dot - no trajectory lines."""
    h, w = frame.shape[:2]
    m = int(16 * s)
    iw = int(118 * s)
    ih = 2 * iw                          # 10 m x 20 m keeps a true 1:2 aspect
    pad = int(8 * s)
    title_h = int(24 * s)
    mw, mh = iw + 2 * pad, ih + 2 * pad + title_h
    mx1, my1 = w - mw - m, m
    lx1, ly1 = pad, pad + title_h        # inner court origin, panel-local

    def lpx(xm, ym, ox=0, oy=0):
        return (int(ox + lx1 + (_clampf(float(xm), 0.0, COURT_WIDTH_M) / COURT_WIDTH_M) * (iw - 1)),
                int(oy + ly1 + (_clampf(float(ym), 0.0, COURT_LENGTH_M) / COURT_LENGTH_M) * (ih - 1)))

    def chrome(c):                       # static court: rendered once per size, then cached
        c.panel(0, 0, mw - 1, mh - 1, r=int(8 * s), bg=(20, 17, 15), alpha=0.62)
        c.seal()
        text_centered(c.img, "TOP VIEW", mw // 2, pad + int(15 * s), 0.44 * s, WHITE, 2, s)
        cv2.rectangle(c.img, (lx1, ly1), (lx1 + iw - 1, ly1 + ih - 1), COURT_BLUE, -1)
        lt = max(1, int(round(s)))
        cv2.rectangle(c.img, (lx1, ly1), (lx1 + iw - 1, ly1 + ih - 1), (245, 245, 245), max(1, int(round(1.5 * s))))
        for ym in (SERVICE_LINE_NEAR_M, SERVICE_LINE_FAR_M):
            cv2.line(c.img, lpx(0, ym), lpx(COURT_WIDTH_M, ym), (235, 235, 235), lt, cv2.LINE_AA)
        cv2.line(c.img, lpx(COURT_WIDTH_M / 2, SERVICE_LINE_NEAR_M), lpx(COURT_WIDTH_M / 2, SERVICE_LINE_FAR_M),
                 (235, 235, 235), lt, cv2.LINE_AA)
        cv2.line(c.img, lpx(0, NET_Y_M), lpx(COURT_WIDTH_M, NET_Y_M), WHITE, max(2, int(round(2 * s))), cv2.LINE_AA)
    composite_widget(frame, mx1, my1, hud_widget("radar", round(s, 3), (mw, mh), chrome))

    ix1, iy1 = mx1 + lx1, my1 + ly1
    dot_r = max(4, int(round(6 * s)))
    fs = 0.36 * s
    visible = []
    for sid, p in slot_mgr.players.items():
        if p.smoothed_pos_m is None or (now - p.last_seen_time) > max(1.5, getattr(p, "coast_s", 0.8)):
            continue
        visible.append((sid, SLOT_COLORS[sid], lpx(p.smoothed_pos_m[0], p.smoothed_pos_m[1], mx1, my1)))
    for sid, color, (cx, cy) in visible:
        cv2.circle(frame, (cx, cy), dot_r + 1, WHITE, -1, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), dot_r - 1, color, -1, cv2.LINE_AA)
    dot_rects = [(cx - dot_r - 1, cy - dot_r - 1, cx + dot_r + 1, cy + dot_r + 1) for _, _, (cx, cy) in visible]
    label_rects = []
    bounds = (ix1, iy1, ix1 + iw, iy1 + ih)
    for sid, color, (cx, cy) in visible:
        label = f"P{sid}"
        (lw, lh), _ = cv2.getTextSize(label, FONT, fs, 1)
        off = dot_r + int(4 * s)
        options = [(cx + off, cy + lh // 2), (cx - off - lw, cy + lh // 2),
                   (cx - lw // 2, cy - off), (cx - lw // 2, cy + off + lh)]
        best, best_cost = None, None
        for lx, ly in options:
            r = (lx, ly - lh, lx + lw, ly + 2)
            cost = sum(_overlap_area(r, o) for o in dot_rects + label_rects)
            cost += (lw * lh) * (r[0] < bounds[0] or r[2] > bounds[2] or r[1] < bounds[1] or r[3] > bounds[3])
            if best is None or cost < best_cost:
                best, best_cost = (lx, ly, r), cost
            if cost == 0:
                break
        lx, ly, r = best
        label_rects.append(r)
        cv2.putText(frame, label, (lx, ly), FONT, fs, (20, 20, 20), max(2, int(round(3 * s))), cv2.LINE_AA)
        cv2.putText(frame, label, (lx, ly), FONT, fs, WHITE, max(1, int(round(s))), cv2.LINE_AA)
    if ball is not None and ball.visible and ball.court_pos is not None:
        bx, by = lpx(ball.court_pos[0], ball.court_pos[1], mx1, my1)
        br = max(3, int(round(3.5 * s)))
        cv2.circle(frame, (bx, by), br + 1, (20, 20, 20), -1, cv2.LINE_AA)
        cv2.circle(frame, (bx, by), br, BALL_YELLOW, -1, cv2.LINE_AA)
    return (mx1, my1, mx1 + mw, my1 + mh)


# ---------------------------------------------------------------- widget 4: bottom-left MATCH STATS card
def match_stats_rect(frame, s):
    """Rectangle of the bottom-left MATCH STATS card."""
    h = frame.shape[0]
    x0, y0 = int(18 * s), h - int(135 * s)
    return (x0, y0, x0 + int(310 * s), y0 + int(117 * s))


def draw_match_stats(frame, slot_mgr, st, now, s):
    """Translucent dual-team comparison card at (18, H - 135): header + rally summary, then HITS / DISTANCE /
    ATTACK % with the Team A value on the left, Team B on the right and a proportional two-colour bar."""
    h, w = frame.shape[:2]
    cw, ch = int(310 * s), int(117 * s)
    x0, y0 = int(18 * s), h - int(135 * s)

    def content():
        ts = slot_mgr.team_stats()
        rs = (st or {}).get("stats") or {"rallies": 0, "avg_shots": 0.0, "longest": 0}
        a, b = ts["A"], ts["B"]
        rows = (("HITS", str(a["hits"]), str(b["hits"]), a["hits"], b["hits"]),
                ("DISTANCE", f"{a['distance_m']:.0f} m", f"{b['distance_m']:.0f} m", a["distance_m"], b["distance_m"]),
                ("ATTACK %", f"{a['attack_pct']:.0f}%", f"{b['attack_pct']:.0f}%", a["attack_pct"], b["attack_pct"]))
        n = rs["rallies"]
        return rows, f"{n} {'rally' if n == 1 else 'rallies'}  avg {rs['avg_shots']:.1f}  longest {rs['longest']}"
    rows, summary = hud_slow("match_stats", now, content, hz=4.0)

    def paint(c):
        c.panel(0, 0, cw - 1, ch - 1, r=int(10 * s), bg=GLASS, alpha=0.74)
        c.seal()
        px = int(12 * s)
        put_text(c.img, "MATCH STATS", (px, int(21 * s)), 0.46 * s, WHITE, 2, s)
        sw = text_width(summary, 0.34 * s, 1)
        put_text(c.img, summary, (cw - px - sw, int(20 * s)), 0.34 * s, MUTED, 1, s)
        cv2.line(c.img, (px, int(30 * s)), (cw - px, int(30 * s)), (76, 72, 68), 1)
        bx1, bx2 = int(74 * s), cw - int(74 * s)
        bar_h = max(3, int(5 * s))
        for i, (label, va, vb, na, nb) in enumerate(rows):
            cy = int((50 + 25 * i) * s)
            text_centered(c.img, label, cw // 2, cy - int(2 * s), 0.32 * s, MUTED, 1, s)
            total = float(na) + float(nb)
            split = bx1 + int(round((bx2 - bx1) * (float(na) / total if total > 0 else 0.5)))
            ca, cb = (TEAM_COLOR["A"], TEAM_COLOR["B"]) if total > 0 else ((60, 96, 128), (128, 110, 50))
            by = cy + int(3 * s)
            if split - 1 > bx1:
                cv2.rectangle(c.img, (bx1, by), (split - 2, by + bar_h - 1), ca, -1)
            if bx2 > split + 1:
                cv2.rectangle(c.img, (split + 1, by), (bx2, by + bar_h - 1), cb, -1)
            put_text(c.img, va, (px, cy + int(8 * s)), 0.46 * s, TEAM_COLOR["A"], 2, s)
            vw = text_width(vb, 0.46 * s, 2)
            put_text(c.img, vb, (cw - px - vw, cy + int(8 * s)), 0.46 * s, TEAM_COLOR["B"], 2, s)
    composite_widget(frame, x0, y0, hud_widget("match_stats", (rows, summary, round(s, 3)), (cw, ch), paint))
    return (x0, y0, x0 + cw, y0 + ch)


# ---------------------------------------------------------------- operator status / banners
def draw_status_chip(frame, s, fps_val, locked, recording, rec_seconds, now, web=False, display_fps=None):
    """Discreet bottom-right operator chip: `60 FPS | AI 19` = video frames shown per second and, separately, how
    often the AI refreshes its detections (the graphics are motion-predicted in between), then the calibration
    lock and the REC timer."""
    h, w = frame.shape[:2]

    def content():
        mm, ss = divmod(int(rec_seconds), 60)
        rate = f"{'AI ' if web else ''}{fps_val:.0f} FPS" if display_fps is None else \
            f"{display_fps:.0f} FPS | AI {fps_val:.0f}"
        return (rate + ("   LOCKED" if locked else ""), f"REC {mm:02d}:{ss:02d}" if recording else "")
    text, rec = hud_slow("status_chip", now, content, hz=2.0)
    fs = 0.36 * s
    tw = text_width(text, fs, 1)
    rw = (text_width(rec, fs, 1) + int(26 * s)) if rec else 0
    bw, bh = tw + rw + int(20 * s), int(22 * s)
    x1, y1 = w - bw - int(14 * s), h - bh - int(14 * s)

    def paint(c):
        c.panel(0, 0, bw - 1, bh - 1, r=bh // 2, bg=(16, 14, 12), alpha=0.55)
        c.seal()
        put_text(c.img, text, (int(10 * s), bh - int(7 * s)), fs, (205, 205, 205), 1, s)
        if rec:
            put_text(c.img, rec, (int(10 * s) + tw + int(22 * s), bh - int(7 * s)), fs, (90, 90, 255), 1, s)
    composite_widget(frame, x1, y1, hud_widget("status_chip", (text, rec, round(s, 3)), (bw, bh), paint))
    if rec:                                                    # pulsing REC dot animates every frame
        pulse = 0.5 + 0.5 * math.sin(now * 2 * math.pi * 1.2)
        cv2.circle(frame, (x1 + int(10 * s) + tw + int(13 * s), y1 + bh // 2), max(3, int(4 * s)),
                   (0, 0, int(150 + 105 * pulse)), -1, cv2.LINE_AA)
    return (x1, y1, x1 + bw, y1 + bh)


def draw_reconnect_banner(frame, now, s, detail=""):
    """No frame to hold yet (first connect): centred banner with a spinner."""
    h, w = frame.shape[:2]
    bw, bh = int(min(w - 20, 600 * s)), int(84 * s)
    x1, y1 = (w - bw) // 2, int(h * 0.42)
    draw_glass_box(frame, x1, y1, x1 + bw, y1 + bh, bg=(10, 10, 10), alpha=0.62, border=(0, 190, 255))
    r = int(16 * s)
    c = (x1 + int(32 * s), y1 + bh // 2)
    start = int((now * 360) % 360)
    cv2.ellipse(frame, c, (r, r), 0, start, start + 270, (0, 190, 255), max(2, int(3 * s)), cv2.LINE_AA)
    dots = "." * (1 + int(now * 2) % 3)
    tx = x1 + int(64 * s)
    put_text(frame, fit_text("Connecting to Live Stream" + dots, 0.75 * s, 2, bw - int(76 * s)),
             (tx, y1 + int(38 * s)), 0.75 * s, (0, 215, 255), 2, s)
    if detail:
        put_text(frame, fit_text(detail, 0.45 * s, 1, bw - int(76 * s)), (tx, y1 + int(66 * s)), 0.45 * s,
                 (210, 210, 210), 1, s)


RECONNECT_TEXT = "RECONNECTING CAMERA..."


def draw_reconnect_pill(frame, now, s):
    """Tiny bottom-centre pill while the last clean frame is held and the camera handle re-initialises in the
    background: the scorebug, statistics and player graphics stay on screen, nothing else changes."""
    h, w = frame.shape[:2]
    fs = 0.38 * s
    tw = text_width(RECONNECT_TEXT, fs, 1)
    ph = int(22 * s)
    pw = tw + int(40 * s)
    x1, y1 = (w - pw) // 2, h - ph - int(14 * s)

    def paint(c):
        c.panel(0, 0, pw - 1, ph - 1, r=ph // 2, bg=(16, 14, 12), alpha=0.72)
        c.seal()
        put_text(c.img, RECONNECT_TEXT, (int(28 * s), ph - int(7 * s)), fs, (120, 215, 255), 1, s)
    composite_widget(frame, x1, y1, hud_widget("reconnect_pill", round(s, 3), (pw, ph), paint))
    r = max(4, int(5.5 * s))
    start = int((now * 360) % 360)
    cv2.ellipse(frame, (x1 + int(15 * s), y1 + ph // 2), (r, r), 0, start, start + 270, (0, 190, 255),
                max(1, int(round(1.5 * s))), cv2.LINE_AA)
    return (x1, y1, x1 + pw, y1 + ph)


ANALYST_COLORS = {"OPENAI": (150, 220, 80), "GEMINI": (245, 160, 70),     # chip colour per insight source (BGR):
                  "LOCAL": (40, 200, 255)}                                  # green / Gemini blue / amber


def draw_analyst_ticker(frame, s, text, source="LOCAL", x_lo=None, x_hi=None):
    """Small bottom-centre broadcast ticker pill: `AI` chip + the one-line analyst insight. Centred on the
    frame, kept clear of the MATCH STATS card and the status chip (x_lo .. x_hi)."""
    if not text:
        return None
    h, w = frame.shape[:2]
    fs = 0.42 * s
    x_lo = int(12 * s) if x_lo is None else int(x_lo)
    x_hi = w - int(12 * s) if x_hi is None else int(x_hi)
    chip_w, pad, ph = int(30 * s), int(12 * s), int(26 * s)
    text = fit_text(text, fs, 1, max(40, x_hi - x_lo - chip_w - 3 * pad))
    pw = chip_w + text_width(text, fs, 1) + 3 * pad
    x = int(_clampf((w - pw) // 2, x_lo, max(x_lo, x_hi - pw)))
    y = h - ph - int(14 * s)
    col = ANALYST_COLORS.get(source, ANALYST_COLORS["LOCAL"])

    def paint(c):
        c.panel(0, 0, pw - 1, ph - 1, r=ph // 2, bg=(18, 16, 14), alpha=0.80)
        c.seal()
        rounded_rect(c.img, pad // 2, int(5 * s), pad // 2 + chip_w, ph - int(5 * s) - 1, int(7 * s), col)
        text_centered(c.img, "AI", pad // 2 + chip_w // 2, ph - int(8.5 * s), 0.38 * s, (18, 18, 18), 2, s)
        put_text(c.img, text, (chip_w + int(1.5 * pad), ph - int(8.5 * s)), fs, (240, 240, 240), 1, s)
    composite_widget(frame, x, y, hud_widget("analyst_ticker", (text, source, round(s, 3)), (pw, ph), paint))
    return (x, y, x + pw, y + ph)


def draw_toast(frame, s, text):
    """Short operator feedback (exposure mode, lock, source swap) above the bottom edge."""
    if not text:
        return
    h, w = frame.shape[:2]
    text = fit_text(text, 0.6 * s, 2, w * 0.7)
    (tw, th), _ = cv2.getTextSize(text, FONT, 0.6 * s, 2)
    bw, bh = tw + int(32 * s), th + int(22 * s)
    composite_patch(frame, (w - bw) // 2, h - bh - int(70 * s), hud_patch("toast", text, (bw, bh), lambda im: put_text(
        im, text, (int(16 * s), th + int(11 * s)), 0.6 * s, (255, 255, 255), 2, s), (20, 20, 20), (0, 255, 180)), 0.85)


def render_live_hud(frame, slot_mgr, corners_px, fps_val, H=None, source_label="LIVE",
                    recording=False, rec_seconds=0.0, reconnecting=False, reconnect_detail="",
                    hud_mode="full", ball=None, review=None, web=False, now=None,
                    held=False, locked=False, toast="", score=None, frame_ts=None, ticker=None,
                    display_fps=None):
    """
    Draws the PadelIQ broadcast HUD in place. Works for any resolution (scales from 720p). The turf stays clean:
    no court wireframe, no coach panel, no stat cards - the court grid + handles only show in manual calibration.

    Always: player graphics (ground rings, corner brackets, header tags, teammate distance) + the ball comet.
    hud_mode="full":    scorebug (top-left), rally pill (top-centre), TOP VIEW radar (top-right), MATCH STATS
                        (bottom-left).
    hud_mode="compact": scorebug + rally pill only (the web dashboard shows the map and the statistics).
    held=True: the frame is the last clean one, held while the camera re-initialises (tiny RECONNECTING CAMERA...
               pill, no big banner; score, statistics and graphics stay up).
    frame_ts:  capture time of `frame`; player graphics and the ball comet are motion-predicted to that instant,
               so they move with every camera frame between AI ticks (None = predict to `now`).
    ticker:    (text, source) of the AI analyst insight shown as a small bottom-centre pill between points.
    display_fps: video frames per second actually shown; the status chip then reads `60 FPS | AI 19` (fps_val
               is the AI detection rate) instead of the AI rate alone.
    Returns the widget rectangles, plus `tags` (per slot) and `rings` (per slot: cx, cy, rx, ry).
    """
    now = time.time() if now is None else float(now)
    s = hud_scale(frame)
    h, w = frame.shape[:2]
    state = None if review is None else review.state
    manual = state == "manual"
    calibrating = state not in (None, "idle", "confirmed")      # the calibration banner owns the top of the frame

    full = hud_mode != "compact" and slot_mgr is not None
    layout = {"tags": {}, "rings": {}}
    if not manual:
        if slot_mgr is not None:
            # near-court cards keep clear of the MATCH STATS card and of the bottom row (status chip / ticker)
            reserved = [match_stats_rect(frame, s)] if (full and not calibrating) else []
            layout = draw_player_graphics(frame, slot_mgr, now, s, frame_ts=frame_ts, reserved=reserved)
        draw_ball_comet(frame, ball, now, s, frame_ts=frame_ts)
    rects = {"scorebug": (0, 0, 0, 0), "radar": (w, 0, w, 0), "stats": (0, h, 0, h), "pill": (0, 0, 0, 0),
             "tags": layout["tags"], "rings": layout["rings"]}
    if not calibrating:
        st = score.state(now) if score is not None else None
        if full:
            rects["radar"] = draw_radar(frame, slot_mgr, now, s, ball=ball)
        if st is not None:
            rects["scorebug"] = draw_scorebug(frame, st, s)
            rects["pill"] = draw_rally_pill(frame, st, s, x_lo=rects["scorebug"][2] + int(12 * s),
                                            x_hi=rects["radar"][0] - int(12 * s))
        if full:
            rects["stats"] = draw_match_stats(frame, slot_mgr, st, now, s)
    draw_calibration_review(frame, review, now, s, web=web)
    rects["chip"] = draw_status_chip(frame, s, fps_val, locked, recording, rec_seconds, now, web=web,
                                     display_fps=display_fps)
    if reconnecting:
        if held:
            rects["reconnect"] = draw_reconnect_pill(frame, now, s)
        else:
            draw_reconnect_banner(frame, now, s, reconnect_detail)
    elif ticker and not calibrating:                            # the bottom-centre slot shows one pill at a time
        rects["ticker"] = draw_analyst_ticker(frame, s, ticker[0], ticker[1],
                                              x_lo=rects["stats"][2] + int(12 * s),
                                              x_hi=rects["chip"][0] - int(12 * s))
    draw_toast(frame, s, toast)
    return rects


# =====================================================================
# 8. Recording
# =====================================================================
class LiveRecorder:
    """MP4 recorder that never slows the display loop: `write()` only copies the frame into a small queue and a
    background thread encodes. Frames are taken at the container's frame rate (30 fps max), so a 60 fps display
    records in real time instead of slow motion; if the encoder ever falls behind, frames are dropped (counted)
    rather than stalling the broadcast."""
    QUEUE_FRAMES = 6

    def __init__(self, out_dir=APP_DIR):
        self.out_dir = out_dir
        self.writer = None
        self.path = None
        self.size = None
        self.start_time = 0.0
        self.frames = 0
        self.dropped = 0
        self.fps = 30.0
        self._next_due = 0.0
        self._q = None
        self._thread = None

    @property
    def active(self):
        return self.writer is not None

    @property
    def seconds(self):
        return time.time() - self.start_time if self.active else 0.0

    def start(self, frame_size, fps):
        w, h = int(frame_size[0]), int(frame_size[1])
        w, h = w - (w % 2), h - (h % 2)            # encoders prefer even sizes
        fps = float(np.clip(fps, 5.0, 30.0))
        path = os.path.join(self.out_dir, f"padeliq_live_recording_{datetime.now():%Y%m%d_%H%M%S}.mp4")
        for codec in ("mp4v", "avc1"):
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*codec), fps, (w, h))
            if writer.isOpened():
                self.writer, self.path, self.size = writer, path, (w, h)
                self.start_time, self.frames, self.dropped = time.time(), 0, 0
                self.fps, self._next_due = fps, 0.0
                self._q = queue.Queue(maxsize=self.QUEUE_FRAMES)
                self._thread = threading.Thread(target=self._encode_loop, args=(writer, self._q, (w, h)),
                                                name="PadelIQ-recorder", daemon=True)
                self._thread.start()
                log(f"REC started -> {os.path.basename(path)} ({w}x{h} @ {fps:.1f} fps, {codec})")
                return True
            writer.release()
        log("WARNING: could not start recording (no MP4 encoder available).")
        return False

    def write(self, frame):
        """Display loop: queue this frame if one is due. Never blocks (a private copy is queued, the caller may
        reuse its buffer immediately)."""
        if not self.active:
            return
        now = time.time()
        if now < self._next_due:
            return
        period = 1.0 / self.fps
        self._next_due = max(self._next_due + period, now - period)     # steady cadence, no catch-up bursts
        try:
            self._q.put_nowait(frame.copy())
        except queue.Full:
            self.dropped += 1

    def _encode_loop(self, writer, q, size):
        try:
            while True:
                frame = q.get()
                if frame is None:
                    break
                if (frame.shape[1], frame.shape[0]) != size:
                    frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
                writer.write(frame)
                self.frames += 1
        except Exception as exc:
            log(f"Recording error ({exc!r}) - stopping recording.")
            if self.writer is writer:
                self.writer = None
        finally:
            writer.release()

    def stop(self):
        if not self.active:
            return None
        q, thread = self._q, self._thread
        self.writer = None                          # write() stops queueing; the encoder drains what is left
        try:
            q.put(None, timeout=2.0)
        except queue.Full:
            pass
        if thread is not None:
            thread.join(timeout=10.0)
        path, frames = self.path, self.frames
        log(f"REC stopped -> {os.path.basename(path)} ({frames} frames"
            + (f", {self.dropped} dropped" if self.dropped else "") + ")")
        return path


# =====================================================================
# 9. Detector wrapper (never takes the live loop down)
# =====================================================================
class PersonDetector:
    """Hybrid YOLOv8n + YOLOv8n-pose wrapper: provides person boxes, 17 COCO pose keypoints
    (`self.last_keypoints`) for ankle-floor localization, and sports-ball boxes (`self.last_balls`)."""

    WARMUP_FRAMES = 2
    FAR_CONF = 0.12                     # person acceptance above the real net line (behind the black wire mesh)
    NEAR_CONF_MAX = 0.25                # ... and at most this on the camera side of the net
    _K3 = np.ones((3, 3), np.uint8)
    _CLAHE = None

    def __init__(self, model_path="yolov8n.pt", imgsz=640, conf=0.28, backend="auto", pose_stride=2, use_roi=True,
                 provider="auto", rebenchmark=False, far_conf=None, demesh=True):
        self.imgsz, self.conf = imgsz, min(float(conf), self.NEAR_CONF_MAX)
        self.far_conf = float(self.FAR_CONF if far_conf is None else far_conf)
        self.demesh = bool(demesh)
        self.far_zone = None                # (top_row, ((x0, y0), (x1, y1)) real net floor line) in canvas pixels
        self.demesh_ms = 0.0
        self.far_rescued = 0
        self._errors = 0
        self.use_roi = use_roi
        self.last_balls = np.zeros((0, 4), dtype=np.float32)
        self.last_keypoints = []
        # Fastest stable execution provider for THIS machine (benchmarked once, then cached and locked):
        # CUDA FP16 / FP32, OpenVINO GPU, OpenVINO CPU or PyTorch CPU - see padeliq_hardware.py.
        self.provider, self.hw_profile = HW.select_provider(provider, backend, model_path, imgsz, conf, rebenchmark,
                                                            app_dir=APP_DIR)
        self.pose_det = CG.PoseCourtDetector(app_dir=APP_DIR, model_path=model_path, imgsz=imgsz, conf=conf,
                                             backend=backend, provider=self.provider)
        if self.provider and self.pose_det.active_provider != self.provider:
            log(f"AI provider {self.provider} did not load -> running on {self.pose_det.active_provider}")
        self.provider = self.pose_det.active_provider
        self.warmup_ms = self.pose_det.warmup(self.WARMUP_FRAMES)
        self.full_frame_next = False        # set by the slot manager when the court ROI is short of players
        self.full_frame_passes = 0
        self.pose_det.POSE_STRIDE = max(1, int(pose_stride))
        self.pose_det.adaptive_pose = self.pose_det.POSE_STRIDE > 1
        self.model = self.pose_det.det_model or self.pose_det.pose_model
        get_court_ai(self.pose_det)
        if self.pose_det.ready:
            bench = HW.summary_line(self.hw_profile)
            log(f"AI engine ready: provider {self.provider} (locked) | detection {self.pose_det.det_backend} @ "
                f"{self.pose_det.det_imgsz} | pose {self.pose_det.pose_backend} (stride {self.pose_det.POSE_STRIDE}) "
                f"| court ROI {'on' if use_roi else 'off'} | warm-up "
                f"{' / '.join(f'{t:.0f}' for t in self.warmup_ms) or 'n/a'} ms")
            if bench:
                log(f"Hardware benchmark ({'cached' if self.hw_profile.get('cached') else 'fresh'}): {bench}")
        else:
            log("WARNING: YOLO/Pose models unavailable. HUD will run without player detection.")

    @property
    def backend_info(self):
        pd = self.pose_det
        st = pd.stats
        tot = st["pose_crops"] + st["pose_reused"]
        bench = {r["provider"]: r["pipeline"]["median_ms"] for r in self.hw_profile.get("results", []) if r.get("ok")}
        return {"provider": self.provider, "det_backend": pd.det_backend, "det_imgsz": pd.det_imgsz,
                "pose_backend": pd.pose_backend, "half": bool(pd.half),
                "pose_stride": pd.POSE_STRIDE, "roi": list(pd.roi) if pd.roi else None,
                "pose_reuse_pct": round(100.0 * st["pose_reused"] / tot, 1) if tot else None,
                "benchmark_ms": bench or None}

    def set_roi(self, roi):
        self.pose_det.set_roi(roi if self.use_roi else None)

    def set_roi_from_corners(self, corners, frame_shape):
        self.set_roi(CG.PoseCourtDetector.court_roi(corners, frame_shape))

    def set_far_zone(self, top_row, net_line):
        """Far-court half = rows between `top_row` (far baseline) and the REAL white net floor line `net_line`
        (((x0, y0), (x1, y1)) in canvas pixels). None switches the zone logic off (no calibration)."""
        self.far_zone = None if net_line is None else (None if top_row is None else float(top_row),
                                                       ((float(net_line[0][0]), float(net_line[0][1])),
                                                        (float(net_line[1][0]), float(net_line[1][1]))))

    @staticmethod
    def net_row_at(net_line, xs):
        (x0, y0), (x1, y1) = net_line
        xs = np.asarray(xs, np.float64)
        if abs(x1 - x0) < 1e-6:
            return np.full(xs.shape, 0.5 * (y0 + y1))
        return y0 + (xs - x0) * (y1 - y0) / (x1 - x0)

    @classmethod
    def demesh_far_court(cls, frame, top_row, net_line):
        """Fast de-mesh pre-filter for the far half: a 3 x 3 closing removes the dark 1-2 px fence wires that
        cut a small far player into fragments, then CLAHE on the L channel restores local contrast behind the
        grid. Only the far band (far baseline .. real net line) is touched; a copy is returned."""
        h, w = frame.shape[:2]
        (x0, y0), (x1, y1) = net_line
        r1 = int(min(h, max(y0, y1) + 2))
        r0 = int(max(0, (0.10 * h if top_row is None else top_row) - 0.03 * h))
        if r1 - r0 < 16 or frame.ndim != 3:
            return frame
        if cls._CLAHE is None:
            cls._CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 12))
        out = frame.copy()
        band = out[r0:r1]
        cv2.morphologyEx(band, cv2.MORPH_CLOSE, cls._K3, dst=band)
        lab = cv2.cvtColor(band, cv2.COLOR_BGR2LAB)
        lab[..., 0] = cls._CLAHE.apply(lab[..., 0])
        cv2.cvtColor(lab, cv2.COLOR_LAB2BGR, dst=band)
        return out

    def _zone_filter(self, boxes, kps, confs):
        """Keep far-court boxes (bottom above the real net line) from `far_conf` and near-court boxes from
        `conf`; the detector itself ran at the lower floor."""
        if self.far_zone is None or len(boxes) == 0 or confs is None or len(confs) != len(boxes):
            keep = np.ones(len(boxes), bool) if confs is None or len(confs) != len(boxes) else confs >= self.conf
        else:
            rows = self.net_row_at(self.far_zone[1], 0.5 * (boxes[:, 0] + boxes[:, 2]))
            thr = np.where(boxes[:, 3] < rows, self.far_conf, self.conf)
            keep = confs >= thr
        if keep.all():
            return boxes, kps
        return boxes[keep], [k for k, ok in zip(kps, keep) if ok] if kps is not None else kps

    def __call__(self, frame):
        """Returns `(N, 4)` person boxes; populates `self.last_keypoints` and `self.last_balls`."""
        self.last_balls = np.zeros((0, 4), dtype=np.float32)
        self.last_keypoints = []
        if not self.pose_det.ready:
            return np.zeros((0, 4), dtype=np.float32)
        saved_roi = None
        if self.full_frame_next and self.pose_det.roi is not None:
            saved_roi, self.pose_det.roi = self.pose_det.roi, None
            self.full_frame_passes += 1
        self.full_frame_next = False
        try:
            src, thr = frame, self.conf
            if self.far_zone is not None:
                thr = min(self.conf, self.far_conf)          # high-sensitivity pass, zone-filtered below
                if self.demesh:
                    t0 = time.perf_counter()
                    src = self.demesh_far_court(frame, self.far_zone[0], self.far_zone[1])
                    ms = (time.perf_counter() - t0) * 1000.0
                    self.demesh_ms = ms if not self.demesh_ms else 0.9 * self.demesh_ms + 0.1 * ms
            boxes, kps, confs = self.pose_det.detect(src, conf=thr)
            boxes, kps = self._zone_filter(boxes, kps, confs)
            self.last_balls = self.pose_det.last_balls
            self.last_keypoints = kps
            return boxes
        except Exception as exc:
            self._errors += 1
            if self._errors <= 3:
                log(f"Detection error (frame skipped): {exc!r}")
            return np.zeros((0, 4), dtype=np.float32)
        finally:
            if saved_roi is not None and self.pose_det.roi is None:
                self.pose_det.roi = saved_roi


# =====================================================================
# 10. Main live loop
# =====================================================================
def prepare_canvas(raw, min_height, rotation=0):
    """Rotate (0/90/180/270) BEFORE any resize, never squash a portrait buffer (pillarboxed 16:9 instead), then
    upscale low-res streams (ESP32 640x480 / 800x600) so HUD text stays crisp."""
    if raw.ndim == 2:
        raw = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
    elif raw.shape[2] == 4:
        raw = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)
    if rotation or raw.shape[0] > raw.shape[1]:
        raw = ORI.landscape(raw, rotation)
    h, w = raw.shape[:2]
    if min_height and h < min_height:
        f = min_height / float(h)
        return cv2.resize(raw, (int(round(w * f)), int(min_height)), interpolation=cv2.INTER_LINEAR)
    return raw


def fit_to_window(img, win, cache):
    """The Win32 HighGUI backend stretches imshow() images to the window (WINDOW_KEEPRATIO is ignored), so the HUD
    is letterboxed to the window's aspect here: fonts and the minimap are never squashed, in any window size."""
    now = time.time()
    if now - cache.get("t", 0) > 0.25:
        try:
            cache["rect"] = cv2.getWindowImageRect(win)
        except Exception:
            cache["rect"] = None
        cache["t"] = now
    rect = cache.get("rect")
    if not rect or rect[2] <= 0 or rect[3] <= 0:
        return img
    h, w = img.shape[:2]
    ar_win, ar = rect[2] / float(rect[3]), w / float(h)
    if abs(ar_win / ar - 1.0) < 0.01:
        return img
    if ar_win > ar:
        pad = int(round(h * ar_win)) - w
        return cv2.copyMakeBorder(img, 0, 0, pad // 2, pad - pad // 2, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    pad = int(round(w / ar_win)) - h
    return cv2.copyMakeBorder(img, pad // 2, pad - pad // 2, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))


def placeholder_frame(size=(1280, 720)):
    w, h = size
    img = np.zeros((h, w, 3), dtype=np.uint8)
    grad = np.linspace(25, 55, h, dtype=np.uint8)[:, None]
    img[:, :, 0] = grad
    img[:, :, 1] = (grad * 0.6).astype(np.uint8)
    img[:, :, 2] = (grad * 0.3).astype(np.uint8)
    return img


class LiveSession:
    def __init__(self, spec, args, cam_getter=None):
        self.spec = spec
        self.args = args
        self.cam_getter = cam_getter
        self.save_path, self.load_paths = calibration_files_for(spec.kind)
        self.canvas_shape = None
        self.corners = None
        self.H = None
        self.slot_mgr = LiveSlotManager(None)
        self.recorder = LiveRecorder()
        self.fps = 0.0
        self.quit = False
        self.last_recording = None
        self.review = CalibrationReview()
        self.scene_cut = CG.SceneCutDetector()
        self.applied_version = -1
        self.calib_frames = deque(maxlen=24)
        self._last_calib_grab = 0.0
        self.ball = PadelBallTracker()
        self.score = SC.PadelScoreEngine()
        self.score.listeners.append(self._on_point)
        # Optional background commentator (OpenAI gpt-4o-mini or the local rule engine). It only ever receives a
        # stats dict through a 2-slot queue: capture, AI, tracking, scoring and rendering never wait for it.
        self.analyst = AN.BroadcastAnalyst(enabled=not getattr(args, "no_analyst", False),
                                           context_fn=self.analyst_context,
                                           vision=not getattr(args, "no_vision_audit", False), log_fn=log,
                                           scene=not getattr(args, "no_vision_audit", False))
        self.score.listeners.append(self.analyst.on_point)
        # Scene & obstruction supervisor feedback loop (fence beam, evictions, shirt anchors): see SceneLink.
        self.scene_link = SceneLink(self.slot_mgr, self.ball, self.analyst, log_fn=log)
        # Cloud ball referee: every new ball track is shown once to Gemini / OpenAI; "not the ball" ends it.
        self.ball_audit = BallAudit(self.analyst, self.ball, log_fn=log)
        self.ball_audit.on_reject = self._void_rally_of_rejected_track
        self._outage_t0 = None              # camera glitch in progress since (None = picture is live)
        self.last_boxes = np.zeros((0, 4), np.float32)
        self.last_yolo_balls = np.zeros((0, 4), np.float32)
        self.last_kps = []
        self.last_det_ts = None
        self.lock = threading.RLock()       # display loop <-> async AI worker (slot manager / geometry)
        self.calib_locked = False           # [L]: geometry keys / scene-cut re-calibration disabled on stage
        self.roi_setter = None              # detector.set_roi (court-ROI guided inference)
        self.far_zone_setter = None         # detector.set_far_zone (far-court de-mesh + 0.12 acceptance zone)
        self._guard_version = -1            # review version already judged by the weak-lock guard
        self._weak_best = None              # (confidence, corners, info) best of the weak scans so far
        self._weak_rescans = 0
        self._exposure_lock_version = None  # review version whose confirmation locked the webcam exposure
        self._scene_cut_gate_logged = False
        self._roi_key = None
        self._stash = {}                    # per-source confirmed calibration (F12 swaps)
        self.epoch = 0                      # bumps on source swaps: stale AI results are dropped
        self._toast = ("", 0.0)
        self.rotation = 0                   # 0/90/180/270 applied to every camera frame before anything else
        self.pending_autolock = False       # confirm + lock the court as soon as auto-calibration lands
        self.last_raw = None                # newest un-rotated camera frame (orientation check)

    # --------------------------------------------------------- orientation
    def set_rotation(self, deg, auto_lock=False, why=""):
        """Lock held. New rotation -> fresh geometry + court re-calibration on the next (rotated) frame."""
        self.rotation = ORI.norm_deg(deg)
        self.epoch += 1
        self.corners = self.H = None
        self.canvas_shape = None            # ensure_geometry() restarts auto-calibration on the next frame
        self.review.reset()
        self.slot_mgr.set_homography(None)
        self.slot_mgr.reset_players()
        self.ball.reset()
        self.scene_cut.reset()
        self.calib_frames.clear()
        self.last_boxes, self.last_yolo_balls, self.last_kps = np.zeros((0, 4), np.float32), np.zeros((0, 4), np.float32), []
        self.pending_autolock = bool(auto_lock)
        self.toast(f"Camera rotation {self.rotation} deg{(' - ' + why) if why else ''} - re-calibrating court", 2.5)

    def auto_orient(self, raw, auto_lock=False, first=False):
        """Lock held. Score the current rotation; below 55 % test 90 CW / 90 CCW / 180 and take the most upright."""
        deg, score, scores = ORI.detect_orientation(raw, None if first else self.rotation)
        log(f"Orientation check {raw.shape[1]}x{raw.shape[0]}: " +
            ", ".join(f"{d} deg {v:.0f}%" for d, v in scores.items()) + f" -> {deg} deg")
        self.set_rotation(deg, auto_lock=auto_lock, why=f"auto-orientation {score:.0f}%")
        return deg

    def _autolock_tick(self):
        rv = self.review
        if not self.pending_autolock:
            return
        if rv.state == "review" and rv.corners is not None and self.corners is not None:
            self.pending_autolock = False
            if rv.confirm("auto (orientation lock)") and self.canvas_shape is not None:
                self.save_confirmed(self.canvas_shape)
                self.calib_locked = True
                self.toast(f"Court locked at {self.rotation} deg ({rv.info.get('confidence_pct')}%) - analytics live", 3.0)
        elif rv.state == "failed":
            self.pending_autolock = False
            self.toast("Court not found - press [R] to rotate or [C] to drag corners", 3.5)

    def _on_point(self, ev):
        st = ev["score"]
        log(f"POINT {SC.TEAM_LABEL[ev['team']]} ({'auto: ' + ev['reason'] if ev['auto'] else 'manual'}) -> "
            f"{st['points']['A']} : {st['points']['B']} | Games {st['games']['A']}-{st['games']['B']}")

    def analyst_context(self):
        """Live facts for the analyst (plain reads, no I/O)."""
        return build_analyst_context(self.slot_mgr, self.ball)

    def note_camera(self, degraded, now=None):
        """Display loop, once per tick: bridges a camera glitch. While the picture is away nothing is reset -
        score, calibration, player statistics and identities stay exactly as they are. When it returns, the
        rally timers skip the outage (missing frames are never scored as 'no return') and the ball track
        restarts cleanly. Returns the outage length in seconds on the tick the picture comes back."""
        now = time.time() if now is None else now
        if degraded:
            if self._outage_t0 is None:
                self._outage_t0 = now
            return None
        if self._outage_t0 is None:
            return None
        gap, self._outage_t0 = now - self._outage_t0, None
        self.score.shift_time(gap)
        self.ball.reset_track()
        return gap

    # --------------------------------------------------------- stage helpers
    def _void_rally_of_rejected_track(self, verdict):
        """A rally that was STARTED by a track the referee just ruled not the ball never happened: no point."""
        sc = self.score
        st = getattr(sc, "rally_started", None)
        if sc.rally_active and st is not None and st >= self.ball.track_since - 0.5:
            if sc.void_rally(reason=verdict.get("what")):
                log(f"Rally voided: it was started by a '{verdict.get('what')}' track, not the ball")

    def toast(self, msg, secs=2.2):
        self._toast = (msg, time.time() + secs)
        log(msg)

    def toast_text(self, now=None):
        msg, until = self._toast
        return msg if msg and (now or time.time()) < until else ""

    def set_lock(self, locked):
        rv = self.review
        if locked:
            if rv.state in ("review", "manual") and rv.confirm("operator (lock)") and self.canvas_shape is not None:
                self.save_confirmed(self.canvas_shape)
            if rv.state != "confirmed":
                self.toast("Confirm the court calibration before locking it")
                return False
        self.calib_locked = bool(locked)
        self.toast("Calibration Locked - geometry keys disabled" if locked else "Calibration Unlocked")
        return True

    def _update_roi(self):
        if self.roi_setter is None:
            return
        rv = self.review
        key = (rv.state == "confirmed", rv.version, self.canvas_shape, self.applied_version)
        if key == self._roi_key:
            return
        self._roi_key = key
        roi = None
        if key[0] and self.corners is not None and self.canvas_shape is not None:
            roi = CG.PoseCourtDetector.court_roi(self.corners, self.canvas_shape)
        self.roi_setter(roi)
        if roi:
            log(f"Court-ROI guided inference: detector crop {roi[2] - roi[0]}x{roi[3] - roi[1]} at ({roi[0]}, {roi[1]})")
        if self.far_zone_setter is not None:
            zone = self.slot_mgr.far_zone(self.canvas_shape) if (key[0] and self.H is not None) else None
            self.far_zone_setter(*(zone or (None, None)))
            if zone:
                (x0, y0), (x1, y1) = zone[1]
                log(f"Far-court zone: rows {int(zone[0] or 0)} .. net line {y0:.0f}-{y1:.0f} px -> de-mesh + "
                    f"conf {PersonDetector.FAR_CONF:.2f} (near {self.args.conf if hasattr(self.args, 'conf') else 0.25:.2f})")

    @staticmethod
    def _src_key(spec):
        return f"{spec.kind}:{spec.source}"

    def switch_source(self, new_spec):
        """F12 hot-swap: stash this source's confirmed calibration, restore the target's (or start a fresh one)."""
        if self.spec is not None and self.review.state == "confirmed" and self.corners is not None \
                and self.canvas_shape is not None:
            self._stash[self._src_key(self.spec)] = {
                "corners": self.corners.copy(), "info": dict(self.review.info), "shape": self.canvas_shape,
                "locked": self.calib_locked, "floor_mask": self.slot_mgr.floor_mask,
                "floor_top_y": self.slot_mgr.floor_top_y, "rotation": self.rotation}
        self.spec = new_spec
        self.pending_autolock = False
        self.save_path, self.load_paths = calibration_files_for(new_spec.kind)
        self.epoch += 1
        self.slot_mgr.reset_players()
        self.ball.reset()
        self.scene_cut.reset()
        self.calib_frames.clear()
        self.last_boxes, self.last_yolo_balls, self.last_kps = np.zeros((0, 4), np.float32), np.zeros((0, 4), np.float32), []
        st = self._stash.get(self._src_key(new_spec))
        if st:
            self.canvas_shape = st["shape"]
            self.corners = st["corners"].copy()
            self.H = compute_homography(self.corners)
            self.review.restore(self.corners, st["info"], st["shape"])
            self.applied_version = self.review.version
            self.slot_mgr.set_homography(self.H)
            self.slot_mgr.floor_mask, self.slot_mgr.floor_top_y = st["floor_mask"], st["floor_top_y"]
            self.ball.set_geometry(self.H, self.canvas_shape)
            self.calib_locked = st["locked"]
            self.rotation = st.get("rotation", 0)
        else:
            self.canvas_shape = None
            self.corners = self.H = None
            self.review.reset()
            self.calib_locked = False
            self.rotation = 0
        self._roi_key = None
        self._update_roi()

    # --------------------------------------------------------- auto-calibration review
    def _frames_for_calibration(self):
        # Fast 15-frame collection directly from live camera (~0.75-1.1s) so convergence finishes in 1.0-1.8s!
        cam = self.cam_getter() if callable(self.cam_getter) else None
        if cam is not None:
            collected = list(self.calib_frames)[-6:]
            last_id = -1
            t_end = time.time() + 0.75
            while time.time() < t_end and len(collected) < 15:
                raw, fid, _ = cam.read_latest()
                if raw is not None and fid != last_id:
                    last_id = fid
                    collected.append(prepare_canvas(raw, self.args.hud_min_height, self.rotation))
                else:
                    time.sleep(0.012)
            if len(collected) >= 5:
                return collected
        if self.spec.kind == "file":
            return [prepare_canvas(f, self.args.hud_min_height, self.rotation)
                    for f in collect_calibration_frames(self.spec, count=16)]
        end = time.time() + 1.4
        while time.time() < end and len(self.calib_frames) < 15:
            time.sleep(0.04)
        return list(self.calib_frames)

    def start_auto_calibration(self, seed_frame=None):
        self.calib_frames.clear()
        if seed_frame is not None:
            self.calib_frames.append(seed_frame.copy())
            self.scene_cut.set_reference(seed_frame)
        self.review.start(self._frames_for_calibration, self.canvas_shape, seed_frame=seed_frame)

    def note_frame(self, canvas):
        now = time.time()
        if self.review.state == "detecting" and now - self._last_calib_grab > 0.045:
            self.calib_frames.append(canvas.copy())
            self._last_calib_grab = now
        elif self.review.state in ("review", "confirmed", "failed") and not self.calib_locked \
                and not self.scene_cut_disabled():
            # Automatic Scene-Cut Detector: re-calibrate immediately if stream cuts to a new court/angle!
            cut, metrics = self.scene_cut.update(canvas, now=now)
            if cut:
                log(f"Scene cut detected (HSV diff={metrics.get('hist_diff')}, SSIM={metrics.get('ssim')}) "
                    f"-> triggering fast 15-frame court re-calibration!")
                self.corners = None
                self.H = None
                self.slot_mgr.set_homography(None)
                self.slot_mgr.reset_players()
                self.ball.reset()
                self.start_auto_calibration(seed_frame=canvas)

    def scene_cut_disabled(self):
        """Live hardware webcams never re-calibrate on their own once the court is confirmed: a fixed balcony
        camera does not cut to another court, and an exposure step must never reset a match. [A] / [C] still
        re-calibrate on request (replays / streams keep the automatic scene-cut detector)."""
        if self.spec.kind != "webcam" or self.review.state != "confirmed":
            return False
        if not self._scene_cut_gate_logged:
            self._scene_cut_gate_logged = True
            log("Live webcam: court confirmed -> automatic scene-cut re-calibration disabled ([A] / [C] re-calibrate)")
        return True

    def _lock_webcam_exposure(self):
        """Once per confirmed calibration: freeze the webcam's exposure mode (no guard toggles mid-match)."""
        rv = self.review
        if rv.state != "confirmed" or self._exposure_lock_version == rv.version:
            return
        self._exposure_lock_version = rv.version
        cam = self.cam_getter() if callable(self.cam_getter) else None
        if cam is not None and getattr(cam, "kind", "") == "webcam" and hasattr(cam, "lock_exposure"):
            cam.lock_exposure("court calibration confirmed")

    def sync_review(self, canvas_shape):
        """Apply review corners + primary floor mask to tracker; save on confirmation."""
        self._guard_weak_lock()
        if self.review.tick():
            self.save_confirmed(canvas_shape)
        rv = self.review
        self._lock_webcam_exposure()
        if rv.version != self.applied_version and rv.corners is not None:
            H = compute_homography(rv.corners)
            if H is not None:
                ai = get_court_ai()
                self.corners, self.H = rv.corners.copy(), H
                self.slot_mgr.set_homography(
                    H, floor_mask=ai.last_floor_mask, floor_top_y=rv.info.get("floor_top_y", ai.last_floor_top_y),
                    floor_bottom_y=rv.info.get("floor_bottom_y"), occluder_bottom_y=rv.info.get("occluder_bottom_y"),
                    turf_lab=rv.info.get("lab_median"),
                )
                if rv.drag_idx is None and not rv.info.get("provisional"):
                    self.slot_mgr.reset_players()
                self.ball.set_geometry(H, (canvas_shape[0], canvas_shape[1]))
            self.applied_version = rv.version
        self._autolock_tick()
        self._update_roi()

    WEAK_LOCK_PCT = 90.0                # an auto lock below this (or an oblique / low-baseline solve) is weak
    WEAK_RESCANS = 2                    # ... and is re-scanned this many times before the best one is trusted

    def _read_saved_calibration(self):
        """(corners scaled to the canvas, info, confidence) of this camera's saved calibration, or None."""
        try:
            if self.canvas_shape is None or not os.path.isfile(self.save_path):
                return None
            with open(self.save_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict) or data.get("source_label") != self.spec.label:
                return None
            pts = np.array(data.get("corners", []), dtype=np.float32)
            size = data.get("frame_size")
            if pts.shape != (4, 2) or not size or size[0] <= 0 or size[1] <= 0:
                return None
            h, w = self.canvas_shape
            pts[:, 0] *= w / float(size[0])
            pts[:, 1] *= h / float(size[1])
            if compute_homography(pts) is None:
                return None
            info = {k: v for k, v in data.items() if k not in ("corners", "frame_size")}
            return pts, info, float(data.get("confidence_pct") or 0.0)
        except Exception:
            return None

    @classmethod
    def _is_weak(cls, info):
        conf = float(info.get("confidence_pct") or 0.0)
        return (conf < cls.WEAK_LOCK_PCT or str(info.get("angle", "")).lower() == "oblique"
                or "low_baseline" in str(info.get("solver_mode", "")))

    def _guard_weak_lock(self):
        """A fixed balcony camera must never run a match on a weak court lock (the 84.9 % 'Oblique' solve put
        the net line on the fence beam and lost both far players). On a weak auto result: 1) a stronger saved
        calibration of this very camera is restored instead; 2) otherwise the court is re-scanned up to
        WEAK_RESCANS times and the best scan is the one that auto-confirms."""
        rv = self.review
        if rv.state != "review" or rv.corners is None or rv.info.get("provisional") or rv.version == self._guard_version:
            return
        self._guard_version = rv.version
        conf = float(rv.info.get("confidence_pct") or 0.0)
        if not self._is_weak(rv.info):
            self._weak_best, self._weak_rescans = None, 0
            return
        saved = self._read_saved_calibration()
        if saved is not None and saved[2] >= max(self.WEAK_LOCK_PCT, conf + 3.0) and not self._is_weak(saved[1]):
            corners, info, sconf = saved
            rv.restore(corners, dict(info, confirmed_by=f"restored saved lock ({sconf:.1f}%)"), self.canvas_shape)
            log(f"Weak court lock ({conf:.1f}%, {rv.info.get('angle') or 'n/a'}) -> restored this camera's saved "
                f"{sconf:.1f}% calibration instead ([A] re-scans, [C] drags the corners)")
            self._weak_best, self._weak_rescans = None, 0
            return
        if self._weak_best is None or conf > self._weak_best[0]:
            self._weak_best = (conf, rv.corners.copy(), dict(rv.info))
        if self._weak_rescans < self.WEAK_RESCANS:
            self._weak_rescans += 1
            log(f"Weak court lock ({conf:.1f}%, {rv.info.get('angle') or 'n/a'}, {rv.info.get('solver_mode') or 'n/a'}) "
                f"-> re-scanning ({self._weak_rescans}/{self.WEAK_RESCANS}) before it is trusted")
            self.start_auto_calibration()
            return
        bc, bcorners, binfo = self._weak_best
        if bc > conf + 0.5:
            with rv.lock:
                rv._set_corners(bcorners)
                rv.info = dict(binfo)
                rv.review_since = time.time()
            log(f"Best of {self.WEAK_RESCANS + 1} scans kept: {bc:.1f}% ([A] re-scan / [C] drag corners if the net line is off)")
        self._weak_best, self._weak_rescans = None, 0

    def save_confirmed(self, canvas_shape):
        if self.corners is None:
            return
        by = str(self.review.confirmed_by or "")
        new_conf = float(self.review.info.get("confidence_pct") or 0.0)
        old = self._read_saved_calibration()
        if old is not None and by.startswith("auto") and old[2] >= self.WEAK_LOCK_PCT and new_conf < old[2] - 3.0:
            log(f"Calibration file kept: the saved {old[2]:.1f}% lock is stronger than this {new_conf:.1f}% auto lock")
            return                                      # an operator-confirmed calibration always saves
        extra = dict(self.review.info, source_label=self.spec.label)
        extra = {k: v for k, v in extra.items() if k not in ("corners", "frame_size")}
        try:
            save_calibration(self.save_path, self.corners, (canvas_shape[0], canvas_shape[1], 3), extra=extra)
        except Exception as exc:
            log(f"Could not save calibration: {exc}")

    def ensure_geometry(self, canvas):
        shape = canvas.shape[:2]
        if shape == self.canvas_shape:
            return
        if self.corners is not None and self.canvas_shape is not None and aspect_changed(self.canvas_shape, shape):
            log(f"Frame aspect changed {self.canvas_shape[1]}x{self.canvas_shape[0]} -> {shape[1]}x{shape[0]} "
                f"(phone rotated / lens switched) -> fresh court calibration.")
            self.corners = self.H = None
            self.review.reset()
        if self.corners is not None and self.canvas_shape is not None:
            oh, ow = self.canvas_shape
            self.corners = self.corners * np.array([shape[1] / ow, shape[0] / oh], dtype=np.float32)
            self.H = compute_homography(self.corners)
            log(f"Stream resolution changed {ow}x{oh} -> {shape[1]}x{shape[0]}; court corners rescaled.")
        else:
            # NO fake static trapezoid fallback! Start cleanly with True AI CourtGeometryAI lock.
            self.corners = None
            self.H = None
        self.canvas_shape = shape
        self.slot_mgr.set_homography(self.H)
        self.slot_mgr.reset_players()
        self.ball.set_geometry(self.H, shape)
        if self.review.state == "idle":
            self.start_auto_calibration(seed_frame=canvas)

    def handle_key(self, key, clean_canvas=None, hud_frame=None):
        if key < 0 or key == 255:
            return
        ch = chr(key).lower() if key < 256 else ""
        rv = self.review
        cam = self.cam_getter() if callable(self.cam_getter) else None
        if ch == "l":
            self.set_lock(not self.calib_locked)
            return
        if ch in ("1", "2"):                    # instant manual score override (always allowed)
            self.score.point("A" if ch == "1" else "B", reason=f"manual [{ch}]")
            return
        if ch == "0":
            self.score.reset()
            self.toast("Score reset: 0 : 0 | Games 0-0")
            return
        if ch == "u":
            self.toast("Last point undone" if self.score.undo() else "Nothing to undo")
            return
        if ch == "g":
            on = self.score.set_golden_point(not self.score.golden_point)
            self.toast("Scoring: golden point at 40-40" if on else "Scoring: advantage at 40-40")
            return
        if ch == "e":
            if cam is None or cam.kind != "webcam":
                self.toast("Exposure control applies to USB webcams")
            else:
                cam.toggle_exposure()
                self.toast(f"Camera: {cam.exposure_label}")
            return
        if ch == "k":
            if cam is not None and cam.kind == "webcam":
                cam.open_driver_settings()
                self.toast("Camera driver settings (Power Line Frequency 50 Hz)")
            return
        if ch == "o":
            if cam is not None and cam.kind == "webcam" and hasattr(cam, "refocus"):
                cam.refocus()
                self.toast(f"Autofocus running - lens locks again in {AF_SETTLE_S:.1f} s")
            else:
                self.toast("Focus lock applies to USB webcams")
            return
        if self.calib_locked and (ch in ("c", "a", "n", "h") or (rv.state == "manual" and key == 27)):
            self.toast("Calibration is locked - press [L] to unlock")
            return
        if rv.state == "manual" and key == 27:
            with rv.lock:
                rv.state, rv.review_since = "review", time.time()
            return
        if key in (13, 10) or ch == "y" or (rv.state == "manual" and ch == "c"):
            if rv.confirm("operator") and self.canvas_shape is not None:
                self.save_confirmed(self.canvas_shape)
            return
        if ch == "c":
            if clean_canvas is None:
                log("Calibration needs a live frame - waiting for the stream.")
                return
            rv.enter_manual(self.corners, clean_canvas.shape)
            log("Manual calibration: drag TL/TR/BR/BL/NET-L/NET-R handles ([N] = click 4 fresh corners, [Enter/C] lock)")
            return
        if ch == "a":
            log("Re-scanning court geometry ...")
            if self.last_raw is not None:
                self.auto_orient(self.last_raw, auto_lock=self.spec.kind == "mobile")
            else:
                self.start_auto_calibration(seed_frame=clean_canvas)
            return
        if ch == "r":                       # always allowed: rotating invalidates the geometry -> re-lock after
            self.calib_locked = False
            new = ORI.norm_deg(self.rotation + 90)
            upright = self.last_raw is None or \
                ORI.orientation_score(ORI.landscape(self.last_raw, new))[0] >= ORI.MIN_CONF
            self.set_rotation(new, auto_lock=self.spec.kind == "mobile" and upright, why="[R]")
            if not upright:                  # never auto-lock a court that looks sideways / upside down
                self.toast(f"Rotated to {new} deg - court does not look upright: press [R] again or [A] to auto-orient", 3.5)
            return
        if rv.state == "manual" and ch == "n":
            rv.toggle_click_mode()
            return
        if rv.state == "manual" and ch == "h":
            rv.cycle_reference()
            return
        if key == 27 or ch == "q":
            self.quit = True
        elif ch == "x":
            self.slot_mgr.reset_players()
            log("All player stats reset.")
        elif ch == "s":
            if self.recorder.active:
                self.last_recording = self.recorder.stop()
            elif hud_frame is not None:
                self.recorder.start((hud_frame.shape[1], hud_frame.shape[0]), self.fps or 15.0)
            else:
                log("Recording needs a live frame - waiting for the stream.")


class AsyncAIWorker:
    """Runs YOLO + pose on the newest submitted canvas in a background thread (single slot, drop-oldest), so the
    desktop window shows every camera frame at native FPS while boxes are velocity-predicted between AI ticks."""

    def __init__(self, detector, session):
        self.detector, self.session = detector, session
        self.cond = threading.Condition()
        self.pending = None
        self.inferred = 0
        self.latency_ms = 0.0
        self.rate = 0.0
        self._times = deque(maxlen=20)
        self.lock_ms = deque(maxlen=300)    # time the tracker update held the session lock, per AI tick
        self.running = True
        self.thread = threading.Thread(target=self._loop, name="PadelIQ-AI", daemon=True)
        self.thread.start()

    def submit(self, canvas, ts):
        with self.cond:
            self.pending = (canvas, ts, self.session.epoch)   # overwrite: never process a stale frame
            self.cond.notify()

    def _loop(self):
        s = self.session
        while self.running:
            with self.cond:
                if self.pending is None:
                    self.cond.wait(0.1)
                job, self.pending = self.pending, None
            if job is None:
                continue
            canvas, ts, epoch = job
            try:
                t0 = time.perf_counter()
                boxes = self.detector(canvas)
                self.latency_ms = 0.8 * self.latency_ms + 0.2 * (time.perf_counter() - t0) * 1000 if self.inferred \
                    else (time.perf_counter() - t0) * 1000
                # Candidate filtering + clothing signatures are read-only: done here, outside the session lock.
                # Only the short identity assignment below is serialised with the display loop.
                kps = self.detector.last_keypoints
                prep = s.slot_mgr.prepare_detections(boxes, now=ts, keypoints=kps, frame_shape=canvas.shape,
                                                     frame=canvas) if s.canvas_shape == canvas.shape[:2] else None
                t_lock = time.perf_counter()
                with s.lock:
                    if prep is not None and s.canvas_shape == canvas.shape[:2] and s.epoch == epoch:
                        s.last_boxes, s.last_yolo_balls = boxes, self.detector.last_balls
                        s.last_kps, s.last_det_ts = kps, ts
                        s.slot_mgr.commit_detections(prep)
                        if s.slot_mgr.wants_full_frame(ts):
                            self.detector.full_frame_next = True
                self.lock_ms.append((time.perf_counter() - t_lock) * 1000.0)
                self.inferred += 1
                now = time.time()
                self._times.append(now)
                if len(self._times) > 1:
                    self.rate = (len(self._times) - 1) / max(1e-3, self._times[-1] - self._times[0])
            except Exception as exc:
                log(f"AI worker error (frame skipped): {exc!r}")
                time.sleep(0.05)

    def stop(self):
        self.running = False
        with self.cond:
            self.cond.notify_all()


_TIMER_RES = {"set": False}


def set_timer_resolution(enable=True):
    """Windows: 1 ms system timer while the engine runs. With the default 15.6 ms tick every short wait in the
    render loop (cv2.waitKey(1), condition timeouts) is rounded up to a whole tick, which caps a 60 fps camera
    at ~45 displayed frames per second. No-op elsewhere; undone at exit."""
    if os.name != "nt" or _TIMER_RES["set"] == bool(enable):
        return False
    try:
        import ctypes
        (ctypes.windll.winmm.timeBeginPeriod if enable else ctypes.windll.winmm.timeEndPeriod)(1)
        _TIMER_RES["set"] = bool(enable)
        return True
    except Exception:
        return False


def tune_runtime_threads():
    """Latency-oriented thread tuning shared by the desktop engine and the web server:
    * GIL switch interval 5 ms -> 2 ms: capture / render / MJPEG threads get the interpreter back sooner while the
      AI thread runs Python-heavy post-processing.
    * torch intra-op threads = cores - 2, leaving cores for capture decode, HUD render and JPEG encode
      (OpenCV and torch release the GIL inside their kernels).
    * 1 ms Windows timer resolution so the render loop really paces at the camera's 60 fps."""
    sys.setswitchinterval(0.002)
    set_timer_resolution(True)
    try:
        import atexit
        atexit.register(set_timer_resolution, False)
    except Exception:
        pass
    try:
        import torch
        torch.set_num_threads(max(2, (os.cpu_count() or 4) - 2))
    except Exception:
        pass


class SessionMobileController:
    """Lets the paired phone drive the desktop LiveSession calibration (padeliq_mobile_bridge.MobileController).
    Called from the HTTPS bridge thread; every geometry change honours the stage calibration lock."""

    def __init__(self, session):
        self.s = session
        self.last_canvas = None
        self.phone_ready = False            # set on the first phone frame -> the display loop swaps sources
        self.reorient_at = 0.0              # phone rotated -> display loop re-runs the orientation check

    def _active(self):
        return self.s.spec is not None and self.s.spec.kind == "mobile"

    def _unlocked(self):
        if self.s.calib_locked:
            raise ValueError("calibration is locked on stage - press [L] on the PC to unlock")

    def calibration_snapshot(self):
        s, now = self.s, time.time()
        if not self._active():
            return {"state": "idle", "corners": None, "frame_shape": None, "locked": s.calib_locked,
                    "rotation": s.rotation}
        rv = s.review
        st = rv.status()
        with rv.lock:
            corners = None if rv.corners is None else rv.corners.copy()
            version = rv.version
        with s.lock:
            players = sum(1 for p in list(s.slot_mgr.players.values()) if p.is_active(now))
            shape = s.canvas_shape
        return dict(st, corners=corners, frame_shape=shape, version=version, players=players,
                    inference_fps=round(s.fps, 1), locked=s.calib_locked, rotation=s.rotation)

    def auto_detect(self):
        self._unlocked()
        canvas = self.last_canvas
        if not self._active() or canvas is None:
            raise ValueError("no phone frame yet")
        with self.s.lock:
            self.s.start_auto_calibration(seed_frame=canvas)
        end = time.time() + 30.0
        while time.time() < end and self.s.review.state == "detecting":
            time.sleep(0.1)
        rv = self.s.review
        if rv.state == "failed":
            raise ValueError(f"court not found ({rv.error}) - drag the 4 corners manually")
        if rv.corners is None:
            raise ValueError("court detection still running")
        return (f"Court detected: {rv.info.get('confidence_pct') or 0:.0f}% ({rv.info.get('angle') or 'Baseline'}) "
                f"- drag corners to fine-tune, then Lock")

    def preview_corners(self, corners_px):
        self._unlocked()
        s = self.s
        with s.lock:
            if s.canvas_shape is None:
                raise ValueError("no phone frame yet")
            if compute_homography(corners_px) is None:
                raise ValueError("corners must form a convex court in order TL, TR, BR, BL")
            s.review.frame_shape = tuple(s.canvas_shape)
            s.review.set_manual_corners(corners_px, dict(s.review.info, method="phone_touch"))

    def lock(self, corners_px=None):
        s = self.s
        if corners_px is not None:
            self.preview_corners(corners_px)
        with s.lock:
            rv = s.review
            if rv.state != "confirmed" and not rv.confirm("operator (phone)"):
                raise ValueError(f"nothing to lock yet (calibration state: {rv.state})")
            s.sync_review(s.canvas_shape)
            s.save_confirmed(s.canvas_shape)
            if not s.calib_locked:
                s.set_lock(True)
        return "Court locked - live analytics started"

    def on_phone_connected(self, meta):
        self.phone_ready = True

    def on_phone_rotated(self, meta):
        self.reorient_at = time.time() + 0.4    # let frames in flight with the old rotation drain first

    def hud_jpeg(self):
        return None


def start_desktop_mobile_bridge(args, session):
    """QR phone portal for the desktop window. The HTTPS server (cert generation, bind) starts in the background so
    the stage window never freezes. Returns (MB module, hub, controller)."""
    import padeliq_mobile_bridge as MB
    hub = MB.MobileHub(https_port=args.mobile_port, lan_ip=args.lan_ip, token=args.mobile_token or None)
    ctrl = SessionMobileController(session)
    hub.controller = ctrl
    if args.no_https:
        hub.https_error = "disabled with --no-https"
    else:
        threading.Thread(target=lambda: MB.start_https_server(MB.build_https_app(hub), hub,     # FastAPI import +
                                                             os.path.join(APP_DIR, "certs")),  # cert gen off-thread
                         name="PadelIQ-https-start", daemon=True).start()
    log(f"Mobile QR portal: scan the QR code in the window or open {hub.url.split('?')[0]}")
    return MB, hub, ctrl


def draw_qr_overlay(frame, MB, hub, cache):
    """[M] pairing card (QR + URL + link state) in the bottom-right corner, pre-rendered once per state."""
    h, w = frame.shape[:2]
    s = h / 720.0
    state = "connected" if hub.connected else ("ready" if hub.https_enabled else (hub.https_error or "starting"))
    key = (w, h, hub.url, state)
    if cache.get("key") != key:
        q = int(250 * s)
        pad = int(14 * s)
        cw, ch = q + 2 * pad, q + int(96 * s) + 2 * pad
        card = np.full((ch, cw, 3), (24, 18, 12), np.uint8)
        card[pad:pad + q, pad:pad + q] = cv2.resize(hub.qr_image(q), (q, q), interpolation=cv2.INTER_NEAREST)
        y = pad + q + int(24 * s)
        put_text(card, "MOBILE QR PORTAL", (pad, y), 0.6 * s, (0, 255, 180), 2, s)
        put_text(card, fit_text(hub.url.split("?")[0], 0.42 * s, 1, cw - 2 * pad), (pad, y + int(24 * s)),
                 0.42 * s, (235, 235, 235), 1, s)
        msg = {"connected": "Phone connected - starting stream ...", "ready": "Scan with the phone camera  [M] hide"}
        put_text(card, fit_text(msg.get(state, f"HTTPS: {state}"), 0.42 * s, 1, cw - 2 * pad),
                 (pad, y + int(48 * s)), 0.42 * s, (0, 200, 255) if state != "ready" else (180, 180, 180), 1, s)
        cv2.rectangle(card, (0, 0), (cw - 1, ch - 1), (0, 255, 180), max(1, int(2 * s)))
        cache.update(key=key, card=card)
    card = cache["card"]
    ch, cw = card.shape[:2]
    m = int(18 * h / 720.0)
    x0, y0 = max(0, w - cw - m), max(0, h - ch - m - int(40 * h / 720.0))
    roi = frame[y0:y0 + ch, x0:x0 + cw]
    roi[:] = card[:roi.shape[0], :roi.shape[1]]


def run_live_padeliq(args):
    tune_runtime_threads()
    spec = resolve_source(args.source, esp32_ip=args.esp32_ip, video=args.video, backend=args.backend)
    if spec is None:
        log(f"ERROR: no usable video source for --source {args.source!r}. "
            "Use webcam (best camera), 0/1, an http(s)/rtsp URL, an ESP32 IP, a video file, 'sim' or 'auto'.")
        return 2

    test_mode = args.test_run > 0
    soak = (not test_mode) and args.soak_seconds > 0          # timed headless endurance run with memory reports
    display = not (test_mode or soak or args.no_display)
    bench_display = args.bench_display if display else 0.0    # real window for S seconds, then the display rate
    log(f"Source: {spec.label}")

    detector = PersonDetector(args.model, imgsz=args.imgsz, conf=args.conf, backend=args.ai_backend,
                              pose_stride=args.pose_stride, use_roi=not args.no_roi,
                              provider=args.ai_provider, rebenchmark=args.rebenchmark,
                              far_conf=getattr(args, "far_conf", None), demesh=not getattr(args, "no_demesh", False))

    session = LiveSession(spec, args, cam_getter=lambda: cam)
    mobile = {"MB": None, "hub": None, "ctrl": None, "card": {}, "waiting": (None, 0.0, "")}

    def ensure_mobile():
        if mobile["hub"] is None:
            mobile["MB"], mobile["hub"], mobile["ctrl"] = start_desktop_mobile_bridge(args, session)
        return mobile["hub"]

    def make_cam(sp, exposure=args.exposure):
        if sp.kind == "mobile":
            return ensure_mobile().create_camera(sp, stall_timeout=args.stall_timeout)
        return ThreadedLiveCamera(sp, stall_timeout=args.stall_timeout, cam_width=args.cam_width,
                                  cam_height=args.cam_height, cam_fps=args.cam_fps, exposure=exposure,
                                  sport_exposure=args.sport_exposure, focus_lock=not args.no_focus_lock,
                                  exposure_guard=not args.no_exposure_guard)

    cam = make_cam(spec)
    # LAN portal: the HUD the window shows, as an MJPEG stream + page for every computer / phone on the network.
    portal = None
    if not test_mode and not getattr(args, "no_portal", False) and int(getattr(args, "portal_port", 0) or 0) > 0:
        try:
            try:
                lan_ip = __import__("padeliq_mobile_bridge").get_lan_ip(getattr(args, "lan_ip", None))
            except Exception:
                lan_ip = None                               # the portal guesses the default-route address itself
            portal = PORTAL.HudPortal(port=int(args.portal_port), fps=float(getattr(args, "portal_fps", 30.0)),
                                      lan_ip=lan_ip, log_fn=log, name=(getattr(args, "portal_name", "") or "").strip() or None)
            log(f"LAN PORTAL: {portal.url}  <- open this on any computer or phone on the same network "
                f"(click the page = full screen; /stream.mjpg for OBS / VLC)")
            if portal.name_url:
                log(f"LAN PORTAL by name: {portal.name_url}  (same page; this link stays valid even when the "
                    f"Wi-Fi hands out a new IP)")
            session.toast(f"LIVE PORTAL  {portal.url}", 20.0)
            try:
                with open(os.path.join(APP_DIR, "portal_url.txt"), "w", encoding="utf-8") as f:
                    f.write(portal.url + "\n" + ((portal.name_url + "\n") if portal.name_url else ""))
            except OSError:
                pass
        except Exception as exc:
            log(f"LAN portal disabled: {exc!r}")
    qr_overlay = spec.kind == "mobile"
    session.roi_setter = detector.set_roi
    session.far_zone_setter = detector.set_far_zone
    ai = AsyncAIWorker(detector, session)
    an = session.analyst
    log(analyst_banner(an))
    # [F12] failover: live camera <-> clean match replay (or --failover-source). The target is opened in the
    # background and swapped in only once it delivers frames, so the window never shows a gap.
    swap_targets = [args.source, args.failover_source or ("sim" if spec.kind != "file" else "webcam")]
    spec_cache = {0: spec}
    swap_idx = 0
    pending = None
    max_gap_ms = 0.0                    # longest interval between displayed camera frames (swap smoothness)
    big_gaps = []
    swaps_done = 0
    fullscreen = False
    e2e_ms = deque(maxlen=600)          # capture/arrival -> frame shown (per displayed camera frame)
    hud_ms = deque(maxlen=600)          # HUD render time per display tick
    show_ms = deque(maxlen=600)         # (imshow, waitKey) per display tick
    lock_wait_ms = deque(maxlen=600)    # how long the display loop waited for the tracker lock, per tick
    tick_times = deque(maxlen=600)      # start time of the last display ticks (true window frame rate)
    shown_times = deque(maxlen=240)     # new video frames shown during the last second -> status chip
    shown_fps = 0.0
    hud_buf = None                      # reusable HUD frame: one in-place copy per tick, no allocation
    ticks = 0                           # display-loop iterations (rendered HUD frames)
    far_seen = {sid: 0 for sid in FAR_SLOTS}   # AI ticks on which each far player was live (tracking continuity)
    ai_ticks_locked = 0
    proc = None
    try:
        import psutil
        proc = psutil.Process(os.getpid())
    except Exception:
        pass
    rss0 = proc.memory_info().rss / 1e6 if proc else float("nan")
    soak_next, soak_base, soak_rows = time.time() + args.soak_report, None, deque(maxlen=2048)
    def ball_boxes():
        """Player boxes for the ball thread: the raw last detections PLUS the velocity-predicted box of every
        tracked player at this instant. The detector runs at 10-20 Hz; a running player's shoes and hands have
        moved out of a 50-100 ms old box, so the body masks follow the prediction instead of lagging behind."""
        boxes, balls = session.last_boxes, session.last_yolo_balls
        kps, det_ts = session.last_kps, session.last_det_ts
        now = time.time()
        extra = [pl.display_bbox(now) for pl in list(session.slot_mgr.players.values())
                 if pl.bbox is not None and now - pl.last_seen_time < 0.6]
        if extra:
            raw = np.asarray(boxes, np.float32).reshape(-1, 4)
            boxes = np.vstack([raw, np.asarray(extra, np.float32)])
            kps = (list(kps) + [None] * len(extra)) if kps is not None and len(kps) == len(raw) else None
        return boxes, balls, kps, det_ts

    ball_worker = BallWorker(lambda: cam, session.ball, ball_boxes,
                             args.hud_min_height, rotation_getter=lambda: session.rotation)
    oriented_cam = None                 # phone cameras get an orientation check + instant lock on their first frame
    win_cache = {}
    win_name = "PadelIQ Live Camera Engine"
    if display:
        cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win_name, 1280, 720)
        cv2.setMouseCallback(win_name, lambda ev, x, y, fl, pa: session.review.on_mouse(ev, x, y))
        log("Live engine running:  [Enter] confirm court  [C] drag corners  [A] re-scan  [L] lock calibration  "
            "[E] auto exposure / sport shutter  [O] re-focus + lock  [K] camera driver settings  [F] / [F11] fullscreen  "
            "[F12] failover  "
            "[M] mobile QR portal  [R] rotate 90  [1]/[2] +1 Team A/B  [U] undo point  [0] reset score  "
            "[G] golden point / advantage  [X] reset stats  [S] record  [Q] quit")

    # Scripted key presses exercise the same handlers headlessly during --test-run.
    scripted_keys = {}
    if test_mode:
        n = args.test_run
        scripted_keys = {max(2, n // 10): ord('s'), max(3, n // 4): ord('x'), max(4, (n * 3) // 5): ord('s')}
        if args.test_stage_keys:
            scripted_keys.update({max(5, (n * 7) // 10): ord('l'), max(6, (n * 3) // 4): ord('a'),
                                  max(7, (n * 4) // 5): ord('e')})
        if args.test_failover:
            scripted_keys[max(8, n // 3)] = F12_KEYS[0]
            scripted_keys[max(9, (n * 2) // 3)] = F12_KEYS[0]
        if args.test_qr:
            scripted_keys[max(5, n // 5)] = ord('m')
        if args.test_rotate:                   # unlock, rotate 90 (pillarboxed, un-stretched), auto-orient back
            scripted_keys[max(10, (n * 2) // 5)] = ord('r')
            scripted_keys[max(11, n // 2)] = ord('a')
        if args.test_score:                    # manual overrides: +A, +A, +B, then the flash screenshot
            scripted_keys.update({max(12, (n * 11) // 20): ord('1'), max(13, (n * 23) // 40): ord('1'),
                                  max(14, (n * 3) // 5): ord('2')})

    processed = 0                       # frames processed by the AI worker
    displayed = 0                       # camera frames shown in the window
    last_fid = -1
    last_canvas = None
    last_cap_ts = 0.0
    fps_t0 = time.time()
    frame_intervals = deque(maxlen=30)
    start = time.time()
    shown = False
    exit_code = 0
    recordings_made = []
    captured = False
    captured_ball = False
    rot_shot_due = None
    score_shot_due = None

    try:
        while not session.quit:
            # ---- F12 failover: swap once the target camera has delivered a frame
            if pending is not None:
                pc = pending["cam"]
                if pending["err"] or (time.time() - pending["t0"] > 20 and (pc is None or pc.frame_id == 0)):
                    session.toast(f"Failover failed: {pending['err'] or 'no frames from ' + swap_targets[pending['idx']]}", 3.5)
                    if pc is not None:
                        threading.Thread(target=pc.release, daemon=True).start()
                    pending = None
                elif pc is not None and pc.frame_id > 0:
                    if pending.get("mobile"):
                        swap_targets[pending["idx"]], spec_cache[pending["idx"]] = "mobile", pending["spec"]
                        qr_overlay = False
                    old = cam
                    with session.lock:
                        session.switch_source(pending["spec"])
                    cam, spec, swap_idx = pc, pending["spec"], pending["idx"]
                    last_fid = -1
                    pending = None
                    swaps_done += 1
                    threading.Thread(target=old.release, daemon=True).start()
                    session.toast(f"Source: {spec.label}", 2.5)
            # ---- QR portal: a scanned phone streams its first frame -> seamless swap to the phone camera
            mc = mobile["ctrl"]
            if mc is not None and mc.phone_ready:
                mc.phone_ready = False
                if spec.kind != "mobile" and pending is None and not args.no_mobile_autoswitch:
                    msp = SourceSpec("mobile", "mobile", "MOBILE QR CAMERA")
                    pending = {"idx": swap_idx, "t0": time.time(), "cam": make_cam(msp), "spec": msp, "err": "",
                               "mobile": True}
                    session.toast("Phone connected - switching to the phone camera", 2.5)
                elif spec.kind == "mobile":
                    qr_overlay = False
            # Wake the instant the camera publishes; never queue (newest frame only).
            raw, fid, cap_ts = cam_wait_latest(cam, last_fid, 1.0 / 60.0)
            ok = raw is not None
            new_frame = ok and fid != last_fid
            prev_processed = processed
            processed = ai.inferred
            if new_frame:
                last_fid, last_cap_ts = fid, cap_ts
                t_new = time.perf_counter()
                shown_times.append(t_new)                  # video frames really put on screen, last second
                while shown_times and t_new - shown_times[0] > 1.0:
                    shown_times.popleft()
                if len(shown_times) > 1:
                    shown_fps = (len(shown_times) - 1) / max(1e-3, shown_times[-1] - shown_times[0])
                mc = mobile["ctrl"]
                if mc is not None and mc.reorient_at and time.time() >= mc.reorient_at and cam.kind == "mobile":
                    mc.reorient_at = 0.0                   # phone rotated: explicit operator action -> re-lock
                    with session.lock:
                        session.calib_locked = False
                        session.auto_orient(raw, auto_lock=True, first=True)
                elif cam.kind == "mobile" and oriented_cam is not cam and session.review.state != "confirmed":
                    oriented_cam = cam
                    with session.lock:
                        session.auto_orient(raw, auto_lock=True, first=True)
                rot = session.rotation
                canvas = prepare_canvas(raw, args.hud_min_height, rot)
                with session.lock:
                    session.last_raw = raw
                    if rot != session.rotation:            # rotated meanwhile: drop this stale-orientation frame
                        continue
                    session.ensure_geometry(canvas)
                    session.note_frame(canvas)
                    session.sync_review(canvas.shape)
                ai.submit(canvas, cap_ts)                # async YOLO + pose on the newest frame
                last_canvas = canvas
                if mobile["ctrl"] is not None and cam.kind == "mobile":
                    mobile["ctrl"].last_canvas = canvas
                displayed += 1
                t = time.time()
                if displayed > 1:
                    frame_intervals.append(t - fps_t0)
                    if displayed > 30:
                        max_gap_ms = max(max_gap_ms, (t - fps_t0) * 1000.0)
                        if (t - fps_t0) > 0.05 and len(big_gaps) < 40:
                            big_gaps.append((round(t - start, 2), round((t - fps_t0) * 1000), session.review.state))
                    session.fps = 1.0 / max(1e-3, float(np.median(frame_intervals)))   # display FPS (recorder)
                fps_t0 = t

            t_wait = time.perf_counter()
            with session.lock:
                lock_wait_ms.append((time.perf_counter() - t_wait) * 1000.0)
                tick_times.append(t_wait)
                if last_canvas is not None:
                    session.sync_review(last_canvas.shape)           # live drag / auto-confirm between frames
                    if hud_buf is None or hud_buf.shape != last_canvas.shape:
                        hud_buf = np.empty_like(last_canvas)
                    np.copyto(hud_buf, last_canvas)                  # the only full-frame copy of the tick
                    hud = hud_buf
                    slot_mgr, corners = session.slot_mgr, session.corners
                else:
                    hud = placeholder_frame()
                    slot_mgr, corners = None, None

                degraded = cam.is_degraded
                if degraded:
                    if cam.frame_id == 0:
                        detail = f"Connecting to {spec.label} ..."
                    else:
                        detail = f"No frames for {cam.seconds_since_frame:.1f}s | attempt #{max(1, cam.reconnect_count)}"
                else:
                    detail = ""
                gap = session.note_camera(degraded and cam.frame_id > 0)
                if gap is not None:
                    log(f"Camera back after {gap:.2f}s - score {session.score.points}, calibration "
                        f"({session.review.state}) and player statistics untouched.")
                if slot_mgr is not None and session.review.state == "confirmed" and not degraded:
                    update_match(slot_mgr, session.ball, session.score)
                    session.scene_link.tick(last_canvas, session.applied_version, True, corners=corners)
                    t_now = time.time()
                    session.ball_audit.apply(session.ball, t_now)
                    session.ball_audit.offer(last_canvas, session.ball, t_now, players={
                        f"P{sid}": [round(float(v), 1) for v in p.smoothed_pos_m]
                        for sid, p in slot_mgr.players.items() if p.is_active(t_now, 1.0)})
                t_hud = time.perf_counter()
                render_live_hud(hud, slot_mgr, corners, ai.rate, H=session.H, source_label=spec.label,
                                recording=session.recorder.active, rec_seconds=session.recorder.seconds,
                                reconnecting=degraded, reconnect_detail=detail,
                                ball=session.ball if last_canvas is not None else None,
                                review=session.review if last_canvas is not None else None,
                                held=last_canvas is not None, locked=session.calib_locked,
                                toast=session.toast_text(), score=session.score,
                                frame_ts=last_cap_ts if last_canvas is not None and not degraded else None,
                                ticker=an.ticker(), display_fps=shown_fps)
                hud_ms.append((time.perf_counter() - t_hud) * 1000.0)
                if not degraded and slot_mgr is not None and session.review.state == "confirmed":
                    an.offer_frame(hud, session.scene_link.meta)     # a frame copy only when a snapshot is due
                ticks += 1
                if processed != prev_processed and session.review.state == "confirmed" and slot_mgr is not None:
                    ai_ticks_locked += 1
                    t_live = time.time()
                    for sid in FAR_SLOTS:
                        far_seen[sid] += slot_mgr.players[sid].is_active(t_live, 0.5)
            if cam.kind == "mobile" and cam.waiting_for_phone:
                # QR pairing screen until the phone streams (PIL text -> rebuilt at 2 Hz, then reused)
                MBm, hub_m = mobile["MB"], mobile["hub"]
                wdetail = MBm.waiting_detail(cam, hub_m)
                wimg, wt, wd = mobile["waiting"]
                if wimg is None or wd != wdetail or time.time() - wt > 0.5:
                    wimg = MBm.render_waiting_screen(hub_m, (hud.shape[1], hud.shape[0]), wdetail)
                    mobile["waiting"] = (wimg, time.time(), wdetail)
                hud = wimg.copy()
                draw_toast(hud, hud.shape[0] / 720.0, session.toast_text())
            elif qr_overlay and mobile["hub"] is not None:
                draw_qr_overlay(hud, mobile["MB"], mobile["hub"], mobile["card"])
            if new_frame or degraded:
                session.recorder.write(hud)
            if args.capture_verified and not captured and last_canvas is not None and                     session.review.state == "confirmed" and session.ball.visible:
                now_c = time.time()
                act = {sid: p for sid, p in session.slot_mgr.players.items()
                       if p.is_active(now_c, 0.5) and p.smoothed_pos_m is not None}
                sides_ok = len(act) == 4 and all(
                    (sid in FAR_SLOTS) == (float(p.smoothed_pos_m[1]) < NET_Y_M)
                    for sid, p in act.items())
                if sides_ok:
                    cv2.imwrite(args.capture_verified, hud)
                    captured = True
                    log(f"[verify] saved {os.path.basename(args.capture_verified)}: 4 players on correct sides, "
                        f"ball {session.ball.speed_kmh:.0f} km/h, calibration {session.review.info.get('method')} "
                        f"({session.review.info.get('confidence_pct')}%, confirmed by {session.review.confirmed_by})")

            if args.capture_ball and not captured_ball and last_canvas is not None and \
                    session.review.state == "confirmed" and session.ball.visible and not session.ball.coasting and \
                    len(session.ball.trail) >= 12 and session.ball.court_pos is not None and \
                    session.ball.speed_kmh > session.ball.SPEED_MIN_KMH and                     sum(1 for p in session.slot_mgr.players.values() if p.is_active(time.time(), 0.5)) >= 4:
                cv2.imwrite(args.capture_ball, hud)
                captured_ball = True
                log(f"[verify] saved {os.path.basename(args.capture_ball)}: ball {session.ball.speed_kmh:.0f} km/h, "
                    f"trail {len(session.ball.trail)} pts, shots {session.ball.shots}, court {session.ball.court_pos}")
            if score_shot_due is not None and processed >= score_shot_due:
                score_shot_due = None
                cv2.imwrite(os.path.join(APP_DIR, "scoreboard_verified.jpg"), hud)
                log(f"[test] scoreboard frame -> scoreboard_verified.jpg | {session.score.banner_text()}")
            if rot_shot_due is not None and processed >= rot_shot_due:
                rot_shot_due = None
                cv2.imwrite(os.path.join(APP_DIR, "rotate_test_verified.jpg"), hud)
                log(f"[test] [R] frame: rotation {session.rotation} deg, HUD {hud.shape[1]}x{hud.shape[0]} "
                    f"-> rotate_test_verified.jpg")
            if new_frame:
                e2e_ms.append((time.time() - last_cap_ts) * 1000.0)
            if portal is not None and last_canvas is not None:
                portal.publish(hud)                        # one frame copy; encoding + viewers run elsewhere
            key = -1
            if display:
                t_show = time.perf_counter()
                cv2.imshow(win_name, fit_to_window(hud, win_name, win_cache))
                t_key = time.perf_counter()
                key = cv2.waitKeyEx(1)
                show_ms.append(((t_key - t_show) * 1000.0, (time.perf_counter() - t_key) * 1000.0))
                if shown and cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                    log("Window closed.")
                    break
                shown = True
            else:
                due = [k for k in scripted_keys if k <= processed and k > prev_processed] if processed != prev_processed else []
                if due:
                    key = scripted_keys.pop(due[0])
                    if key == ord('r'):
                        rot_shot_due = processed + 25
                    if key == ord('2') and args.test_score:
                        score_shot_due = processed + 2
                    log(f"[test] simulating key '{'F12' if key in F12_KEYS else chr(key).upper()}' at frame {processed}")

            was_recording = session.recorder.active
            if key in F12_KEYS:
                if pending is None:
                    idx = 1 - swap_idx
                    holder = {"idx": idx, "t0": time.time(), "cam": None, "spec": None, "err": ""}

                    def open_target(holder=holder, idx=idx, exposure=cam.exposure_mode):
                        try:
                            sp = spec_cache.get(idx) or resolve_source(swap_targets[idx], esp32_ip=args.esp32_ip,
                                                                       video=args.video, backend=args.backend)
                            if sp is None:
                                raise ValueError(f"no usable source for {swap_targets[idx]!r}")
                            spec_cache[idx] = sp
                            holder["spec"] = sp
                            holder["cam"] = make_cam(sp, exposure)
                        except Exception as exc:
                            holder["err"] = str(exc)
                    threading.Thread(target=open_target, daemon=True).start()
                    pending = holder
                    session.toast(f"[F12] Failover -> {swap_targets[idx]} (current view stays live until it is ready)", 3.0)
                key = -1
            elif key in (ord('m'), ord('M')):
                ensure_mobile()
                qr_overlay = not qr_overlay
                session.toast("Mobile QR portal: scan to stream the phone camera" if qr_overlay else "QR portal hidden")
                key = -1
            elif display and (key in (ord('f'), ord('F')) or key in F11_KEYS):
                fullscreen = not fullscreen
                cv2.setWindowProperty(win_name, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL)
                key = -1
            elif key >= 256:
                key = -1
            with session.lock:
                session.handle_key(key, clean_canvas=last_canvas, hud_frame=hud)
            if was_recording and not session.recorder.active and session.last_recording:
                recordings_made.append(session.last_recording)

            if bench_display and time.time() - start >= bench_display:
                el = time.time() - start
                lat = np.array(e2e_ms) if e2e_ms else np.array([np.nan])
                hm = np.array(hud_ms) if hud_ms else np.array([np.nan])
                log(f"[bench-display] real window for {el:.1f}s: {ticks} frames rendered + shown "
                    f"(~{ticks / el:.1f} window FPS), {displayed} new camera frames (~{displayed / el:.1f} camera FPS, "
                    f"recent median {session.fps:.1f}) | AI {ai.rate:.1f} FPS ({ai.latency_ms:.0f} ms) | HUD render median "
                    f"{np.median(hm):.2f} ms | capture->display median {np.median(lat):.1f} ms, p95 "
                    f"{np.percentile(lat, 95):.1f} ms")
                if len(tick_times) > 60:
                    tt = np.diff(np.array(tick_times))
                    lw, lk = np.array(lock_wait_ms), np.array(ai.lock_ms) if ai.lock_ms else np.array([0.0])
                    log(f"[bench-display] last {len(tt)} window frames: {1.0 / tt.mean():.1f} FPS (frame interval median "
                        f"{np.median(tt) * 1000:.1f} ms, p95 {np.percentile(tt, 95) * 1000:.1f} ms, max {tt.max() * 1000:.0f} ms) | "
                        f"wait for tracker lock median {np.median(lw):.2f} ms, p95 {np.percentile(lw, 95):.2f} ms, max "
                        f"{lw.max():.1f} ms | AI tick holds the lock median {np.median(lk):.1f} ms, max {lk.max():.1f} ms")
                if show_ms:
                    sm = np.array(show_ms)
                    log(f"[bench-display] window blit (imshow) median {np.median(sm[:, 0]):.2f} ms, key pump "
                        f"(waitKey) median {np.median(sm[:, 1]):.2f} ms | ball tracker {ball_worker.rate:.1f} FPS "
                        f"({ball_worker.update_ms:.1f} ms / frame)")
                break
            if soak:
                t_s = time.time()
                if t_s >= soak_next or t_s - start >= args.soak_seconds:
                    soak_next = t_s + args.soak_report
                    rss = proc.memory_info().rss / 1e6 if proc else float("nan")
                    if soak_base is None and t_s - start >= min(60.0, 0.25 * args.soak_seconds):
                        soak_base = rss                          # after warm-up: models, caches, first calibration
                    row = (round(t_s - start), round(rss, 1), threading.active_count(), round(session.fps, 1),
                           round(ai.rate, 1), round(float(np.median(hud_ms)), 2) if hud_ms else 0.0)
                    soak_rows.append(row)
                    st_s = session.score.state()
                    log(f"[soak] t={row[0]:>5d}s  RSS {row[1]:.0f} MB  threads {row[2]}  display {row[3]} fps  "
                        f"AI {row[4]} fps ({ai.latency_ms:.0f} ms)  HUD {row[5]} ms  scratch {scratch_bytes() / 1e6:.1f} MB  "
                        f"caches ring/widget {len(_RING_CACHE)}/{len(_HUD_WIDGET)}  rallies {st_s['stats']['rallies']}  "
                        f"points {st_s['total']['A']}-{st_s['total']['B']}  analyst {an.mode} "
                        f"gemini {an.stats['gemini_ok']} openai {an.stats['openai_ok']} vision {an.stats['vision_ok']} "
                        f"local {an.stats['fallbacks']}  reconnects {cam.reconnect_count}")
                if t_s - start >= args.soak_seconds:
                    rss_end = soak_rows[-1][1] if soak_rows else float("nan")
                    grow = rss_end - (soak_base if soak_base is not None else rss0)
                    min_fps = min((r[3] for r in list(soak_rows)[1:]), default=0.0)
                    ok_mem = not (grow > max(60.0, 0.15 * (soak_base or rss0)))
                    log(f"[soak] finished {args.soak_seconds:.0f}s: RSS start {rss0:.0f} MB, after warm-up "
                        f"{soak_base if soak_base is not None else float('nan'):.0f} MB, end {rss_end:.0f} MB "
                        f"(growth {grow:+.0f} MB) | lowest display rate {min_fps} fps | {ticks} HUD frames, "
                        f"{processed} AI frames | camera reconnects {cam.reconnect_count}")
                    log("[soak] ENDURANCE RUN PASSED" if ok_mem else "[soak] ENDURANCE RUN FAILED: memory kept growing")
                    exit_code = 0 if ok_mem else 1
                    break
            if test_mode:
                if processed >= args.test_run:
                    cv2.imwrite(VERIFY_SCREENSHOT, hud)
                    el = time.time() - start
                    lat = np.array(e2e_ms) if e2e_ms else np.array([np.nan])
                    log(f"[test] AI processed {processed} frames in {el:.1f}s (~{ai.rate:.1f} AI FPS, "
                        f"{ai.latency_ms:.0f} ms/inference) | window showed {displayed} camera frames "
                        f"(~{session.fps:.1f} display FPS) | capture->display latency median {np.median(lat):.1f} ms, "
                        f"p95 {np.percentile(lat, 95):.1f} ms -> screenshot {os.path.basename(VERIFY_SCREENSHOT)}")
                    hm = np.array(hud_ms) if hud_ms else np.array([np.nan])
                    rss1 = proc.memory_info().rss / 1e6 if proc else float("nan")
                    log(f"[test] render loop: {ticks} HUD frames in {el:.1f}s (~{ticks / max(el, 1e-3):.1f} render FPS, "
                        f"decoupled from the {ai.rate:.1f} FPS AI) | HUD render median {np.median(hm):.2f} ms, "
                        f"p95 {np.percentile(hm, 95):.2f} ms | ball tracker {ball_worker.rate:.1f} FPS "
                        f"({ball_worker.update_ms:.1f} ms / frame) | RSS {rss0:.0f} -> {rss1:.0f} MB | "
                        f"scratch buffers {scratch_bytes() / 1e6:.2f} MB")
                    if ai_ticks_locked:
                        log("[test] far-court tracking continuity (share of AI ticks each far player was live): "
                            + ", ".join(f"P{sid} {100.0 * n / ai_ticks_locked:.0f}%" for sid, n in far_seen.items())
                            + f" over {ai_ticks_locked} locked ticks")
                    a_st = an.state()
                    a_in = a_st["insight"] or {}
                    log(f"[test] AI analyst: {a_st['badge']} | points seen {a_st['stats']['points']}, Gemini ok "
                        f"{a_st['stats']['gemini_ok']}, OpenAI ok {a_st['stats']['openai_ok']}, vision ok "
                        f"{a_st['stats']['vision_ok']} / failed {a_st['stats']['vision_failed']}, local "
                        f"{a_st['stats']['fallbacks']}, last latency {a_st['stats']['last_latency_ms']} ms | shot "
                        f"{a_in.get('shot_type')!r} ({a_in.get('shot_source')}), kit ok {a_st['kit_audit_ok']} | "
                        f"insight: {a_in.get('text')!r}")
                    if args.test_rotate:
                        up = ORI.orientation_score(ORI.landscape(session.last_raw, session.rotation))[0]                             if session.last_raw is not None else 0.0
                        log(f"[test] final orientation score {up:.0f}% at {session.rotation} deg")
                        if up < ORI.MIN_CONF or not session.calib_locked:
                            log("[test] FAILED: [A] did not restore an upright, locked court after [R]")
                            exit_code = 1
                    if args.test_qr and spec.kind != "mobile":
                        log("[test] FAILED: [M] QR portal did not switch to the phone camera")
                        exit_code = 1
                    log(f"[test] orientation: rotation {session.rotation} deg | canvas "
                        f"{last_canvas.shape[1] if last_canvas is not None else 0}x"
                        f"{last_canvas.shape[0] if last_canvas is not None else 0}")
                    log(f"[test] stage: calibration locked={session.calib_locked} | F12 swaps={swaps_done} | "
                        f"longest gap between displayed frames {max_gap_ms:.0f} ms | AI {detector.backend_info}")
                    if big_gaps:
                        log(f"[test] display gaps > 50 ms (t s, ms, calibration state): {big_gaps}")
                    if args.test_failover and swaps_done < 2:
                        log("[test] FAILED: F12 failover did not complete twice")
                        exit_code = 1
                    break
                if time.time() - start > args.test_timeout:
                    cv2.imwrite(VERIFY_SCREENSHOT, hud)
                    log(f"[test] FAILED: only {processed}/{args.test_run} frames within {args.test_timeout}s.")
                    exit_code = 1
                    break
    except KeyboardInterrupt:
        log("Interrupted by user.")
    finally:
        ai.stop()
        an.stop()
        if pending is not None and pending.get("cam") is not None:
            pending["cam"].release()
        if session.recorder.active:
            p = session.recorder.stop()
            if p:
                recordings_made.append(p)
        ball_worker.stop()
        session.ball_audit.stop()
        if portal is not None:
            portal.stop()
        cam.release()
        if display:
            cv2.destroyAllWindows()

    if test_mode and exit_code == 0:
        exit_code = verify_test_outputs(recordings_made, keep=args.keep_test_recording)
        active = [p.slot_id for p in session.slot_mgr.players.values() if p.smoothed_pos_m is not None]
        log(f"[test] players tracked: {active or 'none'} | source: {spec.label} | calibration: "
            f"{session.review.state} ({session.review.info.get('method')}, {session.review.info.get('confidence_pct')}%) "
            f"| ball visible {session.ball.state()['visibility_pct']}% of ball frames, {session.ball.total_shots} shots")
        st = session.score.state()
        log(f"[test] score: {session.score.banner_text()} | total points A {st['total']['A']} B {st['total']['B']}"
            f" | last {st['last_point']}")
        if args.test_score and (st["total"]["A"] < 2 or st["total"]["B"] < 1):
            log("[test] FAILED: manual [1] / [2] score overrides were not applied")
            exit_code = 1
        log("[test] SMOKE TEST PASSED" if exit_code == 0 else "[test] SMOKE TEST FAILED")
    return exit_code


def verify_test_outputs(recordings, keep=False):
    ok = True
    img = cv2.imread(VERIFY_SCREENSHOT)
    if img is None or img.size == 0:
        log("[test] screenshot missing or unreadable!")
        ok = False
    if not recordings:
        log("[test] the scripted [S] recording toggle produced no file!")
        ok = False
    for path in recordings:
        cap = cv2.VideoCapture(path)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0
        readable = cap.isOpened() and cap.read()[0]
        cap.release()
        log(f"[test] recording {os.path.basename(path)}: {n} frames, readable={bool(readable)}")
        ok = ok and bool(readable) and n > 0
        if not keep:
            try:
                os.remove(path)
            except OSError:
                pass
    return 0 if ok else 1


def build_arg_parser():
    p = argparse.ArgumentParser(description="PadelIQ Real-Time Live Camera Engine (ESP32-CAM / RTSP / Webcam)")
    p.add_argument("--source", default="auto",
                   help="auto (default) | sim | webcam (best colour webcam, Logitech BRIO preferred) | "
                        "mobile (QR phone camera) | 0/1 (webcam index) | "
                        "http://<esp32-ip>:81/stream | rtsp://... | ESP32 IP | YouTube URL | video file")
    p.add_argument("--esp32-ip", default=None, help="ESP32-CAM IP or URL tried first in auto mode (env PADELIQ_STREAM_URL also works)")
    p.add_argument("--video", default=None, help="video file for simulated live mode (default: padel_input.mp4)")
    p.add_argument("--model", default="yolov8n.pt", help="YOLO model (yolov8n.pt is fastest for live use)")
    p.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ, help="YOLO inference size (512 default; 640 = slower)")
    p.add_argument("--conf", type=float, default=0.25, help="YOLO person confidence threshold (near court)")
    p.add_argument("--far-conf", type=float, default=0.12,
                   help="person confidence above the real net line (far court behind the wire mesh)")
    p.add_argument("--no-demesh", action="store_true", help="skip the far-court de-mesh pre-filter")
    p.add_argument("--ai-backend", default="auto", choices=["auto", "openvino", "pytorch"],
                   help="auto = OpenVINO (yolov8n_openvino_model + yolov8n-pose_openvino_model) with PyTorch fallback")
    p.add_argument("--ai-provider", default="auto", choices=["auto"] + list(CG.PoseCourtDetector.PROVIDERS),
                   help="execution provider: auto = fastest stable one from the hardware benchmark "
                        "(cached in hardware_profile.json), or force one")
    p.add_argument("--rebenchmark", action="store_true",
                   help="re-run the GPU / CPU hardware benchmark at startup instead of using the cached profile")
    p.add_argument("--pose-stride", type=int, default=2, help="fresh pose every N AI ticks per player (1 = every tick)")
    p.add_argument("--no-roi", action="store_true", help="always run detection on the full frame")
    p.add_argument("--exposure", default="auto", choices=list(EXPOSURE_MODES),
                   help="webcam exposure at start: auto | sport (fast shutter, max FPS); toggle live with [E]")
    p.add_argument("--sport-exposure", type=float, default=SPORT_EXPOSURE,
                   help="sport-shutter exposure value (DirectShow log2 s: -5 = 1/32 s, -6 = 1/64 s)")
    p.add_argument("--failover-source", default=None,
                   help="[F12] target (default: sim replay when live, best webcam when replaying)")
    p.add_argument("--backend", default="auto", choices=["auto", "dshow", "msmf", "any"], help="webcam backend")
    p.add_argument("--mobile-port", type=int, default=8443,
                   help="HTTPS port of the QR phone portal ([M] or --source mobile; certs/ generated on first run)")
    p.add_argument("--lan-ip", default=None, help="LAN IP encoded in the QR code (auto-detected by default)")
    p.add_argument("--no-https", action="store_true", help="do not start the HTTPS phone portal")
    p.add_argument("--no-mobile-autoswitch", action="store_true",
                   help="[M] portal: do not switch to the phone automatically when it starts streaming")
    p.add_argument("--mobile-token", default="", help=argparse.SUPPRESS)      # fixed pairing token (tests)
    p.add_argument("--cam-width", type=int, default=None, help="webcam width (default 1280, MJPG)")
    p.add_argument("--cam-height", type=int, default=None, help="webcam height (default 720, MJPG)")
    p.add_argument("--cam-fps", type=int, default=None, help="webcam FPS request (default 60; driver clamps)")
    p.add_argument("--stall-timeout", type=float, default=STALL_TIMEOUT_S, help="seconds without frames before reconnecting")
    p.add_argument("--hud-min-height", type=int, default=720, help="upscale smaller streams to this height for a crisp HUD (0 = off)")
    p.add_argument("--no-display", action="store_true", help="run without a window")
    p.add_argument("--portal-port", type=int, default=PORTAL.PORTAL_PORT,
                   help="LAN portal: the live HUD at http://<LAN-IP>:PORT/ for every browser on the network "
                        "(next free port if taken; 0 = off)")
    p.add_argument("--no-portal", action="store_true", help="do not serve the live HUD on the LAN")
    p.add_argument("--portal-fps", type=float, default=PORTAL.PORTAL_FPS, help="LAN portal stream rate (default 30)")
    p.add_argument("--portal-name", default="ovanya",
                   help="friendly LAN name announced by mDNS: http://<name>.local:PORT/ (default ovanya; '' = off)")
    p.add_argument("--no-analyst", action="store_true",
                   help="disable the background AI analyst (Gemini / OpenAI / local broadcast insights)")
    p.add_argument("--no-vision-audit", action="store_true",
                   help="analyst: never send court snapshots to the cloud (ticker text only)")
    p.add_argument("--no-focus-lock", action="store_true",
                   help="webcams: keep continuous autofocus instead of locking the lens once it settled")
    p.add_argument("--no-exposure-guard", action="store_true",
                   help="webcams: never cap the shutter automatically when auto exposure stretches it in dim light")
    p.add_argument("--bench-display", type=float, default=0.0, metavar="S",
                   help="open the real window for S seconds, log the displayed frame rate and exit")
    p.add_argument("--soak-seconds", type=float, default=0.0, metavar="S",
                   help="headless endurance run for S seconds with periodic memory / FPS reports (exit 0 = stable)")
    p.add_argument("--soak-report", type=float, default=60.0, metavar="S", help="seconds between --soak-seconds reports")
    p.add_argument("--test-run", type=int, default=0, metavar="N",
                   help="headless smoke test: process N frames, save live_hud_verified.jpg, exit 0 on success")
    p.add_argument("--test-timeout", type=float, default=180.0, help="max seconds for --test-run")
    p.add_argument("--keep-test-recording", action="store_true", help="keep the MP4 produced by --test-run")
    p.add_argument("--capture-ball", default="", metavar="PATH",
                   help="save the first full-HUD frame with a locked ball (trail, km/h tag, minimap dot)")
    p.add_argument("--test-stage-keys", action="store_true", help="--test-run also presses [L], [A] (refused), [E]")
    p.add_argument("--test-failover", action="store_true", help="--test-run also presses [F12] twice")
    p.add_argument("--test-qr", action="store_true", help="--test-run also presses [M]; a phone must then stream")
    p.add_argument("--test-score", action="store_true",
                   help="--test-run also presses [1] [1] [2] (manual score) and saves scoreboard_verified.jpg")
    p.add_argument("--test-rotate", action="store_true", help="--test-run also presses [R] (rotate 90) then [A] (auto-orient)")
    p.add_argument("--capture-verified", default="", metavar="PATH",
                   help="save the first frame with confirmed calibration, 4 players on correct sides and the ball visible")
    p.add_argument("--auto-calibrate", action="store_true",
                   help="detect the court from its lines, save the calibration for this source type and exit")
    return p


def run_auto_calibration(args):
    spec = resolve_source(args.source, esp32_ip=args.esp32_ip, video=args.video, backend=args.backend)
    if spec is None:
        log(f"ERROR: no usable video source for --source {args.source!r}")
        return 2
    log(f"Auto-calibrating court from: {spec.label}")
    frames = collect_calibration_frames(spec)
    if not frames:
        log("ERROR: could not read frames for calibration.")
        return 1
    frames = [prepare_canvas(f, args.hud_min_height) for f in frames]
    corners, info = run_court_autocalibration(frames)
    if corners is None:
        log(f"Auto-calibration FAILED: {info}. Use [C] in the live window to calibrate manually.")
        return 1
    save_path, _ = calibration_files_for(spec.kind)
    extra = dict(info)
    if spec.kind == "file":
        extra["video"] = os.path.basename(str(spec.source))
    save_calibration(save_path, corners, frames[0].shape, extra=extra)
    preview = os.path.join(APP_DIR, "auto_calibration_preview.jpg")
    cv2.imwrite(preview, draw_calibration_preview(frames[len(frames) // 2], corners))
    log(f"Court corners (px): {np.round(corners, 1).tolist()}")
    log(f"Max reprojection error: {info.get('max_reprojection_error_px')} px | preview -> {os.path.basename(preview)}")
    return 0


def main(argv=None):
    args = build_arg_parser().parse_args(argv)
    try:
        if args.auto_calibrate:
            return run_auto_calibration(args)
        return run_live_padeliq(args)
    except Exception:
        log("FATAL error:\n" + traceback.format_exc())
        return 1


if __name__ == "__main__":
    sys.exit(main())
