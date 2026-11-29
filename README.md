# PadelIQ

Real-time padel analytics from a single camera: player detection and pose, court calibration
(10 m x 20 m homography), speed / distance / coverage per player, ball tracking with shot counting,
heatmaps and an AI coach feed. It runs as a desktop OpenCV window or as a self-hosted web command center.
The camera can be a USB webcam (Logitech BRIO preferred) or **any phone, paired by scanning a QR code**.

## Quick start (Windows)

```bat
pip install -r requirements.txt
run_live.bat
```

or directly:

```bat
:: web command center -> http://localhost:8000
python padeliq_enterprise_server.py --source webcam --open-browser

:: desktop window
python padeliq_live_stream.py --source webcam
python padeliq_live_stream.py --source mobile      :: phone camera via QR code
```

## Sources

| `--source`            | What it opens                                                                 |
|-----------------------|-------------------------------------------------------------------------------|
| `webcam`              | Best colour webcam: Logitech BRIO (or other named USB webcams) preferred, IR sensors skipped |
| `mobile`              | Phone rear camera over the QR portal (`https://<LAN_IP>:8443/mobile-camera`) |
| `0`, `1`              | Webcam by index                                                               |
| `rtsp://...`          | IP camera                                                                     |
| `192.168.x.x` / URL   | ESP32-CAM MJPEG stream (`esp32_padeliq_cam/`)                                 |
| YouTube URL           | Video or live stream via `yt-dlp`                                             |
| `sim` / file path     | Local replay of a match video, looped (put an `.mp4` such as `clean_padel_match.mp4` in the project folder; videos are not in the repo) |
| `auto`                | ESP32 -> webcam -> local replay                                               |

## Mobile QR camera portal

1. Start either engine. The HTTPS portal starts on port 8443. A self-signed `certs/cert.pem` +
   `certs/key.pem` pair is generated on first run for the LAN IP. `certs/` is git-ignored.
2. Show the QR code:
   - **Web:** click **📱 Mobile QR Portal** in the top header bar (or press `M`).
   - **Desktop:** press `M` for the QR overlay, or start with `--source mobile` to fill the window with the
     pairing screen.
3. Scan it with the phone (same Wi-Fi). Accept the local certificate once (`getUserMedia` needs HTTPS on a
   LAN address), then tap **Start Camera**.
4. On the first phone frame, the engine swaps to the phone seamlessly. The current view stays live until
   the phone delivers frames, and the web modal closes itself.

The phone page:
- **Lens switch:** 📷 Rear Wide 1x / Ultra-Wide 0.5x.
- **Live badge:** `🟢 STREAMING LIVE TO STAGE | XX FPS | XX ms` (ack round-trip).
- **🎯 Auto-Detect Court.**
- **Four draggable corner handles:** fine-tune the court, then **Lock** it. Locking confirms the
  calibration and engages the stage lock. While the stage is locked, the phone cannot move the corners.

Transport details:
- **Frames:** binary `canvas.toBlob('image/jpeg', 0.72)` WebSocket messages on `/ws/mobile-cam`.
- **Flow control:** at most 2 frames in flight and `ws.bufferedAmount < 64 KB`, with a server ACK per
  decoded frame.
- **Weak Wi-Fi:** the phone drops to 540p after 2 s of slow ACKs and returns to 720p when they recover.

The QR uses the IP of the real Wi-Fi/Ethernet adapter. Virtual adapters (VMware, Hyper-V vEthernet, WSL,
VirtualBox, VPN) and link-local addresses are skipped by adapter name. Override with `--lan-ip` or
`PADELIQ_LAN_IP`. A phone on the same LAN can also type `https://<LAN_IP>:8443/mobile-camera` without the
token; the page then fetches it from `/api/mobile/pair`, which only answers private-network clients.

If Windows Firewall asks, allow Python on private networks so the phone can reach port 8443.

### Orientation (sideways / portrait-locked phones)

Frames are never stretched.

- **On the phone.** A portrait camera buffer, which is what a portrait-locked phone gives when held sideways,
  is rotated in the canvas before JPEG encoding, so the stage receives a true 1280x720 landscape frame.
  **🔄 Rotate 90°** cycles the transmitted image through 0° → 90° → 180° → 270°. The choice is remembered on
  that phone.
- **In both engines.** Every camera frame is rotated (`0/90/180/270`) before any resize or HUD drawing. A
  frame that would still be portrait is uniformly scaled and pillarboxed onto 16:9, never squashed.
- **Automatic orientation.** On the first phone frame, and on `[A]`, a dedicated orientation score (court
  floor low and widening toward the camera, plus horizontal net/court lines; ~7 ms) checks the current
  rotation. Below 55 %, it tests 90° CW, 90° CCW and 180° and keeps the most upright one. The court is then
  confirmed and locked as soon as auto-calibration lands, without the 3 s review. The court AI's own
  confidence cannot be used for this, because a sideways court still scores ~87 %.
- **`[R]`.** Rotates by 90° and re-calibrates. It only auto-locks when the new orientation scores as
  upright, so a wrong manual rotation is never locked.
- **Desktop window.** The window is letterboxed to its own aspect ratio, so HUD fonts and the minimap stay
  undistorted at any window size or in fullscreen.

## Stage pipeline

- **OpenVINO FP16 inference.** Detection (`yolov8n_openvino_model`, static 288x480) and pose
  (`yolov8n-pose_openvino_model`) run through a direct OpenVINO runner (letterbox → infer → NumPy decode →
  NMS). This skips the Ultralytics predict wrapper. PyTorch is the automatic fallback (`--ai-backend`).
- **Court-ROI cropping.** Once the court is confirmed, detection runs on the court polygon's bounding box
  plus a 15 % margin. If fewer than 4 court players are found for 1.5 s, one full-frame pass runs every
  second, so a wrong or stale ROI cannot hide players for long. Calibration's own person pass is always
  full-frame.
- **Adaptive pose stride.** Each player gets a fresh pose every `--pose-stride` ticks (default 2).
  In between, keypoints are warped with the tracked box, then smoothed (keypoint EMA α 0.65).
- **Box smoothing.** One-Euro filter for boxes; EMA for speeds.
- **Cached HUD.** Panels, cards, minimap chrome and tags are pre-rendered and alpha-blended only inside
  their ROI (no full-frame `addWeighted`). Text values refresh at 10 Hz. Boxes, the ball and dots draw on
  every frame.
- **Shared JPEG.** The server encodes each frame once (quality 80, `IMWRITE_JPEG_OPTIMIZE=0`). Every
  MJPEG viewer shares those bytes. Viewers are woken by the render thread instead of polling, so 3 viewers
  get the same fps as 1.
- **Latest-frame-only capture.** Single frame slot with drop-oldest semantics, `CAP_PROP_BUFFERSIZE=1`,
  and webcam MJPG negotiation (DirectShow → MSMF) cached in `webcam_profiles.json`.
- **Camera exposure.**
  - `E` / the dashboard toggle switches between *Auto Exposure* and *Fast Sport Shutter* (manual
    exposure −5, less motion blur, max FPS). The camera keeps running.
  - In sport mode, gain and a gamma lift are applied only when the scene luma drops below 65.
  - `K` opens the driver dialog (set Power Line Frequency 50/60 Hz there for anti-flicker).

### Ball tracker

- **Detection cues (every camera frame):**
  - 3-frame motion mask.
  - HSV ball colour (H 20–55, S 65–255, V 110–255).
  - A bright blur-streak cue near the predicted position.
- **Exclusion:** player shoe and body detections are excluded using ankle keypoints. Fast candidates near
  the wrists are still allowed.
- **Track:** constant-acceleration `cv2.KalmanFilter(6,2)` plus a parabola gate; bounce-aware (an impact
  re-opens the velocity covariance, a coasting prediction that leaves the court volume is reflected);
  static yellow marks are suppressed; candidate area 8–550 px; coasts up to 6 frames.
- **Speed:** court-plane km/h, clamped to 15–140 and smoothed with an EMA.
- **Shots:** a sharp velocity change at a player, or a net crossing right after the ball was at a racket.
  Each shot is credited to the nearest player (`player.hits`, team hits, rally shots).
- **HUD (drawn last):** 14-point tapered neon yellow-gold comet trail; a yellow ball dot on the TOP VIEW radar.

### Elevated / balcony cameras (railings, wire mesh, background courts)

- **Foreground railing.** A wide dark horizontal band in the lower frame (balcony rail, hand rail) is
  treated as the end of the visible floor. Nothing below it can become the court, so the walkway strip
  under a railing is never selected. The court solvers, edge extraction and scoring treat the rows behind
  the rail as hidden, not as "off the floor".
- **Wire mesh and bars.** The floor mask is closed vertically (15x45, then 7x25) between 0.30 H and the
  railing, which bridges thin dark horizontal obstructions without reaching a background court at the top.
  Turf colour is sampled from a 5x5 median image, so wires never teach the colour model "dark turf".
  Floor behind a dense mesh is also classified on that median image.
- **Candidate gates.**
  - A court candidate must span at least 28 % of the frame height, and its centroid must not lie in the
    bottom 18 %.
  - The calibration person pass is full-frame. Each candidate earns a bonus for the share of player feet
    (y 18–80 %) that it contains.
  - Ankle keypoints sitting on the railing (feet hidden behind it) are ignored as colour seeds.
- **Players.**
  - A skeleton, when present, must look human: a shoulder above a hip, a plausible torso, legs below the
    hip, consistent shoulder and hip widths.
  - Without a skeleton, the box h/w must be 1.15–4.2 (h/w above 4.2 is always rejected).
  - A box that extends below the railing's bottom edge stands in front of it (a balcony post, or a
    spectator on the walkway) and is rejected.
  - Feet: x −1.2…11.2 m (side openings, foot on the turf); lengthwise up to the back glass (−0.95 m for
    upright players). Nothing behind the back glass is tracked.

### Player slots and teams

**Team A** (orange `#FF9F1C`) is the far half (court y < 10 m): **P1** far-left, **P2** far-right.
**Team B** (cyan `#00D4FF`) is the near half (camera side): **P3** near-left, **P4** near-right.
Left and right only seed the first assignment. At most two players are tracked per half, and a player is
never assigned across the net.

Identities are then held by `PlayerAppearanceReID` (`padeliq_reid.py`):

- **Signature per detection:** shirt zone (y 0.20–0.52, x 0.25–0.75 of the box) and shorts zone
  (y 0.52–0.78) as HSV + CIE-LAB histograms with dominant colour and contrast, plus perspective-normalised
  body height.
- **Bank:** one EMA signature per slot (α 0.08), learned only while the player is more than 1.5 m from the
  teammate and no crossing is in progress.
- **Assignment cost:** 45 % Kalman-predicted court position + 45 % clothing + 10 % stature. While
  teammates are within 1.4 m or their boxes overlap, clothing counts 75 %.
- **Guards:** a nested duplicate box of one person is dropped, foot-point noise is taken off the distance
  gate, and an empty slot only takes a detection that no tracked player claimed.

Tests: `python -m unittest test_padeliq_reid test_padeliq_score`.

### Broadcast HUD

The turf stays clean: the green court grid and the `TL, TR, BR, BL, NET-L, NET-R` handles only show in
manual calibration (`C`). Per player: a perspective ground ring, corner brackets, a `P1 | TEAM A` /
`11 hits  2.1 km/h` tag (coral `HIT!` flash for 0.45 s after a shot) and a dashed teammate distance line.
Widgets: scorebug (top-left), rally pill (top-centre), `TOP VIEW` radar (top-right), `MATCH STATS`
(bottom-left).

### Live score (`padeliq_score.py`)

- **Display.** Official padel scoring: 0 → 15 → 30 → 40 → GAME, with golden point at 40 : 40 (or
  advantage, `G`), games to 6 with a two-game margin, tie-break at 6-6, sets. The top-left scorebug shows
  `TEAM A (P1 / P2)` and `TEAM B (P3 / P4)` with the serve ball, games and points, and a status strip
  (`BREAKPOINT`, `GOLDEN POINT`, `SET POINT`, `GAME TEAM A/B`). The top-centre pill shows
  `RALLY #2  22 SHOTS  34.0 s`, `WAITING FOR THE SERVE`, or `POINT TEAM A/B` for 2.5 s after a point.
- **Automatic points (heuristic, single camera).**
  - A rally starts at the first shot or the first confirmed net crossing.
  - The team whose half the ball enters must play it. A shot hands it to the other team. A ball that
    stays on the hitter's side (the net) returns it to the hitter.
  - If that team does not return the ball within 2.2 s (ball stopped, lost, out or in the net), the other
    team scores.
  - After each point there is a 3.5 s cooldown.
- **Manual override, always available:** `1` / `2` add a point for Team A / B, `U` undoes the last point,
  `0` resets, `G` switches golden point ↔ advantage. On the dashboard: **+1 Team A [1]**,
  **+1 Team B [2]**, **Undo**, **Auto points** (on/off) and **Reset score [0]**.
- **Ball recall matters.** With low ball visibility (e.g. a phone over Wi-Fi), automatic points are less
  reliable, so keep the manual keys at hand.

### Benchmarks (this laptop, CPU only)

| Metric                                   | Before          | After                      |
|------------------------------------------|-----------------|----------------------------|
| AI tick (detect + pose), median          | 56.6 ms         | 22.2 ms isolated · 28–38 ms in the live loop |
| HUD render, full / compact               | 15.1 / 3.8 ms   | 7.3 / 2.5 ms               |
| Web stream, 1 viewer                     | –               | 57–59 fps, E2E 24 ms median |
| Web stream, 3 viewers                    | 4.2 fps each    | 58.6 fps each              |
| Desktop display (replay)                 | –               | 51–57 fps, capture→display 27–29 ms |
| Ball tracker precision (40-crop sheet)   | ~40–45 %        | ~78 %                      |
| Phone → server ACK round-trip (localhost sim) | –          | 6–8 ms, JPEG decode 4.4 ms |

E2E = camera frame captured (or phone JPEG received) → annotated JPEG ready.

## Production build: hardware lock, 60 fps loop, endurance

### Hardware benchmark and provider lock (`padeliq_hardware.py`)

At startup the engine inspects the machine (CPU cores / threads, RAM, PyTorch build, CUDA, DirectML, MPS,
OpenVINO devices, OpenCV threads) and times the real AI tick (person + ball detection, then pose on every player
crop) on each backend that can run here: `cuda-fp16`, `cuda-fp32`, `openvino-gpu`, `openvino-cpu`,
`pytorch-cpu`. The fastest *stable* provider is locked for the session. Stable means every timed pass
succeeded, the tail latency is sane and the backend finds the same players as the CPU reference (this is what
rejects half precision on GPUs that return NaN in FP16). The result is cached in `hardware_profile.json`
(machine-local, keyed by CPU / GPU / driver / runtime versions), so later starts lock the provider instantly;
`--rebenchmark` forces a fresh run and `--ai-provider NAME` forces a backend. On CUDA the detector runs with
`cudnn.benchmark = True` and `half=True` for FP16. Every provider is pre-warmed with 2 dummy frames.

Measured on this laptop (Intel Core i7-9750H, 6 cores / 12 threads, 15.9 GB RAM, NVIDIA GeForce GTX 1650 4 GB), 1280x720 court frame, `yolov8n` @ 480:

| Provider | AI tick median | p95 | Detection only | AI FPS | Status |
|---|---|---|---|---|---|
| `openvino-cpu` | 30.4 ms | 48.9 ms | 11.3 ms | 32.9 | stable, **selected** |
| `pytorch-cpu` | 62.0 ms | 66.8 ms | 28.8 ms | 16.1 | stable |
| `openvino-gpu` (GTX 1650 through OpenCL) | 93.7 ms | 96.8 ms | 42.8 ms | 10.7 | stable, slower than the CPU |
| `cuda-fp16` / `cuda-fp32` | – | – | – | – | not available: PyTorch 2.15.0+cpu is a CPU-only wheel |

The AI tick here runs a fresh pose on every player crop (worst case); the live engine re-uses poses on
alternate ticks. To benchmark the GTX 1650 through CUDA, install a CUDA build of PyTorch (pick the command for
your driver at https://pytorch.org/get-started/locally/) and run `python padeliq_hardware.py --rebenchmark`;
the engine then locks CUDA only if it is both faster and stable.

### Decoupled 60 fps render loop

Capture, AI inference, ball tracking and HUD rendering run in separate threads; the display / MJPEG loop wakes
on every camera frame and never waits for YOLO. Between AI ticks the rings, corner brackets and tags are
motion-predicted to the capture time of the frame being drawn, and the comet head is carried forward with the
ball's Kalman velocity. The ball tracker now runs on every frame of a 60 fps camera (it was capped near 30 Hz).

| Metric (this laptop) | Before | After |
|---|---|---|
| HUD render, full / compact (720p) | 6.8 / 5.3 ms | 2.2 / 2.0 ms |
| Render loop while recording MP4 (headless smoke run) | ~40 fps (encoder inline) | 52 – 55 fps (encoder thread, real-time 30 fps file) |
| Memory allocated per HUD frame | 1.2 MB | 5 KB |
| Real window, 59.94 fps source | – | 59.5 – 60.2 fps displayed in steady state, capture→display 13 ms median |
| Ball tracker on a 60 fps source | ~32 Hz | 59.9 Hz |

Translucent effects are blended on their own ROI only, with 8-bit premultiplied sprites and reusable per-thread
scratch buffers. The only full-frame operation per tick is one in-place copy of the camera frame into a reusable
HUD buffer.

### Endurance

Every history is a fixed-size `collections.deque` (ball trail, hit log, trajectory buffers, player trails, undo
history, rate meters), the Re-ID bank is a constant-size moving average, and the widget / ring sprite caches
are bounded. A 20-minute headless soak on the 59.94 fps replay
(`--soak-seconds 1200`) rendered 69,855 HUD frames and 20,911 AI frames through 115 rallies: process memory
645 MB after warm-up and 656 MB at the end, 7 threads throughout, display rate never below 57 fps, no errors.
Run `--soak-seconds 3600` (launcher option `E`) for the full hour on the venue machine.

### Logitech BRIO pipeline

DirectShow first (then MSMF, then any backend), `FOURCC('M','J','P','G')` before the size, 1280x720, 60 fps
requested (the driver clamps to what the USB mode delivers; the measured rate is reported in `/api/status`),
`CAP_PROP_BUFFERSIZE = 1`. Drift safeguards, where the driver supports them:

- **Focus lock**: autofocus gets 2.5 s after connecting, then the lens position is held (restored
  at once after a reconnect). `O` re-runs it; `--no-focus-lock` keeps continuous autofocus.
- **Exposure guard**: in auto exposure, if the delivered frame rate falls below 60 % of the camera's normal
  rate for 2 s (the driver stretched the shutter for dim light), the engine switches to the capped sport
  shutter with gain / gamma lift so the ball stays sharp. `E` returns to auto; `--no-exposure-guard` disables it.

### Far court: net-tape clipped players

From a low camera the whole far half is seen through the net, and the pose network tends to drop occluded
ankles onto the white tape. `clip_aware_ground_point` finds the tape in the image (camera model from the court
homography, then snapped onto the real white stripe) and, when an ankle or box bottom lies on it, takes the
foot from a perspective stature projection of the visible shoulders / hips (body proportions, so no assumption
about height or distance), fused with the box bottom when the shoes are visible through the mesh. A tracked
player whose foot point still jitters behind the back glass stays tracked and is placed on the floor in front
of it. Replaying the demo clip's detections through the tracker with the old and the new foot logic (600 AI
ticks, identical inputs): P1 is live on 70 % of the ticks (was 53 %), P2 on 80 % (was 62 %), both far players
together on 58 % (was 41 %). The remaining gaps are detector misses and far players hidden behind the near pair;
the HUD bridges them by holding the motion-predicted graphics for up to 0.8 s.

### Optional AI analyst: Gemini <-> OpenAI <-> local (`padeliq_ai_analyst.py`)

A daemon thread behind a `queue.Queue(maxsize=2)` turns each finished point into three things, shown as a small
bottom-centre ticker pill for 3.5 s, in the dashboard and in `GET /api/state` -> `analyst`:

1. `shot_type` - `Smash Winner`, `Lob Winner`, `Volley Winner`, `Cross-Court Winner`, `Net Tap`,
   `Unforced Error`, `Rally Point`, ...
2. `kit_audit_ok` - orange P1 / P2 on the far side, cyan P3 / P4 on the near side, no tag on a spectator or
   duplicate (also re-checked every 15 s between rallies)
3. `insight` - one TV ticker line of at most 90 characters

Routing, with keys from the untracked `.env` (`GEMINI_API_KEY`, `OPENAI_API_KEY`; see `.env.example`):

| Clouds live | Vision audit of the 640x360 JPEG (quality 68) | Ticker line |
|---|---|---|
| Gemini + OpenAI | Gemini `gemini-2.5-flash` (1.5 s deadline) | OpenAI `gpt-4o-mini` (1.8 s), in parallel |
| OpenAI only (Gemini failed, slow or key rejected) | `gpt-4o-mini` vision | from the same reply |
| Gemini only | `gemini-2.5-flash` | from the same reply |
| none (offline, both cooling off, no keys) | local tracker check | local rule engine, instantly |

- **Gemini key probe.** At start-up one background request (1.5 s) checks the key: `x-goog-api-key` header,
  then `?key=`, then `Authorization: Bearer` after a 401 / 403; a retired model (404) moves on to the next one
  (`gemini-2.5-flash`, `gemini-2.0-flash`). The route that answers 200 is locked. The `AQ.` key in use here is
  accepted directly as an API key (`x-goog-api-key`, ~0.6 s); Bearer is refused with 401 and `gemini-2.0-flash`
  is retired.
- **Failover.** A cloud that fails or misses its deadline is skipped for a growing cool-off (20 s, 40 s, ... 5 min);
  a rejected key is not retried. Nothing is drawn on the HUD and nothing is logged as a warning.
- **Cost to the 60 fps loop.** `on_point()` is ~50 microseconds. `offer_frame()` is one attribute read per tick;
  once per rally (rallies of 2+ shots) or periodic audit it takes one private copy of the HUD frame (~0.6 - 1 ms).
  Down-scaling, JPEG encoding and every network call run in the analyst thread. At most one cloud round per 12 s.
- **Limits.** The shot label is the vision model's reading of one frame captured when the point is awarded,
  plus the tracker's facts (who hit last, from which zone) - a best-effort label, not ball-trajectory analysis.
  The audit is reported (dashboard chip, `/api/state`); it does not change player identities.
- `--no-vision-audit` keeps snapshots off the network (ticker text only); `--no-analyst` switches everything
  off. Keys are read from the environment or `.env` only and are never logged or returned by the API.

## Stage hotkeys

| Key   | Desktop window                                | Web dashboard                    |
|-------|-----------------------------------------------|----------------------------------|
| `C`   | Calibrate: drag court corners                 | Drag court corners               |
| `Enter` | Confirm the detected court                  | Confirm                          |
| `A`   | Orientation check + re-scan the court         | Auto-calibrate                   |
| `L`   | Lock / unlock the calibration (geometry keys and scene-cut re-calibration disabled) | Lock button |
| `E`   | Auto exposure ↔ Fast Sport Shutter (USB webcams) | Shutter button                |
| `K`   | Camera driver settings (Power Line Frequency) | Camera settings button          |
| `O`   | Re-run autofocus, then lock the lens again (USB webcams) | –                    |
| `F`   | Borderless fullscreen                         | (browser F11)                    |
| `F12` | Failover: live camera ↔ clean replay, swapped only once the target has frames | Failover button |
| `M`   | Mobile QR portal overlay                      | Mobile QR Portal modal           |
| `R`   | Rotate the camera feed 90° clockwise + re-calibrate (always allowed; releases and re-takes the lock) | 🔄 Rotate [R] button |
| `1` / `2` | +1 point Team A (P1·P2) / Team B (P3·P4) | +1 Team A [1] / +1 Team B [2]     |
| `U`   | Undo the last point                           | Undo                             |
| `0`   | Reset the score (0 : 0, games 0-0)            | Reset score [0]                  |
| `G`   | Golden point ↔ advantage at 40 : 40           | `POST /api/score/golden`         |
| `S`   | Start / stop MP4 recording                    | –                                |
| `X`   | Reset player stats                            | –                                |
| `Q`   | Quit                                          | –                                |

If a USB camera drops frames for more than 0.4 s (or its reads fail for 0.12 s), the last clean frame is held
with a tiny `RECONNECTING CAMERA...` pill while the handle is re-initialised in the background. The scorebug,
statistics, calibration and player identities stay as they are, and the rally timers skip the outage, so a
glitch is never scored as a missed return.

## Web API (selection)

- **Video and data:** `GET /video.mjpg` · `GET /api/status` · `GET /api/telemetry` · `WS /ws/telemetry`
- **Source:** `POST /api/source {"type": "webcam|mobile|sim|esp32|rtsp|youtube|auto|url", "value": "..."}`
- **Calibration:** `POST /api/calibration/auto` · `POST /api/calibration/confirm` ·
  `POST /api/calibration/lock {"locked": true}`
- **Camera:** `POST /api/camera/exposure {"mode": "auto|sport|toggle"}` · `POST /api/camera/settings` ·
  `POST /api/failover`
- **Live state:** `GET /api/state` (score, rally, ball, camera, AI provider and the `analyst` block:
  `badge` = `AI ANALYST: GEMINI + OPENAI` / `OPENAI` / `GEMINI` / `LOCAL`, `shot_type`, `kit_audit_ok`,
  latest `insight`, `kit_audit`, per-cloud `providers` health)
- **Score:** `GET /api/score` · `POST /api/score/point {"team": "A|B"}` · `POST /api/score/undo` ·
  `POST /api/score/reset` · `POST /api/score/auto {"enabled": true}` (also in `/api/telemetry` → `score`)
- **Mobile portal:** `GET /mobile-camera` · `GET /api/qr.png` · `GET /api/mobile/pair` (same-LAN token) · `GET /api/mobile/status` · `WS /ws/mobile-cam`
- **Reports:** `GET /api/report.json|csv|html`
- **Docs:** interactive docs at `/api/docs`

## Smoke tests

```bat
python padeliq_live_stream.py --source sim --test-run 100
python padeliq_live_stream.py --source sim --test-run 300 --test-stage-keys --test-failover
python padeliq_live_stream.py --source sim --test-run 320 --test-score
```

`--test-score` presses `1`, `1`, `2`, checks the score, and saves `scoreboard_verified.jpg`.

```bat
python -m unittest test_padeliq_reid test_padeliq_score test_padeliq_ai_analyst test_padeliq_hud_endurance test_padeliq_camera_hardware
python padeliq_hardware.py --rebenchmark
python padeliq_live_stream.py --source sim --soak-seconds 3600 --soak-report 60
python padeliq_live_stream.py --source sim --bench-display 20
```

Unit tests need no camera, GPU or network. `--soak-seconds` is a headless endurance run that logs memory,
threads and frame rates every minute and exits 0 when memory stayed flat. `--bench-display` opens the real
window for N seconds and reports the displayed frame rate.
