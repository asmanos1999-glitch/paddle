# -*- coding: utf-8 -*-
"""PadelIQ physical-obstruction awareness: what is the court, and what is a static obstacle in front of the camera.

An elevated / balcony camera looks at the court through glass, a wire-mesh fence, fence posts and wall signs.
A dark vertical post behind mesh reads as "a standing person" to the detector, and a horizontal fence beam cuts
real players into a top and a bottom fragment. This module holds the three pure helpers the tracker uses:

  StaticSceneModel      a small (320 px wide, colour) selective background model. A detection whose interior shows the
                        long-term background - a post, a pillar, a wall sign - is a camera obstruction; a real
                        player always covers the background behind him, even while standing still.
  detect_fence_band     rows of a wide dark horizontal foreground beam crossing the middle of the picture.
  stitch_across_band    merges the vertically aligned top / bottom fragments of one player cut by that beam.

Plus `shirt_mismatch`, which compares a clothing signature with a plain colour word ("yellow") reported by the
cloud scene supervisor. No tracker state lives here; everything is NumPy / OpenCV and costs well under 1 ms.
"""
import cv2
import numpy as np

MODEL_WIDTH = 320


class StaticSceneModel:
    """Selective running background on a down-scaled COLOUR image (a red shirt on blue turf has the same
    grey level as the turf - only the colour tells the player from the floor behind him).

    Per cell: `bg` (the background colour), `age` (seconds the cell has shown that background) and `odd`
    (seconds it has shown something else). A cell that matches is slowly adapted (lighting drift); a cell that
    shows something else for ADOPT_S is taken over as the new background (a bag left on the court, a moved
    chair). `static_fraction(box)` is the share of the box's central strip that currently shows background that
    has been there for at least `min_age` seconds.

    A second map, `quiet`, holds the seconds since a cell last changed from one frame to the next
    (`motionless_fraction`): the "does anything move in there at all" cue for objects that arrived later.

    Players are never learned as background: cells inside the `protect` boxes (the candidates that passed the
    player validation on the previous tick) are not adopted, however long somebody stands on one spot.

    Fail-open by construction: an exposure jump, a camera shake or a fresh model makes cells "not background",
    which never rejects anybody."""
    MATCH_T = 13.0              # largest B / G / R difference within which a cell matches the background
    BG_ALPHA = 0.03             # lighting adaptation of matching cells, per observation
    ADOPT_S = 20.0              # a cell showing something else for this long becomes the new background
    MAX_AGE_S = 600.0
    STATIC_S = 2.5              # a box without a human skeleton must show background this long ...
    STATIC_SKELETON_S = 8.0     # ... one WITH a plausible skeleton this long (nobody stands pixel-frozen for 8 s)
    STATIC_FRAC = 0.85          # share of the central strip that must be old background
    STRIP = (0.25, 0.75, 0.08, 0.92)        # x0, x1, y0, y1 of the judged strip, fractions of the box
    GLOBAL_CHANGE = 0.40        # fewer matching cells than this share = the whole picture changed: start over

    def __init__(self, width=MODEL_WIDTH):
        self.width = int(width)
        self.reset()

    def reset(self):
        self.bg = self.age = self.odd = self.match = self.prev = self.quiet = None
        self.src_shape = None
        self.last_ts = None
        self.frames = 0
        self.resets = 0

    @property
    def ready(self):
        return self.bg is not None and self.match is not None

    def _small(self, frame):
        # bilinear down-scale + a 3 x 3 blur: ~0.4 ms at 1280 x 720 (an area resize costs 3 ms)
        h, w = frame.shape[:2]
        mw = max(16, min(self.width, w))
        mh = max(8, int(round(h * mw / float(w))))
        small = cv2.resize(frame, (mw, mh), interpolation=cv2.INTER_LINEAR) if (mw, mh) != (w, h) else frame
        if small.ndim == 2:
            small = cv2.cvtColor(small, cv2.COLOR_GRAY2BGR)
        return cv2.GaussianBlur(small, (3, 3), 0)

    @staticmethod
    def _diff(a, b):
        """Largest per-channel absolute difference of two 8-bit colour images (one 8-bit channel; the same
        operation on float32 images is ten times slower)."""
        d0, d1, d2 = cv2.split(cv2.absdiff(a, b))
        return cv2.max(cv2.max(d0, d1), d2)

    def observe(self, frame, ts, protect=None):
        """Feed one frame (the image the detector ran on). Under 1 ms at 1280 x 720. `protect` = image boxes of
        validated players: whatever is inside them is never adopted as background."""
        if frame is None or frame.ndim < 2:
            return False
        gray = self._small(frame)
        shape = tuple(frame.shape[:2])
        if self.bg is None or self.bg.shape != gray.shape or self.src_shape != shape:
            self.bg = gray.astype(np.float32)
            self.age = np.zeros(gray.shape[:2], np.float32)
            self.odd = np.zeros(gray.shape[:2], np.float32)
            self.quiet = np.zeros(gray.shape[:2], np.float32)
            self.prev = gray
            self.match = None
            self.src_shape, self.last_ts, self.frames = shape, float(ts), 1
            return True
        dt = float(ts) - self.last_ts
        if dt <= 0.0:
            return False
        dt = min(dt, 0.5)
        self.last_ts = float(ts)
        self.frames += 1
        # masked OpenCV arithmetic (no boolean indexing, no temporaries): the whole update stays well under 1 ms
        m8 = cv2.compare(self._diff(gray, cv2.convertScaleAbs(self.bg)), self.MATCH_T, cv2.CMP_LT)   # 255 = match
        if self.frames > 5 and cv2.countNonZero(m8) < self.GLOBAL_CHANGE * m8.size:
            # Most of the picture changed at once: an exposure / white-balance step, a bumped camera, another
            # view. Nothing can be called "long-term background" any more - start over (fail-open).
            self.bg = gray.astype(np.float32)
            self.age[:] = 0.0
            self.odd[:] = 0.0
            self.quiet[:] = 0.0
            self.prev = gray
            self.match = None
            self.resets += 1
            return True
        n8 = cv2.bitwise_not(m8)
        match = m8 > 0
        cv2.add(self.age, dt, dst=self.age, mask=m8)
        cv2.min(self.age, self.MAX_AGE_S, dst=self.age)
        cv2.add(self.odd, dt, dst=self.odd, mask=n8)
        self.odd[match] = 0.0
        moved = cv2.compare(self._diff(gray, self.prev), 0.6 * self.MATCH_T, cv2.CMP_GE)
        cv2.add(self.quiet, dt, dst=self.quiet)
        cv2.min(self.quiet, self.MAX_AGE_S, dst=self.quiet)
        self.quiet[moved > 0] = 0.0
        self.prev = gray
        if protect is not None:
            sh, sw = shape
            mh, mw = gray.shape[:2]
            for b in protect:
                bx0, by0 = max(0, int(b[0] * mw / sw)), max(0, int(b[1] * mh / sh))
                bx1, by1 = min(mw, int(np.ceil(b[2] * mw / sw))), min(mh, int(np.ceil(b[3] * mh / sh)))
                if bx1 > bx0 and by1 > by0:
                    self.odd[by0:by1, bx0:bx1] = 0.0
        cv2.accumulateWeighted(gray, self.bg, self.BG_ALPHA, mask=m8)
        adopt = self.odd > self.ADOPT_S
        if adopt.any():
            self.bg[adopt] = gray[adopt]
            self.age[adopt] = 0.0
            self.odd[adopt] = 0.0
            match = match | adopt
        self.match = match
        return True

    def _strip(self, box):
        if not self.ready or box is None:
            return None
        sh, sw = self.src_shape
        mh, mw = self.bg.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in box[:4]]
        bw, bh = x2 - x1, y2 - y1
        if bw < 4 or bh < 8:
            return None
        fx0, fx1, fy0, fy1 = self.STRIP
        ax0 = int(np.floor((x1 + fx0 * bw) * mw / sw))
        ax1 = int(np.ceil((x1 + fx1 * bw) * mw / sw))
        ay0 = int(np.floor((y1 + fy0 * bh) * mh / sh))
        ay1 = int(np.ceil((y1 + fy1 * bh) * mh / sh))
        ax0, ay0 = max(0, ax0), max(0, ay0)
        ax1, ay1 = min(mw, max(ax1, ax0 + 1)), min(mh, max(ay1, ay0 + 1))
        if ax1 <= ax0 or ay1 <= ay0 or (ax1 - ax0) * (ay1 - ay0) < 3:
            return None
        return ay0, ay1, ax0, ax1

    def static_fraction(self, box, min_age=None):
        """Share (0..1) of the box's central strip showing background at least `min_age` seconds old; None while
        the model cannot judge (not ready, box too small / off-frame)."""
        r = self._strip(box)
        if r is None:
            return None
        ay0, ay1, ax0, ax1 = r
        need = self.STATIC_S if min_age is None else float(min_age)
        old = self.match[ay0:ay1, ax0:ax1] & (self.age[ay0:ay1, ax0:ax1] >= need)
        return float(np.mean(old))

    def motionless_fraction(self, box, secs=1.0):
        """Share (0..1) of the box's central strip in which nothing changed for `secs` seconds; None while the
        model cannot judge."""
        r = self._strip(box)
        if r is None or self.quiet is None:
            return None
        ay0, ay1, ax0, ax1 = r
        return float(np.mean(self.quiet[ay0:ay1, ax0:ax1] >= float(secs)))

    def still_fraction(self, box, secs=1.0):
        """max(old background, motionless): how much of the box is "nothing happening" by either cue."""
        vals = [v for v in (self.static_fraction(box, secs), self.motionless_fraction(box, secs)) if v is not None]
        return max(vals) if vals else None

    def is_obstruction(self, box, skeleton=None):
        """True when the box interior is a static camera obstruction (post, pillar, wall sign, empty background).
        `skeleton` = True when the pose network found a plausible human skeleton in it (judged far more
        patiently), None / False otherwise."""
        frac = self.static_fraction(box, self.STATIC_SKELETON_S if skeleton is True else self.STATIC_S)
        return frac is not None and frac >= self.STATIC_FRAC


# =====================================================================
# Foreground fence beam / railing crossing the court view
# =====================================================================
def valid_band(band, frame_h, min_frac=0.008, max_frac=0.30):
    """(y0, y1) in pixels when the band is a plausible foreground beam for a frame of height `frame_h`, else None."""
    if band is None:
        return None
    try:
        y0, y1 = float(band[0]), float(band[1])
    except (TypeError, ValueError, IndexError):
        return None
    if not (np.isfinite(y0) and np.isfinite(y1)):
        return None
    y0, y1 = min(y0, y1), max(y0, y1)
    y0, y1 = max(0.0, y0), min(float(frame_h), y1)
    if not (min_frac * frame_h <= y1 - y0 <= max_frac * frame_h):
        return None
    if y1 < 0.08 * frame_h or y0 > 0.92 * frame_h:
        return None
    return y0, y1


def detect_fence_band(frame, x_span=None, y_range=(0.22, 0.80), dark_frac=0.55):
    """Rows (top, bottom) of the thickest wide dark horizontal bar between `y_range` of the frame height - a
    fence beam / railing in front of the court - or None. `x_span` = (x0, x1) columns to judge (the court)."""
    if frame is None or frame.ndim != 3:
        return None
    h, w = frame.shape[:2]
    x0, x1 = (0, w) if x_span is None else (int(max(0, x_span[0])), int(min(w, x_span[1])))
    if x1 - x0 < 0.25 * w:
        x0, x1 = 0, w
    step = max(1, w // 480)
    hsv = cv2.cvtColor(frame[:, x0:x1:step], cv2.COLOR_BGR2HSV)
    V, S = hsv[:, :, 2], hsv[:, :, 1]
    dark = ((V < 62) & ((S < 110) | (V < 36))).astype(np.float32)
    frac = cv2.blur(dark.mean(axis=1).reshape(-1, 1), (1, 3)).ravel()
    lo, hi = int(y_range[0] * h), int(y_range[1] * h)
    run_min = max(4, int(round(0.010 * h)))
    best, y = None, lo
    while y < hi:
        if frac[y] > dark_frac:
            top = y
            while y + 1 < h and frac[y + 1] > 0.8 * dark_frac:
                y += 1
            if y - top + 1 >= run_min and (best is None or y - top > best[1] - best[0]):
                best = (top, y)
        y += 1
    return None if best is None else valid_band(best, h)


def stitch_across_band(boxes, kps, band, frame_shape):
    """Merge the two fragments of one player cut by a horizontal fence beam.

    A top fragment ends in / at the band, a bottom fragment starts in / at it, and the two are vertically aligned
    (they overlap by at least half of the narrower one and are of similar width). The pair becomes ONE box (their
    union); its keypoints are dropped, because each fragment's skeleton was hallucinated for half a body.

    Returns (boxes, kps, stitched) with `stitched[i]` True for a merged box; inputs are returned unchanged when
    nothing was merged."""
    n = 0 if boxes is None else len(boxes)
    if band is None or n < 2:
        return boxes, kps, [False] * n
    h = frame_shape[0]
    y0, y1 = float(band[0]), float(band[1])
    tol = max(6.0, 0.02 * h)
    B = [tuple(float(v) for v in b[:4]) for b in boxes]
    tops = [i for i, b in enumerate(B) if y0 - tol <= b[3] <= y1 + tol and b[1] < y0 - 0.5 * tol]
    bots = [i for i, b in enumerate(B) if y0 - tol <= b[1] <= y1 + tol and b[3] > y1 + 0.5 * tol]
    pairs = []
    for i in tops:
        for j in bots:
            if i == j:
                continue
            a, b = B[i], B[j]
            wa, wb = a[2] - a[0], b[2] - b[0]
            if wa < 4 or wb < 4 or not (0.4 <= wa / wb <= 2.5):
                continue
            ov = min(a[2], b[2]) - max(a[0], b[0])
            if ov < 0.5 * min(wa, wb):
                continue
            ux1, ux2 = min(a[0], b[0]), max(a[2], b[2])
            if (b[3] - a[1]) / max(1.0, ux2 - ux1) > 5.5:
                continue                                 # taller and thinner than any person: two posts
            pairs.append((-ov / min(wa, wb), i, j))
    if not pairs:
        return boxes, kps, [False] * n
    used, merged = set(), []
    for _, i, j in sorted(pairs):
        if i in used or j in used:
            continue
        used.update((i, j))
        a, b = B[i], B[j]
        merged.append((min(a[0], b[0]), a[1], max(a[2], b[2]), b[3]))
    out_b = [B[i] for i in range(n) if i not in used] + merged
    has_k = kps is not None and len(kps) == n
    out_k = ([kps[i] for i in range(n) if i not in used] + [None] * len(merged)) if has_k else None
    flags = [False] * (n - len(used)) + [True] * len(merged)
    return np.asarray(out_b, np.float32).reshape(-1, 4), out_k, flags


def band_overlap(box, band):
    """Share of the box's height that lies inside the band (0..1)."""
    if band is None:
        return 0.0
    y1, y2 = float(box[1]), float(box[3])
    return max(0.0, min(y2, band[1]) - max(y1, band[0])) / max(1.0, y2 - y1)


# =====================================================================
# Colour words (cloud scene supervisor) vs clothing signatures
# =====================================================================
_COLOR_BGR = {
    "yellow": (30, 220, 235), "white": (240, 240, 240), "black": (25, 25, 25), "grey": (128, 128, 128),
    "red": (40, 40, 210), "blue": (200, 90, 30), "navy": (90, 40, 20), "green": (60, 170, 60),
    "orange": (20, 130, 240), "pink": (180, 120, 240), "purple": (160, 50, 120), "cyan": (220, 200, 60),
    "brown": (40, 70, 120), "lime": (60, 240, 170),
}
_COLOR_ALIASES = {"gray": "grey", "dark": "black", "light blue": "cyan", "sky": "cyan", "sky blue": "cyan",
                  "turquoise": "cyan", "teal": "cyan", "dark blue": "navy", "neon": "lime", "neon yellow": "yellow",
                  "fluorescent": "lime", "gold": "yellow", "maroon": "red", "violet": "purple", "magenta": "pink",
                  "beige": "white", "cream": "white", "silver": "grey"}
COLOR_LAB = {name: cv2.cvtColor(np.array([[bgr]], np.uint8), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
             for name, bgr in _COLOR_BGR.items()}


def normalize_color(word):
    """A model's colour word -> one of the COLOR_LAB names, or None."""
    w = " ".join(str(word or "").strip().lower().replace("-", " ").replace("_", " ").split())
    if not w:
        return None
    if w in COLOR_LAB:
        return w
    if w in _COLOR_ALIASES:
        return _COLOR_ALIASES[w]
    for part in reversed(w.split()):                     # "bright yellow" -> yellow, "dark grey" -> grey
        if part in COLOR_LAB:
            return part
        if part in _COLOR_ALIASES:
            return _COLOR_ALIASES[part]
    return None


def shirt_mismatch(sig, color):
    """0 (the signature's shirt is that colour) .. 1 (clearly another colour); None when it cannot be judged."""
    name = normalize_color(color)
    if name is None or sig is None or sig.get("shirt_lab") is None:
        return None
    lab = np.asarray(sig["shirt_lab"], np.float32).ravel()[:3]
    ref = COLOR_LAB[name]
    d = float(np.sqrt((0.45 * (lab[0] - ref[0])) ** 2 + (lab[1] - ref[1]) ** 2 + (lab[2] - ref[2]) ** 2))
    return float(np.clip((d - 28.0) / 45.0, 0.0, 1.0))
