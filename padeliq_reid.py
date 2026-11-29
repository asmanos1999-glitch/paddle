# -*- coding: utf-8 -*-
"""PadelIQ clothing / jersey & body appearance Re-ID.

`PlayerAppearanceReID` keeps one locked appearance signature per player slot (P1..P4) and turns it into the
appearance / stature terms of the slot manager's joint assignment cost, so teammates who cross, swap sides or
hide behind each other (or the wire mesh) come back with their own IDs.

Signature of one detection (`extract_signature`):
  * upper torso / shirt zone   y in [0.20, 0.52], x in [0.25, 0.75] of the box
  * lower body / shorts zone   y in [0.52, 0.78], x in [0.25, 0.75] of the box
    each as a 16 x 8 hue-saturation histogram plus an 8 x 4 x 4 (= 16 x 8) CIE-LAB histogram of the clothing
    pixels only (court turf, the local background and dark wire-mesh pixels are masked out), the dominant LAB
    colour, the luminance contrast inside the shirt and the shorts-to-shirt luminance contrast;
  * stature: perspective-corrected body height (box height x ground scale at the foot point, from the court
    homography) and the shoulder-to-height proportion.

All distances are in [0, 1] (0 = identical).
"""
import math

import cv2
import numpy as np

TORSO_ZONE = (0.20, 0.52, 0.25, 0.75)       # y0, y1, x0, x1 as fractions of the player box
LEGS_ZONE = (0.52, 0.78, 0.25, 0.75)
HS_BINS = (16, 8)                           # hue x saturation
LAB_BINS = (8, 4, 4)                        # L x a x b  (8 x 16 = the same 16 x 8 = 128 cells)
LAB_AB_RANGE = (48, 208)                    # a / b histogram range (128 = neutral in 8-bit LAB)
ACHROMA_SAT = 28                            # below this saturation the hue is noise -> one achromatic cell
MESH_V = 38                                 # darker than this = wire mesh / shadow (unless the clothing is dark)
BG_DELTA_E = 14.0                           # LAB distance below which a pixel counts as local background
TURF_DELTA_E = 16.0
MIN_ZONE_PX = 12
MIN_KEEP_FRAC = 0.25                        # the mask must keep this share of a zone, else it is relaxed
KCONF = 0.35


def _lab_dist(lab, ref):
    """Per-pixel LAB distance to `ref` with the luminance weighted by 0.5 (shadows are not a different colour)."""
    d = lab.astype(np.float32) - np.asarray(ref, np.float32).reshape(1, 1, 3)
    return np.sqrt(0.25 * d[:, :, 0] ** 2 + d[:, :, 1] ** 2 + d[:, :, 2] ** 2)


def _zone_rect(box, zone, shape):
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    bw, bh = x2 - x1, y2 - y1
    h, w = shape[:2]
    zx1, zx2 = int(round(x1 + zone[2] * bw)), int(round(x1 + zone[3] * bw))
    zy1, zy2 = int(round(y1 + zone[0] * bh)), int(round(y1 + zone[1] * bh))
    zx1, zx2 = max(0, zx1), min(w, zx2)
    zy1, zy2 = max(0, zy1), min(h, zy2)
    if zx2 - zx1 < 2 or zy2 - zy1 < 2 or (zx2 - zx1) * (zy2 - zy1) < MIN_ZONE_PX:
        return None
    return zx1, zy1, zx2, zy2


def _local_background(frame, box, rect):
    """Median LAB of the two thin strips just outside the box at the zone's rows (turf / glass / mesh behind
    the player). None when both strips are off-frame."""
    x1, _, x2, _ = [float(v) for v in box[:4]]
    bw = x2 - x1
    h, w = frame.shape[:2]
    sw = max(2, int(round(0.10 * bw)))
    strips = []
    for sx1, sx2 in ((int(x1) - sw, int(x1)), (int(x2), int(x2) + sw)):
        sx1, sx2 = max(0, sx1), min(w, sx2)
        if sx2 - sx1 >= 1:
            strips.append(frame[rect[1]:rect[3], sx1:sx2].reshape(-1, 3))
    if not strips:
        return None
    px = np.vstack(strips)
    if len(px) < 4:
        return None
    lab = cv2.cvtColor(px.reshape(-1, 1, 3), cv2.COLOR_BGR2LAB).reshape(-1, 3)
    return np.median(lab, axis=0)


def _zone_features(frame, box, zone, turf_lab=None):
    """Histograms + dominant colour of the clothing pixels inside one zone, or None when the zone is too small."""
    rect = _zone_rect(box, zone, frame.shape)
    if rect is None:
        return None
    patch = frame[rect[1]:rect[3], rect[0]:rect[2]]
    if patch.shape[0] * patch.shape[1] > 2400:               # near players: plenty of pixels, keep it cheap
        f = math.sqrt(2400.0 / (patch.shape[0] * patch.shape[1]))
        patch = cv2.resize(patch, (max(2, int(patch.shape[1] * f)), max(2, int(patch.shape[0] * f))),
                           interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(patch, cv2.COLOR_BGR2LAB)
    n = patch.shape[0] * patch.shape[1]

    keep_bg = np.ones(patch.shape[:2], bool)
    bg = _local_background(frame, box, rect)
    if bg is not None:
        keep_bg &= _lab_dist(lab, bg) > BG_DELTA_E
    if turf_lab is not None:
        keep_bg &= _lab_dist(lab, turf_lab) > TURF_DELTA_E
    keep_dark = hsv[:, :, 2] >= MESH_V
    # Relax the mask step by step when it would throw the clothing away (black kit, turf-coloured shirt).
    mask = keep_bg & keep_dark
    if mask.sum() < MIN_KEEP_FRAC * n:
        mask = keep_bg
        if mask.sum() < MIN_KEEP_FRAC * n:
            mask = keep_dark
            if mask.sum() < MIN_KEEP_FRAC * n:
                mask = np.ones(patch.shape[:2], bool)
    m8 = mask.astype(np.uint8) * 255

    hs_src = hsv.copy()
    hs_src[:, :, 0][hsv[:, :, 1] < ACHROMA_SAT] = 0           # grey / white / black: no meaningful hue
    hs = cv2.calcHist([hs_src], [0, 1], m8, list(HS_BINS), [0, 180, 0, 256]).astype(np.float32)
    hs = cv2.GaussianBlur(hs, (3, 3), 0.6, borderType=cv2.BORDER_REPLICATE)
    lab_c = lab.copy()
    lo, hi = LAB_AB_RANGE
    np.clip(lab_c[:, :, 1:], lo, hi - 1, out=lab_c[:, :, 1:])
    lh = cv2.calcHist([lab_c], [0, 1, 2], m8, list(LAB_BINS), [0, 256, lo, hi, lo, hi]).astype(np.float32)
    lh[1:-1] = 0.25 * lh[:-2] + 0.5 * lh[1:-1] + 0.25 * lh[2:]     # soften the luminance bins (lighting drift)
    hs_sum, lh_sum = float(hs.sum()), float(lh.sum())
    if hs_sum <= 0 or lh_sum <= 0:
        return None
    px = lab[mask].astype(np.float32)
    med = np.median(px, axis=0)
    return {"hs": (hs / hs_sum).ravel(), "lab": (lh / lh_sum).ravel(), "color": med,
            "lum_std": float(px[:, 0].std()) / 255.0, "frac": float(mask.sum()) / n}


def bhattacharyya(p, q):
    """Bhattacharyya distance sqrt(1 - sum(sqrt(p q))) of two L1-normalised histograms, in [0, 1]."""
    bc = float(np.sum(np.sqrt(p * q)))
    return math.sqrt(max(0.0, 1.0 - min(1.0, bc)))


def extract_signature(frame, box, kps=None, H_i2c=None, foot_px=None, turf_lab=None):
    """Appearance + stature signature of one player detection, or None when the box is too small / off-frame.

    frame     BGR image the detection was made on
    box       (x1, y1, x2, y2)
    kps       optional 17 x 3 COCO keypoints (shoulder width)
    H_i2c     optional image -> court homography (perspective-corrected height)
    foot_px   optional ground contact point (defaults to the box bottom centre)
    turf_lab  optional LAB colour of the court turf to mask out"""
    if frame is None or box is None:
        return None
    x1, y1, x2, y2 = [float(v) for v in box[:4]]
    bw, bh = x2 - x1, y2 - y1
    if bw < 6 or bh < 14:
        return None
    torso = _zone_features(frame, box, TORSO_ZONE, turf_lab)
    if torso is None:
        return None
    legs = _zone_features(frame, box, LEGS_ZONE, turf_lab)
    sig = {"torso_hs": torso["hs"], "torso_lab": torso["lab"], "shirt_lab": torso["color"],
           "lum_contrast": torso["lum_std"],
           "legs_hs": None, "legs_lab": None, "shorts_lab": None, "contrast": None,
           "height_m": None, "shoulder_ratio": float(np.clip(bw / max(1.0, bh), 0.1, 1.2))}
    if legs is not None:
        sig["legs_hs"], sig["legs_lab"], sig["shorts_lab"] = legs["hs"], legs["lab"], legs["color"]
        sig["contrast"] = float((legs["color"][0] - torso["color"][0]) / 255.0)   # shorts vs shirt luminance
    if kps is not None:
        k = np.asarray(kps, np.float32)
        if k.shape[0] >= 7 and k[5, 2] > KCONF and k[6, 2] > KCONF:
            sig["shoulder_ratio"] = float(np.clip(abs(k[5, 0] - k[6, 0]) / max(1.0, bh), 0.02, 1.2))
    if H_i2c is not None:
        fx, fy = (0.5 * (x1 + x2), y2) if foot_px is None else (float(foot_px[0]), float(foot_px[1]))
        try:
            g = cv2.perspectiveTransform(np.array([[[fx, fy], [fx + 1.0, fy]]], np.float32),
                                         np.asarray(H_i2c, np.float64))[0]
            scale = float(np.linalg.norm(g[1] - g[0]))            # metres per pixel on the ground at the feet
            if np.isfinite(scale) and 1e-5 < scale < 1.0:
                sig["height_m"] = float(np.clip(bh * scale, 0.3, 4.0))
        except cv2.error:
            pass
    return sig


def appearance_distance(a, b):
    """Clothing distance of two signatures in [0, 1]: shirt + shorts histograms (Bhattacharyya), dominant shirt
    colour and the shorts-to-shirt contrast."""
    if a is None or b is None:
        return None
    d_t = 0.5 * bhattacharyya(a["torso_hs"], b["torso_hs"]) + 0.5 * bhattacharyya(a["torso_lab"], b["torso_lab"])
    dc = np.asarray(a["shirt_lab"], np.float32) - np.asarray(b["shirt_lab"], np.float32)
    d_c = min(1.0, math.sqrt(0.25 * dc[0] ** 2 + dc[1] ** 2 + dc[2] ** 2) / 60.0)
    if a["legs_hs"] is not None and b["legs_hs"] is not None:
        d_l = 0.5 * bhattacharyya(a["legs_hs"], b["legs_hs"]) + 0.5 * bhattacharyya(a["legs_lab"], b["legs_lab"])
        d_r = min(1.0, abs(a["contrast"] - b["contrast"]) / 0.8)
        return float(0.50 * d_t + 0.28 * d_l + 0.14 * d_c + 0.08 * d_r)
    return float(0.78 * d_t + 0.22 * d_c)


def stature_distance(a, b):
    """Body height / proportion distance in [0, 1] (None without a perspective-corrected height)."""
    if a is None or b is None or a.get("height_m") is None or b.get("height_m") is None:
        return None
    dh = min(1.0, abs(a["height_m"] - b["height_m"]) / 0.30)
    dr = min(1.0, abs(a["shoulder_ratio"] - b["shoulder_ratio"]) / 0.12)
    return float(0.75 * dh + 0.25 * dr)


_EMA_VECTORS = ("torso_hs", "torso_lab", "legs_hs", "legs_lab", "shirt_lab", "shorts_lab")
_EMA_SCALARS = ("lum_contrast", "contrast", "height_m", "shoulder_ratio")


class PlayerAppearanceReID:
    """EMA appearance bank per slot + the weights of the joint (kinematics + clothing + stature) cost."""
    EMA_ALPHA = 0.08                # locked bank: slow exponential moving average
    WARMUP_SAMPLES = 12             # the first samples average in faster (1 / n) so the bank locks quickly
    ISOLATION_M = 1.5               # the bank only learns while the player is this far from the teammate
    CROSS_M = 1.4                   # teammates closer than this (or boxes overlapping) = crossing / occlusion
    CROSS_IOU = 0.15
    W_NORMAL = (0.45, 0.45, 0.10)   # position, clothing, stature
    W_CROSS = (0.20, 0.75, 0.05)    # crossing / occlusion: clothing decides, Kalman momentum assists
    MIN_SEPARATION = 0.12           # banks closer than this are the same kit: clothing cannot tell them apart
    FULL_SEPARATION = 0.30

    def __init__(self, slots=(1, 2, 3, 4)):
        self.slots = tuple(slots)
        self.bank = {}
        self.samples = {}
        self.reset()

    def reset(self, slots=None):
        for sid in (self.slots if slots is None else slots):
            self.bank[sid] = None
            self.samples[sid] = 0

    extract = staticmethod(extract_signature)

    def has(self, sid):
        return self.bank.get(sid) is not None

    def appearance_cost(self, sid, sig):
        """Clothing distance of a detection to slot `sid`'s bank (None when either is unknown)."""
        return appearance_distance(self.bank.get(sid), sig)

    def stature_cost(self, sid, sig):
        return stature_distance(self.bank.get(sid), sig)

    def separation(self, sid_a, sid_b):
        """How different two slots look (None until both banks exist)."""
        return appearance_distance(self.bank.get(sid_a), self.bank.get(sid_b))

    def weights(self, crossing=False, separation=None):
        """(w_position, w_clothing, w_stature). Identical kits carry no identity information, so the clothing
        weight shrinks with the separation of the two teammates' banks and the kinematics take it over."""
        w_pos, w_app, w_h = self.W_CROSS if crossing else self.W_NORMAL
        if separation is not None and separation < self.FULL_SEPARATION:
            k = float(np.clip((separation - self.MIN_SEPARATION) / (self.FULL_SEPARATION - self.MIN_SEPARATION),
                              0.15, 1.0))
            w_pos, w_app = w_pos + w_app * (1.0 - k), w_app * k
        return w_pos, w_app, w_h

    def joint_cost(self, sid, sig, pos_cost, crossing=False, mate=None):
        """Joint assignment cost in [0, 1] of a detection for slot `sid`:
        position (Kalman-predicted court distance, already normalised) + clothing + stature, re-weighted for
        crossings. Terms without data (no bank yet, no signature) hand their weight to the position term."""
        sep = self.separation(sid, mate) if mate is not None else None
        w_pos, w_app, w_h = self.weights(crossing, sep)
        d_app = self.appearance_cost(sid, sig)
        d_h = self.stature_cost(sid, sig)
        if d_app is None:
            w_pos, w_app, d_app = w_pos + w_app, 0.0, 0.0
        if d_h is None:
            w_pos, w_h, d_h = w_pos + w_h, 0.0, 0.0
        return float(w_pos * pos_cost + w_app * d_app + w_h * d_h)

    def update(self, sid, sig, isolated=True, mate=None):
        """Blend an isolated, trusted observation into the slot's bank. Returns True when the bank changed.
        Never learns during a crossing, and never from a sample that looks more like the teammate."""
        if sig is None or not isolated:
            return False
        bank, n = self.bank.get(sid), self.samples.get(sid, 0)
        if bank is None:
            self.bank[sid] = {k: (None if v is None else (v.copy() if hasattr(v, "copy") else v))
                              for k, v in sig.items()}
            self.samples[sid] = 1
            return True
        if n >= 5:
            d_self = appearance_distance(bank, sig)
            d_mate = appearance_distance(self.bank.get(mate), sig) if mate is not None else None
            if d_self > 0.60 or (d_mate is not None and d_mate + 0.05 < d_self):
                return False
        a = max(self.EMA_ALPHA, 1.0 / (n + 1)) if n < self.WARMUP_SAMPLES else self.EMA_ALPHA
        for k in _EMA_VECTORS + _EMA_SCALARS:
            new = sig.get(k)
            if new is None:
                continue
            old = bank.get(k)
            bank[k] = (new.copy() if hasattr(new, "copy") else new) if old is None else (1.0 - a) * old + a * new
        self.samples[sid] = n + 1
        return True


def box_iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return float(inter / ua) if ua > 0 else 0.0
