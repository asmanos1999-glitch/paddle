# -*- coding: utf-8 -*-
"""Unit tests: ROI-optimised HUD rendering, the decoupled render loop and 1-hour endurance (flat memory).

    python -m unittest test_padeliq_hud_endurance -v
"""
import argparse
import gc
import threading
import time
import tracemalloc
import unittest
from collections import deque

import cv2
import numpy as np

import padeliq_ai_analyst as AN
import padeliq_enterprise_server  # noqa: F401  (import check: the web engine shares the renderer)
import padeliq_live_stream as E
import padeliq_score as SC

W, H_IMG = 1280, 720
CORNERS = np.array([[340, 150], [940, 150], [1240, 700], [40, 700]], np.float32)     # TL, TR, BR, BL
BOXES = {1: (455, 150, 505, 260), 2: (760, 160, 815, 275), 3: (250, 330, 360, 590), 4: (840, 300, 950, 560)}
T0 = 5000.0


class FakeBall:
    """The attributes the HUD / match logic read from PadelBallTracker."""

    def __init__(self):
        self.visible, self.coasting = True, False
        self.pos, self.court_pos, self.speed_kmh = (640.0, 400.0), (5.0, 12.0), 62.0
        self.vel = (600.0, 120.0)
        self.trail = deque(maxlen=14)
        self.hit_log = deque(maxlen=64)
        self.total_shots = 0
        for k in range(14):
            self.trail.append((500.0 + 10 * k, 300.0 + 6 * k + 0.4 * k * k, T0 + 0.5 + k * 0.016))


def make_scene(frame_value=None):
    """Court frame + 4 tracked players + ball + a running score."""
    rng = np.random.default_rng(5)
    frame = rng.integers(40, 200, (H_IMG, W, 3), dtype=np.uint8) if frame_value is None else \
        np.full((H_IMG, W, 3), frame_value, np.uint8)
    Hm = E.compute_homography(CORNERS)
    mgr = E.LiveSlotManager(Hm)
    for k in range(10):
        for sid, b in BOXES.items():
            bb = (b[0] + k, b[1], b[2] + k, b[3])
            foot = ((bb[0] + bb[2]) / 2.0, bb[3])
            mgr.players[sid].update(bb, foot, mgr.pixel_to_meters(foot), T0 + k * 0.05, meas_sigma=(0.1, 0.1))
    score = SC.PadelScoreEngine()
    for team in "ABA":
        score.point(team, now=T0 - 30)
    score.rally_active, score.rally_shots, score.rally_started, score.cooldown_until = True, 8, T0, 0.0
    return frame, Hm, mgr, FakeBall(), score


def render(frame, Hm, mgr, ball, score, now=T0 + 0.6, **kw):
    kw.setdefault("locked", True)
    return E.render_live_hud(frame, mgr, CORNERS, 24.0, H=Hm, ball=ball, now=now, score=score, **kw)


class RoiHudRenderingTest(unittest.TestCase):
    def setUp(self):
        self.frame, self.H, self.mgr, self.ball, self.score = make_scene()

    def test_hud_only_touches_its_own_regions(self):
        clean = self.frame.copy()
        out = clean.copy()
        rects = render(out, self.H, self.mgr, self.ball, self.score)
        changed = np.any(out != clean, axis=2)
        self.assertGreater(changed.mean(), 0.01)                     # the HUD was drawn ...
        self.assertLess(changed.mean(), 0.30)                        # ... on a fraction of the frame
        for name in ("scorebug", "radar", "stats", "pill", "chip"):
            x1, y1, x2, y2 = rects[name]
            self.assertTrue(changed[y1:y2, x1:x2].any(), name)
        # open floor between the widgets and the players is never read back, blended or rewritten
        for x1, y1, x2, y2 in ((420, 600, 800, 700), (20, 120, 300, 280), (1000, 320, 1260, 560)):
            self.assertFalse(changed[y1:y2, x1:x2].any(), (x1, y1, x2, y2))

    def test_warm_render_allocates_no_frame_sized_buffer(self):
        buf = self.frame.copy()
        for i in range(3):                                           # warm the widget caches / scratch buffers
            np.copyto(buf, self.frame)
            render(buf, self.H, self.mgr, self.ball, self.score, now=T0 + 0.6 + i * 0.001)
        gc.collect()
        tracemalloc.start()
        try:
            base = tracemalloc.get_traced_memory()[0]
            tracemalloc.reset_peak()
            np.copyto(buf, self.frame)
            render(buf, self.H, self.mgr, self.ball, self.score, now=T0 + 0.61)
            peak = tracemalloc.get_traced_memory()[1] - base
        finally:
            tracemalloc.stop()
        # one 1280x720 BGR copy is 2.7 MB; the whole warm HUD pass stays under 64 KB of transient memory
        self.assertLess(peak, 64 * 1024, f"render allocated {peak / 1024:.0f} KiB")

    def test_scratch_buffers_are_reused_not_regrown(self):
        buf = self.frame.copy()
        for i in range(40):
            np.copyto(buf, self.frame)
            render(buf, self.H, self.mgr, self.ball, self.score, now=T0 + 0.6 + i * 0.002)
        size = E.scratch_bytes()
        self.assertGreater(size, 0)
        for i in range(300):
            np.copyto(buf, self.frame)
            render(buf, self.H, self.mgr, self.ball, self.score, now=T0 + 0.7 + i * 0.002)
        self.assertEqual(E.scratch_bytes(), size)
        self.assertLess(size, self.frame.nbytes)                     # all scratch together < one frame

    def test_scratch_view_semantics(self):
        a = E.scratch("t_unit", 10, 20, 3)
        self.assertEqual(a.shape, (10, 20, 3))
        self.assertEqual(a.dtype, np.uint8)
        b = E.scratch("t_unit", 8, 12, 3)
        self.assertTrue(np.shares_memory(a, b))                      # same buffer, smaller view
        c = E.scratch("t_unit", 100, 200, 3)                         # grows once, then stays
        d = E.scratch("t_unit", 90, 190, 3)
        self.assertTrue(np.shares_memory(c, d))

    def test_widget_compositing_matches_the_float_reference(self):
        def paint(c):
            c.panel(0, 0, 199, 59, r=10, bg=(22, 18, 16), alpha=0.72)
            c.seal()
            cv2.putText(c.img, "30 : 15", (20, 40), E.FONT, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
        E._HUD_WIDGET.pop("t_ref", None)
        pre, inv = E.hud_widget("t_ref", 1, (200, 60), paint)
        self.assertEqual(pre.dtype, np.uint8)
        frame = self.frame.copy()
        ref = frame[100:160, 300:500].astype(np.float32) * (inv.astype(np.float32) / 255.0) + pre.astype(np.float32)
        E.composite_widget(frame, 300, 100, (pre, inv))
        diff = np.abs(frame[100:160, 300:500].astype(np.float32) - ref)
        self.assertLessEqual(float(diff.max()), 1.5)
        untouched = frame.copy()
        untouched[100:160, 300:500] = self.frame[100:160, 300:500]
        self.assertTrue(np.array_equal(untouched, self.frame))       # nothing outside the widget ROI moved

    def test_widget_is_clipped_at_the_frame_edges(self):
        pre = np.full((40, 80, 3), 200, np.uint8)
        inv = np.zeros((40, 80, 3), np.uint8)
        frame = np.zeros((100, 100, 3), np.uint8)
        E.composite_widget(frame, 60, 80, (pre, inv))                # hangs over the right and bottom edge
        E.composite_widget(frame, -30, -10, (pre, inv))              # hangs over the left and top edge
        E.composite_widget(frame, 500, 500, (pre, inv))              # completely outside: no-op, no error
        self.assertTrue((frame[80:, 60:] == 200).all())
        self.assertTrue((frame[:30, :50] == 200).all())
        self.assertEqual(int(frame[50, 55].sum()), 0)

    def test_blend_roi_equals_a_full_frame_blend_at_a_fraction_of_the_cost(self):
        rect = (200, 150, 520, 330)

        def draw(layer, ox, oy):
            cv2.rectangle(layer, (rect[0] - ox, rect[1] - oy), (rect[2] - ox, rect[3] - oy), (255, 255, 0), -1)
        roi_out = self.frame.copy()
        E.blend_roi(roi_out, rect, 0.4, draw)
        full = self.frame.copy()
        overlay = full.copy()
        cv2.rectangle(overlay, rect[:2], rect[2:], (255, 255, 0), -1)
        cv2.addWeighted(overlay, 0.4, full, 0.6, 0, dst=full)
        x1, y1, x2, y2 = rect
        self.assertLessEqual(int(np.abs(roi_out[y1:y2, x1:x2].astype(int) - full[y1:y2, x1:x2].astype(int)).max()), 1)
        mask = np.ones(self.frame.shape[:2], bool)
        mask[y1:y2, x1:x2] = False
        self.assertTrue(np.array_equal(roi_out[mask], self.frame[mask]))

        def timed(fn, n=60):
            best = float("inf")
            for _ in range(5):
                t0 = time.perf_counter()
                for _ in range(n):
                    fn()
                best = min(best, (time.perf_counter() - t0) / n)
            return best
        buf = self.frame.copy()

        def roi_way():
            E.blend_roi(buf, rect, 0.4, draw)

        def full_way():
            ov = buf.copy()
            cv2.rectangle(ov, rect[:2], rect[2:], (255, 255, 0), -1)
            cv2.addWeighted(ov, 0.4, buf, 0.6, 0, dst=buf)
        t_roi, t_full = timed(roi_way), timed(full_way)
        self.assertLess(t_roi, 0.30 * t_full, f"ROI blend {t_roi * 1e3:.3f} ms vs full-frame {t_full * 1e3:.3f} ms")

    def test_ring_sprite_cache_is_bounded(self):
        E._RING_CACHE.clear()
        frame = self.frame.copy()
        for i in range(400):
            E._draw_ground_ring(frame, (640, 400), (20 + i % 130, 6 + i % 40), (28, 159, 255), 1.0)
        self.assertLessEqual(len(E._RING_CACHE), E.RING_CACHE_MAX)

    def test_full_hud_pass_stays_well_inside_a_60fps_frame(self):
        buf = self.frame.copy()
        times = []
        for i in range(80):
            np.copyto(buf, self.frame)
            t0 = time.perf_counter()
            render(buf, self.H, self.mgr, self.ball, self.score, now=T0 + 0.6 + i * 0.001)
            times.append(time.perf_counter() - t0)
        self.assertLess(float(np.median(times[10:])) * 1000.0, 8.0)  # 16.7 ms budget per 60 fps frame


class BroadcastPillsTest(unittest.TestCase):
    def setUp(self):
        self.frame, self.H, self.mgr, self.ball, self.score = make_scene(frame_value=90)

    def test_reconnect_pill_is_tiny_and_keeps_the_hud_alive(self):
        out = self.frame.copy()
        rects = render(out, self.H, self.mgr, self.ball, self.score, reconnecting=True, held=True)
        x1, y1, x2, y2 = rects["reconnect"]
        self.assertLess(x2 - x1, 0.25 * W)
        self.assertLessEqual(y2 - y1, 26)
        self.assertGreater(y1, 0.9 * H_IMG)                           # bottom edge ...
        self.assertLess(abs((x1 + x2) / 2 - W / 2), 4)               # ... centred
        changed = np.any(out != self.frame, axis=2)
        for name in ("scorebug", "radar", "stats"):                  # scorebug, radar and stats are still drawn
            a, b, c, d = rects[name]
            self.assertTrue(changed[b:d, a:c].any(), name)
        self.assertEqual(E.RECONNECT_TEXT, "RECONNECTING CAMERA...")

    def test_analyst_ticker_sits_between_stats_card_and_status_chip(self):
        out = self.frame.copy()
        text = "What a rally! 14 shots in 21 s and Team A outlast them."
        rects = render(out, self.H, self.mgr, self.ball, self.score, ticker=(text, "OPENAI"))
        x1, y1, x2, y2 = rects["ticker"]
        self.assertGreaterEqual(x1, rects["stats"][2])
        self.assertLessEqual(x2, rects["chip"][0])
        self.assertLessEqual(y2 - y1, 30)
        self.assertGreater(y1, 0.9 * H_IMG)
        self.assertTrue(np.any(out[y1:y2, x1:x2] != self.frame[y1:y2, x1:x2]))

    def test_ticker_yields_to_the_reconnect_pill_and_to_calibration(self):
        out = self.frame.copy()
        rects = render(out, self.H, self.mgr, self.ball, self.score, ticker=("Point Team A.", "LOCAL"),
                       reconnecting=True, held=True)
        self.assertNotIn("ticker", rects)
        self.assertIn("reconnect", rects)

    def test_very_long_insight_is_fitted_not_overflowing(self):
        out = self.frame.copy()
        rects = render(out, self.H, self.mgr, self.ball, self.score, ticker=("W" * 200, "LOCAL"))
        x1, _, x2, _ = rects["ticker"]
        self.assertGreaterEqual(x1, rects["stats"][2])
        self.assertLessEqual(x2, rects["chip"][0])


class PlayerCardLayoutTest(unittest.TestCase):
    """Far pair cards above the box, near pair cards in the near court only."""

    def scene(self, boxes=None, value=90):
        frame = np.full((H_IMG, W, 3), value, np.uint8)
        Hm = E.compute_homography(CORNERS)
        mgr = E.LiveSlotManager(Hm)
        for k in range(6):
            for sid, b in (boxes or BOXES).items():
                foot = ((b[0] + b[2]) / 2.0, b[3])
                mgr.players[sid].update(b, foot, mgr.pixel_to_meters(foot), T0 + k * 0.05, meas_sigma=(0.1, 0.1))
        return frame, Hm, mgr

    def layout(self, boxes=None, mode="full"):
        frame, Hm, mgr = self.scene(boxes)
        rects = E.render_live_hud(frame, mgr, CORNERS, 20.0, H=Hm, now=T0 + 0.3, frame_ts=T0 + 0.25,
                                  score=SC.PadelScoreEngine(), hud_mode=mode, locked=True)
        cam = E.CG.court_camera(Hm, frame.shape)
        net_row = cam.net_floor_y(W / 2) if cam is not None else H_IMG // 2
        return rects, net_row, mgr

    def assert_cards_ok(self, rects, net_row, boxes):
        tags = rects["tags"]
        for sid in (3, 4):
            x1, y1, x2, y2 = tags[sid]
            self.assertGreaterEqual(y1, H_IMG // 2, f"P{sid} card above mid-frame")
            self.assertGreaterEqual(y1, int(net_row), f"P{sid} card above the net line")
            self.assertLessEqual(y2, H_IMG - 40, f"P{sid} card in the bottom status row")
            self.assertTrue(x1 >= 0 and x2 <= W)
            for far in (1, 2):                                   # never on a far player or a far card
                self.assertFalse(E._rects_overlap(tags[sid], tuple(boxes[far])))
                self.assertFalse(E._rects_overlap(tags[sid], tags[far]))
        for sid in (1, 2):
            self.assertLessEqual(tags[sid][3], boxes[sid][1], f"P{sid} card must sit above its box")
        ids = sorted(tags)
        for i, a in enumerate(ids):
            for b in ids[i + 1:]:
                self.assertFalse(E._rects_overlap(tags[a], tags[b]), (a, b))

    def test_default_scene(self):
        rects, net_row, _ = self.layout()
        self.assert_cards_ok(rects, net_row, BOXES)
        self.assertFalse(E._rects_overlap(rects["tags"][3], rects["stats"]))    # clear of the MATCH STATS card
        self.assertFalse(E._rects_overlap(rects["tags"][4], rects["stats"]))

    def test_tall_near_players_whose_heads_reach_the_far_court(self):
        # near players close to the camera: their boxes start ABOVE the far players' heads
        boxes = {1: (500, 200, 545, 290), 2: (700, 205, 748, 300), 3: (300, 150, 480, 640), 4: (780, 160, 970, 660)}
        rects, net_row, _ = self.layout(boxes)
        self.assert_cards_ok(rects, net_row, boxes)
        for sid in (3, 4):                                       # the old spot (above the head) is far-court territory
            self.assertGreater(rects["tags"][sid][1], boxes[sid][1] + 150)

    def test_near_card_goes_under_the_foot_ring_when_there_is_room(self):
        boxes = {**BOXES, **{4: (840, 300, 950, 540)}}
        rects, _, _ = self.layout(boxes, mode="compact")
        cx, cy, rx, ry = rects["rings"][4]
        x1, y1, x2, y2 = rects["tags"][4]
        self.assertGreaterEqual(y1, cy + ry + 14)                # ring bottom + 14 px
        self.assertLess(y1, cy + ry + 30)
        self.assertLess(abs((x1 + x2) / 2 - cx), 3)              # centred under the ring

    def test_near_player_at_the_bottom_edge_gets_the_card_beside_the_body(self):
        boxes = {**BOXES, **{3: (150, 380, 330, 719), 4: (900, 360, 1090, 719)}}
        rects, net_row, _ = self.layout(boxes)
        self.assert_cards_ok(rects, net_row, boxes)
        for sid in (3, 4):
            x1, y1, x2, y2 = rects["tags"][sid]
            bx1, _, bx2, _ = boxes[sid]
            self.assertTrue(x2 <= bx1 or x1 >= bx2, f"P{sid} card should sit beside the body")
        self.assertGreaterEqual(rects["tags"][4][0], boxes[4][2])  # right-hand player: outer side = right

    def test_two_far_players_side_by_side_do_not_stack_cards_on_each_other(self):
        boxes = {**BOXES, **{1: (560, 190, 600, 290), 2: (610, 192, 650, 295)}}
        rects, net_row, _ = self.layout(boxes)
        self.assertFalse(E._rects_overlap(rects["tags"][1], rects["tags"][2]))
        for sid in (1, 2):
            self.assertLessEqual(rects["tags"][sid][3], boxes[sid][1])

    def test_status_chip_shows_display_rate_and_ai_rate(self):
        frame, Hm, mgr = self.scene()
        E._HUD_SLOW.pop("status_chip", None)
        E.render_live_hud(frame, mgr, CORNERS, 19.0, H=Hm, now=T0 + 0.3, score=SC.PadelScoreEngine(), locked=True,
                          display_fps=59.6)
        self.assertEqual(E._HUD_SLOW["status_chip"][1][0], "60 FPS | AI 19   LOCKED")
        E._HUD_SLOW.pop("status_chip", None)
        E.render_live_hud(frame, mgr, CORNERS, 19.0, H=Hm, now=T0 + 0.3, score=SC.PadelScoreEngine())
        self.assertEqual(E._HUD_SLOW["status_chip"][1][0], "19 FPS")              # legacy callers: unchanged


class _FakeTapeCam:
    """Net tape whose lower edge is at row 360, net floor line at row 440."""
    tape_found = True

    def tape_bottom_y(self, x):
        return 360.0

    def net_floor_y(self, x):
        return 440.0

    def net_tape_y(self, x):
        return 356.0


class FarRingBelowTapeTest(unittest.TestCase):
    def test_ring_is_pushed_onto_the_turf_below_the_tape(self):
        cam, s, ry = _FakeTapeCam(), 1.0, 5
        low = 360.0 + ry + 2 + E.FAR_RING_TAPE_GAP                 # tape edge + ring half height + outline + gap
        self.assertAlmostEqual(E.far_ring_floor_y(cam, (600, 352), ry, s), low)     # foot estimate ON the tape
        self.assertAlmostEqual(E.far_ring_floor_y(cam, (600, 340), ry, s), low)     # ... or above it
        self.assertAlmostEqual(E.far_ring_floor_y(cam, (600, 362), ry, s), low)     # ... or touching it from below
        self.assertEqual(E.far_ring_floor_y(cam, (600, 400), ry, s), 400.0)         # already on the turf: untouched
        self.assertEqual(E.far_ring_floor_y(cam, (600, 445), ry, s), 445.0)         # in front of the net: not a far ring
        self.assertEqual(E.far_ring_floor_y(None, (600, 352), ry, s), 352.0)        # no camera model: untouched
        self.assertEqual(E.far_ring_floor_y(cam, (600, 352), 200, s), 439.0)        # never past the net's floor line

    def test_rendered_far_rings_clear_the_tape(self):
        saved = E.CG.court_camera
        E.CG.court_camera = lambda H, shape: _FakeTapeCam()
        try:
            frame = np.full((H_IMG, W, 3), 90, np.uint8)
            Hm = E.compute_homography(CORNERS)
            mgr = E.LiveSlotManager(Hm)
            boxes = {1: (455, 270, 505, 356), 2: (760, 268, 815, 361), 3: (250, 380, 360, 600), 4: (840, 370, 950, 590)}
            for k in range(6):
                for sid, b in boxes.items():
                    foot = ((b[0] + b[2]) / 2.0, b[3])             # far feet estimated right on the tape
                    mgr.players[sid].update(b, foot, mgr.pixel_to_meters(foot), T0 + k * 0.05, meas_sigma=(0.1, 0.1))
            rects = E.render_live_hud(frame, mgr, CORNERS, 20.0, H=Hm, now=T0 + 0.3, frame_ts=T0 + 0.25,
                                      score=SC.PadelScoreEngine(), locked=True)
            for sid in (1, 2):
                cx, cy, rx, ry = rects["rings"][sid]
                self.assertGreaterEqual(cy - ry - 2, 360, f"P{sid} ring touches the tape")
                self.assertLess(cy, 440)
            for sid in (3, 4):                                    # near rings stay exactly under the feet
                self.assertEqual(rects["rings"][sid][1], boxes[sid][3])
        finally:
            E.CG.court_camera = saved


class InterpolatedGraphicsTest(unittest.TestCase):
    """Rings, brackets and the comet are predicted to the capture time of the frame being drawn."""

    def setUp(self):
        self.frame, self.H, self.mgr, self.ball, self.score = make_scene(frame_value=90)

    def test_player_graphics_follow_the_frame_timestamp(self):
        p = self.mgr.players[3]
        p.bbox_vel = np.array([400.0, 0.0, 400.0, 0.0], np.float32)      # running right at 400 px/s
        seen = []
        orig = E.LivePlayerState.display_bbox

        def spy(self_, t):
            seen.append(t)
            return orig(self_, t)
        E.LivePlayerState.display_bbox = spy
        try:
            frame_ts = p.last_seen_time + 0.05
            render(self.frame.copy(), self.H, self.mgr, None, self.score, now=p.last_seen_time + 0.12,
                   frame_ts=frame_ts, hud_mode="compact")
        finally:
            E.LivePlayerState.display_bbox = orig
        self.assertTrue(seen and all(abs(t - frame_ts) < 1e-9 for t in seen))
        # 50 ms after the last AI tick the box has moved 20 px with the player - on every camera frame
        self.assertAlmostEqual(float(p.display_bbox(frame_ts)[0] - p.bbox[0]), 20.0, places=3)
        self.assertAlmostEqual(float(p.display_bbox(frame_ts + 1 / 60.0)[0] - p.display_bbox(frame_ts)[0]),
                               400.0 / 60.0, places=3)

    def test_same_frame_timestamp_gives_identical_geometry(self):
        a, b = self.frame.copy(), self.frame.copy()
        t = self.mgr.players[1].last_seen_time + 0.03
        E.draw_player_graphics(a, self.mgr, t + 0.02, 1.0, frame_ts=t)
        E.draw_player_graphics(b, self.mgr, t + 0.02, 1.0, frame_ts=t)
        self.assertTrue(np.array_equal(a, b))

    def test_comet_head_is_carried_to_the_displayed_frame(self):
        t_head = self.ball.trail[-1][2]
        hx = self.ball.trail[-1][0]
        base, lead = self.frame.copy(), self.frame.copy()
        E.draw_ball_comet(base, self.ball, T0 + 1, 1.0, frame_ts=None)
        E.draw_ball_comet(lead, self.ball, T0 + 1, 1.0, frame_ts=t_head + 1 / 60.0)      # one 60 fps frame ahead

        def right_edge(img):
            return int(np.flatnonzero(np.any(img != self.frame, axis=(0, 2))).max())
        self.assertGreater(right_edge(lead), right_edge(base) + 5)          # 600 px/s * 16.7 ms = 10 px further
        stale = self.frame.copy()
        E.draw_ball_comet(stale, self.ball, T0 + 1, 1.0, frame_ts=t_head + 0.5)   # too old to extrapolate
        self.assertTrue(np.array_equal(stale, base))
        self.assertLess(hx, right_edge(base) + 1)


def make_session():
    args = argparse.Namespace(hud_min_height=720, no_analyst=True)
    spec = E.SourceSpec("unit-test", "file", "UNIT TEST")
    session = E.LiveSession(spec, args)
    session.canvas_shape = (H_IMG, W)
    session.H = E.compute_homography(CORNERS)
    session.slot_mgr.set_homography(session.H)
    return session


class SlowDetector:
    """Stands in for YOLO: 150 ms per inference."""

    def __init__(self):
        self.calls = 0
        self.last_balls = np.zeros((0, 4), np.float32)
        self.last_keypoints = []
        self.full_frame_next = False

    def __call__(self, canvas):
        self.calls += 1
        time.sleep(0.15)
        return np.array([BOXES[1], BOXES[2], BOXES[3], BOXES[4]], np.float32)


class TrackerLockDecouplingTest(unittest.TestCase):
    """The heavy half of a tracker update runs outside the session lock; only a short commit is serialised."""

    def test_prepare_changes_nothing_commit_applies(self):
        frame, Hm, mgr, _, _ = make_scene()
        boxes = np.array([BOXES[s] for s in (1, 2, 3, 4)], np.float32) + 3.0
        before = {sid: (p.last_seen_time, p.bbox.copy()) for sid, p in mgr.players.items()}
        samples = dict(mgr.reid.samples)
        prep = mgr.prepare_detections(boxes, now=T0 + 1.0, frame_shape=frame.shape, frame=frame)
        self.assertEqual(len(prep["cands"]), 4)
        self.assertTrue(all(c["sig"] is not None for c in prep["cands"]))
        for sid, p in mgr.players.items():                       # nothing moved yet
            self.assertEqual(p.last_seen_time, before[sid][0])
            self.assertTrue(np.array_equal(p.bbox, before[sid][1]))
        self.assertEqual(dict(mgr.reid.samples), samples)
        self.assertTrue(mgr.commit_detections(prep))
        self.assertTrue(all(p.last_seen_time == T0 + 1.0 for p in mgr.players.values()))

    def test_package_for_an_old_calibration_is_dropped(self):
        frame, Hm, mgr, _, _ = make_scene()
        boxes = np.array([BOXES[s] for s in (1, 2, 3, 4)], np.float32)
        prep = mgr.prepare_detections(boxes, now=T0 + 1.0, frame_shape=frame.shape, frame=frame)
        mgr.set_homography(E.compute_homography(CORNERS + 4.0))  # re-calibrated in the meantime
        seen = [p.last_seen_time for p in mgr.players.values()]
        self.assertFalse(mgr.commit_detections(prep))
        self.assertEqual([p.last_seen_time for p in mgr.players.values()], seen)

    def test_update_detections_is_prepare_plus_commit(self):
        frame, Hm, a, _, _ = make_scene()
        _, _, b, _, _ = make_scene()
        boxes = np.array([BOXES[s] for s in (1, 2, 3, 4)], np.float32) + 2.0
        a.update_detections(boxes, now=T0 + 1.0, frame_shape=frame.shape, frame=frame)
        b.commit_detections(b.prepare_detections(boxes, now=T0 + 1.0, frame_shape=frame.shape, frame=frame))
        for sid in (1, 2, 3, 4):
            self.assertTrue(np.allclose(a.players[sid].bbox, b.players[sid].bbox))
            self.assertTrue(np.allclose(a.players[sid].smoothed_pos_m, b.players[sid].smoothed_pos_m))
        self.assertTrue(a.update_detections(None, now=T0 + 2.0))                  # empty input: still fine

    def test_display_loop_gets_the_lock_while_the_ai_prepares(self):
        session = make_session()
        release = threading.Event()
        orig = session.slot_mgr.prepare_detections

        def slow_prepare(*a, **k):                               # 0.3 s of filtering / Re-ID signatures
            release.wait(0.3)
            return orig(*a, **k)
        session.slot_mgr.prepare_detections = slow_prepare

        class Det(SlowDetector):
            def __call__(self, canvas):
                self.calls += 1
                return np.array([BOXES[1], BOXES[2], BOXES[3], BOXES[4]], np.float32)
        ai = E.AsyncAIWorker(Det(), session)
        try:
            ai.submit(np.full((H_IMG, W, 3), 90, np.uint8), time.time())
            time.sleep(0.05)                                     # the AI thread is now inside prepare
            waits = []
            for _ in range(20):                                  # 20 "display ticks" during the prepare
                t0 = time.perf_counter()
                with session.lock:
                    waits.append((time.perf_counter() - t0) * 1000.0)
                time.sleep(0.005)
            release.set()
            deadline = time.time() + 2.0
            while ai.inferred == 0 and time.time() < deadline:
                time.sleep(0.01)
        finally:
            ai.stop()
        self.assertLess(max(waits), 5.0)                         # never blocked behind the tracker update
        self.assertEqual(ai.inferred, 1)
        self.assertLess(max(ai.lock_ms), 50.0)                   # the commit itself is short


class DecoupledRenderLoopTest(unittest.TestCase):
    def test_slow_inference_never_blocks_the_render_loop(self):
        session = make_session()
        det = SlowDetector()
        ai = E.AsyncAIWorker(det, session)
        frame, Hm, mgr, ball, score = make_scene()
        buf = frame.copy()
        submit_ms, tick_ms = [], []
        try:
            t_start = time.perf_counter()
            for i in range(120):                                     # 120 frames of a 60 fps camera
                t0 = time.perf_counter()
                ai.submit(frame, time.time())
                submit_ms.append((time.perf_counter() - t0) * 1000.0)
                with session.lock:
                    np.copyto(buf, frame)
                    render(buf, session.H, session.slot_mgr, ball, score, now=time.time())
                tick_ms.append((time.perf_counter() - t0) * 1000.0)
                time.sleep(max(0.0, (i + 1) / 60.0 - (time.perf_counter() - t_start)))
            elapsed = time.perf_counter() - t_start
        finally:
            ai.stop()
        self.assertLess(max(submit_ms), 5.0)                         # handing a frame to the AI is instant
        self.assertLess(float(np.median(tick_ms)), 12.0)             # every tick fits a 60 fps frame
        self.assertGreater(120 / elapsed, 50.0)                      # the loop really ran at camera rate ...
        self.assertLess(det.calls, 20)                               # ... while the AI managed ~6.7 inferences / s
        self.assertGreaterEqual(det.calls, 5)
        self.assertGreater(ai.inferred, 3)

    def test_newest_frame_wins_stale_frames_are_dropped(self):
        session = make_session()
        seen = []

        class Det(SlowDetector):
            def __call__(self, canvas):
                seen.append(int(canvas[0, 0, 0]))
                time.sleep(0.05)
                return np.zeros((0, 4), np.float32)
        ai = E.AsyncAIWorker(Det(), session)
        try:
            for i in range(30):
                ai.submit(np.full((H_IMG, W, 3), i, np.uint8), time.time())
                time.sleep(0.004)
            time.sleep(0.2)
        finally:
            ai.stop()
        self.assertLess(len(seen), 10)                               # 30 submitted, only a few inferred
        self.assertEqual(seen[-1], 29)                               # the newest one always is
        self.assertEqual(seen, sorted(seen))


class BackgroundRecorderTest(unittest.TestCase):
    def test_recording_never_blocks_the_loop_and_runs_in_real_time(self):
        import os
        import tempfile
        log, E.log = E.log, (lambda *a, **k: None)
        try:
            with tempfile.TemporaryDirectory() as d:
                rec = E.LiveRecorder(out_dir=d)
                frame = np.random.default_rng(1).integers(0, 255, (H_IMG, W, 3), dtype=np.uint8)
                if not rec.start((W, H_IMG), 60.0):
                    self.skipTest("no MP4 encoder on this machine")
                self.assertEqual(rec.fps, 30.0)
                worst, t_end, calls = 0.0, time.perf_counter() + 1.5, 0
                while time.perf_counter() < t_end:                # the display loop offers ~120 frames / s
                    t0 = time.perf_counter()
                    rec.write(frame)
                    worst = max(worst, time.perf_counter() - t0)
                    calls += 1
                    time.sleep(1 / 120.0)
                path = rec.stop()
                self.assertFalse(rec.active)
                self.assertLess(worst * 1000.0, 8.0)                 # a queued copy, never an encode
                self.assertGreater(calls, 100)
                total = rec.frames + rec.dropped
                self.assertTrue(35 <= total <= 55, total)            # 1.5 s at the container's 30 fps, not 120
                cap = cv2.VideoCapture(path)
                n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                ok = cap.read()[0]
                cap.release()
                self.assertTrue(ok)
                self.assertEqual(n, rec.frames)
                self.assertIsNone(rec.stop())                        # stopping twice is harmless
                self.assertTrue(os.path.getsize(path) > 0)
        finally:
            E.log = log


class EnduranceMemoryTest(unittest.TestCase):
    """A 1-hour broadcast is ~200 000 rendered frames: nothing may grow with the frame count."""

    def test_every_history_buffer_is_a_fixed_size_deque(self):
        p = E.LivePlayerState(1, (2.5, 4.5))
        ball = E.PadelBallTracker()
        for owner in (p, ball):
            for name, value in vars(owner).items():
                if isinstance(value, deque):
                    self.assertIsNotNone(value.maxlen, f"{type(owner).__name__}.{name} is an unbounded deque")
                if isinstance(value, list) and name not in ("suppress",):
                    self.assertLessEqual(len(value), 4, f"{type(owner).__name__}.{name} is a growing list")
        self.assertIsNotNone(SC.PadelScoreEngine().history.maxlen)
        session = make_session()
        self.assertIsNotNone(session.calib_frames.maxlen)
        self.assertIsNotNone(padeliq_enterprise_server.RateMeter().ts.maxlen)

    def test_score_engine_memory_is_bounded_over_a_marathon(self):
        e = SC.PadelScoreEngine()
        for i in range(4000):                                        # hundreds of games, dozens of sets
            e.point("A" if (i // 5) % 3 else "B", now=1000.0 + i)
        self.assertLessEqual(len(e.history), SC.UNDO_DEPTH)
        self.assertLessEqual(len(e.set_history), SC.SET_HISTORY_MAX)
        self.assertTrue(e.undo())

    def test_ball_suppress_list_and_hit_log_stay_small(self):
        ball = E.PadelBallTracker()
        for i in range(500):
            ball.suppress = [z for z in ball.suppress if z[2] > i][-30:] + [(1.0, 2.0, i + 10.0)]
            ball._register_shot(float(i), 10.0, 20.0)
        self.assertLessEqual(len(ball.suppress), 31)
        self.assertLessEqual(len(ball.hit_log), 64)

    def test_long_run_keeps_memory_flat(self):
        frame, Hm, mgr, ball, score = make_scene()
        an = AN.BroadcastAnalyst(api_key="", env_path="no-such.env", start=False,
                                 context_fn=lambda: {"teams": mgr.team_stats()})
        score.listeners.append(an.on_point)
        rng = np.random.default_rng(11)
        buf = frame.copy()
        boxes0 = np.array([BOXES[s] for s in (1, 2, 3, 4)], np.float32)

        def tick(i):
            now = T0 + 1.0 + i / 60.0
            if i % 3 == 0:                                           # AI tick at 20 Hz: jittered, drifting players
                drift = 30.0 * np.sin(i / 90.0)
                boxes = boxes0 + rng.normal(0, 1.5, boxes0.shape).astype(np.float32)
                boxes[:, [0, 2]] += drift
                mgr.update_detections(boxes, now=now, frame_shape=frame.shape, frame=frame)
            ball.trail.append((400.0 + (i * 7) % 500, 300.0 + (i * 3) % 200, now))
            ball.pos = ball.trail[-1][:2]
            if i % 45 == 0:                                          # a shot every 0.75 s
                ball.total_shots += 1
                ball.hit_log.append({"seq": ball.total_shots, "ts": now, "x": ball.pos[0], "y": ball.pos[1],
                                     "court_y": 5.0 if (i // 45) % 2 else 15.0})
            ball.court_pos = (5.0, 5.0 if (i // 45) % 2 else 15.0)
            E.update_match(mgr, ball, score, now=now)
            if i % 400 == 399:                                       # a point every ~7 s -> analyst + scorebug churn
                score.point("A" if (i // 400) % 2 else "B", now=now)
                while not an.queue.empty():
                    an.process(an.queue.get_nowait())
            np.copyto(buf, frame)
            render(buf, Hm, mgr, ball, score, now=now, frame_ts=now, ticker=an.ticker(now),
                   reconnecting=(i % 1500) > 1480, held=True)

        for i in range(900):                                         # warm-up: caches, sprites, scratch buffers
            tick(i)
        gc.collect()
        tracemalloc.start()
        try:
            for i in range(900, 1200):
                tick(i)
            gc.collect()
            before = tracemalloc.get_traced_memory()[0]
            for i in range(1200, 4200):                              # 3 000 more frames (50 s of 60 fps video)
                tick(i)
            gc.collect()
            after = tracemalloc.get_traced_memory()[0]
        finally:
            tracemalloc.stop()
        growth_kb = (after - before) / 1024.0
        self.assertLess(growth_kb, 256.0, f"memory grew {growth_kb:.0f} KiB over 3000 frames")
        self.assertLessEqual(len(E._HUD_WIDGET), 40)
        self.assertLessEqual(len(E._RING_CACHE), E.RING_CACHE_MAX)
        self.assertLessEqual(len(E._HUD_SLOW), 40)
        self.assertLessEqual(len(score.history), SC.UNDO_DEPTH)
        self.assertLess(E.scratch_bytes(), frame.nbytes)
        for p in mgr.players.values():
            self.assertLessEqual(len(p.visited_grid_cells), 100)
            self.assertLessEqual(len(p.meter_trail), 40)
        self.assertGreater(an.stats["fallbacks"], 3)                 # the analyst produced insights all along


class CameraOutageBridgeTest(unittest.TestCase):
    """A camera glitch never costs the score, the calibration or the player statistics."""

    def test_outage_keeps_everything_and_awards_no_phantom_point(self):
        session = make_session()
        score, mgr = session.score, session.slot_mgr
        score.point("A", now=T0 - 60)
        score.point("B", now=T0 - 50)
        mgr.players[3].hits, mgr.players[3].distance_m = 7, 123.4
        H_before = session.H.copy()
        # a rally is running: Team B must return the ball (2.2 s timeout)
        score.cooldown_until = 0.0
        score.update(T0, True, (5.0, 15.0), 1)
        score.update(T0 + 0.1, True, (5.0, 15.0), 2)
        for k in range(8):
            score.update(T0 + 0.2 + 0.05 * k, True, (5.0, 5.0), 2)       # the ball sits in Team A's half
        self.assertTrue(score.rally_active)
        self.assertEqual(score.owner, "A")
        before = score.state(T0 + 0.7)
        self.assertIsNone(session.note_camera(True, now=T0 + 0.7))          # camera drops ...
        self.assertIsNone(session.note_camera(True, now=T0 + 2.0))
        gap = session.note_camera(False, now=T0 + 4.7)                       # ... and is back 4 s later
        self.assertAlmostEqual(gap, 4.0, places=3)
        ev = score.update(T0 + 4.75, True, (5.0, 5.0), 2)
        self.assertIsNone(ev)                                                # no "no return within 2.2 s" point
        after = score.state(T0 + 4.75)
        self.assertEqual(after["points"], before["points"])
        self.assertEqual(after["total"], before["total"])
        self.assertTrue(after["rally_active"])
        self.assertEqual(mgr.players[3].hits, 7)
        self.assertEqual(mgr.players[3].distance_m, 123.4)
        self.assertTrue(np.array_equal(session.H, H_before))
        self.assertIsNone(session.note_camera(False, now=T0 + 5.0))          # nothing pending afterwards

    def test_without_the_bridge_the_gap_would_have_scored(self):
        score = SC.PadelScoreEngine()
        score.update(T0, True, (5.0, 15.0), 1)
        score.update(T0 + 0.1, True, (5.0, 15.0), 2)
        for k in range(8):
            score.update(T0 + 0.2 + 0.05 * k, True, (5.0, 5.0), 2)
        ev = score.update(T0 + 4.75, True, (5.0, 5.0), 2)                # 4 s of missing frames read as "no return"
        self.assertIsNotNone(ev)
        self.assertEqual(ev["team"], "B")

    def test_shift_time_moves_every_rally_timer(self):
        e = SC.PadelScoreEngine()
        e.rally_active, e.rally_started, e.owner_since, e.cooldown_until = True, 100.0, 105.0, 110.0
        e.shift_time(3.0)
        self.assertEqual((e.rally_started, e.owner_since, e.cooldown_until), (103.0, 108.0, 113.0))
        e.shift_time(-5.0)
        self.assertEqual(e.owner_since, 108.0)


if __name__ == "__main__":
    unittest.main()
