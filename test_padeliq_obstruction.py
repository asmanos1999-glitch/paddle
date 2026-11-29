# -*- coding: utf-8 -*-
"""Unit tests: physical-obstruction awareness, strict 2v2 topology, the elevated-camera ball detector and the
Gemini scene supervisor. Synthetic frames only, no network, no camera - the whole file runs in a few seconds.

    python -m unittest test_padeliq_obstruction -v
"""
import json
import os
import tempfile
import unittest

import cv2
import numpy as np

import court_geometry_ai as CG
import padeliq_ai_analyst as AN
import padeliq_live_stream as E
import padeliq_obstruction as OB
import padeliq_reid as REID
from test_padeliq_reid import FPS, H_IMG, KITS, START, TURF_BGR, W, Scene, turf_lab

NO_ENV = os.path.join(tempfile.gettempdir(), "padeliq-no-such-dir", ".env")
POST_BGR = (20, 20, 20)
YELLOW_BGR = (30, 220, 235)


_NOISE = [np.random.default_rng(100 + k).integers(0, 4, (H_IMG, W, 3), dtype=np.uint8) for k in range(5)]
_noise_i = [0]


def add_noise(img):
    """A little sensor noise (five pre-drawn fields, cycled: drawing one per frame costs more than the tracker)."""
    _noise_i[0] = (_noise_i[0] + 1) % len(_NOISE)
    return cv2.add(img, _NOISE[_noise_i[0]])


def new_manager(scene):
    mgr = E.LiveSlotManager(scene.H)
    mgr.set_homography(scene.H, turf_lab=turf_lab())
    return mgr


def sway(t, s, amp=0.8):
    """A player who keeps moving around his start position."""
    return (START[s][0] + amp * np.sin(1.3 * t + s), START[s][1] + 0.6 * amp * np.cos(0.9 * t + s))


def draw_post(img, box):
    x1, y1, x2, y2 = [int(v) for v in box]
    cv2.rectangle(img, (x1 + 6, y1), (x2 - 6, y2), POST_BGR, -1)                  # black fence post
    cv2.rectangle(img, (x1 + 2, y1 + 10), (x2 - 2, y1 + 34), YELLOW_BGR, -1)      # yellow "-4" sign on it
    return img


# =====================================================================
# 1. Static scene model, fence beam, stitching
# =====================================================================
class StaticSceneModelTest(unittest.TestCase):
    def setUp(self):
        self.bg = np.full((H_IMG, W, 3), TURF_BGR, np.uint8)
        self.post = (300.0, 200.0, 340.0, 320.0)
        draw_post(self.bg, self.post)
        self.model = OB.StaticSceneModel()

    def feed(self, seconds, painter=None, t0=0.0, protect=None):
        n = int(seconds * FPS)
        for i in range(n):
            frame = self.bg.copy()
            if painter is not None:
                painter(frame, i)
            self.model.observe(frame, t0 + i / FPS, protect=protect)
        return t0 + n / FPS

    def test_a_fresh_model_rejects_nobody(self):
        self.assertFalse(self.model.is_obstruction(self.post))
        self.feed(1.0)
        self.assertFalse(self.model.is_obstruction(self.post))                   # 1 s is not "over time"

    def test_static_post_becomes_an_obstruction(self):
        self.feed(3.2)
        self.assertGreaterEqual(self.model.static_fraction(self.post), 0.95)
        self.assertTrue(self.model.is_obstruction(self.post))
        self.assertFalse(self.model.is_obstruction(self.post, skeleton=True))    # a skeleton is judged patiently
        self.feed(6.0, t0=3.2)
        self.assertTrue(self.model.is_obstruction(self.post, skeleton=True))     # ... but not for ever

    def test_a_player_standing_still_is_never_learned_as_background(self):
        box = (700.0, 300.0, 750.0, 440.0)
        self.model.ADOPT_S = 5.0                                                 # (20 s live; shortened for the test)
        t = self.feed(3.0)                                                       # empty court first

        def player(frame, i):                    # red on blue turf: the SAME grey level - only the colour differs
            cv2.rectangle(frame, (706, 300), (744, 440), (40, 40, 210), -1)
        self.feed(11.0, player, t0=t, protect=[box])                             # frozen for more than 2 x ADOPT_S
        self.assertLess(self.model.static_fraction(box), 0.2)
        self.assertFalse(self.model.is_obstruction(box))
        self.assertFalse(self.model.is_obstruction(box, skeleton=True))
        self.assertGreaterEqual(self.model.motionless_fraction(box, 1.0), 0.9)   # the motion cue does see it

    def test_an_unprotected_object_left_on_the_court_is_adopted(self):
        box = (700.0, 300.0, 750.0, 440.0)
        self.model.ADOPT_S = 5.0
        t = self.feed(3.0)

        def bag(frame, i):
            cv2.rectangle(frame, (700, 300), (750, 440), (60, 60, 60), -1)
        self.feed(4.0, bag, t0=t)
        self.assertFalse(self.model.is_obstruction(box))                         # not yet: it only just arrived
        self.feed(5.0, bag, t0=t + 4.0)
        self.assertTrue(self.model.is_obstruction(box))
        self.assertEqual(OB.StaticSceneModel.ADOPT_S, 20.0)

    def test_exposure_step_starts_over_instead_of_misjudging(self):
        t = self.feed(4.0)
        self.assertTrue(self.model.is_obstruction(self.post))
        self.bg = cv2.convertScaleAbs(self.bg, alpha=1.0, beta=45)               # auto-exposure jump
        self.feed(0.2, t0=t)
        self.assertEqual(self.model.resets, 1)
        self.assertFalse(self.model.is_obstruction(self.post))                   # fail-open ...
        self.feed(3.2, t0=t + 0.2)
        self.assertTrue(self.model.is_obstruction(self.post))                    # ... and learned again

    def test_observe_is_cheap(self):
        import time
        frame = self.bg.copy()
        self.model.observe(frame, 0.0)
        t0 = time.perf_counter()
        for i in range(60):
            self.model.observe(frame, 0.04 * (i + 1), protect=[self.post])
        self.assertLess((time.perf_counter() - t0) / 60.0, 0.006)                # a few ms even on a loaded CPU


class FenceBandTest(unittest.TestCase):
    def frame(self, rows=(300, 322)):
        img = np.full((H_IMG, W, 3), TURF_BGR, np.uint8)
        if rows:
            img[rows[0]:rows[1]] = POST_BGR
        return img

    def test_detects_the_dark_beam(self):
        band = OB.detect_fence_band(self.frame())
        self.assertIsNotNone(band)
        self.assertAlmostEqual(band[0], 300, delta=3)
        self.assertAlmostEqual(band[1], 321, delta=3)

    def test_no_beam_no_band(self):
        self.assertIsNone(OB.detect_fence_band(self.frame(rows=None)))
        self.assertIsNone(OB.detect_fence_band(self.frame(rows=(20, 40))))       # top edge of the picture: not it

    def test_valid_band_limits(self):
        self.assertIsNone(OB.valid_band((300, 302), 720))                        # a line, not a beam
        self.assertIsNone(OB.valid_band((100, 600), 720))                        # half the picture
        self.assertEqual(OB.valid_band((330, 300), 720), (300.0, 330.0))

    def test_stitch_merges_aligned_fragments_only(self):
        band = (300.0, 322.0)
        top, bot = [600, 230, 650, 302], [604, 320, 652, 400]                    # one player cut by the beam
        other = [900, 330, 950, 480]                                             # a complete player elsewhere
        aside = [700, 321, 750, 400]                                             # legs of nobody above
        boxes = np.array([top, other, bot, aside], np.float32)
        kps = [np.zeros((17, 3), np.float32)] * 4
        out, k, flags = OB.stitch_across_band(boxes, kps, band, (H_IMG, W))
        self.assertEqual(len(out), 3)
        self.assertEqual(flags, [False, False, True])
        np.testing.assert_allclose(out[2], [600, 230, 652, 400])
        self.assertIsNone(k[2])                                                  # half-body skeletons are dropped
        same, _, f2 = OB.stitch_across_band(boxes[[0, 1, 3]], None, band, (H_IMG, W))
        self.assertEqual(len(same), 3)
        self.assertEqual(f2, [False, False, False])

    def test_two_stacked_posts_are_not_a_player(self):
        band = (300.0, 322.0)
        boxes = np.array([[600, 60, 630, 302], [600, 320, 630, 600]], np.float32)   # 540 px tall, 30 px wide
        out, _, flags = OB.stitch_across_band(boxes, None, band, (H_IMG, W))
        self.assertEqual(len(out), 2)
        self.assertEqual(flags, [False, False])

    def test_color_words(self):
        self.assertEqual(OB.normalize_color("Bright Yellow"), "yellow")
        self.assertEqual(OB.normalize_color("gray"), "grey")
        self.assertIsNone(OB.normalize_color("stripy"))
        scene = Scene()
        frame = scene.render({3: (START[3], KITS[3])})                           # P3 wears the yellow shirt
        sig = REID.extract_signature(frame, scene.box(START[3]), None, scene.H, turf_lab=turf_lab())
        self.assertLess(OB.shirt_mismatch(sig, "yellow"), 0.2)
        self.assertGreater(OB.shirt_mismatch(sig, "red"), 0.8)
        self.assertIsNone(OB.shirt_mismatch(sig, "plaid"))


# =====================================================================
# 2. Slot manager: obstruction rejection, eviction, fence coasting, strict 2v2 topology
# =====================================================================
class ObstructionSlotTest(unittest.TestCase):
    def setUp(self):
        self.scene = Scene()
        self.mgr = new_manager(self.scene)
        self.post = self.scene.box((1.2, 3.0), 2.2)                              # a fence post "standing" far-left

    def play(self, seconds, players_at, extra_boxes=(), t0=0.0, painter=None):
        on_post = []
        for i in range(int(seconds * FPS)):
            t = t0 + i / FPS
            now = 1000.0 + t
            players = players_at(t)
            frame = draw_post(self.scene.render(players), self.post)
            if painter is not None:
                painter(frame)
            boxes = [self.scene.detect(players)] + [np.asarray(b, np.float32)[None] + self.scene.rng.normal(
                0.0, 1.0, (1, 4)).astype(np.float32) for b in extra_boxes]
            self.mgr.update_detections(np.vstack(boxes), now=now, keypoints=None, frame_shape=frame.shape, frame=frame)
            on_post.append([s for s, p in self.mgr.players.items() if p.bbox is not None
                            and now - p.last_seen_time < 0.3 and REID.box_iou(p.bbox, self.post) > 0.3])
        return on_post, 1000.0 + t0 + seconds

    def test_fence_post_is_rejected_and_its_slot_evicted(self):
        """The live bug: with one far player missing, P1 latched onto the black post with the yellow -4 sign."""
        def players_at(t):
            return {s: (sway(t, s), KITS[s]) for s in START if not (s == 1 and t < 4.0)}
        on_post, now = self.play(6.5, players_at, extra_boxes=[self.post])
        self.assertTrue(on_post[5])                                              # reproduced: a slot sits on the post
        self.assertTrue(all(not o for o in on_post[int(3.2 * FPS):]))            # gone for good after ~2.5 s
        self.assertGreater(self.mgr.rejects["static"], 40)
        self.assertEqual([(e[1], e[2]) for e in self.mgr.evictions], [(on_post[5][0], "static")])
        truth = {s: self.scene.box(sway(6.5 - 1 / FPS, s)) for s in START}
        for s, p in self.mgr.players.items():                                    # every slot on its real player
            self.assertTrue(p.is_active(now, 0.5), s)
            self.assertGreater(REID.box_iou(p.bbox, truth[s]), 0.5, s)

    def test_players_who_stand_still_keep_their_slots(self):
        """Real players arrive, then stand frozen (far longer than ADOPT_S): never learned as background."""
        self.mgr.scene.ADOPT_S = 2.0                                             # (20 s live; shortened for the test)

        def players_at(t):
            if t < 2.0:
                return {}
            k = min(1.0, (t - 2.0) / 1.5)                                        # walk in, then freeze
            return {s: ((START[s][0], START[s][1] + (1.0 - k) * (1.5 if s > 2 else -1.5)), KITS[s]) for s in START}
        on_post, now = self.play(8.0, players_at, extra_boxes=[self.post])
        self.assertTrue(all(not o for o in on_post[int(3.0 * FPS):]))
        for s, p in self.mgr.players.items():
            self.assertTrue(p.is_active(now, 0.5), s)
        # the only eviction is the slot that sat on the post before anybody had walked in
        self.assertTrue(all(e[0] < 1000.0 + 3.5 and e[2] == "static" for e in self.mgr.evictions))
        self.assertLessEqual(len(self.mgr.evictions), 1)

    def test_a_track_only_starts_on_the_court(self):
        """Somebody at the side glass / fence pillar line (x = -0.5 m) never gets a slot; a player who is being
        tracked may step out to the same spot and stays tracked."""
        def outsider(t):
            return {1: ((-0.5, 5.0 + 0.5 * np.sin(2 * t)), KITS[1])}
        self.play(3.0, outsider)
        self.assertTrue(all(p.smoothed_pos_m is None for p in self.mgr.players.values()))

        def stepping_out(t):
            return {1: ((2.0 - 1.0 * min(t, 2.5), 5.0 + 0.3 * np.sin(2 * t)), KITS[1])}     # 2.0 m -> -0.5 m
        self.mgr.reset_players()
        _, now = self.play(3.5, stepping_out)
        self.assertTrue(self.mgr.players[1].is_active(now, 0.5))
        self.assertLess(float(self.mgr.players[1].smoothed_pos_m[0]), -0.1)

    def test_strict_half_topology(self):
        mgr = self.mgr
        p1, p3 = mgr.players[1], mgr.players[3]
        self.assertEqual((p1.y_lim, mgr.players[2].y_lim), ((0.3, 9.7), (0.3, 9.7)))      # hard net equator
        self.assertEqual((p3.y_lim, mgr.players[4].y_lim), ((10.3, 19.7), (10.3, 19.7)))
        for i in range(30):                                                      # foot points across the net line
            p1.update((100, 100, 140, 220), (120, 220), (3.0, 10.0 + 0.03 * i), 1000.0 + i / FPS)
            p3.update((100, 300, 160, 480), (130, 480), (3.0, 10.0 - 0.03 * i), 1000.0 + i / FPS)
            self.assertLessEqual(float(p1.smoothed_pos_m[1]), 10.0)              # P1 never in the near half
            self.assertGreaterEqual(float(p3.smoothed_pos_m[1]), 10.0)           # P3 never in the far half
        far = {"box": (0, 0, 10, 30), "pos_m": np.array([3.0, 4.0], np.float32), "far": True}
        near = {"box": (0, 0, 10, 30), "pos_m": np.array([3.0, 15.0], np.float32), "far": False}
        self.assertFalse(mgr._half_allowed(3, far, 2000.0))
        self.assertFalse(mgr._half_allowed(4, far, 2000.0))
        self.assertFalse(mgr._half_allowed(1, near, 2000.0))
        self.assertTrue(mgr._half_allowed(1, far, 2000.0) and mgr._half_allowed(4, near, 2000.0))

    def test_the_net_is_never_taken_for_the_fence_beam(self):
        cam = CG.court_camera(self.scene.H, (H_IMG, W))
        tape, floor = cam.net_tape_y(W / 2), cam.net_floor_y(W / 2)
        self.assertIsNone(self.mgr.set_fence_band((tape + 2, floor - 2), "gemini", (H_IMG, W)))
        self.assertEqual(self.mgr.set_fence_band((floor + 40, floor + 62), "local", (H_IMG, W)),
                         (floor + 40, floor + 62))
        # the cloud's approximate band merely confirms the measured one
        self.assertEqual(self.mgr.set_fence_band((floor + 30, floor + 70), "gemini", (H_IMG, W)),
                         (floor + 40, floor + 62))
        self.mgr.set_homography(None)
        self.assertIsNone(self.mgr.fence_band)


class FenceBeamPlayerTest(unittest.TestCase):
    """A black beam crosses the near half. The detector returns the visible fragments of whoever is behind it."""

    def setUp(self):
        self.scene = Scene()
        self.mgr = new_manager(self.scene)
        self.band = (470.0, 494.0)
        self.mgr.set_fence_band(self.band, "local", (H_IMG, W))

    def fragments(self, box):
        """Detector output for one player box: whole, or cut in two by the beam (thin slivers are not detected)."""
        x1, y1, x2, y2 = [float(v) for v in box]
        b0, b1 = self.band
        if y2 <= b0 or y1 >= b1:
            return [[x1, y1, x2, y2]]
        out = []
        if b0 - y1 >= 25:
            out.append([x1, y1, x2, b0])
        if y2 - b1 >= 25:
            out.append([x1 + 2, b1, x2 - 2, y2])
        return out

    def run_walk(self, seconds=5.0, hide=None):
        errs, seen, gaps = [], 0, 0
        for i in range(int(seconds * FPS)):
            t = i / FPS
            now = 1000.0 + t
            pos = (3.0, 11.2 + 1.3 * t)                                           # P3 walks towards the camera
            players = {3: (pos, KITS[3])}
            frame = self.scene.render(players)
            frame[int(self.band[0]):int(self.band[1])] = POST_BGR
            frags = [] if hide is not None and hide[0] <= t < hide[1] else self.fragments(self.scene.box(pos))
            boxes = np.array(frags, np.float32).reshape(-1, 4)
            self.mgr.update_detections(boxes, now=now, keypoints=None, frame_shape=frame.shape, frame=frame)
            p = self.mgr.players[3]
            if p.last_seen_time == now:
                seen += 1
                errs.append(abs(float(p.smoothed_pos_m[1]) - pos[1]))
            elif t > 0.3:
                gaps += 1
        return errs, seen, gaps

    def test_fragments_are_one_player_with_the_foot_on_the_floor(self):
        errs, seen, gaps = self.run_walk()
        self.assertEqual(gaps, 0)                                                # tracked on every frame
        self.assertLess(max(errs), 1.2)                                          # never thrown onto the beam / far half
        self.assertLess(float(np.median(errs)), 0.35)
        self.assertEqual(self.mgr.players[4].smoothed_pos_m, None)               # the two halves are not two players
        self.assertTrue(all(pl.smoothed_pos_m is None for s, pl in self.mgr.players.items() if s in (1, 2)))

    def test_slot_coasts_behind_the_beam_and_is_picked_up_again(self):
        errs, seen, gaps = self.run_walk(hide=(1.4, 2.7))                         # fully hidden for 1.3 s
        p = self.mgr.players[3]
        self.assertEqual(p.coast_s, E.LiveSlotManager.FENCE_COAST_S)
        self.assertEqual(E.LiveSlotManager.FENCE_COAST_S, 1.5)
        self.assertTrue(p.is_active(1000.0 + 5.0, 0.3))
        self.assertEqual(self.mgr.players[4].smoothed_pos_m, None)               # same slot afterwards, no P4
        self.assertLess(errs[-1], 0.5)


# =====================================================================
# 3. Ball detector on an elevated camera
# =====================================================================
class BalconyBallTest(unittest.TestCase):
    """1280 x 720 at 60 fps from a balcony: the ball is a pale 4 x 4 px dot, P3 wears a yellow shirt and there
    are static yellow marks (a -4 sign, a dead ball at the glass)."""
    BALL_BGR = (150, 235, 235)                                                   # pale yellow: S ~ 92, V 235

    def setUp(self):
        self.scene = Scene()
        self.ball = E.PadelBallTracker()
        self.ball.set_geometry(self.scene.H, (H_IMG, W))
        self.sign = (860, 300, 900, 326)
        self.dead_ball = (520, 520)
        self.rng = np.random.default_rng(3)

    def frame(self, t, ball_xy=None, beam=None):
        img = np.full((H_IMG, W, 3), TURF_BGR, np.uint8)
        cv2.rectangle(img, self.sign[:2], self.sign[2:], YELLOW_BGR, -1)         # static yellow -4 sign
        cv2.circle(img, self.dead_ball, 4, YELLOW_BGR, -1)                       # dead ball resting at the glass
        pos = (2.5 + 0.6 * np.sin(5.0 * t), 15.0)                                # P3 (yellow shirt) shuffling
        img2 = self.scene.render({3: (pos, KITS[3])})
        x1, y1, x2, y2 = [int(v) for v in self.scene.box(pos)]
        img[y1:y2, x1:x2] = img2[y1:y2, x1:x2]
        if ball_xy is not None:
            bx, by = int(round(ball_xy[0])), int(round(ball_xy[1]))
            img[by - 2:by + 2, bx - 2:bx + 2] = self.BALL_BGR                    # 4 x 4 px micro ball
        if beam is not None:
            img[beam[0]:beam[1]] = POST_BGR
        return add_noise(img), self.scene.box(pos)

    @staticmethod
    def flight(t):
        """A lob across the court: 520 px/s sideways, a parabola in y."""
        return 420.0 + 520.0 * t, 430.0 - 420.0 * t + 520.0 * t * t

    def test_spec_constants(self):
        B = E.PadelBallTracker
        self.assertEqual((B.AREA_MIN, B.AREA_MAX), (5, 150))
        self.assertEqual(B.MAX_ELONG, 4.5)
        self.assertEqual((B.CORE_W, B.CORE_H), (0.75, 1.11))                  # head, body + shoes masked
        self.assertEqual((B.TOP_K, B.BRIDGE_FRAMES, B.LAUNCH_PX_S, B.LOB_HEADROOM_PX), (6, 18, 140.0, 140))
        self.assertAlmostEqual(B.BRIDGE_S, 0.30)
        self.assertEqual(B.TRAIL_LEN, 14)

    def test_micro_ball_is_tracked_on_its_parabola(self):
        errs, visible = [], 0
        n = 54                                                                    # 0.9 s of flight
        for i in range(-6, n):
            t = i / 60.0
            xy = self.flight(t) if i >= 0 else None
            img, pbox = self.frame(t, xy)
            self.ball.update(img, 100.0 + t, player_boxes=[pbox])
            if i >= 0 and self.ball.visible:
                visible += 1
                errs.append(float(np.hypot(self.ball.pos[0] - xy[0], self.ball.pos[1] - xy[1])))
        self.assertGreaterEqual(visible, int(0.75 * n))                          # 3 free-flight frames before it shows
        self.assertLess(float(np.median(errs)), 3.0)
        self.assertLess(max(errs), 12.0)
        self.assertGreater(self.ball.speed_kmh, 15.0)

    def test_yellow_shirt_sign_and_dead_ball_never_become_the_ball(self):
        for i in range(100):                                                     # 1.7 s, no ball in play
            t = i / 60.0
            img, pbox = self.frame(t)
            self.ball.update(img, 100.0 + t, player_boxes=[pbox])
            self.assertFalse(self.ball.visible, i)
        self.assertEqual(self.ball.frames_visible, 0)
        self.assertEqual(self.ball.total_shots, 0)

    def test_only_the_torso_core_is_masked(self):
        """Inner 75 % of a player box from 6 % above the head down to 105 % (head, torso, legs, socks, shoes);
        only the outer arm / racket swing strips stay visible."""
        x1, y1, x2, y2 = E.PadelBallTracker._core_rect(np.array([100, 100, 200, 300], np.float32))
        self.assertAlmostEqual(x2 - x1, 75.0)
        self.assertAlmostEqual(y2 - y1, 222.0)
        self.assertAlmostEqual(0.5 * (x1 + x2), 150.0)
        self.assertAlmostEqual(y1, 88.0)                                         # the head is masked too
        self.assertAlmostEqual(y2, 310.0)                                        # shoes below the box bottom are
        self.assertFalse(hasattr(E.PadelBallTracker, "_player_mask"))            # the whole-box mask is gone

    def test_track_coasts_behind_the_fence_beam(self):
        beam = (330, 352)                                                        # the lob dips behind the beam twice
        self.ball.fence_band = (float(beam[0]), float(beam[1]))
        lost_after_confirm = 0
        confirmed = False
        for i in range(-6, 54):
            t = i / 60.0
            xy = self.flight(t) if i >= 0 else None
            hidden = xy is not None and beam[0] - 2 <= xy[1] <= beam[1] + 2
            img, pbox = self.frame(t, None if hidden else xy, beam=beam)
            self.ball.update(img, 100.0 + t, player_boxes=[pbox])
            confirmed = confirmed or self.ball.visible
            if confirmed and not self.ball.visible:
                lost_after_confirm += 1
        self.assertTrue(confirmed)
        self.assertLessEqual(lost_after_confirm, 4)                              # the arc is carried through the beam

    def test_gravity_clamp_bounds_the_acceleration_state(self):
        b = self.ball
        b.kf = b._kf_new(600.0, 400.0)
        sp = b.kf.statePost.copy()
        sp[4, 0], sp[5, 0] = 9e4, -9e4                                           # absurd sideways / upward pull
        b.kf.statePost = sp
        b._gravity_clamp()
        g_px = 9.81 / b._px_to_m_scale(600.0, 400.0)
        self.assertLessEqual(abs(float(b.kf.statePost[4, 0])), g_px + 1e-3)
        self.assertGreaterEqual(float(b.kf.statePost[5, 0]), -g_px - 1e-3)


class BroadcastBallEngineTest(unittest.TestCase):
    """The upgraded engine: motion-blur streaks, a ball cut up by fence mesh, a launch off the racket, tracklet
    noise rejection, the 18-frame bridge and the 6 ms budget. 1280 x 720 at 60 fps, synthetic frames."""
    BALL_BGR = (150, 235, 235)
    PALE_BGR = (205, 232, 232)                                                   # washed-out streak: S ~ 30 / 255

    def setUp(self):
        self.scene = Scene()
        self.ball = E.PadelBallTracker()
        self.ball.set_geometry(self.scene.H, (H_IMG, W))
        self.rng = np.random.default_rng(11)
        self.player_pos = (5.0, 15.0)

    # ---------------------------------------------------------- scene helpers
    def base(self, t, player=True):
        img = np.full((H_IMG, W, 3), TURF_BGR, np.uint8)
        pbox = None
        if player:                                                               # P3 in the yellow shirt, shuffling
            pos = (self.player_pos[0] + 0.25 * np.sin(4.0 * t), self.player_pos[1])
            img2 = self.scene.render({3: (pos, KITS[3])})
            pbox = self.scene.box(pos)
            x1, y1, x2, y2 = [int(v) for v in pbox]
            img[y1:y2, x1:x2] = img2[y1:y2, x1:x2]
        return img, pbox

    @staticmethod
    def noise(img):
        return add_noise(img)

    @staticmethod
    def dot(img, xy, size=4, color=BALL_BGR):
        bx, by = int(round(xy[0])), int(round(xy[1]))
        h = size // 2
        img[by - h:by - h + size, bx - h:bx - h + size] = color

    @staticmethod
    def mesh(img, pitch=12, wire=2):
        """Black wire mesh in front of everything: `wire` px lines every `pitch` px, both directions."""
        for k in range(wire):
            img[:, k::pitch] = POST_BGR
            img[k::pitch, :] = POST_BGR
        return img

    def run_flight(self, path, n, draw, lead=6, player=True, mesh=False, boxes_from_player=True):
        """Feed `lead` empty frames, then `n` frames with the ball drawn by `draw(img, i, xy)`.
        Returns (visible flags, errors while visible, per-frame ms)."""
        vis, errs, ms = [], [], []
        for i in range(-lead, n):
            t = i / 60.0
            img, pbox = self.base(t, player)
            xy = path(t) if i >= 0 else None
            if xy is not None:
                draw(img, i, xy)
            if mesh:
                self.mesh(img)
            img = self.noise(img)
            boxes = [pbox] if (pbox is not None and boxes_from_player) else []
            self.ball.update(img, 100.0 + t, player_boxes=boxes)
            ms.append(self.ball.update_ms)
            if i >= 0:
                vis.append(bool(self.ball.visible))
                if self.ball.visible and not self.ball.coasting:
                    errs.append(float(np.hypot(self.ball.pos[0] - xy[0], self.ball.pos[1] - xy[1])))
        return vis, errs, ms

    # ---------------------------------------------------------- (a) fast motion-blurred streak
    def test_fast_motion_blurred_streak_ball(self):
        """A smash at ~1200 px/s: the shutter smears the ball into a pale 3.5 : 1 streak along its flight."""
        v = (1100.0, -480.0)

        def path(t):
            return 300.0 + v[0] * t, 560.0 + v[1] * t + 300.0 * t * t

        def draw(img, i, xy):
            vy = v[1] + 600.0 * (i / 60.0)
            n = float(np.hypot(v[0], vy))
            hx, hy = 6.5 * v[0] / n, 6.5 * vy / n                                # half the exposure path
            over = img.copy()
            cv2.line(over, (int(round(xy[0] - hx)), int(round(xy[1] - hy))),
                     (int(round(xy[0] + hx)), int(round(xy[1] + hy))), self.PALE_BGR, 5)
            cv2.addWeighted(over, 0.45, img, 0.55, 0.0, dst=img)                  # blur mixes it with the turf
        vis, errs, _ = self.run_flight(path, 30, draw, player=False)
        self.assertLessEqual(vis.index(True), 3)                                 # locked by its third / fourth frame
        self.assertGreaterEqual(sum(vis), 26)
        self.assertLess(float(np.median(errs)), 4.0)
        self.assertLess(max(errs), 10.0)
        self.assertGreater(self.ball.speed_kmh, 30.0)

    def test_streak_candidate_is_measured_along_its_own_axis(self):
        """A diagonal streak has a square bounding box: the minimum-area rectangle gives its real 3-4 : 1 shape,
        and a streak lying ACROSS the direction of travel is not linked."""
        seen = []
        orig = self.ball._extract

        def spy(*a, **k):
            out = orig(*a, **k)
            seen.append(out)
            return out
        self.ball._extract = spy
        for i in range(4):
            img = np.full((H_IMG, W, 3), TURF_BGR, np.uint8)
            if i == 3:
                cv2.line(img, (600, 400), (608, 392), self.BALL_BGR, 4)           # 45 degrees, ~15 x 4 px
            self.ball.update(img, 100.0 + i / 60.0)
        c = seen[-1][0]
        self.assertEqual(len(seen[-1]), 1)
        self.assertTrue(2.4 <= c.elong <= 4.9, c.elong)
        self.assertAlmostEqual(abs(c.ux), abs(c.uy), delta=0.25)                 # the long axis runs diagonally
        self.assertLess(E.PadelBallTracker._misalign(c, 10.0, -10.0), 0.3)       # along the streak
        self.assertGreater(E.PadelBallTracker._misalign(c, 10.0, 10.0), 0.9)     # across it

    # ---------------------------------------------------------- (b) ball sliced by fence mesh
    def test_ball_sliced_by_wire_mesh_is_tracked(self):
        """2 px black wires every 12 px cut a 6 x 6 px ball into fragments on almost every frame."""
        def path(t):
            return 380.0 + 430.0 * t, 470.0 - 300.0 * t + 380.0 * t * t

        def draw(img, i, xy):
            self.dot(img, xy, size=6)
        vis, errs, _ = self.run_flight(path, 48, draw, player=False, mesh=True)
        self.assertLessEqual(vis.index(True), 4)
        self.assertGreaterEqual(sum(vis), 40)
        self.assertLess(float(np.median(errs)), 3.5)

    def mesh_candidates(self, close):
        """Candidates of one frame in which a 6 x 6 ball sits right on a wire crossing."""
        ball = E.PadelBallTracker()
        ball.set_geometry(self.scene.H, (H_IMG, W))
        if not close:
            ball._K3 = np.ones((1, 1), np.uint8)                                 # closing switched off
        got = []
        orig = ball._extract

        def spy(*a, **k):
            out = orig(*a, **k)
            got.append(out)
            return out
        ball._extract = spy
        for i in range(4):
            img = np.full((H_IMG, W, 3), TURF_BGR, np.uint8)
            if i == 3:
                self.dot(img, (601, 409), size=6)                                # wires at x = 600-601, y = 408-409
            ball.update(self.mesh(img), 100.0 + i / 60.0)
        return got[-1]

    def test_mesh_closing_fuses_the_fragments_into_one_blob(self):
        raw = self.mesh_candidates(close=False)
        fused = self.mesh_candidates(close=True)
        self.assertEqual(len(raw), 4)                                            # four 2 x 2 px corners, 4 px each
        self.assertEqual(len(fused), 1)                                          # 3 x 3 closing: one solid ball
        self.assertGreaterEqual(fused[0].area, 30.0)
        self.assertAlmostEqual(fused[0].x, 601.0, delta=1.5)
        self.assertAlmostEqual(fused[0].y, 409.0, delta=1.5)

    def test_closing_can_be_limited_to_the_fence_band(self):
        ball = self.ball
        ball.MESH_CLOSE_EVERYWHERE = False
        ball.fence_band = (396.0, 420.0)
        got = []
        orig = ball._extract

        def spy(*a, **k):
            out = orig(*a, **k)
            got.append(out)
            return out
        ball._extract = spy
        for i in range(4):
            img = np.full((H_IMG, W, 3), TURF_BGR, np.uint8)
            if i == 3:
                self.dot(img, (601, 409), size=6)                                # inside the band: fused
                self.dot(img, (805, 541), size=6)                                # outside it: left in fragments
            ball.update(self.mesh(img), 100.0 + i / 60.0)
        near_band = [c for c in got[-1] if abs(c.y - 409) < 8]
        away = [c for c in got[-1] if abs(c.y - 541) < 8]
        self.assertEqual(len(near_band), 1)
        self.assertEqual(len(away), 4)

    # ---------------------------------------------------------- (c) launch off the racket
    def launch(self, start_frac_x, speed=(680.0, -260.0), frames=24, lead=30):
        """The ball appears beside the yellow-shirted player (start_frac_x box widths right of his box edge,
        at shoulder height) and flies away. Returns (visible flags, errors, visible flags before the launch)."""
        pre = []
        for i in range(lead):                                                    # the player alone: no ball yet
            t = i / 60.0
            img, pbox = self.base(t)
            self.ball.update(self.noise(img), 100.0 + t, player_boxes=[pbox])
            pre.append(bool(self.ball.visible))
        t0 = lead / 60.0
        _, pbox0 = self.base(t0)
        bw, bh = pbox0[2] - pbox0[0], pbox0[3] - pbox0[1]
        sx, sy = pbox0[2] + start_frac_x * bw, pbox0[1] + 0.30 * bh
        vis, errs = [], []
        for i in range(frames):
            t = t0 + i / 60.0
            img, pbox = self.base(t)
            xy = (sx + speed[0] * i / 60.0, sy + speed[1] * i / 60.0 + 300.0 * (i / 60.0) ** 2)
            self.dot(img, xy, size=5)
            self.ball.update(self.noise(img), 100.0 + t, player_boxes=[pbox])
            vis.append(bool(self.ball.visible))
            if self.ball.visible and not self.ball.coasting:
                errs.append(float(np.hypot(self.ball.pos[0] - xy[0], self.ball.pos[1] - xy[1])))
        return vis, errs, pre

    def test_ball_launched_from_the_edge_of_the_racket_zone_locks_at_once(self):
        vis, errs, pre = self.launch(start_frac_x=0.40)                          # the outer edge of the racket zone
        self.assertFalse(any(pre))                                               # the yellow shirt alone: never a ball
        first = vis.index(True)
        self.assertLessEqual(first, 3)                                           # 3 consecutive free-flight frames, then shown
        self.assertTrue(all(vis[first:]))
        self.assertLess(float(np.median(errs)), 3.0)
        self.assertGreaterEqual(len(self.ball.trail), 8)                         # comet trail from the very start

    def test_ball_inside_the_player_box_is_seen_and_locks_when_it_clears_the_body(self):
        """Every player box is blind 100 % plus 14 px (head, hands, arms, shoes): a ball starting beside the body
        is NOT a candidate there and is shown only after 3 consecutive frames of free flight clear of the box."""
        seen = []
        orig = self.ball._extract

        def spy(*a, **k):
            out = orig(*a, **k)
            seen.append(out)
            return out
        self.ball._extract = spy
        vis, errs, pre = self.launch(start_frac_x=-0.05)                         # starts INSIDE the box, beside the body
        self.assertFalse(any(pre))
        first = seen[30]                                                         # the launch frame
        self.assertFalse(any(c.inbox for c in first))                            # nothing inside the padded box
        self.assertLessEqual(vis.index(True), 14)                                # shown once it is clearly free
        self.assertGreaterEqual(sum(vis), 12)

    # ---------------------------------------------------------- tracklets, bridge, budget
    def test_random_flicker_never_becomes_a_ball(self):
        """Three bright specks at random places on every frame: single-frame argmax would chase them."""
        for i in range(120):
            img = np.full((H_IMG, W, 3), TURF_BGR, np.uint8)
            for _ in range(3):
                self.dot(img, (self.rng.uniform(150, 1100), self.rng.uniform(200, 660)), size=3,
                         color=self.BALL_BGR)                                   # a padel ball is yellow-green
            self.ball.update(self.noise(img), 100.0 + i / 60.0)
            self.assertFalse(self.ball.visible, i)
        self.assertLessEqual(len(self.ball._tracklets), E.PadelBallTracker.MAX_TRACKLETS)

    def test_track_is_bridged_17_frames_behind_the_beam_and_stays_on_the_hud(self):
        beam = (328, 354)
        self.ball.fence_band = (float(beam[0]), float(beam[1]))

        def path(t):                                                             # the lob's apex is behind the beam
            return 420.0 + 520.0 * t, 430.0 - 420.0 * t + 520.0 * t * t
        confirmed, lost, coasted, drawn = False, 0, 0, 0
        for i in range(-6, 54):
            t = i / 60.0
            img = np.full((H_IMG, W, 3), TURF_BGR, np.uint8)
            xy = path(t) if i >= 0 else None
            hidden = xy is not None and beam[0] - 2 <= xy[1] <= beam[1] + 2
            if xy is not None and not hidden:
                self.dot(img, xy, size=4)
            img[beam[0]:beam[1]] = POST_BGR
            img = self.noise(img)
            self.ball.update(img, 100.0 + t)
            confirmed = confirmed or self.ball.visible
            if confirmed and not self.ball.visible:
                lost += 1
            if self.ball.visible and self.ball.coasting:
                coasted += 1
                self.assertIsNotNone(self.ball.court_pos)                        # the radar dot keeps moving
                hud = img.copy()
                E.draw_ball_comet(hud, self.ball, 100.0 + t, 1.0)
                drawn += int(np.any(hud != img))                                 # comet + hollow head are drawn
        self.assertTrue(confirmed)
        self.assertGreaterEqual(coasted, 15)                                     # ~17 frames with no ball in sight
        self.assertEqual(drawn, coasted)
        self.assertLessEqual(lost, 1)
        self.assertTrue(self.ball.visible and not self.ball.coasting)            # picked up again after the beam

    def test_bridge_is_not_endless(self):
        self.ball.fence_band = (300.0, 420.0)
        vis = []
        for i in range(-6, 60):
            t = i / 60.0
            img = np.full((H_IMG, W, 3), TURF_BGR, np.uint8)
            if 0 <= i < 12:
                self.dot(img, (400.0 + 400.0 * t, 520.0 - 450.0 * t), size=4)     # then it vanishes for good
            self.ball.update(self.noise(img), 100.0 + t)
            vis.append(bool(self.ball.visible))
        self.assertTrue(any(vis[6:18]))
        self.assertFalse(any(vis[-20:]))                                         # dropped after the 0.30 s budget

    def test_roi_is_the_court_plus_140_px_of_lob_headroom(self):
        roi = self.ball.roi
        top = int(np.argmax(roi.any(axis=1)))
        self.assertAlmostEqual(top, 150 - 140, delta=3)                          # far baseline at y = 150
        self.assertEqual(int(roi[700, 640]), 255)
        self.assertEqual(int(roi[4, 640]), 0)

    def test_update_stays_inside_the_6_ms_budget(self):
        """Full 1280 x 720 frames, four player boxes, the ball in flight."""
        def path(t):
            return 380.0 + 430.0 * t, 470.0 - 300.0 * t + 380.0 * t * t

        boxes = [self.scene.box(START[s]) for s in START]
        times = []
        import time
        for i in range(-6, 60):
            t = i / 60.0
            img = self.scene.render({s: (START[s], KITS[s]) for s in START})
            if i >= 0:
                self.dot(img, path(t), size=4)
            img = self.noise(img)
            t0 = time.perf_counter()
            self.ball.update(img, 100.0 + t, player_boxes=boxes)
            times.append((time.perf_counter() - t0) * 1000.0)
        self.assertTrue(self.ball.visible)
        self.assertLess(float(np.median(times)), 6.0)
        self.assertGreater(self.ball.update_ms, 0.0)


# =====================================================================
# 4. Gemini: key hygiene, resilient probe, scene & obstruction supervisor
# =====================================================================
SCENE_JSON = {
    "fence_occlusion_y_band": {"y_min": 0.41, "y_max": 0.47},
    "static_obstructions": [
        {"label": "black fence post with yellow -4 sign", "tag": "P1",
         "box": {"x_min": 0.30, "y_min": 0.18, "x_max": 0.36, "y_max": 0.42}},
        {"label": "spectator behind glass", "tag": None, "box": [900, 100, 960, 300]},       # per-mille list
        {"label": "broken", "box": {"x_min": "left"}}],
    "verified_players": [
        {"tag": "P3", "half": "near", "center": {"x": 0.25, "y": 0.72}, "shirt": "Yellow"},
        {"tag": None, "half": "far", "center": [0.62, 0.30], "shirt": "white"},
        {"tag": "P9", "half": "sideways", "center": {"x": 0.5, "y": 0.5}, "shirt": "blue"},
        {"tag": "P4", "center": "nowhere"}],
    "kit_audit_ok": False, "kit_note": "P1 tag on a fence post",
}


class Clock:
    def __init__(self, t=5000.0):
        self.t = t

    def __call__(self):
        return self.t


class FakeGemini:
    """Transport stub: scripted statuses per call, then HTTP 200 with the probe / scene reply."""

    def __init__(self, script=(), scene=None):
        self.script, self.scene, self.calls = list(script), dict(SCENE_JSON if scene is None else scene), []

    def __call__(self, url, headers, body, timeout):
        data = json.loads(body.decode("utf-8"))
        raw = json.dumps(data)
        kind = "scene" if "scene supervisor" in raw else ("vision" if "inlineData" in raw else "probe")
        self.calls.append({"url": url, "headers": dict(headers), "timeout": timeout, "kind": kind, "body": data})
        step = self.script.pop(0) if self.script else 200
        if isinstance(step, str):
            raise AN.AnalystError(step)
        if step == "invalid_key" or step == 400:
            return 400, '{"error": {"status": "INVALID_ARGUMENT", "details": [{"reason": "API_KEY_INVALID"}]}}', {}
        if step != 200:
            return step, "{}", {}
        text = json.dumps(self.scene) if kind == "scene" else "OK"
        return 200, json.dumps({"candidates": [{"content": {"parts": [{"text": text}]}}]}), {}


def analyst(http, clock=None, **kw):
    kw.setdefault("probe_retry_s", (0.01, 0.01))
    return AN.BroadcastAnalyst(api_key="", gemini_key="AQ.test-token-0123456789", env_path=NO_ENV, http=http,
                               start=False, clock=clock or Clock(), **kw)


class KeyHygieneAndProbeTest(unittest.TestCase):
    REAL = "AQ." + "x" * 50

    def write_env(self, d, text):
        path = os.path.join(d, ".env")
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return path

    def test_placeholder_in_the_environment_never_shadows_the_env_file(self):
        """The live failure: a user-level GEMINI_API_KEY=your_key (8 characters) beat the real AQ. key in .env."""
        with tempfile.TemporaryDirectory() as d:
            path = self.write_env(d, f"GEMINI_API_KEY={self.REAL}\nOPENAI_API_KEY=sk-{'y' * 48}\n")
            environ = {"GEMINI_API_KEY": "your_key", "OPENAI_API_KEY": "sk-" + "z" * 48}
            del AN.ENV_NOTES[:]
            AN.load_env(path, environ=environ)
            self.assertEqual(environ["GEMINI_API_KEY"], self.REAL)               # the placeholder lost
            self.assertEqual(environ["OPENAI_API_KEY"], "sk-" + "z" * 48)        # a real key in the shell still wins
            self.assertEqual(len(AN.ENV_NOTES), 1)
            self.assertIn("placeholder", AN.ENV_NOTES[0])
            self.assertNotIn(self.REAL, AN.ENV_NOTES[0])
            self.assertNotIn("your_key", AN.ENV_NOTES[0])
            del AN.ENV_NOTES[:]

    def test_plausible_key_shapes(self):
        self.assertTrue(AN.plausible_key("GEMINI_API_KEY", self.REAL))
        self.assertTrue(AN.plausible_key("GEMINI_API_KEY", "AIza" + "b" * 35))
        self.assertFalse(AN.plausible_key("GEMINI_API_KEY", "your_key"))
        self.assertFalse(AN.plausible_key("GEMINI_API_KEY", "sk-" + "a" * 48))
        self.assertTrue(AN.plausible_key("OPENAI_API_KEY", "sk-" + "a" * 48))
        self.assertFalse(AN.plausible_key("OPENAI_API_KEY", ""))

    def test_invalid_key_400_is_an_auth_answer_not_a_network_error(self):
        http = FakeGemini(script=[400, 400, 400, 400, 400, 400])
        g = AN.GeminiProvider("your_key", http=http)
        res = g.probe()
        self.assertEqual(res["error"], "auth")                                   # was reported as "http"
        self.assertEqual([c["timeout"] for c in http.calls], [4.0] * 3)
        self.assertTrue(g.auth_failed)

    def test_startup_probe_retries_network_trouble(self):
        http = FakeGemini(script=["timeout", "offline", 200])
        logs = []
        an = analyst(http, log_fn=logs.append)
        res = an._startup_probe()
        self.assertTrue(res["ok"])
        self.assertEqual(len(http.calls), 3)
        self.assertTrue(all(c["timeout"] == 4.0 for c in http.calls))
        self.assertTrue(an.gemini.available(an.clock()))                         # Gemini stays active
        self.assertTrue(any("Gemini key accepted" in m and "attempt 3" in m for m in logs))

    def test_rejected_key_is_not_retried(self):
        http = FakeGemini(script=[401, 403, 401, 401, 401, 401, 401])
        logs = []
        an = analyst(http, log_fn=logs.append)
        res = an._startup_probe()
        self.assertEqual(res["error"], "auth")
        self.assertEqual(len(http.calls), 3)                                     # one round of auth styles, no retry
        self.assertTrue(any("key rejected" in m for m in logs))

    def test_spending_cap_is_reported_as_quota_and_not_hammered(self):
        """What Google answers for the real AQ. key right now: HTTP 429 'exceeded its monthly spending cap'."""
        class Capped(FakeGemini):
            def __call__(self, url, headers, body, timeout):
                self.calls.append({"url": url, "timeout": timeout})
                return 429, ('{"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "Your project has '
                             'exceeded its monthly spending cap."}}'), {}
        http, logs = Capped(), []
        an = analyst(http, log_fn=logs.append)
        res = an._startup_probe()
        self.assertEqual((res["ok"], res["error"]), (False, "quota"))
        self.assertEqual(len(http.calls), 1)                                     # no retries, no other auth styles
        self.assertFalse(an.gemini.auth_failed)                                  # the key itself is fine
        self.assertFalse(an.gemini.available(an.clock() + 300.0))                # 10 min cool-off
        self.assertTrue(an.gemini.available(an.clock() + AN.GEMINI_QUOTA_COOL_S + 1.0))
        self.assertTrue(any("spending cap" in m and "ai.studio/spend" in m for m in logs))

    def test_persistent_outage_gives_up_politely_and_rejoins_later(self):
        http = FakeGemini(script=["offline"] * 3)
        an = analyst(http)
        res = an._startup_probe()
        self.assertEqual((res["ok"], res["error"], len(http.calls)), (False, "offline", 3))
        self.assertTrue(an.gemini_configured)
        self.assertFalse(an.gemini.available(an.clock()))                        # cooling off ...
        self.assertTrue(an.gemini.available(an.clock() + 30.0))                  # ... and back by itself


class SceneReplyTest(unittest.TestCase):
    def test_parse_scene_reply(self):
        r = AN.parse_scene_reply("```json\n" + json.dumps(SCENE_JSON) + "\n```")
        self.assertEqual(r["fence_band"], (0.41, 0.47))
        self.assertEqual([o["slot"] for o in r["obstructions"]], [1, None])      # the broken entry is dropped
        self.assertEqual(r["obstructions"][0]["box"], (0.30, 0.18, 0.36, 0.42))
        self.assertEqual(r["obstructions"][1]["box"], (0.9, 0.1, 0.96, 0.3))     # per-mille -> 0..1
        self.assertEqual([(p["slot"], p["half"], p["shirt"]) for p in r["players"]],
                         [(3, "near", "yellow"), (None, "far", "white"), (None, None, "blue")])
        self.assertEqual((r["kit_audit_ok"], r["kit_note"]), (False, "P1 tag on a fence post"))

    def test_empty_and_garbage(self):
        r = AN.parse_scene_reply('{"fence_occlusion_y_band": null}')
        self.assertEqual((r["fence_band"], r["obstructions"], r["players"]), (None, [], []))
        with self.assertRaises(AN.AnalystError):
            AN.parse_scene_reply("no json here")


class SceneSupervisorTest(unittest.TestCase):
    def setUp(self):
        self.http = FakeGemini()
        self.clock = Clock()
        self.an = analyst(self.http, clock=self.clock, scene=True)
        self.sc = self.an.scene
        self.frame = np.full((360, 640, 3), TURF_BGR, np.uint8)

    def audit(self, meta=None):
        """One worker step with a display loop that answers the frame request at once."""
        self.sc._want = True
        self.an.offer_frame(self.frame, (lambda: meta) if meta is not None else None)
        return self.sc.tick(wait_s=0.0)

    def test_off_by_default(self):
        self.assertIsNone(analyst(FakeGemini()).scene)
        self.assertIsNone(AN.BroadcastAnalyst(api_key="", gemini_key="", env_path=NO_ENV, start=False).state()["scene"])

    def test_offer_frame_costs_nothing_until_a_snapshot_is_due(self):
        self.assertFalse(self.an.offer_frame(self.frame))                        # nobody asked: no copy
        self.assertIsNone(self.sc._frame)
        self.assertIsNone(self.sc.tick(wait_s=0.0))                              # due -> asks the display loop
        self.assertTrue(self.sc._want)
        self.an.offer_frame(self.frame, lambda: {"slot_boxes": {1: [1, 2, 3, 4]}, "tags": ["P1"]})
        self.assertFalse(self.sc._want)
        self.assertIsNot(self.sc._frame[0], self.frame)                          # a private copy

    def test_audit_returns_structured_scene_metadata(self):
        res = self.audit({"slot_boxes": {1: [390.0, 130.0, 450.0, 300.0]}, "tags": ["P1"]})
        self.assertEqual(res["fence_band"], (0.41, 0.47))
        self.assertEqual(res["obstructions"][0]["slot"], 1)
        self.assertEqual(res["slot_boxes"], {1: [390.0, 130.0, 450.0, 300.0]})
        self.assertEqual((res["trigger"], res["source"], res["seq"]), ("periodic", "GEMINI", 1))
        call = self.http.calls[-1]
        self.assertEqual(call["kind"], "scene")
        self.assertIn("gemini-2.5-flash", call["url"])
        self.assertIn("x-goog-api-key", call["headers"])
        self.assertEqual(call["timeout"], AN.SCENE_TIMEOUT_S)
        self.assertEqual(call["body"]["generationConfig"]["responseMimeType"], "application/json")
        self.assertIn("P1", json.dumps(call["body"]["contents"]))                # the tags drawn are told
        # the scene audit doubles as the periodic kit audit
        self.assertEqual((self.an.audit["ok"], self.an.audit["trigger"]), (False, "scene"))
        self.assertIs(self.sc.take(), res)
        self.assertIsNone(self.sc.take())                                        # handed over exactly once
        self.assertEqual(self.an.state()["scene"]["last"]["obstructions"][0], "black fence post with yellow -4 sign")

    def test_cadence_periodic_and_triggered(self):
        self.assertIsNotNone(self.audit())                                       # calibration lock: at once
        self.clock.t += 3.0
        self.sc.request("slot check: P1 static")
        self.assertFalse(self.sc.due(self.clock.t))                              # triggers wait SCENE_MIN_GAP_S
        self.clock.t += 1.5
        self.assertTrue(self.sc.due(self.clock.t))
        self.assertEqual(self.audit()["trigger"], "slot check: P1 static")
        self.clock.t += 9.0
        self.assertFalse(self.sc.due(self.clock.t))                              # no trigger: every ~11 s
        self.clock.t += 2.5
        self.assertTrue(self.sc.due(self.clock.t))
        self.assertTrue(10.0 <= AN.SCENE_INTERVAL_S <= 12.0)
        self.assertEqual(len(self.http.calls), 2)

    def test_failures_never_raise_and_back_off(self):
        self.http.script = ["timeout"]
        self.assertIsNone(self.audit())
        self.assertEqual((self.sc.stats["failed"], self.sc.stats["last_error"]), (1, "timeout"))
        self.assertTrue(self.an.gemini.available(self.clock.t))                  # a slow audit is not a dead cloud
        self.clock.t += 12.0
        self.assertFalse(self.sc.due(self.clock.t))                              # backed off to 22 s
        self.clock.t += 11.0
        self.http.script = ["offline"]
        self.assertIsNone(self.audit())
        self.assertFalse(self.an.gemini.available(self.clock.t))                 # offline: shared cool-off
        self.assertFalse(self.sc.due(self.clock.t + 5.0))

    def test_no_vision_no_audit(self):
        an = analyst(self.http, scene=True, vision=False)
        self.assertFalse(an.scene.due(an.clock()))


class SceneFeedbackTest(unittest.TestCase):
    """Gemini's verdict fed back into the tracker: evict, remember the obstruction, anchor shirts, set the band."""

    def setUp(self):
        self.scene = Scene()
        self.mgr = new_manager(self.scene)
        self.mgr.frame_shape = (H_IMG, W)
        self.post = self.scene.box((1.2, 3.0), 2.2)
        self.now = 1000.0
        for i in range(10):                                                      # P1 sits on the post, P3 is real
            self.now = 1000.0 + i / FPS
            self.put(1, self.post)
            self.put(3, self.scene.box(START[3]))

    def put(self, sid, box, now=None):
        foot = (float(box[0] + box[2]) / 2.0, float(box[3]))
        self.mgr.players[sid].update(box, foot, self.mgr.pixel_to_meters(foot), self.now if now is None else now)

    def feedback(self, **over):
        x1, y1, x2, y2 = self.post
        c3 = self.scene.box(START[3])
        fb = {"fence_band": (0.62, 0.66),
              "obstructions": [{"label": "fence post", "slot": 1,
                                "box": (x1 / W - 0.01, y1 / H_IMG, x2 / W + 0.01, y2 / H_IMG)}],
              "players": [{"slot": 3, "half": "near", "shirt": "yellow",
                           "center": ((c3[0] + c3[2]) / 2 / W, (c3[1] + c3[3]) / 2 / H_IMG)},
                          {"slot": None, "half": "far", "shirt": "red", "center": (0.42, 0.33)}],
              "slot_boxes": {s: [float(v) for v in p.bbox] for s, p in self.mgr.players.items() if p.bbox is not None}}
        fb.update(over)
        return fb

    def test_slot_on_a_reported_obstruction_is_evicted_at_once(self):
        out = self.mgr.apply_scene_feedback(self.feedback(), (H_IMG, W), self.now)
        self.assertEqual(out["evicted"], [1])
        p1 = self.mgr.players[1]
        self.assertIsNone(p1.bbox)
        self.assertFalse(p1.is_active(self.now))
        self.assertFalse(self.mgr.reid.has(1))                                   # the post's "clothing" is forgotten
        self.assertEqual(self.mgr.evictions[-1][1:], (1, "scene audit: fence post"))
        self.assertEqual(len(self.mgr.zones), 1)
        self.assertTrue(self.mgr.players[3].is_active(self.now))                 # the real player is untouched

    def test_a_slot_that_moved_on_since_the_snapshot_is_left_alone(self):
        fb = self.feedback()
        for i in range(12):                                                      # P1 walked 250 px meanwhile
            self.now += 1 / FPS
            self.put(1, self.post + np.array([21.0 * (i + 1), 0, 21.0 * (i + 1), 0], np.float32))
        out = self.mgr.apply_scene_feedback(fb, (H_IMG, W), self.now)
        self.assertEqual(out["evicted"], [])
        self.assertIsNotNone(self.mgr.players[1].bbox)

    def test_shirt_anchor_and_untagged_player_seed(self):
        out = self.mgr.apply_scene_feedback(self.feedback(), (H_IMG, W), self.now)
        self.assertEqual(out["anchors"][3], "yellow")                            # yellow shirt = near player P3
        self.assertEqual(self.mgr.shirt_anchor[3][0], "yellow")
        seeded = [s for s in (1, 2) if out["anchors"].get(s) == "red"]
        self.assertEqual(len(seeded), 1)                                         # the untagged far player seeds a free far slot
        frame = self.scene.render({3: (START[3], KITS[3]), 4: (START[4], KITS[4])})
        sig_y = REID.extract_signature(frame, self.scene.box(START[3]), None, self.scene.H, turf_lab=turf_lab())
        sig_g = REID.extract_signature(frame, self.scene.box(START[4]), None, self.scene.H, turf_lab=turf_lab())
        self.assertLess(self.mgr._anchor_cost(3, {"sig": sig_y}, self.now), 0.03)
        self.assertGreater(self.mgr._anchor_cost(3, {"sig": sig_g}, self.now), 0.08)
        self.assertEqual(self.mgr._anchor_cost(3, {"sig": sig_g}, self.now + 1000.0), 0.0)   # anchors expire

    def test_fence_band_reaches_the_stitcher_and_the_ball_tracker(self):
        ball = E.PadelBallTracker()

        class An:
            scene = None
        link = E.SceneLink(self.mgr, ball, An())
        self.mgr.apply_scene_feedback(self.feedback(), (H_IMG, W), self.now)
        self.assertEqual(self.mgr.fence_source, "gemini")
        np.testing.assert_allclose(self.mgr.fence_band, (0.62 * H_IMG, 0.66 * H_IMG))
        link.tick(None, 0, False)
        self.assertEqual(ball.fence_band, self.mgr.fence_band)

    def test_zone_rejects_a_motionless_detection_but_not_a_passing_player(self):
        self.mgr.apply_scene_feedback(self.feedback(), (H_IMG, W), self.now)
        moving = self.scene.box((1.2, 3.4))                                      # a real player crossing the zone
        base = np.full((H_IMG, W, 3), TURF_BGR, np.uint8)
        for i in range(40):                                                      # 1.6 s of video
            now = self.now + 1.0 + i / FPS
            frame = draw_post(base.copy(), self.post)
            mb = moving + np.array([4.0 * i, 0, 4.0 * i, 0], np.float32)
            cv2.rectangle(frame, (int(mb[0]) + 4, int(mb[1])), (int(mb[2]) - 4, int(mb[3])), (40, 40, 210), -1)
            self.mgr.scene.observe(frame, now)
        cand = lambda b: {"box": tuple(float(v) for v in b), "skel": True}       # noqa: E731
        self.assertEqual(self.mgr._obstruction_reason(cand(self.post), now), "zone")      # even with a "skeleton"
        self.assertIsNone(self.mgr._obstruction_reason(cand(mb), now))


class SceneLinkTest(unittest.TestCase):
    def test_calibration_lock_measures_the_beam_and_asks_for_an_audit(self):
        scene = Scene()
        mgr = new_manager(scene)
        ball = E.PadelBallTracker()
        requests, results = [], []

        class FakeScene:
            def request(self, why):
                requests.append(why)

            def take(self):
                return results.pop(0) if results else None

        class An:
            pass
        an = An()
        an.scene = FakeScene()
        logs = []
        link = E.SceneLink(mgr, ball, an, log_fn=logs.append)
        canvas = np.full((H_IMG, W, 3), TURF_BGR, np.uint8)
        canvas[470:494] = POST_BGR
        self.assertIsNone(link.tick(canvas, 0, False))                           # not confirmed: nothing happens
        self.assertEqual(requests, [])
        link.tick(canvas, 1, True, now=2000.0)
        self.assertEqual(mgr.fence_source, "local")
        self.assertAlmostEqual(mgr.fence_band[0], 470, delta=3)
        self.assertEqual(ball.fence_band, mgr.fence_band)
        self.assertEqual(requests[0], "calibration lock")
        self.assertTrue(any("slot check" in r for r in requests))                # four slots missing: one request
        n = len(requests)
        link.tick(canvas, 1, True, now=2001.0)
        link.tick(canvas, 1, True, now=2002.0)
        self.assertEqual(len(requests), n)                                       # ... not one per tick
        results.append({"fence_band": None, "obstructions": [], "players": [], "trigger": "periodic", "slot_boxes": {}})
        out = link.tick(canvas, 1, True, now=2003.0)
        self.assertEqual((out["evicted"], link.applied), ([], 1))
        self.assertTrue(any("Scene supervisor" in m for m in logs))
        self.assertEqual(link.meta(), {"slot_boxes": {}, "tags": []})


if __name__ == "__main__":
    unittest.main()
