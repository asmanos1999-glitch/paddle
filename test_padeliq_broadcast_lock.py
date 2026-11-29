"""Fast smoke test (< 10 s) of the live BRIO broadcast fixes:
 1. far-court de-mesh + 0.12 / 0.25 zone thresholds   4. real net line = hard world-y 10 m equator
 2. canonical slot side lock (no P1 <-> P2 steal)       5. webcam exposure lock + scene-cut gate
 3. full-body ball mask (shoes never a comet)           6. strict 2v2 presence coasting (4.5 s)
Run:  python -m unittest test_padeliq_broadcast_lock -v
"""
import time
import unittest

import cv2
import numpy as np

import court_geometry_ai as CG
import padeliq_live_stream as E
from test_padeliq_reid import FPS, H_IMG, KITS, START, W, Scene, turf_lab


def new_manager(scene):
    m = E.LiveSlotManager(scene.H)
    m.turf_lab = turf_lab()
    m.frame_shape = (H_IMG, W)
    return m


class FarCourtZoneTest(unittest.TestCase):
    def test_zone_thresholds_far_012_near_025(self):
        det = E.PersonDetector.__new__(E.PersonDetector)
        det.conf, det.far_conf = 0.25, 0.12
        det.far_zone = (150.0, ((0.0, 400.0), (1280.0, 400.0)))
        boxes = np.array([[600, 250, 640, 380],      # far player, bottom above the net line
                          [600, 500, 680, 700],      # near player
                          [700, 500, 780, 700]], np.float32)
        kept, kps = det._zone_filter(boxes, [None, None, None], np.array([0.13, 0.13, 0.30], np.float32))
        self.assertEqual(len(kept), 2)                                  # far 0.13 kept, near 0.13 dropped
        self.assertEqual(kept[0][3], 380)
        self.assertEqual(E.PersonDetector.FAR_CONF, 0.12)
        self.assertEqual(E.PersonDetector.NEAR_CONF_MAX, 0.25)
        self.assertEqual(CG.PoseCourtDetector.DET_FLOOR, 0.12)

    def test_demesh_removes_the_wire_grid_and_only_touches_the_far_band(self):
        img = np.full((720, 1280, 3), (200, 110, 40), np.uint8)
        img[230:380:6, :] = (15, 15, 15)                                # horizontal 1 px wires
        img[230:380, ::7] = (15, 15, 15)                                # vertical 1 px wires
        img[650:700, 300:340] = (255, 255, 255)                         # near-court white patch (must stay)
        t0 = time.perf_counter()
        out = E.PersonDetector.demesh_far_court(img, 120.0, ((0.0, 400.0), (1280.0, 400.0)))
        ms = (time.perf_counter() - t0) * 1000.0
        dark_before = int((img[230:380].max(axis=2) < 60).sum())        # wire pixels (turf is bright in B)
        dark_after = int((out[230:380].max(axis=2) < 60).sum())
        self.assertGreater(dark_before, 20000)
        self.assertLess(dark_after, 0.05 * dark_before)                 # the grid is gone
        self.assertTrue(np.array_equal(out[450:], img[450:]))           # near court untouched
        self.assertLess(ms, 25.0, f"de-mesh {ms:.1f} ms")


class CanonicalSlotTest(unittest.TestCase):
    def setUp(self):
        self.scene = Scene()
        self.mgr = new_manager(self.scene)

    def feed(self, players, now):
        frame = self.scene.render(players)
        self.mgr.update_detections(self.scene.detect(players), now=now, keypoints=None,
                                   frame_shape=frame.shape, frame=frame)

    def test_single_far_right_player_binds_to_p2_never_p1(self):
        now = 1000.0
        for i in range(int(1.0 * FPS)):                                 # P1 alone, far-left, for 1 s
            self.feed({1: ((2.5, 5.0), KITS[1])}, now + i / FPS)
        self.assertIsNotNone(self.mgr.players[1].smoothed_pos_m)
        self.assertIsNone(self.mgr.players[2].smoothed_pos_m)
        t = now + 1.0 + 2.5                                             # gone for 2.5 s (> REACQUIRE_S)
        for i in range(10):                                             # one fresh far-RIGHT player appears
            self.feed({2: ((7.6, 5.5), KITS[2])}, t + i / FPS)
        p1, p2 = self.mgr.players[1], self.mgr.players[2]
        self.assertTrue(p2.is_active(t + 0.4, 0.3), "far-right player must be P2")
        self.assertFalse(p1.is_active(t + 0.4, 0.3), "P1 must not steal the far-right player")
        self.assertGreater(float(p2.smoothed_pos_m[0]), 5.0)

    def test_tracked_pair_keeps_labels_through_a_small_cross(self):
        now = 1000.0
        for i in range(int(2.0 * FPS)):                                 # both near players settle (banks lock)
            self.feed({3: ((2.5, 15.0), KITS[3]), 4: ((7.5, 15.5), KITS[4])}, now + i / FPS)
        t = now + 2.0
        for i in range(int(1.0 * FPS)):                                 # they drift towards each other, no swap
            k = i / FPS
            self.feed({3: ((2.5 + 2.2 * k, 15.0), KITS[3]), 4: ((7.5 - 2.2 * k, 15.5), KITS[4])}, t + k)
        p3, p4 = self.mgr.players[3], self.mgr.players[4]
        self.assertLess(float(p3.smoothed_pos_m[0]), float(p4.smoothed_pos_m[0]))

    def test_four_players_coast_4_5_s_through_a_mesh_dropout(self):
        now = 1000.0

        def four(t, drop=()):                                           # real players shuffle on the spot
            return {s: ((START[s][0] + 0.25 * np.sin(4.0 * t + s), START[s][1] + 0.15 * np.cos(3.0 * t)), KITS[s])
                    for s in (1, 2, 3, 4) if s not in drop}
        for i in range(int(2.0 * FPS)):
            self.feed(four(i / FPS), now + i / FPS)
        self.assertTrue(all(p.coast_s == E.LiveSlotManager.PRESENCE_COAST_S for p in self.mgr.players.values()))
        self.assertEqual(E.LiveSlotManager.PRESENCE_COAST_S, 4.5)
        t = now + 2.0
        for i in range(int(2.0 * FPS)):                                 # the mesh swallows P1 for 2 s
            self.feed(four(2.0 + i / FPS, drop=(1,)), t + i / FPS)
        t2 = t + 2.0
        p1 = self.mgr.players[1]
        drawn = [s for s, p in self.mgr.players.items() if p.bbox is not None and t2 - p.last_seen_time < p.coast_s]
        self.assertEqual(sorted(drawn), [1, 2, 3, 4])                   # never below 4 rings / dots
        b0 = p1.display_bbox(p1.last_seen_time + 1.0)
        b1 = p1.display_bbox(p1.last_seen_time + 4.0)
        self.assertLess(float(np.abs(b1 - b0).max()), 1.0)             # velocity decayed: the box holds still

    def test_commit_with_detections_but_no_assignment_never_crashes(self):
        """Regression: the static-background check sat outside the per-player loop and read an unbound 'cand'
        when every detection was rejected (background-court people) while the 2v2 presence lock was on."""
        now = 1000.0

        def four(t):
            return {s: ((START[s][0] + 0.25 * np.sin(4.0 * t + s), START[s][1] + 0.15 * np.cos(3.0 * t)), KITS[s])
                    for s in (1, 2, 3, 4)}
        for i in range(int(2.0 * FPS)):
            self.feed(four(i / FPS), now + i / FPS)
        self.assertTrue(now + 2.0 < self.mgr._presence_until)
        frame = self.scene.render({})
        bogus = np.array([[5.0, 5.0, 40.0, 60.0]], np.float32)           # a person far outside the court
        self.assertTrue(self.mgr.update_detections(bogus, now=now + 2.0, keypoints=None,
                                                   frame_shape=frame.shape, frame=frame))


class NetEquatorTest(unittest.TestCase):
    def setUp(self):
        self.scene = Scene()
        self.mgr = new_manager(self.scene)

    def test_feet_either_side_of_the_real_net_line_map_to_their_half(self):
        x = 640.0
        net = self.mgr.net_row_real(x)
        self.assertIsNotNone(net)
        above, far = self.mgr.anchored_pos_m((x, net - 4.0))
        below, near = self.mgr.anchored_pos_m((x, net + 4.0))
        self.assertTrue(far and not near)
        self.assertLessEqual(float(above[1]), 9.7)
        self.assertGreaterEqual(float(above[1]), 0.3)
        self.assertGreaterEqual(float(below[1]), 10.3)
        self.assertLessEqual(float(below[1]), 19.7)

    def test_world_y_10_is_anchored_to_the_located_white_tape(self):
        cam = CG.court_camera(self.scene.H, (H_IMG, W))
        self.assertIsNotNone(cam)
        model = self.mgr.net_rows(640.0)[0]
        cam.tape_located = cam.tape_found = True
        cam.tape_offset_px = 14.0                                       # the real net sits 14 px lower than the model
        real = self.mgr.net_row_real(640.0)
        self.assertAlmostEqual(real, model + 14.0, places=3)
        pos, far = self.mgr.anchored_pos_m((640.0, model + 8.0))       # below the model line, above the real one
        self.assertTrue(far)
        self.assertLessEqual(float(pos[1]), 9.7)
        pos2, far2 = self.mgr.anchored_pos_m((640.0, real + 2.0))
        self.assertFalse(far2)
        self.assertGreaterEqual(float(pos2[1]), 10.3)
        self.assertEqual(self.mgr.players[1].y_lim, (0.3, 9.7))
        self.assertEqual(self.mgr.players[4].y_lim, (10.3, 19.7))
        CG._CAMERA_CACHE["key"] = None                                  # do not leak the fake tape into other tests


class BallBodyMaskTest(unittest.TestCase):
    def test_mask_covers_torso_legs_and_shoes_leaving_the_arm_zone(self):
        B = E.PadelBallTracker
        self.assertEqual((B.CORE_W, B.CORE_H, B.CORE_TOP), (0.75, 1.11, -0.06))
        x1, y1, x2, y2 = B._core_rect(np.array([100, 100, 200, 300], np.float32))
        self.assertAlmostEqual(x2 - x1, 75.0)
        self.assertAlmostEqual(y1, 88.0)                                # head included (6 % above the box)
        self.assertAlmostEqual(y2, 310.0)                               # ... down to 105 % (shoes)
        self.assertEqual(B.INBOX_HIDE_FRAMES, 2)

    def test_far_court_player_head_and_racket_motion_is_never_a_comet(self):
        """Behind the mesh the far players are ~70 px tall: a nodding head or a swung racket is a ball-sized
        blob moving at ball speed. Everything within half a body height of a far player is body."""
        scene = Scene()
        ball = E.PadelBallTracker()
        ball.set_geometry(scene.H, (H_IMG, W))
        pos = (3.0, 4.0)                                                 # far court
        for i in range(120):
            t = i / 60.0
            img = scene.render({1: (pos, KITS[1])})
            x1, y1, x2, y2 = [int(v) for v in scene.box(pos)]
            bh = y2 - y1
            hx = int(0.5 * (x1 + x2) + 0.35 * bh * np.sin(11.0 * t))     # racket head sweeping beside the body
            hy = int(y1 - 0.05 * bh + 0.2 * bh * np.cos(11.0 * t))
            cv2.circle(img, (hx, hy), 3, (120, 230, 240), -1)
            ball.update(img, 100.0 + t, player_boxes=[scene.box(pos)])
            self.assertFalse(ball.visible, i)
        self.assertEqual(ball.frames_visible, 0)
        self.assertEqual(ball.FAR_CONFIRM_HITS, 5)

    def test_white_cap_or_sock_flying_through_open_court_is_not_yellow_enough(self):
        """The colour gate: a white / grey blob on a real flight path (no player box near it) is never a ball."""
        scene = Scene()
        ball = E.PadelBallTracker()
        ball.set_geometry(scene.H, (H_IMG, W))
        flight = lambda t: (420.0 + 520.0 * t, 430.0 - 420.0 * t + 520.0 * t * t)
        for i in range(-6, 54):
            t = i / 60.0
            img = scene.render({})
            if i >= 0:
                bx, by = [int(round(v)) for v in flight(t)]
                img[by - 2:by + 2, bx - 2:bx + 2] = (235, 235, 235)       # white, not yellow-green
            ball.update(img, 100.0 + t, player_boxes=[])
            self.assertFalse(ball.visible, i)
        self.assertGreater(ball.chroma_rejects, 20)
        self.assertEqual(E.PadelBallTracker.BALL_CHROMA_MIN, 16.0)

    def test_a_white_shoe_flicking_inside_the_box_is_never_a_comet(self):
        scene = Scene()
        ball = E.PadelBallTracker()
        ball.set_geometry(scene.H, (H_IMG, W))
        rng = np.random.default_rng(1)
        pos = (2.5, 15.0)
        for i in range(90):                                             # 1.5 s of a kicking white shoe
            t = i / 60.0
            img = scene.render({3: (pos, KITS[3])})
            x1, y1, x2, y2 = [int(v) for v in scene.box(pos)]
            bw = x2 - x1
            sx = int(x1 + 0.12 * bw + 28 * abs(np.sin(9.0 * t)))        # the shoe swings across the lower box
            sy = int(y2 - 6 - 14 * abs(np.sin(9.0 * t)))
            cv2.circle(img, (sx, sy), 4, (245, 245, 245), -1)
            img = np.clip(img.astype(np.int16) + rng.normal(0, 2.0, img.shape), 0, 255).astype(np.uint8)
            ball.update(img, 100.0 + t, player_boxes=[scene.box(pos)])
            self.assertFalse(ball.visible, i)
        self.assertEqual(ball.frames_visible, 0)

    def test_yellow_shirt_arm_swing_is_never_a_comet(self):
        """The yellow-kit player's whole box is masked: a yellow sleeve swinging in the racket zone (outside
        the body core) does not start a comet."""
        scene = Scene()
        ball = E.PadelBallTracker()
        ball.set_geometry(scene.H, (H_IMG, W))
        pos = (2.5, 15.0)
        for i in range(90):
            t = i / 60.0
            img = scene.render({3: (pos, KITS[3])})                     # P3 = yellow shirt
            x1, y1, x2, y2 = [int(v) for v in scene.box(pos)]
            bw, bh = x2 - x1, y2 - y1
            ax = int(x2 - 0.02 * bw + 18 * abs(np.sin(7.0 * t)))        # sleeve / racket arm at the box edge
            ay = int(y1 + 0.30 * bh + 22 * np.sin(7.0 * t))
            cv2.circle(img, (ax, ay), 5, (40, 210, 230), -1)             # ball-yellow blob
            ball.update(img, 100.0 + t, player_boxes=[scene.box(pos)])
            self.assertFalse(ball.visible, i)
        self.assertEqual(ball.frames_visible, 0)

    def test_flickering_lamp_is_masked_as_a_hot_spot(self):
        scene = Scene()
        ball = E.PadelBallTracker()
        ball.set_geometry(scene.H, (H_IMG, W))
        rng = np.random.default_rng(5)
        for i in range(100):                                            # 1.7 s of a lamp flickering at ~20 Hz
            t = i / 60.0
            img = scene.render({})
            if (i // 3) % 2 == 0:
                cx = 700 + int(3 * np.sin(5.0 * t))                     # the glow wobbles a few px (PWM beat)
                cv2.circle(img, (cx, 230), 4, (60, 240, 255), -1)
            img[180:280, 650:750] = np.clip(img[180:280, 650:750].astype(np.int16)
                                            + rng.normal(0, 2.0, (100, 100, 3)), 0, 255).astype(np.uint8)
            ball.update(img, 100.0 + t, player_boxes=[])
            self.assertFalse(ball.visible, i)
        b = ball._buf
        self.assertIsNotNone(b["hot"])
        y, x = 230 - ball.roi_rect[1], 700 - ball.roi_rect[0]
        self.assertEqual(int(b["hotm"][y, x]), 0)                        # the lamp pixel is masked out
        self.assertEqual(ball.FAR_CONFIRM_HITS, 5)
        self.assertIsNotNone(ball.net_row)


class LiveWebcamLockTest(unittest.TestCase):
    def test_exposure_lock_silences_the_guard_until_e_is_pressed(self):
        cam = E.ThreadedLiveCamera.__new__(E.ThreadedLiveCamera)
        cam.kind, cam.exposure_guard, cam.exposure_mode = "webcam", True, "auto"
        cam.exposure_guarded = cam.exposure_locked = cam._exp_dirty = False
        cam._slow_since, cam._connected_at = None, time.time() - 30.0
        cam._fps_base, cam.measured_fps = 60.0, 22.0                   # a dim-light collapse that stays
        cam.lock_exposure("court calibration confirmed")
        now = time.time()
        for dt in (0.0, 1.0, 2.5, 4.0):
            cam._guard_tick(now + dt)
        self.assertEqual(cam.exposure_mode, "auto")                     # no mid-match shutter change
        self.assertFalse(cam.exposure_guarded)
        cam.set_exposure_mode("sport")                                  # [E] still works for the operator
        self.assertEqual(cam.exposure_mode, "sport")
        self.assertTrue(cam.exposure_locked)

    def test_scene_cut_recalibration_is_disabled_on_a_confirmed_live_webcam(self):
        s = E.LiveSession.__new__(E.LiveSession)
        s.spec = E.SourceSpec(1, "webcam", "WEBCAM 1: Logitech BRIO", [])
        s.review = E.CalibrationReview()
        s._scene_cut_gate_logged = False
        self.assertFalse(s.scene_cut_disabled())                        # still calibrating: cuts matter
        s.review.state = "confirmed"
        self.assertTrue(s.scene_cut_disabled())
        s.spec = E.SourceSpec("x.mp4", "file", "FILE", [])
        self.assertFalse(s.scene_cut_disabled())                        # replays keep the detector


class LostBallScoreTest(unittest.TestCase):
    def test_a_ball_lost_behind_the_far_mesh_awards_no_automatic_point(self):
        import padeliq_score as SC
        e, t0, shots = SC.PadelScoreEngine(), 1000.0, 0

        def tick(pos, seconds, hit_by=None, visible=True):
            nonlocal t0, shots
            ev = None
            for i in range(int(round(seconds * 30))):
                if hit_by and i == 0:
                    shots += 1
                ev = ev or e.update(t0, visible, pos if visible else None, shots, hitter=hit_by if i == 0 else None)
                t0 += 1 / 30.0
            return ev
        tick((5.0, 16.0), 0.3)
        tick((5.0, 16.0), 0.2, hit_by="B")                              # near player hits deep
        tick((5.0, 7.0), 0.3)                                            # ball seen briefly in the far half ...
        ev = tick(None, 3.0, visible=False)                              # ... then swallowed by the wire mesh
        self.assertIsNone(ev)                                            # no "no return from TEAM A" point
        self.assertEqual(e.total, {"A": 0, "B": 0})
        self.assertFalse(e.rally_active)                                 # the rally is closed quietly
        self.assertEqual(SC.PadelScoreEngine.LOST_FAR_S, 1.0)

    def test_a_ball_last_seen_leaving_the_near_half_awards_no_point_against_the_far_team(self):
        import padeliq_score as SC
        e, t0, shots = SC.PadelScoreEngine(), 1000.0, 0

        def tick(pos, seconds, hit_by=None, visible=True):
            nonlocal t0, shots
            ev = None
            for i in range(int(round(seconds * 30))):
                if hit_by and i == 0:
                    shots += 1
                ev = ev or e.update(t0, visible, pos if visible else None, shots, hitter=hit_by if i == 0 else None)
                t0 += 1 / 30.0
            return ev
        tick((5.0, 16.0), 0.3)
        tick((5.0, 16.0), 0.2, hit_by="B")                              # B hits deep ...
        tick((5.0, 12.0), 0.2)                                           # ... last seen still in the near half
        ev = tick(None, 3.0, visible=False)                              # never seen in the far half
        self.assertIsNone(ev)
        self.assertEqual(e.total, {"A": 0, "B": 0})
        tick((5.0, 16.0), 0.3, hit_by="A")                               # a ball visibly dying in the near half ...
        ev = tick((5.0, 16.0), 2.6)
        self.assertEqual(ev["team"], "A")                                # ... is a point against the near team


class BallRefereeTest(unittest.TestCase):
    """The cloud ball referee (Gemini / OpenAI) sees each new track once; "not the ball" drops the track and
    masks the spot, "ball in play" is only a badge. The cloud is stubbed."""

    def fly(self, ball, scene, verdict_at=None, audit=None):
        flight = lambda t: (420.0 + 520.0 * t, 430.0 - 420.0 * t + 520.0 * t * t)
        pos = (2.5, 15.0)
        seen, after = 0, 0
        self.verdict_i, self.vis_after = None, []
        for i in range(-6, 54):
            t = i / 60.0
            img = scene.render({3: (pos, KITS[3])})
            if i >= 0:
                bx, by = [int(round(v)) for v in flight(t)]
                img[by - 2:by + 2, bx - 2:bx + 2] = (150, 235, 235)
            now = 100.0 + t
            ball.update(img, now, player_boxes=[scene.box(pos)])
            if audit is not None:
                audit.apply(ball, now)
                if audit.offer(img, ball, now):
                    audit._work_once()                                   # synchronous stub call
                    self.verdict_i = i
            if self.verdict_i is not None and 1 <= i - self.verdict_i <= 3:
                self.vis_after.append(bool(ball.visible))                # the frames right after the verdict
            if ball.visible:
                seen += 1
                if verdict_at is not None and i >= verdict_at:
                    after += 1
        return seen, after

    def make(self, reply):
        scene = Scene()
        ball = E.PadelBallTracker()
        ball.set_geometry(scene.H, (H_IMG, W))
        audit = E.BallAudit(None, ball, log_fn=None, start=False)
        audit.enabled = lambda now: True
        audit._ask = lambda facts, jpeg, now: ("STUB", reply)
        return scene, ball, audit

    def test_not_the_ball_drops_the_track_and_masks_the_spot(self):
        scene, ball, audit = self.make({"ball_in_play": False, "what": "lamp reflection", "confidence": 0.9})
        seen, _ = self.fly(ball, scene, audit=audit)
        self.assertEqual(audit.stats["requests"], 1)
        self.assertEqual(audit.stats["rejected"], 1)
        self.assertEqual(ball.ai_rejects, 1)
        self.assertIn(False, self.vis_after)                             # the comet is gone right after the verdict
        self.assertGreaterEqual(len(ball.no_ball_zones), 1)
        self.assertGreater(ball.track_id, 1)                             # (the synthetic "lamp" flies on: re-acquired as a NEW track)
        self.assertEqual(ball.ai_verdict["what"], "lamp reflection")

    def test_ball_in_play_is_confirmed_and_keeps_flying(self):
        scene, ball, audit = self.make({"ball_in_play": True, "what": "padel ball", "confidence": 0.95})
        seen, _ = self.fly(ball, scene, audit=audit)
        self.assertGreaterEqual(seen, 40)
        self.assertEqual(audit.stats["confirmed"], 1)
        self.assertEqual(audit.stats["requests"], 1)                     # one audit per track
        self.assertTrue(ball.ai_verdict["ok"])

    def test_floor_or_nothing_verdict_is_unclear_and_does_not_act(self):
        scene, ball, audit = self.make({"ball_in_play": False, "what": "court floor", "ball_probability": 0.0})
        seen, _ = self.fly(ball, scene, audit=audit)
        self.assertGreaterEqual(seen, 40)                                # the model saw nothing: the track lives on
        self.assertEqual(ball.ai_rejects, 0)
        self.assertEqual(audit.stats.get("unclear"), 1)

    def test_low_confidence_rejection_does_not_act(self):
        scene, ball, audit = self.make({"ball_in_play": False, "what": "unsure", "ball_probability": 0.45})
        seen, _ = self.fly(ball, scene, audit=audit)
        self.assertGreaterEqual(seen, 40)
        self.assertEqual(ball.ai_rejects, 0)

    def test_rejected_track_that_started_a_rally_voids_it(self):
        import padeliq_score as SC
        scene, ball, audit = self.make({"ball_in_play": False, "what": "player's shoe", "ball_probability": 0.0})
        score = SC.PadelScoreEngine()
        score.update(99.0, False, None, 0)                               # prime: the shot counter starts at 0
        voided = []
        def on_reject(v):
            if score.rally_active and score.rally_started >= ball.track_since - 0.5:
                voided.append(score.void_rally(reason=v["what"]))
        audit.on_reject = on_reject
        flight = lambda t: (420.0 + 520.0 * t, 430.0 - 420.0 * t + 520.0 * t * t)
        pos = (2.5, 15.0)
        for i in range(-6, 40):
            t = i / 60.0
            img = scene.render({3: (pos, KITS[3])})
            if i >= 0:
                bx, by = [int(round(v)) for v in flight(t)]
                img[by - 2:by + 2, bx - 2:bx + 2] = (150, 235, 235)
            now = 100.0 + t
            ball.update(img, now, player_boxes=[scene.box(pos)])
            if ball.visible and not score.rally_active:
                score.update(now, True, (5.0, 16.0), 1)                  # the junk track "hit": a rally opens
            audit.apply(ball, now)
            if audit.offer(img, ball, now):
                audit._work_once()
        self.assertEqual(voided, [True])
        self.assertFalse(score.rally_active)
        self.assertEqual(score.total, {"A": 0, "B": 0})

    def test_no_hypothesis_is_born_above_the_far_baseline(self):
        scene = Scene()
        ball = E.PadelBallTracker()
        ball.set_geometry(scene.H, (H_IMG, W))
        self.assertIsNotNone(ball.far_row)
        y = ball.far_row - 30.0                                          # the adjacent court behind the glass
        for i in range(60):
            t = i / 60.0
            img = scene.render({})
            bx = int(500 + 500 * t)
            img[int(y) - 2:int(y) + 2, bx - 2:bx + 2] = (150, 235, 235)   # a "ball" crossing up there
            ball.update(img, 100.0 + t, player_boxes=[])
            self.assertFalse(ball.visible, i)
        self.assertEqual(ball.frames_visible, 0)

    def test_parse_is_tolerant(self):
        self.assertEqual(E.BallAudit.parse({"ball_in_play": "yes", "confidence": "0.8", "what": "ball"}), (True, "ball", 0.8))
        self.assertEqual(E.BallAudit.parse({})[0], False)
        self.assertEqual(E.BallAudit.parse({"ball_in_play": True, "what": "player's shoe", "confidence": 0.0}), (True, "player's shoe", 0.0))
        self.assertAlmostEqual(E.BallAudit.parse({"ball_in_play": False, "what": "hand", "confidence": 0.9})[2], 0.1)
        self.assertEqual(E.BallAudit.parse({"ball_in_play": True, "what": "shoe", "ball_probability": 0.05})[0], False)


class WeakLockGuardTest(unittest.TestCase):
    """A weak auto lock (< 90 %, oblique / low-baseline) never runs the match: the saved strong calibration of
    the same camera is restored, or the court is re-scanned and the best scan kept."""
    GOOD = np.array([[340, 150], [940, 150], [1240, 700], [40, 700]], np.float32)
    WEAK = np.array([[150, 318], [631, 327], [2219, 675], [-1596, 1187]], np.float32)

    def session(self, tmpdir):
        import os
        s = E.LiveSession.__new__(E.LiveSession)
        s.spec = E.SourceSpec(1, "webcam", "WEBCAM 1", [])
        s.review = E.CalibrationReview()
        s.canvas_shape = (720, 1280)
        s.save_path = os.path.join(tmpdir, "live_court_calibration.json")
        s._guard_version, s._weak_best, s._weak_rescans = -1, None, 0
        s.rescans = 0
        s.start_auto_calibration = lambda seed_frame=None: setattr(s, "rescans", s.rescans + 1)
        return s

    def weak_review(self, s, conf=84.9):
        rv = s.review
        with rv.lock:
            rv.frame_shape = (720, 1280)
            rv._set_corners(self.WEAK)
            rv.info = {"confidence_pct": conf, "angle": "Oblique", "solver_mode": "low_baseline"}
            rv.state, rv.review_since = "review", time.time()

    def test_saved_strong_calibration_beats_a_weak_scan(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            s = self.session(d)
            E.save_calibration(s.save_path, self.GOOD, (720, 1280, 3),
                               extra={"confidence_pct": 96.4, "angle": "Elevated", "source_label": "WEBCAM 1"})
            self.weak_review(s)
            s._guard_weak_lock()
            self.assertEqual(s.review.state, "confirmed")
            self.assertTrue(np.allclose(s.review.corners, self.GOOD))
            self.assertIn("restored", s.review.confirmed_by)
            self.assertEqual(s.rescans, 0)
            # ... and a weak auto result never overwrites the strong file
            s.corners = self.WEAK
            s.review.info = {"confidence_pct": 84.9, "angle": "Oblique"}
            s.review.confirmed_by = "auto (no input for 3 s)"
            s.save_confirmed((720, 1280))
            self.assertAlmostEqual(s._read_saved_calibration()[2], 96.4)

    def test_without_a_saved_lock_the_court_is_rescanned_and_the_best_scan_kept(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            s = self.session(d)
            self.weak_review(s, 84.9)
            s._guard_weak_lock()
            self.assertEqual(s.rescans, 1)                               # first weak scan -> re-scan
            self.weak_review(s, 88.0)
            s._guard_weak_lock()
            self.assertEqual(s.rescans, 2)
            self.weak_review(s, 80.0)                                    # third scan is worse ...
            s._guard_weak_lock()
            self.assertEqual(s.rescans, 2)                               # ... no more re-scans
            self.assertEqual(s.review.state, "review")                   # auto-confirms normally from here
            self.assertAlmostEqual(float(s.review.info["confidence_pct"]), 88.0)   # the best scan is kept

    def test_a_strong_scan_passes_untouched(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            s = self.session(d)
            rv = s.review
            with rv.lock:
                rv.frame_shape = (720, 1280)
                rv._set_corners(self.GOOD)
                rv.info = {"confidence_pct": 96.4, "angle": "Elevated"}
                rv.state, rv.review_since = "review", time.time()
            s._guard_weak_lock()
            self.assertEqual(rv.state, "review")
            self.assertEqual(s.rescans, 0)


class FarRingPlacementTest(unittest.TestCase):
    """Elevated camera: a far player's ring sits under his feet; only feet hidden inside the net band are
    pushed below the white tape."""
    def test_far_ring_stays_under_feet_seen_over_the_net(self):
        scene = Scene()
        cam = CG.court_camera(scene.H, (H_IMG, W))
        self.assertIsNotNone(cam)
        x = 640.0
        edge, floor = cam.tape_bottom_y(x), cam.net_floor_y(x)
        self.assertLess(edge, floor)
        foot_far = (x, edge - cam.tape_thickness_px - 40.0)              # mid far court, seen over the net
        self.assertEqual(E.far_ring_floor_y(cam, foot_far, 6.0, 1.0), foot_far[1])
        foot_band = (x, 0.5 * (edge + floor))                             # feet hidden inside the net band
        y = E.far_ring_floor_y(cam, foot_band, 6.0, 1.0)
        self.assertGreaterEqual(y, foot_band[1])
        self.assertLess(y, floor)
        CG._CAMERA_CACHE["key"] = None


class LanPortalTest(unittest.TestCase):
    """The live HUD served on the LAN: page, snapshot, state and the MJPEG stream (newest frame, no backlog)."""
    def test_friendly_name_is_answered_by_the_built_in_mdns_responder(self):
        import socket, struct
        import padeliq_portal as PORTAL
        a = PORTAL.NameAnnouncer("ovanya", "192.0.2.10", 8000, start=False)
        self.assertEqual(a.url, "http://ovanya.local:8000/")
        q = struct.pack(">HHHHHH", 0x1234, 0, 1, 0, 0, 0) + b"\x06ovanya\x05local\x00" + struct.pack(">HH", 1, 1)
        reply, dest = a.handle(q, ("192.0.2.77", 5353))              # multicast query -> multicast answer, id 0
        self.assertEqual(dest, ("224.0.0.251", 5353))
        self.assertEqual(reply[:2], b"\x00\x00")
        self.assertEqual(reply[-4:], socket.inet_aton("192.0.2.10"))
        reply2, dest2 = a.handle(q, ("192.0.2.77", 40000))           # legacy unicast query -> unicast, same id
        self.assertEqual((dest2, reply2[:2]), (("192.0.2.77", 40000), b"\x12\x34"))
        other = struct.pack(">HHHHHH", 1, 0, 1, 0, 0, 0) + b"\x05other\x05local\x00" + struct.pack(">HH", 1, 1)
        self.assertIsNone(a.handle(other, ("192.0.2.77", 5353)))     # somebody else's name: silence
        self.assertIsNone(a.handle(reply, ("192.0.2.77", 5353)))     # a response packet: silence
        a.close()

    def test_page_snapshot_state_and_stream(self):
        import http.client, json
        import padeliq_portal as PORTAL
        p = PORTAL.HudPortal(port=0, lan_ip="127.0.0.1", log_fn=None)
        try:
            img = np.zeros((360, 640, 3), np.uint8)
            img[:] = (40, 120, 200)
            self.assertTrue(p.publish(img))
            self.assertIsNotNone(p.latest_jpeg(timeout=2.0))
            c = http.client.HTTPConnection("127.0.0.1", p.port, timeout=3)
            c.request("GET", "/")
            r = c.getresponse()
            body = r.read()
            self.assertEqual(r.status, 200)
            self.assertIn(b"stream.mjpg", body)
            self.assertIn(b"requestFullscreen", body)
            c.request("GET", "/snapshot.jpg")
            r = c.getresponse()
            data = r.read()
            self.assertEqual((r.status, data[:2]), (200, b"\xff\xd8"))
            c.request("GET", "/api/state")
            r = c.getresponse()
            st = json.loads(r.read())
            self.assertEqual((st["width"], st["height"]), (640, 360))
            self.assertGreaterEqual(st["frame_id"], 1)
            c.close()
            c2 = http.client.HTTPConnection("127.0.0.1", p.port, timeout=3)
            c2.request("GET", "/stream.mjpg")
            r2 = c2.getresponse()
            self.assertIn("multipart/x-mixed-replace", r2.getheader("Content-Type"))
            head = r2.fp.read(len(PORTAL.BOUNDARY) + 2)
            self.assertEqual(head, b"--" + PORTAL.BOUNDARY)
            time.sleep(0.05)
            self.assertTrue(p.publish(img, force=True))                  # a second frame reaches the viewer
            self.assertFalse(p.publish(img))                             # rate-limited right after a publish
            time.sleep(0.3)
            self.assertGreaterEqual(p.state()["viewers"], 1)
            c2.close()
        finally:
            p.stop()


if __name__ == "__main__":
    unittest.main(verbosity=2)
