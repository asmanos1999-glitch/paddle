# -*- coding: utf-8 -*-
"""Unit tests: clothing / body appearance Re-ID and the strict 4-player slot lock.

    python -m unittest test_padeliq_reid -v

A synthetic 1280 x 720 court (known homography) is rendered with four players in distinct kits. Each frame the
"detector" returns their boxes with pixel jitter; while two teammates overlap in the image it returns ONE merged
box, exactly like YOLO does during an occlusion. The tests then check which real player every slot follows.
"""
import unittest

import cv2
import numpy as np

import court_geometry_ai as CG
import padeliq_live_stream as E
import padeliq_reid as REID

W, H_IMG = 1280, 720
FPS = 25.0
TURF_BGR = (200, 110, 40)
SKIN_BGR = (140, 170, 215)
CORNERS = np.array([[340, 150], [940, 150], [1240, 700], [40, 700]], np.float32)     # TL, TR, BR, BL
#        slot: (shirt BGR, shorts BGR)
KITS = {1: ((40, 40, 210), (235, 235, 235)),      # P1 red shirt, white shorts
        2: ((200, 90, 30), (25, 25, 25)),         # P2 blue shirt, black shorts
        3: ((40, 210, 230), (30, 30, 30)),        # P3 yellow shirt, black shorts
        4: ((60, 170, 60), (240, 240, 240))}      # P4 green shirt, white shorts
START = {1: (2.5, 5.0), 2: (7.5, 6.0), 3: (2.5, 14.5), 4: (7.5, 15.5)}


def turf_lab():
    px = np.array([[TURF_BGR]], np.uint8)
    return cv2.cvtColor(px, cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)


class Scene:
    """Synthetic court: court position (m) -> image box, rendering and a detector with occlusion merging."""

    def __init__(self, seed=7):
        self.H = E.compute_homography(CORNERS)
        self.H_c2i = CG.invert_homography_c2i(self.H)
        self.rng = np.random.default_rng(seed)

    def box(self, pos_m, height_m=1.8):
        fx, fy = CG.project_pts(self.H_c2i, [[float(pos_m[0]), float(pos_m[1])]])[0]
        g = CG.project_pts(self.H, [[fx, fy], [fx + 1.0, fy]])
        px_per_m = 1.0 / max(1e-6, float(np.linalg.norm(g[1] - g[0])))
        bh = height_m * px_per_m
        bw = 0.36 * bh
        return np.array([fx - bw / 2, fy - bh, fx + bw / 2, fy], np.float32)

    def render(self, players):
        """players: {key: (pos_m, kit)}; far players first, nearer ones painted over them."""
        img = np.full((H_IMG, W, 3), TURF_BGR, np.uint8)
        for key in sorted(players, key=lambda k: players[k][0][1]):
            pos, (shirt, shorts) = players[key]
            x1, y1, x2, y2 = self.box(pos)
            bw, bh = x2 - x1, y2 - y1
            xa, xb = int(round(x1 + 0.12 * bw)), int(round(x2 - 0.12 * bw))
            for f0, f1, col in ((0.0, 0.18, SKIN_BGR), (0.18, 0.52, shirt), (0.52, 0.78, shorts), (0.78, 1.0, SKIN_BGR)):
                cv2.rectangle(img, (xa, int(round(y1 + f0 * bh))), (xb, int(round(y1 + f1 * bh)) - 1), col, -1)
        return img

    def detect(self, players, jitter_px=1.5, drop=()):
        """Boxes the detector would return: jittered, and ONE union box for teammates that overlap (IoU > 0.3)."""
        keys = [k for k in players if k not in drop]
        boxes = {k: self.box(players[k][0]) for k in keys}
        merged, used = [], set()
        for i, a in enumerate(keys):
            if a in used:
                continue
            b = next((k for k in keys[i + 1:] if k not in used and REID.box_iou(boxes[a], boxes[k]) > 0.3), None)
            if b is None:
                merged.append(boxes[a])
            else:
                used.add(b)
                merged.append(np.array([min(boxes[a][0], boxes[b][0]), min(boxes[a][1], boxes[b][1]),
                                        max(boxes[a][2], boxes[b][2]), max(boxes[a][3], boxes[b][3])], np.float32))
        out = np.array(merged, np.float32).reshape(-1, 4)
        out = out[self.rng.permutation(len(out))]             # detector order is arbitrary
        return out + self.rng.normal(0.0, jitter_px, out.shape).astype(np.float32)


def lerp_path(a, b, t0, t1):
    def f(t):
        k = float(np.clip((t - t0) / (t1 - t0), 0.0, 1.0))
        k = k * k * (3 - 2 * k)                            # ease in / out like a real run
        return (a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k)
    return f


def cross_paths():
    """Both pairs switch left / right sides between t = 1 s and t = 3.5 s (they pass through each other)."""
    return {s: lerp_path(START[s], (START[E.TEAMMATE[s]][0], START[s][1]), 1.0, 3.5) for s in START}


def meet_and_return_paths():
    """Teammates run to the middle, overlap, and go back to their own side (kinematics alone would cross them)."""
    paths = {}
    for s in START:
        mid = (5.0 + (0.15 if START[s][0] > 5 else -0.15), START[s][1])
        out, back = lerp_path(START[s], mid, 1.0, 2.2), lerp_path(mid, START[s], 2.6, 3.8)
        paths[s] = (lambda t, out=out, back=back: out(t) if t < 2.4 else back(t))
    return paths


def run(paths, seconds=5.0, use_reid=True, blackout=None, seed=7):
    """Play a scenario. Returns (manager, swaps, frames each slot was on its own player, frames tracked).

    A slot counts as swapped in a frame when its box is on the TEAMMATE while the two are clearly apart."""
    scene = Scene(seed)
    mgr = E.LiveSlotManager(scene.H, use_reid=use_reid)
    mgr.set_homography(scene.H, turf_lab=turf_lab())
    swaps = {s: 0 for s in START}
    own = {s: 0 for s in START}
    seen = {s: 0 for s in START}
    for i in range(int(seconds * FPS)):
        t = i / FPS
        now = 1000.0 + t
        players = {s: (paths[s](t), KITS[s]) for s in START}
        frame = scene.render(players)
        hidden = blackout is not None and blackout[0] <= t < blackout[1]
        boxes = np.zeros((0, 4), np.float32) if hidden else scene.detect(players)
        mgr.update_detections(boxes, now=now, keypoints=None, frame_shape=None, frame=frame)
        truth = {s: scene.box(players[s][0]) for s in START}
        for s, p in mgr.players.items():
            if p.last_seen_time != now:
                continue
            seen[s] += 1
            mate = E.TEAMMATE[s]
            cx = (p.bbox[0] + p.bbox[2]) / 2.0
            d_own = abs(cx - (truth[s][0] + truth[s][2]) / 2.0)
            d_mate = abs(cx - (truth[mate][0] + truth[mate][2]) / 2.0)
            if REID.box_iou(truth[s], truth[mate]) > 0.0:
                continue                                    # overlapping in the image: one merged box, no verdict
            if d_own <= d_mate:
                own[s] += 1
            else:
                swaps[s] += 1
    return mgr, swaps, own, seen


class AppearanceSignatureTest(unittest.TestCase):
    def setUp(self):
        self.scene = Scene()
        self.players = {s: (START[s], KITS[s]) for s in START}
        self.frame = self.scene.render(self.players)

    def sig(self, s, frame=None, pos=None):
        box = self.scene.box(START[s] if pos is None else pos)
        return REID.extract_signature(self.frame if frame is None else frame, box, None, self.scene.H,
                                      turf_lab=turf_lab())

    def test_zones_follow_the_spec(self):
        self.assertEqual(REID.TORSO_ZONE, (0.20, 0.52, 0.25, 0.75))
        self.assertEqual(REID.LEGS_ZONE, (0.52, 0.78, 0.25, 0.75))

    def test_signature_has_shirt_shorts_and_stature(self):
        sig = self.sig(1)
        for key in ("torso_hs", "torso_lab", "legs_hs", "legs_lab"):
            self.assertAlmostEqual(float(sig[key].sum()), 1.0, places=4)
        self.assertGreater(sig["shirt_lab"][1], 150)                 # red shirt: high a*
        self.assertGreater(sig["shorts_lab"][0], 200)                # white shorts: high L
        self.assertGreater(sig["contrast"], 0.2)                     # shorts brighter than the shirt
        self.assertAlmostEqual(sig["height_m"], 1.8, delta=0.15)     # perspective-normalised stature

    def test_stature_is_perspective_normalised(self):
        """The same 1.8 m player measures the same height at the far baseline and right at the camera."""
        far = self.sig(1)
        players = dict(self.players)
        players[1] = ((2.5, 18.0), KITS[1])
        near = self.sig(1, frame=self.scene.render({1: players[1]}), pos=(2.5, 18.0))
        self.assertAlmostEqual(far["height_m"], near["height_m"], delta=0.12)
        self.assertLess(REID.stature_distance(far, near), 0.35)

    def test_same_kit_is_close_and_other_kits_are_far(self):
        sigs = {s: self.sig(s) for s in START}
        moved = dict(self.players)
        moved[1] = ((6.0, 7.5), KITS[1])
        again = self.sig(1, frame=self.scene.render(moved), pos=(6.0, 7.5))
        self.assertLess(REID.appearance_distance(sigs[1], again), 0.15)
        for a, b in ((1, 2), (3, 4), (1, 3), (2, 4)):
            self.assertGreater(REID.appearance_distance(sigs[a], sigs[b]), 0.45, f"P{a} vs P{b}")

    def test_weights_follow_the_spec(self):
        reid = REID.PlayerAppearanceReID()
        self.assertEqual(reid.weights(crossing=False), (0.45, 0.45, 0.10))
        self.assertEqual(reid.weights(crossing=True)[1], 0.75)
        self.assertEqual(reid.EMA_ALPHA, 0.08)
        self.assertEqual(reid.ISOLATION_M, 1.5)
        self.assertEqual(reid.CROSS_M, 1.4)

    def test_bank_only_learns_from_isolated_players(self):
        reid = REID.PlayerAppearanceReID()
        s1, s2 = self.sig(1), self.sig(2)
        self.assertTrue(reid.update(1, s1, isolated=True, mate=2))
        self.assertFalse(reid.update(1, s2, isolated=False, mate=2))     # crossing: frozen
        for _ in range(6):
            reid.update(1, s1, isolated=True, mate=2)
            reid.update(2, s2, isolated=True, mate=1)
        self.assertFalse(reid.update(1, s2, isolated=True, mate=2))      # looks like the teammate: refused
        self.assertLess(reid.appearance_cost(1, s1), 0.1)
        self.assertGreater(reid.appearance_cost(1, s2), 0.45)


class TeammateCrossingTest(unittest.TestCase):
    """P1 / P2 and P3 / P4 keep their IDs with zero swaps when the teammates cross paths."""

    def assert_no_swaps(self, mgr, swaps, own, seen):
        self.assertEqual(swaps, {1: 0, 2: 0, 3: 0, 4: 0}, f"ID swaps per slot: {swaps}")
        for s in START:
            self.assertGreater(seen[s], 60, f"P{s} was hardly tracked ({seen[s]} frames)")
            self.assertGreater(own[s], 50, f"P{s} followed its own player in only {own[s]} frames")

    def test_slots_are_seeded_far_pair_then_near_pair(self):
        mgr, _, _, _ = run({s: (lambda t, s=s: START[s]) for s in START}, seconds=1.0)
        for s in START:
            self.assertEqual(mgr.players[s].team, "A" if s in (1, 2) else "B")
            self.assertAlmostEqual(float(mgr.players[s].smoothed_pos_m[0]), START[s][0], delta=0.6)
            self.assertEqual(float(mgr.players[s].smoothed_pos_m[1]) < E.NET_Y_M, s in E.FAR_SLOTS)

    def test_teammates_switch_sides_zero_id_swaps(self):
        mgr, swaps, own, seen = run(cross_paths())
        self.assert_no_swaps(mgr, swaps, own, seen)
        for s in START:                                      # every slot ended on the OTHER side with its player
            self.assertAlmostEqual(float(mgr.players[s].smoothed_pos_m[0]), START[E.TEAMMATE[s]][0], delta=0.8)
            self.assertLess(mgr.reid.appearance_cost(s, mgr.players[s].sig), 0.2)
            self.assertGreater(mgr.reid.appearance_cost(E.TEAMMATE[s], mgr.players[s].sig), 0.45)

    def test_teammates_meet_and_return_zero_id_swaps(self):
        mgr, swaps, own, seen = run(meet_and_return_paths())
        self.assert_no_swaps(mgr, swaps, own, seen)
        for s in START:
            self.assertAlmostEqual(float(mgr.players[s].smoothed_pos_m[0]), START[s][0], delta=0.8)

    def test_crossing_hidden_behind_an_occlusion_zero_id_swaps(self):
        """No detections at all for 0.9 s in the middle of the side switch (wire mesh / camera cut): the players
        re-appear on swapped sides and only the clothing can say who is who."""
        mgr, swaps, own, seen = run(cross_paths(), blackout=(1.9, 2.8))
        self.assert_no_swaps(mgr, swaps, own, seen)

    def test_side_switch_completely_out_of_view_zero_id_swaps(self):
        """The players are lost while standing still and come back 3 s later on swapped sides."""
        mgr, swaps, own, seen = run(cross_paths(), blackout=(0.6, 3.7))
        self.assertEqual(swaps, {1: 0, 2: 0, 3: 0, 4: 0})
        for s in START:
            self.assertGreater(own[s], 40)
            self.assertAlmostEqual(float(mgr.players[s].smoothed_pos_m[0]), START[E.TEAMMATE[s]][0], delta=0.8)

    def test_several_seeds_zero_id_swaps(self):
        for seed in (1, 2, 3, 4, 5):
            for paths, blackout in ((cross_paths(), None), (meet_and_return_paths(), None),
                                    (cross_paths(), (1.9, 2.8)), (meet_and_return_paths(), (1.7, 2.9))):
                _, swaps, _, _ = run(paths, seed=seed, blackout=blackout)
                self.assertEqual(sum(swaps.values()), 0, f"seed {seed} blackout {blackout}: {swaps}")

    def test_position_only_tracking_does_swap(self):
        """Control: the same hidden crossings WITHOUT the appearance Re-ID lose the identities, so the tests
        above really measure the clothing signature and not just the Kalman filter."""
        for blackout in ((1.9, 2.8), (0.6, 3.7)):
            _, swaps, _, _ = run(cross_paths(), blackout=blackout, use_reid=False)
            self.assertGreater(sum(swaps.values()), 0, f"blackout {blackout}")

    def test_crossing_protection_switches_on_and_off(self):
        scene = Scene()
        mgr = E.LiveSlotManager(scene.H)
        mgr.set_homography(scene.H, turf_lab=turf_lab())
        paths = cross_paths()
        flags = []
        for i in range(int(5.0 * FPS)):
            t = i / FPS
            players = {s: (paths[s](t), KITS[s]) for s in START}
            mgr.update_detections(scene.detect(players), now=1000.0 + t, frame=scene.render(players))
            flags.append((t, mgr.crossing["A"], mgr.crossing["B"]))
        self.assertFalse(any(a or b for t, a, b in flags if t < 0.8))          # apart: 45 / 45 / 10
        self.assertTrue(any(a for t, a, b in flags if 1.8 < t < 2.8))          # crossing: clothing 75 %
        self.assertTrue(any(b for t, a, b in flags if 1.8 < t < 2.8))
        self.assertFalse(flags[-1][1] or flags[-1][2])                         # separated again


class StrictFourPlayerLockTest(unittest.TestCase):
    def setUp(self):
        self.scene = Scene()
        self.mgr = E.LiveSlotManager(self.scene.H)
        self.mgr.set_homography(self.scene.H, turf_lab=turf_lab())

    def feed(self, positions, now, kits=None):
        players = {k: (pos, (kits or {}).get(k, KITS.get(k, KITS[1]))) for k, pos in positions.items()}
        boxes = np.array([self.scene.box(p[0]) for p in players.values()], np.float32).reshape(-1, 4)
        self.mgr.update_detections(boxes, now=now, frame=self.scene.render(players))
        return boxes

    def test_people_outside_the_court_are_never_tracked(self):
        """Spectators beside the glass, behind the back wall and on the next court never get a slot."""
        outside = {"side": (-3.0, 6.0), "side2": (13.5, 14.0), "behind": (5.0, -4.0), "next": (16.0, 5.0)}
        for i in range(20):
            self.feed(outside, 1000.0 + i / FPS)
        self.assertTrue(all(p.smoothed_pos_m is None for p in self.mgr.players.values()))

    def test_at_most_two_players_per_half(self):
        pos = dict(START)
        pos["extra_far"] = (5.0, 2.0)
        pos["extra_near"] = (5.0, 18.5)
        for i in range(25):
            now = 1000.0 + i / FPS
            self.feed(pos, now)
        seen = [s for s, p in self.mgr.players.items() if p.last_seen_time == now]
        self.assertEqual(sorted(seen), [1, 2, 3, 4])
        for s in START:                                      # the four locked players stayed on their own spots
            self.assertAlmostEqual(float(self.mgr.players[s].smoothed_pos_m[0]), START[s][0], delta=0.6)

    def test_far_detection_never_goes_to_the_near_pair(self):
        for i in range(15):
            self.feed({1: START[1], 2: START[2], "third": (5.0, 3.0)}, 1000.0 + i / FPS)
        self.assertIsNone(self.mgr.players[3].smoothed_pos_m)
        self.assertIsNone(self.mgr.players[4].smoothed_pos_m)

    def test_nested_duplicate_box_is_one_player(self):
        """A second, partial box of the same person (legs only) must not become the teammate."""
        full = self.scene.box(START[2])
        legs = np.array([full[0] + 2, full[1] + 0.45 * (full[3] - full[1]), full[2] - 1, full[3] - 1], np.float32)
        frame = self.scene.render({2: (START[2], KITS[2])})
        for i in range(20):
            self.mgr.update_detections(np.array([full, legs]), now=1000.0 + i / FPS, frame=frame)
        tracked = [s for s in (1, 2) if self.mgr.players[s].smoothed_pos_m is not None]
        self.assertEqual(tracked, [2])

    def test_lone_player_is_never_shared_by_both_slots(self):
        """One far player in view with heavy foot-point jitter (far feet behind the net tape): he stays ONE
        slot; the empty teammate slot never takes him over."""
        rng = np.random.default_rng(3)
        kit = {2: KITS[2]}
        owners = set()
        for i in range(120):
            now = 1000.0 + i / FPS
            box = self.scene.box((7.6, 4.0))
            box[3] += rng.normal(0.0, 7.0)                   # box bottom jumps -> metres of court depth
            self.mgr.update_detections(np.array([box]), now=now, frame=self.scene.render({2: ((7.6, 4.0), kit[2])}))
            owners.update(s for s in (1, 2) if self.mgr.players[s].last_seen_time == now)
        self.assertEqual(owners, {2})
        self.assertIsNone(self.mgr.players[1].smoothed_pos_m)

    def test_far_player_whose_box_reaches_over_the_net_line_stays_team_a(self):
        """A far player's box bottom drops below the net line for a while (shadow / net band): the detection
        projects into the near half, alone or next to his normal box. He stays P1; no near slot appears."""
        pos = (2.5, 8.6)
        frame = self.scene.render({1: (pos, KITS[1])})
        good = self.scene.box(pos)
        net_y = CG.project_pts(self.scene.H_c2i, [[pos[0], 10.9]])[0][1]
        long_box = good.copy()
        long_box[3] = net_y                                  # foot point 0.9 m on the near side of the net
        self.assertGreater(float(self.mgr.pixel_to_meters(((long_box[0] + long_box[2]) / 2, long_box[3]))[1]), 10.7)
        for i in range(60):
            now = 1000.0 + i / FPS
            if i < 15:
                boxes = [good]
            elif i < 35:
                boxes = [long_box]                           # only the over-long box
            else:
                boxes = [long_box, good]                     # both at once
            self.mgr.update_detections(np.array(boxes, np.float32), now=now, frame=frame)
            self.assertEqual(self.mgr.players[1].last_seen_time, now, f"P1 lost at frame {i}")
            for s in (2, 3, 4):
                self.assertIsNone(self.mgr.players[s].smoothed_pos_m, f"ghost P{s} at frame {i}")

    def test_near_player_in_front_of_a_far_player_is_not_a_duplicate(self):
        """A big near box that covers a small far box are two people, on two teams."""
        far, near = (5.0, 6.0), (5.0, 17.5)
        players = {1: (far, KITS[1]), 3: (near, KITS[3])}
        fb, nb = self.scene.box(far), self.scene.box(near)
        nb[1] = fb[1] - 6                                    # the near player's box swallows the far one
        frame = self.scene.render(players)
        for i in range(15):
            now = 1000.0 + i / FPS
            self.mgr.update_detections(np.array([fb, nb], np.float32), now=now, frame=frame)
        seen = sorted(s for s, p in self.mgr.players.items() if p.last_seen_time == now)
        self.assertEqual(len(seen), 2)
        self.assertEqual([s in E.FAR_SLOTS for s in seen], [True, False])

    def test_second_player_takes_the_free_slot(self):
        for i in range(10):
            self.feed({2: START[2]}, 1000.0 + i / FPS)
        for i in range(10, 30):
            now = 1000.0 + i / FPS
            self.feed({1: START[1], 2: START[2]}, now)
        self.assertEqual(self.mgr.players[1].last_seen_time, now)
        self.assertAlmostEqual(float(self.mgr.players[1].smoothed_pos_m[0]), START[1][0], delta=0.6)
        self.assertAlmostEqual(float(self.mgr.players[2].smoothed_pos_m[0]), START[2][0], delta=0.6)


class _FakeBall:
    def __init__(self):
        self.hit_log = []
        self.visible, self.court_pos, self.total_shots = True, (5.0, 5.0), 0

    def hit(self, x, y, court_y=None):
        self.total_shots += 1
        self.hit_log.append({"seq": self.total_shots, "ts": 0.0, "x": float(x), "y": float(y), "court_y": court_y})


class ShotAttributionTest(unittest.TestCase):
    def setUp(self):
        self.scene = Scene()
        self.mgr = E.LiveSlotManager(self.scene.H)
        self.mgr.set_homography(self.scene.H, turf_lab=turf_lab())
        self.players = {s: (START[s], KITS[s]) for s in START}
        frame = self.scene.render(self.players)
        for i in range(12):
            self.now = 1000.0 + i / FPS
            self.mgr.update_detections(self.scene.detect(self.players, jitter_px=0.5), now=self.now, frame=frame)

    def test_hit_is_credited_to_the_nearest_player_and_team(self):
        ball = _FakeBall()
        b = self.scene.box(START[3])
        ball.hit(b[2] + 12, (b[1] + b[3]) / 2)               # at P3's racket
        team = self.mgr.consume_ball_hits(ball, self.now)
        self.assertEqual(team, "B")
        self.assertEqual([self.mgr.players[s].hits for s in (1, 2, 3, 4)], [0, 0, 1, 0])
        self.assertEqual(self.mgr.team_hits, {"A": 0, "B": 1})
        self.assertGreater(self.mgr.players[3].hit_until, self.now)                  # HIT! flash armed
        self.assertAlmostEqual(self.mgr.players[3].hit_until - self.now, E.HIT_FLASH_S, places=3)
        self.assertIsNone(self.mgr.consume_ball_hits(ball, self.now))                # counted once only
        self.assertEqual(self.mgr.players[3].hits, 1)

    def test_update_match_feeds_the_rally_counter(self):
        ball, score = _FakeBall(), E.SC.PadelScoreEngine()
        E.update_match(self.mgr, ball, score, now=self.now)
        b = self.scene.box(START[1])
        ball.hit(b[0] - 8, (b[1] + b[3]) / 2)
        E.update_match(self.mgr, ball, score, now=self.now + 0.04)
        self.assertEqual(self.mgr.players[1].hits, 1)
        self.assertEqual(score.rally_shots, 1)
        self.assertTrue(score.rally_active)
        self.assertEqual(score.owner, "B")                   # Team A hit: Team B has to return

    def test_team_stats_and_teammate_distance(self):
        stats = self.mgr.team_stats()
        self.assertEqual(set(stats), {"A", "B"})
        for t in stats.values():
            self.assertEqual(set(t), {"hits", "distance_m", "attack_pct"})
        self.assertAlmostEqual(self.mgr.teammate_distance("A", self.now), 5.1, delta=0.5)
        self.assertAlmostEqual(self.mgr.teammate_distance("B", self.now), 5.1, delta=0.5)


class TeamColourTest(unittest.TestCase):
    def test_broadcast_team_colours(self):
        self.assertEqual(E.TEAM_COLOR["A"], (28, 159, 255))              # #FF9F1C in BGR
        self.assertEqual(E.TEAM_COLOR["B"], (255, 212, 0))               # #00D4FF in BGR
        self.assertEqual(E.HIT_COLOR, (48, 59, 255))                     # #FF3B30 in BGR
        self.assertEqual([E.SLOT_COLORS[s] for s in (1, 2, 3, 4)],
                         [E.TEAM_COLOR["A"]] * 2 + [E.TEAM_COLOR["B"]] * 2)
        self.assertEqual(E.HIT_FLASH_S, 0.45)
        self.assertEqual(E.PadelBallTracker.TRAIL_LEN, 14)


if __name__ == "__main__":
    unittest.main(verbosity=2)
