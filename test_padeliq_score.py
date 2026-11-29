# -*- coding: utf-8 -*-
"""Unit tests: official padel scoring, the automatic rally point and the manual score keys.

    python -m unittest test_padeliq_score -v
"""
import argparse
import unittest

import padeliq_live_stream as E
import padeliq_score as SC


def play(engine, sequence, t0=100.0):
    """Award points from a string like 'AABA'. Returns the last event."""
    ev = None
    for i, team in enumerate(sequence):
        ev = engine.point(team, now=t0 + i)
    return ev


def win_game(engine, team, t0=100.0):
    while True:
        ev = engine.point(team, now=t0)
        if ev["game"]:
            return ev


class PointsTest(unittest.TestCase):
    def setUp(self):
        self.e = SC.PadelScoreEngine()

    def labels(self):
        st = self.e.state(1e9)
        return st["points"]["A"], st["points"]["B"]

    def test_0_15_30_40_game(self):
        seen = [self.labels()]
        for i in range(3):
            self.e.point("A", now=100.0 + i)
            seen.append(self.labels())
        self.assertEqual(seen, [("0", "0"), ("15", "0"), ("30", "0"), ("40", "0")])
        ev = self.e.point("A", now=110.0)
        self.assertTrue(ev["game"])
        self.assertEqual(self.e.games, {"A": 1, "B": 0})
        self.assertEqual(self.labels(), ("0", "0"))

    def test_golden_point_at_40_40(self):
        play(self.e, "AAABBB")
        self.assertEqual(self.labels(), ("40", "40"))
        self.assertEqual(self.e.badge(1e9), "GOLDEN POINT")
        ev = self.e.point("B", now=200.0)                    # the very next point wins the game
        self.assertTrue(ev["game"])
        self.assertEqual(self.e.games, {"A": 0, "B": 1})

    def test_advantage_scoring_when_golden_point_is_off(self):
        e = SC.PadelScoreEngine(golden_point=False)
        play(e, "AAABBB")
        self.assertEqual(e.badge(1e9), "DEUCE")
        e.point("A", now=200.0)
        self.assertEqual((e.point_label("A"), e.point_label("B")), ("AD", "40"))
        e.point("B", now=201.0)                              # back to deuce
        self.assertEqual((e.point_label("A"), e.point_label("B")), ("40", "40"))
        e.point("B", now=202.0)
        ev = e.point("B", now=203.0)
        self.assertTrue(ev["game"])
        self.assertEqual(e.games, {"A": 0, "B": 1})

    def test_switching_to_golden_point_drops_a_running_advantage(self):
        e = SC.PadelScoreEngine(golden_point=False)
        play(e, "AAABBBA")
        self.assertEqual(e.point_label("A"), "AD")
        self.assertTrue(e.set_golden_point(True))
        self.assertEqual((e.point_label("A"), e.point_label("B")), ("40", "40"))

    def test_invalid_team_is_rejected(self):
        with self.assertRaises(ValueError):
            self.e.point("C")


class GamesAndSetsTest(unittest.TestCase):
    def setUp(self):
        self.e = SC.PadelScoreEngine()

    def test_set_to_six_games(self):
        for g in range(6):
            ev = win_game(self.e, "A")
            self.assertEqual(ev["set"], g == 5)
        self.assertEqual(self.e.sets, {"A": 1, "B": 0})
        self.assertEqual(self.e.games, {"A": 0, "B": 0})
        self.assertEqual(self.e.set_history, [(6, 0)])

    def test_two_game_margin_seven_five(self):
        for _ in range(5):
            win_game(self.e, "A")
            win_game(self.e, "B")
        self.assertEqual(self.e.games, {"A": 5, "B": 5})
        self.assertFalse(win_game(self.e, "A")["set"])       # 6-5: no set yet
        self.assertTrue(win_game(self.e, "A")["set"])        # 7-5
        self.assertEqual(self.e.set_history, [(7, 5)])

    def test_tie_break_at_six_all(self):
        for _ in range(6):
            win_game(self.e, "A")
            win_game(self.e, "B")
        self.assertTrue(self.e.tiebreak)
        self.assertEqual(self.e.badge(1e9), "TIE-BREAK")
        for i in range(6):
            self.e.point("A", now=300.0 + i)
        self.assertEqual(self.e.point_label("A"), "6")       # tie-break counts 1, 2, 3 ...
        self.assertEqual(self.e.badge(1e9), "SET POINT")
        ev = self.e.point("A", now=310.0)
        self.assertTrue(ev["set"])
        self.assertEqual(self.e.set_history, [(7, 6)])
        self.assertFalse(self.e.tiebreak)

    def test_tie_break_needs_two_clear_points(self):
        for _ in range(6):
            win_game(self.e, "A")
            win_game(self.e, "B")
        play(self.e, "ABABABABABAB")                         # 6-6 in the tie-break
        self.assertFalse(self.e.point("A", now=400.0)["game"])       # 7-6: not enough
        self.assertTrue(self.e.point("A", now=401.0)["set"])         # 8-6

    def test_serve_rotates_every_game(self):
        self.assertEqual(self.e.server, "A")
        win_game(self.e, "A")
        self.assertEqual(self.e.server, "B")
        win_game(self.e, "B")
        self.assertEqual(self.e.server, "A")


class BadgeTest(unittest.TestCase):
    def setUp(self):
        self.e = SC.PadelScoreEngine()

    def test_breakpoint_when_the_receiver_is_one_point_away(self):
        play(self.e, "BBB")                                  # A serves, B leads 0-40
        self.assertEqual(self.e.server, "A")
        self.assertEqual(self.e.badge(1e9), "BREAKPOINT")

    def test_no_badge_on_the_servers_game_point(self):
        play(self.e, "AAA")                                  # 40-0 on A's serve
        self.assertIsNone(self.e.badge(1e9))

    def test_set_point(self):
        for _ in range(5):
            win_game(self.e, "A")
        play(self.e, "AAA")
        self.assertEqual(self.e.badge(1e9), "SET POINT")

    def test_game_and_set_flash(self):
        ev = win_game(self.e, "B", t0=500.0)
        self.assertTrue(ev["game"])
        self.assertEqual(self.e.badge(500.5), "GAME TEAM B")
        self.assertNotEqual(self.e.badge(500.0 + self.e.FLASH_S + 0.1), "GAME TEAM B")
        for _ in range(5):
            win_game(self.e, "B", t0=600.0)
        self.assertEqual(self.e.badge(600.5), "SET TEAM B")

    def test_scorebug_state(self):
        play(self.e, "AB")
        st = self.e.state(1e9)
        self.assertEqual(st["points"], {"A": "15", "B": "15"})
        self.assertEqual(st["teams"]["A"], {"label": "TEAM A", "players": "P1 / P2"})
        self.assertEqual(st["teams"]["B"], {"label": "TEAM B", "players": "P3 / P4"})
        self.assertEqual(st["server"], "A")
        self.assertEqual(st["phase"], "waiting")


class UndoResetTest(unittest.TestCase):
    def test_undo_restores_points_games_and_serve(self):
        e = SC.PadelScoreEngine()
        play(e, "AAA")
        e.point("A", now=200.0)                              # game A, serve -> B
        self.assertEqual((e.games["A"], e.server), (1, "B"))
        self.assertTrue(e.undo())
        self.assertEqual((e.games["A"], e.server, e.point_label("A")), (0, "A", "40"))
        for _ in range(3):
            self.assertTrue(e.undo())
        self.assertFalse(e.undo())                           # nothing left
        self.assertEqual(e.total, {"A": 0, "B": 0})

    def test_reset(self):
        e = SC.PadelScoreEngine()
        for _ in range(7):
            win_game(e, "A")
        e.reset()
        st = e.state(1e9)
        self.assertEqual((st["points"], st["games"], st["sets"]),
                         ({"A": "0", "B": "0"}, {"A": 0, "B": 0}, {"A": 0, "B": 0}))
        self.assertFalse(st["can_undo"])


class AutoPointTest(unittest.TestCase):
    """The rally ends when nobody returns the ball for 2.2 s: the point goes to the last hitter's team."""
    FAR, NEAR = (5.0, 4.0), (5.0, 16.0)

    def setUp(self):
        self.e = SC.PadelScoreEngine()
        self.t = 1000.0
        self.shots = 0

    def tick(self, pos, seconds, hit_by=None, visible=True):
        """Feed 30 Hz ball samples for `seconds`; `hit_by` registers one new shot on the first sample."""
        ev = None
        n = max(1, int(round(seconds * 30)))
        for i in range(n):
            if hit_by and i == 0:
                self.shots += 1
            r = self.e.update(self.t, visible, pos if visible else None, self.shots,
                              hitter=hit_by if i == 0 else None)
            ev = ev or r
            self.t += 1 / 30.0
        return ev

    def test_timeout_constant(self):
        self.assertEqual(SC.PadelScoreEngine.RETURN_TIMEOUT_S, 2.2)

    def test_point_goes_to_the_team_that_hit_the_unreturned_ball(self):
        self.tick(self.FAR, 0.3)
        self.assertIsNone(self.tick(self.FAR, 0.2, hit_by="A"))      # A serves / hits
        self.assertTrue(self.e.rally_active)
        self.assertIsNone(self.tick(self.NEAR, 0.5))                 # ball arrives in B's half
        self.assertIsNone(self.tick(self.FAR, 0.6, hit_by="B"))      # B returns
        self.assertIsNone(self.tick(self.NEAR, 0.6, hit_by="A"))     # A hits again, into B's half
        ev = self.tick(self.NEAR, 2.6)                               # B never returns it
        self.assertIsNotNone(ev)
        self.assertEqual(ev["team"], "A")
        self.assertTrue(ev["auto"])
        self.assertEqual(ev["rally_shots"], 3)
        self.assertEqual(self.e.state(self.t)["points"], {"A": "15", "B": "0"})
        self.assertEqual(self.e.rally_stats()["rallies"], 1)
        self.assertEqual(self.e.rally_stats()["longest"], 3)

    def test_no_point_before_the_timeout(self):
        self.tick(self.NEAR, 0.3)
        self.tick(self.NEAR, 0.2, hit_by="B")
        self.assertIsNone(self.tick(self.FAR, 2.0))                  # 2.0 s < 2.2 s: rally still open
        self.assertEqual(self.e.total, {"A": 0, "B": 0})
        ev = self.tick(self.FAR, 0.5)
        self.assertEqual(ev["team"], "B")

    def test_ball_into_the_net_gives_the_point_to_the_opponents(self):
        self.tick(self.FAR, 0.3)
        self.tick(self.FAR, 0.2, hit_by="A")
        ev = self.tick(self.FAR, 4.0)                                # stays on A's own side
        self.assertEqual(ev["team"], "B")

    def test_auto_can_be_switched_off(self):
        self.e.auto = False
        self.tick(self.FAR, 0.3)
        self.tick(self.FAR, 0.2, hit_by="A")
        self.assertIsNone(self.tick(self.NEAR, 4.0))
        self.assertEqual(self.e.total, {"A": 0, "B": 0})
        self.assertEqual(self.e.rally_stats()["rallies"], 1)         # the rally is still counted

    def test_rally_pill_state(self):
        self.assertEqual(self.e.state(self.t)["phase"], "waiting")
        self.tick(self.FAR, 0.3)
        self.tick(self.FAR, 0.2, hit_by="A")
        st = self.e.state(self.t)
        self.assertEqual((st["phase"], st["rally"]["number"], st["rally"]["shots"]), ("rally", 1, 1))
        self.tick(self.NEAR, 2.6)
        st = self.e.state(self.t)
        self.assertEqual((st["phase"], st["last_point"]["team"]), ("point", "A"))
        self.assertEqual(self.e.state(self.t + 10)["phase"], "waiting")


class ManualKeysTest(unittest.TestCase):
    """[1] +1 Team A, [2] +1 Team B, [U] undo, [0] reset, [G] golden point <-> advantage."""

    def setUp(self):
        args = argparse.Namespace(hud_min_height=720)
        self.s = E.LiveSession(E.SourceSpec("file", "clean_padel_match.mp4", "TEST"), args)

    def press(self, *keys):
        for k in keys:
            self.s.handle_key(ord(k))

    def test_keys(self):
        self.press("1", "1", "2")
        self.assertEqual(self.s.score.state()["points"], {"A": "30", "B": "15"})
        self.press("u")
        self.assertEqual(self.s.score.state()["points"], {"A": "30", "B": "0"})
        self.press("U")
        self.assertEqual(self.s.score.state()["points"], {"A": "15", "B": "0"})
        self.press("0")
        self.assertEqual(self.s.score.state()["points"], {"A": "0", "B": "0"})
        self.assertEqual(self.s.score.total, {"A": 0, "B": 0})
        self.assertTrue(self.s.score.golden_point)
        self.press("g")
        self.assertFalse(self.s.score.golden_point)
        self.press("g")
        self.assertTrue(self.s.score.golden_point)


if __name__ == "__main__":
    unittest.main(verbosity=2)
