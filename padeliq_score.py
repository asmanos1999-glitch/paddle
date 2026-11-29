"""PadelIQ live padel score engine (shared by the desktop HUD and the web command center).

Official padel scoring:
  * points 0 -> 15 -> 30 -> 40 -> GAME, with a golden point at 40 : 40 (default) or advantage scoring;
  * games to 6 with a two-game margin (7-5), tie-break at 6-6 (first to 7, two clear), sets counted;
  * the serve rotates every game (tie-break: after the first point, then every two points; the team that
    received first in the tie-break serves first in the next set);
  * BREAKPOINT whenever the receiving team is one point away from the game, plus GOLDEN POINT, SET POINT and
    GAME / SET TEAM X badges for the scorebug.

Teams follow the player slots: Team A = P1 / P2 (far half, court y < 10 m), Team B = P3 / P4 (near half).

Automatic rally logic (single camera, so it is a heuristic - the presenter can always correct with [1] / [2]):
  * a rally becomes active with its first shot;
  * `owner` = the team that has to play the ball next: a shot hands it to the opponents of the hitter, the ball
    entering a half hands it to that half's team, and a ball that stays on the hitter's own side (net, own
    glass) returns it to the hitter;
  * when nobody hits or returns the ball for RETURN_TIMEOUT_S the rally is over: the point goes to the team
    that struck the last valid shot into the opponent's half (= the opponents of `owner`);
  * every finished rally updates the rally count, the average and the longest rally;
  * after a point the engine waits COOLDOWN_S before it watches the next rally.
"""
import threading
import time
from collections import deque

NET_Y_M = 10.0
POINT_NAMES = ("0", "15", "30", "40")
FAR_TEAM = "A"                  # Team A plays the far half (seen through the mesh)
TEAMS = ("A", "B")
TEAM_LABEL = {"A": "TEAM A", "B": "TEAM B"}
TEAM_PLAYERS = {"A": "P1 / P2", "B": "P3 / P4"}
GAMES_PER_SET = 6
TIEBREAK_POINTS = 7
UNDO_DEPTH = 50                 # point snapshots kept for undo
SET_HISTORY_MAX = 9             # finished sets remembered (a match has at most 3; exhibitions run longer)


def other(team):
    return "B" if team == "A" else "A"


def half_of(court_y, hysteresis=0.4):
    """'A' far half (y < 10 m), 'B' near half, None inside the +-hysteresis band around the net."""
    if court_y is None:
        return None
    if court_y <= NET_Y_M - hysteresis:
        return "A"
    if court_y >= NET_Y_M + hysteresis:
        return "B"
    return None


class PadelScoreEngine:
    RETURN_TIMEOUT_S = 2.2
    LOST_FAR_S = 1.0                # unseen this long after a last sighting in the far half = lost in the mesh
    BOUNCE_BACK_S = 1.0             # ball still on the hitter's side this long after the shot -> hitter's ball
    COOLDOWN_S = 3.5
    HALF_CONFIRM = 3                # consecutive visible samples needed to accept a half change
    MIN_VISIBLE = 6                 # visible samples a rally needs before it can produce an automatic point
    FLASH_S = 2.5                   # point banner / GAME badge duration

    def __init__(self, golden_point=True, auto=True, first_server="A"):
        self.golden_point = bool(golden_point)
        self.auto = bool(auto)
        self.first_server = first_server if first_server in TEAMS else "A"
        self.lock = threading.RLock()
        self.listeners = []         # fn(event dict) on every point (toasts, coach feed)
        self.reset()

    # ------------------------------------------------------------------ scoring
    def reset(self):
        with self.lock:
            self.points = {"A": 0, "B": 0}          # game: index into POINT_NAMES (4 = advantage); tie-break: count
            self.games = {"A": 0, "B": 0}
            self.sets = {"A": 0, "B": 0}
            self.set_history = []                    # finished sets [(games A, games B), ...]
            self.total = {"A": 0, "B": 0}
            self.tiebreak = False
            self.server = self.first_server
            self.tb_first_server = None
            self.history = deque(maxlen=UNDO_DEPTH)  # snapshots for undo (fixed size: hours of play, flat memory)
            self.last_point = None                   # {"team", "t", "reason", "auto", "game", "set", ...}
            self.last_game = None                    # {"team", "t", "set"} for the GAME / SET badge
            self.rallies = 0                         # finished rallies with at least one shot
            self.rally_shots_total = 0
            self.longest_rally = 0
            self.last_rally = None                   # {"shots", "seconds"}
            self._reset_rally(time.time(), cooldown=False)

    _SNAP_FIELDS = ("points", "games", "sets", "set_history", "total", "tiebreak", "server", "tb_first_server",
                    "last_point", "last_game", "rallies", "rally_shots_total", "longest_rally", "last_rally")

    def _snapshot(self):
        snap = {}
        for k in self._SNAP_FIELDS:
            v = getattr(self, k)
            snap[k] = dict(v) if isinstance(v, dict) else (list(v) if isinstance(v, list) else v)
        return snap

    def _restore(self, snap):
        for k, v in snap.items():
            setattr(self, k, dict(v) if isinstance(v, dict) else (list(v) if isinstance(v, list) else v))

    def _game_point_teams(self):
        """Teams that win the current game (or tie-break) with the next point."""
        out = []
        for t in TEAMS:
            p, q = self.points[t], self.points[other(t)]
            if self.tiebreak:
                if p >= TIEBREAK_POINTS - 1 and p - q >= 1:
                    out.append(t)
            elif self.golden_point:
                if p >= 3:
                    out.append(t)
            elif p == 4 or (p == 3 and q < 3):
                out.append(t)
        return out

    def _game_wins_set(self, team):
        """True when `team` winning the current game also wins the set."""
        if self.tiebreak:
            return True
        g, o = self.games[team] + 1, self.games[other(team)]
        return g >= GAMES_PER_SET and g - o >= 2

    def _win_game(self, team, now):
        opp = other(team)
        was_tb = self.tiebreak
        self.games[team] += 1
        self.points = {"A": 0, "B": 0}
        g, o = self.games[team], self.games[opp]
        set_won = was_tb or (g >= GAMES_PER_SET and g - o >= 2)
        if set_won:
            self.sets[team] += 1
            self.set_history.append((self.games["A"], self.games["B"]))
            del self.set_history[:-SET_HISTORY_MAX]
            self.games = {"A": 0, "B": 0}
            # after a tie-break the team that received its first point serves first in the new set
            self.server = other(self.tb_first_server) if was_tb and self.tb_first_server else other(self.server)
            self.tiebreak, self.tb_first_server = False, None
        else:
            self.server = other(self.server)             # the serve rotates every game
            if self.games["A"] == GAMES_PER_SET and self.games["B"] == GAMES_PER_SET:
                self.tiebreak, self.tb_first_server = True, self.server
        self.last_game = {"team": team, "t": now, "set": set_won}
        return set_won

    def point(self, team, reason="manual", now=None, auto=False):
        """Award one point to `team` ('A' / 'B'). Returns the event dict."""
        team = str(team).upper()
        if team not in TEAMS:
            raise ValueError("team must be 'A' or 'B'")
        now = time.time() if now is None else float(now)
        with self.lock:
            self.history.append(self._snapshot())
            badge_before, server_before, last_hitter = self.badge(now), self.server, self.last_hitter
            opp = other(team)
            self.total[team] += 1
            game = set_won = False
            p, q = self.points[team], self.points[opp]
            if self.tiebreak:
                self.points[team] = p + 1
                if p + 1 >= TIEBREAK_POINTS and p + 1 - q >= 2:
                    game = True
                elif (p + 1 + q) % 2 == 1:
                    self.server = other(self.server)     # tie-break serve: after point 1, then every 2 points
            elif p <= 2:
                self.points[team] = p + 1
            elif self.golden_point:
                game = True                              # 40 wins the game (golden point at 40 : 40)
            elif p == 3 and q < 3:
                game = True
            elif p == 3 and q == 3:
                self.points[team] = 4                    # advantage
            elif p == 3 and q == 4:
                self.points[opp] = 3                     # back to deuce
            else:                                        # p == 4 (advantage) -> game
                game = True
            if game:
                set_won = self._win_game(team, now)
            shots = self.rally_shots
            secs = self._rally_seconds(now)
            self._finish_rally(shots, secs)
            self.last_point = {"team": team, "t": now, "reason": reason, "auto": bool(auto), "game": game,
                               "set": set_won, "rally_shots": shots, "rally_s": round(secs, 1),
                               "badge_before": badge_before, "server_before": server_before,
                               "last_hitter": last_hitter}
            self._reset_rally(now, cooldown=True)
            ev = dict(self.last_point, score=self.state(now))
        for fn in list(self.listeners):
            try:
                fn(ev)
            except Exception:
                pass
        return ev

    def undo(self):
        with self.lock:
            if not self.history:
                return False
            self._restore(self.history.pop())
            self._reset_rally(time.time(), cooldown=True)
            return True

    def set_golden_point(self, enabled):
        """Golden point (default) <-> advantage scoring; a running advantage falls back to 40 : 40."""
        with self.lock:
            self.golden_point = bool(enabled)
            if self.golden_point and not self.tiebreak:
                self.points = {t: min(3, p) for t, p in self.points.items()}
            return self.golden_point

    def point_label(self, team):
        p, q = self.points[team], self.points[other(team)]
        if self.tiebreak:
            return str(p)
        if p == 4:
            return "AD"
        if q == 4:
            return "40"
        return POINT_NAMES[min(p, 3)]

    def badge(self, now=None):
        """Scorebug strip text by priority: GAME / SET TEAM X (after a game), SET POINT, GOLDEN POINT, BREAKPOINT,
        then the informational TIE-BREAK / ADVANTAGE / DEUCE. None when nothing applies."""
        now = time.time() if now is None else now
        with self.lock:
            lg = self.last_game
            if lg and 0 <= now - lg["t"] < self.FLASH_S:
                return f"{'SET' if lg['set'] else 'GAME'} {TEAM_LABEL[lg['team']]}"
            gp = self._game_point_teams()
            if any(self._game_wins_set(t) for t in gp):
                return "SET POINT"
            if not self.tiebreak and self.golden_point and self.points["A"] == 3 and self.points["B"] == 3:
                return "GOLDEN POINT"
            if other(self.server) in gp:
                return "BREAKPOINT"
            if self.tiebreak:
                return "TIE-BREAK"
            if not self.golden_point:
                for t in TEAMS:
                    if self.points[t] == 4:
                        return f"ADVANTAGE {TEAM_LABEL[t]}"
                if self.points["A"] == 3 and self.points["B"] == 3:
                    return "DEUCE"
            return None

    # ------------------------------------------------------------------ automatic rally tracking
    def void_rally(self, now=None, reason=""):
        """The ball referee ruled the track that started this rally was not the ball (a shoe, a racket, the
        fence): the rally never happened - no point, no rally statistics. Returns True when one was voided."""
        now = time.time() if now is None else float(now)
        with self.lock:
            if not self.rally_active:
                return False
            self._reset_rally(now, cooldown=False)
            self.voided = getattr(self, "voided", 0) + 1
            return True

    def _reset_rally(self, now, cooldown):
        self.rally_active = False
        self.rally_shots = 0
        self.rally_started = None
        self.crossings = 0
        self.visible_samples = 0
        self.owner = None
        self.owner_since = now
        self.last_hitter = None
        self.half = None
        self._cand_half, self._cand_n = None, 0
        self._last_total_shots = None
        self.cooldown_until = now + self.COOLDOWN_S if cooldown else 0.0

    def _rally_seconds(self, now):
        return max(0.0, now - self.rally_started) if self.rally_started is not None else 0.0

    def shift_time(self, seconds):
        """The camera was away for `seconds` (USB glitch, reconnect): move every running rally timer forward by
        the outage, so the missing frames are never read as "no return" and no point is awarded for them."""
        dt = float(seconds)
        if dt <= 0:
            return
        with self.lock:
            self.owner_since += dt
            if self.rally_started is not None:
                self.rally_started += dt
            if self.cooldown_until:
                self.cooldown_until += dt

    def _finish_rally(self, shots, seconds):
        if shots < 1:
            return
        self.rallies += 1
        self.rally_shots_total += int(shots)
        self.longest_rally = max(self.longest_rally, int(shots))
        self.last_rally = {"shots": int(shots), "seconds": round(float(seconds), 1)}

    def update(self, now, visible, court_pos, total_shots, hitter=None):
        """Feed one ball-tracker sample (call at display / telemetry rate). `hitter` is the team ('A' / 'B') of
        the player who struck the newest shot when the tracker could attribute it. Returns a point event or
        None."""
        now = float(now)
        team_won = None
        with self.lock:
            if self._last_total_shots is None:
                self._last_total_shots = total_shots
            new_shots = max(0, int(total_shots) - int(self._last_total_shots))
            self._last_total_shots = total_shots
            if now < self.cooldown_until:
                return None
            h = half_of(court_pos[1]) if (visible and court_pos is not None) else None
            if visible and court_pos is not None:
                self.visible_samples += 1
                self._last_seen_half, self._last_visible_t = h, now
            # stable half with hysteresis + N-sample confirmation (single noisy detections never flip sides)
            if h is not None:
                if h == self._cand_half:
                    self._cand_n += 1
                else:
                    self._cand_half, self._cand_n = h, 1
                if self._cand_n >= self.HALF_CONFIRM and h != self.half:
                    if self.half is not None:
                        self.crossings += 1
                    self.half = h
                    if self.rally_active:
                        self.owner, self.owner_since = h, now      # ball arrived: this team must play it
            if new_shots:
                if not self.rally_active:
                    self.rally_active, self.rally_started = True, now
                self.rally_shots += new_shots
                team = hitter if hitter in TEAMS else (h or self.half)
                if team is not None:
                    self.last_hitter = team
                    self.owner = other(team)
                self.owner_since = now
            elif (self.rally_active and h is not None and self.owner is not None and h != self.owner
                  and now - self.owner_since > self.BOUNCE_BACK_S):
                self.owner, self.owner_since = h, now              # ball stayed on the hitter's side (net)
            if self.rally_active and now - self.owner_since > self.RETURN_TIMEOUT_S:
                # Evidence rule for a balcony camera: the far half is seen through the wire mesh, where the ball
                # is often simply LOST rather than missed. An automatic point needs the ball to have died in
                # the near half (fully visible); a ball last seen in the far half ends the rally without a point.
                # The ball must have been SEEN dying on the owner's side: a ball last seen on the other side
                # (it flew into the mesh and was never seen again) is no evidence against anybody, and a far-half
                # sighting that went stale is a ball lost in the mesh, not a missed return.
                lsh = getattr(self, "_last_seen_half", None)
                stale = now - getattr(self, "_last_visible_t", now) > self.LOST_FAR_S
                evidence = lsh == self.owner and not (lsh == FAR_TEAM and stale)
                if self.auto and self.owner is not None and self.visible_samples >= self.MIN_VISIBLE and evidence:
                    team_won = other(self.owner)
                    reason = (f"no return from {TEAM_LABEL[self.owner]} within {self.RETURN_TIMEOUT_S:.1f}s "
                              f"(rally {self.rally_shots} shots)")
                else:                                              # rally over, not enough evidence for a point
                    self._finish_rally(self.rally_shots, self._rally_seconds(now))
                    self._reset_rally(now, cooldown=False)
        if team_won is not None:
            return self.point(team_won, reason=reason, now=now, auto=True)
        return None

    def update_from_ball(self, ball, now=None, hitter=None):
        """Convenience for `PadelBallTracker` instances (reads the live attributes, no copy)."""
        now = time.time() if now is None else now
        cp = ball.court_pos if ball.visible else None
        return self.update(now, bool(ball.visible), None if cp is None else (float(cp[0]), float(cp[1])),
                           int(ball.total_shots), hitter=hitter)

    # ------------------------------------------------------------------ views
    def flash(self, now=None):
        """The last point while its on-screen banner should show, else None."""
        now = time.time() if now is None else now
        lp = self.last_point
        if lp and 0 <= now - lp["t"] < self.FLASH_S:
            return lp
        return None

    def rally_stats(self):
        with self.lock:
            avg = self.rally_shots_total / self.rallies if self.rallies else 0.0
            return {"rallies": int(self.rallies), "avg_shots": round(avg, 1), "longest": int(self.longest_rally),
                    "last": self.last_rally}

    def state(self, now=None):
        now = time.time() if now is None else now
        with self.lock:
            flash = self.flash(now)
            phase = "point" if flash is not None else ("rally" if self.rally_active else "waiting")
            return {
                "points": {t: self.point_label(t) for t in TEAMS},
                "games": dict(self.games),
                "sets": dict(self.sets),
                "set_history": [list(s) for s in self.set_history],
                "total": dict(self.total),
                "server": self.server,
                "tiebreak": bool(self.tiebreak),
                "badge": self.badge(now),
                "phase": phase,
                "rally_active": bool(self.rally_active),
                "rally_shots": int(self.rally_shots),
                "rally": {"active": bool(self.rally_active), "number": int(self.rallies) + 1,
                          "shots": int(self.rally_shots), "seconds": round(self._rally_seconds(now), 1)},
                "stats": self.rally_stats(),
                "owner": self.owner,
                "auto": self.auto,
                "golden_point": self.golden_point,
                "teams": {t: {"label": TEAM_LABEL[t], "players": TEAM_PLAYERS[t]} for t in TEAMS},
                "last_point": None if self.last_point is None else {
                    k: (round(v, 3) if k == "t" else v) for k, v in self.last_point.items()},
                "flash": flash is not None,
                "can_undo": bool(self.history),
            }

    def banner_text(self):
        st = self.state()
        sets = f" | Sets {st['sets']['A']}-{st['sets']['B']}" if (st["sets"]["A"] or st["sets"]["B"]) else ""
        return (f"{TEAM_LABEL['A']} ({TEAM_PLAYERS['A']})  {st['points']['A']} : {st['points']['B']}  "
                f"{TEAM_LABEL['B']} ({TEAM_PLAYERS['B']}) | Games {st['games']['A']}-{st['games']['B']}{sets} | "
                f"Rally: {st['rally_shots']} shots")
