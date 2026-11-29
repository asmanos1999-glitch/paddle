# -*- coding: utf-8 -*-
"""PadelIQ optional background broadcast analyst: Gemini <-> OpenAI <-> local rules.

The live engine NEVER depends on this module's network I/O:

  * `BroadcastAnalyst.on_point()` is called at the end of a point. It only copies a small stats dict into a
    `queue.Queue(maxsize=2)` (drop-oldest) and returns - a few microseconds, no I/O, no locks held.
  * `BroadcastAnalyst.offer_frame()` is called by the display loop after the HUD is drawn. It is one attribute
    read unless the worker asked for a snapshot (once per rally / periodic audit); then it keeps one private copy
    of the frame. Down-scaling to 640x360 and JPEG encoding (quality 68) happen in the analyst thread.
  * One daemon thread drains the queue and routes the work:

        both clouds healthy   Gemini (`gemini-2.5-flash`) audits the snapshot - shot type + P1/P2 vs P3/P4 kit
                              check - while OpenAI (`gpt-4o-mini`) writes the ticker line, in parallel
        Gemini down / slow    OpenAI takes the vision audit as well (gpt-4o-mini vision) and the ticker
        OpenAI down / slow    Gemini's vision reply already carries a ticker line; it is used
        nothing reachable     the deterministic local engine answers at once (shot type, kit check, insight)

    Deadlines are strict wall-clock limits (Gemini 1.5 s, OpenAI 1.8 s). A cloud that fails is skipped for a
    growing cool-off, a rejected key is not retried. Nothing is ever raised, drawn on the HUD or logged as a
    warning.
  * A background probe checks the Gemini key at start-up (4 s per attempt, retried after network trouble while
    the camera / OpenVINO are still starting). `AQ.` tokens and classic `AIza` keys are both handled:
    `x-goog-api-key`, then `?key=`, then `Authorization: Bearer` after a 401 / 403 / "API key not valid".
  * `SceneSupervisor` (own daemon thread, opt-in with `scene=True`): on calibration lock, every ~11 s and when
    the tracker reports a missing / frozen slot, Gemini looks at one HUD frame and returns scene metadata - the
    foreground fence beam, non-player objects carrying a tag (posts, wall signs, spectators) and the verified
    on-court players with their shirt colours. The display loop picks the result up with `scene.take()`.
  * The HUD / web dashboard only read `ticker()` / `state()` (plain attribute reads).

Keys are read from the environment or from an untracked `.env` file next to this module (`OPENAI_API_KEY=...`,
`GEMINI_API_KEY=...`, parsed by the tiny built-in `load_env` - no python-dotenv). A variable already set in the
process environment wins, unless it is an obvious placeholder (wrong prefix / far too short) and `.env` holds a
well-formed key. Keys are never logged, never put in `state()`, and `.env` is git-ignored. Without keys the
analyst simply runs in LOCAL mode.

    python padeliq_ai_analyst.py            # self-test: probe both clouds with the keys from .env + one point
"""
import os
import json
import time
import queue
import base64
import socket
import threading
import unicodedata
import http.client
import urllib.parse

APP_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_FILE = os.path.join(APP_DIR, ".env")
OPENAI_URL = "https://api.openai.com/v1/chat/completions"
OPENAI_MODEL = "gpt-4o-mini"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
GEMINI_MODELS = ("gemini-2.5-flash", "gemini-2.0-flash")     # tried in this order (a retired model answers 404)
REQUEST_TIMEOUT_S = 1.8             # strict wall-clock deadline of one OpenAI call
GEMINI_TIMEOUT_S = 1.5              # strict wall-clock deadline of one Gemini call
GEMINI_PROBE_TIMEOUT_S = 4.0        # start-up probe, per attempt (TLS handshake while the engine is still loading)
GEMINI_PROBE_RETRY_S = (1.5, 4.0)   # pauses before the 2nd / 3rd probe attempt after network trouble
GEMINI_QUOTA_COOL_S = 600.0         # project spending cap / quota exhausted: do not ask again for this long
SCENE_INTERVAL_S = 11.0             # periodic scene & obstruction audit
SCENE_MIN_GAP_S = 4.0               # a triggered audit (calibration lock, missing / frozen slot) waits at least this
SCENE_TIMEOUT_S = 6.0               # socket deadline of one scene audit (background thread: nobody waits for it)
SCENE_SNAPSHOT_SIZE = (768, 432)
SCENE_MAX_TOKENS = 700
# Shapes of real keys: (accepted prefixes, minimum length). Anything else in the environment is a placeholder.
KEY_SHAPES = {"GEMINI_API_KEY": (("AQ.", "AIza"), 30), "OPENAI_API_KEY": (("sk-",), 30)}
ENV_NOTES = []                      # what `load_env` had to correct (names only, never a key)
MIN_REQUEST_INTERVAL_S = 12.0       # at most one cloud round (ticker + vision) per this many seconds
AUDIT_INTERVAL_S = 15.0             # periodic vision kit audit when no rally ended for this long
MAX_INSIGHT_CHARS = 90
DISPLAY_S = 3.5                     # how long the ticker pill stays on the video
NOTABLE_RALLY_SHOTS = 8
VISION_MIN_SHOTS = 2                # a rally of at least this many shots gets a snapshot audit
SNAPSHOT_SIZE = (640, 360)          # snapshot sent to the vision model
SNAPSHOT_JPEG_QUALITY = 68
SNAPSHOT_WAIT_S = 0.25              # the worker waits this long for the display loop to hand a frame over
VISION_MAX_TOKENS = 160
TEAM_LABEL = {"A": "Team A", "B": "Team B"}
SHOT_TYPES = ("Smash Winner", "Lob Winner", "Volley Winner", "Cross-Court Winner", "Down-the-Line Winner",
              "Drop Shot Winner", "Net Tap", "Passing Winner", "Winner", "Forced Error", "Unforced Error",
              "Rally Point")

SYSTEM_PROMPT = (
    "You are the lead TV commentator of a Premier Padel broadcast. A point has just finished. From the match "
    f"facts JSON write ONE crisp, energetic on-screen ticker line of at most {MAX_INSIGHT_CHARS} characters, "
    "present tense. Plain ASCII, one line, no quotes, no emojis, no hashtags, no markdown. "
    "Use ONLY facts that are in the JSON: point_won_by, rally (shots, seconds), also_won (game or set, if any), "
    "game_score_after_point, games_this_set, serving, this_point_was (BREAKPOINT / GOLDEN POINT / SET POINT: "
    "the pressure this finished point was played under), next_point_is (what the NEXT point will be: say it is "
    "coming up, never that it was won), team_stats (attack_pct = share of time at the net, distance_m = metres "
    "run, hits), notable (why the point matters). Quote scores exactly as written. "
    "Lead with the most notable fact, add at most one telling number. Call the teams Team A and Team B. Never "
    "invent player names, statistics or situations: when the JSON has no this_point_was / next_point_is key, do "
    "not mention break points, golden points or set points at all.")


VISION_PROMPT = (
    "You are the video analyst of a Premier Padel TV broadcast. You receive ONE 640x360 frame taken right after "
    "a point, with the tracking overlays drawn on it, plus the match facts JSON. Overlays: orange corner brackets "
    "and tags P1 / P2 are Team A and must be the two players on the FAR side of the net; cyan P3 / P4 are Team B, "
    "the two players on the NEAR side (closest to the camera). Reply with ONE JSON object and nothing else: "
    '{"shot_type": ..., "kit_audit_ok": ..., "kit_note": ..., "insight": ...}. '
    "shot_type = the shot that decided the point, exactly one of: " + ", ".join(SHOT_TYPES) + ". Decide from the "
    "facts first (if last_shot_by is the team that LOST the point it is an Unforced Error), then from what the "
    "frame shows; answer Rally Point when you cannot tell. "
    "kit_audit_ok = true when every visible tag sits on a real player standing on the court on the correct side "
    "of the net, with no tag on a spectator, on an empty spot, or two tags on one player; a player who is hidden "
    "or outside the frame is not an error. kit_note = at most 60 characters, never empty: what you saw, e.g. "
    "'3 tags visible, all on court players' or 'P2 tag on a spectator behind the glass'. "
    f"insight = one crisp TV ticker line of at most {MAX_INSIGHT_CHARS} characters, plain ASCII, present tense, "
    "using only facts from the JSON; quote scores exactly as written; call the teams Team A and Team B.")


SCENE_PROMPT = (
    "You are the scene supervisor of a padel tracking camera. You receive ONE frame from a fixed, elevated camera "
    "that may look through glass, a wire-mesh fence and past fence posts, with the tracker's overlays drawn on "
    "it: tags P1 / P2 (orange) must sit on the two players on the FAR side of the white-taped court net, tags "
    "P3 / P4 (cyan) on the two players on the NEAR side (closest to the camera). Reply with ONE JSON object and "
    "nothing else. Every coordinate is a fraction of the image between 0 and 1 (x to the right, y downwards): "
    '{"fence_occlusion_y_band": {"y_min": 0.0, "y_max": 0.0} or null, '
    '"static_obstructions": [{"label": "...", "tag": "P1" or null, '
    '"box": {"x_min": 0.0, "y_min": 0.0, "x_max": 0.0, "y_max": 0.0}}], '
    '"verified_players": [{"tag": "P3" or null, "half": "far" or "near", "center": {"x": 0.0, "y": 0.0}, '
    '"shirt": "yellow"}], "kit_audit_ok": true, "kit_note": "..."}. '
    "fence_occlusion_y_band = the foreground horizontal fence beam / railing bar that crosses in front of the "
    "court. It is NOT the court net (the net has a white tape on top and divides the blue court); null when "
    "there is no such bar. "
    "static_obstructions = at most 6 things that are NOT players on this court but could be mistaken for one: "
    "fence posts, pillars, wall signs (for example a yellow '-4' sign), spectators behind the glass, people "
    "outside the court. Set tag to the tracker tag / ring that sits on the object, else null. "
    "verified_players = the real players standing on the blue court, at most 4 (2 far, 2 near): the tag drawn on "
    "each (null when the player has no tag), the centre of the body and the shirt colour as ONE plain word "
    "(yellow, white, black, grey, red, blue, navy, green, orange, pink, purple, cyan). "
    "kit_audit_ok = true when every visible tag sits on a real court player on the correct side of the net. "
    "kit_note = at most 60 characters, never empty.")


def prompt_payload(ctx):
    """The match facts handed to the model: explicit team names and ready-made score strings, no engine
    configuration flags - small language models misread raw state (a `golden_point: true` rules switch became
    'Golden point!')."""
    ev, sc = ctx.get("event") or {}, ctx.get("score") or {}
    pts, games, sets = sc.get("points") or {}, sc.get("games") or {}, sc.get("sets") or {}

    def team(t):
        return TEAM_LABEL.get(t)

    def pair(d):
        return f"Team A {d.get('A', 0)} - {d.get('B', 0)} Team B"
    out = {"point_won_by": team(ev.get("team")),
           "rally": {"shots": ev.get("rally_shots"), "seconds": ev.get("rally_s")},
           "also_won": "set" if ev.get("set") else ("game" if ev.get("game") else None),
           "game_score_after_point": pair(pts), "games_this_set": pair(games), "sets": pair(sets),
           "serving": team(sc.get("server")),
           "this_point_was": ev.get("badge_before"), "next_point_is": sc.get("badge"),
           "team_stats": {TEAM_LABEL[t]: v for t, v in (ctx.get("teams") or {}).items() if t in TEAM_LABEL},
           "notable": list(ctx.get("flags") or [])}
    if ev.get("last_hitter") in TEAM_LABEL:
        out["last_shot_by"] = team(ev["last_hitter"])
    if ctx.get("last_shot"):
        out["last_shot"] = ctx["last_shot"]
    if ctx.get("players_live"):
        out["tags_expected_in_frame"] = list(ctx["players_live"])
    return {k: v for k, v in out.items() if v not in (None, {}, [])}


# =====================================================================
# .env loader (built in, no dependency)
# =====================================================================
def parse_env(text):
    """KEY=VALUE lines -> dict. Supports comments, blank lines, `export KEY=...`, single / double quotes and
    trailing ` # comments` on unquoted values."""
    out = {}
    for raw in str(text).splitlines():
        line = raw.strip().lstrip("﻿")
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, _, val = line.partition("=")
        key, val = key.strip(), val.strip()
        if not key or not all(c.isalnum() or c == "_" for c in key):
            continue
        if len(val) >= 2 and val[0] == val[-1] and val[0] in "\"'":
            val = val[1:-1]
        elif " #" in val:
            val = val.split(" #", 1)[0].rstrip()
        out[key] = val
    return out


def plausible_key(name, value):
    """True when `value` has the shape of a real key for the variable `name` (prefix and length only - the
    key is not checked online). Unknown variable names are plausible whenever they are not empty."""
    v = (value or "").strip()
    shape = KEY_SHAPES.get(name)
    if shape is None:
        return bool(v)
    return len(v) >= shape[1] and v.startswith(shape[0])


def load_env(path=ENV_FILE, override=False, environ=None):
    """Load `.env` into the environment (existing variables win unless `override`). Returns the parsed dict;
    a missing / unreadable file is simply {}.

    One exception: an API-key variable that is already set to something that cannot be a key (a leftover
    placeholder such as `your_key`, set once with `setx`) while `.env` holds a well-formed key. The file then
    wins and the correction is recorded in `ENV_NOTES` - otherwise the placeholder silently disables that cloud."""
    environ = os.environ if environ is None else environ
    try:
        with open(path, "r", encoding="utf-8-sig") as f:
            values = parse_env(f.read())
    except OSError:
        return {}
    for k, v in values.items():
        cur = environ.get(k)
        if override or not cur:
            environ[k] = v
        elif k in KEY_SHAPES and cur != v and plausible_key(k, v) and not plausible_key(k, cur):
            environ[k] = v
            note = f"{k} in the process environment is a placeholder ({len(cur)} characters) - using the key from .env"
            if note not in ENV_NOTES:
                ENV_NOTES.append(note)
    return values


# =====================================================================
# Text hygiene (the video ticker is drawn with an ASCII OpenCV font)
# =====================================================================
def clean_insight(text, limit=MAX_INSIGHT_CHARS):
    """One printable ASCII line of at most `limit` characters, cut at a word boundary."""
    if not text:
        return ""
    text = str(text).replace("—", "-").replace("–", "-").replace("’", "'").replace("‘", "'")
    text = text.replace("“", "").replace("”", "").replace("…", "...")
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    text = " ".join(text.split())                      # newlines / tabs / runs of spaces -> single spaces
    text = text.strip(" \"'`*#")
    if len(text) > limit:
        cut = text[:limit + 1]
        stop = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
        if stop >= limit // 2:                         # end on a whole sentence rather than a dangling clause
            return cut[:stop + 1]
        cut = cut[:cut.rfind(" ")] if " " in cut[limit // 2:] else text[:limit]
        text = cut.rstrip(" ,;:-")
    return text


# =====================================================================
# Local rule-based broadcast insights (instant, deterministic)
# =====================================================================
def _other(team):
    return "B" if team == "A" else "A"


def notable_flags(ev, score):
    """Why this point is worth a comment: long_rally, breakpoint, golden_point, set_point, game, set."""
    flags = []
    if int(ev.get("rally_shots") or 0) >= NOTABLE_RALLY_SHOTS:
        flags.append("long_rally")
    before = (ev.get("badge_before") or "").upper()
    if before == "BREAKPOINT":
        flags.append("breakpoint")
    if before == "GOLDEN POINT":
        flags.append("golden_point")
    if before == "SET POINT":
        flags.append("set_point")
    if ev.get("set"):
        flags.append("set")
    elif ev.get("game"):
        flags.append("game")
    nxt = ((score or {}).get("badge") or "").upper()
    if nxt in ("BREAKPOINT", "GOLDEN POINT", "SET POINT"):
        flags.append("next_" + nxt.lower().replace(" ", "_"))
    return flags


def local_insight(ctx):
    """Rule-based one-liner from the match context (same dict the OpenAI prompt gets). Never raises."""
    try:
        ev, score = ctx.get("event", {}), ctx.get("score", {})
        teams, flags = ctx.get("teams", {}), ctx.get("flags", [])
        w = ev.get("team") if ev.get("team") in TEAM_LABEL else "A"
        lo = _other(w)
        W, L = TEAM_LABEL[w], TEAM_LABEL[lo]
        shots, secs = int(ev.get("rally_shots") or 0), float(ev.get("rally_s") or 0.0)
        pts, games = score.get("points", {}), score.get("games", {})
        n = int(ctx.get("seq", 0))
        tw, tl = teams.get(w, {}), teams.get(lo, {})

        def pick(*options):
            return options[n % len(options)]
        if "set" in flags:
            hist = score.get("set_history") or []
            res = f" {hist[-1][0]}-{hist[-1][1]}" if hist else ""
            return clean_insight(f"SET {W.upper()}{res}! They close it out and take control of the match.")
        if "game" in flags:
            g = f"{games.get('A', 0)}-{games.get('B', 0)}"
            if ev.get("server_before") and ev.get("server_before") != w:
                return clean_insight(pick(f"BREAK! {W} take the serve away - games {g}.",
                                          f"{W} break! Huge momentum swing, {g} in games."))
            return clean_insight(pick(f"{W} hold serve - {g} in games.",
                                      f"Solid hold from {W}. Games {g}."))
        if "golden_point" in flags:
            return clean_insight(f"Golden point to {W}! Ice-cold under maximum pressure.")
        if "breakpoint" in flags:
            if ev.get("server_before") == w:
                return clean_insight(f"Break point saved! {W} dig in on serve.")
        if "long_rally" in flags:
            return clean_insight(pick(f"What a rally! {shots} shots in {secs:.0f} s and {W} outlast them.",
                                      f"{shots}-shot exchange! {W} win the battle of patience.",
                                      f"Marathon point: {shots} shots, {W} stay solid to the end."))
        if "next_golden_point" in flags:
            return clean_insight("Golden point coming up - one ball decides this game.")
        if "next_set_point" in flags:
            return clean_insight("Set point! One more and the set is gone.")
        if "next_breakpoint" in flags:
            srv = score.get("server")
            return clean_insight(f"Break point {TEAM_LABEL[_other(srv)] if srv in TEAM_LABEL else L} - "
                                 f"pressure on the serve.")
        aw, al = float(tw.get("attack_pct") or 0), float(tl.get("attack_pct") or 0)
        if aw - al >= 12 and aw >= 35:
            return clean_insight(f"{W} own the net: {aw:.0f}% of their time in the attack zone.")
        dw, dl = float(tw.get("distance_m") or 0), float(tl.get("distance_m") or 0)
        if dl - dw >= 25 and dl > 60:
            return clean_insight(f"{W} are making {L} run - {dl:.0f} m covered against {dw:.0f} m.")
        if shots <= 2 and shots > 0:
            return clean_insight(pick(f"Quick point for {W} - finished in {shots} shot{'s' if shots != 1 else ''}.",
                                      f"{W} strike early. {pts.get('A', 0)}-{pts.get('B', 0)}."))
        return clean_insight(pick(f"Point {W}. {pts.get('A', 0)}-{pts.get('B', 0)} in this game.",
                                  f"{W} take it after {shots} shots. {pts.get('A', 0)}-{pts.get('B', 0)}.",
                                  f"{W} edge ahead: {pts.get('A', 0)}-{pts.get('B', 0)}."))
    except Exception:
        return "Point played - the battle at the net continues."


# =====================================================================
# Shot type + kit audit: deterministic local answers (0 ms, always available)
# =====================================================================
def normalize_shot_type(value):
    """A cloud model's free text -> one of SHOT_TYPES (None when it is not a known label)."""
    if not value:
        return None
    key = "".join(c for c in str(value).lower() if c.isalnum())
    for name in SHOT_TYPES:
        if key == "".join(c for c in name.lower() if c.isalnum()):
            return name
    return None


def local_shot_type(ctx):
    """Rule-based shot label from the tracker's facts: who struck the last shot, from which zone, who won."""
    try:
        ev = ctx.get("event") or {}
        shots = int(ev.get("rally_shots") or 0)
        winner, last = ev.get("team"), ev.get("last_hitter")
        if shots <= 0 or winner not in TEAM_LABEL or last not in TEAM_LABEL:
            return "Rally Point"
        if last != winner:
            return "Unforced Error"
        zone = ((ctx.get("last_shot") or {}).get("zone") or "").lower()
        return "Volley Winner" if zone == "net" else "Winner"
    except Exception:
        return "Rally Point"


def parse_vision_reply(text):
    """The JSON object a vision model answered with -> {'shot_type', 'kit_audit_ok', 'kit_note', 'insight'}.
    Tolerates code fences and prose around the object; raises AnalystError('bad_response') otherwise."""
    if isinstance(text, dict):
        data = text
    else:
        s = str(text or "")
        a, b = s.find("{"), s.rfind("}")
        if a < 0 or b <= a:
            raise AnalystError("bad_response")
        try:
            data = json.loads(s[a:b + 1])
        except ValueError:
            raise AnalystError("bad_response") from None
    if not isinstance(data, dict):
        raise AnalystError("bad_response")
    kit = data.get("kit_audit_ok")
    if isinstance(kit, str):
        kit = {"true": True, "false": False}.get(kit.strip().lower())
    return {"shot_type": normalize_shot_type(data.get("shot_type")),
            "kit_audit_ok": kit if isinstance(kit, bool) else None,
            "kit_note": clean_insight(data.get("kit_note"), 60) or None,
            "insight": clean_insight(data.get("insight")) or None}


def _json_object(text):
    if isinstance(text, dict):
        return text
    s = str(text or "")
    a, b = s.find("{"), s.rfind("}")
    if a < 0 or b <= a:
        raise AnalystError("bad_response")
    try:
        data = json.loads(s[a:b + 1])
    except ValueError:
        raise AnalystError("bad_response") from None
    if not isinstance(data, dict):
        raise AnalystError("bad_response")
    return data


def _unit(v):
    """A model's coordinate -> 0..1 (per-mille values such as 482 are accepted as well), or None."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if f != f or f < -0.05:
        return None
    if f > 1.5:
        f /= 1000.0
    return min(1.0, max(0.0, f)) if f <= 1.05 else None


def _slot_of(tag):
    """'P3' / 'p3' / 3 -> 3; anything else -> None."""
    s = str(tag if tag is not None else "").strip().upper().lstrip("P")
    return int(s) if s in ("1", "2", "3", "4") else None


def _norm_box(raw):
    if isinstance(raw, dict):
        vals = [_unit(raw.get(k)) for k in ("x_min", "y_min", "x_max", "y_max")]
    elif isinstance(raw, (list, tuple)) and len(raw) == 4:
        vals = [_unit(v) for v in raw]
    else:
        return None
    if any(v is None for v in vals):
        return None
    x1, y1, x2, y2 = min(vals[0], vals[2]), min(vals[1], vals[3]), max(vals[0], vals[2]), max(vals[1], vals[3])
    return (x1, y1, x2, y2) if x2 - x1 >= 0.004 and y2 - y1 >= 0.004 else None


def parse_scene_reply(text):
    """The scene supervisor's JSON -> a clean dict in image-normalised coordinates:

        {"fence_band": (y_min, y_max) | None,
         "obstructions": [{"label", "box": (x_min, y_min, x_max, y_max), "slot": 1..4 | None}],     (<= 6)
         "players": [{"slot": 1..4 | None, "half": "far" | "near" | None, "center": (x, y), "shirt"}],  (<= 4)
         "kit_audit_ok": bool | None, "kit_note": str | None}

    Malformed entries are dropped one by one; raises AnalystError('bad_response') when there is no JSON object."""
    data = _json_object(text)
    band = data.get("fence_occlusion_y_band")
    if isinstance(band, dict):
        band = [band.get("y_min"), band.get("y_max")]
    fence = None
    if isinstance(band, (list, tuple)) and len(band) == 2:
        y0, y1 = _unit(band[0]), _unit(band[1])
        if y0 is not None and y1 is not None and abs(y1 - y0) >= 0.005:
            fence = (min(y0, y1), max(y0, y1))
    obstructions = []
    raw_obs = data.get("static_obstructions")
    if not isinstance(raw_obs, list):
        raw_obs = data.get("false_positive_boxes") if isinstance(data.get("false_positive_boxes"), list) else []
    for ob in raw_obs[:6]:
        box = _norm_box(ob.get("box") if isinstance(ob, dict) else ob)
        if box is None:
            continue
        label = clean_insight(ob.get("label"), 40) if isinstance(ob, dict) else ""
        obstructions.append({"label": label or "obstruction", "box": box,
                             "slot": _slot_of(ob.get("tag")) if isinstance(ob, dict) else None})
    players = []
    for vp in (data.get("verified_players") if isinstance(data.get("verified_players"), list) else [])[:4]:
        if not isinstance(vp, dict):
            continue
        c = vp.get("center")
        if isinstance(c, dict):
            c = [c.get("x"), c.get("y")]
        if not isinstance(c, (list, tuple)) or len(c) != 2:
            continue
        cx, cy = _unit(c[0]), _unit(c[1])
        if cx is None or cy is None:
            continue
        half = str(vp.get("half") or "").strip().lower()
        players.append({"slot": _slot_of(vp.get("tag")), "half": half if half in ("far", "near") else None,
                        "center": (cx, cy), "shirt": clean_insight(vp.get("shirt"), 20).lower() or None})
    kit = data.get("kit_audit_ok")
    if isinstance(kit, str):
        kit = {"true": True, "false": False}.get(kit.strip().lower())
    return {"fence_band": fence, "obstructions": obstructions, "players": players,
            "kit_audit_ok": kit if isinstance(kit, bool) else None,
            "kit_note": clean_insight(data.get("kit_note"), 60) or None}


def encode_snapshot(frame, size=SNAPSHOT_SIZE, quality=SNAPSHOT_JPEG_QUALITY):
    """BGR frame -> small JPEG bytes for the vision audit (worker thread). None when OpenCV is unavailable."""
    try:
        import cv2
        if (frame.shape[1], frame.shape[0]) != tuple(size):
            frame = cv2.resize(frame, tuple(size), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        return buf.tobytes() if ok else None
    except Exception:
        return None


# =====================================================================
# HTTP transport (stdlib http.client with keep-alive: no TLS handshake on every call)
# =====================================================================
class AnalystError(Exception):
    def __init__(self, kind, retry_after=None):
        super().__init__(kind)
        self.kind = kind    # timeout | offline | rate_limited | quota | auth | not_found | http | bad_response
        self.retry_after = retry_after


class KeepAliveHttp:
    """POST JSON over a pooled keep-alive connection per host. -> (status, text, headers). Network failures
    raise AnalystError('timeout' | 'offline'); HTTP error statuses are returned, not raised. A call abandoned
    by its deadline simply keeps its own connection until it returns - nobody else ever waits for it."""

    def __init__(self):
        self._idle = {}
        self._lock = threading.Lock()

    def __call__(self, url, headers, body, timeout):
        u = urllib.parse.urlsplit(url)
        host_key = (u.scheme, u.netloc)
        path = (u.path or "/") + ("?" + u.query if u.query else "")
        for attempt in (0, 1):
            with self._lock:
                conn = self._idle.pop(host_key, None)
            fresh = conn is None
            try:
                if fresh:
                    cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
                    conn = cls(u.netloc, timeout=timeout)
                else:
                    conn.timeout = timeout
                    if conn.sock is not None:
                        conn.sock.settimeout(timeout)
                conn.request("POST", path, body=body, headers=headers)
                resp = conn.getresponse()
                data = resp.read()
                status, hdrs = resp.status, {k.lower(): v for k, v in resp.getheaders()}
                with self._lock:
                    if host_key not in self._idle and not resp.will_close:
                        self._idle[host_key], conn = conn, None
                if conn is not None:
                    conn.close()
                return status, data.decode("utf-8", "replace"), hdrs
            except (socket.timeout, TimeoutError):
                self._close(conn)
                raise AnalystError("timeout") from None
            except (http.client.HTTPException, ConnectionError, OSError):
                self._close(conn)
                if fresh or attempt:
                    raise AnalystError("offline") from None
                # a keep-alive connection the server closed while idle: one retry on a fresh connection
        raise AnalystError("offline")

    @staticmethod
    def _close(conn):
        try:
            if conn is not None:
                conn.close()
        except Exception:
            pass

    def close(self):
        """Drop the idle connections (shutdown / tests)."""
        with self._lock:
            conns, self._idle = list(self._idle.values()), {}
        for conn in conns:
            self._close(conn)


DEFAULT_HTTP = KeepAliveHttp()


def _raise_for_status(status, headers):
    """HTTP status of a cloud reply -> AnalystError (nothing for 200). The key is never part of a message."""
    if status == 200:
        return
    if status == 429:
        retry = None
        try:
            retry = float((headers or {}).get("retry-after"))
        except (TypeError, ValueError):
            pass
        raise AnalystError("rate_limited", retry)
    if status in (401, 403):
        raise AnalystError("auth")
    if status == 404:
        raise AnalystError("not_found")
    raise AnalystError("http")


def openai_request(api_key, ctx, timeout=REQUEST_TIMEOUT_S, url=OPENAI_URL, model=OPENAI_MODEL, http=None,
                   system=SYSTEM_PROMPT, jpeg=None, max_tokens=48):
    """One chat-completion call with the match facts `ctx` (see `prompt_payload`); with `jpeg` the snapshot is
    attached (gpt-4o-mini vision, low detail) and a JSON object is requested. Returns the raw text or raises
    AnalystError. The key never appears in an exception message."""
    facts = json.dumps(ctx, separators=(",", ":"))
    if jpeg is None:
        user = facts
    else:
        user = [{"type": "text", "text": facts},
                {"type": "image_url", "image_url": {
                    "url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii"), "detail": "low"}}]
    body = {"model": model, "temperature": 0.7 if jpeg is None else 0.4, "max_tokens": int(max_tokens),
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    if jpeg is not None:
        body["response_format"] = {"type": "json_object"}
    status, text, headers = (http or DEFAULT_HTTP)(url, {
        "Authorization": "Bearer " + api_key, "Content-Type": "application/json",
        "User-Agent": "padeliq-analyst/2.0"}, json.dumps(body).encode("utf-8"), timeout)
    _raise_for_status(status, headers)
    try:
        return json.loads(text)["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError, ValueError):
        raise AnalystError("bad_response") from None


# =====================================================================
# Cloud providers
# =====================================================================
class _Provider:
    """Health bookkeeping shared by both clouds: configured key, cool-off after failures, rejected key."""
    name = "?"

    def __init__(self, key, timeout_s):
        self.key = (key or "").strip()
        self.timeout_s = float(timeout_s)
        self.auth_failed = False
        self.off_until = 0.0
        self.fail_streak = 0
        self.stats = {"requests": 0, "ok": 0, "failed": 0, "last_error": None, "last_latency_ms": None}

    @property
    def configured(self):
        return bool(self.key) and not self.auth_failed

    def available(self, now):
        return self.configured and now >= self.off_until

    def note_ok(self, ms):
        self.fail_streak = 0
        self.stats["ok"] += 1
        self.stats["last_error"] = None
        self.stats["last_latency_ms"] = round(ms, 1)

    def note_fail(self, exc, now, min_cool):
        """Cool-off that grows with consecutive failures, so a dead cloud is skipped instead of waited for."""
        self.fail_streak += 1
        self.stats["failed"] += 1
        self.stats["last_error"] = exc.kind
        if exc.kind == "auth":
            self.auth_failed = True                      # a rejected key is not retried this session
        cool = exc.retry_after if exc.retry_after else min(300.0, 20.0 * (2 ** (self.fail_streak - 1)))
        self.off_until = now + max(float(min_cool), float(cool))

    def public(self, now):
        return {"configured": bool(self.key), "healthy": self.available(now), "key_rejected": self.auth_failed,
                "cooling_off_s": round(max(0.0, self.off_until - now), 1), **self.stats}


class OpenAIProvider(_Provider):
    name = "OPENAI"

    def __init__(self, key, http=None, timeout_s=REQUEST_TIMEOUT_S, transport=None, model=OPENAI_MODEL):
        super().__init__(key, timeout_s)
        self.http, self.model = http, model
        self.transport = transport          # optional legacy text transport: fn(api_key, facts, timeout) -> text

    def commentary(self, facts):
        if self.transport is not None:
            return self.transport(self.key, facts, self.timeout_s)
        return openai_request(self.key, facts, self.timeout_s, model=self.model, http=self.http)

    def vision(self, facts, jpeg):
        text = openai_request(self.key, facts, self.timeout_s, model=self.model, http=self.http,
                              system=VISION_PROMPT, jpeg=jpeg, max_tokens=VISION_MAX_TOKENS)
        return parse_vision_reply(text)

    def public(self, now):
        return dict(super().public(now), model=self.model)


class GeminiProvider(_Provider):
    """Google Gemini over the Generative Language REST API, with a probing auth adapter.

    Keys come in two shapes: classic `AIza...` API keys and the newer `AQ.` tokens. The adapter tries, per model
    (`gemini-2.5-flash`, then `gemini-2.0-flash`):
        1. `x-goog-api-key: <key>` header      2. `?key=<key>` query string
        3. `Authorization: Bearer <key>`       (only after a 401 / 403 on the API-key styles)
    A retired / unknown model (404) moves on to the next model. The first route that answers HTTP 200 is locked
    (`self.route`) and used for every later call; if it ever returns 401 / 403 the route is forgotten and
    re-probed once."""
    name = "GEMINI"
    AUTH_STYLES = ("x-goog-api-key", "query", "bearer")

    def __init__(self, key, http=None, timeout_s=GEMINI_TIMEOUT_S, models=GEMINI_MODELS, base_url=GEMINI_URL):
        super().__init__(key, timeout_s)
        self.http = http
        self.models = tuple(models)
        self.base_url = base_url
        self.route = None                   # (model, auth style) that answered 200
        self.probe_result = None            # {"ok", "route", "ms", "error", "attempts"} of the startup probe
        self.attempts = []                  # (model, auth style, status / error kind) of the last discovery

    def _post(self, model, style, body, timeout):
        url = self.base_url.format(model=model)
        headers = {"Content-Type": "application/json", "User-Agent": "padeliq-analyst/2.0"}
        if style == "x-goog-api-key":
            headers["x-goog-api-key"] = self.key
        elif style == "query":
            url += "?key=" + urllib.parse.quote(self.key, safe="")
        else:
            headers["Authorization"] = "Bearer " + self.key
        return (self.http or DEFAULT_HTTP)(url, headers, json.dumps(body).encode("utf-8"), timeout)

    @staticmethod
    def _check_quota(status, text):
        """HTTP 429 because the Google project ran out of budget / quota (not a momentary rate limit): waiting a
        few seconds will not help, so it gets its own error kind and a long cool-off."""
        if status == 429 and any(s in text for s in ("spending cap", "exceeded your current quota", "billing")):
            raise AnalystError("quota", GEMINI_QUOTA_COOL_S)

    def _generate(self, body_for, timeout):
        """POST through the locked route, or discover one. `body_for(model)` builds the request body."""
        if self.route is not None:
            model, style = self.route
            status, text, headers = self._post(model, style, body_for(model), timeout)
            if status == 400 and "API_KEY_INVALID" in text:
                status = 401
            if status in (401, 403, 404):
                self.route = None                        # key / model changed under us: discover again below
            else:
                self._check_quota(status, text)
                _raise_for_status(status, headers)
                return self._text(text)
        self.attempts = []
        auth_error = None
        for model in self.models:
            for style in self.AUTH_STYLES:
                if style == "bearer" and auth_error is None:
                    continue                             # Bearer is only the answer to a 401 / 403
                status, text, headers = self._post(model, style, body_for(model), timeout)
                if status == 400 and "API_KEY_INVALID" in text:
                    status = 401                         # Google's "API key not valid" comes as a 400
                self.attempts.append((model, style, status))
                if status == 200:
                    self.route = (model, style)
                    return self._text(text)
                if status in (401, 403):
                    auth_error = status
                    continue                             # next auth style (query, then Bearer)
                if status == 404:
                    break                                # this model is gone: try the next model
                self._check_quota(status, text)
                _raise_for_status(status, headers)       # 429 / 5xx: transient, not a routing question
            else:
                if auth_error is not None:
                    raise AnalystError("auth")           # every auth style was refused for this model
        raise AnalystError("auth" if auth_error is not None else "not_found")

    @staticmethod
    def _text(raw):
        try:
            cand = json.loads(raw)["candidates"][0]
            text = "".join(p.get("text", "") for p in cand["content"].get("parts", []))
        except (KeyError, IndexError, TypeError, ValueError, AttributeError):
            raise AnalystError("bad_response") from None
        if not text.strip():
            raise AnalystError("bad_response")
        return text

    @staticmethod
    def _config(model, max_tokens, temperature, as_json=False):
        cfg = {"temperature": temperature, "maxOutputTokens": int(max_tokens)}
        if as_json:
            cfg["responseMimeType"] = "application/json"
        if model.startswith("gemini-2.5"):
            cfg["thinkingConfig"] = {"thinkingBudget": 0}    # no hidden reasoning pass: latency is the budget
        return cfg

    def probe(self, timeout=GEMINI_PROBE_TIMEOUT_S):
        """One tiny request to learn whether - and how - this key is accepted. Never raises."""
        t0 = time.perf_counter()
        res = {"ok": False, "route": None, "ms": None, "error": None}
        try:
            self._generate(lambda m: {"contents": [{"role": "user", "parts": [{"text": "Reply with the word OK."}]}],
                                      "generationConfig": self._config(m, 8, 0.0)}, timeout)
            res.update(ok=True, route=list(self.route))
        except AnalystError as exc:
            res["error"] = exc.kind
            if exc.kind == "auth":
                self.auth_failed = True
        except Exception:
            res["error"] = "http"
        res["ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
        res["attempts"] = [list(a) for a in self.attempts]
        self.probe_result = res
        return res

    def commentary(self, facts):
        return self._generate(lambda m: {
            "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": json.dumps(facts, separators=(",", ":"))}]}],
            "generationConfig": self._config(m, 60, 0.7)}, self.timeout_s)

    def vision(self, facts, jpeg):
        b64 = base64.b64encode(jpeg).decode("ascii")
        text = self._generate(lambda m: {
            "systemInstruction": {"parts": [{"text": VISION_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": json.dumps(facts, separators=(",", ":"))},
                                                    {"inlineData": {"mimeType": "image/jpeg", "data": b64}}]}],
            "generationConfig": self._config(m, VISION_MAX_TOKENS, 0.4, as_json=True)}, self.timeout_s)
        return parse_vision_reply(text)

    def scene(self, facts, jpeg, timeout=SCENE_TIMEOUT_S):
        """Scene & obstruction audit of one HUD frame -> `parse_scene_reply` dict."""
        b64 = base64.b64encode(jpeg).decode("ascii")
        text = self._generate(lambda m: {
            "systemInstruction": {"parts": [{"text": SCENE_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": json.dumps(facts, separators=(",", ":"))},
                                                    {"inlineData": {"mimeType": "image/jpeg", "data": b64}}]}],
            "generationConfig": self._config(m, SCENE_MAX_TOKENS, 0.1, as_json=True)}, timeout)
        return parse_scene_reply(text)

    def public(self, now):
        return dict(super().public(now), model=self.route[0] if self.route else self.models[0],
                    auth=self.route[1] if self.route else None, probe=self.probe_result)


# =====================================================================
# Background scene & obstruction supervisor (Gemini vision)
# =====================================================================
class SceneSupervisor:
    """Gemini as a slow second pair of eyes on the whole picture. Costs the live engine nothing:

      * `request(reason)`      display loop: one attribute write (calibration lock, missing / frozen slot)
      * `offer_frame(frame)`   display loop: one attribute read unless a snapshot is due, then ONE frame copy
      * `take()`               display loop: one attribute read; the newest unread audit result or None
      * everything else (JPEG encoding, the HTTPS call, parsing) runs in this object's own daemon thread

    An audit is due when a trigger is pending and the last audit is at least `min_gap_s` old, or when
    `interval_s` passed. Only Gemini is used (coarse models cannot localise a fence post); while Gemini is
    unavailable the supervisor idles and the local static-scene model keeps working on its own. The result
    also refreshes the analyst's kit audit, so no second periodic vision call is made for that."""

    def __init__(self, analyst, interval_s=SCENE_INTERVAL_S, min_gap_s=SCENE_MIN_GAP_S, timeout_s=SCENE_TIMEOUT_S,
                 start=True):
        self.an = analyst
        self.interval_s, self.min_gap_s, self.timeout_s = float(interval_s), float(min_gap_s), float(timeout_s)
        self.result = None                  # newest audit (kept for `state()`)
        self._fresh = None                  # ... until the display loop took it
        self.seq = 0
        self._trigger = None
        self._last = -1e9
        self._fails = 0
        self._want = False                  # the worker wants one HUD frame
        self._frame = None                  # (frame copy, meta, clock time)
        self._evt = threading.Event()
        self.stats = {"requests": 0, "ok": 0, "failed": 0, "last_error": None, "last_latency_ms": None,
                      "last_trigger": None}
        self.running = True
        self.thread = None
        if start:
            self.thread = threading.Thread(target=self._loop, name="PadelIQ-scene", daemon=True)
            self.thread.start()

    # ------------------------------------------------------------------ live side (never blocks)
    def request(self, reason="tracker"):
        """Ask for an audit soon (rate-limited by `min_gap_s`). Never blocks."""
        if self._trigger is None:
            self._trigger = str(reason)

    def offer_frame(self, frame, meta_fn=None):
        if not self._want or frame is None:
            return False
        try:
            self._want = False
            meta = meta_fn() if meta_fn is not None else None
            self._frame = (frame.copy(), meta, self.an.clock())
            self._evt.set()
            return True
        except Exception:
            return False

    def take(self):
        res = self._fresh
        if res is not None:
            self._fresh = None
        return res

    def state(self, now=None):
        now = self.an.clock() if now is None else now
        r = self.result
        return {"enabled": self.running, "stats": dict(self.stats),
                "last": None if r is None else {
                    "seq": r["seq"], "trigger": r["trigger"], "age_s": round(max(0.0, now - r["t"]), 1),
                    "fence_band": r["fence_band"], "obstructions": [o["label"] for o in r["obstructions"]],
                    "players": len(r["players"]), "kit_audit_ok": r["kit_audit_ok"]}}

    def stop(self):
        self.running = False
        self._evt.set()

    # ------------------------------------------------------------------ worker side
    def due(self, now):
        if not (self.an.enabled and self.an.vision_enabled and self.an.gemini.available(now)):
            return False
        since = now - self._last
        if self._trigger is not None and since >= self.min_gap_s:
            return True
        return since >= min(120.0, self.interval_s * (2 ** min(self._fails, 3)))

    def tick(self, now=None, wait_s=SNAPSHOT_WAIT_S):
        """One worker step (callable in tests): returns the audit result when one was produced, else None."""
        an = self.an
        now = an.clock() if now is None else now
        if not self.due(now):
            return None
        if self._frame is None:
            if not self._want:
                self._evt.clear()
                self._want = True                        # the display loop answers on its next tick
            self._evt.wait(wait_s)
            if self._frame is None:
                return None
        (frame, meta, t_frame), self._frame = self._frame, None
        jpeg = encode_snapshot(frame, SCENE_SNAPSHOT_SIZE, 72)
        if jpeg is None:
            return None
        reason, self._trigger = self._trigger or "periodic", None
        self._last = now
        self.stats["requests"] += 1
        self.stats["last_trigger"] = reason
        g = an.gemini
        g.stats["requests"] += 1
        an.stats["gemini_requests"] += 1
        facts = {"task": "scene and obstruction audit", "trigger": reason}
        if isinstance(meta, dict) and meta.get("tags"):
            facts["tags_drawn"] = meta["tags"]
        t0 = time.perf_counter()
        try:
            res = g.scene(facts, jpeg, self.timeout_s)
        except AnalystError as exc:
            return self._failed(exc, an.clock())
        except Exception:
            return self._failed(AnalystError("http"), an.clock())
        ms = (time.perf_counter() - t0) * 1000.0
        g.note_ok(ms)
        an.stats["gemini_ok"] += 1
        self._fails = 0
        self.stats["ok"] += 1
        self.stats["last_error"] = None
        self.stats["last_latency_ms"] = round(ms, 1)
        self.seq += 1
        t = an.clock()
        res.update(seq=self.seq, t=t, frame_t=t_frame, trigger=reason, source=g.name,
                   slot_boxes=(meta or {}).get("slot_boxes") if isinstance(meta, dict) else None)
        if res.get("kit_audit_ok") is not None:          # the scene audit doubles as the periodic kit audit
            an.audit = {"ok": bool(res["kit_audit_ok"]), "note": res.get("kit_note"), "source": g.name, "t": t,
                        "trigger": "scene"}
            an.stats["audits"] += 1
            an.stats["vision_ok"] += 1
        an._last_vision = t
        self.result = self._fresh = res
        return res

    def _failed(self, exc, now):
        self._fails += 1
        self.stats["failed"] += 1
        self.stats["last_error"] = exc.kind
        if exc.kind not in ("timeout", "bad_response"):  # a slow / garbled audit is not a dead cloud
            self.an.gemini.note_fail(exc, now, self.an.min_interval_s)
        return None

    def _loop(self):
        while self.running:
            try:
                self.tick()
            except Exception:                            # belt and braces: the thread never dies
                pass
            time.sleep(0.25)


# =====================================================================
# Background analyst: Gemini <-> OpenAI <-> local
# =====================================================================
class BroadcastAnalyst:
    """Optional, never-blocking dual-cloud broadcast analyst. See the module docstring.

    Keys: pass `api_key` (OpenAI) / `gemini_key` explicitly, or leave BOTH as None to read `OPENAI_API_KEY` and
    `GEMINI_API_KEY` from the environment / `.env`. An explicitly constructed analyst never reads the
    environment for the other key."""

    def __init__(self, api_key=None, enabled=True, env_path=ENV_FILE, transport=None, context_fn=None,
                 timeout_s=REQUEST_TIMEOUT_S, min_interval_s=MIN_REQUEST_INTERVAL_S, display_s=DISPLAY_S,
                 start=True, clock=time.time, gemini_key=None, http=None, vision=True,
                 gemini_timeout_s=GEMINI_TIMEOUT_S, audit_interval_s=AUDIT_INTERVAL_S, probe=True, log_fn=None,
                 scene=False, probe_timeout_s=GEMINI_PROBE_TIMEOUT_S, probe_retry_s=GEMINI_PROBE_RETRY_S):
        load_env(env_path)
        if api_key is None and gemini_key is None:
            api_key = os.environ.get("OPENAI_API_KEY", "")
            gemini_key = os.environ.get("GEMINI_API_KEY", "")
        self.openai = OpenAIProvider(api_key or "", http=http, timeout_s=timeout_s, transport=transport)
        self.gemini = GeminiProvider(gemini_key or "", http=http, timeout_s=gemini_timeout_s)
        self.enabled = bool(enabled)
        self.vision_enabled = bool(vision)
        self.context_fn = context_fn                     # optional: () -> live stats (teams, last shot, kit check)
        self.timeout_s = float(timeout_s)
        self.min_interval_s = float(min_interval_s)
        self.audit_interval_s = float(audit_interval_s)
        self.display_s = float(display_s)
        self.clock = clock
        self.log_fn = log_fn
        self.probe_timeout_s = float(probe_timeout_s)
        self.probe_retry_s = tuple(float(v) for v in (probe_retry_s or ()))
        self.queue = queue.Queue(maxsize=2)
        self.current = None                 # the insight on air: text, source, shot type, kit audit ...
        self.audit = None                   # latest kit audit (point or periodic): ok, note, source, t
        self.seq = 0
        self.stats = {"points": 0, "openai_requests": 0, "openai_ok": 0, "gemini_requests": 0, "gemini_ok": 0,
                      "vision_ok": 0, "vision_failed": 0, "audits": 0, "fallbacks": 0, "throttled": 0, "dropped": 0,
                      "last_latency_ms": None, "last_error": None}
        self._last_round = -1e9             # last cloud round for a point (commentary throttle)
        self._last_vision = -1e9            # last vision request of any kind (audit cadence)
        self._frame_req = None              # the worker wants one HUD frame (request id); read by the display loop
        self._frame = None                  # (request id, frame copy) handed over by the display loop
        self._frame_evt = threading.Event()
        self.running = True
        self._stop_evt = threading.Event()
        self.thread = None
        # Optional scene & obstruction supervisor (Gemini vision, own thread). Off unless asked for.
        self.scene = SceneSupervisor(self, start=bool(start and self.enabled and self.vision_enabled)) \
            if scene else None
        while ENV_NOTES:
            self._log("AI analyst: " + ENV_NOTES.pop(0))
        if start and self.enabled:
            self.thread = threading.Thread(target=self._loop, name="PadelIQ-analyst", daemon=True)
            self.thread.start()
            if probe and self.gemini.configured:
                threading.Thread(target=self._startup_probe, name="PadelIQ-analyst-probe", daemon=True).start()

    # ------------------------------------------------------------------ live side (never blocks)
    @property
    def openai_configured(self):
        return self.openai.configured

    @property
    def gemini_configured(self):
        return self.gemini.configured

    @property
    def _key(self):                          # legacy name (OpenAI key); never exported
        return self.openai.key

    @property
    def mode(self):
        """Badge text: the clouds that are live right now - GEMINI+OPENAI, OPENAI, GEMINI - or LOCAL when none
        is configured / healthy (cool-off after a failure, rejected key). Which engine wrote a given insight is
        in that insight's own `source` / `vision_source` (a point inside the 12 s throttle is answered locally
        while the clouds stay healthy)."""
        now = self.clock()
        names = [p.name for p in (self.gemini, self.openai) if p.available(now)]
        return "+".join(names) if names else "LOCAL"

    def build_context(self, ev):
        """Compact, JSON-serialisable match context for one finished point (no personal data)."""
        score = ev.get("score") or {}
        extra = {}
        if self.context_fn is not None:
            try:
                extra = self.context_fn() or {}
            except Exception:
                extra = {}
        event = {k: ev.get(k) for k in ("team", "game", "set", "rally_shots", "rally_s", "auto", "badge_before",
                                        "server_before", "last_hitter")}
        ctx = {"event": event,
               "score": {k: score.get(k) for k in ("points", "games", "sets", "set_history", "server", "tiebreak",
                                                   "badge", "golden_point")},
               "rallies": (score.get("stats") or {}),
               "teams": extra.get("teams") or {}}
        for k in ("ball_kmh", "match_s", "last_shot", "players_live", "kit_local_ok", "kit_local_note"):
            if extra.get(k) is not None:
                ctx[k] = extra[k]
        ctx["flags"] = notable_flags(event, score)
        return ctx

    def on_point(self, ev):
        """Score-engine listener: queue this point for the analyst. Never blocks, never raises. A rally of at
        least VISION_MIN_SHOTS also asks the display loop for one HUD frame (see `offer_frame`)."""
        if not self.enabled or not self.running:
            return False
        try:
            self.stats["points"] += 1
            ctx = self.build_context(ev)
            self.seq += 1
            ctx["seq"] = self.seq
            if self.vision_enabled and int(ev.get("rally_shots") or 0) >= VISION_MIN_SHOTS:
                ctx["_want_frame"] = self.seq
                self._frame_evt.clear()
                self._frame_req = self.seq
            try:
                self.queue.put_nowait(ctx)
            except queue.Full:                           # drop the oldest pending point, keep the newest
                try:
                    self.queue.get_nowait()
                    self.stats["dropped"] += 1
                except queue.Empty:
                    pass
                try:
                    self.queue.put_nowait(ctx)
                except queue.Full:
                    self.stats["dropped"] += 1
            return True
        except Exception:
            return False

    def offer_frame(self, frame, meta_fn=None):
        """Display / render loop, once per tick after the HUD is drawn. Costs two attribute reads unless a
        worker asked for a snapshot; then it keeps ONE private copy of the frame (the caller may reuse its
        buffer) - resizing and JPEG encoding happen in the analyst threads. Never blocks.
        `meta_fn()` (optional) is called only when the scene supervisor takes the frame: the tracker's slot
        boxes at that instant, so a later verdict is applied to the slots as they were in the picture."""
        sc = self.scene
        if sc is not None and sc._want:
            sc.offer_frame(frame, meta_fn)
        req = self._frame_req
        if req is None or frame is None:
            return False
        try:
            self._frame_req = None
            self._frame = (req, frame.copy())
            self._frame_evt.set()
            return True
        except Exception:
            return False

    def ticker(self, now=None):
        """(text, source) while the pill should be on screen, else None. A specific shot label leads the line."""
        cur = self.current
        if cur is None:
            return None
        now = self.clock() if now is None else now
        if not (cur["t"] <= now < cur["until"]):
            return None
        shot = cur.get("shot_type")
        text = cur["text"]
        if shot and shot not in ("Rally Point", "Winner") and cur.get("shot_source") != "LOCAL":
            text = f"{shot.upper()} | {text}"
        return text, cur["source"]

    def state(self, now=None):
        """Dashboard / `/api/state` payload. Contains no secret (only whether keys are configured)."""
        now = self.clock() if now is None else now
        cur, aud = self.current, self.audit
        mode = self.mode
        return {"enabled": self.enabled, "mode": mode, "badge": "AI ANALYST: " + mode.replace("+", " + "),
                "openai_configured": self.openai_configured, "gemini_configured": self.gemini_configured,
                "vision_enabled": self.vision_enabled, "model": OPENAI_MODEL,
                "providers": {"gemini": self.gemini.public(now), "openai": self.openai.public(now)},
                "shot_type": None if cur is None else cur.get("shot_type"),
                "kit_audit_ok": None if aud is None else aud.get("ok"),
                "insight": None if cur is None else {
                    "text": cur["text"], "source": cur["source"], "seq": cur["seq"], "flags": cur["flags"],
                    "shot_type": cur.get("shot_type"), "shot_source": cur.get("shot_source"),
                    "kit_audit_ok": cur.get("kit_audit_ok"), "kit_note": cur.get("kit_note"),
                    "vision_source": cur.get("vision_source"),
                    "t": round(cur["t"], 2), "age_s": round(max(0.0, now - cur["t"]), 1),
                    "showing": bool(cur["t"] <= now < cur["until"])},
                "kit_audit": None if aud is None else dict(aud, t=round(aud["t"], 2),
                                                           age_s=round(max(0.0, now - aud["t"]), 1)),
                "scene": None if self.scene is None else self.scene.state(now),
                "stats": dict(self.stats)}

    def stop(self):
        self.running = False
        self._stop_evt.set()
        if self.scene is not None:
            self.scene.stop()
        try:
            self.queue.put_nowait(None)
        except queue.Full:
            pass

    # ------------------------------------------------------------------ worker side
    def _log(self, msg):
        if self.log_fn is not None:
            try:
                self.log_fn(msg)
            except Exception:
                pass

    def _startup_probe(self):
        """Background check of the Gemini key at start-up: `probe_timeout_s` (4 s) per attempt, and network
        trouble (timeout / offline / 5xx / 429 while the camera and OpenVINO are still starting) is retried
        after the `probe_retry_s` pauses. A rejected key is final. Console log only - never the HUD."""
        res, tries = None, 0
        for pause in (0.0,) + self.probe_retry_s:
            if pause and self._stop_evt.wait(pause):
                break
            tries += 1
            res = self.gemini.probe(self.probe_timeout_s)
            if res["ok"] or res["error"] in ("auth", "not_found", "quota"):
                break
        if res is None:
            return None
        if res["ok"]:
            self._log(f"AI analyst: Gemini key accepted ({res['route'][0]} via {res['route'][1]}, {res['ms']:.0f} ms"
                      + (f", attempt {tries}" if tries > 1 else "") + ") "
                      f"-> Gemini vision audits + " + ("OpenAI" if self.openai.configured else "Gemini") + " ticker.")
        else:
            why = res["error"]
            if why == "auth":
                why = "key rejected by Google - check GEMINI_API_KEY"
            elif why == "quota":                         # the key works, the Google project is out of budget
                self.gemini.note_fail(AnalystError("quota", GEMINI_QUOTA_COOL_S), self.clock(), self.min_interval_s)
                why = ("key accepted, but the Google project hit its spending cap / quota (HTTP 429) - raise it at "
                       f"https://ai.studio/spend; asked again every {GEMINI_QUOTA_COOL_S / 60.0:.0f} min")
            else:                                        # network trouble at start-up: Gemini rejoins by itself
                self.gemini.note_fail(AnalystError(res["error"] or "http"), self.clock(), self.min_interval_s)
                why += f" after {tries} attempt{'s' if tries != 1 else ''}, retried automatically"
            self._log(f"AI analyst: Gemini probe failed ({why}) -> "
                      + ("OpenAI gpt-4o-mini handles vision + ticker." if self.openai.configured
                         else "local insights only."))
        return res

    def _loop(self):
        while self.running:
            try:
                ctx = self.queue.get(timeout=0.5)
            except queue.Empty:
                try:
                    self._audit_tick()
                except Exception:
                    pass
                continue
            if ctx is None or not self.running:
                continue
            try:
                self.process(ctx)
            except Exception:                            # belt and braces: the thread never dies
                pass

    def _with_deadline(self, jobs):
        """Run {name: (provider, fn)} concurrently, each bounded by its provider's deadline (a stalled socket can
        never hold the analyst longer). -> {name: ("ok", value) | ("err", AnalystError)}; bookkeeping included."""
        boxes, threads, t0 = {}, {}, time.perf_counter()

        def runner(name, fn):
            try:
                boxes[name] = ("ok", fn())
            except AnalystError as exc:
                boxes[name] = ("err", exc)
            except Exception:
                boxes[name] = ("err", AnalystError("http"))
        for name, (prov, fn) in jobs.items():
            prov.stats["requests"] += 1
            self.stats[prov.name.lower() + "_requests"] += 1
            t = threading.Thread(target=runner, args=(name, fn), name="PadelIQ-analyst-http", daemon=True)
            t.start()
            threads[name] = t
        out = {}
        for name, (prov, _) in jobs.items():
            threads[name].join(max(0.0, prov.timeout_s - (time.perf_counter() - t0)))
            res = boxes.get(name) if not threads[name].is_alive() else None
            if res is None:
                res = ("err", AnalystError("timeout"))
            if res[0] == "ok" and name == "com" and not clean_insight(res[1]):
                res = ("err", AnalystError("bad_response"))
            ms = (time.perf_counter() - t0) * 1000.0
            if res[0] == "ok":
                prov.note_ok(ms)
                self.stats[prov.name.lower() + "_ok"] += 1
            else:
                prov.note_fail(res[1], self.clock(), self.min_interval_s)
                self.stats["last_error"] = res[1].kind
            out[name] = res
        return out

    def _take_jpeg(self, ctx):
        """The snapshot for this point: an injected JPEG, or the frame the display loop handed over."""
        if ctx.get("_jpeg") is not None:
            return ctx.pop("_jpeg")
        want = ctx.pop("_want_frame", None)
        if want is None or not self.vision_enabled:
            return None
        if self._frame is None:
            self._frame_evt.wait(SNAPSHOT_WAIT_S)        # the display loop offers it on its next tick (~16 ms)
        got, self._frame = self._frame, None
        if got is None:
            self._frame_req = None                       # no display loop running: do not leave a stale request
            return None
        return encode_snapshot(got[1])

    def process(self, ctx):
        """Produce shot type, kit audit and ticker insight for one point (worker thread; callable in tests).

        Both clouds healthy  -> Gemini audits the snapshot while OpenAI writes the ticker line, in parallel.
        One cloud down       -> the other one does both (its vision reply carries the insight).
        Nothing reachable    -> the deterministic local engine, at once."""
        t_start = time.perf_counter()
        jpeg = self._take_jpeg(ctx)
        now = self.clock()
        shots = int((ctx.get("event") or {}).get("rally_shots") or 0)
        g, o = self.gemini, self.openai
        text = source = vis = vis_source = None
        tried_vision = False
        any_cloud = g.available(now) or o.available(now)
        if any_cloud and now - self._last_round < self.min_interval_s:
            self.stats["throttled"] += 1
        elif any_cloud:
            self._last_round = now
            facts = prompt_payload(ctx)
            want_vision = self.vision_enabled and jpeg is not None and shots >= VISION_MIN_SHOTS
            vis_p = (g if g.available(now) else o) if want_vision else None
            com_p = o if o.available(now) else g
            jobs = {}
            if vis_p is not None:
                jobs["vis"] = (vis_p, lambda p=vis_p: p.vision(facts, jpeg))
                self._last_vision = now
                tried_vision = True
            if vis_p is None or com_p is not vis_p:      # a lone cloud answers both in its single vision reply
                jobs["com"] = (com_p, lambda p=com_p: p.commentary(facts))
            res = self._with_deadline(jobs)
            if res.get("vis", ("err",))[0] == "ok":
                vis, vis_source = res["vis"][1], vis_p.name
            if res.get("com", ("err",))[0] == "ok":
                text, source = clean_insight(res["com"][1]), com_p.name
            # ---- instant failover: the other cloud takes over whatever is still missing
            if vis_p is not None and vis is None:
                other = o if vis_p is g else g
                if other.available(self.clock()):
                    r2 = self._with_deadline({"vis": (other, lambda: other.vision(facts, jpeg))})["vis"]
                    if r2[0] == "ok":
                        vis, vis_source = r2[1], other.name
            if not text and vis is not None and vis.get("insight"):
                text, source = vis["insight"], vis_source
            if not text:
                tried = {p.name for p, _ in jobs.values()}
                other = next((p for p in (o, g) if p.name not in tried and p.available(self.clock())), None)
                if other is not None:
                    r3 = self._with_deadline({"com": (other, lambda: other.commentary(facts))})["com"]
                    if r3[0] == "ok":
                        text, source = clean_insight(r3[1]), other.name
            self.stats["last_latency_ms"] = round((time.perf_counter() - t_start) * 1000.0, 1)
        if vis is not None:
            self.stats["vision_ok"] += 1
        elif tried_vision:
            self.stats["vision_failed"] += 1
        if not text:
            text, source = local_insight(ctx), "LOCAL"
            self.stats["fallbacks"] += 1
        shot = (vis or {}).get("shot_type")
        shot_source = vis_source if shot else "LOCAL"
        kit_ok = (vis or {}).get("kit_audit_ok")
        kit_source = vis_source if kit_ok is not None else "LOCAL"
        if kit_ok is None:
            kit_ok = ctx.get("kit_local_ok")
        t = self.clock()
        if kit_ok is not None:
            self.audit = {"ok": bool(kit_ok), "note": (vis or {}).get("kit_note") or ctx.get("kit_local_note"),
                          "source": kit_source, "t": t, "trigger": "point"}
        self.current = {"text": text, "source": source, "t": t, "until": t + self.display_s,
                        "seq": ctx.get("seq", 0), "flags": list(ctx.get("flags", [])),
                        "shot_type": shot or local_shot_type(ctx), "shot_source": shot_source,
                        "kit_audit_ok": kit_ok, "kit_note": (self.audit or {}).get("note") if kit_ok is not None else None,
                        "vision_source": vis_source}
        return self.current

    def _audit_tick(self, now=None):
        """Idle worker, every 0.5 s: a periodic vision kit audit when none ran for `audit_interval_s`. Asks the
        display loop for a frame first, audits it on a later tick. Local kit check when no cloud is reachable."""
        now = self.clock() if now is None else now
        if not self.vision_enabled or self.audit_interval_s <= 0 or now - self._last_vision < self.audit_interval_s:
            return None
        g, o = self.gemini, self.openai
        prov = g if g.available(now) else (o if o.available(now) else None)
        if prov is None:
            return self._local_audit(now)
        if self._frame is None:
            if self._frame_req is None:
                self._frame_evt.clear()
                self._frame_req = "audit"                # the display loop answers on its next tick
            return None
        got, self._frame = self._frame, None
        jpeg = encode_snapshot(got[1])
        if jpeg is None:
            return None
        self._last_vision = now
        extra = {}
        if self.context_fn is not None:
            try:
                extra = self.context_fn() or {}
            except Exception:
                extra = {}
        facts = {"task": "periodic kit audit - no point has just finished", "players_live": extra.get("players_live")}
        res = self._with_deadline({"vis": (prov, lambda: prov.vision(facts, jpeg))})["vis"]
        self.stats["audits"] += 1
        if res[0] == "ok" and res[1].get("kit_audit_ok") is not None:
            self.stats["vision_ok"] += 1
            self.audit = {"ok": bool(res[1]["kit_audit_ok"]), "note": res[1].get("kit_note"), "source": prov.name,
                          "t": self.clock(), "trigger": "periodic"}
            return self.audit
        self.stats["vision_failed"] += 1
        return self._local_audit(self.clock(), extra)

    def _local_audit(self, now, extra=None):
        if extra is None:
            extra = {}
            if self.context_fn is not None:
                try:
                    extra = self.context_fn() or {}
                except Exception:
                    extra = {}
        self._last_vision = now
        if extra.get("kit_local_ok") is None:
            return None
        self.audit = {"ok": bool(extra["kit_local_ok"]), "note": extra.get("kit_local_note"), "source": "LOCAL",
                      "t": now, "trigger": "periodic"}
        return self.audit


def main():
    """Self-test without the live engine: probe both clouds with the keys from `.env`, then run one point."""
    demo = {"team": "A", "game": False, "set": False, "rally_shots": 11, "rally_s": 17.4, "auto": True,
            "badge_before": None, "server_before": "A", "last_hitter": "A",
            "score": {"points": {"A": "30", "B": "15"}, "games": {"A": 2, "B": 1}, "sets": {"A": 0, "B": 0},
                      "set_history": [], "server": "A", "tiebreak": False, "badge": None, "golden_point": True,
                      "stats": {"rallies": 9, "avg_shots": 5.2, "longest": 11}}}
    an = BroadcastAnalyst(start=False, context_fn=lambda: {
        "teams": {"A": {"hits": 31, "distance_m": 212.0, "attack_pct": 48.0},
                  "B": {"hits": 28, "distance_m": 240.0, "attack_pct": 31.0}},
        "last_shot": {"by": "Team A", "player": "P2", "zone": "net"}, "players_live": ["P1", "P2", "P3", "P4"],
        "kit_local_ok": True})
    print("keys   : OpenAI", "configured" if an.openai_configured else "missing",
          "| Gemini", "configured" if an.gemini_configured else "missing")
    if an.gemini_configured:
        res = an.gemini.probe()
        print("Gemini :", f"HTTP 200 via {res['route'][1]} on {res['route'][0]} in {res['ms']:.0f} ms" if res["ok"]
              else f"probe FAILED ({res['error']})", "| attempts:", res["attempts"])
    ctx = an.build_context(demo)
    ctx["seq"] = 1
    print("LOCAL  :", local_insight(ctx), "| shot:", local_shot_type(ctx))
    cur = an.process(ctx)
    print(f"{cur['source']:<7}:", cur["text"], f"| {an.stats['last_latency_ms']} ms | last error: {an.stats['last_error']}")
    print("badge  :", an.state()["badge"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
