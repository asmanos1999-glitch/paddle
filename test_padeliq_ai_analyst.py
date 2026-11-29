# -*- coding: utf-8 -*-
"""Unit tests: optional background AI analyst - .env loader, local insights, the Gemini + OpenAI dual-cloud
router (AQ. token probe with Bearer fallback, multimodal snapshot payloads, instant failover) and every fallback.

No test touches the internet: the cloud transports are injected, or pointed at a local test server.

    python -m unittest test_padeliq_ai_analyst -v
"""
import base64
import glob
import json
import os
import re
import tempfile
import threading
import time
import unittest

import padeliq_ai_analyst as AN
import padeliq_score as SC

APP_DIR = os.path.dirname(os.path.abspath(__file__))
NO_ENV = os.path.join(tempfile.gettempdir(), "padeliq-test-no-such.env")


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


def point_event(team="A", shots=3, secs=4.0, game=False, set_won=False, badge_before=None, server_before="A",
                badge=None, points=("15", "0"), games=(0, 0), last_hitter=None):
    return {"team": team, "game": game, "set": set_won, "rally_shots": shots, "rally_s": secs, "auto": True,
            "badge_before": badge_before, "server_before": server_before, "last_hitter": last_hitter,
            "score": {"points": {"A": points[0], "B": points[1]}, "games": {"A": games[0], "B": games[1]},
                      "sets": {"A": 0, "B": 0}, "set_history": [], "server": "A", "tiebreak": False, "badge": badge,
                      "golden_point": True, "stats": {"rallies": 4, "avg_shots": 5.0, "longest": 9}}}


def analyst(transport=None, key="test-key", clock=None, **kw):
    return AN.BroadcastAnalyst(api_key=key, env_path=NO_ENV, transport=transport, start=False,
                               clock=clock or Clock(), **kw)


class EnvLoaderTest(unittest.TestCase):
    def test_parser_handles_comments_quotes_and_export(self):
        env = AN.parse_env('# comment\n\nOPENAI_API_KEY=sk-abc123\nexport FOO="bar baz"\nBAR=\'q\'\n'
                           'BAZ=value # trailing\nbad line\n1x=y\n =z\n')
        self.assertEqual(env, {"OPENAI_API_KEY": "sk-abc123", "FOO": "bar baz", "BAR": "q", "BAZ": "value", "1x": "y"})

    def test_load_env_reads_the_file_without_overriding_the_environment(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, ".env")
            with open(path, "w", encoding="utf-8") as f:
                f.write("﻿OPENAI_API_KEY=from-file\nOTHER=1\n")
            environ = {"OPENAI_API_KEY": "from-shell"}
            AN.load_env(path, environ=environ)
            self.assertEqual(environ, {"OPENAI_API_KEY": "from-shell", "OTHER": "1"})
            environ = {}
            AN.load_env(path, environ=environ)
            self.assertEqual(environ["OPENAI_API_KEY"], "from-file")

    def test_missing_env_file_is_not_an_error(self):
        self.assertEqual(AN.load_env(NO_ENV, environ={}), {})

    def test_no_key_means_local_mode(self):
        an = analyst(key="")
        self.assertFalse(an.openai_configured)
        self.assertEqual(an.mode, "LOCAL")
        self.assertEqual(an.state()["badge"], "AI ANALYST: LOCAL")


class SpecConstantsTest(unittest.TestCase):
    def test_limits_match_the_broadcast_spec(self):
        self.assertEqual(AN.OPENAI_MODEL, "gpt-4o-mini")
        self.assertEqual(AN.REQUEST_TIMEOUT_S, 1.8)
        self.assertEqual(AN.MIN_REQUEST_INTERVAL_S, 12.0)
        self.assertEqual(AN.MAX_INSIGHT_CHARS, 90)
        self.assertEqual(AN.DISPLAY_S, 3.5)
        self.assertEqual(AN.NOTABLE_RALLY_SHOTS, 8)
        self.assertEqual(analyst().queue.maxsize, 2)

    def test_worker_is_a_daemon_thread(self):
        an = AN.BroadcastAnalyst(api_key="", env_path=NO_ENV)
        try:
            self.assertTrue(an.thread.daemon)
            self.assertTrue(an.thread.is_alive())
        finally:
            an.stop()


class LocalInsightTest(unittest.TestCase):
    def ctx(self, **kw):
        an = analyst(key="")
        c = an.build_context(point_event(**kw))
        c["seq"] = 1
        return c

    def test_every_insight_is_one_short_ascii_line(self):
        cases = [dict(), dict(shots=12, secs=21.0), dict(game=True, server_before="B"), dict(game=True),
                 dict(set_won=True, game=True), dict(badge_before="GOLDEN POINT"), dict(badge_before="BREAKPOINT"),
                 dict(badge="BREAKPOINT"), dict(badge="GOLDEN POINT"), dict(badge="SET POINT"), dict(shots=1),
                 dict(team="B", shots=40, secs=95.5, points=("40", "AD"), games=(6, 6))]
        for kw in cases:
            for seq in range(4):
                c = self.ctx(**kw)
                c["seq"] = seq
                c["teams"] = {"A": {"hits": 50, "distance_m": 310.0, "attack_pct": 61.0},
                              "B": {"hits": 44, "distance_m": 402.0, "attack_pct": 22.0}}
                text = AN.local_insight(c)
                self.assertTrue(0 < len(text) <= AN.MAX_INSIGHT_CHARS, (kw, text))
                self.assertTrue(text.isascii() and "\n" not in text, text)

    def test_flags(self):
        self.assertIn("long_rally", self.ctx(shots=8)["flags"])
        self.assertNotIn("long_rally", self.ctx(shots=7)["flags"])
        self.assertIn("breakpoint", self.ctx(badge_before="BREAKPOINT")["flags"])
        self.assertIn("golden_point", self.ctx(badge_before="GOLDEN POINT")["flags"])
        self.assertIn("game", self.ctx(game=True)["flags"])
        self.assertIn("set", self.ctx(game=True, set_won=True)["flags"])
        self.assertIn("next_breakpoint", self.ctx(badge="BREAKPOINT")["flags"])

    def test_insight_talks_about_what_happened(self):
        self.assertIn("12", AN.local_insight(self.ctx(shots=12, secs=20.0)))
        self.assertIn("BREAK", AN.local_insight(self.ctx(game=True, team="B", server_before="A")).upper())
        self.assertIn("SET", AN.local_insight(self.ctx(game=True, set_won=True)).upper())
        self.assertIn("GOLDEN", AN.local_insight(self.ctx(badge_before="GOLDEN POINT")).upper())

    def test_garbage_context_still_gives_a_line(self):
        for bad in ({}, {"event": None}, {"event": {"team": "Z"}, "score": {"points": None}}):
            self.assertTrue(AN.local_insight(bad))

    def test_clean_insight(self):
        raw = '  “Team A — on fire!”\nSecond line with café  '
        self.assertEqual(AN.clean_insight(raw), "Team A - on fire! Second line with cafe")
        long = AN.clean_insight("word " * 60)
        self.assertLessEqual(len(long), 90)
        self.assertFalse(long.endswith(" "))
        two = AN.clean_insight("Team A win a long rally and lead 30 - 15 in this game. Next point is the one that " + "x" * 30)
        self.assertEqual(two, "Team A win a long rally and lead 30 - 15 in this game.")   # whole sentence kept
        self.assertEqual(AN.clean_insight(None), "")


class OfflineFallbackTest(unittest.TestCase):
    """Offline, slow, rate-limited, rejected or malformed: always an instant local insight, never an error."""

    def run_point(self, an, **kw):
        ctx = an.build_context(point_event(**kw))
        an.seq += 1
        ctx["seq"] = an.seq
        return an.process(ctx)

    def test_offline_falls_back_silently(self):
        calls = []

        def offline(key, ctx, timeout):
            calls.append(1)
            raise AN.AnalystError("offline")
        an = analyst(offline)
        cur = self.run_point(an, shots=9)
        self.assertEqual(cur["source"], "LOCAL")
        self.assertTrue(cur["text"])
        self.assertEqual(an.mode, "LOCAL")
        self.assertEqual(an.stats["fallbacks"], 1)
        self.assertEqual(an.stats["last_error"], "offline")
        # ... and an offline venue is not asked again on the next point (no 1.8 s wait per point)
        an.clock.t += 13.0
        self.run_point(an)
        self.assertEqual(len(calls), 1)

    def test_slow_response_is_cut_at_the_deadline(self):
        release = threading.Event()

        def slow(key, ctx, timeout):
            release.wait(5.0)
            return "too late"
        an = analyst(slow, timeout_s=0.25)
        t0 = time.perf_counter()
        cur = self.run_point(an)
        elapsed = time.perf_counter() - t0
        release.set()
        self.assertEqual(cur["source"], "LOCAL")
        self.assertEqual(an.stats["last_error"], "timeout")
        self.assertLess(elapsed, 0.25 + 0.2)

    def test_real_transport_against_a_dead_endpoint_raises_a_typed_error(self):
        t0 = time.perf_counter()
        with self.assertRaises(AN.AnalystError) as cm:
            AN.openai_request("k", {"x": 1}, timeout=0.5, url="http://127.0.0.1:9/v1/chat/completions")
        self.assertIn(cm.exception.kind, ("offline", "timeout"))
        self.assertLess(time.perf_counter() - t0, 3.0)
        self.assertNotIn("k", str(cm.exception))

    def test_rate_limit_honours_retry_after(self):
        calls = []

        def limited(key, ctx, timeout):
            calls.append(1)
            raise AN.AnalystError("rate_limited", retry_after=60.0)
        an = analyst(limited)
        self.assertEqual(self.run_point(an)["source"], "LOCAL")
        an.clock.t += 30.0
        self.run_point(an)
        self.assertEqual(len(calls), 1)
        an.clock.t += 31.0
        self.run_point(an)
        self.assertEqual(len(calls), 2)

    def test_rejected_key_is_not_retried(self):
        calls = []

        def denied(key, ctx, timeout):
            calls.append(1)
            raise AN.AnalystError("auth")
        an = analyst(denied)
        self.run_point(an)
        self.assertFalse(an.openai_configured)
        an.clock.t += 10000.0
        self.assertEqual(self.run_point(an)["source"], "LOCAL")
        self.assertEqual(len(calls), 1)

    def test_empty_or_crashing_transport_falls_back(self):
        for transport in (lambda k, c, t: "", lambda k, c, t: None, lambda k, c, t: 1 / 0):
            an = analyst(transport)
            cur = self.run_point(an)
            self.assertEqual(cur["source"], "LOCAL")
            self.assertTrue(cur["text"])

    def test_no_key_never_calls_the_transport(self):
        calls = []
        an = analyst(lambda k, c, t: calls.append(1) or "x", key="")
        self.assertEqual(self.run_point(an)["source"], "LOCAL")
        self.assertEqual(calls, [])


class OpenAIPathTest(unittest.TestCase):
    def test_success_is_cleaned_and_badged_openai(self):
        seen = {}

        def ok(key, ctx, timeout):
            seen.update(key=key, ctx=ctx, timeout=timeout)
            return '"Team A — relentless at the net!"\n'
        an = analyst(ok)
        ctx = an.build_context(point_event(shots=10))
        ctx["seq"] = 1
        cur = an.process(ctx)
        self.assertEqual(cur["source"], "OPENAI")
        self.assertEqual(cur["text"], "Team A - relentless at the net!")
        self.assertEqual(an.state()["badge"], "AI ANALYST: OPENAI")
        self.assertEqual(seen["timeout"], 1.8)
        json.dumps(seen["ctx"])                                  # the prompt payload is plain JSON
        self.assertIn("long_rally", seen["ctx"]["notable"])
        self.assertEqual(seen["ctx"]["point_won_by"], "Team A")
        self.assertEqual(seen["ctx"]["game_score_after_point"], "Team A 15 - 0 Team B")
        self.assertNotIn("golden_point", json.dumps(seen["ctx"]))   # rules switches are not match facts

    def test_at_most_one_request_every_12_seconds(self):
        calls = []
        an = analyst(lambda k, c, t: calls.append(1) or "Fine point.")
        for dt, expect_calls, source in ((0, 1, "OPENAI"), (5, 1, "LOCAL"), (6.9, 1, "LOCAL"), (0.2, 2, "OPENAI")):
            an.clock.t += dt
            ctx = an.build_context(point_event())
            ctx["seq"] = len(calls) + 10
            cur = an.process(ctx)
            self.assertEqual(len(calls), expect_calls)
            self.assertEqual(cur["source"], source)
        self.assertEqual(an.stats["throttled"], 2)

    def test_ticker_shows_for_three_and_a_half_seconds(self):
        an = analyst(lambda k, c, t: "Team B hold their nerve.")
        ctx = an.build_context(point_event(team="B"))
        ctx["seq"] = 1
        an.process(ctx)
        t = an.clock.t
        self.assertEqual(an.ticker(t + 0.1), ("Team B hold their nerve.", "OPENAI"))
        self.assertIsNotNone(an.ticker(t + 3.4))
        self.assertIsNone(an.ticker(t + 3.6))
        self.assertTrue(an.state(t + 1.0)["insight"]["showing"])
        self.assertFalse(an.state(t + 5.0)["insight"]["showing"])

    def test_state_never_contains_the_key(self):
        an = analyst(lambda k, c, t: "ok", key="sk-secret-value-123")
        an.process(dict(an.build_context(point_event()), seq=1))
        self.assertNotIn("sk-secret-value-123", json.dumps(an.state()))
        self.assertTrue(an.state()["openai_configured"])


class NeverBlocksTest(unittest.TestCase):
    def test_on_point_is_instant_and_the_queue_never_grows(self):
        an = analyst(lambda k, c, t: time.sleep(5) or "x")       # worker not running: nothing drains the queue
        ev = point_event(shots=9)
        t0 = time.perf_counter()
        for _ in range(500):
            self.assertTrue(an.on_point(ev))
        per_call_ms = (time.perf_counter() - t0) * 1000.0 / 500
        self.assertLess(per_call_ms, 1.0)
        self.assertEqual(an.queue.qsize(), 2)
        self.assertEqual(an.stats["dropped"], 498)
        self.assertEqual(an.queue.get_nowait()["seq"], 499)      # the newest points are the ones kept

    def test_background_worker_serves_points_while_the_caller_keeps_running(self):
        gate = threading.Event()

        def slow(key, ctx, timeout):
            gate.wait(2.0)
            return "Late but fine."
        an = AN.BroadcastAnalyst(api_key="k", env_path=NO_ENV, transport=slow, timeout_s=0.3)
        try:
            t0 = time.perf_counter()
            an.on_point(point_event(shots=11))
            self.assertLess(time.perf_counter() - t0, 0.05)      # the "frame" continues immediately
            deadline = time.time() + 3.0
            while an.current is None and time.time() < deadline:
                time.sleep(0.01)
            gate.set()
            self.assertIsNotNone(an.current)
            self.assertEqual(an.current["source"], "LOCAL")      # 0.3 s deadline passed -> local insight
        finally:
            an.stop()

    def test_disabled_analyst_ignores_points(self):
        an = AN.BroadcastAnalyst(api_key="k", env_path=NO_ENV, enabled=False)
        self.assertIsNone(an.thread)
        self.assertFalse(an.on_point(point_event()))
        self.assertIsNone(an.ticker())

    def test_broken_context_callback_cannot_break_a_point(self):
        an = analyst(key="", context_fn=lambda: 1 / 0)
        self.assertTrue(an.on_point(point_event()))


class ScoreEngineIntegrationTest(unittest.TestCase):
    def test_score_events_carry_what_the_analyst_needs(self):
        eng = SC.PadelScoreEngine()
        an = analyst(key="", context_fn=lambda: {"teams": {"A": {"hits": 3, "distance_m": 10.0, "attack_pct": 50.0},
                                                           "B": {"hits": 2, "distance_m": 12.0, "attack_pct": 30.0}}})
        eng.listeners.append(an.on_point)
        for i in range(3):
            eng.point("B", now=100.0 + i)                        # 0 : 40 -> break point against the server (A)
        ev = eng.point("B", now=104.0)                           # Team B break
        self.assertTrue(ev["game"])
        self.assertEqual(ev["badge_before"], "BREAKPOINT")
        self.assertEqual(ev["server_before"], "A")
        ctx = None
        while not an.queue.empty():
            ctx = an.queue.get_nowait()
        self.assertIn("game", ctx["flags"])
        self.assertIn("breakpoint", ctx["flags"])
        self.assertEqual(ctx["teams"]["A"]["hits"], 3)
        self.assertIn("BREAK", AN.local_insight(ctx).upper())


class SecretSafetyTest(unittest.TestCase):
    KEY_RE = re.compile(r"sk-[A-Za-z0-9_\-]{20,}|AQ\.[A-Za-z0-9_\-]{30,}|AIza[A-Za-z0-9_\-]{30,}")     # OpenAI / Gemini keys

    def test_env_is_git_ignored(self):
        with open(os.path.join(APP_DIR, ".gitignore"), encoding="utf-8") as f:
            lines = [ln.strip() for ln in f]
        self.assertIn(".env", lines)

    def test_env_example_names_both_keys_without_values(self):
        with open(os.path.join(APP_DIR, ".env.example"), encoding="utf-8") as f:
            env = AN.parse_env(f.read())
        self.assertEqual(env, {"OPENAI_API_KEY": "", "GEMINI_API_KEY": ""})

    def test_no_api_key_in_any_source_file(self):
        offenders = []
        for pattern in ("*.py", "*.html", "*.md", "*.bat", "*.json", "*.txt", os.path.join("enterprise_ui", "*.html"),
                        ".env.example"):
            for path in glob.glob(os.path.join(APP_DIR, pattern)):
                with open(path, encoding="utf-8", errors="ignore") as f:
                    if self.KEY_RE.search(f.read()):
                        offenders.append(os.path.basename(path))
        self.assertEqual(offenders, [])


# =====================================================================
# Dual-cloud router: Gemini <-> OpenAI <-> local
# =====================================================================
AQ_KEY = "AQ.test-token-0123456789"
FAKE_JPEG = b"\xff\xd8\xff\xe0" + b"padeliq-snapshot" * 8 + b"\xff\xd9"
VISION_JSON = {"shot_type": "smash winner", "kit_audit_ok": True, "kit_note": "All four tags on court players.",
               "insight": "Team A smash it away - 30-15."}


class FakeCloud:
    """Scripted Gemini + OpenAI behind one `http(url, headers, body, timeout)` callable. Records every call.

    gemini: ok | bearer_only | reject | no_25 (gemini-2.5-flash retired) | slow | offline | bad_json | rate_limited
    openai: ok | slow | offline | reject | rate_limited"""

    def __init__(self, gemini="ok", openai="ok", delay=0.0, vision=None):
        self.gemini, self.openai, self.delay = gemini, openai, delay
        self.vision = dict(VISION_JSON if vision is None else vision)
        self.calls = []

    def of(self, cloud, kind=None):
        return [c for c in self.calls if c["cloud"] == cloud and (kind is None or c["kind"] == kind)]

    def __call__(self, url, headers, body, timeout):
        data = json.loads(body.decode("utf-8"))
        cloud = "gemini" if "generativelanguage" in url else "openai"
        raw = json.dumps(data)
        kind = "vision" if ("inlineData" in raw or "image_url" in raw) else ("probe" if "the word OK" in raw else "text")
        call = {"cloud": cloud, "kind": kind, "url": url, "headers": dict(headers), "body": data, "timeout": timeout,
                "t": time.perf_counter()}
        self.calls.append(call)
        mode = self.gemini if cloud == "gemini" else self.openai
        if mode == "offline":
            raise AN.AnalystError("offline")
        if mode == "slow":
            time.sleep(timeout + 1.0)
            raise AN.AnalystError("timeout")
        if self.delay:
            time.sleep(self.delay)
        if mode == "rate_limited":
            return 429, "{}", {"retry-after": "45"}
        if cloud == "gemini":
            auth = "bearer" if "Authorization" in headers else ("query" if "?key=" in url else "x-goog-api-key")
            call["auth"] = auth
            if mode == "reject" or (mode == "bearer_only" and auth != "bearer"):
                return (403 if auth == "query" else 401), '{"error": {"status": "UNAUTHENTICATED"}}', {}
            if mode == "no_25" and "gemini-2.5-flash" in url:
                return 404, '{"error": {"status": "NOT_FOUND"}}', {}
            text = "not json at all" if (mode == "bad_json" and kind == "vision") else \
                (json.dumps(self.vision) if kind == "vision" else ("OK" if kind == "probe" else "Team A hold firm at the net."))
            return 200, json.dumps({"candidates": [{"content": {"parts": [{"text": text}]}}]}), {}
        if mode == "reject":
            return 401, "{}", {}
        text = json.dumps(self.vision) if kind == "vision" else "Team A take a gripping point - 30-15."
        return 200, json.dumps({"choices": [{"message": {"content": text}}]}), {}


def dual(cloud, openai_key="sk-test", gemini_key=AQ_KEY, clock=None, **kw):
    kw.setdefault("gemini_timeout_s", 1.5)
    kw.setdefault("probe_retry_s", ())                   # unit tests: no pauses between probe attempts
    return AN.BroadcastAnalyst(api_key=openai_key, gemini_key=gemini_key, env_path=NO_ENV, http=cloud, start=False,
                               clock=clock or Clock(), **kw)


def rally_ctx(an, jpeg=FAKE_JPEG, **kw):
    kw.setdefault("shots", 6)
    ctx = an.build_context(point_event(**kw))
    an.seq += 1
    ctx["seq"] = an.seq
    if jpeg is not None:
        ctx["_jpeg"] = jpeg
    return ctx


class GeminiKeyProbeTest(unittest.TestCase):
    def test_spec_constants(self):
        self.assertEqual(AN.GEMINI_MODELS, ("gemini-2.5-flash", "gemini-2.0-flash"))
        self.assertEqual(AN.GEMINI_TIMEOUT_S, 1.5)
        self.assertEqual(AN.GEMINI_PROBE_TIMEOUT_S, 4.0)             # resilient start-up probe
        self.assertEqual(len(AN.GEMINI_PROBE_RETRY_S), 2)
        self.assertEqual(AN.SNAPSHOT_SIZE, (640, 360))
        self.assertEqual(AN.SNAPSHOT_JPEG_QUALITY, 68)
        self.assertEqual(AN.VISION_MIN_SHOTS, 2)
        self.assertEqual(AN.AUDIT_INTERVAL_S, 15.0)
        self.assertIn("generativelanguage.googleapis.com", AN.GEMINI_URL)

    def test_aq_token_accepted_as_api_key_header(self):
        cloud = FakeCloud()
        g = AN.GeminiProvider(AQ_KEY, http=cloud)
        res = g.probe()
        self.assertTrue(res["ok"])
        self.assertEqual(res["route"], ["gemini-2.5-flash", "x-goog-api-key"])
        self.assertEqual(len(cloud.calls), 1)
        call = cloud.calls[0]
        self.assertEqual(call["headers"]["x-goog-api-key"], AQ_KEY)
        self.assertNotIn(AQ_KEY, call["url"])                         # the key is not put in the URL when a header works
        self.assertEqual(call["timeout"], 4.0)
        self.assertEqual(call["body"]["generationConfig"]["thinkingConfig"], {"thinkingBudget": 0})

    def test_bearer_fallback_after_401_403(self):
        cloud = FakeCloud(gemini="bearer_only")
        g = AN.GeminiProvider(AQ_KEY, http=cloud)
        res = g.probe()
        self.assertTrue(res["ok"])
        self.assertEqual([c["auth"] for c in cloud.calls], ["x-goog-api-key", "query", "bearer"])
        self.assertEqual(cloud.calls[1]["url"].split("?key=")[1], "AQ.test-token-0123456789")
        self.assertEqual(cloud.calls[2]["headers"]["Authorization"], "Bearer " + AQ_KEY)
        self.assertNotIn("x-goog-api-key", cloud.calls[2]["headers"])
        self.assertEqual(g.route, ("gemini-2.5-flash", "bearer"))
        self.assertEqual(res["attempts"], [["gemini-2.5-flash", "x-goog-api-key", 401],
                                           ["gemini-2.5-flash", "query", 403], ["gemini-2.5-flash", "bearer", 200]])
        g.commentary({"point_won_by": "Team A"})                      # the discovered route is locked: one call
        self.assertEqual(len(cloud.calls), 4)
        self.assertEqual(cloud.calls[3]["auth"], "bearer")

    def test_bearer_is_never_tried_when_the_api_key_works(self):
        cloud = FakeCloud()
        g = AN.GeminiProvider(AQ_KEY, http=cloud)
        g.probe()
        g.commentary({"x": 1})
        self.assertTrue(all("Authorization" not in c["headers"] for c in cloud.calls))

    def test_rejected_token_disables_gemini(self):
        cloud = FakeCloud(gemini="reject")
        g = AN.GeminiProvider(AQ_KEY, http=cloud)
        res = g.probe()
        self.assertFalse(res["ok"])
        self.assertEqual(res["error"], "auth")
        self.assertEqual([c["auth"] for c in cloud.calls], ["x-goog-api-key", "query", "bearer"])
        self.assertFalse(g.configured)
        self.assertFalse(g.available(1e12))

    def test_retired_model_falls_through_to_the_next_one(self):
        cloud = FakeCloud(gemini="no_25")
        g = AN.GeminiProvider(AQ_KEY, http=cloud)
        self.assertTrue(g.probe()["ok"])
        self.assertEqual(g.route, ("gemini-2.0-flash", "x-goog-api-key"))
        self.assertIn("gemini-2.0-flash", cloud.calls[-1]["url"])
        self.assertNotIn("thinkingConfig", cloud.calls[-1]["body"]["generationConfig"])   # 2.5-only option

    def test_network_trouble_at_startup_is_not_a_rejected_key(self):
        cloud = FakeCloud(gemini="offline")
        an = dual(cloud)
        res = an._startup_probe()
        self.assertFalse(res["ok"])
        self.assertEqual(res["error"], "offline")
        self.assertTrue(an.gemini_configured)                         # still configured ...
        self.assertFalse(an.gemini.available(an.clock()))             # ... but cooling off
        self.assertTrue(an.gemini.available(an.clock() + 400.0))

    def test_locked_route_is_rediscovered_when_it_stops_working(self):
        cloud = FakeCloud()
        g = AN.GeminiProvider(AQ_KEY, http=cloud)
        g.probe()
        cloud.gemini = "bearer_only"                                  # the key style changed under us
        g.commentary({"x": 1})
        self.assertEqual(g.route, ("gemini-2.5-flash", "bearer"))

    def test_startup_probe_runs_in_the_background(self):
        cloud = FakeCloud(delay=0.3)
        logs = []
        t0 = time.perf_counter()
        an = AN.BroadcastAnalyst(api_key="sk-test", gemini_key=AQ_KEY, env_path=NO_ENV, http=cloud, log_fn=logs.append)
        built_ms = (time.perf_counter() - t0) * 1000.0
        try:
            self.assertLess(built_ms, 100.0)                          # the engine start never waits for Google
            self.assertIsNone(an.gemini.probe_result)
            deadline = time.time() + 3.0
            while an.gemini.probe_result is None and time.time() < deadline:
                time.sleep(0.01)
            self.assertTrue(an.gemini.probe_result["ok"])
            self.assertEqual(len(cloud.of("gemini", "probe")), 1)     # exactly one probe
            time.sleep(0.05)
            self.assertTrue(any("Gemini key accepted" in m for m in logs))
            self.assertNotIn(AQ_KEY, " ".join(logs))
        finally:
            an.stop()

    def test_failed_probe_announces_the_openai_failover(self):
        logs = []
        an = dual(FakeCloud(gemini="reject"), log_fn=logs.append)
        an._startup_probe()
        self.assertTrue(any("OpenAI gpt-4o-mini handles vision + ticker" in m for m in logs))
        self.assertEqual(an.mode, "OPENAI")

    def test_environment_keys_are_only_read_when_none_is_passed(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, ".env")
            with open(path, "w", encoding="utf-8") as f:
                f.write("OPENAI_API_KEY=sk-from-env-file\nGEMINI_API_KEY=AQ.from-env-file\n")
            saved = {k: os.environ.pop(k, None) for k in ("OPENAI_API_KEY", "GEMINI_API_KEY")}
            try:
                both = AN.BroadcastAnalyst(env_path=path, start=False)
                self.assertTrue(both.openai_configured and both.gemini_configured)
                self.assertEqual(both.gemini.key, "AQ.from-env-file")
                explicit = AN.BroadcastAnalyst(api_key="", env_path=path, start=False)
                self.assertFalse(explicit.openai_configured or explicit.gemini_configured)
            finally:
                for k, v in saved.items():
                    os.environ.pop(k, None)
                    if v is not None:
                        os.environ[k] = v


class DualCloudRouterTest(unittest.TestCase):
    def test_both_healthy_gemini_sees_openai_talks_in_parallel(self):
        cloud = FakeCloud(delay=0.15)
        an = dual(cloud)
        t0 = time.perf_counter()
        cur = an.process(rally_ctx(an))
        elapsed = time.perf_counter() - t0
        self.assertEqual((cur["source"], cur["vision_source"]), ("OPENAI", "GEMINI"))
        self.assertEqual(cur["text"], "Team A take a gripping point - 30-15.")
        self.assertEqual(cur["shot_type"], "Smash Winner")            # normalised from the model's "smash winner"
        self.assertEqual(cur["shot_source"], "GEMINI")
        self.assertIs(cur["kit_audit_ok"], True)
        self.assertEqual(len(cloud.of("gemini", "vision")), 1)
        self.assertEqual(len(cloud.of("openai", "text")), 1)
        self.assertEqual(len(cloud.calls), 2)
        self.assertLess(elapsed, 0.27)                                # 2 x 0.15 s in parallel, not in a row
        self.assertEqual(an.mode, "GEMINI+OPENAI")
        self.assertEqual(an.state()["badge"], "AI ANALYST: GEMINI + OPENAI")
        self.assertEqual(cloud.of("gemini")[0]["timeout"], 1.5)
        self.assertEqual(cloud.of("openai")[0]["timeout"], 1.8)

    def test_multimodal_snapshot_payload_gemini(self):
        cloud = FakeCloud()
        an = dual(cloud)
        an.process(rally_ctx(an))
        body = cloud.of("gemini", "vision")[0]["body"]
        parts = body["contents"][0]["parts"]
        self.assertEqual(parts[1]["inlineData"]["mimeType"], "image/jpeg")
        self.assertEqual(base64.b64decode(parts[1]["inlineData"]["data"]), FAKE_JPEG)
        facts = json.loads(parts[0]["text"])
        self.assertEqual(facts["point_won_by"], "Team A")
        self.assertEqual(facts["rally"]["shots"], 6)
        self.assertEqual(body["generationConfig"]["responseMimeType"], "application/json")
        self.assertIn("kit_audit_ok", body["systemInstruction"]["parts"][0]["text"])
        self.assertIn("Smash Winner", body["systemInstruction"]["parts"][0]["text"])
        self.assertNotIn("image_url", json.dumps(cloud.of("openai")[0]["body"]))     # the ticker call carries no image

    def test_gemini_timeout_fails_over_to_openai_vision(self):
        cloud = FakeCloud(gemini="slow")
        an = dual(cloud, gemini_timeout_s=0.2)
        t0 = time.perf_counter()
        cur = an.process(rally_ctx(an))
        elapsed = time.perf_counter() - t0
        self.assertEqual((cur["source"], cur["vision_source"]), ("OPENAI", "OPENAI"))
        self.assertEqual(cur["shot_type"], "Smash Winner")
        self.assertIs(cur["kit_audit_ok"], True)
        self.assertEqual(an.gemini.stats["last_error"], "timeout")
        self.assertLess(elapsed, 0.2 + 0.25)                          # cut at Gemini's deadline, then OpenAI at once
        ov = cloud.of("openai", "vision")[0]["body"]                  # gpt-4o-mini vision request
        self.assertEqual(ov["model"], "gpt-4o-mini")
        img = ov["messages"][1]["content"][1]["image_url"]
        self.assertTrue(img["url"].startswith("data:image/jpeg;base64,"))
        self.assertEqual(base64.b64decode(img["url"].split(",", 1)[1]), FAKE_JPEG)
        self.assertEqual(ov["response_format"], {"type": "json_object"})
        self.assertEqual(an.mode, "OPENAI")
        # next rally: Gemini is cooling off -> OpenAI alone, ONE request doing vision + ticker
        an.clock.t += 13.0
        n = len(cloud.calls)
        cur = an.process(rally_ctx(an))
        new = cloud.calls[n:]
        self.assertEqual([(c["cloud"], c["kind"]) for c in new], [("openai", "vision")])
        self.assertEqual((cur["source"], cur["vision_source"]), ("OPENAI", "OPENAI"))
        self.assertEqual(cur["text"], "Team A smash it away - 30-15.")

    def test_rejected_aq_token_routes_everything_through_openai(self):
        cloud = FakeCloud(gemini="reject")
        an = dual(cloud)
        an._startup_probe()
        cur = an.process(rally_ctx(an))
        self.assertEqual((cur["source"], cur["vision_source"]), ("OPENAI", "OPENAI"))
        self.assertEqual(len(cloud.of("gemini", "vision")), 0)        # never asked again after the probe
        self.assertFalse(an.gemini_configured)
        self.assertEqual(an.state()["badge"], "AI ANALYST: OPENAI")

    def test_bad_gemini_json_fails_over(self):
        cloud = FakeCloud(gemini="bad_json")
        an = dual(cloud)
        cur = an.process(rally_ctx(an))
        self.assertEqual(cur["vision_source"], "OPENAI")
        self.assertEqual(an.gemini.stats["last_error"], "bad_response")

    def test_openai_down_gemini_carries_vision_and_ticker(self):
        cloud = FakeCloud(openai="offline")
        an = dual(cloud)
        cur = an.process(rally_ctx(an))
        self.assertEqual((cur["source"], cur["vision_source"]), ("GEMINI", "GEMINI"))
        self.assertEqual(cur["text"], "Team A smash it away - 30-15.")   # the insight inside Gemini's vision reply
        self.assertEqual(an.mode, "GEMINI")
        an.clock.t += 13.0
        n = len(cloud.calls)
        an.process(rally_ctx(an))
        self.assertEqual([(c["cloud"], c["kind"]) for c in cloud.calls[n:]], [("gemini", "vision")])

    def test_both_clouds_down_local_answers_instantly(self):
        cloud = FakeCloud(gemini="offline", openai="offline")
        an = dual(cloud, context_fn=lambda: {"kit_local_ok": True, "last_shot": {"by": "Team A", "zone": "net"}})
        t0 = time.perf_counter()
        cur = an.process(rally_ctx(an, last_hitter="A"))
        self.assertLess((time.perf_counter() - t0) * 1000.0, 60.0)
        self.assertEqual((cur["source"], cur["vision_source"]), ("LOCAL", None))
        self.assertEqual(cur["shot_type"], "Volley Winner")           # deterministic local label
        self.assertEqual(cur["shot_source"], "LOCAL")
        self.assertIs(cur["kit_audit_ok"], True)                      # local tracker check
        self.assertEqual(an.mode, "LOCAL")
        self.assertEqual(an.state()["badge"], "AI ANALYST: LOCAL")
        # ... and while both cool off the next point costs no network time at all
        an.clock.t += 13.0
        n = len(cloud.calls)
        t0 = time.perf_counter()
        an.process(rally_ctx(an))
        self.assertLess((time.perf_counter() - t0) * 1000.0, 5.0)
        self.assertEqual(len(cloud.calls), n)

    def test_no_keys_is_pure_local(self):
        cloud = FakeCloud()
        an = dual(cloud, openai_key="", gemini_key="")
        cur = an.process(rally_ctx(an))
        self.assertEqual(cur["source"], "LOCAL")
        self.assertEqual(cloud.calls, [])

    def test_gemini_only_setup(self):
        cloud = FakeCloud()
        an = dual(cloud, openai_key="")
        cur = an.process(rally_ctx(an))                               # with a snapshot: one vision call
        self.assertEqual([(c["cloud"], c["kind"]) for c in cloud.calls], [("gemini", "vision")])
        self.assertEqual((cur["source"], cur["vision_source"]), ("GEMINI", "GEMINI"))
        an.clock.t += 13.0
        cur = an.process(rally_ctx(an, jpeg=None))                    # without one: a text ticker line
        self.assertEqual(cloud.calls[-1]["kind"], "text")
        self.assertEqual(cur["text"], "Team A hold firm at the net.")

    def test_short_points_and_missing_snapshots_skip_the_vision_audit(self):
        cloud = FakeCloud()
        an = dual(cloud)
        cur = an.process(rally_ctx(an, shots=1))                      # an ace / service fault: nothing to audit
        self.assertEqual([(c["cloud"], c["kind"]) for c in cloud.calls], [("openai", "text")])
        self.assertIsNone(cur["vision_source"])
        an.clock.t += 13.0
        an.process(rally_ctx(an, jpeg=None))
        self.assertEqual(len(cloud.of("gemini")), 0)

    def test_vision_can_be_switched_off(self):
        cloud = FakeCloud()
        an = dual(cloud, vision=False)
        an.on_point(point_event(shots=9))
        self.assertIsNone(an._frame_req)
        an.process(rally_ctx(an))
        self.assertEqual([(c["cloud"], c["kind"]) for c in cloud.calls], [("openai", "text")])

    def test_one_cloud_round_per_12_seconds(self):
        cloud = FakeCloud()
        an = dual(cloud)
        an.process(rally_ctx(an))
        n = len(cloud.calls)
        an.clock.t += 6.0
        cur = an.process(rally_ctx(an))
        self.assertEqual(len(cloud.calls), n)
        self.assertEqual(cur["source"], "LOCAL")
        self.assertEqual(an.stats["throttled"], 1)

    def test_unknown_shot_label_falls_back_to_the_local_one(self):
        cloud = FakeCloud(vision=dict(VISION_JSON, shot_type="Tweener of the century", kit_audit_ok="false"))
        an = dual(cloud)
        cur = an.process(rally_ctx(an, last_hitter="B"))              # Team A won, Team B hit last
        self.assertEqual(cur["shot_type"], "Unforced Error")
        self.assertEqual(cur["shot_source"], "LOCAL")
        self.assertIs(cur["kit_audit_ok"], False)                     # "false" string from the model -> bool
        self.assertEqual(an.state()["kit_audit"]["source"], "GEMINI")

    def test_state_json_has_shot_kit_insight_and_no_secret(self):
        cloud = FakeCloud()
        an = dual(cloud)
        an.process(rally_ctx(an))
        st = an.state()
        self.assertEqual(st["shot_type"], "Smash Winner")
        self.assertIs(st["kit_audit_ok"], True)
        self.assertEqual(st["insight"]["text"], "Team A take a gripping point - 30-15.")
        self.assertEqual(st["insight"]["vision_source"], "GEMINI")
        self.assertEqual(st["providers"]["gemini"]["auth"], "x-goog-api-key")
        self.assertEqual(st["providers"]["gemini"]["model"], "gemini-2.5-flash")
        self.assertTrue(st["providers"]["openai"]["healthy"])
        dumped = json.dumps(st)
        self.assertNotIn(AQ_KEY, dumped)
        self.assertNotIn("sk-test", dumped)

    def test_ticker_leads_with_the_cloud_shot_label(self):
        cloud = FakeCloud()
        an = dual(cloud)
        an.process(rally_ctx(an))
        text, source = an.ticker(an.clock.t + 0.1)
        self.assertEqual(text, "SMASH WINNER | Team A take a gripping point - 30-15.")
        self.assertEqual(source, "OPENAI")
        local = dual(FakeCloud(), openai_key="", gemini_key="")
        local.process(rally_ctx(local, last_hitter="A"))
        self.assertNotIn("|", local.ticker(local.clock.t + 0.1)[0])   # local guesses are not headlined

    def test_rate_limited_gemini_cools_off_for_retry_after(self):
        cloud = FakeCloud(gemini="rate_limited")
        an = dual(cloud)
        an.process(rally_ctx(an))
        self.assertEqual(an.gemini.stats["last_error"], "rate_limited")
        self.assertFalse(an.gemini.available(an.clock.t + 40.0))
        self.assertTrue(an.gemini.available(an.clock.t + 46.0))


class SnapshotHandoverTest(unittest.TestCase):
    def frame(self):
        import numpy as np
        return np.random.default_rng(3).integers(0, 255, (720, 1280, 3), dtype="uint8")

    def test_snapshot_is_640x360_jpeg(self):
        import cv2
        import numpy as np
        jpg = AN.encode_snapshot(self.frame())
        self.assertEqual(jpg[:2], b"\xff\xd8")
        img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(img.shape, (360, 640, 3))
        flat = AN.encode_snapshot(np.full((720, 1280, 3), 90, np.uint8))
        self.assertLess(len(flat), 12 * 1024)

    def test_rally_end_requests_one_private_frame_copy(self):
        an = dual(FakeCloud())
        frame = self.frame()
        self.assertFalse(an.offer_frame(frame))                       # nothing asked for: nothing taken
        an.on_point(point_event(shots=1))
        self.assertFalse(an.offer_frame(frame))                       # a 1-shot point is not audited
        an.on_point(point_event(shots=5))
        self.assertTrue(an.offer_frame(frame))                        # handed over once ...
        self.assertFalse(an.offer_frame(frame))                       # ... and only once
        kept = an._frame[1]
        before = kept.copy()
        frame[:] = 0                                                  # the display loop reuses its buffer
        self.assertTrue((kept == before).all())

    def test_idle_offer_costs_nothing(self):
        an = dual(FakeCloud())
        frame = self.frame()
        t0 = time.perf_counter()
        for _ in range(20000):
            an.offer_frame(frame)
        self.assertLess((time.perf_counter() - t0) / 20000 * 1e6, 5.0)     # microseconds per display tick

    def test_end_to_end_point_snapshot_reaches_the_vision_model(self):
        import cv2
        import numpy as np
        cloud = FakeCloud()
        an = dual(cloud)
        an.on_point(point_event(shots=7))
        an.offer_frame(self.frame())
        cur = an.process(an.queue.get_nowait())
        self.assertEqual(cur["vision_source"], "GEMINI")
        data = cloud.of("gemini", "vision")[0]["body"]["contents"][0]["parts"][1]["inlineData"]["data"]
        img = cv2.imdecode(np.frombuffer(base64.b64decode(data), np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(img.shape, (360, 640, 3))

    def test_without_a_display_loop_the_point_still_gets_its_insight(self):
        cloud = FakeCloud()
        an = dual(cloud)
        an.on_point(point_event(shots=7))
        t0 = time.perf_counter()
        cur = an.process(an.queue.get_nowait())                       # nobody calls offer_frame
        self.assertLess(time.perf_counter() - t0, AN.SNAPSHOT_WAIT_S + 0.2)
        self.assertEqual(cur["source"], "OPENAI")
        self.assertIsNone(cur["vision_source"])
        self.assertIsNone(an._frame_req)                              # no stale request left behind


class PeriodicKitAuditTest(unittest.TestCase):
    def test_audit_every_15_seconds_through_gemini(self):
        import numpy as np
        cloud = FakeCloud(vision=dict(VISION_JSON, kit_audit_ok=False, kit_note="P2 tag on a spectator."))
        an = dual(cloud, context_fn=lambda: {"players_live": ["P1", "P2", "P3", "P4"], "kit_local_ok": True})
        self.assertIsNone(an._audit_tick())                           # first tick: ask the display loop for a frame
        self.assertEqual(an._frame_req, "audit")
        self.assertEqual(cloud.calls, [])
        an.offer_frame(np.zeros((720, 1280, 3), np.uint8))
        audit = an._audit_tick()
        self.assertEqual((audit["ok"], audit["source"], audit["trigger"]), (False, "GEMINI", "periodic"))
        self.assertEqual(audit["note"], "P2 tag on a spectator.")
        self.assertIs(an.state()["kit_audit_ok"], False)
        self.assertEqual(len(cloud.of("gemini", "vision")), 1)
        an.clock.t += 10.0
        an._audit_tick()
        self.assertIsNone(an._frame_req)                              # not due yet
        an.clock.t += 6.0
        an._audit_tick()
        self.assertEqual(an._frame_req, "audit")                      # 16 s later: due again

    def test_no_cloud_uses_the_local_tracker_check(self):
        an = dual(FakeCloud(), openai_key="", gemini_key="",
                  context_fn=lambda: {"kit_local_ok": False, "kit_local_note": "P3 on the far side"})
        audit = an._audit_tick()
        self.assertEqual((audit["ok"], audit["source"]), (False, "LOCAL"))
        self.assertIsNone(an._frame_req)

    def test_failed_cloud_audit_falls_back_to_local(self):
        import numpy as np
        cloud = FakeCloud(gemini="offline", openai="offline")
        an = dual(cloud, context_fn=lambda: {"kit_local_ok": True})
        an._audit_tick()
        an.offer_frame(np.zeros((360, 640, 3), np.uint8))
        audit = an._audit_tick()
        self.assertEqual((audit["ok"], audit["source"]), (True, "LOCAL"))

    def test_audit_interval_zero_disables_periodic_audits(self):
        an = dual(FakeCloud(), audit_interval_s=0)
        self.assertIsNone(an._audit_tick())
        self.assertIsNone(an._frame_req)


class LocalVisionFallbackTest(unittest.TestCase):
    def test_local_shot_type_rules(self):
        def ctx(team="A", last="A", shots=5, zone=None):
            return {"event": {"team": team, "last_hitter": last, "rally_shots": shots},
                    "last_shot": {"zone": zone} if zone else None}
        self.assertEqual(AN.local_shot_type(ctx(zone="net")), "Volley Winner")
        self.assertEqual(AN.local_shot_type(ctx(zone="back")), "Winner")
        self.assertEqual(AN.local_shot_type(ctx(last="B")), "Unforced Error")
        self.assertEqual(AN.local_shot_type(ctx(last=None)), "Rally Point")
        self.assertEqual(AN.local_shot_type(ctx(shots=0)), "Rally Point")
        self.assertEqual(AN.local_shot_type({}), "Rally Point")
        for name in ("Smash Winner", "Lob Winner", "Net Tap", "Cross-Court Winner", "Unforced Error", "Rally Point"):
            self.assertIn(name, AN.SHOT_TYPES)

    def test_vision_reply_parser_is_tolerant(self):
        fenced = '```json\n{"shot_type": "NET TAP", "kit_audit_ok": true, "kit_note": "ok", "insight": "Team B tap it in."}\n```'
        out = AN.parse_vision_reply(fenced)
        self.assertEqual(out, {"shot_type": "Net Tap", "kit_audit_ok": True, "kit_note": "ok", "insight": "Team B tap it in."})
        self.assertEqual(AN.parse_vision_reply({"shot_type": "cross court winner"})["shot_type"], "Cross-Court Winner")
        self.assertIsNone(AN.parse_vision_reply('{"shot_type": "???"}')["shot_type"])
        long = AN.parse_vision_reply(json.dumps({"insight": "x " * 200}))["insight"]
        self.assertLessEqual(len(long), 90)
        for bad in ("", "no json here", "{broken", "[1, 2]"):
            with self.assertRaises(AN.AnalystError):
                AN.parse_vision_reply(bad)


class KeepAliveHttpTest(unittest.TestCase):
    """The stdlib keep-alive client against a local HTTP server (no internet)."""

    @classmethod
    def setUpClass(cls):
        import http.server
        cls.connections = []

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def setup(self):
                super().setup()
                cls.connections.append(self.client_address)

            def do_POST(self):
                body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                if self.path.startswith("/slow"):
                    time.sleep(1.0)
                status = 429 if self.path.startswith("/limit") else 200
                out = json.dumps({"echo": json.loads(body), "auth": self.headers.get("x-goog-api-key")}).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                if status == 429:
                    self.send_header("Retry-After", "7")
                self.end_headers()
                self.wfile.write(out)

            def log_message(self, *a):
                pass

        class Server(http.server.ThreadingHTTPServer):
            daemon_threads = True

            def handle_error(self, request, client_address):
                pass                                                  # a client that hung up early is expected here
        cls.server = Server(("127.0.0.1", 0), Handler)
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def client(self):
        http = AN.KeepAliveHttp()
        self.addCleanup(http.close)
        return http

    def test_connection_is_reused_between_calls(self):
        http = self.client()
        n0 = len(self.connections)
        for i in range(4):
            status, text, headers = http(self.base + "/ok", {"Content-Type": "application/json", "x-goog-api-key": "k"},
                                         json.dumps({"i": i}).encode(), 2.0)
            self.assertEqual(status, 200)
            self.assertEqual(json.loads(text), {"echo": {"i": i}, "auth": "k"})
        self.assertEqual(len(self.connections) - n0, 1)               # one TCP connection for four requests

    def test_error_status_is_returned_with_headers(self):
        status, _, headers = self.client()(self.base + "/limit", {}, b"{}", 2.0)
        self.assertEqual(status, 429)
        self.assertEqual(headers["retry-after"], "7")
        with self.assertRaises(AN.AnalystError) as cm:
            AN._raise_for_status(status, headers)
        self.assertEqual((cm.exception.kind, cm.exception.retry_after), ("rate_limited", 7.0))

    def test_timeout_and_dead_host_raise_typed_errors(self):
        http = self.client()
        with self.assertRaises(AN.AnalystError) as cm:
            http(self.base + "/slow", {}, b"{}", 0.2)
        self.assertEqual(cm.exception.kind, "timeout")
        with self.assertRaises(AN.AnalystError) as cm:
            http("http://127.0.0.1:9/x", {}, b"{}", 0.5)
        self.assertIn(cm.exception.kind, ("offline", "timeout"))

    def test_stale_keep_alive_connection_is_retried_once(self):
        http = self.client()
        self.assertEqual(http(self.base + "/ok", {}, b"{}", 2.0)[0], 200)
        (key, conn), = http._idle.items()
        conn.sock.close()                                             # the server (or a NAT) dropped it while idle
        self.assertEqual(http(self.base + "/ok", {}, b"{}", 2.0)[0], 200)

    def test_gemini_provider_end_to_end_over_real_http(self):
        g = AN.GeminiProvider(AQ_KEY, http=self.client(), base_url=self.base + "/models/{model}:generateContent")
        with self.assertRaises(AN.AnalystError) as cm:                # our echo server is not Gemini: typed error
            g.commentary({"x": 1})
        self.assertEqual(cm.exception.kind, "bad_response")


class EngineIntegrationTest(unittest.TestCase):
    """The live engine side: local kit check, last-shot facts, snapshot hand-over from a session."""

    @classmethod
    def setUpClass(cls):
        import numpy as np
        import padeliq_live_stream as E
        cls.E, cls.np = E, np
        cls.corners = np.array([[340, 150], [940, 150], [1240, 700], [40, 700]], np.float32)

    def manager(self, positions):
        E = self.E
        mgr = E.LiveSlotManager(E.compute_homography(self.corners))
        H_c2i = E.CG.invert_homography_c2i(mgr.H)
        now = time.time()
        for sid, (x, y) in positions.items():
            fx, fy = E.CG.project_pts(H_c2i, [[x, y]])[0]
            box = (fx - 20, fy - 110, fx + 20, fy)
            for k in range(3):
                mgr.players[sid].update(box, (fx, fy), (x, y), now - 0.1 + 0.05 * k, meas_sigma=(0.1, 0.1))
        return mgr, now

    def test_local_kit_audit(self):
        E = self.E
        mgr, now = self.manager({1: (2.5, 5.0), 2: (7.5, 6.0), 3: (2.5, 14.5), 4: (7.5, 15.5)})
        ok, note = E.kit_audit_local(mgr, now)
        self.assertTrue(ok)
        self.assertIn("4 of 4", note)
        mgr, now = self.manager({1: (2.5, 5.0), 2: (7.5, 6.0), 3: (2.5, 14.5), 4: (7.5, 4.0)})    # P4 across the net
        ok, note = E.kit_audit_local(mgr, now)
        self.assertFalse(ok)
        self.assertIn("P4 on the wrong side", note)
        mgr, now = self.manager({1: (2.5, 5.0), 2: (2.5, 5.0), 3: (2.5, 14.5)})                   # two tags, one player
        ok, note = E.kit_audit_local(mgr, now)
        self.assertFalse(ok)
        self.assertIn("P1 and P2 on one box", note)
        ok, _ = E.kit_audit_local(E.LiveSlotManager(None), now)                                    # nobody tracked yet
        self.assertTrue(ok)

    def test_context_carries_tags_kit_check_and_last_shot_zone(self):
        E = self.E
        mgr, now = self.manager({1: (2.5, 8.5), 2: (7.5, 2.0), 3: (2.5, 14.5), 4: (7.5, 15.5)})
        ball = E.PadelBallTracker()
        mgr.last_hit = {"slot": 1, "team": "A", "t": now}
        ctx = E.build_analyst_context(mgr, ball, now)
        self.assertEqual(ctx["players_live"], ["P1", "P2", "P3", "P4"])
        self.assertIs(ctx["kit_local_ok"], True)
        self.assertEqual(ctx["last_shot"], {"by": "Team A", "player": "P1", "zone": "net"})
        mgr.last_hit = {"slot": 2, "team": "A", "t": now}
        self.assertEqual(E.build_analyst_context(mgr, ball, now)["last_shot"]["zone"], "back")
        json.dumps(ctx)                                                # JSON-serialisable as it stands
        facts = AN.prompt_payload(dict(AN.BroadcastAnalyst(api_key="", env_path=NO_ENV, start=False,
                                                           context_fn=lambda: ctx).build_context(
            point_event(last_hitter="A", shots=5))))
        self.assertEqual(facts["last_shot_by"], "Team A")
        self.assertEqual(facts["last_shot"]["zone"], "net")
        self.assertEqual(facts["tags_expected_in_frame"], ["P1", "P2", "P3", "P4"])

    def test_score_event_names_the_last_hitter(self):
        e = SC.PadelScoreEngine()
        e.update(100.0, True, (5.0, 15.0), 1)
        e.update(100.1, True, (5.0, 15.0), 2, hitter="B")
        ev = e.point("B", now=101.0)
        self.assertEqual(ev["last_hitter"], "B")
        self.assertIsNone(e.point("A", now=110.0)["last_hitter"])     # a manual point without a rally

    def test_session_hands_the_hud_frame_to_the_analyst(self):
        import argparse
        E, np = self.E, self.np
        saved, E.log = E.log, (lambda *a, **k: None)
        try:
            session = E.LiveSession(E.SourceSpec("unit-test", "file", "UNIT TEST"),
                                    argparse.Namespace(hud_min_height=720, no_analyst=True))
            self.assertFalse(session.analyst.enabled)                  # --no-analyst: nothing is ever requested
            session.score.point("A")
            self.assertFalse(session.analyst.offer_frame(np.zeros((720, 1280, 3), np.uint8)))
            cloud = FakeCloud()
            an = dual(cloud, context_fn=session.analyst_context)       # same wiring, scripted clouds
            session.score.listeners.append(an.on_point)
            session.score.rally_shots = 6                              # a 6-shot rally just ended
            session.score.point("B")
            hud = np.full((720, 1280, 3), 77, np.uint8)
            self.assertTrue(an.offer_frame(hud))                       # what the display loop does after rendering
            cur = an.process(an.queue.get_nowait())
            self.assertEqual((cur["source"], cur["vision_source"]), ("OPENAI", "GEMINI"))
            facts = json.loads(cloud.of("gemini", "vision")[0]["body"]["contents"][0]["parts"][0]["text"])
            self.assertEqual(facts["point_won_by"], "Team B")
            self.assertEqual(facts["rally"]["shots"], 6)
        finally:
            E.log = saved

    def test_banner_and_hud_colours_know_both_clouds(self):
        E = self.E
        both = dual(FakeCloud())
        self.assertIn("GEMINI + OPENAI", E.analyst_banner(both))
        self.assertIn("OPENAI (", E.analyst_banner(dual(FakeCloud(), gemini_key="")))
        self.assertIn("GEMINI (", E.analyst_banner(dual(FakeCloud(), openai_key="")))
        self.assertIn("LOCAL", E.analyst_banner(dual(FakeCloud(), openai_key="", gemini_key="")))
        self.assertNotIn(AQ_KEY, E.analyst_banner(both))
        for source in ("GEMINI", "OPENAI", "LOCAL"):
            self.assertIn(source, E.ANALYST_COLORS)
        frame = self.np.full((720, 1280, 3), 90, self.np.uint8)
        rect = E.draw_analyst_ticker(frame, 1.0, "SMASH WINNER | Team A smash it away - 30-15.", "GEMINI")
        self.assertIsNotNone(rect)


if __name__ == "__main__":
    unittest.main()
