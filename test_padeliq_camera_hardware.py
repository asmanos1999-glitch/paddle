# -*- coding: utf-8 -*-
"""Unit tests: USB camera negotiation + hot-plug recovery, focus / exposure safeguards, GPU-vs-CPU provider
selection and the far-court (net-tape clipped) ground projection.

No camera, GPU or network needed: the capture device and the benchmarked detectors are faked.

    python -m unittest test_padeliq_camera_hardware -v
"""
import os
import tempfile
import threading
import time
import unittest

import cv2
import numpy as np

import court_geometry_ai as CG
import padeliq_hardware as HW
import padeliq_live_stream as E

MJPG = float(cv2.VideoWriter_fourcc(*"MJPG"))
quiet = lambda *a, **k: None       # noqa: E731


class FakeCap:
    """cv2.VideoCapture stand-in: delivers frames at `fps`, can die (`fail_after` reads) or hang (`hang_after`)."""

    def __init__(self, fps=120.0, fail_after=None, hang_after=None, api=cv2.CAP_DSHOW):
        self.fps, self.fail_after, self.hang_after, self.api = fps, fail_after, hang_after, api
        self.reads = 0
        self.released = False
        self.sets = []
        self.props = {cv2.CAP_PROP_FOURCC: MJPG, cv2.CAP_PROP_FPS: 60.0, cv2.CAP_PROP_FOCUS: 35.0,
                      cv2.CAP_PROP_EXPOSURE: -6.0, cv2.CAP_PROP_GAIN: 10.0, cv2.CAP_PROP_BACKLIGHT: 0.0}
        self.frame = np.full((720, 1280, 3), 80, np.uint8)
        self.unhang = threading.Event()

    def isOpened(self):
        return not self.released

    def read(self):
        self.reads += 1
        if self.hang_after is not None and self.reads > self.hang_after:
            self.unhang.wait(3.0)                         # a driver that stops delivering and blocks
            return False, None
        if self.fail_after is not None and self.reads > self.fail_after:
            time.sleep(0.004)
            return False, None
        time.sleep(1.0 / self.fps)
        return True, self.frame.copy()

    def get(self, prop):
        return self.props.get(prop, 0.0)

    def set(self, prop, value):
        self.sets.append((prop, value))
        self.props[prop] = value
        return True

    def release(self):
        self.released = True
        self.unhang.set()


class FakeUsb:
    """Replaces E.open_capture: hands out the scripted FakeCap for every (re)open and records each attempt."""

    def __init__(self, caps):
        self.caps = list(caps)
        self.opens = []                                   # (time, source, api, configured props)
        self.made = []

    def __call__(self, source, api, timeout_s, params=None, require_frame=True, configure=None):
        cap = self.caps.pop(0) if self.caps else FakeCap()
        if cap is None:                                   # device not there (unplugged)
            self.opens.append((time.time(), source, api, []))
            return None, None
        cap.api = api
        if configure is not None:
            configure(cap)
        self.opens.append((time.time(), source, api, list(cap.sets)))
        self.made.append(cap)
        return cap, cap.frame.copy()


class CameraTestCase(unittest.TestCase):
    def setUp(self):
        self._saved = (E.open_capture, E.save_webcam_profile, E._load_webcam_profiles, E.log, E.AF_SETTLE_S)
        E.save_webcam_profile = quiet
        E._load_webcam_profiles = lambda: {}
        E.log = quiet
        self.cams = []

    def tearDown(self):
        for c in self.cams:
            c.release()
        E.open_capture, E.save_webcam_profile, E._load_webcam_profiles, E.log, E.AF_SETTLE_S = self._saved

    def open(self, usb, **kw):
        E.open_capture = usb
        spec = E.SourceSpec(0, "webcam", "WEBCAM 0: Fake BRIO", E.webcam_backends("auto"))
        cam = E.ThreadedLiveCamera(spec, **kw)
        self.cams.append(cam)
        return cam

    @staticmethod
    def wait(cond, timeout=4.0):
        end = time.time() + timeout
        while time.time() < end:
            if cond():
                return True
            time.sleep(0.005)
        return False


class BrioNegotiationTest(CameraTestCase):
    def test_windows_backend_order_is_dshow_msmf_any(self):
        if os.name == "nt":
            self.assertEqual(E.webcam_backends("auto"), [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY])
        self.assertEqual(E.webcam_backends("dshow"), [cv2.CAP_DSHOW])

    def test_mjpg_720p60_buffer_1_requested_in_the_right_order(self):
        usb = FakeUsb([FakeCap()])
        cam = self.open(usb)
        self.assertTrue(self.wait(lambda: cam.frame_id > 3))
        props = usb.opens[0][3]
        names = [p for p, _ in props]
        self.assertEqual(usb.opens[0][2], E.webcam_backends("auto")[0])
        self.assertEqual(names[0], cv2.CAP_PROP_FOURCC)                  # FOURCC first, or DirectShow stays on YUY2
        self.assertEqual(dict(props)[cv2.CAP_PROP_FOURCC], MJPG)
        self.assertEqual(dict(props)[cv2.CAP_PROP_FRAME_WIDTH], 1280)
        self.assertEqual(dict(props)[cv2.CAP_PROP_FRAME_HEIGHT], 720)
        self.assertEqual(dict(props)[cv2.CAP_PROP_FPS], 60.0)
        self.assertEqual(dict(props)[cv2.CAP_PROP_BUFFERSIZE], 1)
        self.assertIn("MJPG 1280x720", cam.mode)

    def test_falls_through_the_backends_when_one_cannot_open(self):
        usb = FakeUsb([None, FakeCap()])                                 # first backend fails, the next one opens
        cam = self.open(usb)
        self.assertTrue(self.wait(lambda: cam.frame_id > 3))
        self.assertEqual(cam.status, "live")
        if os.name == "nt":
            self.assertEqual([o[2] for o in usb.opens[:2]], [cv2.CAP_DSHOW, cv2.CAP_MSMF])

    def test_measured_frame_rate_is_reported(self):
        cam = self.open(FakeUsb([FakeCap(fps=100.0)]))
        self.assertTrue(self.wait(lambda: cam.measured_fps > 0, 3.0))
        self.assertGreater(cam.measured_fps, 30.0)


class HotPlugRecoveryTest(CameraTestCase):
    def test_usb_glitch_reinitialises_the_handle_within_400ms(self):
        usb = FakeUsb([FakeCap(fail_after=40), FakeCap()])               # dies after 40 frames, re-opens fine
        cam = self.open(usb)
        self.assertTrue(self.wait(lambda: cam.outages == 1))
        self.assertTrue(self.wait(lambda: cam.status == "live" and cam.last_outage_s is not None))
        self.assertLessEqual(cam.last_reinit_delay_s, 0.4)               # re-init started <= 0.4 s after the last frame
        self.assertLess(cam.last_outage_s, 1.0)                          # picture back (fake driver opens instantly)
        self.assertEqual(len(usb.opens), 2)
        fid = cam.frame_id
        self.assertTrue(self.wait(lambda: cam.frame_id > fid + 5))       # frames keep flowing afterwards
        self.assertTrue(usb.made[0].released)                            # the dead handle was released
        self.assertFalse(cam.is_degraded)

    def test_frozen_driver_is_detected_by_the_watchdog(self):
        usb = FakeUsb([FakeCap(hang_after=30), FakeCap()])               # read() blocks: no error, no frames
        cam = self.open(usb)
        self.assertTrue(self.wait(lambda: cam.frame_id >= 30))
        t_freeze = time.time()
        self.assertTrue(self.wait(lambda: len(usb.opens) == 2, 3.0))
        self.assertLess(usb.opens[1][0] - t_freeze, 0.4 + 0.25)          # 0.4 s stall limit (+ scheduling slack)
        self.assertTrue(self.wait(lambda: cam.status == "live"))
        self.assertLessEqual(cam.stall_timeout, 0.4)

    def test_a_single_bad_frame_is_skipped_without_a_reconnect(self):
        class OneBad(FakeCap):
            def read(self):
                if self.reads == 20:
                    self.reads += 1
                    return False, None
                return super().read()
        usb = FakeUsb([OneBad()])
        cam = self.open(usb)
        self.assertTrue(self.wait(lambda: cam.frame_id > 60))
        self.assertEqual(cam.reconnect_count, 0)
        self.assertEqual(len(usb.opens), 1)

    def test_unplugged_camera_is_retried_until_it_returns(self):
        usb = FakeUsb([FakeCap(fail_after=20)] + [None] * 6 + [FakeCap()])   # gone for a few attempts
        cam = self.open(usb)
        self.assertTrue(self.wait(lambda: cam.outages == 1))
        self.assertTrue(self.wait(lambda: cam.status == "reconnecting", 1.0))
        held, _, _ = cam.read_latest()
        self.assertIsNotNone(held)                                       # the last clean frame is still served
        self.assertTrue(cam.is_degraded)
        self.assertTrue(self.wait(lambda: cam.status == "live", 8.0))
        self.assertEqual(cam.outages, 1)

    def test_slow_driver_property_calls_are_not_a_stall(self):
        class SlowProps(FakeCap):
            def set(self, prop, value):
                if prop in (cv2.CAP_PROP_AUTO_EXPOSURE, cv2.CAP_PROP_EXPOSURE, cv2.CAP_PROP_AUTOFOCUS):
                    time.sleep(0.3)                           # a real BRIO can take this long per property
                return super().set(prop, value)
        E.AF_SETTLE_S = 0.2
        usb = FakeUsb([SlowProps()])
        cam = self.open(usb, exposure="sport")                 # sport shutter: two slow calls back to back (0.6 s)
        self.assertTrue(self.wait(lambda: cam._focus_locked, 5.0))
        self.assertTrue(self.wait(lambda: cam.frame_id > 60))
        self.assertEqual(cam.reconnect_count, 0)
        self.assertEqual(len(usb.opens), 1)

    def test_slow_camera_in_a_dim_hall_is_not_reconnected(self):
        usb = FakeUsb([FakeCap(fps=2.2)])                      # 0.45 s between frames: slower than the 0.4 s limit
        cam = self.open(usb)
        self.assertTrue(self.wait(lambda: cam.measured_fps > 0, 6.0))
        time.sleep(2.5)                                        # well past the start-up grace period
        self.assertEqual(cam.reconnect_count, 0)
        self.assertEqual(len(usb.opens), 1)
        self.assertLess(cam.measured_fps, 4.0)

    def test_reconnect_reapplies_the_exposure_mode(self):
        usb = FakeUsb([FakeCap(fail_after=30), FakeCap()])
        cam = self.open(usb, exposure="sport")
        self.assertTrue(self.wait(lambda: len(usb.made) == 2 and cam.status == "live"))
        self.assertTrue(self.wait(lambda: (cv2.CAP_PROP_EXPOSURE, E.SPORT_EXPOSURE) in usb.made[1].sets))


class DriftSafeguardTest(CameraTestCase):
    def test_focus_is_locked_after_autofocus_settled_and_restored_on_reconnect(self):
        E.AF_SETTLE_S = 0.15
        usb = FakeUsb([FakeCap(fail_after=80), FakeCap()])
        cam = self.open(usb)
        self.assertTrue(self.wait(lambda: cam._focus_locked))
        first = usb.made[0]
        self.assertIn((cv2.CAP_PROP_AUTOFOCUS, 0), first.sets)           # autofocus off: no hunting during play
        self.assertIn((cv2.CAP_PROP_FOCUS, 35.0), first.sets)            # lens held where autofocus settled
        self.assertEqual(cam.exposure_info["focus"]["locked"], True)
        self.assertTrue(self.wait(lambda: len(usb.made) == 2 and cam._focus_locked and cam.status == "live"))
        second = usb.made[1]
        self.assertTrue(self.wait(lambda: (cv2.CAP_PROP_FOCUS, 35.0) in second.sets))
        self.assertIn((cv2.CAP_PROP_AUTOFOCUS, 0), second.sets)

    def test_focus_lock_can_be_disabled_and_refocus_reruns_it(self):
        E.AF_SETTLE_S = 0.1
        usb = FakeUsb([FakeCap()])
        cam = self.open(usb, focus_lock=False)
        self.assertTrue(self.wait(lambda: cam.frame_id > 30))
        self.assertNotIn(cv2.CAP_PROP_AUTOFOCUS, [p for p, _ in usb.made[0].sets])
        cam.focus_lock = True
        cam.refocus()
        self.assertTrue(self.wait(lambda: (cv2.CAP_PROP_AUTOFOCUS, 1) in usb.made[0].sets))
        self.assertTrue(self.wait(lambda: cam._focus_locked))
        self.assertEqual(usb.made[0].sets[-1][0], cv2.CAP_PROP_FOCUS)

    def test_exposure_guard_caps_the_shutter_when_the_frame_rate_collapses(self):
        cam = self.open(FakeUsb([FakeCap()]))
        self.assertTrue(self.wait(lambda: cam.frame_id > 3))
        cam._connected_at = time.time() - 30.0
        now = time.time()
        cam._fps_base, cam.measured_fps = 60.0, 58.0
        cam._guard_tick(now)
        self.assertEqual(cam.exposure_mode, "auto")
        cam.measured_fps = 24.0                                          # dim light: the driver stretched the shutter
        cam._guard_tick(now + 1.0)
        self.assertEqual(cam.exposure_mode, "auto")                      # not yet: must stay down for 2 s
        cam._guard_tick(now + 3.1)
        self.assertEqual(cam.exposure_mode, "sport")
        self.assertTrue(cam.exposure_guarded)
        cam.set_exposure_mode("auto")                                    # the operator always wins
        self.assertFalse(cam.exposure_guarded)

    def test_exposure_guard_ignores_short_dips_and_slow_cameras(self):
        cam = self.open(FakeUsb([FakeCap()]))
        self.assertTrue(self.wait(lambda: cam.frame_id > 3))
        cam._connected_at = time.time() - 30.0
        now = time.time()
        cam._fps_base, cam.measured_fps = 60.0, 20.0
        cam._guard_tick(now)
        cam.measured_fps = 59.0                                          # recovered within a second
        cam._guard_tick(now + 1.0)
        cam.measured_fps = 20.0
        cam._guard_tick(now + 2.5)
        self.assertEqual(cam.exposure_mode, "auto")
        cam._fps_base, cam._slow_since = 15.0, None                      # a camera that only ever does 15 fps
        cam.measured_fps = 8.0
        cam._guard_tick(now + 10.0)
        cam._guard_tick(now + 13.0)
        self.assertEqual(cam.exposure_mode, "auto")

    def test_exposure_guard_can_be_switched_off(self):
        cam = self.open(FakeUsb([FakeCap()]), exposure_guard=False)
        cam._connected_at = time.time() - 30.0
        cam._fps_base, cam.measured_fps = 60.0, 10.0
        cam._guard_tick(time.time())
        cam._guard_tick(time.time() + 5.0)
        self.assertEqual(cam.exposure_mode, "auto")


# =====================================================================
# Hardware benchmark / provider selection
# =====================================================================
def result(provider, median, players=4, p95=None, finite=True, ok=True):
    if not ok:
        return {"provider": provider, "ok": False, "error": "RuntimeError: boom"}
    return {"provider": provider, "ok": True, "players": players, "finite": finite, "fps": round(1000.0 / median, 1),
            "pipeline": {"median_ms": median, "p95_ms": p95 if p95 is not None else median * 1.2},
            "detect": {"median_ms": median * 0.4}}


class ProviderSelectionTest(unittest.TestCase):
    def test_fastest_stable_provider_wins(self):
        res = [result("cuda-fp16", 6.0), result("cuda-fp32", 9.0), result("openvino-cpu", 30.0), result("pytorch-cpu", 60.0)]
        self.assertEqual(HW.judge_stability(res), "cuda-fp16")
        self.assertTrue(all(r["stable"] for r in res))

    def test_fp16_that_loses_the_players_is_rejected(self):
        # GTX 16xx cards are known to return NaN / empty detections in half precision
        res = [result("cuda-fp16", 5.0, players=0), result("cuda-fp32", 9.0), result("openvino-cpu", 30.0)]
        self.assertEqual(HW.judge_stability(res), "cuda-fp32")
        self.assertFalse(res[0]["stable"])
        self.assertIn("players", res[0]["unstable_reason"])

    def test_non_finite_outputs_and_jittery_backends_are_rejected(self):
        res = [result("cuda-fp16", 5.0, finite=False), result("openvino-gpu", 12.0, p95=80.0), result("openvino-cpu", 30.0)]
        self.assertEqual(HW.judge_stability(res), "openvino-cpu")
        self.assertIn("tail latency", res[1]["unstable_reason"])

    def test_failed_backends_never_win_and_cpu_is_the_fallback(self):
        res = [result("cuda-fp16", 0, ok=False), result("openvino-gpu", 0, ok=False), result("pytorch-cpu", 60.0)]
        self.assertEqual(HW.judge_stability(res), "pytorch-cpu")
        self.assertIsNone(HW.judge_stability([result("cuda-fp16", 0, ok=False)]))

    def test_benchmark_provider_times_a_detector(self):
        class Det:
            ready, det_backend, pose_backend, det_imgsz = True, "fake", "fake", 480
            det_model = pose_model = object()
            adaptive_pose = True
            active_provider = "openvino-cpu"

            def detect(self, frame, conf=None):
                time.sleep(0.002)
                return np.zeros((4, 4), np.float32), [None] * 4, np.ones(4, np.float32)
        r = HW.benchmark_provider("openvino-cpu", np.zeros((72, 128, 3), np.uint8), iters=10, warmup=2,
                                  detector_factory=lambda name: Det())
        self.assertTrue(r["ok"])
        self.assertEqual(r["players"], 4)
        self.assertGreaterEqual(r["pipeline"]["median_ms"], 1.5)
        self.assertLess(r["pipeline"]["median_ms"], 60.0)

    def test_backend_that_falls_back_is_reported_as_failed(self):
        class Det:
            ready, active_provider = True, "openvino-cpu"
        r = HW.benchmark_provider("openvino-gpu", np.zeros((72, 128, 3), np.uint8), detector_factory=lambda n: Det())
        self.assertFalse(r["ok"])
        self.assertIn("fell back", r["error"])

    def test_profile_is_cached_per_hardware_signature(self):
        diag = {"cpu": {"name": "Test CPU", "logical_threads": 8}, "nvidia": [], "torch": {"version": "2.0"},
                "openvino": {"version": "2024", "devices": {"CPU": "x"}}}
        calls = []
        orig = HW.benchmark

        def fake_benchmark(model, imgsz, conf, iters=40, app_dir=None, diag=None, verbose=True, **kw):
            calls.append(1)
            return {"version": HW.PROFILE_VERSION, "created": time.time(), "selected": "openvino-cpu",
                    "signature": HW.signature(diag, app_dir, model, imgsz), "results": []}
        HW.benchmark = fake_benchmark
        try:
            with tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, "hardware_profile.json")
                a = HW.get_profile(app_dir=d, profile_path=path, verbose=False, diag=diag)
                b = HW.get_profile(app_dir=d, profile_path=path, verbose=False, diag=diag)
                self.assertEqual((a["cached"], b["cached"], len(calls)), (False, True, 1))
                diag2 = dict(diag, nvidia=[{"name": "RTX", "driver": "1"}])     # new GPU -> benchmark again
                c = HW.get_profile(app_dir=d, profile_path=path, verbose=False, diag=diag2)
                self.assertEqual((c["cached"], len(calls)), (False, 2))
                HW.get_profile(app_dir=d, profile_path=path, verbose=False, diag=diag2, rebenchmark=True)
                self.assertEqual(len(calls), 3)
        finally:
            HW.benchmark = orig

    def test_diagnostics_cover_the_whole_stack(self):
        d = HW.diagnose()
        for key in ("cpu", "ram_gb", "torch", "openvino", "directml", "opencv", "nvidia", "notes"):
            self.assertIn(key, d)
        self.assertGreaterEqual(d["cpu"]["logical_threads"], 1)
        self.assertIn("cuda_available", d["torch"])
        self.assertIn("mps_available", d["torch"])
        self.assertIn("threads", d["opencv"])
        self.assertIsInstance(HW.format_report(d, {"results": [], "selected": None}), str)

    def test_selection_never_raises_and_respects_availability(self):
        provider, prof = HW.select_provider("cuda-fp16", verbose=False)       # forced but maybe unavailable
        avail = HW.available_providers()
        self.assertTrue(provider is None or provider in avail)
        if avail:
            self.assertIn(HW.select_provider(avail[-1], verbose=False)[0], avail)

    def test_detector_reports_its_provider_and_prewarms_two_frames(self):
        det = CG.PoseCourtDetector(provider="openvino-cpu")
        if not det.ready:
            self.skipTest("no YOLO weights in this checkout")
        self.assertIn(det.active_provider, CG.PoseCourtDetector.PROVIDERS)
        times = det.warmup(2)
        self.assertEqual(len(times), 2)
        self.assertEqual(E.PersonDetector.WARMUP_FRAMES, 2)
        self.assertEqual(det.stats, {"pose_crops": 0, "pose_reused": 0})  # warm-up leaves no trace in the statistics


# =====================================================================
# Far court: net-tape clipped players
# =====================================================================
class LowBaselineCamera:
    """Synthetic pinhole camera behind the near baseline (like a tripod behind the back glass)."""

    def __init__(self, height=2.2, back=7.0, tilt_deg=4.0, f=1150.0, size=(1280, 720)):
        self.w, self.h, self.f = size[0], size[1], f
        self.C = np.array([5.0, 20.0 + back, height])
        t = np.radians(tilt_deg)
        self.fwd = np.array([0.0, -np.cos(t), -np.sin(t)])
        self.right = np.array([1.0, 0.0, 0.0])
        self.down = np.array([0.0, np.sin(t), -np.cos(t)])         # perpendicular to fwd, pointing at the floor

    def px(self, x, y, z=0.0):
        d = np.array([x, y, z]) - self.C
        zc = float(d @ self.fwd)
        return (self.w / 2 + self.f * float(d @ self.right) / zc, self.h / 2 + self.f * float(d @ self.down) / zc)

    def corners(self):
        return np.array([self.px(0, 0), self.px(10, 0), self.px(10, 20), self.px(0, 20)], np.float32)

    def player(self, x, y, stature=1.78, ankles=None, clip_y=None):
        """(box, keypoints (17, 3), true ground px). Landmark heights follow the proportions of the pose model."""
        kp = np.zeros((17, 3), np.float32)

        def put(i, dx, z):
            u, v = self.px(x + dx, y, z * stature)
            kp[i] = (u, v, 0.95)
        put(0, 0.0, 0.93)
        for i, dx in ((5, -0.19), (6, 0.19)):
            put(i, dx, 0.82)
        for i, dx in ((11, -0.13), (12, 0.13)):
            put(i, dx, 0.51)
        for i, dx in ((13, -0.13), (14, 0.13)):
            put(i, dx, 0.28)
        for i, dx in ((15, -0.13), (16, 0.13)):
            put(i, dx, 0.04)
        top = self.px(x, y, stature)
        foot = self.px(x, y, 0.0)
        half_w = 0.22 * (foot[1] - top[1])
        y2 = foot[1]
        if ankles is not None:                            # the pose net dropped the hidden ankles onto an edge
            kp[15, 1] = kp[16, 1] = ankles
            kp[13, 1] = kp[14, 1] = min(kp[13, 1], ankles - 2)
        if clip_y is not None:
            y2 = clip_y
        return np.array([foot[0] - half_w, top[1], foot[0] + half_w, y2], np.float32), kp, foot


class CourtCameraModelTest(unittest.TestCase):
    def test_camera_is_recovered_from_the_floor_homography(self):
        for height, tilt in ((2.2, 4.0), (1.7, 2.0), (6.0, 18.0)):
            syn = LowBaselineCamera(height=height, tilt_deg=tilt)
            H = CG.compute_homography(syn.corners())
            cam = CG.CourtCamera.from_homography(H, (720, 1280))
            self.assertIsNotNone(cam)
            self.assertAlmostEqual(cam.height_m, height, delta=0.08 * height)
            self.assertAlmostEqual(cam.focal_px, syn.f, delta=0.06 * syn.f)
            for x in (1.0, 5.0, 9.0):                     # the net tape, 0.9 m above the net's floor line
                self.assertAlmostEqual(cam.net_tape_y(syn.px(x, 10, 0.9)[0]), syn.px(x, 10, 0.9)[1], delta=2.5)
                self.assertAlmostEqual(cam.net_floor_y(syn.px(x, 10)[0]), syn.px(x, 10)[1], delta=1.0)

    def test_degenerate_homography_gives_no_camera(self):
        self.assertIsNone(CG.court_camera(None, (720, 1280)))
        self.assertIsNone(CG.CourtCamera.from_homography(np.zeros((3, 3)), (720, 1280)))

    def test_tape_line_is_snapped_onto_the_real_white_stripe(self):
        syn = LowBaselineCamera()
        cam = CG.CourtCamera.from_homography(CG.compute_homography(syn.corners()), (720, 1280))
        model = cam.net_tape_y(640)
        img = np.full((720, 1280, 3), (150, 90, 40), np.uint8)
        a, b = syn.px(0, 10, 0.9), syn.px(10, 10, 0.9)
        cv2.line(img, (int(a[0]), int(round(a[1] + 9))), (int(b[0]), int(round(b[1] + 9))), (250, 250, 250), 7)
        self.assertTrue(cam.locate_net_tape(img))
        self.assertAlmostEqual(cam.net_tape_y(640), model + 9.0, delta=2.0)
        blank = np.full((720, 1280, 3), (150, 90, 40), np.uint8)       # no stripe: the modelled row is kept
        cam2 = CG.CourtCamera.from_homography(CG.compute_homography(syn.corners()), (720, 1280))
        self.assertFalse(cam2.locate_net_tape(blank))
        self.assertAlmostEqual(cam2.net_tape_y(640), model, delta=0.01)


class NetTapeClippingTest(unittest.TestCase):
    def setUp(self):
        self.syn = LowBaselineCamera()
        self.H = CG.compute_homography(self.syn.corners())
        self.shape = (720, 1280, 3)
        self.cam = CG.court_camera(self.H, self.shape)
        self.tape = lambda box: self.cam.net_tape_y(0.5 * (box[0] + box[2]))

    def test_whole_far_court_floor_is_seen_through_the_net(self):
        # the premise of the bug: from a low camera the tape sits above the far players' feet in the image
        self.assertLess(self.cam.net_tape_y(640), self.syn.px(5, 2.0)[1])

    def test_visible_ankles_are_trusted(self):
        box, kp, foot = self.syn.player(3.0, 6.5)
        (fx, fy), method, _, _, clipped = CG.clip_aware_ground_point(box, kp, self.shape, self.tape(box))
        self.assertEqual(method, "ankle")
        self.assertFalse(clipped)
        self.assertAlmostEqual(fy, foot[1], delta=6.0)

    def test_ankles_dropped_on_the_tape_are_replaced_by_the_stature_projection(self):
        for x, y in ((3.0, 6.5), (7.0, 8.5), (5.0, 4.0)):
            box0, _, foot = self.syn.player(x, y)
            tape = self.tape(box0)
            box, kp, _ = self.syn.player(x, y, ankles=tape, clip_y=tape + 1.0)     # box cut at the tape as well
            (ox, oy), m0, _, _ = CG.pose_ground_point(box, kp, self.shape)
            self.assertEqual(m0, "ankle")
            self.assertLess(oy, foot[1] - 8.0)                                     # old: stuck on the tape
            (fx, fy), method, sig, full_h, clipped = CG.clip_aware_ground_point(box, kp, self.shape, tape)
            self.assertEqual(method, "stature")
            self.assertTrue(clipped)
            self.assertAlmostEqual(fy, foot[1], delta=0.08 * (foot[1] - box[1]))   # new: under the real feet
            self.assertAlmostEqual(fx, foot[0], delta=6.0)
            self.assertAlmostEqual(full_h, foot[1] - box[1], delta=0.15 * (foot[1] - box[1]))
            old_y = float(CG.project_pts(self.H, [[ox, oy]])[0][1])
            new_y = float(CG.project_pts(self.H, [[fx, fy]])[0][1])
            self.assertLess(abs(new_y - y), abs(old_y - y))                        # and closer on the court

    def test_stature_projection_needs_no_assumption_about_height_or_distance(self):
        for stature in (1.55, 1.78, 2.0):
            for y in (2.0, 9.0, 13.0, 18.0):
                box, kp, foot = self.syn.player(4.0, y, stature=stature)
                (sx, sy), torso, full_h, _ = CG.stature_ground_point(box, kp)
                self.assertAlmostEqual(sy, foot[1], delta=0.07 * (foot[1] - box[1]), msg=(stature, y))

    def test_hidden_hips_fall_back_to_the_head_and_shoulders(self):
        box, kp, foot = self.syn.player(6.0, 9.2)
        kp[11:, 2] = 0.05                                                   # everything below the chest hidden
        out = CG.stature_ground_point(box, kp)
        self.assertIsNotNone(out)
        self.assertAlmostEqual(out[0][1], foot[1], delta=0.30 * (foot[1] - box[1]))
        kp[9] = (kp[5, 0], kp[5, 1] - 30, 0.9)                              # racket arm up: box top is not the head
        self.assertIsNone(CG.stature_ground_point(box, kp))

    def test_misread_skeleton_is_not_extrapolated(self):
        box, kp, _ = self.syn.player(3.0, 6.0)
        kp[11:13, 1] += 150                                                 # hips far below the box
        self.assertIsNone(CG.stature_ground_point(box, kp))
        self.assertIsNone(CG.stature_ground_point(box, None))

    def test_filter_reports_the_clipped_far_player_on_the_floor(self):
        box0, _, foot = self.syn.player(3.0, 6.5)
        tape = self.tape(box0)
        box, kp, _ = self.syn.player(3.0, 6.5, ankles=tape, clip_y=tape + 1.0)
        near_box, near_kp, _ = self.syn.player(7.0, 15.0)
        cands = CG.CourtGeometryAI.filter_main_court_players(np.array([box, near_box]), [kp, near_kp], self.H, self.shape)
        far = [c for c in cands if c["far_side"]]
        self.assertEqual(len(far), 1)
        self.assertTrue(far[0]["clipped"])
        self.assertEqual(far[0]["method"], "stature")
        self.assertGreater(far[0]["foot_px"][1], tape + 8.0)                # the ring is drawn below the tape ...
        self.assertAlmostEqual(far[0]["foot_px"][1], foot[1], delta=0.08 * (foot[1] - box[1]))
        self.assertAlmostEqual(float(far[0]["pos_m"][1]), 6.5, delta=2.5)   # ... at the player's real depth
        self.assertGreater(far[0]["full_box"][3], box[3] + 8.0)             # head -> feet box for Re-ID / gates
        near = [c for c in cands if not c["far_side"]]
        self.assertEqual(len(near), 1)
        self.assertFalse(near[0]["clipped"])

    def test_tracked_far_player_survives_a_foot_point_behind_the_back_glass(self):
        # ankles drawn onto the tape put the foot behind the far baseline: an unknown detection there is a
        # spectator behind the glass, but a player the tracker is already following stays on the court
        box0, _, _ = self.syn.player(4.0, 1.0)
        tape = self.tape(box0)
        box, kp, _ = self.syn.player(4.0, 1.0, ankles=tape - 6.0, clip_y=tape - 4.0)
        sh_y = float(kp[5:7, 1].mean())                                     # crouched: the body proportions agree
        kp[11:13, 1] = (tape - 6.0 + CG.ANKLE_TORSO_RATIO * sh_y) / (1.0 + CG.ANKLE_TORSO_RATIO)   # with the tape
        raw_y = float(CG.project_pts(self.H, [CG.pose_ground_point(box, kp, self.shape)[0]])[0][1])
        self.assertLess(raw_y, -1.0)
        boxes = np.array([box])
        self.assertEqual(CG.CourtGeometryAI.filter_main_court_players(boxes, [kp], self.H, self.shape), [])
        kept = CG.CourtGeometryAI.filter_main_court_players(boxes, [kp], self.H, self.shape, tracked_boxes=[box])
        self.assertEqual(len(kept), 1)
        self.assertTrue(kept[0]["far_side"])
        self.assertAlmostEqual(float(kept[0]["pos_m"][1]), CG.CourtGeometryAI.FAR_WALL_MARGIN_M, places=3)
        wall_row = self.syn.px(4.0, CG.CourtGeometryAI.FAR_WALL_MARGIN_M)[1]
        self.assertAlmostEqual(kept[0]["foot_px"][1], wall_row, delta=1.5)  # ring on the floor at the back glass
        other = box + np.array([300, 0, 300, 0], np.float32)                # somebody else's box does not count
        self.assertEqual(CG.CourtGeometryAI.filter_main_court_players(boxes, [kp], self.H, self.shape,
                                                                      tracked_boxes=[other]), [])

    def test_slot_manager_tracks_a_far_player_through_tape_clipping(self):
        E_log, E.log = E.log, quiet
        try:
            mgr = E.LiveSlotManager(self.H, use_reid=False)
            frame = np.full(self.shape, (150, 90, 40), np.uint8)
            t = 100.0
            feet = []
            for i in range(40):
                x = 3.0 + 0.02 * i
                box0, _, foot = self.syn.player(x, 6.5)
                tape = self.tape(box0)
                clipped_now = 10 <= i < 30                                  # 20 ticks with the legs behind the tape
                box, kp, _ = self.syn.player(x, 6.5, ankles=tape if clipped_now else None,
                                             clip_y=tape + 1.0 if clipped_now else None)
                nbox, nkp, _ = self.syn.player(7.0, 15.0)
                mgr.update_detections(np.array([box, nbox]), now=t, keypoints=[kp, nkp], frame_shape=self.shape,
                                      frame=frame)
                p = mgr.players[1]
                self.assertTrue(p.is_active(t, 0.2), f"P1 lost at tick {i}")
                feet.append((p.display_foot(t)[1], foot[1], float(p.smoothed_pos_m[1])))
                t += 0.05
            for shown, true, y_m in feet[14:]:
                self.assertAlmostEqual(shown, true, delta=9.0)              # ring under the feet, not on the tape
                self.assertAlmostEqual(y_m, 6.5, delta=2.0)
            self.assertIsNone(mgr.players[2].smoothed_pos_m)                # no ghost second far player
        finally:
            E.log = E_log


class FarFloorProjectionTest(unittest.TestCase):
    """Low cameras: far rings belong on the turf below the net tape, never on the tape."""

    def setUp(self):
        self.syn = LowBaselineCamera()
        self.H = CG.compute_homography(self.syn.corners())
        self.shape = (720, 1280, 3)
        self.cam = CG.court_camera(self.H, self.shape)

    def test_tape_geometry_helpers(self):
        cam = self.cam
        self.assertGreater(cam.tape_bottom_y(640), cam.net_tape_y(640))          # stripe has a thickness
        self.assertGreater(cam.net_floor_y(640), cam.tape_bottom_y(640))
        self.assertAlmostEqual(cam.net_floor_y(640), self.syn.px(5, 10)[1], delta=1.5)
        true_h = self.syn.px(5, 0, 0)[1] - self.syn.px(5, 0, CG.FAR_PLAYER_STATURE_M)[1]
        self.assertAlmostEqual(cam.min_far_height_px(), true_h, delta=0.08 * true_h)

    def test_box_cut_at_the_tape_uses_full_body_proportions(self):
        tape, floor, min_h = 360.0, 440.0, 90.0
        (fx, fy), full = CG.clipped_box_ground_point((600, 270, 640, 358), tape, min_h, floor)
        self.assertAlmostEqual(fy, 270 + max(1.45 * 88, min_h), places=3)        # box_top + max(box_h * 1.45, min)
        self.assertAlmostEqual(full, fy - 270, places=3)
        self.assertEqual(fx, 620.0)
        self.assertGreater(fy, tape + 20)                                        # well onto the turf below the tape
        short = CG.clipped_box_ground_point((600, 300, 640, 358), tape, min_h, floor)[0][1]
        self.assertAlmostEqual(short, 300 + min_h, places=3)                     # tiny box: the minimum height rules
        tall = CG.clipped_box_ground_point((600, 250, 640, 362), tape, min_h, 400.0)[0][1]
        self.assertAlmostEqual(tall, 400.0 - 2.0, places=3)                      # never in front of the net line
        self.assertEqual(CG.CLIPPED_BOX_FULL_HEIGHT, 1.45)

    def test_box_rule_leaves_other_boxes_alone(self):
        tape, floor, min_h = 360.0, 440.0, 90.0
        self.assertIsNone(CG.clipped_box_ground_point((600, 270, 640, 400), tape, min_h, floor))   # feet visible below
        self.assertIsNone(CG.clipped_box_ground_point((600, 268, 640, 340), tape, min_h, floor))   # behind the glass
        self.assertIsNone(CG.clipped_box_ground_point((600, 340, 640, 360), tape, min_h, floor))   # a sliver, no torso
        self.assertIsNone(CG.clipped_box_ground_point((560, 300, 680, 360), tape, min_h, floor))   # squat blob
        self.assertIsNone(CG.clipped_box_ground_point((600, 270, 640, 358), None, min_h, floor))   # no tape known

    def test_skeleton_less_tape_cut_box_is_projected_onto_the_far_floor(self):
        box0, _, _ = self.syn.player(6.0, 6.0)
        tape = self.cam.net_tape_y(0.5 * (box0[0] + box0[2]))
        box = np.array([box0[0], box0[1], box0[2], tape + 1.0], np.float32)
        far_floor = (self.cam.min_far_height_px(), self.cam.net_floor_y(0.5 * (box[0] + box[2])))
        foot, method, _, full_h, clipped = CG.clip_aware_ground_point(box, None, self.shape, tape, None, far_floor)
        self.assertEqual(method, "stature_box")
        self.assertTrue(clipped)
        self.assertGreater(foot[1], self.cam.tape_bottom_y(foot[0]) + 5.0)
        self.assertLess(foot[1], far_floor[1])
        plain, m0, _, _, c0 = CG.clip_aware_ground_point(box, None, self.shape, tape, None)        # without the rule
        self.assertEqual((m0, c0), ("bbox", False))
        self.assertAlmostEqual(plain[1], box[3], places=3)

    def test_filter_reports_it_as_a_far_player_with_a_full_height_box(self):
        box0, _, _ = self.syn.player(6.0, 6.0)
        tape = self.cam.net_tape_y(0.5 * (box0[0] + box0[2]))
        box = np.array([box0[0], box0[1], box0[2], tape + 1.0], np.float32)
        cands = CG.CourtGeometryAI.filter_main_court_players(np.array([box]), [None], self.H, self.shape)
        self.assertEqual(len(cands), 1)
        self.assertTrue(cands[0]["far_side"] and cands[0]["clipped"])
        self.assertEqual(cands[0]["method"], "stature_box")
        self.assertGreater(cands[0]["foot_px"][1], tape + 5.0)

    def test_person_behind_the_back_glass_never_inherits_a_tracked_slot(self):
        # same image position as a tracked far player, but the body stops short of the tape and is too small
        box0, kp0, _ = self.syn.player(4.0, -5.0)                               # on the court behind the glass
        tape = self.cam.net_tape_y(0.5 * (box0[0] + box0[2]))
        self.assertLess(box0[3], tape - 6.0)
        boxes = np.array([box0])
        for tracked in (None, [box0]):
            self.assertEqual(CG.CourtGeometryAI.filter_main_court_players(boxes, [kp0], self.H, self.shape,
                                                                          tracked_boxes=tracked), [])


if __name__ == "__main__":
    unittest.main()
