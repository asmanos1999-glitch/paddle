# -*- coding: utf-8 -*-
"""PadelIQ hardware diagnostics + execution-provider benchmark.

    python padeliq_hardware.py               # diagnostics + benchmark table (uses / refreshes the cached profile)
    python padeliq_hardware.py --rebenchmark # force a fresh benchmark
    python padeliq_hardware.py --json        # machine-readable

What it does
  1. `diagnose()`      CPU cores / threads, RAM, PyTorch build, CUDA / NVIDIA availability, DirectML, MPS,
                       OpenVINO devices and the OpenCV thread pool.
  2. `benchmark()`     Real YOLO latency on this machine for every backend that can actually run here:
                       `cuda-fp16`, `cuda-fp32` (NVIDIA + CUDA build of PyTorch), `openvino-gpu` (the GPU
                       OpenVINO can drive through OpenCL),
                       `openvino-cpu` and `pytorch-cpu` (multi-thread). Each one runs the live pipeline
                       (person + ball detection, then pose on the player crops) on a real court frame.
  3. `select_provider()` Picks the fastest *stable* provider and locks it for the session. A provider is stable
                       when every timed pass succeeded, its tail latency is sane and it finds the same players
                       as the reference backend (this is what rejects FP16 on GPUs that return NaN in half
                       precision). The result is cached in `hardware_profile.json` (machine-local) keyed by a
                       hardware / software signature, so later starts lock the provider instantly; anything
                       unavailable falls back to the optimised CPU provider.

No new dependencies: everything is probed with try / except and degrades to "not available".
"""
import os
import sys
import json
import time
import platform
import subprocess

import numpy as np

APP_DIR = os.path.dirname(os.path.abspath(__file__))
PROFILE_FILE = os.path.join(APP_DIR, "hardware_profile.json")
PROFILE_VERSION = 2
PROFILE_MAX_AGE_S = 30 * 24 * 3600.0
CPU_FALLBACKS = ("openvino-cpu", "pytorch-cpu")
PROVIDER_LABELS = {
    "cuda-fp16": "CUDA FP16 (NVIDIA GPU, half precision)",
    "cuda-fp32": "CUDA FP32 (NVIDIA GPU)",
    "openvino-gpu": "OpenVINO GPU plugin (OpenCL)",
    "openvino-cpu": "OpenVINO CPU (multi-thread, FP16 weights)",
    "pytorch-cpu": "PyTorch CPU (multi-thread)",
}
MAX_TAIL_RATIO = 3.0            # p95 / median above this = unstable (thermal throttling, driver hiccups)
MIN_DETECTION_AGREEMENT = 0.6   # share of the reference backend's players a provider must also find


def _log(msg):
    print(f"[PadelIQ {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _safe(fn, default=None):
    try:
        return fn()
    except Exception:
        return default


# =====================================================================
# 1. Diagnostics
# =====================================================================
def _cpu_name():
    if os.name == "nt":
        def reg():
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        name = _safe(reg)
        if name:
            return name
    return platform.processor() or platform.machine() or "unknown CPU"


def _nvidia_smi():
    """[{'name', 'driver', 'memory_mb'}] from nvidia-smi ([] when there is no NVIDIA driver)."""
    def run():
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=6,
                             creationflags=flags)
        gpus = []
        for line in out.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3:
                gpus.append({"name": parts[0], "driver": parts[1], "memory_mb": _safe(lambda: int(float(parts[2])))})
        return gpus
    return _safe(run, []) or []


def diagnose():
    """Hardware / runtime facts as a JSON-serialisable dict. Never raises."""
    info = {"platform": platform.platform(), "python": platform.python_version(),
            "cpu": {"name": _cpu_name(), "logical_threads": os.cpu_count() or 1, "physical_cores": None},
            "ram_gb": None, "nvidia": _nvidia_smi()}
    try:
        import psutil
        info["cpu"]["physical_cores"] = psutil.cpu_count(logical=False)
        vm = psutil.virtual_memory()
        info["ram_gb"] = round(vm.total / 2 ** 30, 1)
        info["ram_available_gb"] = round(vm.available / 2 ** 30, 1)
    except Exception:
        pass

    torch_info = {"installed": False}
    try:
        import torch
        cuda = bool(torch.cuda.is_available())
        torch_info = {"installed": True, "version": torch.__version__, "cuda_build": torch.version.cuda,
                      "cuda_available": cuda, "threads": torch.get_num_threads(),
                      "mps_available": bool(_safe(lambda: torch.backends.mps.is_available(), False)),
                      "cudnn": _safe(lambda: torch.backends.cudnn.version()) if cuda else None,
                      "gpu": _safe(lambda: torch.cuda.get_device_name(0)) if cuda else None,
                      "gpu_memory_gb": _safe(lambda: round(torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 1))
                      if cuda else None}
    except Exception as exc:
        torch_info["error"] = repr(exc)
    info["torch"] = torch_info

    ov_info = {"installed": False, "devices": {}}
    try:
        import openvino as ov
        core = ov.Core()
        ov_info = {"installed": True, "version": ov.__version__.split("-")[0],
                   "devices": {d: _safe(lambda d=d: str(core.get_property(d, "FULL_DEVICE_NAME")), d)
                               for d in core.available_devices}}
    except Exception as exc:
        ov_info["error"] = repr(exc)
    info["openvino"] = ov_info

    dml = {"onnxruntime": None, "providers": [], "torch_directml": False, "available": False}
    try:
        import onnxruntime as ort
        dml["onnxruntime"] = ort.__version__
        dml["providers"] = list(ort.get_available_providers())
    except Exception:
        pass
    try:
        import importlib.util
        dml["torch_directml"] = importlib.util.find_spec("torch_directml") is not None
    except Exception:
        pass
    dml["available"] = "DmlExecutionProvider" in dml["providers"] or dml["torch_directml"]
    info["directml"] = dml

    try:
        import cv2
        info["opencv"] = {"version": cv2.__version__, "threads": cv2.getNumThreads(),
                          "optimized": bool(cv2.useOptimized()),
                          "opencl": bool(_safe(lambda: cv2.ocl.haveOpenCL(), False))}
    except Exception as exc:
        info["opencv"] = {"error": repr(exc)}

    notes = []
    if info["nvidia"] and not torch_info.get("cuda_available"):
        gpu = info["nvidia"][0]["name"]
        if torch_info.get("installed") and not torch_info.get("cuda_build"):
            notes.append(f"{gpu} is present but PyTorch {torch_info.get('version')} is a CPU-only build, so CUDA "
                         f"FP16 / FP32 cannot run. Install a CUDA build of PyTorch (command for this driver: "
                         f"https://pytorch.org/get-started/locally/), then run: python padeliq_hardware.py --rebenchmark")
        else:
            notes.append(f"{gpu} is present but torch.cuda.is_available() is False (driver / CUDA runtime mismatch).")
    info["notes"] = notes
    return info


def available_providers(diag=None, app_dir=APP_DIR, model="yolov8n.pt"):
    """Providers that can actually be built on this machine, fastest-expected first."""
    diag = diag or diagnose()
    stem = os.path.splitext(os.path.join(app_dir, os.path.basename(model)))[0]
    has_pt = os.path.isfile(stem + ".pt")
    has_ov = os.path.isdir(stem + "_openvino_model") and diag["openvino"].get("installed")
    out = []
    if diag["torch"].get("cuda_available") and has_pt:
        out += ["cuda-fp16", "cuda-fp32"]
    if has_ov:
        if any(d.startswith("GPU") for d in diag["openvino"].get("devices", {})):
            out.append("openvino-gpu")
        out.append("openvino-cpu")
    if diag["torch"].get("installed") and has_pt:
        out.append("pytorch-cpu")
    return out


# =====================================================================
# 2. Benchmark
# =====================================================================
def _benchmark_frame(app_dir=APP_DIR, size=(1280, 720)):
    """A real court frame (players on both sides of the net) from the demo footage; noise when there is none."""
    import cv2
    for name in ("clean_padel_match.mp4", "padel_input.mp4"):
        path = os.path.join(app_dir, name)
        if not os.path.isfile(path):
            continue
        cap = cv2.VideoCapture(path)
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 200)
            ok, frame = cap.read()
        finally:
            cap.release()
        if ok and frame is not None and frame.size:
            if (frame.shape[1], frame.shape[0]) != tuple(size):
                frame = cv2.resize(frame, tuple(size), interpolation=cv2.INTER_LINEAR)
            return frame, name
    rng = np.random.default_rng(3)
    return rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8), "synthetic noise"


def _percentiles(ms):
    a = np.asarray(ms, np.float64)
    return {"median_ms": round(float(np.median(a)), 2), "mean_ms": round(float(a.mean()), 2),
            "p95_ms": round(float(np.percentile(a, 95)), 2), "min_ms": round(float(a.min()), 2),
            "max_ms": round(float(a.max()), 2)}


def benchmark_provider(provider, frame, model="yolov8n.pt", imgsz=480, conf=0.30, iters=40, warmup=4,
                       app_dir=APP_DIR, detector_factory=None):
    """Latency of one provider on `frame`. Returns a result dict (ok=False + error when it cannot run).

    pipeline  = the live AI tick: person + ball detection, then a fresh pose on every player crop
                (worst case - the live engine re-uses poses every other tick)
    detect    = the detection network alone (letterbox -> inference -> NMS)"""
    res = {"provider": provider, "label": PROVIDER_LABELS.get(provider, provider), "ok": False}
    t_load = time.perf_counter()
    try:
        if detector_factory is not None:
            det = detector_factory(provider)
        else:
            import court_geometry_ai as CG
            det = CG.PoseCourtDetector(app_dir=app_dir, model_path=model, imgsz=imgsz, conf=conf, provider=provider)
        if not det.ready:
            raise RuntimeError("models did not load")
        active = getattr(det, "active_provider", provider)
        if active != provider:
            raise RuntimeError(f"fell back to {active}")
        res["load_s"] = round(time.perf_counter() - t_load, 2)
        det.adaptive_pose = False                      # a fresh pose every tick: comparable worst-case workload
        first = time.perf_counter()
        boxes, kps, _ = det.detect(frame, conf=conf)
        res["first_ms"] = round((time.perf_counter() - first) * 1000.0, 1)
        for _ in range(max(0, warmup - 1)):
            det.detect(frame, conf=conf)
        pipe, players = [], []
        for _ in range(iters):
            t0 = time.perf_counter()
            boxes, kps, _ = det.detect(frame, conf=conf)
            pipe.append((time.perf_counter() - t0) * 1000.0)
            players.append(len(boxes))
        saved_pose, det.pose_model = det.pose_model, (None if det.det_model is not None else det.pose_model)
        det_only = []
        try:
            for _ in range(max(10, iters // 2)):
                t0 = time.perf_counter()
                det.detect(frame, conf=conf)
                det_only.append((time.perf_counter() - t0) * 1000.0)
        finally:
            det.pose_model = saved_pose
        arr_ok = bool(np.all(np.isfinite(np.asarray(boxes, np.float64)))) if len(boxes) else True
        res.update(ok=True, pipeline=_percentiles(pipe), detect=_percentiles(det_only),
                   fps=round(1000.0 / max(1e-6, float(np.median(pipe))), 1),
                   players=int(round(float(np.median(players)))), finite=arr_ok,
                   det_backend=getattr(det, "det_backend", "?"), pose_backend=getattr(det, "pose_backend", "?"),
                   det_imgsz=_safe(lambda: list(det.det_imgsz) if isinstance(det.det_imgsz, tuple) else det.det_imgsz))
    except Exception as exc:
        res["error"] = f"{type(exc).__name__}: {exc}"[:240]
    return res


def judge_stability(results):
    """Marks each successful result stable / unstable (in place) and returns the fastest stable provider.
    Reference player count = the CPU provider's (OpenVINO first, then PyTorch), else the median of all."""
    oks = [r for r in results if r.get("ok")]
    ref = next((r["players"] for name in CPU_FALLBACKS for r in oks if r["provider"] == name), None)
    if ref is None and oks:
        ref = int(np.median([r["players"] for r in oks]))
    for r in oks:
        why = []
        if not r.get("finite", True):
            why.append("non-finite outputs")
        if r["pipeline"]["p95_ms"] > MAX_TAIL_RATIO * max(1e-6, r["pipeline"]["median_ms"]):
            why.append(f"tail latency p95 {r['pipeline']['p95_ms']} ms > {MAX_TAIL_RATIO:g}x median")
        if ref and r["players"] < MIN_DETECTION_AGREEMENT * ref:
            why.append(f"found {r['players']} players, reference found {ref}")
        r["stable"], r["unstable_reason"] = (not why), "; ".join(why)
    stable = sorted((r for r in oks if r["stable"]), key=lambda r: r["pipeline"]["median_ms"])
    return stable[0]["provider"] if stable else None


def benchmark(model="yolov8n.pt", imgsz=480, conf=0.30, iters=40, providers=None, app_dir=APP_DIR, diag=None,
              verbose=True, detector_factory=None):
    """Benchmark every available provider; returns the profile dict (also what `hardware_profile.json` stores)."""
    diag = diag or diagnose()
    names = list(providers) if providers else available_providers(diag, app_dir, model)
    frame, frame_src = _benchmark_frame(app_dir)
    results = []
    for name in names:
        if verbose:
            _log(f"Benchmarking {PROVIDER_LABELS.get(name, name)} ...")
        results.append(benchmark_provider(name, frame, model, imgsz, conf, iters, app_dir=app_dir,
                                          detector_factory=detector_factory))
    selected = judge_stability(results)
    if selected is None:
        selected = next((n for n in CPU_FALLBACKS if n in names), None)
    return {"version": PROFILE_VERSION, "created": time.time(), "created_iso": time.strftime("%Y-%m-%d %H:%M:%S"),
            "signature": signature(diag, app_dir, model, imgsz), "model": os.path.basename(model),
            "imgsz": int(imgsz), "frame": f"{frame.shape[1]}x{frame.shape[0]} ({frame_src})", "iters": int(iters),
            "selected": selected, "results": results,
            "skipped": {n: why for n, why in unavailable_reasons(diag, app_dir, model).items() if n not in names}}


def unavailable_reasons(diag, app_dir=APP_DIR, model="yolov8n.pt"):
    """Why a provider is not in the benchmark (shown in the table instead of a silent omission)."""
    out = {}
    stem = os.path.splitext(os.path.join(app_dir, os.path.basename(model)))[0]
    t, ov = diag["torch"], diag["openvino"]
    if not t.get("cuda_available"):
        if not t.get("installed"):
            why = "PyTorch is not installed"
        elif not t.get("cuda_build"):
            why = f"PyTorch {t.get('version')} is a CPU-only build (torch.cuda.is_available() = False)"
        else:
            why = "torch.cuda.is_available() = False (no usable NVIDIA driver / CUDA runtime)"
        out["cuda-fp16"] = out["cuda-fp32"] = why
    if not ov.get("installed"):
        out["openvino-gpu"] = out["openvino-cpu"] = "OpenVINO is not installed"
    else:
        if not os.path.isdir(stem + "_openvino_model"):
            out["openvino-gpu"] = out["openvino-cpu"] = f"no {os.path.basename(stem)}_openvino_model export"
        elif not any(d.startswith("GPU") for d in ov.get("devices", {})):
            out["openvino-gpu"] = "OpenVINO sees no GPU device"
    if not t.get("installed"):
        out["pytorch-cpu"] = "PyTorch is not installed"
    elif not os.path.isfile(stem + ".pt"):
        out["pytorch-cpu"] = f"{os.path.basename(stem)}.pt is missing"
    return out


# =====================================================================
# 3. Profile cache + provider selection
# =====================================================================
def signature(diag, app_dir=APP_DIR, model="yolov8n.pt", imgsz=480):
    """Changes whenever a benchmark could come out differently: CPU, GPUs, runtime versions, model files."""
    stem = os.path.splitext(os.path.join(app_dir, os.path.basename(model)))[0]

    def stamp(path):
        return int(_safe(lambda: os.path.getmtime(path), 0) or 0)
    return {"cpu": diag["cpu"]["name"], "threads": diag["cpu"]["logical_threads"],
            "nvidia": [g["name"] + "|" + str(g["driver"]) for g in diag.get("nvidia", [])],
            "torch": diag["torch"].get("version"), "cuda": bool(diag["torch"].get("cuda_available")),
            "openvino": diag["openvino"].get("version"),
            "ov_devices": sorted(diag["openvino"].get("devices", {})),
            "model": os.path.basename(model), "imgsz": int(imgsz),
            "pt": stamp(stem + ".pt"), "ov": stamp(os.path.join(stem + "_openvino_model", "metadata.yaml"))}


def load_profile(path=PROFILE_FILE):
    try:
        with open(path, "r", encoding="utf-8") as f:
            prof = json.load(f)
        return prof if isinstance(prof, dict) and prof.get("version") == PROFILE_VERSION else None
    except Exception:
        return None


def save_profile(profile, path=PROFILE_FILE):
    try:
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(profile, f, indent=2)
        os.replace(tmp, path)
        return True
    except OSError:
        return False


def get_profile(model="yolov8n.pt", imgsz=480, conf=0.30, rebenchmark=False, app_dir=APP_DIR,
                profile_path=PROFILE_FILE, verbose=True, iters=40, diag=None):
    """Cached profile when the hardware / software signature still matches, else a fresh benchmark."""
    diag = diag or diagnose()
    sig = signature(diag, app_dir, model, imgsz)
    prof = None if rebenchmark else load_profile(profile_path)
    if prof and prof.get("signature") == sig and time.time() - float(prof.get("created", 0)) < PROFILE_MAX_AGE_S \
            and prof.get("selected"):
        prof["cached"] = True
        return prof
    if verbose:
        _log("Hardware benchmark: timing real YOLO inference on every available backend (once per machine) ...")
    prof = benchmark(model, imgsz, conf, iters=iters, app_dir=app_dir, diag=diag, verbose=verbose)
    save_profile(prof, profile_path)
    prof["cached"] = False
    return prof


def select_provider(preference="auto", backend="auto", model="yolov8n.pt", imgsz=480, conf=0.30,
                    rebenchmark=False, app_dir=APP_DIR, profile_path=PROFILE_FILE, verbose=True):
    """-> (provider, profile). `preference`: auto | one of the provider names. `backend` (legacy --ai-backend):
    auto | openvino | pytorch restricts the candidates. Never raises: any failure returns the CPU provider."""
    try:
        diag = diagnose()
        avail = available_providers(diag, app_dir, model)
        if backend == "openvino":
            avail = [p for p in avail if p.startswith("openvino")]
        elif backend == "pytorch":
            avail = [p for p in avail if not p.startswith("openvino")]
        if preference and preference != "auto":
            if preference in avail:
                return preference, {"selected": preference, "forced": True, "results": []}
            if verbose:
                _log(f"Requested AI provider '{preference}' is not available here "
                     f"({unavailable_reasons(diag, app_dir, model).get(preference, 'not built')}) -> automatic choice.")
        if not avail:
            return None, {"selected": None, "results": []}
        if len(avail) == 1:
            return avail[0], {"selected": avail[0], "results": [], "only_choice": True}
        prof = get_profile(model, imgsz, conf, rebenchmark, app_dir, profile_path, verbose, diag=diag)
        ranked = sorted((r for r in prof.get("results", []) if r.get("ok") and r.get("stable") and
                         r["provider"] in avail), key=lambda r: r["pipeline"]["median_ms"])
        if ranked:
            return ranked[0]["provider"], prof
        return next((p for p in CPU_FALLBACKS if p in avail), avail[-1]), prof
    except Exception as exc:
        if verbose:
            _log(f"Hardware selection failed ({exc!r}) -> optimised CPU provider.")
        return None, {"selected": None, "results": [], "error": repr(exc)}


def summary_line(profile):
    """One log line: 'openvino-cpu 14.9 ms | openvino-gpu 52.3 ms | cuda: unavailable (...)'."""
    parts = []
    for r in sorted((r for r in profile.get("results", []) if r.get("ok")),
                    key=lambda r: r["pipeline"]["median_ms"]):
        parts.append(f"{r['provider']} {r['pipeline']['median_ms']:.1f} ms"
                     + ("" if r.get("stable") else " (unstable)"))
    for r in profile.get("results", []):
        if not r.get("ok"):
            parts.append(f"{r['provider']} failed")
    return " | ".join(parts)


def format_report(diag, profile):
    """Human-readable diagnostics + benchmark table."""
    t, ov, cv = diag["torch"], diag["openvino"], diag.get("opencv", {})
    cpu = diag["cpu"]
    lines = ["PadelIQ hardware diagnostics",
             "----------------------------",
             f"CPU        {cpu['name']}  ({cpu.get('physical_cores') or '?'} cores / {cpu['logical_threads']} threads)",
             f"RAM        {diag.get('ram_gb', '?')} GB total, {diag.get('ram_available_gb', '?')} GB free",
             "NVIDIA     " + (", ".join(f"{g['name']} ({g['memory_mb']} MiB, driver {g['driver']})"
                                        for g in diag["nvidia"]) or "none detected"),
             f"PyTorch    {t.get('version', 'not installed')}  | CUDA build: {t.get('cuda_build') or 'no (CPU-only wheel)'}"
             f" | torch.cuda.is_available(): {t.get('cuda_available', False)} | threads: {t.get('threads', '?')}",
             f"           MPS: {t.get('mps_available', False)}" + (f" | GPU: {t['gpu']} ({t.get('gpu_memory_gb')} GB), "
                                                                   f"cuDNN {t.get('cudnn')}" if t.get("gpu") else ""),
             f"DirectML   {'available' if diag['directml']['available'] else 'not available'}"
             f" (onnxruntime {diag['directml'].get('onnxruntime') or 'not installed'}: "
             f"{', '.join(diag['directml'].get('providers') or []) or '-'})",
             "OpenVINO   " + (f"{ov.get('version')}  | " + "; ".join(f"{d} = {n}" for d, n in ov.get("devices", {}).items())
                              if ov.get("installed") else "not installed"),
             f"OpenCV     {cv.get('version', '?')}  | threads: {cv.get('threads', '?')} | optimised: {cv.get('optimized', '?')}"
             f" | OpenCL: {cv.get('opencl', '?')}"]
    for n in diag.get("notes", []):
        lines.append(f"NOTE       {n}")
    lines += ["",
              f"YOLO benchmark on {profile.get('frame', '?')}, {profile.get('model', '?')} @ {profile.get('imgsz', '?')}, "
              f"{profile.get('iters', '?')} timed passes" + ("  [cached profile]" if profile.get("cached") else ""),
              f"{'provider':<14}{'pipeline median':>16}{'p95':>9}{'detect only':>13}{'AI FPS':>8}{'players':>9}  status",
              "-" * 84]
    for r in sorted(profile.get("results", []), key=lambda r: r["pipeline"]["median_ms"] if r.get("ok") else 1e9):
        if r.get("ok"):
            status = "stable" if r.get("stable") else f"UNSTABLE: {r.get('unstable_reason')}"
            if r["provider"] == profile.get("selected"):
                status += "   <== SELECTED"
            lines.append(f"{r['provider']:<14}{r['pipeline']['median_ms']:>13.1f} ms{r['pipeline']['p95_ms']:>6.1f} ms"
                         f"{r['detect']['median_ms']:>10.1f} ms{r['fps']:>8.1f}{r['players']:>9}  {status}")
        else:
            lines.append(f"{r['provider']:<14}{'-':>16}{'-':>9}{'-':>13}{'-':>8}{'-':>9}  FAILED: {r.get('error')}")
    for name, why in profile.get("skipped", {}).items():
        lines.append(f"{name:<14}{'-':>16}{'-':>9}{'-':>13}{'-':>8}{'-':>9}  not available: {why}")
    lines += ["", f"Locked execution provider: {profile.get('selected')}  "
                  f"({PROVIDER_LABELS.get(profile.get('selected'), 'none')})"]
    return "\n".join(lines)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="PadelIQ hardware diagnostics + GPU / CPU YOLO benchmark")
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--imgsz", type=int, default=480)
    ap.add_argument("--iters", type=int, default=40, help="timed passes per provider")
    ap.add_argument("--rebenchmark", action="store_true", help="ignore the cached hardware_profile.json")
    ap.add_argument("--json", action="store_true", help="print diagnostics + profile as JSON")
    args = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        _safe(lambda s=stream: s.reconfigure(encoding="utf-8", errors="replace"))
    diag = diagnose()
    prof = get_profile(args.model, args.imgsz, rebenchmark=args.rebenchmark, iters=args.iters, diag=diag,
                       verbose=not args.json)
    if args.json:
        print(json.dumps({"diagnostics": diag, "profile": prof}, indent=2))
    else:
        print(format_report(diag, prof))
    return 0 if prof.get("selected") else 1


if __name__ == "__main__":
    sys.exit(main())
