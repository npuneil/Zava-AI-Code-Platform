"""Demo hardening — exercises every user-facing flow end-to-end and prints
a Pass/Slow/Fail per case with timings, then a summary.

Designed to be run AFTER /warmup has fully populated. Records two timings
per LIVE case: cold (first call) and warm (second call).
"""
from __future__ import annotations
import io, json, os, sys, time, statistics, wave
import urllib.request
import urllib.error
import urllib.parse

BASE = os.environ.get("DEMO_BASE", "http://127.0.0.1:5000")
APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ── pretty ────────────────────────────────────────────────────────────────
GREEN  = "\033[92m"
YELLOW = "\033[93m"
RED    = "\033[91m"
GREY   = "\033[90m"
BOLD   = "\033[1m"
NC     = "\033[0m"

results: list[tuple[str, str, float, str]] = []
def record(name: str, status: str, secs: float, detail: str = ""):
    results.append((name, status, secs, detail))
    color = {"PASS": GREEN, "SLOW": YELLOW, "FAIL": RED}.get(status, NC)
    print(f"  {color}{status:4}{NC} {secs:5.1f}s  {name}  {GREY}{detail}{NC}")

def http(method: str, path: str, *, data=None, headers=None, files=None, timeout=120):
    url = BASE + path
    if files:
        boundary = "----HARDEN" + str(int(time.time()*1e6))
        body = io.BytesIO()
        for name, (fname, content, mime) in files.items():
            body.write(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"; filename=\"{fname}\"\r\nContent-Type: {mime}\r\n\r\n".encode())
            body.write(content)
            body.write(b"\r\n")
        if data:
            for k, v in data.items():
                body.write(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode())
        body.write(f"--{boundary}--\r\n".encode())
        h = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
        if headers:
            h.update(headers)
        req = urllib.request.Request(url, data=body.getvalue(), headers=h, method=method)
    else:
        if isinstance(data, (dict, list)):
            body = json.dumps(data).encode()
            h = {"Content-Type": "application/json"}
        elif isinstance(data, (bytes, bytearray)):
            body = data; h = {}
        else:
            body = None; h = {}
        if headers: h.update(headers)
        req = urllib.request.Request(url, data=body, headers=h, method=method)
    return urllib.request.urlopen(req, timeout=timeout)


def read_sse(resp, *, max_seconds=120) -> list[dict]:
    deadline = time.time() + max_seconds
    out: list[dict] = []
    buf = b""
    while time.time() < deadline:
        chunk = resp.read(2048)
        if not chunk:
            break
        buf += chunk
        while b"\n\n" in buf:
            block, buf = buf.split(b"\n\n", 1)
            for line in block.split(b"\n"):
                if line.startswith(b"data:"):
                    payload = line[5:].strip()
                    if payload == b"[DONE]":
                        return out
                    try:
                        out.append(json.loads(payload.decode("utf-8")))
                    except Exception:
                        out.append({"raw": payload.decode("utf-8", "replace")})
    return out


# ── tests ─────────────────────────────────────────────────────────────────
def hr(title: str):
    print(f"\n{BOLD}== {title} =={NC}")


def test_status():
    hr("Status")
    for path, budget in [("/health", 2), ("/status", 5), ("/industries", 2), ("/codegen/specs", 3),
                          ("/whisper/status", 2), ("/silicon/metrics", 3), ("/silicon/metrics?mock=1", 3)]:
        t0 = time.time()
        try:
            r = http("GET", path, timeout=10)
            r.read()
            dt = time.time() - t0
            record(path, "PASS" if dt < budget else "SLOW", dt)
        except Exception as e:
            record(path, "FAIL", time.time()-t0, str(e))


def test_whisper():
    hr("Whisper — Ambient Clinical Documentation")
    # Canned (no audio)
    for n in ("whisper canned (1st)", "whisper canned (warm)"):
        t0 = time.time()
        try:
            r = http("POST", "/whisper/transcribe", timeout=30)
            j = json.loads(r.read())
            dt = time.time() - t0
            ok = j.get("ok") and "Alvarez" in j.get("text", "")
            record(n, "PASS" if ok and dt < 5 else ("SLOW" if ok else "FAIL"), dt,
                   f"source={j.get('source')} live={j.get('live')}")
        except Exception as e:
            record(n, "FAIL", time.time()-t0, str(e))

    # Real audio: a 1-second tone WAV
    try:
        import numpy as np
        sr = 16000
        t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
        wav_data = (0.05 * np.sin(2*np.pi*440*t)).astype(np.float32)
        pcm = (wav_data * 32767).astype("<i2").tobytes()
        wav = io.BytesIO()
        with wave.open(wav, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
            w.writeframes(pcm)
        wav_bytes = wav.getvalue()
        for n in ("whisper audio (cold)", "whisper audio (warm)"):
            t0 = time.time()
            try:
                r = http("POST", "/whisper/transcribe",
                         files={"audio": ("tone.wav", wav_bytes, "audio/wav")}, timeout=60)
                j = json.loads(r.read())
                dt = time.time() - t0
                ok = j.get("ok")
                record(n, "PASS" if ok and dt < 25 else ("SLOW" if ok else "FAIL"), dt,
                       f"source={j.get('source')} live={j.get('live')} len={len(j.get('text',''))}")
            except Exception as e:
                record(n, "FAIL", time.time()-t0, str(e))
    except Exception as e:
        record("whisper audio prep", "FAIL", 0.0, str(e))


def test_translate():
    hr("Translate — Phi-4-mini on NPU")
    sample = "Dr: Take 81 mg aspirin daily. Pt: Okay, doctor."
    for n, target in (("translate EN->ES (cold)", "es"), ("translate EN->ES (warm)", "es"), ("translate ES->EN", "en")):
        t0 = time.time()
        try:
            r = http("POST", "/translate",
                     data={"text": sample if target == "es" else "Pt: Tome 81 mg de aspirina diariamente.",
                           "target": target}, timeout=60)
            events = read_sse(r, max_seconds=60)
            dt = time.time() - t0
            complete = next((e for e in events if e.get("event") == "complete"), None)
            text = (complete or {}).get("text", "")
            ok = bool(text)
            # Sanity check translation
            if target == "es":
                ok = ok and any(w in text.lower() for w in ("aspirina", "diariamente", "tome", "doctor"))
            else:
                ok = ok and any(w in text.lower() for w in ("aspirin", "daily", "okay", "doctor"))
            record(n, "PASS" if ok and dt < 30 else ("SLOW" if ok else "FAIL"), dt,
                   f"text='{text[:55]}{'…' if len(text)>55 else ''}'")
        except Exception as e:
            record(n, "FAIL", time.time()-t0, str(e))


def test_vision_live():
    hr("Phi-3.5-Vision LIVE on GPU")
    samples = [
        ("HC clinical_vision",     "/industry/healthcare/vision/clinical_vision",
         "static/demo_images/healthcare/clinical_scan.png"),
        ("Energy asset_inspection","/industry/energy/vision/asset_inspection",
         "static/demo_images/energy/pipeline_asset.png"),
        ("Construction RFI door",  "/industry/construction/vision/jobsite_hazard",
         "static/demo_images/construction/rfi_door_gap.png"),
    ]
    for name, path, file in samples:
        full = os.path.join(APP_DIR, file)
        if not os.path.exists(full):
            record(name, "FAIL", 0.0, f"missing {file}")
            continue
        img = open(full, "rb").read()
        for label in ("cold", "warm"):
            t0 = time.time()
            try:
                r = http("POST", path, files={"image": (os.path.basename(file), img, "image/png")}, timeout=120)
                events = read_sse(r, max_seconds=120)
                dt = time.time() - t0
                vision_ev = next((e for e in events if e.get("type") == "vision"), None)
                text_evs = [e for e in events if e.get("type") == "text"]
                src = (vision_ev or {}).get("source", "?")
                ok = bool(vision_ev) and len(text_evs) > 10
                budget = 60 if label == "cold" else 45
                record(f"{name} {label}", "PASS" if ok and dt < budget else ("SLOW" if ok else "FAIL"), dt,
                       f"source={src} vision_ms={(vision_ev or {}).get('latency_ms')} text_chunks={len(text_evs)}")
            except Exception as e:
                record(f"{name} {label}", "FAIL", time.time()-t0, str(e))


def test_vision_mock():
    hr("Vision MOCK paths")
    for name, path in [
        ("HC clinical_vision",     "/industry/healthcare/vision/clinical_vision?mock=1"),
        ("Energy asset_inspection","/industry/energy/vision/asset_inspection?mock=1"),
        ("Construction jobsite",   "/industry/construction/vision/jobsite_hazard?mock=1"),
    ]:
        t0 = time.time()
        try:
            r = http("POST", path, timeout=20)
            events = read_sse(r, max_seconds=20)
            dt = time.time() - t0
            ok = any(e.get("type") == "text" for e in events) and any(e.get("type") == "vision" for e in events)
            record(name, "PASS" if ok and dt < 15 else ("SLOW" if ok else "FAIL"), dt,
                   f"events={len(events)}")
        except Exception as e:
            record(name, "FAIL", time.time()-t0, str(e))


def test_consumer_tabs():
    hr("Consumer tabs — text (mock + live)")
    cases = [
        ("HC note_tidy",      "/industry/healthcare/note_tidy",
         "Dr: How long? Pt: Two days."),
        ("HC care_summary",   "/industry/healthcare/care_summary",
         "Patient: 62yo female with HTN, T2DM. Last A1c 8.2."),
        ("Energy well_log",   "/industry/energy/well_log",
         "Depth 8421 ft. Gamma 78 API. Resistivity spike to 145 ohm-m."),
        ("Energy predmaint",  "/industry/energy/predictive_maintenance",
         "Asset GT-04 vibration 7.2 mm/s vs 3.1 baseline, bearing temp 98C."),
        ("Construction spec_qa","/industry/construction/spec_qa",
         "ASTM C150 Type I/II cement. Slab spec calls for 4000 psi at 28 days."),
        ("Construction RFI",  "/industry/construction/rfi_triage",
         "RFI #142 door 304B head gap 5/8 in exceeds spec 1/4 in. Photos attached."),
    ]
    for name, path, body in cases:
        # mock
        t0 = time.time()
        try:
            r = http("POST", path + "?mock=1", data={"text": body}, timeout=20)
            j = json.loads(r.read()); dt = time.time() - t0
            ok = bool(j.get("output")) and j.get("mock")
            record(f"{name} mock", "PASS" if ok and dt < 8 else ("SLOW" if ok else "FAIL"),
                   dt, f"len={len(j.get('output',''))}")
        except Exception as e:
            record(f"{name} mock", "FAIL", time.time()-t0, str(e))
        # live
        t0 = time.time()
        try:
            r = http("POST", path, data={"text": body}, timeout=120)
            j = json.loads(r.read()); dt = time.time() - t0
            ok = bool(j.get("output"))
            record(f"{name} live", "PASS" if ok and dt < 45 else ("SLOW" if ok else "FAIL"),
                   dt, f"len={len(j.get('output',''))} mock={j.get('mock',False)}")
        except Exception as e:
            record(f"{name} live", "FAIL", time.time()-t0, str(e))


def test_companion():
    hr("Companion launcher (Foundry-Foresight)")
    for n in ("companion start (1)", "companion start (2 — idempotent)"):
        t0 = time.time()
        try:
            r = http("POST", "/companion/start/foundry_foresight", timeout=15)
            j = json.loads(r.read()); dt = time.time() - t0
            ok = j.get("ok") and "url" in j
            record(n, "PASS" if ok else "FAIL", dt, j.get("message",""))
        except Exception as e:
            record(n, "FAIL", time.time()-t0, str(e))
    # unknown key
    t0 = time.time()
    try:
        r = http("POST", "/companion/start/bogus", timeout=5)
        r.read(); record("companion bogus", "FAIL", time.time()-t0, "should 404")
    except urllib.error.HTTPError as e:
        record("companion bogus", "PASS" if e.code == 404 else "FAIL",
               time.time()-t0, f"http {e.code}")


def test_edge():
    hr("Edge cases")
    # Empty translate
    t0 = time.time()
    try:
        r = http("POST", "/translate", data={"text": "", "target": "es"}, timeout=5)
        r.read(); record("translate empty", "FAIL", time.time()-t0, "should 400")
    except urllib.error.HTTPError as e:
        record("translate empty", "PASS" if e.code == 400 else "FAIL", time.time()-t0, f"http {e.code}")

    # Unknown industry tab
    t0 = time.time()
    try:
        r = http("POST", "/industry/bogus/note", data={"text": "hi", "mock": True}, timeout=5)
        r.read(); record("industry unknown", "FAIL", time.time()-t0, "should 404")
    except urllib.error.HTTPError as e:
        record("industry unknown", "PASS" if e.code == 404 else "FAIL",
               time.time()-t0, f"http {e.code}")

    # Vision without image (live)
    t0 = time.time()
    try:
        r = http("POST", "/industry/healthcare/vision/clinical_vision", data={"x": "y"}, timeout=8)
        body = r.read(); dt = time.time() - t0
        try:
            j = json.loads(body); ok = "error" in j
        except Exception:
            ok = False
        record("vision no image", "PASS" if ok else "FAIL", dt, str(body[:60]))
    except urllib.error.HTTPError as e:
        record("vision no image", "PASS" if e.code in (400, 404) else "FAIL",
               time.time()-t0, f"http {e.code}")

    # Industries shape sanity
    t0 = time.time()
    try:
        r = http("GET", "/industries", timeout=5)
        j = json.loads(r.read())
        names = [i["id"] for i in j["industries"]]
        ok = set(names) == {"healthcare", "energy", "construction"}
        # Check our new keys exist
        hc = next(i for i in j["industries"] if i["id"] == "healthcare")
        nt = next(t for t in hc["tabs"] if t["id"] == "note_tidy")
        ok = ok and nt.get("capture_enabled") and nt.get("translate_enabled")
        en = next(i for i in j["industries"] if i["id"] == "energy")
        pm = next(t for t in en["tabs"] if t["id"] == "predictive_maintenance")
        ok = ok and pm.get("external_launch", {}).get("url", "").startswith("http")
        con = next(i for i in j["industries"] if i["id"] == "construction")
        rfi = next(t for t in con["tabs"] if t["id"] == "rfi_triage")
        ok = ok and len(rfi.get("attached_photos", [])) >= 2
        record("industries shape", "PASS" if ok else "FAIL", time.time()-t0,
               f"capture={nt.get('capture_enabled')} pm_url={pm.get('external_launch',{}).get('url')} rfi_photos={len(rfi.get('attached_photos', []))}")
    except Exception as e:
        record("industries shape", "FAIL", time.time()-t0, str(e))


def summary():
    print(f"\n{BOLD}== Summary =={NC}")
    by_status = {"PASS": 0, "SLOW": 0, "FAIL": 0}
    for _, s, _, _ in results:
        by_status[s] = by_status.get(s, 0) + 1
    print(f"  total: {len(results)}   PASS: {GREEN}{by_status['PASS']}{NC}   "
          f"SLOW: {YELLOW}{by_status['SLOW']}{NC}   FAIL: {RED}{by_status['FAIL']}{NC}")
    if by_status["FAIL"]:
        print(f"\n  {RED}Failures:{NC}")
        for n, s, t, d in results:
            if s == "FAIL":
                print(f"    {n}  {GREY}{d[:120]}{NC}")
    if by_status["SLOW"]:
        print(f"\n  {YELLOW}Slow but functional:{NC}")
        for n, s, t, d in results:
            if s == "SLOW":
                print(f"    {n}  ({t:.1f}s)  {GREY}{d[:80]}{NC}")
    return 0 if by_status["FAIL"] == 0 else 1


def main():
    print(f"{BOLD}AI Tour Houston — Demo hardening{NC}")
    print(f"  base: {BASE}")
    # Make sure system is warm — skip if SKIP_WARMUP=1.
    if not os.environ.get("SKIP_WARMUP"):
        try:
            http("POST", "/warmup", timeout=900).read()
        except Exception as e:
            print(f"warmup failed (continuing — assuming already warm): {e}")
    test_status()
    test_whisper()
    test_translate()
    test_vision_mock()
    test_vision_live()
    test_consumer_tabs()
    test_companion()
    test_edge()
    return summary()


if __name__ == "__main__":
    sys.exit(main())
