"""Local server for G-Kadry: serves the video-call page, streams Pani Grazyna's replies from the model, speaks them (Gemini TTS, then the local Piper voice, then macOS Zosia) and transcribes the candidate's microphone when the browser cannot."""

import argparse
import base64
import io
import json
import mimetypes
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
LOGS = ROOT / "Niepotrzebne" / "rozmowy"
PIPER_MODEL = ROOT / "voices" / "pl_PL-gosia-medium.onnx"
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "data"))
import bible

STATE = {"engine": None, "error": None, "weights": None, "voice": "auto", "piper": None}
TALKS = {}
MODEL_LOCK = threading.Lock()
PIPER_LOCK = threading.Lock()
API = "https://generativelanguage.googleapis.com/v1beta/models"
STT_MODEL = "gemini-3.5-flash-lite"
STT_PROMPT = "Przepisz dokładnie to, co mówi osoba na nagraniu. Zwróć samą transkrypcję po polsku, bez komentarza. Jeśli nikt nic nie mówi, zwróć pusty tekst."
TTS_MODELS = ["gemini-3.8-flash-lite-tts", "gemini-3.8-flash-tts", "gemini-3.1-flash-tts-preview", "gemini-2.5-flash-preview-tts"]
TTS_VOICE = "Gacrux"
TTS_STYLE = "[tired, stern, dry] "
TTS_PER_MINUTE = 3
TTS_COOL = {}
TTS_USED = {}
TTS_LOCK = threading.Lock()
VOICE_ORDER = ["gemini", "piper", "zosia"]


def read_env():
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def gemini_keys():
    raw = os.environ.get("GEMINI_API_KEYS") or os.environ.get("GEMINI_API_KEY") or ""
    return [k for k in raw.split(",") if k]


def load_engine(weights, threads):
    try:
        from engine import Engine
        STATE["engine"] = Engine(weights, threads=threads)
        print(f"model ready: {weights.name} {STATE['engine'].info}", flush=True)
    except Exception as err:
        STATE["error"] = f"{type(err).__name__}: {err}"
        print(f"model failed: {STATE['error']}", flush=True)


def load_piper():
    try:
        from piper import PiperVoice
        STATE["piper"] = PiperVoice.load(str(PIPER_MODEL))
        print(f"piper ready: {PIPER_MODEL.name}", flush=True)
    except Exception as err:
        print(f"piper unavailable: {type(err).__name__}: {err}", flush=True)


def voices():
    if STATE["voice"] != "auto":
        return [STATE["voice"]]
    out = []
    if gemini_keys():
        out.append("gemini")
    if STATE["piper"] is not None:
        out.append("piper")
    return out + ["zosia"]


def speak_zosia(text):
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "g.wav"
        subprocess.run(["say", "-v", "Zosia", "-r", "185", "--data-format=LEI16@22050", "-o", str(out), text],
                       check=True, timeout=30)
        return out.read_bytes()


def speak_piper(text):
    from piper import SynthesisConfig
    buf = io.BytesIO()
    with PIPER_LOCK:
        with wave.open(buf, "wb") as w:
            STATE["piper"].synthesize_wav(text, w, syn_config=SynthesisConfig(length_scale=1.06))
    return buf.getvalue()


def pcm_to_wav(raw, mime):
    if raw[:4] == b"RIFF":
        return raw
    rate = 24000
    for part in mime.split(";"):
        if part.strip().startswith("rate="):
            rate = int(part.split("=", 1)[1])
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(raw)
    return buf.getvalue()


def tts_slots():
    now = time.time()
    keys = gemini_keys()
    ranked = []
    with TTS_LOCK:
        for mi, model in enumerate(TTS_MODELS):
            for ki in range(len(keys)):
                slot = (model, ki)
                if TTS_COOL.get(slot, 0) > now:
                    continue
                recent = [t for t in TTS_USED.get(slot, []) if now - t < 60]
                TTS_USED[slot] = recent
                if len(recent) < TTS_PER_MINUTE:
                    ranked.append((mi, len(recent), ki, slot))
    return [r[-1] for r in sorted(ranked)]


def cool(slot, seconds):
    with TTS_LOCK:
        TTS_COOL[slot] = time.time() + seconds


def retry_delay(detail):
    try:
        for item in json.loads(detail)["error"].get("details", []):
            if "retryDelay" in item:
                return float(str(item["retryDelay"]).rstrip("s")) + 2
    except Exception:
        pass
    return 50


def speak_gemini(text):
    keys = gemini_keys()
    body = json.dumps({
        "contents": [{"parts": [{"text": TTS_STYLE + text}]}],
        "generationConfig": {"responseModalities": ["AUDIO"],
                             "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": TTS_VOICE}}}},
    }).encode()
    for slot in tts_slots()[:4]:
        model, ki = slot
        req = urllib.request.Request(f"{API}/{model}:generateContent", data=body,
                                     headers={"x-goog-api-key": keys[ki], "Content-Type": "application/json"})
        with TTS_LOCK:
            TTS_USED.setdefault(slot, []).append(time.time())
        try:
            with urllib.request.urlopen(req, timeout=12) as resp:
                data = json.load(resp)
            part = data["candidates"][0]["content"]["parts"][0]["inlineData"]
            return pcm_to_wav(base64.b64decode(part["data"]), part.get("mimeType") or "")
        except urllib.error.HTTPError as err:
            detail = err.read().decode(errors="ignore")
            if err.code == 429:
                cool(slot, 3600 if "PerDay" in detail else retry_delay(detail))
            elif err.code in (400, 401, 403, 404):
                cool(slot, 86400)
            else:
                cool(slot, 90)
            print(f"tts {model} key {ki + 1}: HTTP {err.code}", flush=True)
        except Exception as err:
            cool(slot, 60)
            print(f"tts {model} key {ki + 1}: {type(err).__name__}", flush=True)
    return None


def speak(text, wanted):
    text = " ".join(text.split())[:700]
    chain = voices()
    if wanted in chain:
        chain = chain[chain.index(wanted):]
    for voice in chain:
        try:
            wav = {"gemini": speak_gemini, "piper": speak_piper, "zosia": speak_zosia}[voice](text)
        except Exception as err:
            print(f"tts {voice}: {type(err).__name__}: {err}", flush=True)
            wav = None
        if wav:
            return wav, voice
    raise RuntimeError("żaden głos nie działa")


def transcribe(wav):
    keys = gemini_keys()
    if not keys:
        raise RuntimeError("brak klucza Gemini w .env")
    body = {
        "contents": [{"role": "user", "parts": [
            {"text": STT_PROMPT},
            {"inlineData": {"mimeType": "audio/wav", "data": base64.b64encode(wav).decode()}},
        ]}],
        "generationConfig": {"temperature": 0, "maxOutputTokens": 200},
    }
    last = None
    for i in range(2 * len(keys)):
        req = urllib.request.Request(
            f"{API}/{STT_MODEL}:generateContent",
            data=json.dumps(body).encode(),
            headers={"x-goog-api-key": keys[i % len(keys)], "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=40) as resp:
                data = json.load(resp)
            parts = data["candidates"][0]["content"].get("parts") or []
            return " ".join(p.get("text", "") for p in parts).strip()
        except urllib.error.HTTPError as err:
            last = err
            if err.code not in (400, 401, 403, 429, 500, 503):
                raise
            time.sleep(0.4)
    raise last


def save_talk(talk_id, talk, end):
    LOGS.mkdir(parents=True, exist_ok=True)
    rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "position": talk.position, "form": talk.form,
           "ended": talk.ended, "verdict": end.get("verdict"), "transcript": talk.transcript}
    (LOGS / f"{time.strftime('%Y%m%d-%H%M%S')}-{talk_id[:6]}.json").write_text(
        json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        if "/api/" in (args[0] if args else ""):
            print(f"[{time.strftime('%H:%M:%S')}] {args[0]} {args[1] if len(args) > 1 else ''}", flush=True)

    def send_json(self, obj, code=200):
        data = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def body(self):
        size = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(size) if size else b""

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/api/info":
            engine = STATE["engine"]
            return self.send_json({
                "ready": engine is not None, "error": STATE["error"], "weights": STATE["weights"],
                "info": engine.info if engine else None, "positions": bible.POSITIONS,
                "stt": bool(gemini_keys()), "voices": voices(),
            })
        rel = "index.html" if path == "/" else path.lstrip("/")
        target = (WEB / rel).resolve()
        if WEB not in target.parents and target != WEB or not target.is_file():
            return self.send_json({"error": "not found"}, 404)
        data = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(str(target))[0] or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        try:
            if path == "/api/tts":
                req = json.loads(self.body() or b"{}")
                wav, voice = speak(str(req.get("text") or ""), str(req.get("voice") or ""))
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(wav)))
                self.send_header("X-Voice", voice)
                self.end_headers()
                return self.wfile.write(wav)
            if path == "/api/stt":
                return self.send_json({"text": transcribe(self.body())})
            if path in ("/api/start", "/api/say"):
                return self.stream(path, json.loads(self.body() or b"{}"))
        except Exception as err:
            return self.send_json({"error": f"{type(err).__name__}: {err}"}, 500)
        self.send_json({"error": "not found"}, 404)

    def stream(self, path, req):
        engine = STATE["engine"]
        if engine is None:
            return self.send_json({"error": STATE["error"] or "model się jeszcze ładuje"}, 503)
        if path == "/api/start":
            position = str(req.get("position") or "stażysta")[:80]
            form = "Pani" if req.get("form") == "Pani" else "Pan"
            talk_id = uuid.uuid4().hex
            talk = engine.interview(position, form, temperature=float(req.get("temperature") or 0.75))
            TALKS[talk_id] = talk
            while len(TALKS) > 12:
                TALKS.pop(next(iter(TALKS)))
            make = talk.open
        else:
            talk_id = str(req.get("id") or "")
            talk = TALKS.get(talk_id)
            if talk is None or talk.ended:
                return self.send_json({"error": "rozmowa nie istnieje albo już się skończyła"}, 410)
            make = lambda: talk.answer(str(req.get("text") or ""), verdict=bool(req.get("verdict")))
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        def emit(obj):
            self.wfile.write((json.dumps(obj, ensure_ascii=False) + "\n").encode())
            self.wfile.flush()

        with MODEL_LOCK:
            try:
                emit({"type": "session", "id": talk_id})
                for ev in make():
                    emit(ev)
                    if ev["type"] == "end" and talk.ended:
                        save_talk(talk_id, talk, ev)
            except (BrokenPipeError, ConnectionResetError):
                pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, default=ROOT / "weights" / "g-kadry.pt")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT") or 8460))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--voice", choices=["auto"] + VOICE_ORDER, default="auto")
    args = ap.parse_args()
    read_env()
    STATE["weights"] = args.weights.name
    STATE["voice"] = args.voice
    if PIPER_MODEL.exists() and args.voice in ("auto", "piper"):
        threading.Thread(target=load_piper, daemon=True).start()
    if args.weights.exists():
        threading.Thread(target=load_engine, args=(args.weights, args.threads), daemon=True).start()
    else:
        STATE["error"] = f"brak wag modelu: {args.weights}"
        print(STATE["error"], flush=True)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"G-Kadry: http://localhost:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
