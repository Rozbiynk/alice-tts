#!/usr/bin/env python3
import io
import json
import math
import os
import re
import threading
import time
import urllib.parse
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch
from num2words import num2words
from piper_tts import PiperVoice
from scipy.signal import resample_poly

LISTEN_HOST = os.environ.get("TTS_HOST", "127.0.0.1")
LISTEN_PORT = int(os.environ.get("TTS_PORT", "9932"))
MODELS_DIR = os.environ.get("TTS_MODELS_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"))
DEFAULT_VOICE = os.environ.get("TTS_DEFAULT_VOICE", "eugene")
TARGET_SR = 24000
TORCH_THREADS = int(os.environ.get("TTS_THREADS", "6"))

SILERO_SPEAKERS = ("eugene", "aidar", "baya", "kseniya", "xenia")
PIPER_MODELS = {
    "dmitri": os.path.join(MODELS_DIR, "ru_RU-dmitri-medium.onnx"),
    "ruslan": os.path.join(MODELS_DIR, "ru_RU-ruslan-medium.onnx"),
}

_SYNTH_LOCK = threading.Lock()
_SILERO_MODEL = None
_PIPER_CACHE: dict[str, PiperVoice] = {}

_WORD_OVERRIDES = {
    "qwen": "квен",
    "gemini": "гемини",
    "google": "гугл",
    "yandex": "яндекс",
    "cachyos": "кэши ос",
    "linux": "линукс",
    "kde": "кэ дэ е",
    "plasma": "плазма",
    "ryzen": "райзен",
    "radeon": "радеон",
    "amd": "а эм дэ",
    "docker": "докер",
    "obsidian": "обсидиан",
    "minecraft": "майнкрафт",
    "tps": "тэ пэ эс",
    "mspt": "эм эс пэ тэ",
    "vpn": "вэ пэ эн",
    "ssh": "эс эс эйч",
    "http": "эйч ти ти пи",
    "gatus": "гатус",
    "radiance": "рэйдианс",
    "rx": "эр икс",
    "xt": "икс тэ",
    "gb": "гигабайт",
    "mb": "мегабайт",
    "ghz": "гигагерц",
    "ok": "окей",
    "silero": "силеро",
    "piper": "пайпер",
}

_LATIN_DIGRAPHS = [
    ("shch", "щ"), ("sch", "щ"), ("zh", "ж"), ("ch", "ч"), ("sh", "ш"),
    ("th", "с"), ("ph", "ф"), ("kh", "х"), ("ts", "ц"), ("yu", "ю"),
    ("ya", "я"), ("yo", "ё"), ("oo", "у"), ("ee", "и"), ("ck", "к"),
]

_LATIN_SINGLE = {
    "a": "а", "b": "б", "c": "к", "d": "д", "e": "е", "f": "ф", "g": "г",
    "h": "х", "i": "и", "j": "дж", "k": "к", "l": "л", "m": "м", "n": "н",
    "o": "о", "p": "п", "q": "к", "r": "р", "s": "с", "t": "т", "u": "у",
    "v": "в", "w": "в", "x": "кс", "y": "й", "z": "з",
}


def log(msg: str) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def _translit_word(word: str) -> str:
    low = word.lower()
    if low in _WORD_OVERRIDES:
        return _WORD_OVERRIDES[low]
    s = low
    for src, dst in _LATIN_DIGRAPHS:
        s = s.replace(src, dst)
    out = []
    for ch in s:
        out.append(_LATIN_SINGLE.get(ch, ch))
    return "".join(out)


def _num_to_ru(match: re.Match) -> str:
    raw = match.group(0).replace(",", ".")
    try:
        if "." in raw:
            val = float(raw)
            return num2words(val, lang="ru")
        val = int(raw)
        if abs(val) > 999_999_999_999:
            return " ".join(num2words(int(c), lang="ru") for c in raw if c.isdigit())
        return num2words(val, lang="ru")
    except Exception:
        return raw


def normalize_ru_text(text: str) -> str:
    s = (text or "").strip()
    s = re.sub(r"[*_`#~<>|]+", " ", s)
    s = s.replace("°C", " градусов ").replace("°", " градусов ").replace("%", " процентов ")
    # Convert ranges like 15-20 or 15–20 into separate numbers
    s = re.sub(r"(\d)\s*[-–—]\s*(\d)", r"\1 — \2", s)
    # Transliterate Latin words
    s = re.sub(r"[A-Za-z]+", lambda m: _translit_word(m.group(0)), s)
    # Convert numbers (including decimals) to Russian words
    s = re.sub(r"\d+(?:[.,]\d+)?", _num_to_ru, s)
    # Keep characters Silero handles cleanly
    s = re.sub(r"[^А-Яа-яЁё0-9\s.,!?;:()\-—+]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def split_chunks(text: str, max_len: int = 550) -> list[str]:
    if len(text) <= max_len:
        return [text] if text else []
    parts = re.split(r"(?<=[.!?…])\s+", text)
    chunks: list[str] = []
    cur = ""
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if len(cur) + len(p) + 1 <= max_len:
            cur = f"{cur} {p}".strip()
        else:
            if cur:
                chunks.append(cur)
            if len(p) <= max_len:
                cur = p
            else:
                words = p.split()
                cur = ""
                for w in words:
                    if len(cur) + len(w) + 1 <= max_len:
                        cur = f"{cur} {w}".strip()
                    else:
                        if cur:
                            chunks.append(cur)
                        cur = w
    if cur:
        chunks.append(cur)
    return chunks


def get_silero():
    global _SILERO_MODEL
    if _SILERO_MODEL is None:
        torch.set_num_threads(TORCH_THREADS)
        model_path = os.path.join(MODELS_DIR, "v5_ru.pt")
        if not os.path.isfile(model_path):
            model_path = os.path.join(MODELS_DIR, "v4_ru.pt")
        log(f"Loading Silero model from {model_path} (threads={TORCH_THREADS})...")
        imp = torch.package.PackageImporter(model_path)
        model = imp.load_pickle("tts_models", "model")
        model.to(torch.device("cpu"))
        # Warmup
        _ = model.apply_tts(text="Готов.", speaker=DEFAULT_VOICE if DEFAULT_VOICE in SILERO_SPEAKERS else "eugene", sample_rate=TARGET_SR, put_accent=True, put_yo=True)
        _SILERO_MODEL = model
        log("Silero model ready.")
    return _SILERO_MODEL


def get_piper(name: str) -> PiperVoice:
    if name not in _PIPER_CACHE:
        path = PIPER_MODELS[name]
        log(f"Loading Piper voice {name} from {path}...")
        _PIPER_CACHE[name] = PiperVoice.load(path)
        log(f"Piper voice {name} ready.")
    return _PIPER_CACHE[name]


def pcm16_to_wav_bytes(pcm: np.ndarray, sample_rate: int = TARGET_SR) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.astype(np.int16).tobytes())
    return buf.getvalue()


def synthesize_wav(text: str, voice: str) -> bytes:
    v = (voice or DEFAULT_VOICE).strip().lower()
    if v in ("default", "male", "adam", "dictor"):
        v = DEFAULT_VOICE

    with _SYNTH_LOCK:
        if v in PIPER_MODELS and os.path.isfile(PIPER_MODELS[v]):
            pv = get_piper(v)
            raw_buf = io.BytesIO()
            with wave.open(raw_buf, "wb") as wf:
                pv.synthesize_wav(text, wf)
            raw_buf.seek(0)
            with wave.open(raw_buf, "rb") as wf:
                sr = wf.getframerate()
                pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
            if sr != TARGET_SR and len(pcm) > 0:
                f = pcm.astype(np.float32)
                g = math.gcd(TARGET_SR, sr)
                resampled = resample_poly(f, TARGET_SR // g, sr // g)
                pcm = np.clip(resampled, -32768, 32767).astype(np.int16)
            return pcm16_to_wav_bytes(pcm, TARGET_SR)

        spk = v if v in SILERO_SPEAKERS else DEFAULT_VOICE
        model = get_silero()
        norm = normalize_ru_text(text)
        if not norm:
            norm = "Готово."
        chunks = split_chunks(norm, max_len=550)
        pieces: list[np.ndarray] = []
        pause = np.zeros(int(TARGET_SR * 0.12), dtype=np.int16)
        for idx, ch in enumerate(chunks):
            audio = model.apply_tts(
                text=ch,
                speaker=spk,
                sample_rate=TARGET_SR,
                put_accent=True,
                put_yo=True,
            )
            pcm = (audio.numpy() * 32767.0).clip(-32768, 32767).astype(np.int16)
            pieces.append(pcm)
            if idx + 1 < len(chunks):
                pieces.append(pause)
        full_pcm = np.concatenate(pieces) if pieces else np.zeros(2400, dtype=np.int16)
        return pcm16_to_wav_bytes(full_pcm, TARGET_SR)


class TTSHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        pass

    def _send_json(self, code: int, obj: dict) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path
        if path in ("/health", "/healthz", "/voices"):
            voices = list(SILERO_SPEAKERS) + [k for k, p in PIPER_MODELS.items() if os.path.isfile(p)]
            self._send_json(
                200,
                {
                    "status": "ok",
                    "default_voice": DEFAULT_VOICE,
                    "sample_rate": TARGET_SR,
                    "voices": voices,
                },
            )
            return
        self._send_json(404, {"error": f"Not found: {path}"})

    def do_POST(self):
        path = urllib.parse.urlparse(self.path).path
        if path != "/tts":
            self._send_json(404, {"error": f"Unsupported path: {path}"})
            return
        t0 = time.monotonic()
        try:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            req = json.loads(raw.decode("utf-8"))
        except Exception as e:
            self._send_json(400, {"error": f"Invalid JSON: {e}"})
            return

        text = str(req.get("text") or "").strip()
        voice = str(req.get("voice") or DEFAULT_VOICE).strip()
        if not text:
            self._send_json(400, {"error": "Empty text"})
            return

        try:
            wav_bytes = synthesize_wav(text, voice)
        except Exception as e:
            log(f"ERROR voice={voice} chars={len(text)} err={e!r}")
            self._send_json(500, {"error": repr(e)})
            return

        ms = int((time.monotonic() - t0) * 1000)
        log(f"OK voice={voice} chars={len(text)} ms={ms} bytes={len(wav_bytes)}")
        self.send_response(200)
        self.send_header("Content-Type", "audio/wav")
        self.send_header("Content-Length", str(len(wav_bytes)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(wav_bytes)


def main() -> None:
    get_silero()
    srv = ThreadingHTTPServer((LISTEN_HOST, LISTEN_PORT), TTSHandler)
    log(f"alice-tts listening on {LISTEN_HOST}:{LISTEN_PORT} default_voice={DEFAULT_VOICE}")
    srv.serve_forever()


if __name__ == "__main__":
    main()
