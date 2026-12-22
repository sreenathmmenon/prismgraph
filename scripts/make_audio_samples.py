#!/usr/bin/env python3
"""Make one short audio file per line of evals/multilingual_samples.jsonl.

  python3 scripts/make_audio_samples.py            # all samples
  python3 scripts/make_audio_samples.py ml02 ml04  # only these ids

Keys are read from the environment, then ./.env, then ~/.env, then ~/.config/prismgraph/env.
Any variable whose name contains SARVAM or ELEVEN (or XI_API) is accepted:
  SARVAM_API_KEY       Indian languages (Sarvam text-to-speech, WAV)
  ELEVENLABS_API_KEY   English and Hinglish (ElevenLabs, MP3)
A key is never printed. With no key for a line, macOS `say` is tried as a fallback.
Output: evals/audio_samples/<id>_<language_code>.<ext> and manifest.json. Standard library only.
"""
import base64, json, os, pathlib, shutil, subprocess, sys, urllib.error, urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "evals" / "multilingual_samples.jsonl"
OUT = ROOT / "evals" / "audio_samples"
ELEVEN_VOICE = os.environ.get("ELEVENLABS_VOICE_ID", "JBFqnCBsd6RMkjVDRZzb")
SAY_VOICES = {"hi-IN": "Lekha", "en-IN": "Rishi", "ta-IN": "Vani", "te-IN": "Geeta", "kn-IN": "Soumya", "bn-IN": "Piya"}


def load_env():
    for path in (ROOT / ".env", pathlib.Path.home() / ".env", pathlib.Path.home() / ".config" / "prismgraph" / "env"):
        if not path.is_file():
            continue
        for line in path.read_text(errors="ignore").splitlines():
            line = line.strip().removeprefix("export ").strip()
            if "=" in line and not line.startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip("'\""))


def find_key(*needles):
    """First non-empty variable whose name contains one of the needles. The value is never printed."""
    for name, value in os.environ.items():
        up = name.upper()
        if value and any(n in up for n in needles) and "VOICE" not in up and "URL" not in up and "MODEL" not in up:
            return value
    return None


def post(url, headers, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", **headers})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.read(), None
    except urllib.error.HTTPError as e:
        return None, f"HTTP {e.code}: {e.read()[:200].decode(errors='ignore')}"
    except Exception as e:  # network errors
        return None, f"{type(e).__name__}: {e}"


def sarvam(text, code):
    key = find_key("SARVAM")
    if not key:
        return None, "wav", "no SARVAM_API_KEY"
    raw, err = post("https://api.sarvam.ai/text-to-speech", {"api-subscription-key": key},
                    {"text": text, "language_code": code, "model": "bulbul:v3"})
    if err:
        return None, "wav", err
    audios = json.loads(raw).get("audios") or []
    return (base64.b64decode(audios[0]) if audios else None), "wav", (None if audios else "empty response")


def eleven(text):
    key = find_key("ELEVEN", "XI_API")
    if not key:
        return None, "mp3", "no ELEVENLABS_API_KEY"
    raw, err = post(f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVEN_VOICE}?output_format=mp3_44100_128",
                    {"xi-api-key": key}, {"text": text, "model_id": "eleven_multilingual_v2"})
    return raw, "mp3", err


def mac_say(text, code, path):
    voice = SAY_VOICES.get(code)
    if not shutil.which("say") or not voice:
        return "no macOS voice for this language"
    r = subprocess.run(["say", "-v", voice, "-o", str(path), "--data-format=LEF32@22050", text], capture_output=True, text=True)
    return None if r.returncode == 0 and path.exists() else (r.stderr.strip() or "say failed")


def main():
    load_env()
    print("Sarvam key:", "found" if find_key("SARVAM") else "not found", "| ElevenLabs key:", "found" if find_key("ELEVEN", "XI_API") else "not found")
    OUT.mkdir(parents=True, exist_ok=True)
    want = set(sys.argv[1:])
    manifest, made, failed = [], 0, 0
    for line in SRC.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        s = json.loads(line)
        if want and s["id"] not in want:
            continue
        code = s["language_code"]
        order = [s.get("tts", "sarvam")] + [e for e in ("sarvam", "elevenlabs") if e != s.get("tts")]
        audio, ext, engine, errors = None, "wav", None, []
        for eng in order:
            audio, ext, err = sarvam(s["query"], code) if eng == "sarvam" else eleven(s["query"])
            if audio:
                engine = eng
                break
            errors.append(f"{eng}: {err}")
        path = OUT / f"{s['id']}_{code}.{ext}"
        if audio:
            path.write_bytes(audio)
        else:
            path = OUT / f"{s['id']}_{code}.wav"
            err = mac_say(s["query"], code, path)
            if err:
                errors.append(f"say: {err}")
            else:
                engine = "macos-say"
        if engine:
            made += 1
            print(f"OK    {s['id']}  {s['lang']:<22} {engine:<11} {path.name}  {path.stat().st_size // 1024} KB")
            manifest.append({**s, "file": path.name, "engine": engine})
        else:
            failed += 1
            print(f"FAIL  {s['id']}  {s['lang']:<22} " + " | ".join(errors))
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n{made} made, {failed} failed. Files are in {OUT.relative_to(ROOT)}/")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
