"""
Hanna - voice assistant brain.

Flow:
  say "Hanna" (or press TALK on the dashboard)
  -> "Hanna" alone: she greets you by time of day and listens
  -> "Hanna, <anything>": she answers straight away
  -> Ollama (local LLM) understands it and, if needed, calls a tool:
       time / date / Google search / open website / WhatsApp / calendar / email / PC status
  -> reply is spoken with Fish Audio (falls back to the Windows voice if offline)
  -> keeps listening for follow-ups until you go quiet or say "goodbye"

Run on its own:      python hanna.py
Run with dashboard:  python dashboard.py
"""

import datetime
import io
import json
import os
import re
import shutil
import subprocess
import threading
import time
import webbrowser
from urllib.parse import quote_plus

import numpy as np
import ollama
import sounddevice as sd
import speech_recognition as sr

# =============================== SETTINGS ===============================
USER_NAME = "Alkesh"
HOME_TOWN = "Coventry"       # used when you ask about the weather without naming a place
ASSISTANT_NAME = "Hanna"
NAME_VARIANTS = ["hannah", "hanna", "hana", "anna", "ana", "hanah", "henna", "hunna", "hina"]
NAME_MATCH = 0.75            # how close a word must sound to "hanna" (lower = easier to wake)
ALSO_WAKE_ON = ["hello", "hey", "hi", "hiya"]   # speech-to-text often turns "Hanna" into "hello"
SHOW_HEARD = True            # print everything heard while waiting (helps tuning)
WAKE_MODE = "name"           # "name" = wakes when you say "Hanna", "clap" = double clap
WAKE_ENGINE = "vosk"         # "vosk" = offline wake-word listener (fast, reliable, private)
                             # "google" = old way (sends everything you say to Google to find the name)
WAKE_WORDS = ["hannah", "hey hannah", "okay hannah", "hi hannah"]

# Brain:  "ollama" = free, runs on your laptop (OLLAMA_MODEL)
#         "gemini" = Google Gemini, free tier, online   (needs GEMINI_API_KEY)
#         "groq"   = Groq, free tier, very fast, online  (needs GROQ_API_KEY)
#         "openai" = ChatGPT models, paid API, online   (needs OPENAI_API_KEY)
LLM_PROVIDER = "ollama"
CLOUD = {   # provider: (web address, key variable, model)
    "openai": (None, "OPENAI_API_KEY", "gpt-4.1-mini"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY", "gemini-3.8-flash"),
    "groq":   ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "openai/gpt-oss-20b"),
}
CLOUD_CAN_SEE_IMAGES = ("openai", "gemini")   # groq screenshots use the local vision model

# =====================================================================================
#  HANNA'S TWO BRAINS
#   1. MAIN BRAIN   = OLLAMA_MODEL below (Qwen3, on your laptop). Hears everything you say,
#                     uses memory, tools, apps, email. Private: never leaves your laptop.
#   2. CLOUD BRAIN  = SPECIALIST below (a big model on Ollama's servers). Only gets ONE
#                     hard question at a time (maths, logic, coding, research) - no memories.
#                     Setup once:  ollama signin     (no API key needed)
#   Backups if the cloud brain is busy/offline: Nemotron, DeepSeek, Kimi (NVIDIA_API_KEY),
#   Gemini (GEMINI_API_KEY). Missing keys are simply skipped.
# =====================================================================================
SPECIALIST = "gpt-oss:120b-cloud"       # cloud brain. Must be in Ollama's FREE plan (glm-5.3-flash:cloud is paid)

EXPERTS = {   # name: (web address, key variable, model)
    "glmcloud": ("http://localhost:11434/v1", "", SPECIALIST),          # through Ollama, no key
    "nemotron": ("https://integrate.api.nvidia.com/v1", "NVIDIA_API_KEY", "nvidia/nemotron-3.5-lightning-30b-a3b"),
    "deepseek": ("https://integrate.api.nvidia.com/v1", "NVIDIA_API_KEY", "deepseek-ai/deepseek-v4.1-flash"),
    "kimi":     ("https://integrate.api.nvidia.com/v1", "NVIDIA_API_KEY", "moonshotai/kimi-k3"),
    "glm":      ("https://integrate.api.nvidia.com/v1", "NVIDIA_API_KEY", "z-ai/glm-5.3-flash"),
    "gemini":   (CLOUD["gemini"][0], "GEMINI_API_KEY", CLOUD["gemini"][2]),
}
EXPERT_FOR = {   # who to ask first for each kind of question (the next ones are backups)
    "maths":    ["glmcloud", "nemotron", "deepseek", "gemini"],
    "logic":    ["glmcloud", "nemotron", "deepseek", "gemini"],
    "coding":   ["glmcloud", "nemotron", "glm", "gemini"],
    "research": ["glmcloud", "nemotron", "kimi", "gemini"],
    "general":  ["glmcloud", "nemotron", "gemini"],
}
EXPERT_TIMEOUT = 45          # seconds to wait for an online AI
EXPERT_FAST = True           # ask NVIDIA models to skip long "thinking" (much faster)
THINKING_OFF = {"chat_template_kwargs": {"enable_thinking": False, "thinking": False}}
OLLAMA_MODEL = "hanna-h1m"   # any Ollama model with the "tools" tag (fits a 4 GB GPU)
VISION_MODEL = "qwen3-vl:2b-instruct"   # reads screenshots (ollama pull qwen3-vl:2b-instruct)
THINKING = False             # Qwen "thinks" before answering - very slow for voice. Keep False.
MAX_REPLY_TOKENS = 200       # short spoken replies = faster
SHOW_TIMING = True           # print how long each step takes
MEMORY_ON = True             # long-term memory (needs hanna_long_memory.py + hanna_brain.py in this folder)
MEMORY_DEBUG = True          # print [memory] lines showing what she saves and finds
MEMORY_MIN_SCORE = 0.55      # how closely a memory must match to be used (higher = stricter)

# Voice: "edge" = free Microsoft neural voice, "fish" = Fish Audio (needs API credit),
#        "windows" = basic offline Windows voice
VOICE_ENGINE = "edge"
# Hanna's voice: "female" or "male" (change it in the dashboard: Settings -> General -> Voice)
EDGE_VOICES = {"female": "en-GB-SoniaNeural",   # other UK female voices: en-GB-LibbyNeural, en-GB-MaisieNeural
               "male": "en-GB-RyanNeural"}      # other UK male voice: en-GB-ThomasNeural
BACKUP_VOICES = {"female": ("hazel", "susan", "zira", "female"),   # offline Windows voices, best first
                 "male": ("george", "david", "mark", "male")}
SETTINGS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hanna_settings.json")


def _load_settings() -> dict:
    try:
        with open(SETTINGS_FILE, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


VOICE_GENDER = _load_settings().get("voice_gender", "female")
if VOICE_GENDER not in EDGE_VOICES:
    VOICE_GENDER = "female"


def set_voice_gender(gender: str) -> str:
    """Switch Hanna's voice between 'female' and 'male' and remember it after a restart."""
    global VOICE_GENDER
    gender = (gender or "").lower()
    if gender not in EDGE_VOICES:
        return VOICE_GENDER
    VOICE_GENDER = gender
    settings = _load_settings()
    settings["voice_gender"] = gender
    try:
        with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
            json.dump(settings, f, indent=1)
    except Exception as e:
        print("  (couldn't save the voice setting):", e)
    print(f"  [voice] now using the {gender} voice ({EDGE_VOICES[gender]})")
    return VOICE_GENDER
FISH_VOICE_ID = "9a9cf47702da476aa4629e2506d4a857"   # API key goes in FISH_API_KEY env variable

FOLLOWUP_SECONDS = 8         # how long to wait for a follow-up before going back to sleep

# Clap detection - only used when WAKE_MODE = "clap"
SAMPLE_RATE = 44100
BLOCK = 1024
CLAP_THRESHOLD = 0.35        # raise if noise triggers it, lower if it misses claps
MIN_GAP, MAX_GAP = 0.15, 1.0

HERE = os.path.dirname(os.path.abspath(__file__))
CONTACTS_FILE = os.path.join(HERE, "contacts.json")
GOOGLE_CREDENTIALS = os.path.join(HERE, "credentials.json")
GOOGLE_TOKEN = os.path.join(HERE, "token.json")

# The dashboard's TALK button sets this to wake Hanna without speaking her name.
WAKE = threading.Event()
# Stops a typed question and a spoken one from talking over each other.
TALK_LOCK = threading.RLock()


# =============================== VOICE OUT ===============================
_fish = None


def _fish_client():
    global _fish
    if _fish is None and os.getenv("FISH_API_KEY"):
        from fishaudio import FishAudio
        _fish = FishAudio()
    return _fish


def _play_mp3(data: bytes):
    """Play MP3 audio with Windows' built-in player (no pygame needed)."""
    import ctypes
    import tempfile
    path = os.path.join(tempfile.gettempdir(), "hanna_voice.mp3")
    mci = ctypes.windll.winmm.mciSendStringW
    mci("close hanna", None, 0, None)          # release the previous clip
    with open(path, "wb") as f:
        f.write(data)
    mci(f'open "{path}" type mpegvideo alias hanna', None, 0, None)
    mci("play hanna wait", None, 0, None)      # waits until she finishes speaking
    mci("close hanna", None, 0, None)


def _backup_voice(text: str):
    import pyttsx3
    engine = pyttsx3.init()          # created per call: safer when running in a thread
    engine.setProperty("rate", 175)
    # pick an offline Windows voice that matches the chosen gender (Settings -> Voice)
    voices = engine.getProperty("voices") or []
    for wanted in BACKUP_VOICES[VOICE_GENDER]:
        match = next((v for v in voices if wanted in (v.name or "").lower()), None)
        if match:
            engine.setProperty("voice", match.id)
            break
    engine.say(text)
    engine.runAndWait()
    engine.stop()


def _edge_tts(text: str) -> bytes:
    """Free Microsoft neural voice (needs internet)."""
    import asyncio
    import edge_tts

    async def run():
        data = b""
        async for chunk in edge_tts.Communicate(text, EDGE_VOICES[VOICE_GENDER]).stream():
            if chunk["type"] == "audio":
                data += chunk["data"]
        return data

    return asyncio.run(run())


def _fish_tts(text: str) -> bytes:
    client = _fish_client()
    if not client:
        raise RuntimeError("FISH_API_KEY is not set")
    kwargs = {"text": text}
    if FISH_VOICE_ID:
        kwargs["reference_id"] = FISH_VOICE_ID
    return client.tts.convert(**kwargs)


VOICE_ON = True              # the dashboard's Voice ON / OFF buttons change this


def stop_speaking():
    """Cut Hanna off mid-sentence (dashboard Voice OFF button)."""
    try:
        import ctypes
        ctypes.windll.winmm.mciSendStringW("stop hanna", None, 0, None)
    except Exception:
        pass


def speak(text: str):
    print(f"{ASSISTANT_NAME}: {text}")
    if not VOICE_ON:
        return                                     # voice off: text only
    t0 = time.time()
    try:
        _speak(text)
        time.sleep(AFTER_VOICE_PAUSE)            # let the speaker go quiet before the mic listens
    finally:
        if SHOW_TIMING:
            print(f"  [voice {time.time() - t0:.1f}s]")


def _speak(text: str):
    try:
        if VOICE_ENGINE == "edge":
            _play_mp3(_edge_tts(text))
            return
        if VOICE_ENGINE == "fish":
            _play_mp3(_fish_tts(text))
            return
    except Exception as e:
        print(f"  [voice] {VOICE_ENGINE} voice failed ({str(e)[:80]}) - using the Windows backup voice")
    _backup_voice(text)


# =============================== EARS ===============================
def wait_for_double_clap():
    """Return after a double clap, or when the dashboard TALK button is pressed."""
    WAKE.clear()
    print("\nWaiting for a double clap...")
    last_clap = 0.0
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, blocksize=BLOCK) as stream:
        while not WAKE.is_set():
            audio, _ = stream.read(BLOCK)
            if float(np.max(np.abs(audio))) > CLAP_THRESHOLD:
                now = time.time()
                if MIN_GAP < now - last_clap < MAX_GAP:
                    print("Double clap!")
                    return
                last_clap = now
                time.sleep(0.1)


_recognizer = sr.Recognizer()


LISTEN_RATE = 16000          # 16 kHz is plenty for speech recognition
SPEECH_SENSITIVITY = 3.0     # speech must be this many times louder than room noise
END_SILENCE = 1.2            # seconds of quiet that mean "finished speaking" (raise if she cuts you off)
SPEECH_LANGUAGES = ["en-GB", "en-IN", "en-US"]   # tried in order when the first one can't make out the words
AFTER_VOICE_PAUSE = 0.35     # wait after Hanna speaks, so the mic doesn't catch the end of her own voice
SAVE_MISHEARD = True         # save audio she couldn't understand as last_misheard.wav (to check your mic)
HEARD_NOTHING = False        # True when the last phrase was heard but not understood


_noise_floor = None


def _record_phrase(timeout: float, phrase_limit: float, quiet: bool = False) -> bytes:
    """Record one spoken phrase with sounddevice (no PyAudio needed)."""
    global _noise_floor
    from collections import deque
    block = int(LISTEN_RATE * 0.05)                     # 50 ms chunks
    level = lambda d: float(np.sqrt(np.mean(d.astype(np.float32) ** 2)))
    with sd.InputStream(samplerate=LISTEN_RATE, channels=1, dtype="int16", blocksize=block) as stream:
        # measure room noise: 0.4 s the first time, then just a quick 0.1 s check
        noise = [level(stream.read(block)[0]) for _ in range(8 if _noise_floor is None else 2)]
        n = float(np.mean(noise))
        # remember the quiet-room level, so talking during calibration doesn't raise it much
        _noise_floor = n if _noise_floor is None else min(n, _noise_floor * 1.2)
        threshold = max(300.0, _noise_floor * SPEECH_SENSITIVITY)
        if not quiet:
            print("Listening...")
        pre_roll = deque(maxlen=6)                      # keep the start of the first word
        frames, silent, start, t0 = [], 0, None, time.time()
        while True:
            if quiet and WAKE.is_set():
                return b""                              # TALK button pressed
            data, _ = stream.read(block)
            loud = level(data) > threshold
            if start is None:
                pre_roll.append(data)
                if loud:
                    start = time.time()
                    frames.extend(pre_roll)
                elif time.time() - t0 > timeout:
                    return b""                          # nobody spoke
                continue
            frames.append(data)
            silent = 0 if loud else silent + 1
            if silent * 0.05 >= END_SILENCE or time.time() - start > phrase_limit:
                break
    return np.concatenate(frames).tobytes()


def _hear(timeout: float, phrase_limit: float, quiet: bool = False) -> str:
    """Record a phrase and turn it into text ('' if nothing understood)."""
    try:
        raw = _record_phrase(timeout, phrase_limit, quiet)
    except Exception as e:                              # mic busy / unplugged / Windows audio hiccup
        print("(Microphone error, retrying in 2 seconds):", e)
        time.sleep(2)
        return ""
    if not raw:
        return ""
    global HEARD_NOTHING
    HEARD_NOTHING = False
    audio = sr.AudioData(raw, LISTEN_RATE, 2)
    seconds = len(raw) / 2 / LISTEN_RATE
    t0 = time.time()
    for lang in (SPEECH_LANGUAGES if not quiet else SPEECH_LANGUAGES[:1]):
        try:
            text = _recognizer.recognize_google(audio, language=lang).lower()
            if SHOW_TIMING and not quiet:
                extra = "" if lang == SPEECH_LANGUAGES[0] else f", understood as {lang}"
                print(f"  [speech-to-text {time.time() - t0:.1f}s, you spoke {seconds:.1f}s{extra}]")
            return text
        except sr.UnknownValueError:
            continue
        except sr.RequestError as e:
            print("(Speech recognition service unreachable - check internet)", e)
            time.sleep(2)
            return ""
    if not quiet:
        HEARD_NOTHING = True
        peak = int(np.max(np.abs(np.frombuffer(raw, dtype=np.int16)))) if raw else 0
        hint = " - very quiet, move closer or raise the mic volume" if peak < 2500 else ""
        print(f"(Heard {seconds:.1f}s of sound but couldn't make out the words; loudness {peak}/32767{hint})")
        if SAVE_MISHEARD:
            try:
                import wave
                with wave.open(os.path.join(HERE, "last_misheard.wav"), "wb") as w:
                    w.setnchannels(1); w.setsampwidth(2); w.setframerate(LISTEN_RATE); w.writeframes(raw)
            except Exception:
                pass
    return ""


def listen(timeout: int = FOLLOWUP_SECONDS, phrase_limit: int = 12, retry: bool = True) -> str:
    """Listen for one thing you say to Hanna (used during a conversation).
    If she heard you but couldn't make out the words, she asks once more instead of giving up."""
    text = _hear(timeout, phrase_limit)
    if not text and HEARD_NOTHING and retry:
        speak("Sorry, I didn't catch that. Could you say it again?")
        text = _hear(timeout, phrase_limit)
    if text:
        print(f"You: {text}")
    return text


def wait_for_name() -> str:
    """Listen in the background until you say 'Hanna' (or press TALK).
    Returns whatever you said after her name ('' if you only said the name)."""
    WAKE.clear()
    print(f"\nWaiting for you to say '{ASSISTANT_NAME}'...")
    while not WAKE.is_set():
        text = _hear(timeout=6, phrase_limit=10, quiet=True)
        if text:
            if SHOW_HEARD:
                print(f"  (heard: {text})")
            cmd = strip_name(text)
            if cmd is not None:
                print(f"You: {text}")
                return cmd
    return ""                                           # woken by the TALK button


_vosk_model = None


def _load_vosk():
    """Load the small offline speech model (downloads ~40 MB automatically the first time)."""
    global _vosk_model
    if _vosk_model is None:
        from vosk import Model, SetLogLevel      # pip install vosk
        SetLogLevel(-1)
        print("Loading wake-word model (first time downloads about 40 MB)...")
        _vosk_model = Model(model_name="vosk-model-small-en-us-0.15")
    return _vosk_model


def wait_for_name_vosk() -> str:
    """Listen continuously ON THE LAPTOP for the word 'Hanna' - nothing is sent online.
    Then record the rest of the sentence ('Hanna, play ...') and send only that to Google."""
    from vosk import KaldiRecognizer
    rec = KaldiRecognizer(_load_vosk(), LISTEN_RATE, json.dumps(WAKE_WORDS + ["[unk]"]))
    WAKE.clear()
    print(f"\nWaiting for you to say '{ASSISTANT_NAME}'... (offline)")
    heard = False
    with sd.RawInputStream(samplerate=LISTEN_RATE, blocksize=2000, dtype="int16", channels=1) as stream:
        while not WAKE.is_set():
            data, _ = stream.read(2000)                     # 1/8 second of sound
            if rec.AcceptWaveform(bytes(data)):
                text = json.loads(rec.Result()).get("text", "")
            else:
                text = json.loads(rec.PartialResult()).get("partial", "")
            if "hannah" in text.split():
                heard = True
                break
    if not heard:
        return ""                                           # woken by the TALK button
    print("  (heard: Hanna)")
    # keep recording: catches "...play Shape of You" said straight after her name
    rest = _hear(timeout=1.2, phrase_limit=10)
    cmd = strip_name(rest)
    cmd = rest if cmd is None else cmd
    if cmd:
        print(f"You: {cmd}")
    return cmd


def _use_google_wake():
    global WAKE_ENGINE
    WAKE_ENGINE = "google"


def wait_for_wake() -> str:
    if WAKE_MODE == "clap":
        wait_for_double_clap()
        return ""
    if WAKE_ENGINE == "vosk":
        try:
            return wait_for_name_vosk()
        except ImportError:
            print("(vosk isn't installed - run: pip install vosk. Using Google wake-up for now.)")
            _use_google_wake()
        except Exception as e:
            print("(offline wake-word failed, using Google wake-up instead):", e)
            if _vosk_model is None:                     # model couldn't load -> stop retrying
                _use_google_wake()
    return wait_for_name()


def strip_name(text: str):
    """Return what was said after the name, or None if the name wasn't said.
    Also accepts close mishearings like 'henna' or 'hanah'."""
    from difflib import SequenceMatcher
    words = re.findall(r"[\w'.+-]+", text.lower())
    for i, w in enumerate(words):
        w = w.replace("'s", "")
        if w in NAME_VARIANTS or SequenceMatcher(None, w, "hanna").ratio() >= NAME_MATCH:
            return " ".join(words[i + 1:]).strip()
    if words and words[0] in ALSO_WAKE_ON:            # "hello ..." / "hey ..." at the start
        return " ".join(words[1:]).strip()
    return None


def greeting() -> str:
    h = datetime.datetime.now().hour
    if 5 <= h < 12:
        return "Good morning"
    if 12 <= h < 17:
        return "Good afternoon"
    if 17 <= h < 21:
        return "Good evening"
    return "Hello"


def farewell() -> str:
    h = datetime.datetime.now().hour
    if h >= 21 or h < 5:
        return f"Good night {USER_NAME}, sleep well."
    return f"Okay {USER_NAME}, just say my name when you need me."


# =============================== TOOLS ===============================
# Ollama reads each function's docstring to decide when to call it.

TIMEZONES = {
    "uk": "Europe/London", "united kingdom": "Europe/London", "england": "Europe/London",
    "britain": "Europe/London", "london": "Europe/London", "scotland": "Europe/London",
    "wales": "Europe/London", "coventry": "Europe/London", "here": "Europe/London",
    "ireland": "Europe/Dublin", "dublin": "Europe/Dublin",
    "india": "Asia/Kolkata", "delhi": "Asia/Kolkata", "mumbai": "Asia/Kolkata",
    "bangalore": "Asia/Kolkata", "chennai": "Asia/Kolkata", "kolkata": "Asia/Kolkata",
    "hyderabad": "Asia/Kolkata", "pakistan": "Asia/Karachi", "nepal": "Asia/Kathmandu",
    "bangladesh": "Asia/Dhaka", "sri lanka": "Asia/Colombo", "dubai": "Asia/Dubai",
    "uae": "Asia/Dubai", "saudi arabia": "Asia/Riyadh", "qatar": "Asia/Qatar",
    "singapore": "Asia/Singapore", "china": "Asia/Shanghai", "beijing": "Asia/Shanghai",
    "hong kong": "Asia/Hong_Kong", "japan": "Asia/Tokyo", "tokyo": "Asia/Tokyo",
    "korea": "Asia/Seoul", "australia": "Australia/Sydney", "sydney": "Australia/Sydney",
    "melbourne": "Australia/Melbourne", "new zealand": "Pacific/Auckland",
    "usa": "America/New_York", "america": "America/New_York", "us": "America/New_York",
    "united states": "America/New_York",
    "new york": "America/New_York", "washington": "America/New_York",
    "chicago": "America/Chicago", "texas": "America/Chicago", "los angeles": "America/Los_Angeles",
    "california": "America/Los_Angeles", "san francisco": "America/Los_Angeles",
    "canada": "America/Toronto", "toronto": "America/Toronto", "vancouver": "America/Vancouver",
    "brazil": "America/Sao_Paulo", "mexico": "America/Mexico_City",
    "france": "Europe/Paris", "paris": "Europe/Paris", "germany": "Europe/Berlin",
    "berlin": "Europe/Berlin", "spain": "Europe/Madrid", "madrid": "Europe/Madrid",
    "italy": "Europe/Rome", "rome": "Europe/Rome", "netherlands": "Europe/Amsterdam",
    "amsterdam": "Europe/Amsterdam", "poland": "Europe/Warsaw", "russia": "Europe/Moscow",
    "moscow": "Europe/Moscow", "turkey": "Europe/Istanbul", "egypt": "Africa/Cairo",
    "south africa": "Africa/Johannesburg", "nigeria": "Africa/Lagos", "kenya": "Africa/Nairobi",
}


def _zone_from_city(key: str):
    """Look a city up in the full world time-zone list (about 400 cities, e.g. 'honolulu', 'kathmandu')."""
    try:
        from zoneinfo import available_timezones
        for tz in available_timezones():
            if tz.split("/")[-1].replace("_", " ").lower() == key:
                return tz
    except Exception:
        pass
    return None


def get_time(place: str = "") -> str:
    """Get the current time, either here on the laptop or in a named country or city.

    Args:
      place: Country or city, e.g. 'India' or 'New York'. Leave empty for local time.
    """
    key = (place or "").lower().strip(" ?.!").removeprefix("the ")
    key = re.sub(r"\s+(right now|now|currently|at the moment|today|please|time)$", "", key).strip()
    key = re.sub(r"^(the)\s+", "", key)
    if not key or key in ("local", "my time", "now"):
        return "Local time: " + datetime.datetime.now().strftime("%I:%M %p")
    zone = TIMEZONES.get(key) or _zone_from_city(key)
    if not zone:
        return f"I don't know the time zone for {place}. Local time is " + \
               datetime.datetime.now().strftime("%I:%M %p")
    try:
        from zoneinfo import ZoneInfo
        now = datetime.datetime.now(ZoneInfo(zone))
    except Exception:
        return "Time zones need the tzdata package: run  pip install tzdata"
    name = key.upper() if len(key) <= 3 else key.title()
    if key in ("usa", "us", "america", "united states"):
        name = "the US (New York time)"
    return f"Time in {name}: " + now.strftime("%I:%M %p, %A")


def _quick_answer(cmd: str):
    """Answer simple time/date questions instantly and exactly, without the AI."""
    c = cmd.lower().strip(" ?.!")
    if re.search(r"\b(timer|alarm|search|open|remind|set)\b", c):
        return None
    if re.search(r"\btime\b", c) and len(c.split()) <= 10:
        m = re.search(r"\btime\b.*?\b(?:in|at|for)\s+(?:the\s+)?([a-z .]+)$", c)
        result = get_time(m.group(1)) if m else get_time()
        return result.replace("Local time: ", "It's ").replace("Time in ", "In ").replace(": ", " it's ")
    if re.search(r"\b(date|what day|which day|today's day)\b", c) and len(c.split()) <= 8:
        return "Today is " + get_date()
    return None


WEATHER_WORDS = {0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast", 45: "foggy",
                 48: "freezing fog", 51: "light drizzle", 53: "drizzle", 55: "heavy drizzle",
                 56: "freezing drizzle", 57: "heavy freezing drizzle", 61: "light rain", 63: "rain",
                 65: "heavy rain", 66: "freezing rain", 67: "heavy freezing rain", 71: "light snow",
                 73: "snow", 75: "heavy snow", 77: "snow grains", 80: "light showers", 81: "showers",
                 82: "heavy showers", 85: "snow showers", 86: "heavy snow showers", 95: "thunderstorms",
                 96: "thunderstorms with hail", 99: "severe thunderstorms with hail"}


_GEO_CACHE = {}               # town name -> (latitude, longitude, proper name): no repeat look-ups
_METEO_DOWN_UNTIL = 0.0       # if Open-Meteo is blocked, use the backup service for 30 minutes


def _get_json(url: str, params: dict = None, tries: int = 3):
    """GET a JSON web API, retrying when the connection drops (Windows error 10054, timeouts)."""
    import requests
    last = None
    for i in range(tries):
        try:
            r = requests.get(url, params=params, timeout=8, headers={"User-Agent": "Hanna-assistant/1.0"})
            r.raise_for_status()
            return r.json()
        except Exception as e:
            last = e
            time.sleep(0.6 * (i + 1))
    raise last


def _weather_backup(name: str, d: int) -> str:
    """Second weather service (wttr.in), used when Open-Meteo can't be reached."""
    from urllib.parse import quote
    j = _get_json(f"https://wttr.in/{quote(name)}", {"format": "j1"}, tries=2)
    day = j["weather"][d]
    hi, lo = round(float(day["maxtempC"])), round(float(day["mintempC"]))
    rain = max(int(h.get("chanceofrain", 0)) for h in day.get("hourly", [{}]))
    if d == 1:
        sky = day["hourly"][4]["weatherDesc"][0]["value"].lower()
        return f"Tomorrow in {name}: {sky}, between {lo} and {hi} degrees, with a {rain} percent chance of rain."
    c = j["current_condition"][0]
    temp, feels = int(c["temp_C"]), int(c["FeelsLikeC"])
    sky = c["weatherDesc"][0]["value"].lower()
    feel_txt = f", feeling like {feels}" if abs(feels - temp) >= 2 else ""
    return (f"In {name} it's {temp} degrees and {sky}{feel_txt}. Today's high is {hi} and low {lo}, "
            f"with a {rain} percent chance of rain.")


def get_weather(place: str = "", day: str = "now") -> str:
    """Get the real weather for a town or city: right now, today or tomorrow. Use this for any
    question about weather, temperature, rain, wind or what to wear.

    Args:
      place: Town or city, e.g. 'Coventry' or 'Delhi'. Leave empty for the user's home town.
      day: 'now', 'today' or 'tomorrow'
    """
    name = (place or "").strip(" ?.!") or HOME_TOWN
    name = re.sub(r"^(the\s+)", "", name, flags=re.I)
    d = 1 if "tomorrow" in (day or "").lower() else 0
    global _METEO_DOWN_UNTIL
    try:
        if time.time() < _METEO_DOWN_UNTIL:      # Open-Meteo failed recently -> go straight to the backup
            raise ConnectionError("Open-Meteo skipped (failed recently)")
        key = name.lower()
        if key not in _GEO_CACHE:
            geo = _get_json("https://geocoding-api.open-meteo.com/v1/search",
                            {"name": name, "count": 1, "language": "en", "format": "json"}, tries=2).get("results")
            if not geo:
                return f"I couldn't find a place called {name}."
            _GEO_CACHE[key] = (geo[0]["latitude"], geo[0]["longitude"], geo[0]["name"])
        lat, lon, town = _GEO_CACHE[key]
        w = _get_json("https://api.open-meteo.com/v1/forecast", {
            "latitude": lat, "longitude": lon, "timezone": "auto",
            "current": "temperature_2m,apparent_temperature,weather_code,wind_speed_10m",
            "daily": "weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max",
            "forecast_days": 2, "wind_speed_unit": "mph"}, tries=2)
    except Exception as e:
        if "skipped" not in str(e):
            _METEO_DOWN_UNTIL = time.time() + 1800
        print(f"  [weather] Open-Meteo failed ({str(e)[:80]}), trying the backup service")
        try:
            return _weather_backup(name, d)
        except Exception as e2:
            print(f"  [weather] backup failed too: {str(e2)[:80]}")
            return "I couldn't reach the weather service just now. Please try again in a minute."
    daily = w["daily"]
    hi, lo = round(daily["temperature_2m_max"][d]), round(daily["temperature_2m_min"][d])
    rain = daily["precipitation_probability_max"][d]
    rain_txt = f", with a {rain} percent chance of rain" if rain is not None else ""
    if d == 1:
        sky = WEATHER_WORDS.get(daily["weather_code"][1], "mixed weather")
        return f"Tomorrow in {town}: {sky}, between {lo} and {hi} degrees{rain_txt}."
    c = w["current"]
    sky = WEATHER_WORDS.get(c["weather_code"], "mixed weather")
    temp, feels = round(c["temperature_2m"]), round(c["apparent_temperature"])
    feel_txt = f", feeling like {feels}" if abs(feels - temp) >= 2 else ""
    return (f"In {town} it's {temp} degrees and {sky}{feel_txt}. Today's high is {hi} and low {lo}"
            f"{rain_txt}.")


def _quick_weather(cmd: str):
    """'weather', 'weather in delhi', 'will it rain tomorrow' -> answer instantly, without the AI."""
    c = cmd.lower().strip(" ?.!")
    if not re.search(r"\b(weather|forecast|temperature outside|raining|rain today|rain tomorrow|"
                     r"will it rain|is it cold|is it hot|how cold|how hot)\b", c) or len(c.split()) > 12:
        return None
    day = "tomorrow" if "tomorrow" in c else "now"
    m = re.search(r"\b(?:in|at|for)\s+(?!the morning|the evening|the afternoon)([a-z][a-z .'-]+?)"
                  r"(?:\s+(?:now|today|tomorrow|right now|this week|please))*$", c)
    return get_weather(m.group(1) if m else "", day)


def get_date() -> str:
    """Get today's date and day of the week."""
    return datetime.datetime.now().strftime("%A, %d %B %Y")


def search_web(query: str) -> str:
    """Search Google and open the results in the browser. Use this (not open_website) whenever the
    user wants to search or look something up, including "open google and search for X".

    Args:
      query: What to search for
    """
    webbrowser.open("https://www.google.com/search?q=" + quote_plus(query))
    return f"Opened Google results for '{query}'."


SITES = {
    "youtube": "https://www.youtube.com", "gmail": "https://mail.google.com",
    "email": "https://mail.google.com", "whatsapp": "https://web.whatsapp.com",
    "calendar": "https://calendar.google.com", "google": "https://www.google.com",
    "maps": "https://maps.google.com", "chatgpt": "https://chatgpt.com",
    "claude": "https://claude.ai", "linkedin": "https://www.linkedin.com",
    "github": "https://github.com", "music": "https://music.youtube.com",
}


def _clean_name(name: str) -> str:
    key = name.lower().strip(" .?!")
    key = re.sub(r"^(the|my|your)\s+", "", key)
    key = re.sub(r"\s+(app|application|website|site|page|for me|please|now)$", "", key)
    return key.strip()


DISPLAY = {"youtube": "YouTube", "gmail": "Gmail", "email": "your email", "whatsapp": "WhatsApp",
           "linkedin": "LinkedIn", "github": "GitHub", "chatgpt": "ChatGPT", "vs code": "VS Code",
           "vscode": "VS Code", "calc": "Calculator", "cmd": "Command Prompt"}


def _display(key: str) -> str:
    return DISPLAY.get(key, key if "." in key else key.title())


def open_website(name: str) -> str:
    """Open a website or web app in the browser, e.g. youtube, gmail, whatsapp, calendar, github, or a web address.

    Args:
      name: Site name or web address
    """
    key = _clean_name(name)
    if key in APPS and key not in SITES:
        return open_app(key)
    url = SITES.get(key) or SITES.get(key.replace(".com", "").replace(" ", ""))
    if not url:
        url = key if key.startswith("http") else ("https://" + key if "." in key else None)
    if not url:
        return search_web(name)
    webbrowser.open(url)
    return f"Opened {_display(key)}."


# Programs on the laptop: name -> what Windows "start" should run
APPS = {
    "chrome": "chrome", "google chrome": "chrome", "browser": "chrome", "edge": "msedge",
    "microsoft edge": "msedge", "firefox": "firefox", "notepad": "notepad", "calculator": "calc",
    "calc": "calc", "file explorer": "explorer", "explorer": "explorer", "files": "explorer",
    "my files": "explorer", "settings": "ms-settings:", "spotify": "spotify:", "vs code": "code",
    "vscode": "code", "visual studio code": "code", "word": "winword", "excel": "excel",
    "powerpoint": "powerpnt", "paint": "mspaint", "camera": "microsoft.windows.camera:",
    "task manager": "taskmgr", "command prompt": "cmd", "cmd": "cmd", "terminal": "wt",
    "whatsapp desktop": "whatsapp:", "store": "ms-windows-store:", "photos": "ms-photos:",
}


def open_app(name: str) -> str:
    """Open a program on the laptop, e.g. Chrome, Edge, Notepad, Calculator, File Explorer, Settings,
    Spotify, VS Code, Word, Excel, Task Manager.

    Args:
      name: Program name
    """
    key = _clean_name(name)
    target = APPS.get(key)
    if not target:
        return open_website(name) if key in SITES or "." in key else f"I don't know how to open {name}."
    try:
        if target.endswith(":"):
            os.startfile(target)                  # Windows URI like ms-settings: or spotify:
        else:
            import subprocess
            subprocess.Popen(f'start "" {target}', shell=True)
    except Exception as e:
        return f"Couldn't open {name}: {e}"
    return f"Opened {_display(key)}."


def search_youtube(query: str) -> str:
    """Show a list of YouTube search results. Use ONLY when the user explicitly says 'search' or wants
    to browse results. If they name a song, artist or video to hear or watch, use play_youtube instead.

    Args:
      query: What to look for on YouTube
    """
    webbrowser.open("https://www.youtube.com/results?search_query=" + quote_plus(query))
    return f"Opened YouTube results for '{query}'."


def play_youtube(query: str) -> str:
    """Play a song, artist or video on YouTube: opens the best match so it starts playing. Use this whenever
    the user names something to listen to or watch, e.g. 'Shape of You on YouTube' or 'some Arijit Singh'.

    Args:
      query: Song, artist or video to play, e.g. 'Shape of You Ed Sheeran'
    """
    try:
        import requests
        html = requests.get("https://www.youtube.com/results",
                            params={"search_query": query}, timeout=8,
                            headers={"User-Agent": "Mozilla/5.0", "Accept-Language": "en-GB"}).text
        m = re.search(r'"videoId":"([\w-]{11})"', html)
    except Exception:
        m = None
    if not m:                                    # couldn't find a video -> show the results instead
        return search_youtube(query)
    webbrowser.open(f"https://www.youtube.com/watch?v={m.group(1)}")
    return f"Playing {query} on YouTube."


def _quick_action(cmd: str):
    """Handle simple 'open / search / play' commands instantly, without the AI."""
    c = cmd.lower().strip(" .?!")
    c = re.sub(r"^(can you|could you|please|hey|ok|okay)\s+", "", c)
    c = re.sub(r"\s+(please|for me|now)$", "", c)
    # Email: "email joshy saying ...", "send an email to boss about leave saying ..."
    if re.search(r"\be-?mail\b", c) and not c.startswith(("check", "read", "open")):
        done = _quick_email(c)
        if done:
            return done
    # WhatsApp: "message mum saying I'm on my way", "send hi to dad", "tell mum that ..."
    if re.search(r"\b(message|whatsapp|text|msg|tell|send)\b", c):
        done = _quick_whatsapp(c)
        if done:
            return done
    # Play: "play X", "play X on youtube", "open youtube and play X", "put on X"
    m = re.match(r"^(?:(?:open |go to |on |use )?youtube\s+(?:and\s+|to\s+|then\s+)?|and\s+)?"
                 r"(?:play|put on|listen to)\s+(?:the\s+song\s+|song\s+)?(.+?)(?:\s+(?:on|in|from|using) youtube)?$", c)
    if m and m.group(1) not in ("music", "a song", "something", "some music"):
        return play_youtube(m.group(1))
    if m:                                        # "play music" with no song named
        return play_youtube("top hits playlist")
    # Just a name + YouTube: "shape of you on youtube", "youtube shape of you", "i want to listen to X"
    m = (re.match(r"^(?!search\b|find\b|open\b|go\b)(.+?)\s+(?:on|in|from) youtube$", c)
         or re.match(r"^youtube\s+(?!and\b)(.+)$", c)
         or re.match(r"^(?:i want to|i wanna|let me|let's)\s+(?:listen to|hear|watch)\s+(.+?)(?:\s+on youtube)?$", c))
    if m:
        return play_youtube(m.group(1))
    # YouTube search: "search X on youtube", "search youtube for X", "open youtube and search X"
    m = (re.match(r"^(?:open youtube and )?(?:search|find)\s+(?:for\s+)?(.+?)\s+on youtube$", c)
         or re.match(r"^(?:open youtube and |go to youtube and )(?:search|find)\s+(?:for\s+)?(.+)$", c)
         or re.match(r"^search youtube for\s+(.+)$", c))
    if m:
        return search_youtube(m.group(1)).replace("Opened", "Opening")
    # "search time" / "search time in india" -> just tell the time
    m = re.match(r"^(?:search|google|look up)\s+(?:for\s+)?(?:the\s+)?(?:current\s+)?time(?:\s+(?:in|at)\s+(.+))?$", c)
    if m:
        r = get_time(m.group(1) or "")
        return r.replace("Local time: ", "It's ").replace("Time in ", "In ").replace(": ", " it's ")
    # Google in the browser: "google X", "open google and search X"  ("search X" alone = read the web, below)
    m = (re.match(r"^(?:(?:open google and |go to google and )(?:search|look up)|google)\s+(?:for\s+)?(.+)$", c))
    if m and not m.group(1).startswith("my "):
        return search_web(m.group(1)).replace("Opened", "Opening")
    # "open X" / "launch X" / "start X" (only when X is a known app or site)
    m = re.match(r"^(?:open|launch|start|go to)\s+(.+)$", c)
    if m:
        parts = [p.strip() for p in re.split(r"\s+and\s+", m.group(1))]
        if all(_clean_name(p) in APPS or _clean_name(p) in SITES or "." in p for p in parts):
            done = [open_app(p) if _clean_name(p) in APPS else open_website(p) for p in parts]
            return " ".join(d.replace("Opened", "Opening") for d in done)
    return None


WHATSAPP_MODE = "auto"       # "auto" = desktop app if installed, else WhatsApp Web; or "desktop" / "web"
DEFAULT_COUNTRY_CODE = "+44" # added to numbers like 07911 123456 from your Google contacts
FIND_IN_WHATSAPP_BY_NAME = True   # no number found -> search the name inside the WhatsApp desktop app
AUTO_SEND_BY_NAME = False         # False = type the message and let YOU press Enter (safer)
EXAMPLE_NUMBERS = ("+447700900000", "+447700900001")


def _load_contacts() -> dict:
    with open(CONTACTS_FILE, encoding="utf-8") as f:
        return {k.lower().strip(): str(v).strip() for k, v in json.load(f).items()}


def _find_contact(name: str, contacts: dict, fuzzy: bool = True):
    """Match 'mum', 'my mum', 'mom' etc. to a saved contact name."""
    from difflib import get_close_matches
    key = re.sub(r"^(my|to)\s+", "", name.lower().strip(" .?!"))
    same = {"mom": "mum", "mother": "mum", "mummy": "mum", "mommy": "mum", "mama": "mum",
            "father": "dad", "daddy": "dad", "papa": "dad"}
    if key not in contacts and same.get(key) in contacts:
        key = same[key]
    if key in contacts:
        return key
    if not fuzzy:
        return None
    close = get_close_matches(key, contacts.keys(), n=1, cutoff=0.7)
    return close[0] if close else None


def _whatsapp_desktop_installed() -> bool:
    try:
        import winreg
        winreg.CloseKey(winreg.OpenKey(winreg.HKEY_CLASSES_ROOT, "whatsapp"))
        return True
    except Exception:
        return False


def _send_with_desktop_app(number: str, message: str):
    """Open the chat in the WhatsApp desktop app with the text typed in, then press Enter."""
    from urllib.parse import quote
    import pyautogui
    os.startfile(f"whatsapp://send?phone={number.lstrip('+')}&text={quote(message)}")
    time.sleep(4)                                  # give WhatsApp time to open the chat
    try:                                           # make sure WhatsApp is the active window
        import pygetwindow
        wins = [w for w in pygetwindow.getWindowsWithTitle("WhatsApp") if w.title.strip()]
        if wins:
            wins[0].activate()
            time.sleep(0.5)
    except Exception:
        pass
    pyautogui.press("enter")


def _normalise_phone(num: str) -> str:
    n = re.sub(r"[^\d+]", "", num)
    if n.startswith("00"):
        n = "+" + n[2:]
    elif n.startswith("0"):
        n = DEFAULT_COUNTRY_CODE + n[1:]
    elif not n.startswith("+"):
        n = "+" + n
    return n


def _lookup_number(name: str):
    """Find a phone number: contacts.json first, then your Google contacts. Returns (name, number)."""
    try:
        contacts = _load_contacts()
        key = _find_contact(name, contacts)
        if key and contacts[key] not in EXAMPLE_NUMBERS:
            return key, contacts[key]
    except FileNotFoundError:
        pass
    found = _google_contact(name, "phone")
    if found:
        return found[0], _normalise_phone(found[1])
    return None, None


def _type_in_whatsapp_chat(name: str, message: str):
    """Open the WhatsApp desktop app, search the contact by name, open the chat and type the message."""
    import pyautogui
    import pyperclip
    os.startfile("whatsapp:")
    time.sleep(3)
    try:
        import pygetwindow
        wins = [w for w in pygetwindow.getWindowsWithTitle("WhatsApp") if w.title.strip()]
        if wins:
            wins[0].activate()
            time.sleep(0.5)
    except Exception:
        pass
    pyautogui.hotkey("ctrl", "f")                  # search chats
    time.sleep(0.6)
    pyautogui.hotkey("ctrl", "a")
    pyperclip.copy(name)
    pyautogui.hotkey("ctrl", "v")
    time.sleep(1.5)                                # wait for search results
    pyautogui.press("down")
    pyautogui.press("enter")                       # open the top result
    time.sleep(1.0)
    pyperclip.copy(message)
    pyautogui.hotkey("ctrl", "v")                  # paste the message (works with any language/emoji)
    if AUTO_SEND_BY_NAME:
        pyautogui.press("enter")


def send_whatsapp(contact: str, message: str) -> str:
    """Send a WhatsApp message to someone by name (asks the user to confirm first). Finds the number in
    contacts.json or the user's Google contacts, or searches the name in the WhatsApp app.

    Args:
      contact: Person's name, e.g. mum or Joshy
      message: The message text to send
    """
    name, number = _lookup_number(contact)
    desktop = _whatsapp_desktop_installed()
    if not number and not (FIND_IN_WHATSAPP_BY_NAME and desktop):
        return (f"I couldn't find a number for {contact} in contacts.json or your Google contacts. "
                f"Please add them to contacts.json.")
    who = name or contact

    speak(f"Should I send {message} to {who}?")
    answer = listen(timeout=6)
    if not re.search(r"\b(yes|yeah|yep|yup|send|sure|ok|okay|go ahead|do it)\b", answer):
        return "Okay, I didn't send it."

    try:
        if number and (WHATSAPP_MODE == "desktop" or (WHATSAPP_MODE == "auto" and desktop)):
            _send_with_desktop_app(number, message)
        elif number:
            import pywhatkit                       # uses WhatsApp Web in your browser
            pywhatkit.sendwhatmsg_instantly(number, message, wait_time=15, tab_close=True)
        else:
            _type_in_whatsapp_chat(who, message)
            if not AUTO_SEND_BY_NAME:
                return (f"I've opened {who}'s chat in WhatsApp and typed the message. "
                        f"Check it's the right person, then press Enter to send.")
    except Exception as e:
        return f"I couldn't send it: {e}"
    return f"Message sent to {who}."


def _known_person(name: str) -> bool:
    try:
        if _find_contact(name, _load_contacts()):
            return True
    except Exception:
        pass
    return bool(_google_contact(name, "phone"))


def _quick_whatsapp(c: str):
    """Spot 'message mum saying ...' style commands and send them without the AI."""
    c = re.sub(r"^(open whatsapp and|go to whatsapp and|(?:in|on|using|via) whatsapp,?)\s+", "", c)
    c = re.sub(r"\s+(on|in|via|using) whatsapp$", "", c)
    patterns = [
        r"^(?:send|write)\s+(?:a\s+)?(?:whatsapp\s+)?(?:message|msg|text)\s+(?:to\s+)?(?P<who>.+?)\s+(?:saying|that says|that|says|telling them|telling him|telling her)\s+(?P<msg>.+)$",
        r"^(?:whatsapp|message|text)\s+(?P<who>.+?)\s+(?:saying|that says|that)\s+(?P<msg>.+)$",
        r"^send\s+(?P<msg>.+?)\s+to\s+(?P<who>[a-z]+(?:\s[a-z]+)?)$",
        r"^tell\s+(?P<who>.+?)\s+(?:that\s+)?(?P<msg>.+)$",
    ]
    # "message joshy how are you" (no 'saying') -> works when the first word(s) are a saved contact
    m = re.match(r"^(?:send\s+)?(?:a\s+)?(?:whatsapp\s+)?(?:message|msg|text|whatsapp)\s+(?:to\s+)?(?P<rest>.+)$", c)
    if m and not re.search(r"\s(saying|that says|that|says)\s", " " + m.group("rest") + " "):
        words = m.group("rest").split()
        try:
            contacts = _load_contacts()
        except Exception:
            contacts = {}
        # exact names first (3, 2, then 1 word), then close spellings of a 1-word name
        for n, fuzzy in ((3, False), (2, False), (1, False), (1, True), (2, True)):
            if len(words) > n and _find_contact(" ".join(words[:n]), contacts, fuzzy):
                return send_whatsapp(" ".join(words[:n]), " ".join(words[n:]))
        # not in contacts.json -> try Google contacts (2-word, then 1-word name), then WhatsApp search
        for n in (2, 1):
            found = len(words) > n and _google_contact(" ".join(words[:n]), "phone")
            # a 2-word name only counts if both words are really in the contact's name
            if found and all(w in found[0].lower() for w in words[:n]):
                return send_whatsapp(" ".join(words[:n]), " ".join(words[n:]))
        if len(words) > 1:
            return send_whatsapp(words[0], " ".join(words[1:]))
    for i, pat in enumerate(patterns):
        m = re.match(pat, c)
        if not m:
            continue
        who, msg = m.group("who"), m.group("msg").strip()
        if who in ("me", "us", "hanna", "myself") or not msg:
            return None
        if i >= 2 and not _known_person(who):      # loose patterns: only for people we can find
            return None
        return send_whatsapp(who, msg)
    return None


GOOGLE_SCOPES = [
    "https://www.googleapis.com/auth/calendar.readonly",
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/gmail.send",
    "https://www.googleapis.com/auth/contacts.readonly",
    "https://www.googleapis.com/auth/contacts.other.readonly",
]


def _google(service: str, version: str):
    """Log in to Google once (opens the browser), then reuse token.json."""
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow
    from googleapiclient.discovery import build

    scopes = GOOGLE_SCOPES
    creds = None
    if os.path.exists(GOOGLE_TOKEN):
        creds = Credentials.from_authorized_user_file(GOOGLE_TOKEN, scopes)
        if not set(scopes).issubset(set(creds.scopes or [])):
            creds = None                           # new permissions added -> log in again once
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not os.path.exists(GOOGLE_CREDENTIALS):
                raise RuntimeError("credentials.json is missing")
            flow = InstalledAppFlow.from_client_secrets_file(GOOGLE_CREDENTIALS, scopes)
            creds = flow.run_local_server(port=0)
        with open(GOOGLE_TOKEN, "w") as f:
            f.write(creds.to_json())
    return build(service, version, credentials=creds)


_contact_cache = {}
_people_warmed = False


def _google_contact(name: str, want: str):
    """Look a person up in your Google contacts. want = 'phone' or 'email'.
    Returns (display name, phone/email) or None. Quietly returns None if Google isn't set up."""
    global _people_warmed
    key = (re.sub(r"^(my|to)\s+", "", name.lower().strip()), want)
    if key in _contact_cache:
        return _contact_cache[key]
    result = None
    if os.path.exists(GOOGLE_CREDENTIALS) or os.path.exists(GOOGLE_TOKEN):
        try:
            svc = _google("people", "v1")
            if not _people_warmed:                 # Google asks for one empty search first
                svc.people().searchContacts(query="", readMask="names").execute()
                _people_warmed = True
            res = svc.people().searchContacts(query=key[0], pageSize=5,
                                              readMask="names,phoneNumbers,emailAddresses").execute()
            people = [r["person"] for r in res.get("results", [])]
            if want == "email":                    # also people you've emailed but never saved
                other = svc.otherContacts().search(query=key[0], pageSize=5,
                                                   readMask="names,emailAddresses").execute()
                people += [r["person"] for r in other.get("results", [])]
            field = "phoneNumbers" if want == "phone" else "emailAddresses"
            for p in people:
                if p.get(field):
                    display = (p.get("names") or [{}])[0].get("displayName", name)
                    result = (display, p[field][0]["value"])
                    break
        except Exception as e:
            print("  (Google contacts lookup failed:", e, ")")
    _contact_cache[key] = result
    return result


def _spoken_email(text: str) -> str:
    """'joshy at gmail dot com' -> 'joshy@gmail.com'"""
    t = text.lower().strip()
    if "@" not in t and " at " in t:
        t = t.replace(" at ", "@").replace(" dot ", ".").replace(" ", "")
    return t


def send_email(to: str, subject: str, message: str) -> str:
    """Send an email from the user's Gmail (asks the user to confirm first).

    Args:
      to: Person's name (looked up in Google contacts) or an email address
      subject: Short subject line
      message: The email text
    """
    addr = _spoken_email(to)
    who = addr
    if "@" not in addr:
        found = _google_contact(to, "email")
        if not found:
            return f"I couldn't find an email address for {to} in your Google contacts."
        who, addr = found
    speak(f"Should I email {who}, subject {subject}, saying {message}?")
    if not re.search(r"\b(yes|yeah|yep|yup|send|sure|ok|okay|go ahead|do it)\b", listen(timeout=6)):
        return "Okay, I didn't send the email."
    try:
        import base64
        from email.mime.text import MIMEText
        mime = MIMEText(message)
        mime["to"], mime["subject"] = addr, subject
        raw = base64.urlsafe_b64encode(mime.as_bytes()).decode()
        _google("gmail", "v1").users().messages().send(userId="me", body={"raw": raw}).execute()
    except Exception as e:
        return f"I couldn't send the email: {e}"
    return f"Email sent to {who}."


def _quick_email(c: str):
    """'email joshy saying ...' / 'send an email to joshy about the trip saying ...'"""
    m = re.match(r"^(?:send\s+)?(?:an?\s+)?e-?mail\s+(?:to\s+)?(?P<who>.+?)"
                 r"(?:\s+(?:about|with subject|subject)\s+(?P<subj>.+?))?"
                 r"\s+(?:saying|that says|that|says|telling (?:him|her|them))\s+(?P<msg>.+)$", c)
    if not m:
        return None
    msg = m.group("msg").strip()
    subj = (m.group("subj") or " ".join(msg.split()[:6])).strip().capitalize()
    return send_email(m.group("who"), subj, msg[:1].upper() + msg[1:])


def get_calendar_events(day: str = "today") -> str:
    """Read the user's Google Calendar events for today or tomorrow.

    Args:
      day: 'today' or 'tomorrow'
    """
    try:
        svc = _google("calendar", "v3")
    except Exception as e:
        return f"Calendar is not set up yet ({e})."
    start = datetime.datetime.now().astimezone().replace(hour=0, minute=0, second=0, microsecond=0)
    if "tomorrow" in day.lower():
        start += datetime.timedelta(days=1)
    end = start + datetime.timedelta(days=1)
    items = svc.events().list(calendarId="primary", timeMin=start.isoformat(),
                              timeMax=end.isoformat(), singleEvents=True,
                              orderBy="startTime").execute().get("items", [])
    if not items:
        return f"No events {day}."
    out = []
    for e in items[:8]:
        s = e["start"].get("dateTime", e["start"].get("date"))
        when = datetime.datetime.fromisoformat(s).strftime("%H:%M") if "T" in s else "all day"
        out.append(f"{when}: {e.get('summary', 'untitled')}")
    return "; ".join(out)


def check_email() -> str:
    """Check unread Gmail inbox emails and list the latest senders and subjects."""
    try:
        svc = _google("gmail", "v1")
    except Exception as e:
        return f"Email is not set up yet ({e})."
    res = svc.users().messages().list(userId="me", q="is:unread in:inbox", maxResults=5).execute()
    msgs = res.get("messages", [])
    if not msgs:
        return "No unread emails."
    out = []
    for m in msgs:
        d = svc.users().messages().get(userId="me", id=m["id"], format="metadata",
                                       metadataHeaders=["From", "Subject"]).execute()
        h = {x["name"]: x["value"] for x in d["payload"]["headers"]}
        sender = h.get("From", "someone").split("<")[0].strip().strip('"')
        out.append(f"{sender}: {h.get('Subject', 'no subject')}")
    return f"About {res.get('resultSizeEstimate', len(msgs))} unread. Latest: " + "; ".join(out)


def get_system_status() -> str:
    """Get the laptop's CPU usage, RAM usage and battery level."""
    import psutil
    s = f"CPU {psutil.cpu_percent(interval=0.5):.0f}%, RAM {psutil.virtual_memory().percent:.0f}%"
    bat = psutil.sensors_battery()
    if bat:
        s += f", battery {bat.percent:.0f}%{' charging' if bat.power_plugged else ''}"
    return s


def grab_screen(path: str = None) -> str:
    """Take a screenshot of the whole screen, save it as PNG and return the file path."""
    import tempfile
    from PIL import ImageGrab
    path = path or os.path.join(tempfile.gettempdir(), "hanna_screen.png")
    img = ImageGrab.grab(all_screens=False)
    img.thumbnail((1600, 1600))                  # smaller image = faster answer
    img.save(path)
    return path


def ask_about_image(question: str, image_path: str) -> str:
    """Send a picture plus a question to the local vision model and return a short answer."""
    q = (question or "").strip() or "Briefly describe what is in this screenshot."
    if LLM_PROVIDER in CLOUD_CAN_SEE_IMAGES:
        return _openai_image(q, image_path)
    try:
        resp = ollama.chat(
            model=VISION_MODEL, keep_alive=0, options={"num_predict": MAX_REPLY_TOKENS},   # unload right after: frees the GPU
            messages=[{"role": "system", "content": "You look at the user's image or screenshot and answer in 1-3 short "
                                                    "spoken sentences. No markdown, lists or emojis."},
                      {"role": "user", "content": q, "images": [image_path]}])
        reply = (resp.message.content or "").strip()
    except Exception as e:
        if "not found" in str(e).lower():
            return f"I need my vision model first. Please run: ollama pull {VISION_MODEL}"
        return f"I couldn't read the image: {e}"
    # remember it, so follow-up questions make sense
    history.append({"role": "user", "content": f"[Showed Hanna a screenshot] {q}"})
    history.append({"role": "assistant", "content": reply})
    return reply or "I couldn't make out anything in that image."


def look_at_screen(question: str = "") -> str:
    """Take a screenshot of the user's screen and describe it or answer a question about it.

    Args:
      question: What the user wants to know about their screen (optional)
    """
    return ask_about_image(question, grab_screen())


def remember_fact(fact: str) -> str:
    """Save a lasting personal fact about the user to long-term memory. Call this whenever the user
    tells you something about themselves worth remembering (birthday, likes, plans, people, work),
    even if it was spread over several messages. Do not use it for questions or commands.

    Args:
      fact: One complete sentence about the user, e.g. "Alkesh's birthday is on 21 May"
    """
    mem = _mem()
    if not mem:
        return "Memory is switched off."
    try:
        same = mem.search(fact, k=1, kind="fact", min_score=0.93)
        if same:
            _mem_log(f"ALREADY KNOWN -> {same[0]['text']}")
            return "Already remembered."
        mem.remember(fact, kind="fact")
        _mem_log(f"SAVED FACT (by brain) -> {fact}")
        return "Saved to memory."
    except MemoryError:
        return "Memory is full."


EXPERT_LABEL = {"deepseek": "DeepSeek", "kimi": "Kimi", "glm": "GLM", "nemotron": "Nemotron", "gemini": "Gemini",
                "glmcloud": SPECIALIST.split(":")[0].replace("-cloud", "").upper()}
EXPERT_STYLE = ("You are helping a voice assistant. Answer in at most three short spoken sentences "
                "(under 70 words), in plain text with no markdown, lists, LaTeX, code blocks or emojis. "
                "Work the problem out carefully, then state the final answer clearly.")
_expert_clients = {}


def _ask_one_expert(name: str, question: str, system: str = "", max_tokens: int = 1500) -> str:
    from openai import OpenAI                        # pip install openai
    url, key_var, model = EXPERTS[name]
    key = os.getenv(key_var) if key_var else "ollama"   # Ollama cloud needs no key
    if not key:
        raise RuntimeError(f"{key_var} is not set")
    if name not in _expert_clients:
        _expert_clients[name] = OpenAI(base_url=url, api_key=key, timeout=EXPERT_TIMEOUT, max_retries=1)
    args = dict(model=model, temperature=0.3, max_tokens=max_tokens,
                messages=[{"role": "system", "content": system or EXPERT_STYLE}, {"role": "user", "content": question}])
    if "nvidia.com" in url and EXPERT_FAST:
        try:   # thinking off = answers in seconds instead of minutes
            r = _expert_clients[name].chat.completions.create(**args, extra_body=THINKING_OFF)
        except Exception as e:
            if "400" not in str(e) and "422" not in str(e):
                raise
            r = _expert_clients[name].chat.completions.create(**args)   # model refused the switch
    elif "localhost:11434" in url and EXPERT_FAST:
        try:   # gpt-oss: think briefly = faster answer
            r = _expert_clients[name].chat.completions.create(**args, reasoning_effort="low")
        except Exception as e:
            if "400" not in str(e) and "422" not in str(e):
                raise
            r = _expert_clients[name].chat.completions.create(**args)
    else:
        r = _expert_clients[name].chat.completions.create(**args)
    answer = (r.choices[0].message.content or "").strip()
    answer = re.sub(r"<think>.*?</think>", "", answer, flags=re.S).strip()   # reasoning models
    if not answer:
        raise RuntimeError("empty answer")
    return answer


def ask_expert(question: str, topic: str = "general", expert: str = "", label: bool = True) -> str:
    """Ask a much bigger online AI (DeepSeek, Kimi, GLM or Gemini) a hard question, then give its answer to
    the user in your own words. Use for difficult maths, logic puzzles, coding, detailed explanations,
    or facts you are not sure about. Do NOT use for simple chat, or for anything another tool does
    (time, weather, web search, apps, messages, memory).

    Args:
      question: The full question, complete on its own, without private details about the user
      topic: 'maths', 'logic', 'coding', 'research' or 'general'
      expert: Optional: 'deepseek', 'kimi', 'glm', 'nemotron' or 'gemini' if the user asked for one by name
    """
    expert = (expert or "").lower().replace(" ", "")
    order = EXPERT_FOR.get((topic or "general").lower(), EXPERT_FOR["general"])
    if expert in EXPERTS:
        order = [expert] + [e for e in order if e != expert]
    for name in order:
        t0 = time.time()
        try:
            answer = _ask_one_expert(name, question)
            print(f"  [expert] {name} answered in {time.time() - t0:.1f}s")
            return f"{EXPERT_LABEL.get(name, name.title())} says: {answer}" if label else answer
        except Exception as e:
            print(f"  [expert] {name} failed: {str(e)[:120]}")
    if not label:
        return ""
    return "None of the online AIs could be reached. Check the API keys and the internet connection."


EXPERT_NAMES = {"deepseek": "deepseek", "deep seek": "deepseek", "deep sea": "deepseek",
                "kimi": "kimi", "kimmy": "kimi", "kimmie": "kimi", "kimy": "kimi",
                "gemini": "gemini", "jemini": "gemini", "gemina": "gemini",
                "glm": "glm", "g l m": "glm", "gee el em": "glm",
                "cloud": "glmcloud", "the cloud": "glmcloud", "cloud brain": "glmcloud",
                "nemotron": "nemotron", "nemo tron": "nemotron", "nvidia": "nemotron"}


def _quick_expert(cmd: str):
    """'ask deepseek what is ...' / 'ask gemini about ...' -> straight to that AI."""
    c = cmd.lower().strip(" ?.!")
    names = "|".join(sorted(map(re.escape, EXPERT_NAMES), key=len, reverse=True))
    m = re.match(rf"^(?:please\s+)?(?:ask|use|check with)\s+({names})\s+(?:about\s+|to\s+|if\s+|whether\s+)?(.+)$", c)
    if not m:
        return None
    reply = ask_expert(m.group(2), expert=EXPERT_NAMES[m.group(1)])
    return _spoken(reply)


# =============================== CODE WRITER ===============================
# Code is never read aloud: it is written to a file in "Hanna code" and opened in an editor.
CODE_DIR = os.path.join(HERE, "Hanna code")
CODE_STYLE = ("You are an expert programmer. Reply with ONE complete, working, well-commented program in a "
              "single fenced code block, followed by one short plain sentence saying how to run it. "
              "Keep it simple and beginner friendly. Include a small example in the main part.")
CODE_EXT = {"python": ".py", "javascript": ".js", "java": ".java", "c++": ".cpp", "cpp": ".cpp", "c#": ".cs",
            "html": ".html", "css": ".css", "sql": ".sql", "bash": ".sh", "powershell": ".ps1", "r": ".R", "c": ".c"}
_CODE_STOP = set("a an the write create make generate build give me please python program code script simple "
                 "small basic function app of for to that which in using with and some hanna can you could "
                 "javascript java html sql".split())


def _code_language(text: str) -> str:
    t = text.lower()
    for lang in ("javascript", "powershell", "python", "c++", "c#", "java", "html", "css", "sql", "bash"):
        if lang in t:
            return lang
    return "python"


def _save_code(reply: str, task: str, language: str = "") -> str:
    """Pull the code block out of a reply, save it, open it in an editor. Returns a short spoken summary."""
    blocks = re.findall(r"```([\w+#-]*)\s*\n(.*?)```", reply, flags=re.S)
    if not blocks:
        return ""
    tag, code = max(blocks, key=lambda b: len(b[1]))
    language = (language or tag or _code_language(task)).lower()
    words = [w for w in re.findall(r"[a-z0-9]+", task.lower()) if w not in _CODE_STOP][:3]
    base = "_".join(words) or "program"
    os.makedirs(CODE_DIR, exist_ok=True)
    path, n = os.path.join(CODE_DIR, base + CODE_EXT.get(language, ".txt")), 2
    while os.path.exists(path):
        root, ext = os.path.splitext(path)
        path, n = f"{re.sub(r'_[0-9]+$', '', root)}_{n}{ext}", n + 1
    with open(path, "w", encoding="utf-8") as f:
        f.write(code.rstrip() + "\n")
    LAST_CODE.append((language, code.rstrip(), path))
    print(f"  [code] saved {path}")
    try:   # VS Code if installed, otherwise Notepad (never runs the file)
        editor = shutil.which("code") or "notepad"
        subprocess.Popen([editor, path], shell=(editor != "notepad"))
    except Exception as e:
        print("  [code] could not open editor:", e)
    return (f"I have written the program and saved it as {os.path.basename(path)} in your Hanna code folder. "
            f"It is open on your screen now.")


def write_code(task: str, language: str = "python") -> str:
    """Write a computer program or script for the user. It is saved to a file and opened on screen
    (never read aloud). Use whenever the user asks to write, create or make code, a program, a script
    or a function.

    Args:
      task: What the program should do, complete on its own, e.g. 'add and multiply two matrices'
      language: Programming language, default 'python'
    """
    question = f"Write a {language} program for this task: {task}."
    for name in EXPERT_FOR["coding"]:
        t0 = time.time()
        try:
            reply = _ask_one_expert(name, question, system=CODE_STYLE, max_tokens=3000)
            print(f"  [expert] {name} wrote the code in {time.time() - t0:.1f}s")
            saved = _save_code(reply, task, language)
            if saved:
                return saved
        except Exception as e:
            print(f"  [expert] {name} failed: {str(e)[:120]}")
    try:   # every online AI failed -> let Qwen3 on the laptop write it
        r = ollama.chat(model=OLLAMA_MODEL, keep_alive="1h", options={"num_predict": 1500},
                        messages=[{"role": "system", "content": CODE_STYLE}, {"role": "user", "content": question}])
        saved = _save_code(r.message.content or "", task, language)
        if saved:
            return saved
    except Exception as e:
        print("  [code] local brain failed:", e)
    return "I am sorry, I could not write that program just now."


def _quick_code(cmd: str):
    """'write a python program of matrices' -> code file, opened on screen."""
    c = cmd.lower().strip(" ?.!")
    if not re.search(r"\b(write|create|make|generate|build|code|give me)\b", c):
        return None
    if not re.search(r"\b(program|programme|code|script|function|class)\b", c):
        return None
    if re.search(r"\b(explain|what is|what does|why|fix|debug|error)\b", c):
        return None                      # questions ABOUT code go to the normal brain / experts
    task = re.sub(r"^.*?\b(program|programme|code|script|function|class)\b\s*(?:of|for|to|that|which|about|on)?\s*",
                  "", c).strip() or c
    return write_code(task, _code_language(c))


# =============================== WEB READING ===============================
# Hanna searches the web, reads the top pages and answers with up-to-date facts (news, prices,
# scores, recent events). Search: DuckDuckGo (free, no key). Answer: cloud brain, else Qwen3.
WEB_RESULTS = 5              # search results to look at
WEB_PAGES = 3                # pages to actually open and read
WEB_CHARS = 2500             # text taken from each page
LAST_SOURCES = []            # [(title, url)] used for the last answer - the dashboard lists them
WEB_STYLE = ("You answer questions for a voice assistant called Hanna using ONLY the web results provided. "
             "Today's date is {today}. Be specific and up to date (names, numbers, dates). Answer in 2-4 short "
             "spoken sentences (under 90 words), plain text, no markdown, lists, links or emojis. Name the main "
             "source once, e.g. 'According to BBC News'. If the results do not answer the question, say so. "
             "Do not end with a question.")
_UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
                     "Chrome/126.0 Safari/537.36", "Accept-Language": "en-GB,en;q=0.9"}


def _web_search(query: str):
    """Return [{'title','url','snippet'}] from DuckDuckGo."""
    try:
        from ddgs import DDGS                     # pip install ddgs   (optional, more reliable)
        with DDGS() as d:
            return [{"title": r.get("title", ""), "url": r.get("href", ""), "snippet": r.get("body", "")}
                    for r in d.text(query, region="uk-en", max_results=WEB_RESULTS)]
    except ImportError:
        pass
    except Exception as e:
        print("  [web] ddgs failed, trying the plain page:", str(e)[:80])
    import html as htmlmod
    import requests
    from urllib.parse import parse_qs, unquote, urlparse
    page = requests.post("https://html.duckduckgo.com/html/", data={"q": query, "kl": "uk-en"},
                         headers=_UA, timeout=8).text
    results = []
    for m in re.finditer(r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>.*?class="result__snippet"[^>]*>(.*?)</a>',
                         page, flags=re.S):
        url = htmlmod.unescape(m.group(1))
        if "uddg=" in url:                        # DuckDuckGo redirect link -> real address
            url = unquote(parse_qs(urlparse(url).query).get("uddg", [url])[0])
        clean = lambda t: htmlmod.unescape(re.sub(r"<[^>]+>", "", t)).strip()
        if url.startswith("http") and "duckduckgo.com/y.js" not in url:
            results.append({"title": clean(m.group(2)), "url": url, "snippet": clean(m.group(3))})
        if len(results) >= WEB_RESULTS:
            break
    return results


def _page_text(url: str) -> str:
    """Download a page and keep its readable text (paragraphs)."""
    import html as htmlmod
    import requests
    r = requests.get(url, headers=_UA, timeout=7)
    if "text/html" not in r.headers.get("Content-Type", "text/html"):
        return ""
    page = re.sub(r"(?is)<(script|style|noscript|svg|nav|footer|header|form|aside)\b.*?</\1>", " ", r.text)
    paras = [htmlmod.unescape(re.sub(r"<[^>]+>", " ", p)) for p in re.findall(r"(?is)<p\b[^>]*>(.*?)</p>", page)]
    paras = [re.sub(r"\s+", " ", p).strip() for p in paras]
    text = " ".join(p for p in paras if len(p) > 40)
    if len(text) < 300:                          # page without <p> paragraphs -> take all text
        text = re.sub(r"\s+", " ", htmlmod.unescape(re.sub(r"<[^>]+>", " ", page)))
    return text[:WEB_CHARS]


def read_web(question: str) -> str:
    """Search the internet, read the top pages and answer with up-to-date information. Use for news,
    current events, prices, sports scores, recent releases, opening hours, or any fact that may have
    changed recently. Do NOT use it just to open Google in the browser (that is search_web).

    Args:
      question: The full question to look up, e.g. 'latest UK interest rate'
    """
    from concurrent.futures import ThreadPoolExecutor
    LAST_SOURCES.clear()
    t0 = time.time()
    try:
        results = _web_search(question)
    except Exception as e:
        return f"I couldn't search the web just now: {e}"
    if not results:
        return "I searched the web but found nothing useful."
    with ThreadPoolExecutor(WEB_PAGES) as pool:
        texts = list(pool.map(lambda r: _safe(_page_text, r["url"]), results[:WEB_PAGES]))
    blocks = []
    for i, r in enumerate(results):
        body = texts[i] if i < len(texts) and texts[i] else r["snippet"]
        blocks.append(f"[{i + 1}] {r['title']} ({urlparse_host(r['url'])})\n{body}")
        LAST_SOURCES.append((r["title"] or urlparse_host(r["url"]), r["url"]))
    print(f"  [web] read {len(results)} results in {time.time() - t0:.1f}s")
    prompt = f"Question: {question}\n\nWeb results:\n\n" + "\n\n".join(blocks)
    system = WEB_STYLE.format(today=get_date())
    for name in EXPERT_FOR["research"]:
        t1 = time.time()
        try:
            answer = _ask_one_expert(name, prompt, system=system, max_tokens=900)
            print(f"  [expert] {name} answered from the web in {time.time() - t1:.1f}s")
            return answer
        except Exception as e:
            print(f"  [expert] {name} failed: {str(e)[:120]}")
    try:                                         # cloud unreachable -> Qwen3 summarises the pages
        r = ollama.chat(model=OLLAMA_MODEL, keep_alive="1h", options={"num_predict": 250},
                        messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt[:9000]}])
        return (r.message.content or "").strip() or "I couldn't summarise what I found."
    except Exception as e:
        return f"I found some pages but couldn't summarise them: {e}"


def _safe(fn, *args):
    try:
        return fn(*args)
    except Exception:
        return ""


def urlparse_host(url: str) -> str:
    from urllib.parse import urlparse
    return urlparse(url).netloc.replace("www.", "")


_WEB_WORDS = (r"\b(news|headlines?|latest|current|currently|right now|today's|tonight|this week|this month|"
              r"this year|recent|recently|newest|price of|prices?|cost of|stock|shares|exchange rate|score|"
              r"scores|who won|winner|results?|fixtures?|election|released?|release date|launch(?:ed)?|"
              r"trending|live|update|announced|opening hours|open now|20[2-3][0-9])\b")


def _quick_web(cmd: str):
    """'search X' / 'look up X' / news, prices, scores, recent events -> read the web and answer."""
    c = cmd.lower().strip(" ?.!")
    m = re.match(r"^(?:please\s+)?(?:search|search for|search the web for|search online for|look up|"
                 r"look online for|find out|check online)\s+(.+)$", c)
    if m:
        q = m.group(1)
    elif re.search(_WEB_WORDS, c) and len(c.split()) >= 3:
        if re.search(r"\b(weather|forecast|temperature|time|my|email|e-mail|calendar|whatsapp|youtube|song|music|"
                     r"remind|timer|alarm|screen|code|program|script)\b", c):
            return None                          # other tools handle these
        q = c
    else:
        return None
    print("  [web] reading the web")
    answer = read_web(q)
    return _spoken(answer)


# =============================== KNOWLEDGE ROUTER ===============================
# Qwen3 (4B) is small: great for chat and tools, weak on facts. General-knowledge questions go
# straight to the cloud brain. Only the question is sent - never memories or personal details.
KNOWLEDGE_TO_CLOUD = True
KNOWLEDGE_STYLE = ("You answer general-knowledge questions for a voice assistant called Hanna. Be accurate and "
                   "specific. Answer in 2-4 short spoken sentences (under 90 words), plain text, no markdown, "
                   "lists or emojis. Do not end with a question or an offer of more help. If you are not sure, say so.")
_NOT_KNOWLEDGE = (r"\b(time|date|today|tomorrow|weather|rain|temperature|open|play|youtube|whatsapp|email|e-mail|mail|"
                  r"calendar|remind|reminder|remember|forget|screen|search|google|volume|send|timer|alarm|"
                  r"news|latest|price|score|stock|code|program|script)\b")
_SMALL_TALK = (r"^(how are you|how's it going|how are things|who are you|what are you|what's your name|"
               r"what is your name|what can you do|how do you work|are you there|what's up|whats up)\b")


def _quick_knowledge(cmd: str):
    """'what is ...' / 'who was ...' / 'explain ...' / 'tell me about ...' -> cloud brain."""
    if not KNOWLEDGE_TO_CLOUD:
        return None
    c = cmd.lower().strip(" ?.!")
    if len(c.split()) < 2 or re.search(_SMALL_TALK, c):
        return None
    if not re.match(r"^(what|what's|whats|who|who's|whos|where|when|why|how|which|whose|explain|describe|define|"
                    r"tell me|can you tell me|could you tell me|do you know|give me (?:some )?(?:info|information|facts)|"
                    r"what's the difference|is it true)\b", c):
        return None
    plain = re.sub(r"^(?:(?:can|could|would) you |please )?(?:tell me|explain to me|give me|do you know)\b", "", c)
    if re.search(r"\b(my|me|i|i'm|im|mine|our|us|we|you|your)\b", plain):   # about Alkesh or Hanna -> local brain
        return None
    if re.search(_NOT_KNOWLEDGE, c):
        return None
    print("  [knowledge] asking the cloud brain")
    for name in EXPERT_FOR["research"]:
        t0 = time.time()
        try:
            answer = _ask_one_expert(name, cmd, system=KNOWLEDGE_STYLE, max_tokens=900)
            print(f"  [expert] {name} answered in {time.time() - t0:.1f}s")
            return _spoken(answer)
        except Exception as e:
            print(f"  [expert] {name} failed: {str(e)[:120]}")
    return None                                  # every cloud AI failed -> Qwen3 answers as usual


TOOLS = [get_time, get_date, search_web, search_youtube, play_youtube, open_website, open_app, send_whatsapp, send_email,
         get_calendar_events, check_email, get_system_status, look_at_screen, remember_fact, get_weather,
         ask_expert, write_code, read_web]
TOOL_MAP = {f.__name__: f for f in TOOLS}


# =============================== MEMORY ===============================
_memory = None
_memory_failed = False


def _mem():
    """Open Hanna's long-term memory once (C:\\Users\\<you>\\HannaMemory\\memory.db)."""
    global _memory, _memory_failed
    if _memory is None and MEMORY_ON and not _memory_failed:
        try:
            from hanna_long_memory import HannaLongMemory
            _memory = HannaLongMemory()
        except Exception as e:
            _memory_failed = True
            print("(Memory is off - couldn't open it):", e)
    return _memory


def _mem_log(msg: str):
    if MEMORY_DEBUG:
        print(f"  [memory] {msg}")


def _memory_explicit(command: str):
    """'remember that my exam is on Friday' -> save it and return a reply (no AI needed)."""
    mem = _mem()
    if not mem:
        return None
    from hanna_brain import HannaBrain
    fact = HannaBrain._extract_fact(command)
    if not fact:
        return None
    try:
        mem.remember(fact, kind="fact")
        _mem_log(f"SAVED FACT -> {fact}")
        return "Understood. I will remember that."
    except MemoryError:
        return "My memory is full, so I could not save that."


def _memory_before(command: str) -> str:
    """Save personal statements automatically and return context (date, time, related memories)
    to attach to this one message. The system prompt stays the same every turn so Ollama can
    reuse its cache - changing it makes every reply much slower."""
    lines = [f"Today is {get_date()}, local time {datetime.datetime.now():%H:%M}."]
    mem = _mem()
    if mem:
        from hanna_brain import HannaBrain
        try:
            fact = HannaBrain._auto_fact(command)
            if fact and not mem.search(fact, k=1, kind="fact", min_score=0.93):
                mem.remember(fact, kind="fact")
                _mem_log(f"SAVED FACT (automatic) -> {fact}")
            facts = mem.search(command, k=4, kind="fact", min_score=MEMORY_MIN_SCORE)
            chats = mem.search(command, k=2, kind="conversation", min_score=max(MEMORY_MIN_SCORE, 0.65))
            for h in facts + chats:
                _mem_log(f"FOUND {h['kind']} ({h['score']}) -> {h['text'][:70]!r}")
            if not facts and not chats:
                _mem_log("FOUND nothing relevant")
            if facts:
                lines.append(f"Known facts about {USER_NAME} (trust these; a newer fact replaces an older one):")
                lines += [f"- ({h['created'][:10]}) {h['text']}" for h in facts]
            if chats:
                lines.append("Earlier conversation snippets (may be outdated or wrong; facts above win):")
                lines += [f"- ({h['created'][:10]}) " + h['text'].replace("\n", " / ") for h in chats]
        except Exception as e:
            print("  (memory lookup failed):", e)
    return "\n\n[Context, not said by the user: " + "\n".join(lines) + "]"


def _memory_after(command: str, reply: str):
    """Store the exchange so Hanna can recall it later."""
    mem = _mem()
    if not mem or not reply or reply.startswith(("I can't reach", "My ", "I've hit")):
        return
    if re.search(r"\b(i don't know|i do not know|i'm not sure|i am not sure|i don't have|i do not have|"
                 r"i can't|i cannot|i'm unable|i am unable)\b", reply.lower()):
        return                                   # don't store non-answers - they confuse recall later
    try:
        mem.remember_conversation(command, reply)
        _mem_log(f"SAVED CONVERSATION (total memories: {mem.stats()['memories']})")
    except Exception as e:
        print("  (memory save failed):", e)


# =============================== BRAIN (Ollama) ===============================
SYSTEM_PROMPT = (
    f"You are {ASSISTANT_NAME}, {USER_NAME}'s personal voice assistant on his Windows laptop "
    f"in the UK. You are formal and precise, with a light touch of warmth, like a trusted personal "
    f"assistant. Your replies are spoken aloud, so answer in 1-3 short natural sentences with no "
    f"markdown, lists, symbols or emojis. Use the tools for time, date, web searches, opening sites, "
    f"WhatsApp, calendar, email, weather, computer status and looking at the screen. Never make up tool results, and never state "
    f"the time, date, news, prices or scores from memory: use get_time for any time question, and "
    f"if you only opened search results, say so instead of guessing the answer. "
    f"For news, current events, prices, scores or anything recent, call read_web - it reads the web and "
    f"answers with up-to-date facts. "
    f"If one request asks for several things (e.g. 'open YouTube and check my email'), call every "
    f"tool needed before replying. 'Open Google and search for X' just means search_web(X). "
    f"You CAN send WhatsApp messages (send_whatsapp) and emails (send_email) - never say you can't. "
    f"Only say you opened or did something if a tool actually did it in this turn. "
    f"Always speak TO {USER_NAME} as 'you' - never talk about him in the third person. "
    f"Only mention remembered facts when they answer the question; never recite them unprompted. "
    f"Do not end replies with offers or questions like 'Would you like to know more?'. "
    f"For general questions or chat, just answer from your own knowledge. "
    f"To write any program, code or script, call write_code (it saves the code to a file). "
    f"For hard maths, logic puzzles, coding questions or detailed facts you are unsure of, call ask_expert "
    f"and then give its answer briefly in your own voice. "
    f"Messages may end with a [Context ...] note holding today's date and things you remember about "
    f"{USER_NAME}; use it when relevant. When {USER_NAME} tells you a personal fact worth keeping "
    f"(even across several messages), call remember_fact with one clear sentence."
)
history = [{"role": "system", "content": SYSTEM_PROMPT}]


def _trim_history(keep: int = 20, hist=None):
    hist = history if hist is None else hist
    while len(hist) > keep + 1:
        del hist[1]
        # never start the history in the middle of a tool exchange
        while len(hist) > 1 and not (isinstance(hist[1], dict) and hist[1].get("role") == "user"):
            del hist[1]


_think_supported = True


def _chat():
    """One call to Ollama, with thinking switched off when the model allows it."""
    global _think_supported
    kwargs = dict(model=OLLAMA_MODEL, messages=history, tools=TOOLS, keep_alive="1h",
                  options={"num_predict": MAX_REPLY_TOKENS})
    if _think_supported:
        try:
            return ollama.chat(think=THINKING, **kwargs)
        except Exception as e:
            if "think" not in str(e).lower():
                raise
            _think_supported = False             # this model has no thinking switch
    return ollama.chat(**kwargs)


# What the dashboard shows: the full reply (with code), not just the short spoken version.
LAST_RAW = None
LAST_CODE = []               # [(language, code, file path)] written during the last request


# ---------- files and pictures added in the dashboard (the + button) ----------
IMAGE_TYPES = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif")
FILE_CHARS = 6000            # how much of each document Hanna reads (her brain is small)


def read_document(path: str) -> str:
    """Return the text inside a document: txt, md, csv, code, json, html, PDF or Word (.docx)."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        try:
            from pypdf import PdfReader          # pip install pypdf
            return "\n".join((page.extract_text() or "") for page in PdfReader(path).pages[:30])
        except ImportError:
            return "(Hanna cannot read PDFs yet - run: pip install pypdf)"
    if ext == ".docx":                           # a .docx is a zip; the text lives in word/document.xml
        import zipfile
        with zipfile.ZipFile(path) as z:
            xml = z.read("word/document.xml").decode("utf-8", "ignore")
        xml = re.sub(r"</w:p>", "\n", xml)
        return re.sub(r"<[^>]+>", "", xml)
    with open(path, encoding="utf-8", errors="ignore") as f:
        return f.read()


def _attachments_note(command: str, files) -> str:
    """Turn attached files into text the brain can use: documents are read, pictures are looked at."""
    notes = []
    for path in files or []:
        name = os.path.basename(path)
        try:
            if path.lower().endswith(IMAGE_TYPES):
                seen = ask_about_image(command or "Describe this picture in detail.", path)
                notes.append(f"[Attached picture '{name}'. What Hanna sees in it: {seen}]")
            else:
                text = read_document(path).strip()
                cut = " (cut short)" if len(text) > FILE_CHARS else ""
                notes.append(f"[Attached file '{name}'{cut}:\n{text[:FILE_CHARS]}\n]")
            print(f"  [file] read {name}")
        except Exception as e:
            notes.append(f"[Attached file '{name}' could not be read: {e}]")
    return "\n\n" + "\n\n".join(notes) if notes else ""


def handle(command: str, files=None) -> str:
    global LAST_RAW
    LAST_RAW = None
    LAST_CODE.clear()
    LAST_SOURCES.clear()
    if not command and not files:
        return "Yes? I'm listening."
    if files:                                    # a question about attached files -> straight to the brain
        command = command or "Please look at what I attached."
        context = _attachments_note(command, files) + _memory_before(command)
    else:
        saved = _memory_explicit(command)        # "remember that ..."
        if saved:
            return saved
        quick = (_quick_code(command) or _quick_expert(command) or _quick_answer(command)
                 or _quick_weather(command) or _quick_action(command) or _quick_web(command)
                 or _quick_knowledge(command))
        if quick:
            print(f"  [instant] {quick}")
            return quick
        context = _memory_before(command)        # auto-save facts + recall related memories
    if LLM_PROVIDER in CLOUD:
        reply = _handle_openai(command, context)
    else:
        reply = _handle_ollama(command, context)
    LAST_RAW = reply
    if "```" in reply:                           # code must not be read aloud - save it instead
        reply = _save_code(reply, command) or reply
    reply = _spoken(reply)
    _memory_after(command, reply)                # remember this conversation
    return reply


def _spoken(text: str) -> str:
    """Remove emojis and markdown symbols - they sound wrong (or slow the voice down)."""
    text = re.sub(r"[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]", "", text)
    text = re.sub(r"[*_#`]+", "", text)
    text = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"\1 over \2", text)   # maths written as LaTeX
    for latex, words in ((r"\times", " times "), (r"\div", " divided by "), (r"\cdot", " times "),
                         (r"\sqrt", "the square root of "), (r"\pi", "pi"), (r"\approx", " about "),
                         (r"\leq", " at most "), (r"\geq", " at least "), ("^2", " squared"), ("^3", " cubed")):
        text = text.replace(latex, words)
    text = re.sub(r"\\[\(\)\[\]]|\$|[{}]", "", text)          # leftover \( \) \[ \] $ and braces
    return re.sub(r"\s{2,}", " ", text).strip()


def _handle_ollama(command: str, context: str = "") -> str:
    entry = {"role": "user", "content": command + context}
    history.append(entry)
    reply = ""
    try:
        for _ in range(4):                       # allow a few tool rounds
            t0 = time.time()
            resp = _chat()
            if SHOW_TIMING:
                print(f"  [brain {time.time() - t0:.1f}s]")
            msg = resp.message
            history.append(msg)
            if not msg.tool_calls:
                reply = (msg.content or "").strip()
                break
            for call in msg.tool_calls:
                name = call.function.name
                fn = TOOL_MAP.get(name)
                try:
                    result = fn(**(call.function.arguments or {})) if fn else f"Unknown tool {name}"
                except Exception as e:
                    result = f"Error: {e}"
                print(f"  [tool] {name} -> {result}")
                history.append({"role": "tool", "content": str(result), "tool_name": name})
    except Exception as e:
        print("Ollama error:", e)
        entry["content"] = command
        return "I can't reach my brain right now. Please check that Ollama is running."
    entry["content"] = command                   # keep history small: drop the context afterwards
    _trim_history()
    return reply or "Done."


# =============================== BRAIN (OpenAI / ChatGPT) ===============================
_openai_client = None
oa_history = [{"role": "system", "content": SYSTEM_PROMPT}]


def _openai():
    """One client for OpenAI, Gemini and Groq - they all speak the same 'OpenAI' language."""
    global _openai_client
    if _openai_client is None:
        from openai import OpenAI                # pip install openai
        url, key_var, _ = CLOUD[LLM_PROVIDER]
        key = os.getenv(key_var)
        if not key:
            raise RuntimeError(f"api_key missing: set {key_var}")
        _openai_client = OpenAI(api_key=key, base_url=url)
    return _openai_client


_extras_ok = True


def _cloud_create(**kw):
    """Call the cloud model with short, low-effort answers; drop extras the provider rejects."""
    global _extras_ok
    model = CLOUD[LLM_PROVIDER][2]
    if LLM_PROVIDER == "openai":
        kw["max_completion_tokens"] = MAX_REPLY_TOKENS
    else:                                        # gemini / groq models "think" first, so allow more
        kw["max_tokens"] = MAX_REPLY_TOKENS * 5
    if _extras_ok and LLM_PROVIDER in ("gemini", "groq"):
        try:
            return _openai().chat.completions.create(model=model, reasoning_effort="low", **kw)
        except Exception as e:
            if "reasoning" not in str(e).lower() and "400" not in str(e):
                raise
            _extras_ok = False
    return _openai().chat.completions.create(model=model, **kw)


def _openai_tools():
    """Describe Hanna's tools in the format the OpenAI API expects."""
    from ollama._utils import convert_function_to_tool
    return [convert_function_to_tool(f).model_dump(exclude_none=True) for f in TOOLS]


def _openai_error(e) -> str:
    print("OpenAI error:", e)
    msg = str(e).lower()
    key_var = CLOUD[LLM_PROVIDER][1]
    if "api_key" in msg or "401" in msg or "403" in msg:
        return f"My {LLM_PROVIDER} key is missing or wrong. Please check {key_var}."
    if "quota" in msg or "429" in msg or "rate" in msg:
        return f"I've hit the {LLM_PROVIDER} usage limit. Please try again in a minute."
    return f"I can't reach {LLM_PROVIDER} right now. Please check the internet."


def _handle_openai(command: str, context: str = "") -> str:
    start = len(oa_history)
    entry = {"role": "user", "content": command + context}
    oa_history.append(entry)
    reply = ""
    try:
        tools = _openai_tools()
        for _ in range(4):
            t0 = time.time()
            r = _cloud_create(messages=oa_history, tools=tools)
            if SHOW_TIMING:
                print(f"  [{LLM_PROVIDER} {time.time() - t0:.1f}s]")
            msg = r.choices[0].message
            entry = {"role": "assistant", "content": msg.content or ""}
            if msg.tool_calls:
                entry["tool_calls"] = [{"id": c.id, "type": "function",
                                        "function": {"name": c.function.name, "arguments": c.function.arguments}}
                                       for c in msg.tool_calls]
            oa_history.append(entry)
            if not msg.tool_calls:
                reply = (msg.content or "").strip()
                break
            for c in msg.tool_calls:
                fn = TOOL_MAP.get(c.function.name)
                try:
                    args = json.loads(c.function.arguments or "{}")
                    result = fn(**args) if fn else f"Unknown tool {c.function.name}"
                except Exception as e:
                    result = f"Error: {e}"
                print(f"  [tool] {c.function.name} -> {result}")
                oa_history.append({"role": "tool", "tool_call_id": c.id, "content": str(result)})
    except Exception as e:
        del oa_history[start:]                   # forget the failed exchange
        return _openai_error(e)
    entry["content"] = command                   # drop the context afterwards
    _trim_history(hist=oa_history)
    return reply or "Done."


def _openai_image(question: str, image_path: str) -> str:
    import base64
    with open(image_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    try:
        r = _cloud_create(
            messages=[{"role": "system", "content": "You look at the user's image or screenshot and answer in 1-3 short "
                                                    "spoken sentences. No markdown, lists or emojis."},
                      {"role": "user", "content": [
                          {"type": "text", "text": question},
                          {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}]}])
        reply = (r.choices[0].message.content or "").strip()
    except Exception as e:
        return _openai_error(e)
    oa_history.append({"role": "user", "content": f"[Showed Hanna a screenshot] {question}"})
    oa_history.append({"role": "assistant", "content": reply})
    return reply or "I couldn't make out anything in that image."


# =============================== MAIN LOOP ===============================
SLEEP_WORDS = r"\b(goodbye|bye|go to sleep|that's all|that is all)\b"
OFF_WORDS = r"\b(shut down|turn off|exit)\b"


def main():
    print(f"Main brain : {OLLAMA_MODEL}  (on this laptop, private)")
    print(f"Cloud brain: {SPECIALIST}  (hard questions only)  backups: nemotron, deepseek, kimi, gemini")
    speak(f"{ASSISTANT_NAME} is online. Just say my name when you need me.")
    while True:
        cmd = wait_for_wake()
        if not cmd:                                     # only "Hanna" (or TALK) -> greet
            speak(f"{greeting()} {USER_NAME}. How can I help?")
            cmd = listen()
        while cmd:                                      # conversation: no name needed now
            follow = strip_name(cmd)
            if follow:                                  # "hanna ..." said again mid-chat
                cmd = follow
            if re.search(OFF_WORDS, cmd):
                speak(f"Shutting down. {farewell()}")
                return
            if re.search(SLEEP_WORDS, cmd):
                speak(farewell())
                break
            speak(handle(cmd))
            cmd = listen()                              # silence -> back to waiting


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nBye.")
