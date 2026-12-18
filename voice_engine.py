import io
import os
import queue
import subprocess
import sys
import threading
import wave
import numpy as np
from dotenv import load_dotenv
from groq import Groq
from gtts import gTTS

try:
    import sounddevice as sd
except ImportError:
    sd = None

load_dotenv()

_groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"), timeout=15.0)

# --- INSTANT LOCAL MICROPHONE RECORDER ---
SAMPLE_RATE = 16000
_rec_lock = threading.Lock()
_rec_stream = None
_rec_chunks: list[np.ndarray] = []


def is_auto_mic_available() -> bool:
    """Returns True if sounddevice is installed for instant auto-recording."""
    return sd is not None


def is_recording() -> bool:
    with _rec_lock:
        return _rec_stream is not None


def _play_cue_tone(freq: int = 760, duration_ms: int = 90):
    """Plays a subtle audio cue on Windows before opening the mic."""
    if sys.platform == "win32":
        try:
            import winsound
            winsound.Beep(freq, duration_ms)
        except Exception:
            pass


def start_recording() -> bool:
    """Starts non-blocking 16kHz mono recording immediately. Returns True on success."""
    global _rec_stream, _rec_chunks
    if sd is None:
        return False

    cancel_recording()
    _play_cue_tone(760, 85)

    def _callback(indata, frames, time_info, status):
        with _rec_lock:
            if _rec_stream is not None:
                _rec_chunks.append(indata.copy())

    try:
        with _rec_lock:
            _rec_chunks = []
            stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="int16",
                callback=_callback,
            )
            stream.start()
            _rec_stream = stream
        return True
    except Exception as e:
        print(f"[Auto Mic Error] {e}", flush=True)
        cancel_recording()
        return False


def stop_recording(min_seconds: float = 0.35, silence_rms: float = 120.0) -> bytes | None:
    """
    Stops recording and returns WAV bytes.
    Returns None if recording was too short or silent (triggers default scene description).
    """
    global _rec_stream, _rec_chunks
    with _rec_lock:
        stream = _rec_stream
        _rec_stream = None
        chunks = list(_rec_chunks)
        _rec_chunks = []

    if stream is not None:
        try:
            stream.stop()
            stream.close()
        except Exception:
            pass

    if not chunks:
        return None

    audio = np.concatenate(chunks, axis=0)
    duration = len(audio) / float(SAMPLE_RATE)
    if duration < min_seconds:
        return None

    rms = float(np.sqrt(np.mean(audio.astype(np.float32) ** 2)))
    if rms < silence_rms:
        return None

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(audio.tobytes())
    return buf.getvalue()


def cancel_recording():
    """Stops and discards any active microphone recording."""
    global _rec_stream, _rec_chunks
    with _rec_lock:
        stream = _rec_stream
        _rec_stream = None
        _rec_chunks = []

    if stream is not None:
        try:
            stream.stop()
            stream.close()
        except Exception:
            pass


# --- OFFLINE LOCAL TTS WORKER (NON-BLOCKING) ---
_speech_queue: queue.Queue[tuple[str, int]] = queue.Queue(maxsize=1)
_worker_lock = threading.Lock()
_worker_started = False


def is_offline_tts_available() -> bool:
    if sys.platform == "win32":
        return True
    try:
        import pyttsx3  # noqa: F401
        return True
    except ImportError:
        return False


def _speak_windows_powershell(text: str, rate: int = 2):
    clamped_rate = max(-10, min(10, rate))
    env = os.environ.copy()
    env["SIGHTMATE_TTS_TEXT"] = text

    ps_script = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        f"$s.Rate = {clamped_rate}; "
        "$s.Volume = 100; "
        "$s.Speak($env:SIGHTMATE_TTS_TEXT)"
    )

    subprocess.run(
        ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps_script],
        env=env,
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def _speech_worker():
    use_sapi = False
    sapi_voice = None
    com_initialized = False

    if sys.platform == "win32":
        try:
            import pythoncom
            import win32com.client

            pythoncom.CoInitialize()
            com_initialized = True
            sapi_voice = win32com.client.Dispatch("SAPI.SpVoice")
            sapi_voice.Volume = 100
            use_sapi = True
        except Exception as e:
            print(f"[Offline TTS] SAPI5 unavailable, using PowerShell fallback: {e}", flush=True)
            use_sapi = False

    try:
        while True:
            text, rate = _speech_queue.get()
            try:
                if sys.platform == "win32":
                    if use_sapi and sapi_voice is not None:
                        try:
                            sapi_voice.Rate = max(-10, min(10, rate))
                            sapi_voice.Speak(text, 0)
                        except Exception as sapi_err:
                            print(f"[Offline TTS] SAPI5 failed, switching to PowerShell: {sapi_err}", flush=True)
                            use_sapi = False
                            _speak_windows_powershell(text, rate)
                    else:
                        _speak_windows_powershell(text, rate)
                else:
                    import pyttsx3

                    engine = pyttsx3.init()
                    engine.setProperty("rate", 175 + (rate * 10))
                    engine.say(text)
                    engine.runAndWait()
                    del engine
            except Exception as e:
                print(f"[Offline TTS Error] {e}", flush=True)
            finally:
                _speech_queue.task_done()
    finally:
        if com_initialized:
            import pythoncom
            pythoncom.CoUninitialize()


def _ensure_worker_started():
    global _worker_started
    with _worker_lock:
        if not _worker_started:
            thread = threading.Thread(target=_speech_worker, daemon=True)
            thread.start()
            _worker_started = True


def speak_offline(text: str, rate: int = 2) -> bool:
    """Queues a short alert to be spoken locally on the device (100% offline, non-blocking)."""
    if not text or not is_offline_tts_available():
        return False

    _ensure_worker_started()

    while not _speech_queue.empty():
        try:
            _speech_queue.get_nowait()
            _speech_queue.task_done()
        except queue.Empty:
            break

    try:
        _speech_queue.put_nowait((text, rate))
        return True
    except queue.Full:
        return False


def stop_offline_speech():
    while not _speech_queue.empty():
        try:
            _speech_queue.get_nowait()
            _speech_queue.task_done()
        except queue.Empty:
            break


def text_to_speech(text: str) -> bytes:
    """Converts English text into MP3 audio bytes for spoken answers."""
    tts = gTTS(text=text, lang="en", slow=False)
    audio_buffer = io.BytesIO()
    tts.write_to_fp(audio_buffer)
    return audio_buffer.getvalue()


def speech_to_text(audio_bytes: bytes) -> str:
    """Transcribes recorded WAV audio bytes in English using Groq Whisper."""
    transcription = _groq_client.audio.transcriptions.create(
        file=("question.wav", audio_bytes),
        model="whisper-large-v3-turbo",
        language="en",
        temperature=0.0,
    )
    return transcription.text.strip()