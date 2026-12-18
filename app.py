import html
import sys
import threading
import time
import cv2
import numpy as np
import streamlit as st
from PIL import Image

from scene_ai import analyze_image
from voice_engine import (
    cancel_recording,
    is_auto_mic_available,
    speak_offline,
    speech_to_text,
    start_recording,
    stop_offline_speech,
    stop_recording,
    text_to_speech,
)
from yolo_detector import detect_frame, reset_tracker

st.set_page_config(
    page_title="SightMate",
    layout="centered",
    initial_sidebar_state="collapsed",
)


def _encode_preview_jpeg(bgr_frame: np.ndarray, max_w: int = 640, max_h: int = 420) -> bytes | None:
    """Resizes frame to fit cleanly and encodes as lightweight JPEG for smooth browser streaming."""
    h, w = bgr_frame.shape[:2]
    scale = min(max_w / float(w), max_h / float(h), 1.0)
    if scale < 1.0:
        bgr_frame = cv2.resize(
            bgr_frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA
        )
    ok, buf = cv2.imencode(".jpg", bgr_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    return buf.tobytes() if ok else None


# --- PERSISTENT BACKGROUND CAMERA + ASYNC YOLO HUB ---
class LiveCameraHub:
    """
    Thread 1 reads the camera continuously without closing/reopening on button clicks.
    Thread 2 runs YOLO asynchronously only when Moving mode is active.
    """

    def __init__(self, index: int = 0):
        self._lock = threading.Lock()
        self._index = index
        self._cap = None
        self._reopen_requested = True

        self._raw_bgr: np.ndarray | None = None
        self._raw_seq = 0
        self._cam_error: str | None = None

        self._radar_enabled = True
        self._close_thresh = 0.41  # Matches Alert distance level 5 (41% screen area)

        self._annotated_bgr: np.ndarray | None = None
        self._annotated_ts = 0.0
        self._urgent_warnings: list[str] = []
        self._all_warnings: list[str] = []
        self._yolo_ready = False

        threading.Thread(target=self._capture_loop, daemon=True).start()
        threading.Thread(target=self._radar_loop, daemon=True).start()

    def _open_capture(self, index: int):
        if sys.platform == "win32":
            cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
            if cap.isOpened():
                return cap
            cap.release()
        return cv2.VideoCapture(index)

    def _capture_loop(self):
        fail_count = 0
        while True:
            with self._lock:
                need_reopen = self._reopen_requested
                target_idx = self._index
                self._reopen_requested = False

            if need_reopen:
                if self._cap is not None:
                    self._cap.release()
                    self._cap = None
                time.sleep(0.15)
                cap = self._open_capture(target_idx)
                if not cap.isOpened():
                    with self._lock:
                        self._cam_error = f"Could not open camera {target_idx}. Change Camera Index in Settings."
                        self._raw_bgr = None
                    time.sleep(0.7)
                    with self._lock:
                        self._reopen_requested = True
                    continue
                self._cap = cap
                fail_count = 0
                with self._lock:
                    self._cam_error = None

            if self._cap is None:
                time.sleep(0.05)
                continue

            ret, frame = self._cap.read()
            if ret and frame is not None:
                fail_count = 0
                with self._lock:
                    self._raw_bgr = frame
                    self._raw_seq += 1
                    self._cam_error = None
            else:
                fail_count += 1
                if fail_count >= 30:
                    with self._lock:
                        self._cam_error = f"Lost signal from camera {target_idx}. Reconnecting..."
                        self._reopen_requested = True
                    fail_count = 0
                time.sleep(0.03)

    def _radar_loop(self):
        last_seq = -1
        was_enabled = False

        while True:
            with self._lock:
                enabled = self._radar_enabled
                frame = self._raw_bgr.copy() if (enabled and self._raw_bgr is not None) else None
                seq = self._raw_seq
                close_thresh = self._close_thresh

            if not enabled:
                if was_enabled:
                    reset_tracker()
                    with self._lock:
                        self._annotated_bgr = None
                        self._urgent_warnings = []
                        self._all_warnings = []
                    was_enabled = False
                time.sleep(0.08)
                continue

            was_enabled = True
            if frame is None or seq == last_seq:
                time.sleep(0.03)
                continue
            last_seq = seq

            try:
                annotated_rgb, urgent, all_w = detect_frame(
                    frame, conf=0.35, close_threshold=close_thresh
                )
                annotated_bgr = cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR)
                with self._lock:
                    self._annotated_bgr = annotated_bgr
                    self._annotated_ts = time.time()
                    self._urgent_warnings = urgent
                    self._all_warnings = all_w
                    self._yolo_ready = True
            except Exception as e:
                print(f"[Radar YOLO Error] {e}", flush=True)
                time.sleep(0.2)

    def configure(
        self,
        cam_index: int,
        radar_enabled: bool,
        close_thresh: float,
    ):
        with self._lock:
            if cam_index != self._index:
                self._index = cam_index
                self._raw_bgr = None
                self._annotated_bgr = None
                self._cam_error = None
                self._reopen_requested = True
            self._radar_enabled = radar_enabled
            self._close_thresh = close_thresh

    def set_radar_enabled(self, enabled: bool):
        with self._lock:
            self._radar_enabled = enabled

    def get_raw_frame(self) -> tuple[np.ndarray | None, str | None]:
        with self._lock:
            frame = self._raw_bgr.copy() if self._raw_bgr is not None else None
            return frame, self._cam_error

    def get_display_state(self, want_radar: bool):
        with self._lock:
            err = self._cam_error
            raw = self._raw_bgr.copy() if self._raw_bgr is not None else None
            ann = self._annotated_bgr.copy() if self._annotated_bgr is not None else None
            ann_fresh = (time.time() - self._annotated_ts) < 2.5
            urgent = list(self._urgent_warnings)
            all_w = list(self._all_warnings)
            yolo_ready = self._yolo_ready

        if raw is None:
            return None, err, [], [], yolo_ready

        if want_radar and ann is not None and ann_fresh:
            return _encode_preview_jpeg(ann), None, urgent, all_w, True

        return _encode_preview_jpeg(raw), None, [], [], yolo_ready


@st.cache_resource
def get_camera_hub(initial_index: int = 0) -> LiveCameraHub:
    return LiveCameraHub(initial_index)


# --- SESSION STATE DEFAULTS ---
defaults = {
    "stage": "live",            # "live" | "listening" | "result"
    "activity": "moving",       # "moving" | "resting"
    "captured_pil": None,
    "auto_mic_started": False,
    "pending_audio": None,
    "transcript": "",
    "result_text": None,
    "result_audio": None,
    "cam_index": 0,
    "capture_error": None,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


# --- ACTION CALLBACKS ---
def on_set_activity(mode: str):
    st.session_state.activity = mode
    st.session_state.capture_error = None
    stop_offline_speech()
    get_camera_hub(st.session_state.cam_index).set_radar_enabled(mode == "moving")


def on_capture_and_ask():
    stop_offline_speech()
    hub = get_camera_hub(st.session_state.cam_index)
    frame_bgr, cam_err = hub.get_raw_frame()
    if frame_bgr is None:
        st.session_state.capture_error = cam_err or "Camera frame not ready yet. Wait a second and try again."
        return

    hub.set_radar_enabled(False)
    st.session_state.capture_error = None
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    st.session_state.captured_pil = Image.fromarray(frame_rgb)
    st.session_state.result_text = None
    st.session_state.result_audio = None
    st.session_state.transcript = ""
    st.session_state.pending_audio = None

    st.session_state.auto_mic_started = start_recording() if is_auto_mic_available() else False
    st.session_state.stage = "listening"


def on_done_speaking():
    wav_bytes = stop_recording()
    st.session_state.auto_mic_started = False
    st.session_state.pending_audio = wav_bytes
    st.session_state.result_text = None
    st.session_state.result_audio = None
    st.session_state.transcript = ""
    st.session_state.stage = "result"


def on_describe_only():
    cancel_recording()
    st.session_state.auto_mic_started = False
    st.session_state.pending_audio = None
    st.session_state.result_text = None
    st.session_state.result_audio = None
    st.session_state.transcript = ""
    st.session_state.stage = "result"


def on_ask_followup():
    st.session_state.result_text = None
    st.session_state.result_audio = None
    st.session_state.transcript = ""
    st.session_state.pending_audio = None
    st.session_state.auto_mic_started = start_recording() if is_auto_mic_available() else False
    st.session_state.stage = "listening"


def on_resume_live():
    cancel_recording()
    stop_offline_speech()
    st.session_state.auto_mic_started = False
    st.session_state.stage = "live"
    get_camera_hub(st.session_state.cam_index).set_radar_enabled(
        st.session_state.activity == "moving"
    )


# --- SIDEBAR SETTINGS ---
with st.sidebar:
    st.header("Settings")
    auto_play = st.checkbox("Speak Answers & Alerts", value=True)

    st.divider()
    alert_distance = st.slider(
        "Alert distance (1 = very close, 10 = far)",
        min_value=1,
        max_value=10,
        value=5,
    )
    # Level 1 -> 67% of screen (right at lens) down to Level 10 -> 8% (across the room)
    close_thresh = round(0.74 - (alert_distance * 0.066), 3)

    st.session_state.cam_index = st.selectbox(
        "Camera Index", [0, 1, 2], index=st.session_state.cam_index
    )

# Sync background camera + radar hub with current settings
hub = get_camera_hub(st.session_state.cam_index)
hub.configure(
    cam_index=st.session_state.cam_index,
    radar_enabled=(st.session_state.stage == "live" and st.session_state.activity == "moving"),
    close_thresh=close_thresh,
)


# --- MINIMAL CAMERA-APP STYLING ---
st.markdown(
    """
    <style>
    .stApp {
        background-color: #0E0E0E;
        color: #EDEDED;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, sans-serif;
    }
    [data-testid="stHeader"] {
        background-color: #0E0E0E;
    }
    .block-container {
        max-width: 520px !important;
        padding-top: 1.8rem !important;
        padding-bottom: 2rem !important;
    }
    [data-testid="stSidebar"] {
        background-color: #141414;
        border-right: 1px solid #242424;
    }

    .sm-topbar {
        display: flex;
        align-items: baseline;
        justify-content: space-between;
        padding-bottom: 10px;
        margin-bottom: 12px;
        border-bottom: 1px solid #222222;
    }
    .sm-title {
        font-size: 1.15rem;
        font-weight: 600;
        letter-spacing: -0.01em;
        color: #F5F5F5;
    }
    .sm-state {
        font-size: 0.85rem;
        font-weight: 500;
        color: #8E8E93;
    }
    .sm-state-live { color: #D4D4D8; }
    .sm-state-rec  { color: #EF4444; font-weight: 600; }

    /* Cap image height so controls always stay visible even with portrait phone cameras */
    [data-testid="stImage"] {
        display: flex;
        justify-content: center;
    }
    [data-testid="stImage"] img {
        max-height: 48vh !important;
        width: auto !important;
        max-width: 100% !important;
        object-fit: contain !important;
        border-radius: 10px !important;
        border: 1px solid #242424;
    }

    .sm-strip {
        padding: 10px 14px;
        margin: 8px 0 10px 0;
        border-radius: 8px;
        background-color: #161616;
        border: 1px solid #262626;
        color: #D4D4D8;
        font-size: 0.94rem;
        line-height: 1.4;
    }
    .sm-strip-alert {
        background-color: #2A1215;
        border-color: #7F1D1D;
        color: #FCA5A5;
        font-weight: 600;
    }
    .sm-strip-rec {
        background-color: #1C1414;
        border-color: #5C1D1D;
        color: #F5F5F5;
    }

    .sm-answer {
        padding: 18px 20px;
        margin: 12px 0 16px 0;
        border-radius: 10px;
        background-color: #161616;
        border: 1px solid #282828;
        color: #F5F5F5;
        font-size: 1.05rem;
        line-height: 1.55;
    }
    .sm-quote {
        font-size: 0.88rem;
        color: #8E8E93;
        margin-bottom: 8px;
    }

    div.stButton > button {
        border-radius: 10px !important;
        font-weight: 600 !important;
        box-shadow: none !important;
    }
    div.stButton > button[kind="primary"],
    div.stButton > button[data-testid="stBaseButton-primary"] {
        background-color: #F5F5F5 !important;
        color: #111111 !important;
        border: 1px solid #F5F5F5 !important;
        min-height: 58px !important;
        font-size: 1.05rem !important;
    }
    div.stButton > button[kind="primary"] p,
    div.stButton > button[data-testid="stBaseButton-primary"] p {
        color: #111111 !important;
        font-weight: 600 !important;
    }
    div.stButton > button[kind="primary"]:hover,
    div.stButton > button[data-testid="stBaseButton-primary"]:hover {
        background-color: #E2E2E2 !important;
        border-color: #E2E2E2 !important;
    }

    div.stButton > button[kind="secondary"],
    div.stButton > button[data-testid="stBaseButton-secondary"] {
        background-color: #161616 !important;
        color: #B4B4B8 !important;
        border: 1px solid #2A2A2A !important;
        min-height: 44px !important;
        font-size: 0.94rem !important;
    }
    div.stButton > button[kind="secondary"]:hover,
    div.stButton > button[data-testid="stBaseButton-secondary"]:hover {
        background-color: #1F1F1F !important;
        color: #F5F5F5 !important;
        border-color: #3A3A3A !important;
    }

    div.stButton > button:disabled {
        background-color: #2A2A2A !important;
        color: #FFFFFF !important;
        border: 1px solid #525252 !important;
        opacity: 1 !important;
        cursor: default !important;
    }
    div.stButton > button:disabled p {
        color: #FFFFFF !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _render_topbar(status_text: str, style: str = "muted"):
    cls = {"muted": "", "live": " sm-state-live", "rec": " sm-state-rec"}[style]
    st.markdown(
        f"""
        <div class="sm-topbar">
            <div class="sm-title">SightMate</div>
            <div class="sm-state{cls}">{html.escape(status_text)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_strip(text: str, variant: str = "default"):
    cls = {"default": "", "alert": " sm-strip-alert", "rec": " sm-strip-rec"}[variant]
    st.markdown(
        f'<div class="sm-strip{cls}">{html.escape(text)}</div>',
        unsafe_allow_html=True,
    )


# =========================================================
# STAGE 1: LIVE VIEWFINDER + RADAR + TAKE PHOTO
# =========================================================
if st.session_state.stage == "live":
    is_moving = st.session_state.activity == "moving"
    _render_topbar("Radar active" if is_moving else "Resting", "live" if is_moving else "muted")

    # Controls rendered ABOVE the viewfinder so Take Photo is always visible
    c1, c2 = st.columns(2, gap="small")
    with c1:
        st.button(
            "Moving",
            key="btn_moving",
            type="secondary",
            width="stretch",
            disabled=is_moving,
            on_click=on_set_activity,
            args=("moving",),
        )
    with c2:
        st.button(
            "Resting",
            key="btn_resting",
            type="secondary",
            width="stretch",
            disabled=(not is_moving),
            on_click=on_set_activity,
            args=("resting",),
        )

    st.button(
        "Take Photo",
        key="btn_capture_main",
        type="primary",
        width="stretch",
        on_click=on_capture_and_ask,
    )

    if st.session_state.get("capture_error"):
        _render_strip(st.session_state.capture_error, variant="alert")

    status_slot = st.empty()
    video_slot = st.empty()

    last_spoken_time = 0.0
    COOLDOWN_SECONDS = 3.2

    # Smooth non-dimming display loop backed by persistent camera & async YOLO threads
    while True:
        jpeg_bytes, cam_err, urgent, all_w, yolo_ready = hub.get_display_state(
            want_radar=is_moving
        )

        if jpeg_bytes is None:
            with status_slot:
                _render_strip(
                    cam_err or "Connecting to camera...",
                    variant="alert" if cam_err else "default",
                )
            time.sleep(0.15)
            continue

        video_slot.image(jpeg_bytes, width="stretch")

        if not is_moving:
            with status_slot:
                _render_strip("Resting — obstacle alerts paused. Press Take Photo anytime.")
            time.sleep(0.06)
            continue

        now = time.time()
        if urgent:
            alert_msg = urgent[0]
            with status_slot:
                _render_strip(alert_msg, variant="alert")
            if auto_play and (now - last_spoken_time >= COOLDOWN_SECONDS):
                speak_offline(alert_msg, rate=2)
                last_spoken_time = now
        elif all_w:
            with status_slot:
                _render_strip(", ".join(all_w[:3]))
        elif not yolo_ready:
            with status_slot:
                _render_strip("Starting obstacle radar...")
        else:
            with status_slot:
                _render_strip("Path clear")

        time.sleep(0.06)


# =========================================================
# STAGE 2: LISTENING (AUTO-RECORDING RIGHT AFTER CAPTURE)
# =========================================================
elif st.session_state.stage == "listening":
    _render_topbar("Recording", "rec")

    if st.session_state.captured_pil is not None:
        st.image(st.session_state.captured_pil, width="stretch")

    if st.session_state.auto_mic_started:
        _render_strip("Listening. Ask your question, then tap Done.", variant="rec")
        st.button(
            "Done",
            key="btn_done_speaking",
            type="primary",
            width="stretch",
            on_click=on_done_speaking,
        )
        st.button(
            "No Question, Just Describe",
            key="btn_describe_only",
            type="secondary",
            width="stretch",
            on_click=on_describe_only,
        )
    else:
        _render_strip("Record a question below, or just describe the scene.")
        fallback_audio = st.audio_input("Record question")
        if fallback_audio is not None:
            st.session_state.pending_audio = fallback_audio.getvalue()
            st.session_state.stage = "result"
            st.rerun()

        st.button(
            "No Question, Just Describe",
            key="btn_describe_fallback",
            type="primary",
            width="stretch",
            on_click=on_describe_only,
        )

    st.button(
        "Cancel",
        key="btn_cancel_listen",
        type="secondary",
        width="stretch",
        on_click=on_resume_live,
    )


# =========================================================
# STAGE 3: ANSWER + RESUME
# =========================================================
else:
    _render_topbar("Answer", "muted")

    if st.session_state.captured_pil is not None:
        st.image(st.session_state.captured_pil, width="stretch")

    if st.session_state.result_text is None:
        with st.spinner("Analyzing..."):
            try:
                question = ""
                if st.session_state.pending_audio:
                    question = speech_to_text(st.session_state.pending_audio)
                    st.session_state.pending_audio = None
                st.session_state.transcript = question

                answer = analyze_image(
                    image=st.session_state.captured_pil,
                    mode="Smart Auto",
                    custom_question=question or None,
                )
                st.session_state.result_text = answer
                st.session_state.result_audio = text_to_speech(answer)
            except Exception as e:
                st.session_state.result_text = f"Error: {e}"
                st.session_state.result_audio = None

    quote_html = ""
    if st.session_state.transcript:
        quote_html = f'<div class="sm-quote">"{html.escape(st.session_state.transcript)}"</div>'

    st.markdown(
        f'<div class="sm-answer">{quote_html}{html.escape(st.session_state.result_text or "")}</div>',
        unsafe_allow_html=True,
    )

    if st.session_state.result_audio:
        st.audio(st.session_state.result_audio, format="audio/mp3", autoplay=auto_play)

    st.button(
        "Back to Camera",
        key="btn_resume_radar",
        type="primary",
        width="stretch",
        on_click=on_resume_live,
    )
    st.button(
        "Ask Again",
        key="btn_ask_again",
        type="secondary",
        width="stretch",
        on_click=on_ask_followup,
    )