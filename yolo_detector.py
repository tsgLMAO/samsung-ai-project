from collections import deque
from dataclasses import dataclass, field
import time
import cv2
import numpy as np
from PIL import Image
from ultralytics import YOLO

# --- MODEL & FILTER SETTINGS ---
# "yolov8s-oiv7.pt" detects Door and Stairs more reliably than the nano model.
# Swap to "yolov8n-oiv7.pt" if FPS drops too low on a laptop CPU.
MODEL_NAME = "yolov8s-oiv7.pt"
INFERENCE_IMGSZ = 480

# Only track navigation-relevant classes (Open Images V7 labels)
NAVIGATION_CLASSES = {
    "Door",
    "Door handle",
    "Stairs",
    "Ladder",
    "Person",
    "Man",
    "Woman",
    "Boy",
    "Girl",
    "Chair",
    "Table",
    "Desk",
    "Couch",
    "Bed",
    "Bench",
    "Bicycle",
    "Car",
    "Motorcycle",
    "Bus",
    "Truck",
    "Suitcase",
    "Backpack",
    "Waste container",
    "Traffic light",
    "Stop sign",
}

PERSON_ALIASES = {"Person", "Man", "Woman", "Boy", "Girl"}

# Per-class confidence overrides (landmarks need lower thresholds indoors)
CLASS_CONF_OVERRIDES = {
    "Door": 0.22,
    "Stairs": 0.22,
    "Door handle": 0.35,
    "Backpack": 0.42,
    "Suitcase": 0.42,
    "Waste container": 0.40,
}

# Minimum box area ratio (box_area / frame_area) to filter tiny background clutter
CLASS_MIN_AREA = {
    "Door": 0.025,
    "Stairs": 0.025,
    "Door handle": 0.004,
    "Traffic light": 0.01,
    "Stop sign": 0.01,
}
DEFAULT_MIN_AREA = 0.02

# Lower number = spoken/listed first when multiple hazards are visible
HAZARD_PRIORITY = {
    "Stairs": 0,
    "Car": 1,
    "Bus": 1,
    "Truck": 1,
    "Motorcycle": 1,
    "Ladder": 1,
    "Bicycle": 2,
    "Door": 2,
    "Person": 2,
    "Stop sign": 3,
    "Traffic light": 3,
    "Door handle": 5,
}

LANDMARK_CLASSES = {"Door", "Stairs"}

# --- MULTI-FRAME SMOOTHING SETTINGS ---
WINDOW_SIZE = 5            # Rolling hit history length
MIN_CONFIRM_FRAMES = 3     # Must appear in 3 of last 5 frames to display/speak
MAX_MISSED_FRAMES = 3      # Hold confirmed box through up to 3 dropped frames
UNCONFIRMED_MAX_MISS = 1   # Drop unconfirmed noise tracks quickly
IOU_MATCH_THRESHOLD = 0.30 # Lower tolerance handles handheld camera movement
EMA_ALPHA = 0.45           # Higher = faster response; lower = smoother box
DEDUP_IOU_THRESHOLD = 0.45 # Merge overlapping boxes of the same canonical label
RESET_TIMEOUT_SEC = 1.5    # Auto-clear stale tracks if stream paused


@dataclass
class _Track:
    track_id: int
    label: str
    box: np.ndarray  # [x1, y1, x2, y2] float32
    conf: float
    recent_hits: deque = field(default_factory=lambda: deque(maxlen=WINDOW_SIZE))
    missed: int = 0
    confirmed: bool = False


_model = None
_allowed_ids: list[int] = []
_tracks: list[_Track] = []
_next_track_id = 1
_last_frame_time: float | None = None
_smoothed_fps = 0.0


def get_model():
    global _model, _allowed_ids
    if _model is None:
        _model = YOLO(MODEL_NAME)
        _allowed_ids = [
            cls_id
            for cls_id, name in _model.names.items()
            if name in NAVIGATION_CLASSES
        ]
    return _model, _allowed_ids


def reset_tracker():
    """Clears all active smoothing tracks (useful when switching cameras or restarting)."""
    global _tracks, _next_track_id, _last_frame_time, _smoothed_fps
    _tracks = []
    _next_track_id = 1
    _last_frame_time = None
    _smoothed_fps = 0.0


def _canonical_label(raw_name: str) -> str:
    return "Person" if raw_name in PERSON_ALIASES else raw_name


def _compute_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def _is_mostly_inside(inner: np.ndarray, outer: np.ndarray, min_cover: float = 0.6) -> bool:
    ix1, iy1, ix2, iy2 = inner
    ox1, oy1, ox2, oy2 = outer
    inter_w = max(0.0, min(ix2, ox2) - max(ix1, ox1))
    inter_h = max(0.0, min(iy2, oy2) - max(iy1, oy1))
    inner_area = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inner_area <= 0.0:
        return False
    return ((inter_w * inter_h) / inner_area) >= min_cover


def _deduplicate_detections(detections: list[dict]) -> list[dict]:
    """Suppresses overlapping same-class detections and redundant door handles inside doors."""
    sorted_dets = sorted(detections, key=lambda d: d["conf"], reverse=True)
    kept: list[dict] = []

    for det in sorted_dets:
        is_dup = False
        for existing in kept:
            if det["label"] == existing["label"]:
                if _compute_iou(det["box"], existing["box"]) >= DEDUP_IOU_THRESHOLD:
                    is_dup = True
                    break
        if not is_dup:
            kept.append(det)

    # Drop Door handle boxes that sit mostly inside a detected Door box
    door_boxes = [d["box"] for d in kept if d["label"] == "Door"]
    if door_boxes:
        kept = [
            d
            for d in kept
            if d["label"] != "Door handle"
            or not any(_is_mostly_inside(d["box"], door) for door in door_boxes)
        ]

    return kept


def _update_tracks(detections: list[dict]) -> list[_Track]:
    """Matches new detections to existing tracks with EMA box smoothing and hysteresis."""
    global _tracks, _next_track_id

    candidates: list[tuple[float, int, int]] = []
    for t_idx, track in enumerate(_tracks):
        for d_idx, det in enumerate(detections):
            if track.label != det["label"]:
                continue
            iou = _compute_iou(track.box, det["box"])
            if iou >= IOU_MATCH_THRESHOLD:
                candidates.append((iou, t_idx, d_idx))

    candidates.sort(key=lambda item: item[0], reverse=True)
    matched_tracks: set[int] = set()
    matched_dets: set[int] = set()

    for _, t_idx, d_idx in candidates:
        if t_idx in matched_tracks or d_idx in matched_dets:
            continue
        matched_tracks.add(t_idx)
        matched_dets.add(d_idx)

        track = _tracks[t_idx]
        det = detections[d_idx]
        track.box = (EMA_ALPHA * det["box"]) + ((1.0 - EMA_ALPHA) * track.box)
        track.conf = (EMA_ALPHA * det["conf"]) + ((1.0 - EMA_ALPHA) * track.conf)
        track.missed = 0
        track.recent_hits.append(True)

        if not track.confirmed and sum(track.recent_hits) >= MIN_CONFIRM_FRAMES:
            track.confirmed = True

    surviving: list[_Track] = []
    for t_idx, track in enumerate(_tracks):
        if t_idx not in matched_tracks:
            track.missed += 1
            track.recent_hits.append(False)

        allowed_miss = MAX_MISSED_FRAMES if track.confirmed else UNCONFIRMED_MAX_MISS
        if track.missed <= allowed_miss:
            surviving.append(track)

    for d_idx, det in enumerate(detections):
        if d_idx in matched_dets:
            continue
        surviving.append(
            _Track(
                track_id=_next_track_id,
                label=det["label"],
                box=det["box"].copy(),
                conf=det["conf"],
                recent_hits=deque([True], maxlen=WINDOW_SIZE),
            )
        )
        _next_track_id += 1

    _tracks = surviving
    return [t for t in _tracks if t.confirmed]


def _draw_labeled_box(
    frame_bgr: np.ndarray,
    box: np.ndarray,
    text: str,
    color: tuple[int, int, int],
    thickness: int,
):
    img_h, img_w, _ = frame_bgr.shape
    x1 = max(0, min(img_w - 1, int(round(box[0]))))
    y1 = max(0, min(img_h - 1, int(round(box[1]))))
    x2 = max(0, min(img_w - 1, int(round(box[2]))))
    y2 = max(0, min(img_h - 1, int(round(box[3]))))

    cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), color, thickness)

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    font_thick = 2
    (tw, th), baseline = cv2.getTextSize(text, font, scale, font_thick)

    # Keep label badge visible even when box touches top edge
    badge_y2 = y1 if y1 - th - baseline - 6 >= 46 else min(img_h - 1, y1 + th + baseline + 8)
    badge_y1 = max(0, badge_y2 - th - baseline - 6)
    badge_x2 = min(img_w - 1, x1 + tw + 10)

    cv2.rectangle(frame_bgr, (x1, badge_y1), (badge_x2, badge_y2), color, -1)
    text_color = (0, 0, 0) if color == (0, 200, 255) else (255, 255, 255)
    cv2.putText(
        frame_bgr,
        text,
        (x1 + 5, badge_y2 - baseline - 2),
        font,
        scale,
        text_color,
        font_thick,
    )


def _evaluate_closeness(
    label: str,
    box: np.ndarray,
    img_w: int,
    img_h: int,
    close_threshold: float,
    position: str = "directly ahead",
) -> tuple[bool, float]:
    """
    Uses actual percentage of frame area covered (0.0 to 1.0) so big indoor
    furniture or distant objects don't trigger caution everywhere.
    """
    x1, y1, x2, y2 = box
    box_w = max(0.0, x2 - x1)
    box_h = max(0.0, y2 - y1)
    area_ratio = (box_w * box_h) / float(img_w * img_h)

    effective_thresh = close_threshold

    # Objects off to the left/right must be closer before firing an urgent alert
    if position != "directly ahead":
        effective_thresh = min(0.85, effective_thresh * 1.25)

    # Doors are naturally large; stairs warrant slightly earlier warnings
    if label == "Door":
        effective_thresh = min(0.88, effective_thresh * 1.15)
    elif label == "Stairs":
        effective_thresh = max(0.08, effective_thresh * 0.85)

    is_close = area_ratio >= effective_thresh
    return is_close, float(area_ratio)


def detect_frame(
    frame_bgr: np.ndarray,
    conf: float = 0.35,
    close_threshold: float = 0.41,
    use_smoothing: bool = True,
):
    """
    Runs Open Images V7 YOLO filtered to navigation obstacles (incl. Door & Stairs)
    with per-class thresholds, area-based closeness, and multi-frame smoothing.
    Returns: (annotated_rgb_frame, urgent_warnings, all_warnings)
    """
    global _last_frame_time, _smoothed_fps

    if frame_bgr is None or frame_bgr.size == 0:
        empty = np.zeros((240, 320, 3), dtype=np.uint8)
        return empty, [], []

    now = time.monotonic()
    if use_smoothing:
        if _last_frame_time is not None:
            dt = now - _last_frame_time
            if dt > RESET_TIMEOUT_SEC:
                reset_tracker()
            elif dt > 0:
                inst_fps = 1.0 / dt
                _smoothed_fps = inst_fps if _smoothed_fps == 0.0 else (0.85 * _smoothed_fps + 0.15 * inst_fps)
        _last_frame_time = now

    model, allowed_ids = get_model()
    img_h, img_w, _ = frame_bgr.shape
    frame_area = float(img_w * img_h)
    annotated_bgr = frame_bgr.copy()

    if not allowed_ids:
        cv2.putText(
            annotated_bgr,
            f"Model {MODEL_NAME} has no matching navigation classes",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 220),
            2,
        )
        return cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB), [], []

    # Run inference at the lowest active per-class threshold so doors/stairs aren't dropped early
    landmark_floor = min(CLASS_CONF_OVERRIDES["Door"], CLASS_CONF_OVERRIDES["Stairs"], conf)
    predict_conf = min(conf, landmark_floor)

    results = model.predict(
        frame_bgr,
        conf=predict_conf,
        classes=allowed_ids,
        imgsz=INFERENCE_IMGSZ,
        verbose=False,
    )[0]

    raw_detections: list[dict] = []
    for box in results.boxes:
        cls_id = int(box.cls[0])
        raw_name = model.names[cls_id]
        label = _canonical_label(raw_name)
        score = float(box.conf[0])

        if label in LANDMARK_CLASSES:
            needed_conf = min(CLASS_CONF_OVERRIDES[label], conf)
        else:
            needed_conf = CLASS_CONF_OVERRIDES.get(label, conf)
        if score < needed_conf:
            continue

        x1, y1, x2, y2 = box.xyxy[0].tolist()
        box_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        min_area = CLASS_MIN_AREA.get(label, DEFAULT_MIN_AREA)
        if (box_area / frame_area) < min_area:
            continue

        raw_detections.append(
            {
                "label": label,
                "box": np.array([x1, y1, x2, y2], dtype=np.float32),
                "conf": score,
            }
        )

    clean_detections = _deduplicate_detections(raw_detections)

    if use_smoothing:
        active_items = _update_tracks(clean_detections)
    else:
        active_items = [
            _Track(
                track_id=i,
                label=d["label"],
                box=d["box"],
                conf=d["conf"],
                missed=0,
                confirmed=True,
            )
            for i, d in enumerate(clean_detections)
        ]

    # Suppress any confirmed Door handle inside a confirmed Door track
    confirmed_doors = [t.box for t in active_items if t.label == "Door"]
    if confirmed_doors:
        active_items = [
            t
            for t in active_items
            if t.label != "Door handle"
            or not any(_is_mostly_inside(t.box, door) for door in confirmed_doors)
        ]

    # Subtle Left / Center / Right zone divider lines
    cv2.line(annotated_bgr, (img_w // 3, 0), (img_w // 3, img_h), (220, 220, 220), 1)
    cv2.line(annotated_bgr, (2 * img_w // 3, 0), (2 * img_w // 3, img_h), (220, 220, 220), 1)

    urgent_items: list[tuple[int, float, str]] = []
    normal_items: list[tuple[int, float, str]] = []

    for item in active_items:
        x1, y1, x2, y2 = item.box
        center_x = (x1 + x2) / 2.0
        if center_x < img_w / 3.0:
            position = "on your left"
        elif center_x > (2.0 * img_w) / 3.0:
            position = "on your right"
        else:
            position = "directly ahead"

        is_close, close_score = _evaluate_closeness(
            item.label, item.box, img_w, img_h, close_threshold, position=position
        )
        priority = HAZARD_PRIORITY.get(item.label, 4)

        if is_close:
            color = (0, 0, 220)  # Red for urgent obstacle/landmark
            thickness = 2 if item.missed > 0 else 3
            warning_text = f"Caution, {item.label.lower()} very close {position}"
            urgent_items.append((priority, -close_score, warning_text))
        else:
            # Amber highlights Door & Stairs clearly from regular obstacles
            color = (0, 200, 255) if item.label in LANDMARK_CLASSES else (0, 190, 0)
            thickness = 1 if item.missed > 0 else 2
            normal_items.append((priority, -close_score, f"{item.label} {position}"))

        # Show % of view filled instead of raw model confidence
        fill_pct = int(round(close_score * 100))
        tag = f"{item.label} {fill_pct}%"
        if item.missed > 0:
            tag += " *"
        _draw_labeled_box(annotated_bgr, item.box, tag, color, thickness)

    urgent_items.sort()
    normal_items.sort()

    urgent_warnings = [msg for _, _, msg in urgent_items]
    all_warnings = urgent_warnings + [msg for _, _, msg in normal_items]

    # Top red alert banner for urgent close detections
    if urgent_warnings:
        cv2.rectangle(annotated_bgr, (0, 0), (img_w, 45), (0, 0, 220), -1)
        cv2.putText(
            annotated_bgr,
            urgent_warnings[0].upper(),
            (12, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (255, 255, 255),
            2,
        )

    # Corner readout showing FPS and the active Alert cutoff from the sidebar slider
    cutoff_pct = int(round(close_threshold * 100))
    fps_part = f"{_smoothed_fps:.1f} FPS | " if (use_smoothing and _smoothed_fps > 0) else ""
    hud_label = f"{fps_part}Alert >= {cutoff_pct}%"
    (tw, th), _ = cv2.getTextSize(hud_label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(annotated_bgr, (8, img_h - th - 16), (18 + tw, img_h - 6), (0, 0, 0), -1)
    cv2.putText(
        annotated_bgr,
        hud_label,
        (13, img_h - 11),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 255),
        1,
    )

    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
    return annotated_rgb, urgent_warnings, all_warnings


def detect_obstacles(pil_image: Image.Image, conf: float = 0.35):
    """Kept for single-photo compatibility (bypasses multi-frame confirmation)."""
    img_bgr = cv2.cvtColor(np.array(pil_image.convert("RGB")), cv2.COLOR_RGB2BGR)
    annotated_rgb, _, all_warnings = detect_frame(
        img_bgr, conf=conf, use_smoothing=False
    )
    return Image.fromarray(annotated_rgb), all_warnings