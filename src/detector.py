import cv2
import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ultralytics import YOLO

from src.config import (
    MODEL_PATH,
    CLASS_BALL,
    CLASS_PLAYER,
    CLASS_REFEREE,
    CLASS_GOALKEEPER,
    CLASS_NAMES,
    DEVICE,
    INFERENCE_IMGSZ,
    GLOBAL_CONF,
    PLAYER_CONF,
    REFEREE_CONF,
    BALL_CONF,
    GOALKEEPER_CONF,
)


@dataclass
class BBox:
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def center(self) -> Tuple[int, int]:
        return (
            int((self.x1 + self.x2) / 2),
            int((self.y1 + self.y2) / 2)
        )

    @property
    def bottom_center(self) -> Tuple[int, int]:
        return (
            int((self.x1 + self.x2) / 2),
            self.y2
        )

    @property
    def width(self) -> int:
        return max(1, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(1, self.y2 - self.y1)


@dataclass
class DetectedObject:
    id: int
    class_id: int
    class_name: str
    confidence: float
    bbox: BBox
    raw_role: str = "player"   # what the model said in this frame
    is_yellow: bool = False
    on_static_mark: bool = False   # sits on a fixed spot of the pitch
    mark: Optional[dict] = None


# Ball search settings (tune on your own footage)
BALL_ID = -1                  # never collides with a player track ID
BALL_MIN_CONF = 0.08          # low on purpose: tracklet selection removes the noise
BALL_IMGSZ = max(1280, INFERENCE_IMGSZ if isinstance(INFERENCE_IMGSZ, int) else max(INFERENCE_IMGSZ))
TRACKER_CFG_PATH = Path(__file__).resolve().parent / "football_tracker.yaml"
TRACKER_CFG = str(TRACKER_CFG_PATH) if TRACKER_CFG_PATH.exists() else "botsort.yaml"


@dataclass
class FrameState:
    frame_index: int
    players: Dict[int, DetectedObject]
    referees: Dict[int, DetectedObject]
    ball: Optional[DetectedObject]
    all_objects: Dict[int, DetectedObject] = field(default_factory=dict)
    ball_candidates: List[DetectedObject] = field(default_factory=list)


def estimate_camera_motion(prev_gray, gray, player_boxes):
    """3x3 transform mapping pixels of the previous frame to the current one."""
    mask = np.full(prev_gray.shape, 255, dtype=np.uint8)
    for b in player_boxes:
        mask[b.y1:b.y2, b.x1:b.x2] = 0
    mask[:int(prev_gray.shape[0] * 0.12)] = 0   # scoreboard area
    pts = cv2.goodFeaturesToTrack(prev_gray, 300, 0.01, 12, mask=mask)
    if pts is None or len(pts) < 8:
        return np.eye(3)
    nxt, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray, gray, pts, None, winSize=(31, 31), maxLevel=4
    )
    ok = status.ravel() == 1
    if ok.sum() < 8:
        return np.eye(3)
    affine, _ = cv2.estimateAffinePartial2D(pts[ok], nxt[ok], method=cv2.RANSAC)
    if affine is None:
        return np.eye(3)
    return np.vstack([affine, [0.0, 0.0, 1.0]])


class StaticMarkFilter:
    """Remembers where ball candidates stay put on the pitch (penalty spot etc.)."""

    def __init__(self):
        self.set_rate(25.0)
        self.reset()

    def set_rate(self, eff_fps):
        """eff_fps = processed frames per second of video."""
        self.min_hits = max(4, int(round(0.3 * eff_fps)))
        self.min_span = max(5, int(round(0.8 * eff_fps)))
        self.forget = max(5, int(round(1.5 * eff_fps)))
        self.forget_static = max(100, int(round(60 * eff_fps)))

    def reset(self):
        self.frame = 0
        self.to_ref = np.eye(3)
        self.marks = []

    def update(self, motion, candidates, frame_height):
        self.frame += 1
        self.to_ref = self.to_ref @ np.linalg.inv(motion)
        radius = 18.0 * frame_height / 1080.0
        for c in candidates:
            p = (self.to_ref @ np.array([*c.bbox.center, 1.0]))[:2]
            mark = next((m for m in self.marks if np.linalg.norm(p - m["pos"]) <= radius), None)
            if mark is None:
                mark = {"pos": p, "first": self.frame, "last": 0, "hits": 0, "static": False}
                self.marks.append(mark)
            if mark["last"] != self.frame:
                mark["hits"] += 1
                mark["last"] = self.frame
            if mark["hits"] >= self.min_hits and self.frame - mark["first"] >= self.min_span:
                mark["static"] = True
            c.mark = mark
            c.on_static_mark = mark["static"]
        self.marks = [
            m for m in self.marks
            if self.frame - m["last"] <= (self.forget_static if m["static"] else self.forget)
        ]


def select_ball_track(candidates, motions, eff_fps, frame_height, scene_cuts=None):
    """Pick one ball per frame from all candidates, rejecting static pitch marks.

    candidates[i] is a list of DetectedObject for frame i.
    motions[i] maps frame i-1 pixels to frame i pixels.
    Returns a list with one DetectedObject or None per frame.
    """
    candidates = [[c for c in frame if not c.on_static_mark] for frame in candidates]
    n = len(candidates)
    chosen = [None] * n
    scale = frame_height / 1080.0
    static_radius = 14.0 * scale   # same spot on the pitch
    move_dist = 30.0 * scale       # real movement within half a second
    max_step = 1750.0 * scale / eff_fps
    window = max(1, int(round(2.0 * eff_fps)))
    static_span = max(2, int(round(0.8 * eff_fps)))
    short = max(1, int(round(0.5 * eff_fps)))
    max_lost = max(1, int(round(0.4 * eff_fps)))

    cuts = sorted(c for c in (scene_cuts or []) if 0 < c < n)
    for start, end in zip([0] + cuts, cuts + [n]):
        # Express every candidate in the coordinates of the segment's first frame.
        to_ref = np.eye(3)
        pos = {}
        for i in range(start, end):
            if i > start:
                to_ref = to_ref @ np.linalg.inv(motions[i])
            pos[i] = [(to_ref @ np.array([*c.bbox.center, 1.0]))[:2] for c in candidates[i]]

        def is_static(i, p):
            seen = [
                j for j in range(max(start, i - window), min(end, i + window + 1))
                if any(np.linalg.norm(p - q) <= static_radius for q in pos[j])
            ]
            return seen[-1] - seen[0] >= static_span

        # Link candidates into tracklets.
        tracks = []
        for i in range(start, end):
            pairs = []
            for t, track in enumerate(tracks):
                last_i, last_p = track[-1][0], track[-1][2]
                gap = i - last_i
                if gap > max_lost:
                    continue
                velocity = np.zeros(2)
                if len(track) > 1:
                    velocity = (last_p - track[-2][2]) / (last_i - track[-2][0])
                for k, p in enumerate(pos[i]):
                    error = np.linalg.norm(p - (last_p + velocity * gap))
                    if np.linalg.norm(p - last_p) <= max_step * gap + static_radius:
                        pairs.append((error, t, k))
            used_tracks, used = set(), set()
            for _, t, k in sorted(pairs):
                if t not in used_tracks and k not in used:
                    tracks[t].append((i, k, pos[i][k]))
                    used_tracks.add(t)
                    used.add(k)
            for k, p in enumerate(pos[i]):
                if k not in used:
                    tracks.append([(i, k, p)])

        scored = []
        for track in tracks:
            smooth = [
                (track[x][0], np.median([t[2] for t in track[max(0, x - 1):x + 2]], axis=0)
                 if 0 < x < len(track) - 1 else track[x][2])
                for x in range(len(track))
            ]
            inner = smooth[1:-1] if len(smooth) > 3 else smooth
            moved = any(
                b[0] - a[0] <= short and np.linalg.norm(b[1] - a[1]) > move_dist
                for x, a in enumerate(inner) for b in inner[x + 1:x + 1 + short]
            )
            confs = [candidates[i][k].confidence for i, k, _ in track]
            if not moved:
                static_share = np.mean([
                    candidates[i][k].on_static_mark or is_static(i, p) for i, k, p in track
                ])
                if static_share > 0.5:
                    continue   # penalty spot or another fixed mark
            if len(track) == 1 and confs[0] < 0.35:
                continue       # isolated weak blip
            scored.append((sum(confs) * (2.0 if moved else 1.0), track))

        for _, track in sorted(scored, key=lambda item: item[0], reverse=True):
            for i, k, _ in track:
                if chosen[i] is None:
                    chosen[i] = candidates[i][k]

    return chosen


def stabilize_people(states, eff_fps, scene_cuts=None):
    """One role per track ID for the whole shot, and fill short detection gaps."""
    n = len(states)
    cuts = sorted(c for c in (scene_cuts or []) if 0 < c < n)
    max_gap = max(1, int(round(0.4 * eff_fps)))

    for start, end in zip([0] + cuts, cuts + [n]):
        tracks = {}
        for i in range(start, end):
            state = states[i]
            for obj in list(state.players.values()) + list(state.referees.values()):
                if obj.id >= 0:   # negative IDs are untracked detections
                    tracks.setdefault(obj.id, []).append((i, obj))

        for track_id, seen in tracks.items():
            total = sum(o.confidence for _, o in seen) or 1.0
            ref = sum(o.confidence for _, o in seen if o.raw_role == "referee") / total
            keeper = sum(o.confidence for _, o in seen if o.raw_role == "goalkeeper") / total
            yellow = sum(o.is_yellow for _, o in seen) / len(seen)

            if ref >= 0.7 or (ref >= 0.3 and yellow >= 0.5):
                role, class_id = "referee", CLASS_REFEREE
            elif keeper >= 0.5:
                role, class_id = "goalkeeper", CLASS_GOALKEEPER
            else:
                role, class_id = "player", CLASS_PLAYER

            filled = list(seen)
            for (i0, a), (i1, b) in zip(seen[:-1], seen[1:]):
                for i in range(i0 + 1, i1) if i1 - i0 - 1 <= max_gap else []:
                    t = (i - i0) / (i1 - i0)
                    box = BBox(*[
                        int(round((1 - t) * p + t * q))
                        for p, q in zip(
                            (a.bbox.x1, a.bbox.y1, a.bbox.x2, a.bbox.y2),
                            (b.bbox.x1, b.bbox.y1, b.bbox.x2, b.bbox.y2)
                        )
                    ])
                    filled.append((i, DetectedObject(track_id, class_id, role, 0.0, box)))

            for i, obj in filled:
                obj.class_id = class_id
                obj.class_name = CLASS_NAMES.get(class_id, role)
                state = states[i]
                state.players.pop(track_id, None)
                state.referees.pop(track_id, None)
                target = state.referees if role == "referee" else state.players
                target[track_id] = obj
                state.all_objects[track_id] = obj


def clean_ball_tracks(
    ball_frames,
    fps=25.0,
    frame_stride=1,
    scene_cuts=None,
    max_interp_seconds=0.24
):
    """Filter ball teleport outliers and interpolate only short occluded gaps.

    This is the same temporal cleaning method used by Tracker.clean_ball_tracks.
    Each frame is expected to contain the ball under track ID 1:
    {1: {"bbox": [x1, y1, x2, y2]}}.
    """
    n = len(ball_frames)
    if n == 0:
        return [], []

    cuts = sorted(c for c in (scene_cuts or set()) if 0 < c < n)
    boundaries = [0] + cuts + [n]
    eff_fps = max(1.0, float(fps) / max(1, int(frame_stride)))
    max_gap_samples = max(1, int(round(max_interp_seconds * eff_fps)))
    max_step_per_sec = 1750.0

    cleaned_raw = [{} for _ in range(n)]
    short_interp = [{} for _ in range(n)]

    for seg_start, seg_end in zip(boundaries[:-1], boundaries[1:]):
        pts = []
        for idx in range(seg_start, seg_end):
            ball = ball_frames[idx].get(1)
            if ball is not None and len(ball.get("bbox", [])) == 4:
                pts.append((idx, np.asarray(ball["bbox"], dtype=np.float64)))
        if not pts:
            continue

        keep = [True] * len(pts)
        for k, (idx, box) in enumerate(pts):
            cx, cy = (box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5
            prev_ok = next_ok = True
            if k > 0:
                p_idx, p_box = pts[k - 1]
                dt = max(1, idx - p_idx) / eff_fps
                pcx, pcy = (p_box[0] + p_box[2]) * 0.5, (p_box[1] + p_box[3]) * 0.5
                prev_ok = np.hypot(cx - pcx, cy - pcy) <= max(95.0, max_step_per_sec * dt)
            if k + 1 < len(pts):
                n_idx, n_box = pts[k + 1]
                dt = max(1, n_idx - idx) / eff_fps
                ncx, ncy = (n_box[0] + n_box[2]) * 0.5, (n_box[1] + n_box[3]) * 0.5
                next_ok = np.hypot(cx - ncx, cy - ncy) <= max(95.0, max_step_per_sec * dt)
            if not prev_ok and not next_ok and k > 0 and k + 1 < len(pts):
                p_idx, p_box = pts[k - 1]
                n_idx, n_box = pts[k + 1]
                dt_pn = max(1, n_idx - p_idx) / eff_fps
                pcx, pcy = (p_box[0] + p_box[2]) * 0.5, (p_box[1] + p_box[3]) * 0.5
                ncx, ncy = (n_box[0] + n_box[2]) * 0.5, (n_box[1] + n_box[3]) * 0.5
                if np.hypot(ncx - pcx, ncy - pcy) <= max(110.0, max_step_per_sec * dt_pn):
                    keep[k] = False

        valid_pts = [pt for pt, ok in zip(pts, keep) if ok]
        for idx, box in valid_pts:
            cleaned_raw[idx] = {1: {"bbox": box.tolist()}}
            short_interp[idx] = {1: {"bbox": box.tolist()}}

        for (i0, b0), (i1, b1) in zip(valid_pts[:-1], valid_pts[1:]):
            gap = i1 - i0 - 1
            if 1 <= gap <= max_gap_samples:
                c0 = ((b0[0] + b0[2]) * 0.5, (b0[1] + b0[3]) * 0.5)
                c1 = ((b1[0] + b1[2]) * 0.5, (b1[1] + b1[3]) * 0.5)
                dt = (i1 - i0) / eff_fps
                if np.hypot(c1[0] - c0[0], c1[1] - c0[1]) <= max(120.0, max_step_per_sec * dt):
                    for step in range(1, gap + 1):
                        alpha = step / (gap + 1)
                        interp_box = ((1.0 - alpha) * b0 + alpha * b1).tolist()
                        short_interp[i0 + step] = {1: {"bbox": interp_box, "interpolated": True}}

    return cleaned_raw, short_interp


class FootballDetector:

    def __init__(
        self,
        model_path: str = str(MODEL_PATH),
        conf: float = GLOBAL_CONF
    ):
        self.model = YOLO(model_path)
        self.model.to(DEVICE)
        self.conf = conf
        self.static_marks = StaticMarkFilter()
        self.prev_gray = None
        self.prev_people = []
        self.last_motion = np.eye(3)
        # Separate instance so ByteTrack's thresholds never filter the ball.
        self.ball_model = YOLO(model_path)
        self.ball_model.to(DEVICE)
        self.ball_class_ids = [
            i for i, name in self.ball_model.names.items() if "ball" in str(name).lower()
        ] or [CLASS_BALL]


    def reset_tracker(self):
        """Reset predictor and ball state for a fresh video pass."""
        self.model.predictor = None
        self.static_marks.reset()
        self.prev_gray = None
        self.prev_people = []

    def _has_yellow_jersey(self, frame: np.ndarray, bbox: BBox) -> bool:
        """Verify tight central chest is vivid neon-yellow (referee/linesman)."""
        h, w = bbox.height, bbox.width
        y1 = max(0, bbox.y1 + int(h * 0.20))
        y2 = min(frame.shape[0], bbox.y1 + int(h * 0.55))
        x1 = max(0, bbox.x1 + int(w * 0.28))
        x2 = min(frame.shape[1], bbox.x1 + int(w * 0.72))
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return False
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        yellow_mask = (
            (hsv[:, :, 0] >= 21) & (hsv[:, :, 0] <= 35) &
            (hsv[:, :, 1] >= 135) &
            (hsv[:, :, 2] >= 135)
        )
        return (float(np.count_nonzero(yellow_mask)) / float(crop.shape[0] * crop.shape[1])) > 0.30

    def _detect_ball_candidates(self, frame: np.ndarray) -> List[DetectedObject]:
        h, w = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        green = cv2.inRange(hsv, (25, 25, 25), (96, 255, 255))
        is_wide_pitch = float((green > 0).mean()) >= 0.25

        result = self.ball_model.predict(
            frame,
            conf=BALL_MIN_CONF,
            imgsz=BALL_IMGSZ,
            classes=self.ball_class_ids,
            verbose=False
        )[0]

        candidates = []
        for box in result.boxes:
            xyxy = box.xyxy[0].cpu().numpy()
            x1 = max(0, min(w - 1, int(xyxy[0])))
            y1 = max(0, min(h - 1, int(xyxy[1])))
            x2 = max(x1 + 1, min(w, int(xyxy[2])))
            y2 = max(y1 + 1, min(h, int(xyxy[3])))
            bw, bh = x2 - x1, y2 - y1
            if not 0.45 <= bw / bh <= 2.2:
                continue
            if is_wide_pitch and max(bw, bh) > h * 0.10:
                continue
            cls_id = int(box.cls[0].item())
            candidates.append(DetectedObject(
                id=BALL_ID,
                class_id=cls_id,
                class_name=result.names.get(cls_id, "ball"),
                confidence=float(box.conf[0].item()),
                bbox=BBox(x1, y1, x2, y2)
            ))
        return candidates

    def process_frame(
        self,
        frame: np.ndarray,
        frame_index: int = 0,
        use_tracking: bool = True,
        detect_ball: bool = True
    ) -> FrameState:

        h, w = frame.shape[:2]

        if use_tracking:
            results = self.model.track(
                frame,
                persist=True,
                conf=self.conf,
                imgsz=INFERENCE_IMGSZ,
                tracker=TRACKER_CFG,      # tuned BoT-SORT for camera pans & frame stepping
                agnostic_nms=True,        # one box per person, not one per class
                iou=0.50,
                verbose=False
            )
            # Recover if tracker lost all tracks after a fast pan / frame skip
            if not results or results[0].boxes is None or len(results[0].boxes) == 0:
                self.model.predictor = None
                results = self.model.track(
                    frame,
                    persist=True,
                    conf=self.conf,
                    imgsz=INFERENCE_IMGSZ,
                    tracker=TRACKER_CFG,
                    agnostic_nms=True,
                    iou=0.50,
                    verbose=False
                )
        else:
            results = self.model.predict(
                frame,
                conf=self.conf,
                imgsz=INFERENCE_IMGSZ,
                agnostic_nms=True,
                iou=0.50,
                verbose=False
            )

        players: Dict[int, DetectedObject] = {}
        referees: Dict[int, DetectedObject] = {}
        all_objects: Dict[int, DetectedObject] = {}
        ball: Optional[DetectedObject] = None
        ball_candidates = self._detect_ball_candidates(frame) if detect_ball else []

        if results and len(results) > 0:
            result = results[0]
            boxes = result.boxes

            if boxes is not None and len(boxes) > 0:
                for i, box in enumerate(boxes):
                    cls_id = int(box.cls[0].item())
                    confidence = float(box.conf[0].item())

                    if box.id is not None and len(box.id) > 0:
                        track_id = int(box.id[0].item())
                    else:
                        track_id = -(i + 2)   # untracked

                    xyxy = box.xyxy[0].cpu().numpy()
                    x1 = max(0, min(w - 1, int(xyxy[0])))
                    y1 = max(0, min(h - 1, int(xyxy[1])))
                    x2 = max(x1 + 1, min(w, int(xyxy[2])))
                    y2 = max(y1 + 1, min(h, int(xyxy[3])))
                    bbox = BBox(x1=x1, y1=y1, x2=x2, y2=y2)

                    if hasattr(result, "names") and result.names:
                        model_cls_name = result.names.get(cls_id, str(cls_id))
                    else:
                        model_cls_name = CLASS_NAMES.get(cls_id, f"cls_{cls_id}")

                    name_lower = str(model_cls_name).lower()

                    obj = DetectedObject(
                        id=track_id,
                        class_id=cls_id,
                        class_name=model_cls_name,
                        confidence=confidence,
                        bbox=bbox
                    )

                    # 1. Ball is handled by _detect_ball_candidates.
                    if "ball" in name_lower or cls_id == CLASS_BALL:
                        continue

                    # 2. Referee (must pass yellow jersey check; otherwise route to players)
                    obj.is_yellow = self._has_yellow_jersey(frame, bbox)

                    if "ref" in name_lower or cls_id == CLASS_REFEREE:
                        obj.raw_role = "referee"
                        if confidence >= REFEREE_CONF and obj.is_yellow:
                            referees[track_id] = obj
                            all_objects[track_id] = obj
                        elif confidence >= PLAYER_CONF:
                            players[track_id] = obj
                            all_objects[track_id] = obj

                    # 3. Goalkeeper
                    elif "goalkeeper" in name_lower or cls_id == CLASS_GOALKEEPER:
                        obj.raw_role = "goalkeeper"
                        if confidence >= GOALKEEPER_CONF:
                            players[track_id] = obj
                            all_objects[track_id] = obj

                    # 4. Player
                    elif "player" in name_lower or cls_id == CLASS_PLAYER:
                        if confidence >= PLAYER_CONF:
                            players[track_id] = obj
                            all_objects[track_id] = obj

        # Remove duplicate / nested partial-body boxes (e.g., leg boxed inside a full player/referee)
        all_people = [(True, tid, obj) for tid, obj in referees.items()] + [
            (False, tid, obj) for tid, obj in players.items()
        ]
        if len(all_people) >= 2:
            heights = [o.bbox.height for _, _, o in all_people]
            med_h = float(np.median(heights)) if len(heights) >= 6 else 0.0
            # Keep referees first, then larger / higher-confidence full-body boxes
            all_people.sort(key=lambda item: (item[0], item[2].bbox.width * item[2].bbox.height, item[2].confidence), reverse=True)
            kept: List[tuple] = []
            for is_ref, tid, obj in all_people:
                b = obj.bbox
                area = max(1, b.width * b.height)
                if not is_ref and med_h > 0 and b.height < 0.45 * med_h:
                    players.pop(tid, None)
                    all_objects.pop(tid, None)
                    continue
                drop = False
                for _, _, kobj in kept:
                    kb = kobj.bbox
                    ix1, iy1 = max(b.x1, kb.x1), max(b.y1, kb.y1)
                    ix2, iy2 = min(b.x2, kb.x2), min(b.y2, kb.y2)
                    if ix2 > ix1 and iy2 > iy1:
                        inter = (ix2 - ix1) * (iy2 - iy1)
                        karea = max(1, kb.width * kb.height)
                        iou = inter / float(area + karea - inter)
                        containment = inter / float(min(area, karea))
                        if iou >= 0.45 or containment >= 0.55:
                            drop = True
                            break
                if drop:
                    if is_ref:
                        referees.pop(tid, None)
                    else:
                        players.pop(tid, None)
                    all_objects.pop(tid, None)
                else:
                    kept.append((is_ref, tid, obj))

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.last_motion = (
            np.eye(3) if self.prev_gray is None
            else estimate_camera_motion(self.prev_gray, gray, self.prev_people)
        )
        self.prev_gray = gray
        self.prev_people = [o.bbox for o in all_objects.values()]

        # Reject boot/shoe false positives sitting strictly inside a player's lower body
        def _is_boot_false_positive(cand: DetectedObject) -> bool:
            if cand.confidence >= 0.50:
                return False
            cx, cy = cand.bbox.center
            for pb in self.prev_people:
                if pb.x1 <= cx <= pb.x2 and (pb.y1 + int(pb.height * 0.68)) <= cy <= pb.y2:
                    return True
            return False

        ball_candidates = [c for c in ball_candidates if not _is_boot_false_positive(c)]
        self.static_marks.update(self.last_motion, ball_candidates, h)

        # Live guess (fixed marks excluded); process_frames re-selects later.
        usable = [
            c for c in ball_candidates
            if c.confidence >= 0.16 and not c.on_static_mark
        ]
        if usable:
            ball = max(usable, key=lambda c: c.confidence)
            all_objects[ball.id] = ball

        return FrameState(
            frame_index=frame_index,
            players=players,
            referees=referees,
            ball=ball,
            all_objects=all_objects,
            ball_candidates=ball_candidates
        )

    def process_frames(
        self,
        frames: List[np.ndarray],
        fps: float = 25.0,
        frame_stride: int = 1,
        use_tracking: bool = True,
        scene_cuts=None
    ) -> List[FrameState]:
        """Process a complete video sequence, then clean ball tracks temporally.

        Use this method instead of repeatedly calling process_frame when you
        want the same ball cleaning/interpolation behavior as Tracker.
        """
        self.reset_tracker()
        eff_fps = max(1.0, float(fps) / max(1, int(frame_stride)))
        self.static_marks.set_rate(eff_fps)
        cuts = set(scene_cuts or [])
        states: List[FrameState] = []

        motions = []
        total_seq = len(frames)
        for frame_index, frame in enumerate(frames):
            if frame_index in cuts:
                self.static_marks.reset()
                self.prev_gray = None
            state = self.process_frame(
                frame,
                frame_index=frame_index,
                use_tracking=use_tracking
            )
            motions.append(self.last_motion)
            states.append(state)
            if (frame_index + 1) % 10 == 0 or frame_index == 0 or (frame_index + 1) == total_seq:
                print(
                    f"   [Phase 2] Detected {frame_index + 1}/{total_seq} sampled frames",
                    flush=True,
                )

        if not states:
            return states

        if use_tracking:
            stabilize_people(
                states,
                eff_fps=max(1.0, float(fps) / max(1, int(frame_stride))),
                scene_cuts=scene_cuts
            )

        # A mark recognised late also disqualifies its earlier detections.
        for state in states:
            for c in state.ball_candidates:
                c.on_static_mark = bool(c.mark and c.mark["static"])

        selected = select_ball_track(
            [state.ball_candidates for state in states],
            motions,
            eff_fps=max(1.0, float(fps) / max(1, int(frame_stride))),
            frame_height=frames[0].shape[0],
            scene_cuts=scene_cuts
        )

        # Replace the single-frame guesses with the selected trajectory.
        ball_frames = []
        for state, ball in zip(states, selected):
            if state.ball is not None:
                state.all_objects.pop(state.ball.id, None)
            state.ball = ball
            if ball is None:
                ball_frames.append({})
            else:
                b = ball.bbox
                ball_frames.append({1: {"bbox": [b.x1, b.y1, b.x2, b.y2]}})

        _, cleaned_balls = clean_ball_tracks(
            ball_frames,
            fps=fps,
            frame_stride=frame_stride,
            scene_cuts=scene_cuts,
            max_interp_seconds=0.6
        )

        # Apply cleaned/interpolated positions back to FrameState objects.
        for idx, state in enumerate(states):
            cleaned = cleaned_balls[idx].get(1)
            if cleaned is None:
                state.ball = None
                continue

            x1, y1, x2, y2 = [int(round(v)) for v in cleaned["bbox"]]
            if state.ball is not None:
                ball_obj = state.ball
                ball_obj.bbox = BBox(x1, y1, x2, y2)
            else:
                ball_obj = DetectedObject(
                    id=BALL_ID,
                    class_id=CLASS_BALL,
                    class_name=CLASS_NAMES.get(CLASS_BALL, "ball"),
                    confidence=0.0,
                    bbox=BBox(x1, y1, x2, y2)
                )

            state.ball = ball_obj
            state.all_objects[ball_obj.id] = ball_obj

        rejected = sum(c.on_static_mark for st in states for c in st.ball_candidates)
        found = sum(st.ball is not None for st in states)
        print(f"Ball: {found}/{len(states)} frames, "
              f"{rejected} fixed-mark detections rejected")

        return states

