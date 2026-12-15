from dataclasses import dataclass, field
import math
import os
import sys
import threading
import time
import urllib.request
import cv2
import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal

try:
    import mediapipe as mp
    HAS_MP_SOLUTIONS = hasattr(mp, "solutions")
    HAS_MP_TASKS = hasattr(mp, "tasks")
    HAS_MEDIAPIPE = HAS_MP_SOLUTIONS or HAS_MP_TASKS
except Exception:
    mp = None
    HAS_MP_SOLUTIONS = False
    HAS_MP_TASKS = False
    HAS_MEDIAPIPE = False


@dataclass
class TrackState:
    has_target: bool = False
    anchor: tuple[float, float] | None = None
    velocity: tuple[float, float] = (0.0, 0.0)
    head_box: tuple[int, int, int, int] | None = None
    torso_box: tuple[int, int, int, int] | None = None
    all_faces: list[tuple[int, int, int, int]] = field(default_factory=list)
    confidence: float = 0.0
    detector_name: str = "MediaPipe Face+Pose"
    locked: bool = False
    inference_ms: float = 0.0
    timestamp: float = 0.0


class Kalman2DFilter:
    """Constant-velocity 2D Kalman filter for jitter-free speaker position & velocity."""

    def __init__(self, process_noise=1e-2, measurement_noise=4.0):
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.measurementMatrix = np.array(
            [[1, 0, 0, 0],
             [0, 1, 0, 0]], dtype=np.float32
        )
        self.kf.transitionMatrix = np.array(
            [[1, 0, 1, 0],
             [0, 1, 0, 1],
             [0, 0, 1, 0],
             [0, 0, 0, 1]], dtype=np.float32
        )
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise
        self._update_covariances()
        self.initialized = False
        self.last_time = time.time()

    def _update_covariances(self):
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * self.process_noise
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * self.measurement_noise
        self.kf.errorCovPost = np.eye(4, dtype=np.float32)

    def set_smoothness(self, level: int):
        """Adjust filter responsiveness (1 = snappy, 10 = extra smooth)."""
        level = max(1, min(10, int(level)))
        self.measurement_noise = 1.5 + (level * 1.4)
        self.process_noise = max(0.002, 0.045 - (level * 0.004))
        self._update_covariances()

    def reset(self):
        self.initialized = False

    def update(self, x: float, y: float) -> tuple[float, float, float, float]:
        now = time.time()
        dt = max(0.005, min(0.25, now - self.last_time))
        self.last_time = now

        if not self.initialized:
            self.kf.statePost = np.array([[x], [y], [0.0], [0.0]], dtype=np.float32)
            self.initialized = True
            return x, y, 0.0, 0.0

        px, py = float(self.kf.statePost[0, 0]), float(self.kf.statePost[1, 0])
        if math.hypot(x - px, y - py) > 250.0:
            self.kf.statePost = np.array([[x], [y], [0.0], [0.0]], dtype=np.float32)
            return x, y, 0.0, 0.0

        self.kf.transitionMatrix[0, 2] = dt
        self.kf.transitionMatrix[1, 3] = dt
        self.kf.predict()
        meas = np.array([[np.float32(x)], [np.float32(y)]])
        est = self.kf.correct(meas)
        return float(est[0, 0]), float(est[1, 0]), float(est[2, 0]), float(est[3, 0])


class VisionEngine(QThread):
    """
    Background vision thread with:
    - Multi-face detection (MediaPipe FaceDetection) so all faces are visible and selectable
    - Click-to-select & Next-Face cycling
    - Target Lock using spatial gating + upper-body HSV appearance histogram
    - Optional cropped MediaPipe Pose fallback around the selected speaker when they turn sideways
    """
    track_updated = pyqtSignal(object)  # emits TrackState

    def __init__(self):
        super().__init__()
        self._lock = threading.Lock()
        self._pending_frame = None
        self._event = threading.Event()
        self._running = True

        # "hybrid" (multi-face + cropped pose), "face", "pose", or "haar"
        self.mode = "hybrid" if HAS_MEDIAPIPE else "haar"
        self.detection_width = 480
        self.persistence_sec = 2.0

        self._locked = False
        self._target_hist = None  # HSV appearance histogram of selected/locked speaker
        self._pending_click_norm: tuple[float, float] | None = None
        self._cycle_requested = False

        self._last_anchor: tuple[float, float] | None = None
        self._last_box: tuple[int, int, int, int] | None = None
        self._smooth_head_size: tuple[float, float] | None = None
        self._smooth_torso: tuple[float, float, float, float] | None = None
        self._last_seen_time = 0.0
        self._last_state = TrackState()

        self.kalman = Kalman2DFilter()

        self._pose = None
        self._face_det = None
        self._haar = None

    def set_mode(self, mode: str):
        with self._lock:
            self.mode = mode
            self.kalman.reset()
            self._last_anchor = None
            self._target_hist = None

    def set_smoothness(self, level: int):
        with self._lock:
            self.kalman.set_smoothness(level)

    def set_locked(self, locked: bool):
        """Enable or disable target lock so the tracker will not jump to other people."""
        with self._lock:
            self._locked = bool(locked)

    def set_preferred_point(self, norm_x: float, norm_y: float):
        """Select the face closest to the clicked normalized (0..1) video coordinate."""
        with self._lock:
            self._pending_click_norm = (norm_x, norm_y)
            self._target_hist = None
            self._smooth_head_size = None
            self._smooth_torso = None
            self.kalman.reset()

    def cycle_next_face(self):
        """Cycle selection to the next detected face (left-to-right)."""
        with self._lock:
            self._cycle_requested = True
            self._target_hist = None
            self._smooth_head_size = None
            self._smooth_torso = None
            self.kalman.reset()

    def submit_frame(self, frame_bgr: np.ndarray):
        with self._lock:
            self._pending_frame = frame_bgr.copy()
        self._event.set()

    def _models_dir(self) -> str:
        if getattr(sys, "frozen", False):
            root = os.path.dirname(sys.executable)
        else:
            root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        path = os.path.join(root, "models")
        os.makedirs(path, exist_ok=True)
        return path

    def _ensure_model(self, filename: str, url: str) -> str:
        path = os.path.join(self._models_dir(), filename)
        if not os.path.exists(path):
            urllib.request.urlretrieve(url, path)
        return path

    def _init_detectors(self):
        self._using_tasks = False
        if HAS_MP_SOLUTIONS:
            self._pose = mp.solutions.pose.Pose(
                static_image_mode=False,
                model_complexity=0,
                smooth_landmarks=True,
                enable_segmentation=False,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5,
            )
            self._face_det = mp.solutions.face_detection.FaceDetection(
                model_selection=1,  # Full-range model (2m-5m stage distance)
                min_detection_confidence=0.45,
            )
        elif HAS_MP_TASKS:
            try:
                from mediapipe.tasks import python as mp_tasks
                from mediapipe.tasks.python import vision as mp_vision

                face_model = self._ensure_model(
                    "blaze_face_short_range.tflite",
                    "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite",
                )
                pose_model = self._ensure_model(
                    "pose_landmarker_lite.task",
                    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task",
                )
                self._face_det = mp_vision.FaceDetector.create_from_options(
                    mp_vision.FaceDetectorOptions(
                        base_options=mp_tasks.BaseOptions(model_asset_path=face_model),
                        min_detection_confidence=0.45,
                    )
                )
                self._pose = mp_vision.PoseLandmarker.create_from_options(
                    mp_vision.PoseLandmarkerOptions(
                        base_options=mp_tasks.BaseOptions(model_asset_path=pose_model),
                        min_pose_detection_confidence=0.5,
                        min_tracking_confidence=0.5,
                    )
                )
                self._using_tasks = True
            except Exception as e:
                print(f"MediaPipe Tasks init failed, falling back to Haar: {e}")
                self._pose = None
                self._face_det = None

        self._haar = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

    def _run_face_det(self, rgb: np.ndarray, full_w: int, full_h: int):
        """Return list of ((fx, fy, fw, fh), score) in full-frame pixels."""
        pairs = []
        if self._face_det is None:
            return pairs
        if not getattr(self, "_using_tasks", False):
            res = self._face_det.process(rgb)
            if res.detections:
                for det in res.detections:
                    bbox = det.location_data.relative_bounding_box
                    fx = max(0, int(bbox.xmin * full_w))
                    fy = max(0, int(bbox.ymin * full_h))
                    fw = max(1, int(bbox.width * full_w))
                    fh = max(1, int(bbox.height * full_h))
                    pairs.append(((fx, fy, fw, fh), float(det.score[0])))
        else:
            sh, sw = rgb.shape[:2]
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = self._face_det.detect(mp_img)
            sx, sy = full_w / float(sw), full_h / float(sh)
            if res.detections:
                for det in res.detections:
                    bb = det.bounding_box
                    fx = max(0, int(bb.origin_x * sx))
                    fy = max(0, int(bb.origin_y * sy))
                    fw = max(1, int(bb.width * sx))
                    fh = max(1, int(bb.height * sy))
                    score = float(det.categories[0].score) if det.categories else 0.75
                    pairs.append(((fx, fy, fw, fh), score))
        return pairs

    def _run_pose(self, rgb: np.ndarray):
        """Return list of normalized pose landmarks or None."""
        if self._pose is None:
            return None
        if not getattr(self, "_using_tasks", False):
            res = self._pose.process(rgb)
            return res.pose_landmarks.landmark if res.pose_landmarks else None
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self._pose.detect(mp_img)
        if res.pose_landmarks:
            return res.pose_landmarks[0]
        return None

    def _close_detectors(self):
        if self._pose is not None:
            self._pose.close()
        if self._face_det is not None:
            self._face_det.close()

    def run(self):
        self._init_detectors()
        try:
            while self._running:
                self._event.wait(timeout=0.1)
                self._event.clear()
                if not self._running:
                    break

                with self._lock:
                    frame = self._pending_frame
                    self._pending_frame = None
                    mode = self.mode
                    locked = self._locked
                    click_norm = self._pending_click_norm
                    self._pending_click_norm = None
                    cycle_req = self._cycle_requested
                    self._cycle_requested = False

                if frame is None:
                    continue

                t0 = time.perf_counter()
                state = self._process(frame, mode, locked, click_norm, cycle_req)
                state.inference_ms = (time.perf_counter() - t0) * 1000.0
                state.timestamp = time.time()
                state.locked = locked
                self.track_updated.emit(state)
        finally:
            self._close_detectors()

    def _extract_appearance_hist(self, frame_bgr: np.ndarray, box: tuple[int, int, int, int]):
        """Compute a lightweight HSV histogram over the face + upper torso below the face."""
        h, w = frame_bgr.shape[:2]
        fx, fy, fw, fh = box
        # Sample region covering face and shirt/shoulders just below
        x1 = max(0, int(fx - fw * 0.4))
        x2 = min(w, int(fx + fw * 1.4))
        y1 = max(0, int(fy))
        y2 = min(h, int(fy + fh * 2.4))
        if x2 - x1 < 12 or y2 - y1 < 12:
            return None
        roi = frame_bgr[y1:y2, x1:x2]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
        return hist

    def _hist_similarity(self, hist_a, hist_b) -> float:
        if hist_a is None or hist_b is None:
            return 0.5
        return float(cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_CORREL))

    def _detect_pose_in_roi(self, frame_bgr: np.ndarray, anchor: tuple[float, float], ref_box):
        """Run MediaPipe Pose only inside a crop around the locked/active speaker."""
        if self._pose is None:
            return None, None, None, 0.0
        h, w = frame_bgr.shape[:2]
        ax, ay = anchor
        bw = ref_box[2] if ref_box else 90
        half_w = max(140, int(bw * 2.2))
        half_h = max(160, int(bw * 2.5))
        x1 = max(0, int(ax - half_w))
        y1 = max(0, int(ay - half_h * 0.7))
        x2 = min(w, int(ax + half_w))
        y2 = min(h, int(ay + half_h * 1.5))
        if x2 - x1 < 64 or y2 - y1 < 64:
            return None, None, None, 0.0

        crop = frame_bgr[y1:y2, x1:x2]
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        lm = self._run_pose(rgb)
        if not lm:
            return None, None, None, 0.0
        cw, ch = x2 - x1, y2 - y1
        head_pts = [p for p in (lm[0], lm[7], lm[8]) if (p.visibility or 0.0) > 0.35]
        sh_pts = [p for p in (lm[11], lm[12]) if (p.visibility or 0.0) > 0.35]
        if not head_pts:
            return None, None, None, 0.0

        px = x1 + sum(p.x for p in head_pts) / len(head_pts) * cw
        py = y1 + sum(p.y for p in head_pts) / len(head_pts) * ch
        conf = min(1.0, sum((p.visibility or 0.0) for p in head_pts) / len(head_pts))

        if len(sh_pts) == 2:
            sh_w = abs(lm[11].x - lm[12].x) * cw
            hb_w = max(48, int(sh_w * 0.55))
            hb_h = int(hb_w * 1.2)
            sx1, sy1 = x1 + lm[11].x * cw, y1 + lm[11].y * ch
            sx2, sy2 = x1 + lm[12].x * cw, y1 + lm[12].y * ch
            t_min_x = int(min(sx1, sx2) - 15)
            t_max_x = int(max(sx1, sx2) + 15)
            t_top_y = int(min(sy1, sy2) - 10)
            t_bot_y = int(max(sy1, sy2) + max(70, abs(sx2 - sx1) * 0.9))
            torso_box = (t_min_x, t_top_y, max(20, t_max_x - t_min_x), max(20, t_bot_y - t_top_y))
        else:
            hb_w = ref_box[2] if ref_box else 80
            hb_h = ref_box[3] if ref_box else 96
            torso_box = None

        head_box = (int(px - hb_w / 2), int(py - hb_h / 2), hb_w, hb_h)
        return (px, py), head_box, torso_box, conf

    def _process(self, frame_bgr: np.ndarray, mode: str, locked: bool, click_norm, cycle_req: bool) -> TrackState:
        h, w = frame_bgr.shape[:2]
        scale = min(1.0, self.detection_width / float(w))
        if scale < 1.0:
            small = cv2.resize(frame_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LINEAR)
        else:
            small = frame_bgr

        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        now = time.time()

        raw_anchor = None
        head_box = None
        torso_box = None
        all_faces: list[tuple[int, int, int, int]] = []
        face_scores: list[float] = []
        confidence = 0.0
        det_name = "MediaPipe Face+Pose"

        if mode in ("hybrid", "face") and self._face_det is not None:
            det_name = "MediaPipe Face+Pose" if mode == "hybrid" else "MediaPipe Face"
            pairs = self._run_face_det(rgb, w, h)
            if pairs:
                # Sort left-to-right for predictable Next-Face cycling
                pairs.sort(key=lambda p: p[0][0])
                all_faces = [p[0] for p in pairs]
                face_scores = [p[1] for p in pairs]

            chosen, chosen_idx = self._select_face(
                frame_bgr, all_faces, w, h, locked, click_norm, cycle_req
            )
            if chosen is not None:
                fx, fy, fw, fh = chosen
                face_center = (fx + fw / 2.0, fy + fh / 2.0)
                raw_anchor = face_center
                head_box = chosen
                confidence = face_scores[chosen_idx] if 0 <= chosen_idx < len(face_scores) else 0.8
                torso_box = (
                    max(0, int(fx - fw * 0.5)),
                    min(h - 1, int(fy + fh)),
                    int(fw * 2.0),
                    int(fh * 2.0),
                )

                # In hybrid mode, run temporally-smoothed MediaPipe Pose inside this speaker's crop
                if mode == "hybrid":
                    p_anchor, p_head, p_torso, p_conf = self._detect_pose_in_roi(
                        frame_bgr, face_center, chosen
                    )
                    if p_anchor is not None:
                        raw_anchor = p_anchor
                        if p_head is not None:
                            head_box = p_head
                        if p_torso is not None:
                            torso_box = p_torso
                        confidence = max(confidence, p_conf)

                # Update appearance model gently when unlocked or on explicit selection
                new_hist = self._extract_appearance_hist(frame_bgr, chosen)
                if new_hist is not None:
                    if self._target_hist is None or click_norm is not None or cycle_req:
                        self._target_hist = new_hist
                    elif not locked:
                        self._target_hist = cv2.addWeighted(self._target_hist, 0.85, new_hist, 0.15, 0)
            elif mode == "hybrid" and self._last_anchor is not None and (now - self._last_seen_time) < self.persistence_sec:
                # Speaker may have turned sideways; run Pose ONLY in a crop around them
                p_anchor, p_head, p_torso, p_conf = self._detect_pose_in_roi(
                    frame_bgr, self._last_anchor, self._last_box
                )
                if p_anchor is not None:
                    raw_anchor = p_anchor
                    head_box = p_head
                    torso_box = p_torso
                    confidence = p_conf * 0.9

        elif mode == "pose" and self._pose is not None:
            det_name = "MediaPipe Pose"
            lm = self._run_pose(rgb)
            if lm:
                head_pts = [p for p in (lm[0], lm[7], lm[8]) if (p.visibility or 0.0) > 0.35]
                sh_pts = [p for p in (lm[11], lm[12]) if (p.visibility or 0.0) > 0.35]
                if head_pts:
                    ax = sum(p.x for p in head_pts) / len(head_pts) * w
                    ay = sum(p.y for p in head_pts) / len(head_pts) * h
                    raw_anchor = (ax, ay)
                    confidence = min(1.0, sum((p.visibility or 0.0) for p in head_pts) / len(head_pts))
                    if len(sh_pts) == 2:
                        sh_w = abs(lm[11].x - lm[12].x) * w
                        bw = max(48, int(sh_w * 0.55))
                        bh = int(bw * 1.2)
                    else:
                        bw, bh = 80, 96
                    head_box = (int(ax - bw / 2), int(ay - bh / 2), bw, bh)
                if len(sh_pts) == 2:
                    sx1, sy1 = lm[11].x * w, lm[11].y * h
                    sx2, sy2 = lm[12].x * w, lm[12].y * h
                    torso_box = (
                        int(min(sx1, sx2) - 15),
                        int(min(sy1, sy2) - 10),
                        max(20, int(abs(sx2 - sx1) + 30)),
                        max(20, int(max(80, abs(sx2 - sx1) * 0.9))),
                    )
        else:
            det_name = "OpenCV Haar"
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            faces = self._haar.detectMultiScale(gray, scaleFactor=1.12, minNeighbors=5, minSize=(24, 24))
            inv = 1.0 / scale
            all_faces = sorted(
                [(int(fx * inv), int(fy * inv), int(fw * inv), int(fh * inv)) for (fx, fy, fw, fh) in faces],
                key=lambda b: b[0],
            )
            chosen, _ = self._select_face(frame_bgr, all_faces, w, h, locked, click_norm, cycle_req)
            if chosen is not None:
                fx, fy, fw, fh = chosen
                raw_anchor = (fx + fw / 2.0, fy + fh / 2.0)
                head_box = chosen
                confidence = 0.75

        if raw_anchor is not None:
            kx, ky, vx, vy = self.kalman.update(raw_anchor[0], raw_anchor[1])
            self._last_anchor = (kx, ky)
            self._last_box = head_box
            self._last_seen_time = now

            # Smooth the drawn head_box & torso_box so they don't flicker frame-to-frame
            box_alpha = 0.25
            if head_box is not None:
                _, _, hw, hh = head_box
                if self._smooth_head_size is None:
                    self._smooth_head_size = (float(hw), float(hh))
                else:
                    shw, shh = self._smooth_head_size
                    self._smooth_head_size = (
                        shw + box_alpha * (hw - shw),
                        shh + box_alpha * (hh - shh),
                    )
                shw, shh = self._smooth_head_size
                head_box = (int(kx - shw / 2.0), int(ky - shh / 2.0), int(shw), int(shh))

            if torso_box is not None:
                tx, ty, tw, th = torso_box
                if self._smooth_torso is None:
                    self._smooth_torso = (float(tx), float(ty), float(tw), float(th))
                else:
                    stx, sty, stw, sth = self._smooth_torso
                    self._smooth_torso = (
                        stx + box_alpha * (tx - stx),
                        sty + box_alpha * (ty - sty),
                        stw + box_alpha * (tw - stw),
                        sth + box_alpha * (th - sth),
                    )
                stx, sty, stw, sth = self._smooth_torso
                torso_box = (int(stx), int(sty), int(stw), int(sth))

            state = TrackState(
                has_target=True,
                anchor=(kx, ky),
                velocity=(vx, vy),
                head_box=head_box,
                torso_box=torso_box,
                all_faces=all_faces,
                confidence=confidence,
                detector_name=det_name,
            )
            self._last_state = state
            return state

        # Persistence when speaker briefly turns away or is occluded
        if self._last_anchor is not None and (now - self._last_seen_time) < self.persistence_sec:
            elapsed = now - self._last_seen_time
            decayed_conf = max(0.1, self._last_state.confidence * (1.0 - elapsed / self.persistence_sec))
            return TrackState(
                has_target=True,
                anchor=self._last_anchor,
                velocity=(0.0, 0.0),
                head_box=self._last_state.head_box,
                torso_box=self._last_state.torso_box,
                all_faces=all_faces,
                confidence=decayed_conf,
                detector_name=f"{det_name} (Hold)",
            )

        self.kalman.reset()
        if not locked:
            # Keep _last_anchor & _target_hist when locked so it waits for the same person
            self._last_anchor = None
            self._last_box = None
        return TrackState(
            has_target=False,
            all_faces=all_faces,
            detector_name=det_name,
        )

    def _select_face(self, frame_bgr, faces, w, h, locked: bool, click_norm, cycle_req: bool):
        if not faces:
            return None, -1

        # 1. Explicit click-to-select always wins
        if click_norm is not None:
            px, py = click_norm[0] * w, click_norm[1] * h
            best_i = min(
                range(len(faces)),
                key=lambda i: math.hypot((faces[i][0] + faces[i][2] / 2) - px, (faces[i][1] + faces[i][3] / 2) - py),
            )
            return faces[best_i], best_i

        # 2. Explicit Next-Face cycle (faces are sorted left-to-right)
        if cycle_req:
            if self._last_anchor is None or len(faces) == 1:
                return faces[0], 0
            lx, ly = self._last_anchor
            cur_i = min(
                range(len(faces)),
                key=lambda i: math.hypot((faces[i][0] + faces[i][2] / 2) - lx, (faces[i][1] + faces[i][3] / 2) - ly),
            )
            next_i = (cur_i + 1) % len(faces)
            return faces[next_i], next_i

        # 3. Match against currently tracked / locked speaker (position + HSV appearance)
        if self._last_anchor is not None:
            lx, ly = self._last_anchor
            ref_w = self._last_box[2] if self._last_box else 80
            max_jump = max(ref_w * 2.0, min(w, h) * 0.14)

            best_i = -1
            best_score = -1e9
            for i, box in enumerate(faces):
                cx, cy = box[0] + box[2] / 2.0, box[1] + box[3] / 2.0
                dist = math.hypot(cx - lx, cy - ly)
                cand_hist = self._extract_appearance_hist(frame_bgr, box)
                sim = self._hist_similarity(self._target_hist, cand_hist)

                if locked:
                    # Strict gate: must be spatially close OR a strong appearance match
                    if dist > max_jump and sim < 0.55:
                        continue
                    if dist <= max_jump and self._target_hist is not None and sim < 0.15:
                        continue
                else:
                    if dist > max_jump:
                        continue

                norm_dist = dist / max(1.0, max_jump)
                score = (1.0 - norm_dist) * 0.85 + sim * 0.15
                if score > best_score:
                    best_score = score
                    best_i = i

            if best_i >= 0:
                return faces[best_i], best_i

            # Hold current target (and let persistence_sec / cropped Pose handle brief misses)
            # instead of immediately jumping to another person on a 1-frame flicker!
            return None, -1

        # 4. Unlocked initial acquisition: prefer face closest to upper-center stage area
        cx_ideal, cy_ideal = w * 0.5, h * 0.35
        best_i = max(
            range(len(faces)),
            key=lambda i: (faces[i][2] * faces[i][3]) / (1.0 + math.hypot((faces[i][0] + faces[i][2] / 2) - cx_ideal, (faces[i][1] + faces[i][3] / 2) - cy_ideal) / 150.0),
        )
        return faces[best_i], best_i

    def stop(self):
        self._running = False
        self._event.set()
        self.wait(2500)
