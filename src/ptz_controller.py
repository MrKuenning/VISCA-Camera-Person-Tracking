from dataclasses import dataclass
import queue
import threading
import time
from visca_over_ip import Camera


FRAMING_PRESETS = {
    "Head & Shoulders": 0.28,
    "Natural 2/3 (Speaker)": 1.0 / 3.0,
    "Wide Stage": 0.38,
}


class AsyncViscaCamera:
    """
    Non-blocking VISCA-over-IP wrapper.
    Coalesces rapid pantilt updates and optionally polls zoom position
    so pan/tilt speed can scale down when zoomed in.
    """

    def __init__(self, ip: str, port: int):
        self._cam = Camera(ip, port)
        self._lock = threading.Lock()
        self._pending_pt = None
        self._cmd_queue = queue.Queue()
        self._running = True
        self._zoom_norm = 0.0  # 0.0 (wide) -> 1.0 (telephoto)
        self._last_zoom_poll = 0.0
        self._zoom_poll_supported = True

        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()

    @property
    def zoom_normalized(self) -> float:
        return self._zoom_norm

    def _run(self):
        while self._running:
            pt = None
            with self._lock:
                if self._pending_pt is not None:
                    pt = self._pending_pt
                    self._pending_pt = None
            if pt is not None:
                try:
                    self._cam.pantilt(pan_speed=pt[0], tilt_speed=pt[1])
                except Exception as e:
                    print(f"VISCA pantilt error: {e}")

            # Poll zoom position once per second if supported
            now = time.time()
            if self._zoom_poll_supported and (now - self._last_zoom_poll) >= 1.0:
                self._last_zoom_poll = now
                try:
                    z = self._cam.get_zoom_position()
                    if isinstance(z, (int, float)):
                        # Sony VISCA zoom range is typically 0..16384 (0x4000)
                        self._zoom_norm = max(0.0, min(1.0, float(z) / 16384.0))
                except Exception:
                    self._zoom_poll_supported = False

            try:
                cmd, arg = self._cmd_queue.get(timeout=0.02)
                if cmd == "zoom":
                    self._cam.zoom(speed=arg)
                elif cmd == "home":
                    self._cam.pantilt_home()
                elif cmd == "preset":
                    self._cam.recall_preset(arg)
                elif cmd == "close":
                    self._running = False
                    try:
                        self._cam.pantilt(pan_speed=0, tilt_speed=0)
                    except Exception:
                        pass
                    self._cam.close_connection()
                    return
            except queue.Empty:
                continue
            except Exception as e:
                print(f"VISCA command error: {e}")

    def pantilt(self, pan_speed=0, tilt_speed=0):
        with self._lock:
            self._pending_pt = (int(pan_speed), int(tilt_speed))

    def zoom(self, speed=0):
        self._cmd_queue.put(("zoom", int(speed)))

    def pantilt_home(self):
        self._cmd_queue.put(("home", None))

    def recall_preset(self, preset_num: int):
        self._cmd_queue.put(("preset", int(preset_num)))

    def close_connection(self):
        with self._lock:
            self._pending_pt = (0, 0)
        self._cmd_queue.put(("close", None))
        self._worker.join(timeout=1.5)


@dataclass
class ControlDecision:
    pan_speed: int = 0
    tilt_speed: int = 0
    state: str = "IDLE"
    reason: str = "Waiting for stream"
    offset_x: float = 0.0
    offset_y: float = 0.0


class PTZController:
    """
    Smooth speaker-framing controller with:
    - Dual-zone hysteresis (outer trigger deadzone + inner settle zone)
    - PD-damped proportional speed + slew-rate limiting
    - Zoom-aware max speed scaling
    - Post-stop settle delay for RTSP latency
    """

    def __init__(self):
        self.camera: AsyncViscaCamera | None = None
        self.armed = False
        self.invert_camera = False
        self.zoom_aware = True

        self.max_speed = 5.0
        self.deadzone_ratio = 1.0 / 6.0   # 1/3 of frame total width/height
        self.settle_ratio = 0.045         # Inner settle zone half-size
        self.target_y_ratio = 1.0 / 3.0   # Natural 2/3-up framing

        self.settle_delay = 0.35
        self.command_interval = 0.08      # ~12.5 Hz VISCA update rate
        self.max_speed_step = 2           # Slew-rate limit per command tick
        self.min_confidence = 0.45

        # Coast & search when speaker walks off-screen
        self.search_on_lost = True
        self.search_duration = 1.8

        self._is_moving = False
        self._force_center = False
        self._cur_pan = 0
        self._cur_tilt = 0
        self._last_cmd_time = 0.0
        self._last_stop_time = 0.0
        self._last_active_pan = 0
        self._last_active_tilt = 0
        self._last_active_time = 0.0
        self._search_start_time: float | None = None
        self.last_decision = ControlDecision()

    def set_smoothness(self, level: int):
        """1 = snappy, 10 = extra smooth."""
        level = max(1, min(10, int(level)))
        self.settle_delay = 0.10 + level * 0.045
        self.max_speed_step = 3 if level <= 3 else (2 if level <= 7 else 1)

    def set_framing_preset(self, preset_name: str):
        if preset_name in FRAMING_PRESETS:
            self.target_y_ratio = FRAMING_PRESETS[preset_name]

    def request_center(self):
        self._force_center = True
        self._is_moving = True

    def stop_immediately(self):
        self._is_moving = False
        self._force_center = False
        self._cur_pan = 0
        self._cur_tilt = 0
        self._last_active_pan = 0
        self._last_active_tilt = 0
        self._search_start_time = None
        if self.camera is not None:
            self.camera.pantilt(pan_speed=0, tilt_speed=0)

    def compute_zones(self, frame_w: int, frame_h: int):
        cx = frame_w // 2
        ty = int(frame_h * self.target_y_ratio)
        ox = frame_w * self.deadzone_ratio
        oy = frame_h * self.deadzone_ratio
        ix = max(12.0, frame_w * self.settle_ratio)
        iy = max(10.0, frame_h * self.settle_ratio)

        outer_box = (int(cx - ox), int(ty - oy), int(ox * 2), int(oy * 2))
        inner_box = (int(cx - ix), int(ty - iy), int(ix * 2), int(iy * 2))
        return (cx, ty), outer_box, inner_box, ox, oy, ix, iy

    def _ramp(self, current: int, desired: int) -> int:
        if desired == 0:
            if current == 0:
                return 0
            step = min(abs(current), self.max_speed_step)
            return current - step if current > 0 else current + step
        diff = desired - current
        if abs(diff) <= self.max_speed_step:
            return desired
        return current + self.max_speed_step if diff > 0 else current - self.max_speed_step

    def _handle_lost_target(self, now: float, state: str, reason: str) -> ControlDecision:
        if self.search_on_lost and (self._last_active_pan != 0 or self._last_active_tilt != 0):
            if self._search_start_time is None and (now - self._last_active_time) <= 1.2:
                self._search_start_time = now

            if self._search_start_time is not None:
                elapsed = now - self._search_start_time
                if elapsed < self.search_duration:
                    self._is_moving = True
                    remaining = self.search_duration - elapsed
                    s_pan = 0 if self._last_active_pan == 0 else (
                        (1 if self._last_active_pan > 0 else -1) * max(1, int(round(abs(self._last_active_pan) * 0.6)))
                    )
                    s_tilt = 0 if self._last_active_tilt == 0 else (
                        (1 if self._last_active_tilt > 0 else -1) * max(1, int(round(abs(self._last_active_tilt) * 0.6)))
                    )
                    dec = ControlDecision(s_pan, s_tilt, "SEARCHING", f"Searching ({remaining:.1f}s)")
                    self.last_decision = dec
                    return dec

        self._is_moving = False
        self._force_center = False
        self._last_active_pan = 0
        self._last_active_tilt = 0
        self._search_start_time = None
        dec = ControlDecision(0, 0, state, reason)
        self.last_decision = dec
        return dec

    def evaluate(self, track_state, frame_shape) -> ControlDecision:
        h, w = frame_shape[:2]
        (tx, ty), _, _, ox, oy, ix, iy = self.compute_zones(w, h)
        now = time.time()

        if not track_state.has_target or track_state.anchor is None:
            return self._handle_lost_target(now, "NO_TARGET", "No speaker detected")

        if track_state.confidence < self.min_confidence:
            return self._handle_lost_target(now, "LOW_CONF", f"Low confidence ({track_state.confidence:.2f})")

        # Valid target acquired: cancel any active search coast
        self._search_start_time = None

        ax, ay = track_state.anchor
        vx, vy = track_state.velocity
        err_x = ax - tx
        err_y = ay - ty

        outside_outer = abs(err_x) > ox or abs(err_y) > oy
        inside_inner = abs(err_x) <= ix and abs(err_y) <= iy

        if not self._is_moving:
            if outside_outer or self._force_center:
                if not self._force_center and (now - self._last_stop_time) < self.settle_delay:
                    dec = ControlDecision(0, 0, "SETTLING", "Waiting for stream settle", err_x, err_y)
                    self.last_decision = dec
                    return dec
                self._is_moving = True
            else:
                self._last_active_pan = 0
                self._last_active_tilt = 0
                dec = ControlDecision(0, 0, "IN_ZONE", "In deadzone (holding)", err_x, err_y)
                self.last_decision = dec
                return dec

        if inside_inner:
            self._is_moving = False
            self._force_center = False
            self._last_stop_time = now
            self._last_active_pan = 0
            self._last_active_tilt = 0
            dec = ControlDecision(0, 0, "CENTERED", "Centered at target", err_x, err_y)
            self.last_decision = dec
            return dec

        # Zoom-aware speed cap (slows down smoothly when zoomed in)
        effective_max = self.max_speed
        if self.zoom_aware and self.camera is not None:
            z = self.camera.zoom_normalized
            effective_max = max(1.5, self.max_speed * (1.0 - 0.65 * z))

        # PD-style speed: proportional error + gentle velocity damping
        kd = 0.08
        adj_x = err_x + kd * vx
        adj_y = err_y + kd * vy

        desired_pan = 0
        desired_tilt = 0

        if abs(err_x) > ix:
            h_dir = 1 if adj_x > 0 else -1
            norm_x = min(1.0, abs(adj_x) / (ox * 2.2))
            desired_pan = h_dir * max(1, int(round(norm_x * effective_max)))

        if abs(err_y) > iy:
            v_dir = 1 if adj_y > 0 else -1
            norm_y = min(1.0, abs(adj_y) / (oy * 2.2))
            desired_tilt = v_dir * max(1, int(round(norm_y * effective_max)))
            desired_tilt = -desired_tilt
            if self.invert_camera:
                desired_tilt = -desired_tilt

        if desired_pan != 0 or desired_tilt != 0:
            self._last_active_pan = desired_pan
            self._last_active_tilt = desired_tilt
            self._last_active_time = now

        dec = ControlDecision(
            pan_speed=desired_pan,
            tilt_speed=desired_tilt,
            state="TRACKING",
            reason=f"Pan {desired_pan:+d}, Tilt {desired_tilt:+d}",
            offset_x=err_x,
            offset_y=err_y,
        )
        self.last_decision = dec
        return dec

    def step(self, track_state, frame_shape) -> ControlDecision:
        was_centering = self._force_center
        dec = self.evaluate(track_state, frame_shape)
        if (not self.armed and not was_centering and self._cur_pan == 0 and self._cur_tilt == 0) or self.camera is None:
            return dec

        now = time.time()
        if not self._is_moving:
            if self._cur_pan != 0 or self._cur_tilt != 0:
                self._cur_pan = 0
                self._cur_tilt = 0
                self.camera.pantilt(pan_speed=0, tilt_speed=0)
                self._last_cmd_time = now
            return dec

        if (now - self._last_cmd_time) < self.command_interval:
            return dec

        ramped_pan = self._ramp(self._cur_pan, dec.pan_speed)
        ramped_tilt = self._ramp(self._cur_tilt, dec.tilt_speed)

        if ramped_pan != self._cur_pan or ramped_tilt != self._cur_tilt:
            self.camera.pantilt(pan_speed=ramped_pan, tilt_speed=ramped_tilt)
            self._cur_pan = ramped_pan
            self._cur_tilt = ramped_tilt
            self._last_cmd_time = now

        return dec
