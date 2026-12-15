"""
VISCA PTZ Speaker Tracking Application (Built from Scratch)
- Low-latency RTSP ingest (VideoIngestThread)
- MediaPipe Pose / FaceDetection + 2D Kalman smoothing (VisionEngine)
- Dual-zone hysteresis, PD damping, slew-rate limiting & zoom-aware VISCA control (PTZController)
- PyQt6 operator UI with Preview-Before-Control HUD and Click-to-Lock
"""

import base64
import json
import os
import sys
import time
import cv2
import numpy as np
from PyQt6.QtCore import Qt, QByteArray, pyqtSignal
from PyQt6.QtGui import QIcon, QImage, QPixmap, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QLineEdit, QComboBox, QCheckBox, QSlider,
    QGroupBox, QGridLayout, QStatusBar, QMessageBox, QScrollArea,
    QToolButton
)

from camera_manager import CameraManager, CameraManagerDialog
from video_ingest import VideoIngestThread
from vision_tracker import VisionEngine, TrackState, HAS_MEDIAPIPE
from ptz_controller import AsyncViscaCamera, PTZController, FRAMING_PRESETS
from global_hotkeys import GlobalHotkeyManager


class ClickableVideoLabel(QLabel):
    """QLabel that converts mouse clicks on the letterboxed video into normalized (0..1) coordinates."""
    clicked_normalized = pyqtSignal(float, float)

    def __init__(self):
        super().__init__()
        self._frame_size = (0, 0)  # (w, h)

    def set_frame_size(self, w: int, h: int):
        self._frame_size = (w, h)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self._frame_size[0] > 0:
            fw, fh = self._frame_size
            lw, lh = self.width(), self.height()
            scale = min(lw / fw, lh / fh)
            disp_w, disp_h = fw * scale, fh * scale
            off_x = (lw - disp_w) / 2.0
            off_y = (lh - disp_h) / 2.0
            nx = (event.position().x() - off_x) / disp_w
            ny = (event.position().y() - off_y) / disp_h
            if 0.0 <= nx <= 1.0 and 0.0 <= ny <= 1.0:
                self.clicked_normalized.emit(nx, ny)
        super().mousePressEvent(event)


APP_VERSION = "2.2.0"


class SpeakerTrackingApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"VISCA Speaker Tracking v{APP_VERSION}")
        if getattr(sys, "frozen", False):
            base_dir = getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))
        else:
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        icon_path = os.path.join(base_dir, "assets", "app_icon.ico")
        if os.path.exists(icon_path):
            self.setWindowIcon(QIcon(icon_path))
        self.resize(1260, 840)

        self.camera_manager = CameraManager()
        self.ptz = PTZController()
        self.camera: AsyncViscaCamera | None = None
        self.video_thread: VideoIngestThread | None = None

        self.vision = VisionEngine()
        self.vision.track_updated.connect(self.on_track_updated)
        self.vision.start()

        self.latest_track = TrackState()
        self.latest_frame_shape = None
        self.preview_enabled = False
        self.show_grid = False
        self.show_perf = False
        self.show_deadzone = True
        self.show_settle_zone = True
        self.show_target_boxes = True
        self.show_motion_arrow = True
        self._normal_geometry = None

        self._fps_count = 0
        self._fps_t0 = time.time()
        self._current_fps = 0.0

        self._build_ui()
        self._build_shortcuts()

        self.hotkeys = GlobalHotkeyManager(QApplication.instance())
        self.hotkeys.hotkey_triggered.connect(self._on_global_hotkey)
        self._load_settings()
        self._load_selected_camera()
        if self.global_hk_check.isChecked():
            self.hotkeys.register_all()

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)

        # Video panel (left)
        self.video_group = QGroupBox("Live Feed (Click any face to select)")
        v_layout = QVBoxLayout(self.video_group)
        self.video_label = ClickableVideoLabel()
        self.video_label.setMinimumSize(640, 480)
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setStyleSheet("background-color: #111; border: 1px solid #444; color: #aaa;")
        self.video_label.clicked_normalized.connect(self._on_video_clicked)

        overlay_layout = QVBoxLayout(self.video_label)
        overlay_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.overlay_connect_btn = QPushButton("Connect")
        self.overlay_connect_btn.setMinimumSize(180, 42)
        self.overlay_connect_btn.setStyleSheet(
            "QPushButton { background-color: #1f5f8b; color: white; font-weight: bold; font-size: 13px; "
            "border-radius: 6px; padding: 8px 16px; border: 1px solid #3584ba; }"
            "QPushButton:hover { background-color: #2773a8; }"
        )
        self.overlay_connect_btn.clicked.connect(self.toggle_connection)
        overlay_layout.addWidget(self.overlay_connect_btn)

        v_layout.addWidget(self.video_label, 1)

        self.compact_bar = self._create_compact_bar()
        self.compact_bar.setVisible(False)
        v_layout.addWidget(self.compact_bar)
        root.addWidget(self.video_group, 3)

        # Control sidebar (right)
        sidebar = QWidget()
        s_layout = QVBoxLayout(sidebar)
        s_layout.setSpacing(8)
        s_layout.addWidget(self._create_connection_group())
        s_layout.addWidget(self._create_tracking_group())
        s_layout.addWidget(self._create_manual_group())
        s_layout.addWidget(self._create_advanced_group())
        s_layout.addStretch()

        self.sidebar_scroll = QScrollArea()
        self.sidebar_scroll.setWidget(sidebar)
        self.sidebar_scroll.setWidgetResizable(True)
        self.sidebar_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.sidebar_scroll.setMinimumWidth(330)
        self.sidebar_scroll.setMaximumWidth(420)
        root.addWidget(self.sidebar_scroll, 1)

        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.perf_label = QLabel("")
        self.perf_label.setVisible(False)
        self.status_bar.addPermanentWidget(self.perf_label)
        self.status_bar.showMessage("Ready — Select a camera and click Connect")

    def _build_shortcuts(self):
        QShortcut(QKeySequence(Qt.Key.Key_Space), self).activated.connect(self.emergency_stop)
        QShortcut(QKeySequence("C"), self).activated.connect(self.center_speaker)
        QShortcut(QKeySequence("P"), self).activated.connect(self.preview_btn.toggle)
        QShortcut(QKeySequence("T"), self).activated.connect(self.arm_btn.toggle)
        QShortcut(QKeySequence("N"), self).activated.connect(self.cycle_next_face)

    # ---------------- UI Groups ----------------

    def _create_connection_group(self):
        group = QGroupBox("Camera")
        layout = QVBoxLayout(group)

        row1 = QHBoxLayout()
        self.camera_combo = QComboBox()
        self.camera_combo.addItems([c["name"] for c in self.camera_manager.cameras])
        self.camera_combo.currentIndexChanged.connect(self._load_selected_camera)
        row1.addWidget(self.camera_combo, 2)

        manage_btn = QPushButton("Manage")
        manage_btn.clicked.connect(self.open_camera_manager)
        row1.addWidget(manage_btn, 1)
        layout.addLayout(row1)

        btn_row = QHBoxLayout()
        self.connect_btn = QPushButton("Connect")
        self.connect_btn.setMinimumHeight(34)
        self.connect_btn.clicked.connect(self.toggle_connection)
        btn_row.addWidget(self.connect_btn, 2)

        self.cam_dot = QLabel("Cam ●")
        self.cam_dot.setStyleSheet("color: #d33; font-size: 12px;")
        self.stream_dot = QLabel("Stream ●")
        self.stream_dot.setStyleSheet("color: #d33; font-size: 12px;")
        btn_row.addWidget(self.cam_dot)
        btn_row.addWidget(self.stream_dot)
        layout.addLayout(btn_row)

        win_row = QHBoxLayout()
        self.always_on_top_check = QCheckBox("Always on Top")
        self.always_on_top_check.toggled.connect(self._toggle_always_on_top)
        win_row.addWidget(self.always_on_top_check)

        self.compact_btn = QPushButton("Compact Mode")
        self.compact_btn.clicked.connect(lambda: self.set_compact_mode(True))
        win_row.addWidget(self.compact_btn)
        layout.addLayout(win_row)

        return group

    def _create_compact_bar(self):
        """Slim control bar shown below the small video preview in Compact Mode."""
        bar = QWidget()
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(2, 4, 2, 2)
        layout.setSpacing(4)

        self.compact_preview_btn = QPushButton("Preview (P)")
        self.compact_preview_btn.setCheckable(True)
        self.compact_preview_btn.setStyleSheet(
            "QPushButton:checked { background-color: #1a5f7a; color: white; font-weight: bold; }"
        )
        self.compact_preview_btn.clicked.connect(lambda: self.preview_btn.toggle())
        layout.addWidget(self.compact_preview_btn)

        self.compact_arm_btn = QPushButton("Control (T)")
        self.compact_arm_btn.setCheckable(True)
        self.compact_arm_btn.setStyleSheet(
            "QPushButton:checked { background-color: #1f7a3d; color: white; font-weight: bold; }"
        )
        self.compact_arm_btn.clicked.connect(lambda: self.arm_btn.toggle())
        layout.addWidget(self.compact_arm_btn)

        center_btn = QPushButton("Center (C)")
        center_btn.clicked.connect(self.center_speaker)
        layout.addWidget(center_btn)

        stop_btn = QPushButton("Stop (Space)")
        stop_btn.clicked.connect(self.emergency_stop)
        layout.addWidget(stop_btn)

        p1_btn = QPushButton("#1")
        p1_btn.setToolTip("Recall Camera Preset #1")
        p1_btn.clicked.connect(lambda: self._recall_preset(1))
        layout.addWidget(p1_btn)

        expand_btn = QPushButton("Full")
        expand_btn.setToolTip("Return to full window")
        expand_btn.clicked.connect(lambda: self.set_compact_mode(False))
        layout.addWidget(expand_btn)

        for b in (self.compact_preview_btn, self.compact_arm_btn, center_btn, stop_btn, p1_btn, expand_btn):
            b.setMinimumWidth(40)

        return bar

    def _create_tracking_group(self):
        group = QGroupBox("Speaker Tracking")
        layout = QVBoxLayout(group)

        self.preview_btn = QPushButton("Preview Tracking (P)")
        self.preview_btn.setCheckable(True)
        self.preview_btn.setMinimumHeight(34)
        self.preview_btn.setToolTip("Visualize target, deadzone, and planned camera moves without moving the camera")
        self.preview_btn.setStyleSheet(
            "QPushButton { font-weight: bold; font-size: 12px; padding: 4px; }"
            "QPushButton:checked { background-color: #1a5f7a; color: white; border: 1px solid #2980a3; border-radius: 4px; }"
        )
        self.preview_btn.toggled.connect(self._on_preview_toggled)
        layout.addWidget(self.preview_btn)

        self.arm_btn = QPushButton("Enable Camera Control (T)")
        self.arm_btn.setCheckable(True)
        self.arm_btn.setMinimumHeight(44)
        self.arm_btn.setStyleSheet(
            "QPushButton { font-weight: bold; font-size: 13px; padding: 6px; }"
            "QPushButton:checked { background-color: #1f7a3d; color: white; border: 1px solid #2ca050; border-radius: 4px; }"
        )
        self.arm_btn.toggled.connect(self._on_arm_toggled)
        layout.addWidget(self.arm_btn)

        action_row = QHBoxLayout()
        center_btn = QPushButton("Center Speaker (C)")
        center_btn.clicked.connect(self.center_speaker)
        stop_btn = QPushButton("Stop (Space)")
        stop_btn.clicked.connect(self.emergency_stop)
        action_row.addWidget(center_btn)
        action_row.addWidget(stop_btn)
        layout.addLayout(action_row)

        next_face_btn = QPushButton("Next Face (N)")
        next_face_btn.setToolTip("Cycle through detected faces left-to-right")
        next_face_btn.clicked.connect(self.cycle_next_face)
        layout.addWidget(next_face_btn)

        # Collapsible Tracking Settings box
        self.ts_btn = QToolButton()
        self.ts_btn.setText("Tracking Settings")
        self.ts_btn.setCheckable(True)
        self.ts_btn.setArrowType(Qt.ArrowType.RightArrow)
        self.ts_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.ts_btn.toggled.connect(self._toggle_tracking_settings)
        layout.addWidget(self.ts_btn)

        self.ts_panel = QGroupBox()
        ts_layout = QVBoxLayout(self.ts_panel)

        self.search_check = QCheckBox("Search Briefly When Lost")
        self.search_check.setChecked(True)
        self.search_check.setToolTip("Continue panning gently for ~1.8s in the last direction if the speaker walks off-screen")
        self.search_check.toggled.connect(lambda v: setattr(self.ptz, "search_on_lost", v))
        ts_layout.addWidget(self.search_check)

        frame_row = QHBoxLayout()
        frame_row.addWidget(QLabel("Framing:"))
        self.framing_combo = QComboBox()
        self.framing_combo.addItems(list(FRAMING_PRESETS.keys()))
        self.framing_combo.setCurrentText("Natural 2/3 (Speaker)")
        self.framing_combo.currentTextChanged.connect(self.ptz.set_framing_preset)
        frame_row.addWidget(self.framing_combo, 1)
        ts_layout.addLayout(frame_row)

        spd_row = QHBoxLayout()
        spd_row.addWidget(QLabel("Max Speed:"))
        self.speed_slider = QSlider(Qt.Orientation.Horizontal)
        self.speed_slider.setRange(10, 100)
        self.speed_slider.setValue(50)
        self.speed_slider.valueChanged.connect(self._on_speed_changed)
        spd_row.addWidget(self.speed_slider)
        self.speed_lbl = QLabel("5.0")
        self.speed_lbl.setMinimumWidth(28)
        spd_row.addWidget(self.speed_lbl)
        ts_layout.addLayout(spd_row)

        sm_row = QHBoxLayout()
        sm_row.addWidget(QLabel("Smoothness:"))
        self.smooth_slider = QSlider(Qt.Orientation.Horizontal)
        self.smooth_slider.setRange(1, 10)
        self.smooth_slider.setValue(6)
        self.smooth_slider.valueChanged.connect(self._on_smoothness_changed)
        sm_row.addWidget(self.smooth_slider)
        self.smooth_lbl = QLabel("6")
        self.smooth_lbl.setMinimumWidth(28)
        sm_row.addWidget(self.smooth_lbl)
        ts_layout.addLayout(sm_row)

        # Preview box visibility toggles
        vis_grid = QGridLayout()
        vis_grid.setSpacing(4)
        self.dz_vis_check = QCheckBox("Deadzone")
        self.dz_vis_check.setChecked(True)
        self.dz_vis_check.toggled.connect(lambda v: setattr(self, "show_deadzone", v))
        self.sz_vis_check = QCheckBox("Settle Zone")
        self.sz_vis_check.setChecked(True)
        self.sz_vis_check.toggled.connect(lambda v: setattr(self, "show_settle_zone", v))
        self.tb_vis_check = QCheckBox("Face/Body Boxes")
        self.tb_vis_check.setChecked(True)
        self.tb_vis_check.toggled.connect(lambda v: setattr(self, "show_target_boxes", v))
        self.ar_vis_check = QCheckBox("Target Arrow")
        self.ar_vis_check.setChecked(True)
        self.ar_vis_check.toggled.connect(lambda v: setattr(self, "show_motion_arrow", v))
        vis_grid.addWidget(self.dz_vis_check, 0, 0)
        vis_grid.addWidget(self.sz_vis_check, 0, 1)
        vis_grid.addWidget(self.tb_vis_check, 1, 0)
        vis_grid.addWidget(self.ar_vis_check, 1, 1)
        ts_layout.addLayout(vis_grid)

        self.ts_panel.setVisible(False)
        layout.addWidget(self.ts_panel)

        return group

    def _toggle_tracking_settings(self, checked):
        self.ts_panel.setVisible(checked)
        self.ts_btn.setArrowType(Qt.ArrowType.DownArrow if checked else Qt.ArrowType.RightArrow)

    def _create_manual_group(self):
        group = QGroupBox("Manual PTZ & Presets")
        layout = QVBoxLayout(group)

        top = QHBoxLayout()
        pad = QGridLayout()
        pad.setSpacing(2)
        dirs = [
            ("↖", (-1, 1), 0, 0), ("↑", (0, 1), 0, 1), ("↗", (1, 1), 0, 2),
            ("←", (-1, 0), 1, 0), ("■", (0, 0), 1, 1), ("→", (1, 0), 1, 2),
            ("↙", (-1, -1), 2, 0), ("↓", (0, -1), 2, 1), ("↘", (1, -1), 2, 2),
        ]
        for label, (px, py), r, c in dirs:
            btn = QPushButton(label)
            btn.setFixedSize(36, 36)
            if px == 0 and py == 0:
                btn.clicked.connect(self._manual_stop)
            else:
                btn.pressed.connect(lambda x=px, y=py: self._manual_move(x, y))
                btn.released.connect(self._manual_stop)
            pad.addWidget(btn, r, c)
        top.addLayout(pad)

        zoom_col = QVBoxLayout()
        zi = QPushButton("Zoom In")
        zi.pressed.connect(lambda: self._manual_zoom(3))
        zi.released.connect(lambda: self._manual_zoom(0))
        zo = QPushButton("Zoom Out")
        zo.pressed.connect(lambda: self._manual_zoom(-3))
        zo.released.connect(lambda: self._manual_zoom(0))
        hm = QPushButton("Home")
        hm.clicked.connect(self._manual_home)
        zoom_col.addWidget(zi)
        zoom_col.addWidget(zo)
        zoom_col.addWidget(hm)
        top.addLayout(zoom_col)
        layout.addLayout(top)

        preset_grid = QGridLayout()
        preset_grid.setSpacing(4)
        preset_grid.addWidget(QLabel("Presets:"), 0, 0)
        for p_num in range(1, 7):
            pb = QPushButton(f"#{p_num}")
            pb.clicked.connect(lambda _, n=p_num: self._recall_preset(n))
            row = (p_num - 1) // 3
            col = 1 + ((p_num - 1) % 3)
            preset_grid.addWidget(pb, row, col)
        layout.addLayout(preset_grid)

        return group

    def _create_advanced_group(self):
        container = QWidget()
        c_layout = QVBoxLayout(container)
        c_layout.setContentsMargins(0, 0, 0, 0)

        self.adv_btn = QToolButton()
        self.adv_btn.setText("Advanced Settings")
        self.adv_btn.setCheckable(True)
        self.adv_btn.setArrowType(Qt.ArrowType.RightArrow)
        self.adv_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.adv_btn.toggled.connect(self._toggle_advanced)
        c_layout.addWidget(self.adv_btn)

        self.adv_panel = QGroupBox()
        a_layout = QVBoxLayout(self.adv_panel)

        det_row = QHBoxLayout()
        det_row.addWidget(QLabel("Detector:"))
        self.detector_combo = QComboBox()
        if HAS_MEDIAPIPE:
            self.detector_combo.addItems(["MediaPipe Face+Pose", "MediaPipe Face", "MediaPipe Pose", "OpenCV Haar"])
        else:
            self.detector_combo.addItems(["OpenCV Haar"])
        self.detector_combo.currentTextChanged.connect(self._on_detector_changed)
        det_row.addWidget(self.detector_combo, 1)
        a_layout.addLayout(det_row)

        self.zoom_scale_check = QCheckBox("Zoom-Aware Speed Scaling")
        self.zoom_scale_check.setChecked(True)
        self.zoom_scale_check.toggled.connect(lambda v: setattr(self.ptz, "zoom_aware", v))
        a_layout.addWidget(self.zoom_scale_check)

        dz_row = QHBoxLayout()
        dz_row.addWidget(QLabel("Deadzone:"))
        self.dz_slider = QSlider(Qt.Orientation.Horizontal)
        self.dz_slider.setRange(15, 45)  # % of frame width/height (33% = center thirds)
        self.dz_slider.setValue(33)
        self.dz_slider.valueChanged.connect(self._on_deadzone_changed)
        dz_row.addWidget(self.dz_slider)
        self.dz_lbl = QLabel("33%")
        dz_row.addWidget(self.dz_lbl)
        a_layout.addLayout(dz_row)

        self.grid_check = QCheckBox("Show Rule-of-Thirds Grid")
        self.grid_check.toggled.connect(lambda v: setattr(self, "show_grid", v))
        a_layout.addWidget(self.grid_check)

        self.perf_check = QCheckBox("Show Performance Info")
        self.perf_check.toggled.connect(self._on_perf_toggled)
        a_layout.addWidget(self.perf_check)

        self.global_hk_check = QCheckBox("Global Hotkeys (Stream Deck)")
        self.global_hk_check.setChecked(True)
        self.global_hk_check.setToolTip(
            "Ctrl+Alt+P (Preview) | Ctrl+Alt+T (Control) | Ctrl+Alt+C (Center)\n"
            "Ctrl+Alt+S (Stop) | Ctrl+Alt+M (Compact) | Ctrl+Alt+N (Next Face)\n"
            "Ctrl+Alt+1..6 (Presets) | Ctrl+Alt+Shift+1..3 (Cam 1-3) | Ctrl+Alt+D (Disconnect)"
        )
        self.global_hk_check.toggled.connect(self._on_global_hk_toggled)
        a_layout.addWidget(self.global_hk_check)

        hk_hint = QLabel("Stream Deck: Ctrl+Alt+P/T/C/S/M/N/D/1-6, +Shift+1-3")
        hk_hint.setStyleSheet("color: #888; font-size: 11px;")
        a_layout.addWidget(hk_hint)

        self.adv_panel.setVisible(False)
        c_layout.addWidget(self.adv_panel)
        return container

    def _toggle_advanced(self, checked):
        self.adv_panel.setVisible(checked)
        self.adv_btn.setArrowType(Qt.ArrowType.DownArrow if checked else Qt.ArrowType.RightArrow)

    # ---------------- Camera & Stream Actions ----------------

    def _load_selected_camera(self):
        idx = self.camera_combo.currentIndex()
        if 0 <= idx < len(self.camera_manager.cameras):
            self.selected_camera = self.camera_manager.cameras[idx]
            self.ptz.invert_camera = bool(self.selected_camera.get("inverted", False))
            self.overlay_connect_btn.setText(f"Connect ({self.selected_camera['name']})")
        else:
            self.selected_camera = None
            self.overlay_connect_btn.setText("Connect")

    def open_camera_manager(self):
        dlg = CameraManagerDialog(self, self.camera_manager)
        dlg.exec()
        cur = self.camera_combo.currentText()
        self.camera_combo.clear()
        self.camera_combo.addItems([c["name"] for c in self.camera_manager.cameras])
        idx = self.camera_combo.findText(cur)
        if idx >= 0:
            self.camera_combo.setCurrentIndex(idx)
        self._load_selected_camera()

    def toggle_connection(self):
        """Connect or disconnect both VISCA camera and RTSP stream for the selected camera."""
        if self.camera is not None or self.video_thread is not None:
            self._disconnect_all()
            return

        cam = getattr(self, "selected_camera", None)
        if not cam:
            QMessageBox.warning(self, "No Camera", "Please add and select a camera in Manage.")
            return

        ip = cam.get("ip", "").strip()
        port = int(cam.get("control_port", 52381))
        url = cam.get("stream_url", "").strip()
        self.ptz.invert_camera = bool(cam.get("inverted", False))

        errors = []
        # Connect VISCA camera
        if ip:
            try:
                self.camera = AsyncViscaCamera(ip, port)
                self.ptz.camera = self.camera
                self.cam_dot.setStyleSheet("color: #2c2; font-size: 12px;")
            except Exception as e:
                errors.append(f"VISCA ({ip}:{port}): {e}")
        else:
            errors.append("Missing VISCA IP in Camera Manager.")

        # Connect RTSP stream
        if url:
            self.video_thread = VideoIngestThread(url)
            self.video_thread.frame_ready.connect(self.on_frame_received)
            self.video_thread.error_occurred.connect(self._on_stream_error)
            self.video_thread.status_changed.connect(self.status_bar.showMessage)
            self.video_thread.start()
            self.stream_dot.setStyleSheet("color: #2c2; font-size: 12px;")
        else:
            errors.append("Missing RTSP URL in Camera Manager.")

        if self.camera is not None or self.video_thread is not None:
            self.connect_btn.setText("Disconnect")
            self.overlay_connect_btn.setVisible(False)
            self.status_bar.showMessage(f"Connected to {cam['name']}")

        if errors:
            QMessageBox.warning(self, "Connection Warning", "\n".join(errors))

    def _disconnect_all(self):
        self.arm_btn.setChecked(False)
        if self.camera is not None:
            self.ptz.camera = None
            self.camera.close_connection()
            self.camera = None
        if self.video_thread is not None:
            self.video_thread.stop()
            self.video_thread = None
        self.cam_dot.setStyleSheet("color: #d33; font-size: 12px;")
        self.stream_dot.setStyleSheet("color: #d33; font-size: 12px;")
        self.connect_btn.setText("Connect")
        self.video_label.clear()
        self.overlay_connect_btn.setVisible(True)
        self.status_bar.showMessage("Disconnected")

    def _on_stream_error(self, msg):
        QMessageBox.critical(self, "Stream Error", msg)
        if self.video_thread is not None:
            self.video_thread.stop()
            self.video_thread = None
            self.stream_dot.setStyleSheet("color: #d33; font-size: 12px;")
            self.video_label.clear()
            self.overlay_connect_btn.setVisible(True)
            if self.camera is None:
                self.connect_btn.setText("Connect")

    # ---------------- Tracking & Video Loop ----------------

    def on_track_updated(self, state: TrackState):
        self.latest_track = state

    def on_frame_received(self, frame_bgr: np.ndarray):
        self.latest_frame_shape = frame_bgr.shape
        h, w = frame_bgr.shape[:2]
        self.video_label.set_frame_size(w, h)

        if self.preview_enabled or self.ptz.armed or self.ptz._force_center:
            self.vision.submit_frame(frame_bgr)
            decision = self.ptz.step(self.latest_track, frame_bgr.shape)
        else:
            decision = self.ptz.last_decision

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        if self.preview_enabled:
            self._draw_hud(frame_rgb, decision)

        self._fps_count += 1
        elapsed = time.time() - self._fps_t0
        if elapsed >= 1.0:
            self._current_fps = self._fps_count / elapsed
            if self.show_perf:
                perf_text = (
                    f"Video: {self._current_fps:.1f} FPS | "
                    f"{self.latest_track.detector_name}: {self.latest_track.inference_ms:.1f} ms"
                )
                self.perf_label.setText(perf_text)
            self._fps_count = 0
            self._fps_t0 = time.time()

        if self.show_perf:
            perf_hud = (
                f"FPS: {self._current_fps:.1f} | "
                f"{self.latest_track.detector_name}: {self.latest_track.inference_ms:.1f} ms"
            )
            cv2.putText(frame_rgb, perf_hud, (12, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 240, 255), 1)

        q_img = QImage(frame_rgb.data, w, h, w * 3, QImage.Format.Format_RGB888)
        pix = QPixmap.fromImage(q_img).scaled(
            self.video_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )
        self.video_label.setPixmap(pix)

    def _draw_hud(self, frame: np.ndarray, dec):
        h, w = frame.shape[:2]
        # Keep on-screen line thickness consistent (~1-2px) regardless of window size
        scale_ratio = w / max(1, self.video_label.width())
        t = max(1, min(4, int(round(scale_ratio))))
        if self.show_grid:
            for r in (1, 2):
                cv2.line(frame, (0, h * r // 3), (w, h * r // 3), (110, 110, 110), t)
                cv2.line(frame, (w * r // 3, 0), (w * r // 3, h), (110, 110, 110), t)

        target_pt, outer_box, inner_box, *_ = self.ptz.compute_zones(w, h)
        ox, oy, ow, oh = outer_box
        ix, iy, iw, ih = inner_box
        if self.show_deadzone:
            cv2.rectangle(frame, (ox, oy), (ox + ow, oy + oh), (145, 145, 145), t)
        if self.show_settle_zone:
            cv2.rectangle(frame, (ix, iy), (ix + iw, iy + ih), (185, 185, 185), t)
            cv2.drawMarker(frame, target_pt, (185, 185, 185), cv2.MARKER_CROSS, 16, t)

        st = self.latest_track
        if self.show_target_boxes:
            # Subtle boxes around all other detected faces so they can be clicked
            for (fx, fy, fw, fh) in st.all_faces:
                if st.head_box is not None:
                    hx, hy, hw, hh = st.head_box
                    fcx, fcy = fx + fw / 2.0, fy + fh / 2.0
                    hcx, hcy = hx + hw / 2.0, hy + hh / 2.0
                    if abs(fcx - hcx) < max(hw, fw) * 0.7 and abs(fcy - hcy) < max(hh, fh) * 0.7:
                        continue
                cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), (195, 195, 195), max(1, t))
            if st.torso_box:
                bx, by, bw, bh = st.torso_box
                cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (40, 110, 255), t)
            if st.head_box:
                hx, hy, hw, hh = st.head_box
                cv2.rectangle(frame, (hx, hy), (hx + hw, hy + hh), (0, 255, 0), max(2, t + 1))
        if st.has_target and st.anchor and self.show_motion_arrow:
            ax, ay = int(st.anchor[0]), int(st.anchor[1])
            cv2.circle(frame, (ax, ay), t + 3, (0, 255, 0), -1)
            cv2.arrowedLine(frame, (ax, ay), target_pt, (0, 255, 255), t, tipLength=0.18)

        prefix = "TRACKING" if self.ptz.armed else "PREVIEW"
        color = (0, 255, 0) if dec.state in ("IN_ZONE", "CENTERED") else (255, 220, 0)
        if dec.state == "SEARCHING":
            color = (0, 220, 255)
        elif dec.state in ("NO_TARGET", "LOW_CONF"):
            color = (255, 80, 80)
        cv2.putText(frame, f"{prefix}: {dec.reason}", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    # ---------------- Tracking Settings Handlers ----------------

    def _on_preview_toggled(self, checked):
        self.preview_enabled = checked
        self.preview_btn.setText("Preview Tracking ACTIVE (P)" if checked else "Preview Tracking (P)")
        self.compact_preview_btn.blockSignals(True)
        self.compact_preview_btn.setChecked(checked)
        self.compact_preview_btn.blockSignals(False)

    def _on_arm_toggled(self, checked):
        if checked:
            if self.camera is None:
                QMessageBox.warning(self, "Camera Required", "Connect the camera first.")
                self.arm_btn.setChecked(False)
                return
            if self.video_thread is None:
                QMessageBox.warning(self, "Stream Required", "Connect the video stream first.")
                self.arm_btn.setChecked(False)
                return
            self.ptz.armed = True
            self.arm_btn.setText("Camera Control ACTIVE (T)")
            self.status_bar.showMessage("Camera tracking ARMED")
        else:
            self.ptz.armed = False
            self.ptz.stop_immediately()
            self.arm_btn.setText("Enable Camera Control (T)")
            self.status_bar.showMessage("Camera tracking disarmed — camera stopped")

        self.compact_arm_btn.blockSignals(True)
        self.compact_arm_btn.setChecked(self.ptz.armed)
        self.compact_arm_btn.blockSignals(False)

    def _toggle_always_on_top(self, checked):
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, checked)
        self.show()

    def set_compact_mode(self, enabled: bool):
        if enabled:
            self._normal_geometry = self.saveGeometry()
            self.sidebar_scroll.setVisible(False)
            self.status_bar.setVisible(False)
            self.video_group.setTitle("")
            self.video_label.setMinimumSize(260, 150)
            self.compact_bar.setVisible(True)
            self.resize(540, 380)
        else:
            self.compact_bar.setVisible(False)
            self.sidebar_scroll.setVisible(True)
            self.status_bar.setVisible(True)
            self.video_group.setTitle("Live Feed (Click a speaker in Face mode to lock)")
            self.video_label.setMinimumSize(640, 480)
            if self._normal_geometry is not None:
                self.restoreGeometry(self._normal_geometry)
            else:
                self.resize(1260, 840)

    def _on_global_hk_toggled(self, checked):
        if checked:
            failed = self.hotkeys.register_all()
            if failed:
                self.status_bar.showMessage(f"Some global hotkeys failed: {', '.join(failed)}")
            else:
                self.status_bar.showMessage("Global hotkeys enabled (Ctrl+Alt + P/T/C/S/M/1-6)")
        else:
            self.hotkeys.unregister_all()
            self.status_bar.showMessage("Global hotkeys disabled")

    def connect_camera_by_index(self, index: int):
        """Switch to and connect the camera at the given 0-based index."""
        if not (0 <= index < self.camera_combo.count()):
            self.status_bar.showMessage(f"Camera #{index + 1} not found")
            return
        if self.camera is not None or self.video_thread is not None:
            self._disconnect_all()
        self.camera_combo.setCurrentIndex(index)
        self.toggle_connection()

    def _on_global_hotkey(self, action: str):
        if action == "preview":
            self.preview_btn.toggle()
        elif action == "control":
            self.arm_btn.toggle()
        elif action == "center":
            self.center_speaker()
        elif action == "stop":
            self.emergency_stop()
        elif action == "compact":
            self.set_compact_mode(self.sidebar_scroll.isVisible())
        elif action == "next_face":
            self.cycle_next_face()
        elif action == "disconnect":
            self._disconnect_all()
        elif action.startswith("cam_"):
            idx = int(action.split("_")[1]) - 1
            self.connect_camera_by_index(idx)
        elif action.startswith("preset_"):
            num = int(action.split("_")[1])
            self._recall_preset(num)

    def center_speaker(self):
        if self.camera is None:
            self.status_bar.showMessage("Connect camera first to center speaker")
            return
        if not self.latest_track.has_target:
            self.status_bar.showMessage("No speaker detected to center")
            return
        self.ptz.request_center()
        self.status_bar.showMessage("Centering speaker...")

    def emergency_stop(self):
        self.arm_btn.setChecked(False)
        self.ptz.stop_immediately()
        self.status_bar.showMessage("EMERGENCY STOP — Camera halted")

    def _on_perf_toggled(self, checked):
        self.show_perf = checked
        self.perf_label.setVisible(checked)
        if checked:
            self.perf_label.setText(
                f"Video: {self._current_fps:.1f} FPS | "
                f"{self.latest_track.detector_name}: {self.latest_track.inference_ms:.1f} ms"
            )
        else:
            self.perf_label.setText("")

    def _on_speed_changed(self, val):
        spd = val / 10.0
        self.ptz.max_speed = spd
        self.speed_lbl.setText(f"{spd:.1f}")

    def _on_smoothness_changed(self, val):
        self.smooth_lbl.setText(str(val))
        self.vision.set_smoothness(val)
        self.ptz.set_smoothness(val)

    def _on_deadzone_changed(self, val):
        self.dz_lbl.setText(f"{val}%")
        self.ptz.deadzone_ratio = (val / 100.0) / 2.0

    def _on_invert_changed(self, _):
        self.ptz.invert_camera = self.invert_check.isChecked()

    def _on_detector_changed(self, text):
        if "Face+Pose" in text:
            self.vision.set_mode("hybrid")
        elif "Pose" in text:
            self.vision.set_mode("pose")
        elif "Face" in text:
            self.vision.set_mode("face")
        else:
            self.vision.set_mode("haar")

    def cycle_next_face(self):
        self.vision.cycle_next_face()
        self.status_bar.showMessage("Cycled to next detected face")

    def _on_video_clicked(self, nx, ny):
        self.vision.set_preferred_point(nx, ny)
        self.status_bar.showMessage("Selected face at clicked position")

    # ---------------- Manual PTZ ----------------

    def _manual_move(self, px, py):
        if self.camera is None:
            return
        spd = max(1, int(round(self.ptz.max_speed)))
        tilt = py * spd
        if self.ptz.invert_camera:
            tilt = -tilt
        self.camera.pantilt(pan_speed=px * spd, tilt_speed=tilt)

    def _manual_stop(self):
        if self.camera is not None:
            self.camera.pantilt(pan_speed=0, tilt_speed=0)

    def _manual_zoom(self, speed):
        if self.camera is not None:
            self.camera.zoom(speed=speed)

    def _manual_home(self):
        if self.camera is not None:
            self.camera.pantilt_home()

    def _recall_preset(self, num):
        if self.camera is not None:
            self.arm_btn.setChecked(False)
            # VISCA presets are 0-indexed (Preset #1 on camera = index 0)
            self.camera.recall_preset(num - 1)
            self.status_bar.showMessage(f"Recalled camera preset #{num}")

    # ---------------- Settings Persistence & Cleanup ----------------

    def _settings_path(self) -> str:
        if getattr(sys, "frozen", False):
            root = os.path.dirname(sys.executable)
        else:
            root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        return os.path.join(root, "settings.json")

    def _load_settings(self):
        path = self._settings_path()
        if not os.path.exists(path):
            return
        try:
            with open(path, "r", encoding="utf-8") as f:
                s = json.load(f)
        except Exception as e:
            print(f"Failed to load settings.json: {e}")
            return

        cam_name = s.get("selected_camera")
        if cam_name:
            idx = self.camera_combo.findText(cam_name)
            if idx >= 0:
                self.camera_combo.setCurrentIndex(idx)

        self.search_check.setChecked(bool(s.get("search_on_lost", True)))
        framing = s.get("framing_preset")
        if framing and self.framing_combo.findText(framing) >= 0:
            self.framing_combo.setCurrentText(framing)
        self.speed_slider.setValue(int(s.get("max_speed", 50)))
        self.smooth_slider.setValue(int(s.get("smoothness", 6)))

        self.dz_vis_check.setChecked(bool(s.get("show_deadzone", True)))
        self.sz_vis_check.setChecked(bool(s.get("show_settle_zone", True)))
        self.tb_vis_check.setChecked(bool(s.get("show_target_boxes", True)))
        self.ar_vis_check.setChecked(bool(s.get("show_motion_arrow", True)))

        det = s.get("detector")
        if det and self.detector_combo.findText(det) >= 0:
            self.detector_combo.setCurrentText(det)
        self.zoom_scale_check.setChecked(bool(s.get("zoom_aware", True)))
        self.dz_slider.setValue(int(s.get("deadzone_pct", 33)))
        self.grid_check.setChecked(bool(s.get("show_grid", False)))
        self.perf_check.setChecked(bool(s.get("show_perf", False)))
        self.global_hk_check.blockSignals(True)
        self.global_hk_check.setChecked(bool(s.get("global_hotkeys", True)))
        self.global_hk_check.blockSignals(False)

        if s.get("always_on_top", False):
            self.always_on_top_check.setChecked(True)

        geom_b64 = s.get("window_geometry")
        if geom_b64:
            try:
                self.restoreGeometry(QByteArray.fromBase64(geom_b64.encode("ascii")))
            except Exception:
                pass

        if s.get("preview_enabled", False):
            self.preview_btn.setChecked(True)

        if s.get("compact_mode", False):
            self.set_compact_mode(True)

    def _save_settings(self):
        in_compact = not self.sidebar_scroll.isVisible()
        geom_bytes = self._normal_geometry if (in_compact and self._normal_geometry is not None) else self.saveGeometry()
        geom_b64 = bytes(geom_bytes.toBase64()).decode("ascii") if geom_bytes is not None else ""

        data = {
            "selected_camera": self.camera_combo.currentText(),
            "always_on_top": self.always_on_top_check.isChecked(),
            "compact_mode": in_compact,
            "preview_enabled": self.preview_btn.isChecked(),
            "window_geometry": geom_b64,
            "search_on_lost": self.search_check.isChecked(),
            "framing_preset": self.framing_combo.currentText(),
            "max_speed": self.speed_slider.value(),
            "smoothness": self.smooth_slider.value(),
            "show_deadzone": self.dz_vis_check.isChecked(),
            "show_settle_zone": self.sz_vis_check.isChecked(),
            "show_target_boxes": self.tb_vis_check.isChecked(),
            "show_motion_arrow": self.ar_vis_check.isChecked(),
            "detector": self.detector_combo.currentText(),
            "zoom_aware": self.zoom_scale_check.isChecked(),
            "deadzone_pct": self.dz_slider.value(),
            "show_grid": self.grid_check.isChecked(),
            "show_perf": self.perf_check.isChecked(),
            "global_hotkeys": self.global_hk_check.isChecked(),
        }
        try:
            with open(self._settings_path(), "w", encoding="utf-8") as f:
                json.dump(data, f, indent=4)
        except Exception as e:
            print(f"Failed to save settings.json: {e}")

    def closeEvent(self, event):
        self._save_settings()
        self.hotkeys.unregister_all()
        self.ptz.armed = False
        self.ptz.stop_immediately()
        if self.video_thread is not None:
            self.video_thread.stop()
        self.vision.stop()
        if self.camera is not None:
            self.camera.close_connection()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = SpeakerTrackingApp()
    win.show()
    sys.exit(app.exec())
