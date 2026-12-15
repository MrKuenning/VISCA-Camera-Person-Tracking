# Changelog

## [2.2.0] - 2026-12-15

Multi-face selection, smoother hybrid tracking, Stream Deck global hotkeys, session persistence, and cross-platform scripts.

### Added
* **Multi-Face Selection & Hybrid Pose+Face Tracking (`src/vision_tracker.py`, `src/app.py`):**
  * **MediaPipe Face+Pose** (`hybrid`, new default): detects all faces on stage (subtle grey boxes), supports **Click-to-Select** on the video feed and **Next Face (`N`)** cycling left-to-right, and runs temporally smoothed **MediaPipe Pose** inside a crop around the selected speaker.
  * Sticky target matching keeps tracking locked onto the chosen speaker through brief flickers and passersby.
* **System-Wide Global Hotkeys (`src/global_hotkeys.py`, `HOTKEYS.txt`):**
  * Windows `RegisterHotKey` support (works even when unfocused for Stream Deck / macro pads):
    * `Ctrl+Alt+P/T/C/S/M/N` (Preview, Control, Center, Stop, Compact, Next Face)
    * `Ctrl+Alt+1..6` (Recall Presets #1–#6)
    * `Ctrl+Alt+Shift+1..3` (Switch to & Connect Camera 1–3) and `Ctrl+Alt+D` (Disconnect)
* **Session Settings Persistence (`src/app.py`):**
  * Saves and restores `settings.json` (selected camera, Always on Top, Compact Mode, Preview Tracking state, window geometry, Tracking Settings, and Advanced Settings).
* **Overlay Connect Button & Polished Compact Mode (`src/app.py`):**
  * Centered **`Connect (<Camera>)`** button inside the empty video panel for one-click connecting in Compact Mode.
  * Compact Mode sized to `540×380` (shrinkable to `260×150`) with shortcut labels (`Preview (P)`, `Control (T)`, `Center (C)`, `Stop (Space)`), `SmoothTransformation` scaling, and display-scaled HUD line thickness.
  * Added **Tracking Settings** visibility toggles for **Deadzone**, **Settle Zone**, **Face/Body Boxes**, and **Target Arrow** with subtle grey zone colors.
* **App Icon, Build Script & Shell Scripts:**
  * Added `assets/app_icon.ico` / `app_icon.png`, `Releases/build_exe.bat`, `install.sh`, and `run.sh`.

### Fixed
* **One-Shot Center (`C`) When Disarmed (`src/ptz_controller.py`):** Centering now moves the camera and sends `pantilt(0, 0)` on arrival even when continuous **Enable Camera Control (`T`)** is off.
* **PyInstaller Spec Path (`Releases/build_exe.bat`):** Uses `%CD%\...` paths so `--specpath Releases` resolves `assets\` and `src\` cleanly.

---

## [2.1.0] - 2026-11-15

UI refinements, Coast & Search tracking, Compact Mode, and self-contained Windows setup.

### Added
* **Compact Mode & Always on Top (`src/app.py`)**
* **Coast & Search (`Search Briefly When Lost` in `src/ptz_controller.py`, `src/app.py`)**
* **Presets #1–#6 (`src/app.py`):** 0-indexed VISCA preset recall (`num - 1`).
* **Windows Setup & Launch Scripts:** `install.bat`, `launch.bat`, `launch_silent.bat`.

---

## [2.0.0] - 2026-11-14

Complete from-scratch rewrite replacing the legacy Tkinter/PyQt6 implementation (archived in `Old App/`).

### Added
* Multithreaded RTSP ingest (`src/video_ingest.py`), MediaPipe + Kalman smoothing (`src/vision_tracker.py`), dual-zone hysteresis + PD/slew-rate/zoom-aware VISCA control (`src/ptz_controller.py`), and PyQt6 `CameraManagerDialog` (`src/camera_manager.py`).

---

## [1.0.0] - Legacy (`Old App/`)
* Initial Tkinter (`Video_Tracking_App.py`) and PyQt6 (`Video_Tracking_App_PyQt6.py`) applications using OpenCV Haar cascades and DLib HOG.
