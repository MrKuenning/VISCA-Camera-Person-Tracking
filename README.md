# VISCA PTZ Speaker Tracking App (v2.2.0)

A PyQt6 desktop application for smooth, automated speaker framing on VISCA-over-IP PTZ cameras (such as Sony SRG-300SE) over RTSP video streams.

<p align="center">
  <img width="850" alt="VISCA Speaker Tracking v2.2.0 main window" src="https://github.com/user-attachments/assets/2983b2e5-8b4c-4a66-87da-92c774f52141" />
  <br />
  <em>Main interface with live RTSP preview, tracking overlays, and PTZ controls</em>
</p>

## Key Features

* **One-Click Connect:** Select a saved camera from the dropdown and click **Connect** (or use the centered **`Connect (<Camera>)`** button on the empty video panel in Compact Mode) to open both the VISCA control connection and RTSP stream.
* **Preview Before Control:** Toggle **Preview Tracking** (`P`) to see the target lock, subtle grey **Deadzone** / **Settle Zone** boxes, and planned camera movement before arming **Enable Camera Control** (`T`).
* **Multi-Face Selection & Smooth Hybrid Tracking:**
  * **MediaPipe Face+Pose** (default): spots all faces on stage (subtle grey boxes), lets you **click any face** or press **Next Face (`N`)** to switch speakers, and runs temporally smoothed **MediaPipe Pose** inside a crop around the selected speaker.
  * **Sticky Target:** Stays locked onto your chosen speaker through head turns, blinks, and passersby.
* **Natural Speaker Framing & Smooth Motion:**
  * Targets horizontal center and upper-third vertical framing (2/3 up) with **Framing** presets (*Natural 2/3 (Speaker)*, *Head & Shoulders*, *Wide Stage*).
  * **2D Kalman Filter**, **Dual-Zone Hysteresis**, **PD Damping**, **Slew-Rate Limiting**, **Zoom-Aware Speed Scaling**, and **Search Briefly When Lost** (~1.8s gentle coast if a speaker walks off-screen).
* **Compact Mode & Always on Top:** Switch to **Compact Mode** for a `540×380` (shrinkable) corner window with smooth video preview and quick buttons (**Preview (P)**, **Control (T)**, **Center (C)**, **Stop (Space)**, **#1**, **Full**), and pin it with **Always on Top**.
* **Remembers Settings:** Automatically saves and restores camera selection, window layout, Compact Mode, Preview state, and all tracking/display settings in `settings.json`.
* **Stream Deck / Global Hotkeys (Windows):** System-wide `Ctrl+Alt+...` hotkeys work even when unfocused (see [HOTKEYS.txt](HOTKEYS.txt)).
* **Manual PTZ & Presets #1–#6:** 3×3 directional pad, Zoom In/Out, Home, and 0-indexed VISCA preset recall buttons `#1`–`#6`.

<<<<<<< HEAD
## Screenshots

| Compact Mode | Camera Manager |
| :---: | :---: |
| <img width="420" alt="VISCA Speaker Tracking v2.2.0 in Compact Mode" src="https://github.com/user-attachments/assets/90da8799-14d3-4810-b5c6-e51e5a874839" /> | <img width="340" alt="Camera Manager dialog" src="https://github.com/user-attachments/assets/6331f644-d72a-4adb-956a-a6b190e77ef1" /> |
| *Compact Mode (`540×380` corner window)* | *Camera Manager for saved VISCA/RTSP cameras* |
=======
<img width="1264" height="874" alt="2026-12-15 14_54_08-VISCA Speaker Tracking v2 2 0" src="https://github.com/user-attachments/assets/2983b2e5-8b4c-4a66-87da-92c774f52141" />
Screenshot of the app


<img width="443" height="492" alt="2026-12-15 14_53_45-Camera Manager" src="https://github.com/user-attachments/assets/6331f644-d72a-4adb-956a-a6b190e77ef1" />
Screenshot of the camera manager


<img width="544" height="414" alt="2026-12-15 14_54_29-VISCA Speaker Tracking v2 2 0" src="https://github.com/user-attachments/assets/90da8799-14d3-4810-b5c6-e51e5a874839" />
Screenshot of the app in compact mode
>>>>>>> f637dbb90c1f7e48ff161495c39287a1c73e6625

## Project Structure

```text
├── src/
│   ├── app.py               # Main PyQt6 application, Compact Mode, HUD & settings
│   ├── video_ingest.py      # Low-latency RTSP capture thread
│   ├── vision_tracker.py    # MediaPipe Face+Pose + Kalman2DFilter worker
│   ├── ptz_controller.py    # Dual-zone hysteresis, PD control, & AsyncViscaCamera
│   ├── camera_manager.py    # CameraManager & PyQt6 CameraManagerDialog
│   └── global_hotkeys.py    # Windows system-wide hotkeys (Stream Deck ready)
├── assets/                  # App icon (.ico / .png)
├── Releases/                # build_exe.bat & compiled Windows release output
├── install.bat / install.sh # Creates venv and installs pinned dependencies
├── launch.bat / run.sh      # Launches the app (plus launch_silent.bat on Windows)
├── HOTKEYS.txt              # Full list of global & in-app shortcuts
├── cameras.json             # Saved camera configurations
├── requirements.txt         # Pinned Python dependencies
├── Old App/                 # Previous Tkinter / PyQt6 implementation
└── docs/                    # Design goals and legacy documentation
```

## Installation

### Windows
Double-click **`install.bat`** (creates a local `venv` folder and installs all packages from `requirements.txt`).

### Linux / macOS
```bash
chmod +x install.sh run.sh
./install.sh
```

## Usage

* **Windows (silent / no console):** Double-click **`launch_silent.bat`** (or **`launch.bat`** for console logs)
* **Windows (compiled `.exe`):** Run `Releases\build_exe.bat` to build `Releases\VISCA Speaker Tracking\VISCA Speaker Tracking.exe`
* **Linux / macOS:** Run `./run.sh`

### Shortcuts & Stream Deck
See [HOTKEYS.txt](HOTKEYS.txt) for the full reference:
* **In-App:** `P` (Preview), `T` (Control), `C` (Center), `Space` (Stop), `N` (Next Face)
* **Global (Windows, works unfocused):** `Ctrl+Alt` + `P`/`T`/`C`/`S` (Stop)/`M` (Compact)/`N` (Next Face)/`D` (Disconnect)/`1`–`6` (Presets), and `Ctrl+Alt+Shift` + `1`–`3` (Connect Camera 1–3).
