import json
import os
import sys
from PyQt6.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QListWidget,
    QFormLayout, QLineEdit, QCheckBox, QPushButton, QDialogButtonBox, QMessageBox
)


class CameraManager:
    """Loads and persists PTZ camera presets in cameras.json."""

    def __init__(self, json_path=None):
        if json_path is None:
            if getattr(sys, "frozen", False):
                project_root = os.path.dirname(sys.executable)
            else:
                project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            self.json_path = os.path.join(project_root, "cameras.json")
        else:
            self.json_path = json_path
        self.cameras = self.load_cameras()

    def load_cameras(self):
        try:
            if os.path.exists(self.json_path):
                with open(self.json_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    return data.get("cameras", [])
            default_cameras = [{
                "name": "Default Camera",
                "ip": "10.1.2.8",
                "control_port": 52381,
                "stream_url": "rtsp://10.1.2.8/video2",
                "inverted": False,
            }]
            self.save_cameras(default_cameras)
            return default_cameras
        except Exception as e:
            print(f"Error loading cameras: {e}")
            return []

    def save_cameras(self, cameras=None):
        if cameras is None:
            cameras = self.cameras
        try:
            with open(self.json_path, "w", encoding="utf-8") as f:
                json.dump({"cameras": cameras}, f, indent=4)
            return True
        except Exception as e:
            print(f"Error saving cameras: {e}")
            return False

    def add_camera(self, name, ip, control_port, stream_url, inverted=False):
        for cam in self.cameras:
            if cam["name"] == name:
                return False, "A camera with this name already exists."
        self.cameras.append({
            "name": name,
            "ip": ip,
            "control_port": int(control_port),
            "stream_url": stream_url,
            "inverted": bool(inverted),
        })
        if self.save_cameras():
            return True, "Camera added."
        return False, "Failed to save cameras.json."

    def update_camera(self, index, name, ip, control_port, stream_url, inverted=False):
        if not (0 <= index < len(self.cameras)):
            return False, "Invalid camera selection."
        self.cameras[index] = {
            "name": name,
            "ip": ip,
            "control_port": int(control_port),
            "stream_url": stream_url,
            "inverted": bool(inverted),
        }
        if self.save_cameras():
            return True, "Camera updated."
        return False, "Failed to save cameras.json."

    def remove_camera(self, name):
        for i, cam in enumerate(self.cameras):
            if cam["name"] == name:
                del self.cameras[i]
                if self.save_cameras():
                    return True, "Camera removed."
                return False, "Failed to save cameras.json."
        return False, "Camera not found."


class CameraManagerDialog(QDialog):
    """PyQt6 dialog for managing saved VISCA cameras."""

    def __init__(self, parent, camera_manager):
        super().__init__(parent)
        self.setWindowTitle("Camera Manager")
        self.setMinimumWidth(440)
        self.camera_manager = camera_manager

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Saved Cameras:"))

        self.camera_list = QListWidget()
        self.camera_list.currentRowChanged.connect(self._on_select)
        layout.addWidget(self.camera_list)

        form = QFormLayout()
        self.name_edit = QLineEdit()
        self.ip_edit = QLineEdit()
        self.port_edit = QLineEdit("52381")
        self.url_edit = QLineEdit()
        self.inverted_check = QCheckBox("Inverted Mounting (Ceiling)")
        form.addRow("Name:", self.name_edit)
        form.addRow("VISCA IP:", self.ip_edit)
        form.addRow("VISCA Port:", self.port_edit)
        form.addRow("RTSP URL:", self.url_edit)
        form.addRow("", self.inverted_check)
        layout.addLayout(form)

        btn_row = QHBoxLayout()
        add_btn = QPushButton("Add New")
        add_btn.clicked.connect(self._add_camera)
        update_btn = QPushButton("Update Selected")
        update_btn.clicked.connect(self._update_camera)
        remove_btn = QPushButton("Remove")
        remove_btn.clicked.connect(self._remove_camera)
        btn_row.addWidget(add_btn)
        btn_row.addWidget(update_btn)
        btn_row.addWidget(remove_btn)
        layout.addLayout(btn_row)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.accept)
        layout.addWidget(buttons)

        self._refresh()

    def _refresh(self):
        self.camera_list.clear()
        for cam in self.camera_manager.cameras:
            inv = " [Inverted]" if cam.get("inverted") else ""
            self.camera_list.addItem(f"{cam['name']} — {cam['ip']}{inv}")

    def _on_select(self, row):
        if 0 <= row < len(self.camera_manager.cameras):
            cam = self.camera_manager.cameras[row]
            self.name_edit.setText(cam.get("name", ""))
            self.ip_edit.setText(cam.get("ip", ""))
            self.port_edit.setText(str(cam.get("control_port", 52381)))
            self.url_edit.setText(cam.get("stream_url", ""))
            self.inverted_check.setChecked(cam.get("inverted", False))

    def _read_form(self):
        name = self.name_edit.text().strip()
        ip = self.ip_edit.text().strip()
        port_str = self.port_edit.text().strip()
        url = self.url_edit.text().strip()
        if not name or not ip or not port_str or not url:
            QMessageBox.warning(self, "Missing Fields", "Please fill in all camera fields.")
            return None
        try:
            port = int(port_str)
        except ValueError:
            QMessageBox.warning(self, "Invalid Port", "Port must be an integer.")
            return None
        return name, ip, port, url, self.inverted_check.isChecked()

    def _add_camera(self):
        data = self._read_form()
        if not data:
            return
        ok, msg = self.camera_manager.add_camera(*data)
        if ok:
            self._refresh()
        else:
            QMessageBox.warning(self, "Error", msg)

    def _update_camera(self):
        row = self.camera_list.currentRow()
        if row < 0:
            QMessageBox.information(self, "Select Camera", "Select a camera to update.")
            return
        data = self._read_form()
        if not data:
            return
        ok, msg = self.camera_manager.update_camera(row, *data)
        if ok:
            self._refresh()
            self.camera_list.setCurrentRow(row)
        else:
            QMessageBox.warning(self, "Error", msg)

    def _remove_camera(self):
        row = self.camera_list.currentRow()
        if not (0 <= row < len(self.camera_manager.cameras)):
            return
        name = self.camera_manager.cameras[row]["name"]
        ok, msg = self.camera_manager.remove_camera(name)
        if ok:
            self._refresh()
        else:
            QMessageBox.warning(self, "Error", msg)
