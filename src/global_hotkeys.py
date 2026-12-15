import ctypes
import ctypes.wintypes
import sys
from PyQt6.QtCore import QAbstractNativeEventFilter, QObject, pyqtSignal


WM_HOTKEY = 0x0312
MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_NOREPEAT = 0x4000


class _WinHotkeyFilter(QAbstractNativeEventFilter):
    def __init__(self, callback):
        super().__init__()
        self._callback = callback

    def nativeEventFilter(self, eventType, message):
        if sys.platform == "win32" and eventType == b"windows_generic_MSG":
            msg = ctypes.wintypes.MSG.from_address(int(message))
            if msg.message == WM_HOTKEY:
                self._callback(int(msg.wParam))
                return True, 0
        return False, 0


class GlobalHotkeyManager(QObject):
    """
    System-wide Windows hotkey manager (works even when the app is unfocused).
    Ideal for Stream Deck, macro pads, and live production switchers.
    """
    hotkey_triggered = pyqtSignal(str)

    # action_name -> (modifiers, virtual_key_code, human_label)
    DEFAULT_BINDINGS = {
        "preview":      (MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, ord("P"), "Ctrl+Alt+P"),
        "control":      (MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, ord("T"), "Ctrl+Alt+T"),
        "center":       (MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, ord("C"), "Ctrl+Alt+C"),
        "stop":         (MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, ord("S"), "Ctrl+Alt+S"),
        "compact":      (MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, ord("M"), "Ctrl+Alt+M"),
        "next_face":    (MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, ord("N"), "Ctrl+Alt+N"),
        "disconnect":   (MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, ord("D"), "Ctrl+Alt+D"),
        "cam_1":        (MOD_CONTROL | MOD_ALT | MOD_SHIFT | MOD_NOREPEAT, ord("1"), "Ctrl+Alt+Shift+1"),
        "cam_2":        (MOD_CONTROL | MOD_ALT | MOD_SHIFT | MOD_NOREPEAT, ord("2"), "Ctrl+Alt+Shift+2"),
        "cam_3":        (MOD_CONTROL | MOD_ALT | MOD_SHIFT | MOD_NOREPEAT, ord("3"), "Ctrl+Alt+Shift+3"),
        "preset_1":     (MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, ord("1"), "Ctrl+Alt+1"),
        "preset_2":     (MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, ord("2"), "Ctrl+Alt+2"),
        "preset_3":     (MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, ord("3"), "Ctrl+Alt+3"),
        "preset_4":     (MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, ord("4"), "Ctrl+Alt+4"),
        "preset_5":     (MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, ord("5"), "Ctrl+Alt+5"),
        "preset_6":     (MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, ord("6"), "Ctrl+Alt+6"),
    }

    def __init__(self, qt_app):
        super().__init__()
        self._qt_app = qt_app
        self._id_to_action = {}
        self._filter = _WinHotkeyFilter(self._on_wm_hotkey)
        self._installed = False

    def _on_wm_hotkey(self, hotkey_id: int):
        action = self._id_to_action.get(hotkey_id)
        if action:
            self.hotkey_triggered.emit(action)

    def register_all(self) -> list[str]:
        """Register all global hotkeys. Returns a list of any bindings that failed."""
        if sys.platform != "win32":
            return ["Global hotkeys are only supported on Windows."]

        self.unregister_all()
        if not self._installed and self._qt_app is not None:
            self._qt_app.installNativeEventFilter(self._filter)
            self._installed = True

        user32 = ctypes.windll.user32
        failed = []
        for idx, (action, (mods, vk, label)) in enumerate(self.DEFAULT_BINDINGS.items(), start=100):
            if user32.RegisterHotKey(None, idx, mods, vk):
                self._id_to_action[idx] = action
            else:
                failed.append(f"{action} ({label})")
        return failed

    def unregister_all(self):
        if sys.platform != "win32":
            return
        user32 = ctypes.windll.user32
        for hotkey_id in list(self._id_to_action.keys()):
            user32.UnregisterHotKey(None, hotkey_id)
        self._id_to_action.clear()
        if self._installed and self._qt_app is not None:
            self._qt_app.removeNativeEventFilter(self._filter)
            self._installed = False
