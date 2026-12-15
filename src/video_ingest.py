import os
import time
import cv2
import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal


class VideoIngestThread(QThread):
    """
    Low-latency RTSP video capture thread.
    Minimizes FFmpeg buffering so tracking reacts to live motion rather than stale frames.
    """
    frame_ready = pyqtSignal(np.ndarray)
    error_occurred = pyqtSignal(str)
    status_changed = pyqtSignal(str)

    def __init__(self, rtsp_url):
        super().__init__()
        self.rtsp_url = rtsp_url
        self._running = False
        self._cap = None

    def run(self):
        self._running = True
        # Encourage low-delay TCP/FFmpeg RTSP decoding without buffering
        os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay")

        try:
            self._cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            if not self._cap.isOpened():
                self.error_occurred.emit(f"Failed to open video stream: {self.rtsp_url}")
                return

            self.status_changed.emit(f"Stream connected: {self.rtsp_url}")
            consecutive_failures = 0

            while self._running:
                ret, frame = self._cap.read()
                if ret and frame is not None:
                    consecutive_failures = 0
                    self.frame_ready.emit(frame)
                else:
                    consecutive_failures += 1
                    if consecutive_failures > 30:
                        self.status_changed.emit("Stream stalled — reconnecting...")
                        self._cap.release()
                        time.sleep(0.5)
                        if not self._running:
                            break
                        self._cap = cv2.VideoCapture(self.rtsp_url, cv2.CAP_FFMPEG)
                        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                        consecutive_failures = 0
                    else:
                        time.sleep(0.02)

        except Exception as e:
            self.error_occurred.emit(f"Video stream error: {e}")
        finally:
            if self._cap is not None:
                self._cap.release()
                self._cap = None

    def stop(self):
        self._running = False
        self.wait(2500)
