import os
import threading
import time

import cv2

from ayarlar import KAMERA_GENISLIK, KAMERA_INDEKS, KAMERA_YUKSEKLIK


# kamera okuma thread
class KameraOkuyucu:
    def __init__(self):
        self.lock = threading.Lock()
        self.son_kare = None
        self.kare_id = 0
        self.calisiyor = True
        self.thread = threading.Thread(target=self._dongu, daemon=True)
        self.thread.start()

    def _dongu(self):
        cap = cv2.VideoCapture(KAMERA_INDEKS, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(KAMERA_INDEKS)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(KAMERA_INDEKS)

        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, KAMERA_GENISLIK)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, KAMERA_YUKSEKLIK)
            cap.set(cv2.CAP_PROP_FPS, 30)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        else:
            print(f"[HATA] Kamera açılamadı (indeks: {KAMERA_INDEKS}).")

        try:
            while self.calisiyor:
                if not cap.isOpened():
                    time.sleep(0.1)
                    continue
                ret, kare = cap.read()
                if not ret:
                    time.sleep(0.02)
                    continue
                # ayna efekti
                kare = cv2.flip(kare, 1)
                with self.lock:
                    self.son_kare = kare
                    self.kare_id += 1
        finally:
            cap.release()

    def kare_al(self):
        with self.lock:
            if self.son_kare is None:
                return None, self.kare_id
            return self.son_kare.copy(), self.kare_id

    def durdur(self):
        self.calisiyor = False
        if self.thread.is_alive():
            self.thread.join(timeout=1.5)
