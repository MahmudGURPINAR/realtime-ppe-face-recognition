import os
import cv2
import numpy as np
from ultralytics import YOLO

from ayarlar import CIHAZ, UYGULAMA_DIZINI, YOLO_GENEL_ESIK, turkce_sadelestir


# yolo modeli yukleme
def modeli_bul_ve_yukle() -> YOLO:
    adaylar = [
        os.path.join(UYGULAMA_DIZINI, "best.pt"),
        os.path.join(UYGULAMA_DIZINI, "runs", "detect", "train-2", "weights", "best.pt"),
    ]
    yol = next((y for y in adaylar if os.path.exists(y)), None)
    if yol is None:
        raise FileNotFoundError(
            "YOLO modeli bulunamadı. 'best.pt' veya 'runs/detect/train-2/weights/best.pt' dosyasını kontrol edin."
        )
    return YOLO(yol)


# baret ve yelek siniflari
def sinif_tipi(sinif_adi: str):
    s = turkce_sadelestir(sinif_adi).replace("_", "-").replace(" ", "-")
    if s == "hard-hat":
        return "baret"
    if s == "safety-vest":
        return "yelek"
    return None


# baret boyut filtresi
def baret_geometrisi_gecerli(x1: int, y1: int, x2: int, y2: int, kare_w: int, kare_h: int) -> bool:
    bw, bh = x2 - x1, y2 - y1
    if bw < 22 or bh < 16:
        return False
    if bw > kare_w * 0.55 or bh > kare_h * 0.55:
        return False
    oran = bw / float(bh)
    return 0.65 <= oran <= 2.40


# baret renk tespiti
def baret_rengi_bul(kare, x1: int, y1: int, x2: int, y2: int) -> str:
    h, w = kare.shape[:2]
    x1, x2 = max(0, min(w - 1, x1)), max(1, min(w, x2))
    y1, y2 = max(0, min(h - 1, y1)), max(1, min(h, y2))
    bw, bh = x2 - x1, y2 - y1
    if bw < 6 or bh < 6:
        return "Belirsiz"

    px = int(bw * (0.20 if bw >= 20 else 0.10))
    pu = int(bh * (0.15 if bh >= 20 else 0.08))
    pa = int(bh * (0.35 if bh >= 20 else 0.15))
    bolge = kare[
        min(y2 - 1, y1 + pu):max(y1 + 1, y2 - pa),
        min(x2 - 1, x1 + px):max(x1 + 1, x2 - px),
    ]
    if bolge.size == 0:
        return "Belirsiz"

    if bolge.shape[0] >= 3 and bolge.shape[1] >= 3:
        bolge = cv2.GaussianBlur(bolge, (3, 3), 0)

    hsv = cv2.cvtColor(bolge, cv2.COLOR_BGR2HSV)
    gecerli_maske = hsv[:, :, 2] >= 55
    gecerli_sayi = int(np.count_nonzero(gecerli_maske))
    if gecerli_sayi == 0:
        return "Diğer"

    sari = cv2.inRange(hsv, np.array([15, 75, 65]), np.array([42, 255, 255]))
    beyaz = cv2.inRange(hsv, np.array([0, 0, 110]), np.array([180, 78, 255]))

    sari_oran = cv2.countNonZero(sari) / float(gecerli_sayi)
    beyaz_oran = cv2.countNonZero(beyaz) / float(gecerli_sayi)

    if sari_oran >= 0.14 and sari_oran >= beyaz_oran * 0.90:
        return "Sarı"
    if beyaz_oran >= 0.14 and beyaz_oran > sari_oran:
        return "Beyaz"

    gecerli_pikseller = hsv[gecerli_maske]
    med_h = float(np.median(gecerli_pikseller[:, 0]))
    med_s = float(np.median(gecerli_pikseller[:, 1]))
    med_v = float(np.median(gecerli_pikseller[:, 2]))

    if med_s >= 75 and 15 <= med_h <= 42:
        return "Sarı"
    if med_s <= 80 and med_v >= 95:
        return "Beyaz"
    return "Diğer"


# yolo nesne tespiti
def baret_ve_yelek_tespit_et(yolo_model: YOLO, kare):
    kh, kw = kare.shape[:2]
    sonuc = yolo_model.predict(kare, conf=YOLO_GENEL_ESIK, imgsz=640, device=CIHAZ, verbose=False)

    baretler, yelekler = [], []
    if sonuc and sonuc[0].boxes is not None:
        for kutu in sonuc[0].boxes:
            ad = str(yolo_model.names[int(kutu.cls[0])])
            guven = float(kutu.conf[0])
            x1, y1, x2, y2 = map(int, kutu.xyxy[0].tolist())
            tip = sinif_tipi(ad)

            if tip == "baret":
                if not baret_geometrisi_gecerli(x1, y1, x2, y2, kw, kh):
                    continue
                renk = baret_rengi_bul(kare, x1, y1, x2, y2)
                baretler.append({"kutu": (x1, y1, x2, y2), "renk": renk, "guven": guven})
            elif tip == "yelek" and (x2 - x1) >= 24 and (y2 - y1) >= 24:
                yelekler.append({"kutu": (x1, y1, x2, y2), "guven": guven})

    return baretler, yelekler
