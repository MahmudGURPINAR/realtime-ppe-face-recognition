import os

import cv2
import numpy as np

try:
    import torch
except ImportError:
    torch = None

# dosya yollari
UYGULAMA_DIZINI = os.path.dirname(os.path.abspath(__file__))
VERITABANI_YOLU = os.path.join(UYGULAMA_DIZINI, "veritabani")
IHLAL_KLASORU = os.path.join(UYGULAMA_DIZINI, "ihlal_kayitlari")
YUNET_DOSYA_ADI = "face_detection_yunet_2023mar.onnx"

# kamera ayarlari
KAMERA_INDEKS = 0
KAMERA_GENISLIK = 1280
KAMERA_YUKSEKLIK = 720

# tespit esikleri
YOLO_GENEL_ESIK = 0.42
BAS_USTU_BARET_ESIK = 0.42
ARKAPLAN_BARET_ESIK = 0.52
ARKAPLAN_YELEK_ESIK = 0.60
YUNET_YUZ_ESIK = 0.70
YUZ_GORUNME_SURESI = 0.45
IHLAL_BEKLEME_SURESI = 1.50

# yuz tanima ayarlari
YUZ_MODEL_ADI = "ArcFace"
YUZ_TANIMA_ESIGI = 0.62
DEBUG_YUZ_MESAFE = False
CIHAZ = 0 if (torch is not None and torch.cuda.is_available()) else "cpu"


# turkce karakter duzeltme
def turkce_sadelestir(metin: str) -> str:
    tablo = str.maketrans("çğıİöşüÇĞÖŞÜ", "cgiiosuCGOSU")
    return metin.translate(tablo).lower().strip()


# dosya okuma yazma
def resim_oku(yol: str):
    try:
        veri = np.fromfile(yol, dtype=np.uint8)
        return cv2.imdecode(veri, cv2.IMREAD_COLOR) if veri.size > 0 else None
    except Exception as e:  # noqa: BLE001
        print(f"[HATA] Resim okunamadı ({yol}): {e}")
        return None


def resim_kaydet(yol: str, img) -> bool:
    try:
        uzanti = os.path.splitext(yol)[1] or ".jpg"
        ok, tampon = cv2.imencode(uzanti, img)
        if ok:
            tampon.tofile(yol)
            return True
    except Exception as e:  # noqa: BLE001
        print(f"[HATA] Resim kaydedilemedi ({yol}): {e}")
    return False


# rol ve baret kurali
def rol_bilgisi(rol_metni: str):
    s = turkce_sadelestir(rol_metni)
    if "muhendis" in s:
        return "Mühendis", "Beyaz"
    if "isci" in s:
        return "İşçi", "Sarı"
    return "Bilinmiyor", None


# [VERI] dosya adindan isim rol cozme
def dosya_adindan_kisi_coz(dosya_adi: str):
    parcalar = [p for p in os.path.splitext(dosya_adi)[0].split("_") if p.strip()]
    if len(parcalar) < 2:
        return os.path.splitext(dosya_adi)[0], "Bilinmiyor"

    for i in range(len(parcalar) - 1, 0, -1):
        s = turkce_sadelestir(parcalar[i])
        if "muhendis" in s or "isci" in s:
            isim = " ".join(parcalar[:i]).strip()
            return isim, rol_bilgisi(parcalar[i])[0]
    return " ".join(parcalar[:-1]), rol_bilgisi(parcalar[-1])[0]
