import os
import queue
import re
import threading
from pathlib import Path

import cv2
import numpy as np
from deepface import DeepFace

from ayarlar import (
    DEBUG_YUZ_MESAFE,
    UYGULAMA_DIZINI,
    VERITABANI_YOLU,
    YUNET_DOSYA_ADI,
    YUNET_YUZ_ESIK,
    YUZ_MODEL_ADI,
    YUZ_TANIMA_ESIGI,
    dosya_adindan_kisi_coz,
    resim_kaydet,
    resim_oku,
    rol_bilgisi,
    turkce_sadelestir,
)

ARCFACE_REF_NOKTALAR = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


# yuz bulma modeli yunet
class YuzDedektoru:
    def __init__(self):
        self.lock = threading.Lock()
        self.yunet = self._yunet_yukle()

    def _yunet_yukle(self):
        olusturucu = getattr(getattr(cv2, "FaceDetectorYN", None), "create", None) or getattr(
            cv2, "FaceDetectorYN_create", None
        )
        if olusturucu is None:
            raise RuntimeError("OpenCV sürümünde FaceDetectorYN bulunamadı.")

        yerel_yol = os.path.join(UYGULAMA_DIZINI, YUNET_DOSYA_ADI)
        cache_yol = os.path.join(os.path.expanduser("~"), ".deepface", "weights", YUNET_DOSYA_ADI)
        model_yolu = next(
            (y for y in (yerel_yol, cache_yol) if os.path.exists(y) and os.path.getsize(y) > 50_000),
            None,
        )
        if model_yolu is None:
            raise FileNotFoundError(f"YuNet model dosyası bulunamadı: {YUNET_DOSYA_ADI}")

        try:
            return olusturucu(model_yolu, "", (640, 360), YUNET_YUZ_ESIK, 0.3, 30)
        except Exception as e:
            print(f"[HATA] YuNet modeli başlatılamadı: {e}")
            raise

    # yuz tespit etme
    def tespit_et(self, kare, hedef_w: int = 960):
        h, w = kare.shape[:2]
        olcek = (hedef_w / float(w)) if w > hedef_w else 1.0
        kucuk = cv2.resize(kare, (hedef_w, int(h * olcek))) if olcek < 1.0 else kare
        kh, kw = kucuk.shape[:2]
        bulunanlar = []

        with self.lock:
            self.yunet.setInputSize((kw, kh))
            _, yuzler = self.yunet.detect(kucuk)

        if yuzler is not None:
            for y in yuzler:
                x1 = max(0, round(y[0] / olcek))
                y1 = max(0, round(y[1] / olcek))
                x2 = min(w, round((y[0] + y[2]) / olcek))
                y2 = min(h, round((y[1] + y[3]) / olcek))
                nw, nh = x2 - x1, y2 - y1

                if nw < 28 or nh < 28:
                    continue
                oran = nw / float(nh)
                if not (0.55 <= oran <= 1.45):
                    continue

                goz1 = (float(y[4]) / olcek, float(y[5]) / olcek)
                goz2 = (float(y[6]) / olcek, float(y[7]) / olcek)
                if goz1[0] > goz2[0]:
                    goz1, goz2 = goz2, goz1

                burun = (float(y[8]) / olcek, float(y[9]) / olcek)

                agiz1 = (float(y[10]) / olcek, float(y[11]) / olcek)
                agiz2 = (float(y[12]) / olcek, float(y[13]) / olcek)
                if agiz1[0] > agiz2[0]:
                    agiz1, agiz2 = agiz2, agiz1

                bulunanlar.append({
                    "kutu": (x1, y1, nw, nh),
                    "noktalar": [goz1, goz2, burun, agiz1, agiz2],
                })

        return bulunanlar

    # yuz hizalama ve kirpma
    @staticmethod
    def yuz_kirp(kare, yuz_verisi):
        hizali_yuz = None
        noktalar = yuz_verisi.get("noktalar")
        if noktalar and len(noktalar) == 5:
            kaynak_noktalar = np.array(noktalar, dtype=np.float32)
            M, _ = cv2.estimateAffinePartial2D(
                kaynak_noktalar, ARCFACE_REF_NOKTALAR, method=cv2.LMEDS
            )
            if M is not None:
                hizali_yuz = cv2.warpAffine(
                    kare, M, (112, 112), flags=cv2.INTER_CUBIC, borderValue=0
                )

        if hizali_yuz is None:
            h_img, w_img = kare.shape[:2]
            x, y, w, h = yuz_verisi["kutu"]
            cx, cy = x + w / 2.0, y + h / 2.0
            yari = max(w, h) / 2.0
            x1 = max(0, round(cx - yari))
            y1 = max(0, round(cy - yari))
            x2 = min(w_img, round(cx + yari))
            y2 = min(h_img, round(cy + yari))
            kirpim = kare[y1:y2, x1:x2]
            if kirpim.size == 0:
                return None
            hizali_yuz = cv2.resize(kirpim, (112, 112), interpolation=cv2.INTER_CUBIC)

        # golge isik duzeltme clahe
        lab = cv2.cvtColor(hizali_yuz, cv2.COLOR_BGR2LAB)
        l_kanali, a, b = cv2.split(lab)
        l_kanali = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4)).apply(l_kanali)
        return cv2.cvtColor(cv2.merge((l_kanali, a, b)), cv2.COLOR_LAB2BGR)


# yuz tanima modeli arcface
class KimlikMotoru:
    def __init__(self, dedektor: YuzDedektoru):
        self.dedektor = dedektor
        self.model_adi = YUZ_MODEL_ADI
        self.esik = YUZ_TANIMA_ESIGI
        self.skip_var = True
        self.kayitlar = []
        self.kayit_lock = threading.Lock()
        self.model_lock = threading.Lock()
        self.kuyruk = queue.Queue(maxsize=10)
        self.sonuc_callback = None
        # [IS-MANTIGI] arka plan kimlik is parcacigi
        self._dur_event = threading.Event()

        os.makedirs(VERITABANI_YOLU, exist_ok=True)
        self._modeli_hazirla()
        self._veritabanini_yukle()
        self.thread = threading.Thread(target=self._isci_dongusu, daemon=True)
        self.thread.start()

    def _modeli_hazirla(self):
        bos = np.zeros((112, 112, 3), dtype=np.uint8)
        try:
            try:
                DeepFace.represent(
                    img_path=bos,
                    model_name=self.model_adi,
                    detector_backend="skip",
                    enforce_detection=False,
                    normalization="ArcFace",
                )
                self.skip_var = True
            except ValueError:
                DeepFace.represent(
                    img_path=bos,
                    model_name=self.model_adi,
                    detector_backend="opencv",
                    enforce_detection=False,
                    normalization="ArcFace",
                )
                self.skip_var = False
            print(f"[BİLGİ] Yüz tanıma modeli hazır: {self.model_adi} (Eşik: {self.esik})")
        except Exception as e:
            print(f"[HATA] {self.model_adi} modeli yüklenemedi: {e}")
            raise RuntimeError(f"DeepFace {self.model_adi} modeli yüklenemedi!") from e

    # yuz vektoru cikarma
    def _vektor_cikar(self, bgr_yuz):
        if bgr_yuz is None or bgr_yuz.size == 0:
            return None
        with self.model_lock:
            sonuc = DeepFace.represent(
                img_path=bgr_yuz,
                model_name=self.model_adi,
                detector_backend="skip" if self.skip_var else "opencv",
                enforce_detection=False,
                normalization="ArcFace",
            )
        if not sonuc:
            return None
        ham = sonuc[0]["embedding"] if isinstance(sonuc[0], dict) else sonuc
        v = np.asarray(ham, dtype=np.float32)
        n = float(np.linalg.norm(v))
        return (v / n) if n > 1e-8 else None

    # veritabani yukleme
    def _veritabanini_yukle(self):
        yeni = []
        for dosya in sorted(os.listdir(VERITABANI_YOLU)):
            if not dosya.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                continue
            resim = resim_oku(os.path.join(VERITABANI_YOLU, dosya))
            if resim is None:
                continue
            isim, rol = dosya_adindan_kisi_coz(dosya)
            yuzler = self.dedektor.tespit_et(resim)
            kirpim = (
                self.dedektor.yuz_kirp(resim, max(yuzler, key=lambda i: i["kutu"][2] * i["kutu"][3]))
                if yuzler
                else resim
            )
            vektor = self._vektor_cikar(kirpim)
            if vektor is not None:
                yeni.append({"isim": isim, "rol": rol, "vektor": vektor})
        with self.kayit_lock:
            self.kayitlar = yeni

    # [VERI] guvenli personel kaydi
    def yeni_kisi_ekle(self, isim: str, rol_kod: str, bgr_resim):
        yasakli_parcalar = ("..", "/", "\\", ":", "\x00")
        if not isinstance(isim, str) or any(p in isim for p in yasakli_parcalar):
            return False, "Geçersiz isim: dosya yolu karakterleri kullanılamaz."
        if not isinstance(rol_kod, str) or any(p in rol_kod for p in yasakli_parcalar):
            return False, "Geçersiz görev kodu."

        temiz_isim = re.sub(r"\s+", "_", isim.strip())
        temiz_isim = re.sub(r"[^A-Za-z0-9çğıöşüÇĞİÖŞÜ_-]", "", temiz_isim)
        temiz_isim = re.sub(r"_+", "_", temiz_isim).strip("_-")
        if not temiz_isim:
            return False, "Lütfen geçerli bir isim girin."

        temiz_rol = re.sub(r"[^A-Za-z0-9çğıöşüÇĞİÖŞÜ_-]", "", rol_kod.strip())
        if not temiz_rol:
            return False, "Geçersiz görev kodu."

        if bgr_resim is None or getattr(bgr_resim, "size", 0) == 0:
            return False, "Geçerli bir fotoğraf bulunamadı."

        veritabani_kok = Path(VERITABANI_YOLU).resolve()
        dosya_adi = f"{temiz_isim}_{temiz_rol}.jpg"
        hedef_yol = (veritabani_kok / dosya_adi).resolve()
        if not hedef_yol.is_relative_to(veritabani_kok) or hedef_yol.parent != veritabani_kok:
            return False, "Geçersiz dosya yolu."

        sayac = 2
        while hedef_yol.exists():
            dosya_adi = f"{temiz_isim}_{temiz_rol}_{sayac}.jpg"
            hedef_yol = (veritabani_kok / dosya_adi).resolve()
            if not hedef_yol.is_relative_to(veritabani_kok) or hedef_yol.parent != veritabani_kok:
                return False, "Geçersiz dosya yolu."
            sayac += 1

        yuzler = self.dedektor.tespit_et(bgr_resim)
        if not yuzler:
            return False, "Fotoğrafta geçerli bir yüz tespit edilemedi."

        en_buyuk_yuz = max(yuzler, key=lambda i: i["kutu"][2] * i["kutu"][3])
        kirpim = self.dedektor.yuz_kirp(bgr_resim, en_buyuk_yuz)
        if kirpim is None:
            return False, "Yüz hizalanamadı."

        try:
            vektor = self._vektor_cikar(kirpim)
        except Exception as e:  # noqa: BLE001
            print(f"[HATA] Yüz vektörü çıkarılamadı: {e}")
            return False, "Yüz özellikleri çıkarılamadı."
        if vektor is None:
            return False, "Yüz özellikleri çıkarılamadı."

        veritabani_kok.mkdir(parents=True, exist_ok=True)
        if not resim_kaydet(str(hedef_yol), bgr_resim):
            return False, "Fotoğraf kaydedilemedi."

        rol_ad, _ = rol_bilgisi(temiz_rol)
        gorunen_isim = temiz_isim.replace("_", " ")
        with self.kayit_lock:
            self.kayitlar.append({"isim": gorunen_isim, "rol": rol_ad, "vektor": vektor})
        return True, f"{gorunen_isim} ({rol_ad}) başarıyla eklendi."

    # personel listeleme
    def kayitli_personelleri_listele(self):
        kisiler = {}
        if os.path.exists(VERITABANI_YOLU):
            for dosya in sorted(os.listdir(VERITABANI_YOLU)):
                if not dosya.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                    continue
                isim, rol = dosya_adindan_kisi_coz(dosya)
                anahtar = turkce_sadelestir(isim)
                if anahtar not in kisiler:
                    kisiler[anahtar] = [isim, rol, 1]
                else:
                    kisiler[anahtar][2] += 1
        return [(v[0], v[1], v[2]) for v in sorted(kisiler.values(), key=lambda x: x[0].lower())]

    # personel silme
    def kisi_sil(self, isim: str):
        hedef = turkce_sadelestir(isim)
        silinen_dosya = 0

        if os.path.exists(VERITABANI_YOLU):
            for dosya in os.listdir(VERITABANI_YOLU):
                if not dosya.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                    continue
                dosya_isim, _ = dosya_adindan_kisi_coz(dosya)
                if turkce_sadelestir(dosya_isim) == hedef:
                    try:
                        os.remove(os.path.join(VERITABANI_YOLU, dosya))
                        silinen_dosya += 1
                    except OSError as e:
                        print(f"[HATA] Dosya silinemedi ({dosya}): {e}")
                        return False, f"Dosya silinemedi: {dosya}"

        with self.kayit_lock:
            self.kayitlar = [k for k in self.kayitlar if turkce_sadelestir(k["isim"]) != hedef]

        if silinen_dosya == 0:
            return False, f"{isim} için silinecek kayıt bulunamadı."
        return True, f"{isim} kaydı silindi ({silinen_dosya} fotoğraf kaldırıldı)."

    # yuz tanima arka plan kuyrugu
    def is_ekle(self, kid: int, yuz) -> bool:
        try:
            self.kuyruk.put_nowait((kid, yuz))
            return True
        except queue.Full:
            return False

    def _isci_dongusu(self):
        while not self._dur_event.is_set():
            try:
                kid, yuz = self.kuyruk.get(timeout=0.1)
            except queue.Empty:
                continue
            if self._dur_event.is_set():
                break

            kisi_mesafeleri = {}
            try:
                v = self._vektor_cikar(yuz)
                if v is not None:
                    with self.kayit_lock:
                        kayitlar = list(self.kayitlar)
                    for k in kayitlar:
                        mesafe = 1.0 - float(np.dot(v, k["vektor"]))
                        anahtar = k["isim"]
                        if anahtar not in kisi_mesafeleri or mesafe < kisi_mesafeleri[anahtar][0]:
                            kisi_mesafeleri[anahtar] = (mesafe, k["isim"], k["rol"])
            except Exception as e:  # noqa: BLE001
                print(f"[HATA] Yüz tanıma sırasında hata oluştu: {e}")

            sirali_adaylar = sorted(kisi_mesafeleri.values(), key=lambda t: t[0])
            if DEBUG_YUZ_MESAFE and sirali_adaylar:
                aday_ozet = " | ".join(
                    f"{isim}: {mesafe:.2f}" for mesafe, isim, _ in sirali_adaylar[:3]
                )
                print(f"[YÜZ] Kişi#{kid} -> {aday_ozet} (Eşik <= {self.esik:.2f})")
            if not self._dur_event.is_set() and self.sonuc_callback:
                self.sonuc_callback(kid, sirali_adaylar)

    def durdur(self):
        self._dur_event.set()
        if (
            self.thread is not None
            and self.thread is not threading.current_thread()
            and self.thread.is_alive()
        ):
            self.thread.join(timeout=1.5)
