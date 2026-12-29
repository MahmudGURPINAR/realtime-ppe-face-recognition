import math
import os
import threading
import time
from collections import Counter, deque
from datetime import datetime

from ultralytics import YOLO

from ayarlar import (
    ARKAPLAN_BARET_ESIK,
    ARKAPLAN_YELEK_ESIK,
    BAS_USTU_BARET_ESIK,
    IHLAL_BEKLEME_SURESI,
    IHLAL_KLASORU,
    YUZ_GORUNME_SURESI,
    rol_bilgisi,
)
from kamera import KameraOkuyucu
from nesne_tespit import baret_ve_yelek_tespit_et
from yuz_tanima import KimlikMotoru, YuzDedektoru


def kutu_iou(a, b) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax1 + aw, bx1 + bw), min(ay1 + ah, by1 + bh)
    kesisim = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if kesisim <= 0:
        return 0.0
    return kesisim / max(1.0, float(aw * ah + bw * bh - kesisim))


class GuvenlikMotoru:
    def __init__(self, kamera: KameraOkuyucu, yolo: YOLO, dedektor: YuzDedektoru, kimlik: KimlikMotoru):
        self.kamera = kamera
        self.yolo = yolo
        self.dedektor = dedektor
        self.kimlik = kimlik
        self.kimlik.sonuc_callback = self._kimlik_guncelle

        self.lock = threading.Lock()
        self.aktif_kisiler = {}
        self.siradaki_id = 1

        self.son_kayitli_durum = {}
        self.bekleyen_durum = {}
        self.ihlal_loglari = deque(maxlen=25)

        self.son_kisiler = []
        self.son_baretler = []
        self.son_yelekler = []

        os.makedirs(IHLAL_KLASORU, exist_ok=True)
        # [IS-MANTIGI] arka plan denetim is parcacigi
        self._dur_event = threading.Event()
        self.thread = threading.Thread(target=self._dongu, daemon=True)
        self.thread.start()

    # kimlik onay ve kilitleme
    def _kimlik_guncelle(self, kid: int, adaylar):
        with self.lock:
            if kid not in self.aktif_kisiler:
                return
            kisi = self.aktif_kisiler[kid]
            kisi["taraniyor"] = False
            kisi["son_tarama"] = time.time()

            if kisi["kimlik_onayli"]:
                return

            kilitli_sahipler = {
                k["isim"]: okid
                for okid, k in self.aktif_kisiler.items()
                if okid != kid and k["kimlik_onayli"]
            }

            secilen_aday = None
            if adaylar:
                en_iyi_mesafe, en_iyi_isim, en_iyi_rol = adaylar[0]
                if en_iyi_mesafe <= self.kimlik.esik:
                    if en_iyi_isim in kilitli_sahipler:
                        diger_kisi = self.aktif_kisiler[kilitli_sahipler[en_iyi_isim]]
                        if en_iyi_mesafe + 0.08 < diger_kisi["kimlik_mesafe"]:
                            diger_kisi["kimlik_onayli"] = False
                            diger_kisi["kimlik_oylari"].clear()
                            diger_kisi["aday_mesafeleri"].clear()
                            diger_kisi["kimlik_mesafe"] = 999.0
                            diger_kisi["onay_kutu_w"] = 0
                            diger_kisi["isim"] = "Aranıyor..."
                            diger_kisi["rol"] = "Bilinmiyor"
                            del kilitli_sahipler[en_iyi_isim]
                            secilen_aday = (en_iyi_mesafe, en_iyi_isim, en_iyi_rol)
                        else:
                            sonraki = next((a for a in adaylar[1:] if a[1] not in kilitli_sahipler), None)
                            if sonraki and sonraki[0] <= self.kimlik.esik:
                                secilen_aday = sonraki
                    else:
                        secilen_aday = (en_iyi_mesafe, en_iyi_isim, en_iyi_rol)

            if secilen_aday is not None:
                m, ad, rol = secilen_aday
                kisi["kimlik_oylari"].append((ad, rol))
                kisi["aday_mesafeleri"][ad] = min(kisi["aday_mesafeleri"].get(ad, 999.0), m)

                if m <= 0.46:
                    kisi["isim"], kisi["rol"] = ad, rol
                    kisi["kimlik_onayli"] = True
                    kisi["kimlik_mesafe"] = kisi["aday_mesafeleri"][ad]
                    kisi["onay_kutu_w"] = kisi["kutu"][2]
                    return
            else:
                kisi["kimlik_oylari"].append(("Yabancı", "Bilinmiyor"))

            oy_sayimi = Counter(kisi["kimlik_oylari"])
            kayitli_oylar = [
                (aday, adet)
                for aday, adet in oy_sayimi.items()
                if aday[0] != "Yabancı" and aday[0] not in kilitli_sahipler
            ]
            if kayitli_oylar:
                en_cok_aday, en_cok_adet = max(kayitli_oylar, key=lambda x: x[1])
                if en_cok_adet >= 2:
                    kisi["isim"], kisi["rol"] = en_cok_aday
                    kisi["kimlik_onayli"] = True
                    kisi["kimlik_mesafe"] = kisi["aday_mesafeleri"].get(en_cok_aday[0], 999.0)
                    kisi["onay_kutu_w"] = kisi["kutu"][2]
                    return

            if oy_sayimi.get(("Yabancı", "Bilinmiyor"), 0) >= 4:
                kisi["isim"] = "Yabancı"
                kisi["rol"] = "Bilinmiyor"

    def kisileri_sifirla(self):
        with self.lock:
            self.aktif_kisiler.clear()

    # ihlal kaydi ve sure kontrolu
    def _durum_degisimi_kaydet(self, kisi):
        if not kisi["kimlik_onayli"]:
            return

        isim = kisi["isim"]
        simdi = time.time()
        yeni_durum = tuple(kisi["hatalar"])

        onceki_bekleyen, baslangic = self.bekleyen_durum.get(isim, (None, simdi))
        if yeni_durum != onceki_bekleyen:
            self.bekleyen_durum[isim] = (yeni_durum, simdi)
            return

        if (simdi - baslangic) < IHLAL_BEKLEME_SURESI:
            return

        if self.son_kayitli_durum.get(isim, ()) == yeni_durum:
            return

        self.son_kayitli_durum[isim] = yeni_durum
        if not yeni_durum:
            return

        zaman = datetime.now().strftime("%H:%M:%S")
        satir = f"[{zaman}] {isim} ({kisi['rol']}): {', '.join(yeni_durum)}"
        self.ihlal_loglari.appendleft(satir)

        try:
            with open(os.path.join(IHLAL_KLASORU, "ihlal_gecmisi.txt"), "a", encoding="utf-8") as f:
                f.write(satir + "\n")
        except OSError as e:
            print(f"[HATA] İhlal kaydı yazılamadı: {e}")

    def _eslestir_ve_guncelle(self, kare, yuzler, baretler, yelekler):
        simdi = time.time()
        with self.lock:
            # coklu kisi takibi
            adaylar = []
            for kid, k in self.aktif_kisiler.items():
                ex, ey, ew, eh = k["kutu"]
                ecx, ecy = ex + ew / 2.0, ey + eh / 2.0
                for idx, yv in enumerate(yuzler):
                    x, y, w, h = yv["kutu"]
                    cx, cy = x + w / 2.0, y + h / 2.0
                    olcek = max(ew, w, 35)
                    mesafe = math.hypot(cx - ecx, cy - ecy)
                    if mesafe <= max(55.0, olcek * 1.25):
                        maliyet = (mesafe / olcek) - 0.6 * kutu_iou((ex, ey, ew, eh), (x, y, w, h))
                        adaylar.append((maliyet, kid, idx))

            adaylar.sort(key=lambda t: t[0])
            eslesen_k, eslesen_y, guncel = set(), set(), {}
            for _, kid, idx in adaylar:
                if kid not in eslesen_k and idx not in eslesen_y:
                    eslesen_k.add(kid)
                    eslesen_y.add(idx)
                    k = self.aktif_kisiler[kid]
                    nx, ny, nw, nh = yuzler[idx]["kutu"]
                    yeni_merkez = (nx + nw / 2.0, ny + nh / 2.0)
                    k["hareket"] = math.hypot(
                        yeni_merkez[0] - k["onceki_merkez"][0],
                        yeni_merkez[1] - k["onceki_merkez"][1],
                    )
                    k["onceki_merkez"] = yeni_merkez
                    k["kutu"] = yuzler[idx]["kutu"]
                    k["yuz_verisi"] = yuzler[idx]
                    k["son_gorulme"] = simdi
                    k["kare_sayisi"] += 1
                    guncel[kid] = k

            for idx, yv in enumerate(yuzler):
                if idx not in eslesen_y:
                    kid = self.siradaki_id
                    self.siradaki_id += 1
                    yx, yy, yw, yh = yv["kutu"]
                    guncel[kid] = {
                        "id": kid,
                        "kutu": yv["kutu"],
                        "yuz_verisi": yv,
                        "onceki_merkez": (yx + yw / 2.0, yy + yh / 2.0),
                        "hareket": 0.0,
                        "isim": "Aranıyor...",
                        "rol": "Bilinmiyor",
                        "kimlik_onayli": False,
                        "kimlik_oylari": deque(maxlen=5),
                        "aday_mesafeleri": {},
                        "kimlik_mesafe": 999.0,
                        "onay_kutu_w": 0,
                        "yeniden_dogrulandi": False,
                        "taraniyor": False,
                        "son_tarama": 0.0,
                        "ilk_gorulme": simdi,
                        "son_gorulme": simdi,
                        "kare_sayisi": 1,
                        "baret_gecmis": deque(maxlen=7),
                        "renk_gecmis": deque(maxlen=7),
                        "yelek_gecmis": deque(maxlen=6),
                    }

            for kid, k in self.aktif_kisiler.items():
                if (
                    kid not in eslesen_k
                    and (simdi - k["son_gorulme"]) < 1.0
                    and (simdi - k["ilk_gorulme"]) >= YUZ_GORUNME_SURESI
                ):
                    guncel[kid] = k
            self.aktif_kisiler = guncel

            for kid, k in self.aktif_kisiler.items():
                # yaklasinca tekrar dogrulama
                mevcut_w = k["kutu"][2]
                if (
                    k["kimlik_onayli"]
                    and not k["yeniden_dogrulandi"]
                    and k["onay_kutu_w"] > 0
                    and mevcut_w >= k["onay_kutu_w"] * 1.35
                    and k["kimlik_mesafe"] > 0.42
                ):
                    k["kimlik_onayli"] = False
                    k["yeniden_dogrulandi"] = True
                    k["kimlik_oylari"].clear()
                    k["aday_mesafeleri"].clear()
                    k["kimlik_mesafe"] = 999.0
                    k["son_tarama"] = 0.0

                kararli = (simdi - k["ilk_gorulme"]) >= YUZ_GORUNME_SURESI and k["kare_sayisi"] >= 4
                if not kararli or k["kimlik_onayli"] or k["taraniyor"]:
                    continue
                bekleme = 0.20 if (k["isim"] == "Aranıyor..." or k["yeniden_dogrulandi"]) else 0.55
                if (simdi - k["son_tarama"]) >= bekleme:
                    # hareket ve yan yuz filtresi
                    emniyet_asildi = (simdi - k["ilk_gorulme"]) >= 1.6 and k["son_tarama"] == 0.0
                    if k["isim"] == "Aranıyor..." and not emniyet_asildi:
                        hizli_hareket = k["hareket"] > mevcut_w * 0.16
                        yan_aci = False
                        noktalar = k["yuz_verisi"].get("noktalar")
                        if noktalar and len(noktalar) >= 3:
                            sol_goz_x = noktalar[0][0]
                            sag_goz_x = noktalar[1][0]
                            burun_x = noktalar[2][0]
                            burun_orani = (burun_x - sol_goz_x) / max(1.0, sag_goz_x - sol_goz_x)
                            yan_aci = not (0.24 <= burun_orani <= 0.76)
                        if hizli_hareket or yan_aci:
                            continue

                    kirpim = self.dedektor.yuz_kirp(kare, k["yuz_verisi"])
                    if kirpim is not None and self.kimlik.is_ekle(kid, kirpim):
                        k["taraniyor"] = True

            # baret kafa eslestirme elde baret engelleme
            b_aday = []
            for kid, k in self.aktif_kisiler.items():
                if (simdi - k["ilk_gorulme"]) < YUZ_GORUNME_SURESI:
                    continue
                fx, fy, fw, fh = k["kutu"]
                fcx = fx + fw / 2.0
                for b_idx, b in enumerate(baretler):
                    if b["guven"] < BAS_USTU_BARET_ESIK:
                        continue
                    bx1, by1, bx2, by2 = b["kutu"]
                    bcx, bcy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
                    yfark = abs(bcx - fcx)
                    if (
                        yfark <= max(fw, bx2 - bx1) * 1.05
                        and (by2 > fy - fh * 0.55)
                        and (by1 < fy + fh * 0.75)
                        and (bcy < fy + fh * 0.60)
                    ):
                        skor = (yfark / max(fw, 20)) + abs(bcy - (fy - fh * 0.30)) / max(fh, 20)
                        b_aday.append((skor, kid, b_idx))

            b_aday.sort(key=lambda t: t[0])
            atanan_baret, kull_b = {}, set()
            for _, kid, b_idx in b_aday:
                if kid not in atanan_baret and b_idx not in kull_b:
                    atanan_baret[kid] = baretler[b_idx]
                    kull_b.add(b_idx)

            # yelek govde eslestirme
            y_aday = []
            for kid, k in self.aktif_kisiler.items():
                if (simdi - k["ilk_gorulme"]) < YUZ_GORUNME_SURESI:
                    continue
                fx, fy, fw, fh = k["kutu"]
                fcx = fx + fw / 2.0
                for y_idx, ylk in enumerate(yelekler):
                    vx1, vy1, vx2, vy2 = ylk["kutu"]
                    vcx, vcy = (vx1 + vx2) / 2.0, (vy1 + vy2) / 2.0
                    yfark = abs(vcx - fcx)
                    if (
                        yfark <= max(fw * 1.45, (vx2 - vx1) * 0.75)
                        and (fy + fh * 0.25 <= vy1 <= fy + fh * 3.3)
                        and (vcy > fy + fh * 0.85)
                    ):
                        skor = (yfark / max(fw, 20)) * 1.5 + abs(vcy - (fy + fh * 2.0)) / max(fh * 2.0, 40)
                        y_aday.append((skor, kid, y_idx))

            y_aday.sort(key=lambda t: t[0])
            atanan_yelek, kull_y = {}, set()
            for _, kid, y_idx in y_aday:
                if kid not in atanan_yelek and y_idx not in kull_y:
                    atanan_yelek[kid] = yelekler[y_idx]
                    kull_y.add(y_idx)

            gosterilecek_baretler = [
                b for idx, b in enumerate(baretler)
                if idx in kull_b or b["guven"] >= ARKAPLAN_BARET_ESIK
            ]
            gosterilecek_yelekler = [
                ylk for idx, ylk in enumerate(yelekler)
                if idx in kull_y or ylk["guven"] >= ARKAPLAN_YELEK_ESIK
            ]

            # rol baret yelek kural kontrolu
            sonuclar = []
            for kid, k in self.aktif_kisiler.items():
                if (simdi - k["ilk_gorulme"]) < YUZ_GORUNME_SURESI or k["kare_sayisi"] < 4:
                    continue

                b_obj = atanan_baret.get(kid)
                y_obj = atanan_yelek.get(kid)

                k["baret_gecmis"].append(b_obj is not None)
                k["yelek_gecmis"].append(y_obj is not None)
                baret_var = sum(k["baret_gecmis"]) >= max(1, min(3, (len(k["baret_gecmis"]) + 1) // 2))
                yelek_var = sum(k["yelek_gecmis"]) >= max(1, min(3, (len(k["yelek_gecmis"]) + 1) // 2))

                if b_obj is not None and b_obj["renk"] != "Belirsiz":
                    k["renk_gecmis"].append(b_obj["renk"])
                elif not baret_var:
                    k["renk_gecmis"].clear()

                baret_renk = (
                    Counter(k["renk_gecmis"]).most_common(1)[0][0]
                    if (baret_var and k["renk_gecmis"])
                    else ("Belirsiz" if baret_var else "Yok")
                )

                isim = k["isim"]
                rol, beklenen = rol_bilgisi(k["rol"])
                hatalar = []

                if isim == "Aranıyor...":
                    baret_durum, yelek_durum, genel_durum = "TARANIYOR", "TARANIYOR", "TARANIYOR"
                elif isim == "Yabancı":
                    baret_durum = "YABANCI_VAR" if baret_var else "YOK"
                    yelek_durum = "VAR" if yelek_var else "YOK"
                    genel_durum = "İHLAL" if (not baret_var or not yelek_var) else "YABANCI"
                else:
                    if not baret_var:
                        baret_durum = "YOK"
                        hatalar.append("Baret Yok")
                    elif beklenen and baret_renk != beklenen:
                        baret_durum = "YANLIŞ"
                        hatalar.append(f"Yanlış Baret ({baret_renk})")
                    else:
                        baret_durum = "DOĞRU"

                    if yelek_var:
                        yelek_durum = "VAR"
                    else:
                        yelek_durum = "YOK"
                        hatalar.append("Yelek Yok")

                    genel_durum = "İHLAL" if hatalar else "GÜVENLİ"

                veri = {
                    "id": kid,
                    "kutu": k["kutu"],
                    "isim": isim,
                    "rol": rol,
                    "kimlik_onayli": k["kimlik_onayli"],
                    "baret_durum": baret_durum,
                    "baret_renk": baret_renk,
                    "yelek_durum": yelek_durum,
                    "durum": genel_durum,
                    "hatalar": hatalar,
                }
                self._durum_degisimi_kaydet(veri)
                sonuclar.append(veri)

            sonuclar.sort(key=lambda item: item["kutu"][0])
            return sonuclar, gosterilecek_baretler, gosterilecek_yelekler

    # ana denetim dongusu
    def _dongu(self):
        son_kare_id = -1
        while not self._dur_event.is_set():
            kare, kare_id = self.kamera.kare_al()
            if kare is None or kare_id == son_kare_id:
                self._dur_event.wait(0.01)
                continue
            son_kare_id = kare_id

            try:
                yuzler = self.dedektor.tespit_et(kare)
                baretler, yelekler = baret_ve_yelek_tespit_et(self.yolo, kare)
                kisiler, temiz_baretler, temiz_yelekler = self._eslestir_ve_guncelle(
                    kare, yuzler, baretler, yelekler
                )
                with self.lock:
                    self.son_kisiler = kisiler
                    self.son_baretler = temiz_baretler
                    self.son_yelekler = temiz_yelekler
            except Exception as e:  # noqa: BLE001
                print(f"[HATA] Analiz döngüsünde hata oluştu: {e}")
                self._dur_event.wait(0.05)

    def sonuclari_al(self):
        with self.lock:
            return (
                list(self.son_kisiler),
                list(self.son_baretler),
                list(self.son_yelekler),
                list(self.ihlal_loglari),
            )

    def durdur(self):
        self._dur_event.set()
        if (
            self.thread is not None
            and self.thread is not threading.current_thread()
            and self.thread.is_alive()
        ):
            self.thread.join(timeout=1.5)
