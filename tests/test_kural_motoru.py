import os

import numpy as np
import pytest

import kural_motoru
from ayarlar import YUZ_TANIMA_ESIGI
from kural_motoru import GuvenlikMotoru, kutu_iou


class _SahteKamera:
    def kare_al(self):
        return None, 0


class _SahteDedektor:
    def yuz_kirp(self, kare, yuz_verisi):
        return np.zeros((112, 112, 3), dtype=np.uint8)


class _SahteKimlik:
    def __init__(self, esik: float = YUZ_TANIMA_ESIGI):
        self.esik = esik
        self.sonuc_callback = None
        self.kuyruga_eklenenler = []

    def is_ekle(self, kid: int, yuz) -> bool:
        self.kuyruga_eklenenler.append(kid)
        return True


class _SahteThread:
    def __init__(self, target=None, daemon=None):
        self.target = target
        self.daemon = daemon

    def start(self):
        return None


def _yuz_olustur(x: int, y: int, w: int = 100, h: int = 100):
    return {
        "kutu": (x, y, w, h),
        "noktalar": [
            (x + w * 0.30, y + h * 0.35),
            (x + w * 0.70, y + h * 0.35),
            (x + w * 0.50, y + h * 0.55),
            (x + w * 0.35, y + h * 0.78),
            (x + w * 0.65, y + h * 0.78),
        ],
    }


def _saat_kur(monkeypatch, baslangic: float = 1000.0):
    saat = {"t": baslangic}
    monkeypatch.setattr(kural_motoru.time, "time", lambda: saat["t"])
    return saat


def _motor_olustur(monkeypatch, tmp_path):
    monkeypatch.setattr(kural_motoru, "IHLAL_KLASORU", str(tmp_path))
    monkeypatch.setattr(kural_motoru.threading, "Thread", _SahteThread)
    return GuvenlikMotoru(_SahteKamera(), None, _SahteDedektor(), _SahteKimlik())


def _kisi_hazirla(motor, saat, yuz, isim=None, rol="Bilinmiyor", onayli=False):
    kare = np.zeros((720, 1280, 3), dtype=np.uint8)
    for _ in range(4):
        saat["t"] += 0.20
        motor._eslestir_ve_guncelle(kare, [yuz], [], [])
    kid = next(iter(motor.aktif_kisiler))
    if isim is not None:
        kisi = motor.aktif_kisiler[kid]
        kisi["isim"] = isim
        kisi["rol"] = rol
        kisi["kimlik_onayli"] = onayli
        kisi["baret_gecmis"].clear()
        kisi["renk_gecmis"].clear()
        kisi["yelek_gecmis"].clear()
    return kid, kare


def test_kutu_iou_temel_durumlar():
    assert kutu_iou((10, 10, 50, 50), (10, 10, 50, 50)) == pytest.approx(1.0)
    assert kutu_iou((0, 0, 50, 50), (100, 100, 50, 50)) == 0.0
    assert kutu_iou((0, 0, 100, 100), (50, 50, 100, 100)) == pytest.approx(2500.0 / 17500.0)


def test_coklu_kisi_takibi_kimlik_korur(monkeypatch, tmp_path):
    saat = _saat_kur(monkeypatch)
    motor = _motor_olustur(monkeypatch, tmp_path)
    kare = np.zeros((720, 1280, 3), dtype=np.uint8)

    yuz1 = _yuz_olustur(150, 200)
    yuz2 = _yuz_olustur(550, 200)
    motor._eslestir_ve_guncelle(kare, [yuz1, yuz2], [], [])
    ilk_idler = {k["kutu"][0]: kid for kid, k in motor.aktif_kisiler.items()}
    assert len(ilk_idler) == 2

    saat["t"] += 0.10
    motor._eslestir_ve_guncelle(kare, [_yuz_olustur(160, 205), _yuz_olustur(540, 198)], [], [])
    yeni_idler = {k["kutu"][0]: kid for kid, k in motor.aktif_kisiler.items()}

    assert yeni_idler[160] == ilk_idler[150]
    assert yeni_idler[540] == ilk_idler[550]
    assert motor.aktif_kisiler[ilk_idler[150]]["kare_sayisi"] == 2


def test_baret_kafa_ustu_kabul_elde_ve_yuksekte_red(monkeypatch, tmp_path):
    saat = _saat_kur(monkeypatch)
    motor = _motor_olustur(monkeypatch, tmp_path)
    yuz = _yuz_olustur(200, 200, 100, 100)
    yelek = [{"kutu": (150, 310, 350, 540), "guven": 0.90}]

    # bas ustundeki beyaz baret kabul edilir
    kid, kare = _kisi_hazirla(motor, saat, yuz, isim="Ali", rol="Mühendis", onayli=True)
    saat["t"] += 0.10
    sonuclar, _, _ = motor._eslestir_ve_guncelle(
        kare,
        [yuz],
        [{"kutu": (190, 120, 310, 210), "renk": "Beyaz", "guven": 0.90}],
        yelek,
    )
    assert sonuclar[0]["baret_durum"] == "DOĞRU"
    assert sonuclar[0]["durum"] == "GÜVENLİ"

    # elde tutulan baret (govde hizasinda) reddedilir
    motor.aktif_kisiler[kid]["baret_gecmis"].clear()
    motor.aktif_kisiler[kid]["renk_gecmis"].clear()
    saat["t"] += 0.10
    sonuclar, _, _ = motor._eslestir_ve_guncelle(
        kare,
        [yuz],
        [{"kutu": (190, 380, 310, 470), "renk": "Beyaz", "guven": 0.90}],
        yelek,
    )
    assert sonuclar[0]["baret_durum"] == "YOK"
    assert "Baret Yok" in sonuclar[0]["hatalar"]

    # kafa ustunden fazla havada tutulan baret reddedilir
    motor.aktif_kisiler[kid]["baret_gecmis"].clear()
    motor.aktif_kisiler[kid]["renk_gecmis"].clear()
    saat["t"] += 0.10
    sonuclar, _, _ = motor._eslestir_ve_guncelle(
        kare,
        [yuz],
        [{"kutu": (190, 40, 310, 120), "renk": "Beyaz", "guven": 0.90}],
        yelek,
    )
    assert sonuclar[0]["baret_durum"] == "YOK"
    assert sonuclar[0]["durum"] == "İHLAL"


def test_yelek_govde_eslestirmesi(monkeypatch, tmp_path):
    saat = _saat_kur(monkeypatch)
    motor = _motor_olustur(monkeypatch, tmp_path)
    yuz = _yuz_olustur(200, 200, 100, 100)
    baret = [{"kutu": (190, 120, 310, 210), "renk": "Beyaz", "guven": 0.90}]

    kid, kare = _kisi_hazirla(motor, saat, yuz, isim="Deniz", rol="Mühendis", onayli=True)

    # govde hizasindaki yelek eslesir
    saat["t"] += 0.10
    sonuclar, _, _ = motor._eslestir_ve_guncelle(
        kare, [yuz], baret, [{"kutu": (150, 310, 350, 540), "guven": 0.88}]
    )
    assert sonuclar[0]["yelek_durum"] == "VAR"
    assert sonuclar[0]["durum"] == "GÜVENLİ"

    # uzaktaki yelek eslesmez
    motor.aktif_kisiler[kid]["yelek_gecmis"].clear()
    saat["t"] += 0.10
    sonuclar, _, _ = motor._eslestir_ve_guncelle(
        kare, [yuz], baret, [{"kutu": (600, 310, 800, 540), "guven": 0.88}]
    )
    assert sonuclar[0]["yelek_durum"] == "YOK"
    assert "Yelek Yok" in sonuclar[0]["hatalar"]


@pytest.mark.parametrize(
    ("isim", "rol", "onayli", "baret_renk", "yelek_var", "beklenen_durum", "beklenen_baret"),
    [
        ("Ali", "Mühendis", True, "Beyaz", True, "GÜVENLİ", "DOĞRU"),
        ("Ali", "Mühendis", True, "Sarı", True, "İHLAL", "YANLIŞ"),
        ("Veli", "İşçi", True, "Sarı", True, "GÜVENLİ", "DOĞRU"),
        ("Veli", "İşçi", True, "Beyaz", True, "İHLAL", "YANLIŞ"),
        ("Veli", "İşçi", True, None, False, "İHLAL", "YOK"),
        ("Yabancı", "Bilinmiyor", False, "Sarı", True, "YABANCI", "YABANCI_VAR"),
        ("Yabancı", "Bilinmiyor", False, "Sarı", False, "İHLAL", "YABANCI_VAR"),
        ("Yabancı", "Bilinmiyor", False, None, True, "İHLAL", "YOK"),
    ],
)
def test_rol_kural_degerlendirmesi(
    monkeypatch,
    tmp_path,
    isim,
    rol,
    onayli,
    baret_renk,
    yelek_var,
    beklenen_durum,
    beklenen_baret,
):
    saat = _saat_kur(monkeypatch)
    motor = _motor_olustur(monkeypatch, tmp_path)
    yuz = _yuz_olustur(200, 200, 100, 100)
    _, kare = _kisi_hazirla(motor, saat, yuz, isim=isim, rol=rol, onayli=onayli)

    baretler = (
        [{"kutu": (190, 120, 310, 210), "renk": baret_renk, "guven": 0.90}]
        if baret_renk
        else []
    )
    yelekler = [{"kutu": (150, 310, 350, 540), "guven": 0.90}] if yelek_var else []

    saat["t"] += 0.10
    sonuclar, _, _ = motor._eslestir_ve_guncelle(kare, [yuz], baretler, yelekler)
    assert sonuclar[0]["durum"] == beklenen_durum
    assert sonuclar[0]["baret_durum"] == beklenen_baret


def test_kimlik_kilidi_esikleri_ve_cakisma(monkeypatch, tmp_path):
    _saat_kur(monkeypatch)
    motor = _motor_olustur(monkeypatch, tmp_path)
    kare = np.zeros((720, 1280, 3), dtype=np.uint8)

    # hizli kilit (<= 0.46) tek oyda onaylanir
    motor._eslestir_ve_guncelle(kare, [_yuz_olustur(100, 200)], [], [])
    kid1 = next(iter(motor.aktif_kisiler))
    motor._kimlik_guncelle(kid1, [(0.42, "Ayşe", "Mühendis")])
    assert motor.aktif_kisiler[kid1]["kimlik_onayli"] is True
    assert motor.aktif_kisiler[kid1]["isim"] == "Ayşe"

    # orta mesafe (0.46 < d <= 0.62) iki oyla onaylanir
    motor._eslestir_ve_guncelle(kare, [_yuz_olustur(100, 200), _yuz_olustur(400, 200)], [], [])
    kid2 = next(k for k in motor.aktif_kisiler if k != kid1)
    motor._kimlik_guncelle(kid2, [(0.55, "Mehmet", "İşçi")])
    assert motor.aktif_kisiler[kid2]["kimlik_onayli"] is False
    motor._kimlik_guncelle(kid2, [(0.54, "Mehmet", "İşçi")])
    assert motor.aktif_kisiler[kid2]["kimlik_onayli"] is True
    assert motor.aktif_kisiler[kid2]["isim"] == "Mehmet"

    # esik ustu 4 oy -> Yabanci
    motor._eslestir_ve_guncelle(
        kare, [_yuz_olustur(100, 200), _yuz_olustur(400, 200), _yuz_olustur(700, 200)], [], []
    )
    kid3 = next(k for k in motor.aktif_kisiler if k not in (kid1, kid2))
    for _ in range(4):
        motor._kimlik_guncelle(kid3, [(0.80, "Bilinmeyen", "İşçi")])
    assert motor.aktif_kisiler[kid3]["isim"] == "Yabancı"
    assert motor.aktif_kisiler[kid3]["kimlik_onayli"] is False

    # daha guclu eslesme (+0.08 marj) onceki kilidi devralir
    motor.aktif_kisiler[kid2]["kimlik_mesafe"] = 0.56
    motor._kimlik_guncelle(kid3, [(0.40, "Mehmet", "İşçi")])
    assert motor.aktif_kisiler[kid3]["kimlik_onayli"] is True
    assert motor.aktif_kisiler[kid3]["isim"] == "Mehmet"
    assert motor.aktif_kisiler[kid2]["kimlik_onayli"] is False
    assert motor.aktif_kisiler[kid2]["isim"] == "Aranıyor..."


def test_ihlal_kaydi_sure_sarti(monkeypatch, tmp_path):
    saat = _saat_kur(monkeypatch)
    motor = _motor_olustur(monkeypatch, tmp_path)
    yuz = _yuz_olustur(200, 200, 100, 100)
    _, kare = _kisi_hazirla(motor, saat, yuz, isim="Ece", rol="Mühendis", onayli=True)

    # ilk ihlal aninda henuz 1.5 sn gecmedi -> kayit yok
    saat["t"] += 0.10
    motor._eslestir_ve_guncelle(kare, [yuz], [], [])
    assert len(motor.ihlal_loglari) == 0

    # 1.0 sn sonra hala kayit yok
    saat["t"] += 1.00
    motor._eslestir_ve_guncelle(kare, [yuz], [], [])
    assert len(motor.ihlal_loglari) == 0

    # 1.6 sn gectiginde tek satir olarak kaydedilir
    saat["t"] += 0.60
    motor._eslestir_ve_guncelle(kare, [yuz], [], [])
    assert len(motor.ihlal_loglari) == 1
    assert "Ece (Mühendis)" in motor.ihlal_loglari[0]
    assert os.path.exists(os.path.join(tmp_path, "ihlal_gecmisi.txt"))

    # ayni durum devam ederse tekrar kaydedilmez
    saat["t"] += 2.00
    motor._eslestir_ve_guncelle(kare, [yuz], [], [])
    assert len(motor.ihlal_loglari) == 1
