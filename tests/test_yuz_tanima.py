import threading

import numpy as np
import pytest

import yuz_tanima
from yuz_tanima import KimlikMotoru


class _SahteDedektor:
    def __init__(self, yuz_var: bool = True, kirpim_bos: bool = False):
        self.yuz_var = yuz_var
        self.kirpim_bos = kirpim_bos

    def tespit_et(self, kare, hedef_w: int = 960):
        if not self.yuz_var:
            return []
        return [{"kutu": (10, 10, 80, 80), "noktalar": []}]

    def yuz_kirp(self, kare, yuz_verisi):
        if self.kirpim_bos:
            return None
        return kare[:112, :112].copy()


class _SahteDeepFace:
    def __init__(self, vektor_fn=None):
        self.vektor_fn = vektor_fn
        self.cagri_sayisi = 0

    def represent(self, img_path, **kwargs):
        self.cagri_sayisi += 1
        # ilk cagri _modeli_hazirla isinma adimi
        if self.cagri_sayisi == 1:
            return [{"embedding": [1.0, 0.0, 0.0, 0.0]}]
        if self.vektor_fn is not None:
            return self.vektor_fn(img_path)
        return [{"embedding": [1.0, 0.0, 0.0, 0.0]}]


def _sahte_kare(deger: int = 120) -> np.ndarray:
    return np.full((120, 120, 3), deger, dtype=np.uint8)


@pytest.fixture
def motor_kur(monkeypatch, tmp_path):
    acilan_motorlar = []

    def _olustur(yuz_var: bool = True, kirpim_bos: bool = False, vektor_fn=None):
        monkeypatch.setattr(yuz_tanima, "VERITABANI_YOLU", str(tmp_path))
        monkeypatch.setattr(yuz_tanima, "DeepFace", _SahteDeepFace(vektor_fn))
        motor = KimlikMotoru(_SahteDedektor(yuz_var=yuz_var, kirpim_bos=kirpim_bos))
        acilan_motorlar.append(motor)
        return motor

    yield _olustur

    for motor in acilan_motorlar:
        motor.durdur()
        assert not motor.thread.is_alive()


# [VERI] gecerli kayit, listeleme ve silme akisi
def test_gecerli_personel_ekleme_ve_silme(motor_kur, tmp_path):
    motor = motor_kur()

    ok, mesaj = motor.yeni_kisi_ekle("Mahmud Gürpınar", "muhendis", _sahte_kare(100))
    assert ok is True
    assert "Mahmud Gürpınar" in mesaj
    assert (tmp_path / "Mahmud_Gürpınar_muhendis.jpg").exists()
    assert motor.kayitli_personelleri_listele() == [("Mahmud Gürpınar", "Mühendis", 1)]
    assert len(motor.kayitlar) == 1

    ok2, _ = motor.yeni_kisi_ekle("Mahmud Gürpınar", "muhendis", _sahte_kare(110))
    assert ok2 is True
    assert (tmp_path / "Mahmud_Gürpınar_muhendis_2.jpg").exists()
    assert motor.kayitli_personelleri_listele() == [("Mahmud Gürpınar", "Mühendis", 2)]

    sil_ok, sil_mesaj = motor.kisi_sil("Mahmud Gürpınar")
    assert sil_ok is True
    assert "2 fotoğraf" in sil_mesaj
    assert list(tmp_path.iterdir()) == []
    assert motor.kayitlar == []
    assert motor.kayitli_personelleri_listele() == []

    yok_ok, _ = motor.kisi_sil("Olmayan Kişi")
    assert yok_ok is False


# [IS-MANTIGI] kosinus mesafesi eslestirme ve arka plan kuyrugu
def test_kosinus_mesafesi_eslestirme(motor_kur):
    def _vektor_haritasi(img):
        ort = float(np.mean(img))
        if ort < 80:
            return [{"embedding": [1.0, 0.0, 0.0, 0.0]}]
        if ort < 160:
            return [{"embedding": [0.0, 1.0, 0.0, 0.0]}]
        return [{"embedding": [0.98, 0.20, 0.0, 0.0]}]

    motor = motor_kur(vektor_fn=_vektor_haritasi)
    assert motor.yeni_kisi_ekle("Ali Yılmaz", "muhendis", _sahte_kare(40))[0] is True
    assert motor.yeni_kisi_ekle("Ayşe Kaya", "isci", _sahte_kare(120))[0] is True

    sonuc_hazir = threading.Event()
    yakalanan = {}

    def _callback(kid, adaylar):
        yakalanan["kid"] = kid
        yakalanan["adaylar"] = adaylar
        sonuc_hazir.set()

    motor.sonuc_callback = _callback
    assert motor.is_ekle(7, _sahte_kare(220)) is True
    assert sonuc_hazir.wait(timeout=2.0) is True

    adaylar = yakalanan["adaylar"]
    assert yakalanan["kid"] == 7
    assert adaylar[0][1] == "Ali Yılmaz"
    assert adaylar[0][2] == "Mühendis"
    beklenen_mesafe = 1.0 - (0.98 / float(np.hypot(0.98, 0.20)))
    assert adaylar[0][0] == pytest.approx(beklenen_mesafe, abs=1e-5)
    assert adaylar[0][0] < adaylar[1][0]

    motor.durdur()
    assert not motor.thread.is_alive()


# [VERI] path traversal ve gecersiz isim reddi
@pytest.mark.parametrize(
    "gecersiz_isim",
    [
        "../../evil",
        "ali:veli",
        "../a/b",
        r"..\gizli",
        "",
        "   ",
        "!@#$%^&*()",
        "___",
        "---",
    ],
)
def test_path_traversal_ve_gecersiz_isim_reddi(motor_kur, tmp_path, gecersiz_isim):
    motor = motor_kur()
    ok, _ = motor.yeni_kisi_ekle(gecersiz_isim, "muhendis", _sahte_kare())

    assert ok is False
    assert list(tmp_path.iterdir()) == []
    assert motor.kayitlar == []


def test_path_traversal_rol_kodu_reddi(motor_kur, tmp_path):
    motor = motor_kur()
    ok, _ = motor.yeni_kisi_ekle("Ali Veli", "../../evil", _sahte_kare())

    assert ok is False
    assert list(tmp_path.iterdir()) == []
    assert motor.kayitlar == []


# [VERI] yuz tespit edilmezse diske yazma yapilmaz
def test_yuz_tespit_edilmezse_kayit_reddedilir(motor_kur, tmp_path):
    motor = motor_kur(yuz_var=False)
    ok, mesaj = motor.yeni_kisi_ekle("Ali Veli", "muhendis", _sahte_kare())

    assert ok is False
    assert "yüz" in mesaj.lower()
    assert list(tmp_path.iterdir()) == []
    assert motor.kayitlar == []


# [VERI] embedding hatasinda yetim dosya birakilmaz
@pytest.mark.parametrize(
    "hatali_vektor_fn",
    [
        lambda img: [],
        lambda img: [{"embedding": [0.0, 0.0, 0.0, 0.0]}],
        lambda img: (_ for _ in ()).throw(RuntimeError("model hatasi")),
    ],
)
def test_embedding_hatasinda_yetim_dosya_olmaz(motor_kur, tmp_path, hatali_vektor_fn):
    motor = motor_kur(vektor_fn=hatali_vektor_fn)
    ok, _ = motor.yeni_kisi_ekle("Ali Veli", "isci", _sahte_kare())

    assert ok is False
    assert list(tmp_path.glob("*.jpg")) == []
    assert list(tmp_path.iterdir()) == []
    assert motor.kayitlar == []
