import pytest

from ayarlar import (
    ARKAPLAN_BARET_ESIK,
    ARKAPLAN_YELEK_ESIK,
    BAS_USTU_BARET_ESIK,
    CIHAZ,
    IHLAL_BEKLEME_SURESI,
    KAMERA_GENISLIK,
    KAMERA_YUKSEKLIK,
    YOLO_GENEL_ESIK,
    YUNET_YUZ_ESIK,
    YUZ_GORUNME_SURESI,
    YUZ_TANIMA_ESIGI,
    dosya_adindan_kisi_coz,
    rol_bilgisi,
    turkce_sadelestir,
)


@pytest.mark.parametrize(
    ("girdi", "beklenen"),
    [
        ("Mühendis", "muhendis"),
        ("İşçi", "isci"),
        ("  ÇĞİÖŞÜçğıöşü  ", "cgiosucgiosu"),
        ("Saha Mühendisi", "saha muhendisi"),
    ],
)
def test_turkce_sadelestir(girdi, beklenen):
    assert turkce_sadelestir(girdi) == beklenen


@pytest.mark.parametrize(
    ("rol_metni", "beklenen"),
    [
        ("Mühendis", ("Mühendis", "Beyaz")),
        ("muhendis", ("Mühendis", "Beyaz")),
        ("MÜHENDİS", ("Mühendis", "Beyaz")),
        ("İşçi", ("İşçi", "Sarı")),
        ("isci", ("İşçi", "Sarı")),
        ("İŞÇİ", ("İşçi", "Sarı")),
        ("Ziyaretçi", ("Bilinmiyor", None)),
        ("", ("Bilinmiyor", None)),
    ],
)
def test_rol_bilgisi(rol_metni, beklenen):
    assert rol_bilgisi(rol_metni) == beklenen


@pytest.mark.parametrize(
    ("dosya_adi", "beklenen"),
    [
        ("Ahmet_muhendis.jpg", ("Ahmet", "Mühendis")),
        ("Ayse_Yilmaz_isci.png", ("Ayse Yilmaz", "İşçi")),
        ("Ali_Veli_muhendis_2.jpg", ("Ali Veli", "Mühendis")),
        ("Mehmet_isci_3.jpeg", ("Mehmet", "İşçi")),
        ("TekIsim.jpg", ("TekIsim", "Bilinmiyor")),
        ("Can_ziyaretci.jpg", ("Can", "Bilinmiyor")),
        ("Ali_Veli_ziyaretci.jpg", ("Ali Veli", "Bilinmiyor")),
        ("Mehmet_Ali_Can_misafir.png", ("Mehmet Ali Can", "Bilinmiyor")),
    ],
)
def test_dosya_adindan_kisi_coz(dosya_adi, beklenen):
    assert dosya_adindan_kisi_coz(dosya_adi) == beklenen


def test_esik_ve_sabit_araliklari():
    assert 0.0 < YOLO_GENEL_ESIK < 1.0
    assert 0.0 < BAS_USTU_BARET_ESIK <= ARKAPLAN_BARET_ESIK < 1.0
    assert 0.0 < ARKAPLAN_YELEK_ESIK < 1.0
    assert 0.0 < YUNET_YUZ_ESIK < 1.0
    assert 0.0 < YUZ_TANIMA_ESIGI < 1.0
    assert YUZ_GORUNME_SURESI > 0.0
    assert IHLAL_BEKLEME_SURESI > 0.0
    assert KAMERA_GENISLIK > 0 and KAMERA_YUKSEKLIK > 0
    assert CIHAZ in (0, "cpu")
