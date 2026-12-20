import numpy as np
import pytest

from nesne_tespit import baret_geometrisi_gecerli, baret_rengi_bul


def _duz_renk_kare(bgr: tuple[int, int, int], w: int = 200, h: int = 200) -> np.ndarray:
    return np.full((h, w, 3), bgr, dtype=np.uint8)


@pytest.mark.parametrize(
    ("kutu", "kare_boyutu", "beklenen"),
    [
        # gecerli kutu ve sinir degerleri
        ((100, 100, 220, 180), (1280, 720), True),
        ((0, 0, 22, 16), (1280, 720), True),
        ((0, 0, 65, 100), (1280, 720), True),
        ((0, 0, 240, 100), (1280, 720), True),
        ((0, 0, 704, 396), (1280, 720), True),
        # asiri kucuk veya ters kutu
        ((0, 0, 21, 20), (1280, 720), False),
        ((0, 0, 30, 15), (1280, 720), False),
        ((100, 100, 100, 100), (1280, 720), False),
        # kare boyutuna gore asiri buyuk kutu (> %55)
        ((0, 0, 705, 350), (1280, 720), False),
        ((0, 0, 400, 397), (1280, 720), False),
        # bozuk en-boy orani (< 0.65 veya > 2.40)
        ((0, 0, 64, 100), (1280, 720), False),
        ((0, 0, 241, 100), (1280, 720), False),
    ],
)
def test_baret_geometrisi_gecerli(kutu, kare_boyutu, beklenen):
    x1, y1, x2, y2 = kutu
    kare_w, kare_h = kare_boyutu
    assert baret_geometrisi_gecerli(x1, y1, x2, y2, kare_w, kare_h) is beklenen


def test_baret_rengi_bul_sari():
    kare = _duz_renk_kare((0, 220, 240))
    assert baret_rengi_bul(kare, 40, 40, 160, 140) == "Sarı"


def test_baret_rengi_bul_beyaz():
    kare = _duz_renk_kare((235, 235, 235))
    assert baret_rengi_bul(kare, 40, 40, 160, 140) == "Beyaz"


def test_baret_rengi_bul_karanlik_golge():
    kare = _duz_renk_kare((20, 20, 20))
    assert baret_rengi_bul(kare, 40, 40, 160, 140) == "Diğer"


@pytest.mark.parametrize(
    "bgr",
    [
        (220, 60, 20),  # mavi
        (30, 30, 210),  # kirmizi
    ],
)
def test_baret_rengi_bul_farkli_renk(bgr):
    kare = _duz_renk_kare(bgr)
    assert baret_rengi_bul(kare, 40, 40, 160, 140) == "Diğer"


def test_baret_rengi_bul_cok_kucuk_kutu_belirsiz():
    kare = _duz_renk_kare((0, 220, 240))
    assert baret_rengi_bul(kare, 50, 50, 54, 54) == "Belirsiz"


def test_baret_rengi_bul_sinir_disi_kutu_guvenli():
    kare = _duz_renk_kare((0, 220, 240))
    assert baret_rengi_bul(kare, -20, -20, 120, 100) == "Sarı"
