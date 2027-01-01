import os
from contextlib import suppress
from pathlib import Path
from tkinter import PanedWindow, TclError, filedialog, messagebox
from tkinter import font as tkfont

import customtkinter as ctk
import cv2
from PIL import Image, ImageDraw, ImageFont, ImageTk
from ultralytics import YOLO

from ayarlar import resim_oku
from kamera import KameraOkuyucu
from kural_motoru import GuvenlikMotoru
from yuz_tanima import KimlikMotoru, YuzDedektoru

# [ARAYUZ] gomulu varlik yollari
VARLIK_DIZINI = Path(__file__).resolve().parent / "assets"
FONT_DIZINI = VARLIK_DIZINI / "fonts"
IKON_YOLU = VARLIK_DIZINI / "app_icon.ico"

# [ARAYUZ] 60/30/10 endustriyel koyu ve acik tema paletleri
TEMALAR = {
    "dark": {
        "bg": "#0A0A0A",
        "panel": "#111111",
        "surface": "#171717",
        "surface_alt": "#141414",
        "surface_hover": "#222222",
        "border": "#262626",
        "sash": "#1C1C1C",
        "text": "#EDEDED",
        "text_muted": "#A1A1A1",
        "accent": "#F59E0B",
        "accent_hover": "#D97706",
        "accent_text": "#0A0A0A",
        "seg_bg": "#0A0A0A",
        "seg_selected": "#262626",
        "seg_selected_hover": "#303030",
        "safe": "#22C55E",
        "safe_bg": "#12281A",
        "safe_text": "#4ADE80",
        "warn": "#F59E0B",
        "warn_bg": "#2B200B",
        "warn_text": "#FBBF24",
        "danger": "#EF4444",
        "danger_bg": "#2A1315",
        "danger_text": "#F87171",
        "neutral": "#737373",
        "neutral_bg": "#1F1F1F",
        "neutral_text": "#D4D4D4",
        "log_text": "#FCA5A5",
        "log_empty": "#A1A1A1",
    },
    "light": {
        "bg": "#FFFFFF",
        "panel": "#FAFAFA",
        "surface": "#FFFFFF",
        "surface_alt": "#F5F5F5",
        "surface_hover": "#EBEBEB",
        "border": "#E5E5E5",
        "sash": "#E5E5E5",
        "text": "#171717",
        "text_muted": "#666666",
        "accent": "#F59E0B",
        "accent_hover": "#D97706",
        "accent_text": "#0A0A0A",
        "seg_bg": "#EFEFEF",
        "seg_selected": "#FFFFFF",
        "seg_selected_hover": "#FFFFFF",
        "safe": "#22C55E",
        "safe_bg": "#ECFDF3",
        "safe_text": "#15803D",
        "warn": "#F59E0B",
        "warn_bg": "#FFFBEB",
        "warn_text": "#B45309",
        "danger": "#EF4444",
        "danger_bg": "#FEF2F2",
        "danger_text": "#B91C1C",
        "neutral": "#737373",
        "neutral_bg": "#F5F5F5",
        "neutral_text": "#525252",
        "log_text": "#B91C1C",
        "log_empty": "#666666",
    },
}

_FONT_KAYDEDILDI = False


# [ARAYUZ] capraz platform PIL font yukleme
def font_yukle(boyut: int = 16, kalin: bool = True):
    gomulu_adaylar = (
        ("DMSans-Bold.ttf", "DMSans-Regular.ttf", "DejaVuSans-Bold.ttf", "DejaVuSans.ttf")
        if kalin
        else ("DMSans-Regular.ttf", "DMSans-Bold.ttf", "DejaVuSans.ttf")
    )
    for dosya in gomulu_adaylar:
        yol = FONT_DIZINI / dosya
        if yol.is_file():
            try:
                return ImageFont.truetype(str(yol), boyut)
            except OSError as e:
                print(f"[HATA] Gömülü font yüklenemedi ({yol.name}): {e}")

    for sistem_fontu in ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf", "LiberationSans-Regular.ttf", "arial.ttf"):
        with suppress(OSError):
            return ImageFont.truetype(sistem_fontu, boyut)
    return ImageFont.load_default()


# [ARAYUZ] gomulu masaustu fontlarini kaydet
def arayuz_fontlarini_kaydet():
    global _FONT_KAYDEDILDI
    if _FONT_KAYDEDILDI:
        return
    for dosya in ("DMSans-Regular.ttf", "DMSans-Bold.ttf", "JetBrainsMono-Regular.ttf"):
        yol = FONT_DIZINI / dosya
        if yol.is_file():
            with suppress(Exception):
                ctk.FontManager.load_font(str(yol))
    _FONT_KAYDEDILDI = True


def ui_font_ailesi(mono: bool = False) -> str:
    adaylar = (
        ("JetBrains Mono", "Consolas", "DejaVu Sans Mono", "Courier New")
        if mono
        else ("DM Sans", "Segoe UI", "DejaVu Sans", "Arial")
    )
    mevcut = set()
    with suppress(Exception):
        mevcut = set(tkfont.families())
    for aile in adaylar:
        if aile in mevcut:
            return aile
    return adaylar[1] if mono else adaylar[-1]


# [ARAYUZ] capraz platform pencere ikonu
def pencere_ikonu_uygula(pencere):
    if not IKON_YOLU.is_file():
        return
    try:
        if os.name == "nt":
            pencere.iconbitmap(str(IKON_YOLU))
        else:
            with Image.open(IKON_YOLU) as ikon_img:
                ikon_foto = ImageTk.PhotoImage(ikon_img.convert("RGBA"))
            pencere.wm_iconphoto(True, ikon_foto)
            pencere._ikon_foto = ikon_foto
    except Exception as e:  # noqa: BLE001
        print(f"[HATA] Pencere ikonu ayarlanamadı: {e}")


# [ARAYUZ] personel ekleme silme penceresi
class PersonelYonetimPenceresi(ctk.CTkToplevel):
    def __init__(
        self,
        ust,
        kamera: KameraOkuyucu,
        kimlik: KimlikMotoru,
        motor: GuvenlikMotoru,
        tema_modu: str = "dark",
    ):
        super().__init__(ust)
        self.title("Personel Yönetimi")
        self.geometry("450x430")
        self.resizable(False, False)
        pencere_ikonu_uygula(self)
        self.after(250, lambda: self.winfo_exists() and pencere_ikonu_uygula(self))
        self.grab_set()

        self.kamera = kamera
        self.kimlik = kimlik
        self.motor = motor
        self.tema_modu = tema_modu if tema_modu in TEMALAR else "dark"
        self.sans_aile = ui_font_ailesi(mono=False)
        self.mono_aile = ui_font_ailesi(mono=True)

        self.sekmeler = ctk.CTkTabview(self, corner_radius=10, border_width=1)
        self.sekmeler.pack(fill="both", expand=True, padx=14, pady=14)

        ekle_sekme = self.sekmeler.add("Personel Ekle")
        sil_sekme = self.sekmeler.add("Personel Sil")

        self._ekle_sekmesini_kur(ekle_sekme)
        self._sil_sekmesini_kur(sil_sekme)
        self.temayi_uygula(self.tema_modu)

    def _ekle_sekmesini_kur(self, ust):
        self.ekle_baslik = ctk.CTkLabel(
            ust, text="Yeni Personel Kaydı", font=(self.sans_aile, 17, "bold"), anchor="w"
        )
        self.ekle_baslik.pack(fill="x", padx=18, pady=(10, 12))

        self.isim_lbl = ctk.CTkLabel(
            ust, text="Ad Soyad", font=(self.sans_aile, 12, "bold"), anchor="w"
        )
        self.isim_lbl.pack(fill="x", padx=18)
        self.isim_giris = ctk.CTkEntry(
            ust,
            placeholder_text="Örn: Mahmud Gürpınar",
            height=36,
            corner_radius=6,
            border_width=1,
            font=(self.sans_aile, 13),
        )
        self.isim_giris.pack(fill="x", padx=18, pady=(4, 12))

        self.rol_lbl = ctk.CTkLabel(
            ust, text="Görev (Baret Kuralı)", font=(self.sans_aile, 12, "bold"), anchor="w"
        )
        self.rol_lbl.pack(fill="x", padx=18)
        self.rol_secim = ctk.CTkSegmentedButton(
            ust,
            values=["Mühendis (Beyaz)", "İşçi (Sarı)"],
            height=34,
            corner_radius=6,
            font=(self.sans_aile, 12, "bold"),
        )
        self.rol_secim.set("Mühendis (Beyaz)")
        self.rol_secim.pack(fill="x", padx=18, pady=(4, 16))

        self.kamera_btn = ctk.CTkButton(
            ust,
            text="Kameradan Çek ve Kaydet",
            height=38,
            corner_radius=8,
            font=(self.sans_aile, 13, "bold"),
            command=self._kameradan_kaydet,
        )
        self.kamera_btn.pack(fill="x", padx=18, pady=(0, 8))

        self.dosya_btn = ctk.CTkButton(
            ust,
            text="Dosyadan Fotoğraf Seç",
            height=38,
            corner_radius=8,
            border_width=1,
            font=(self.sans_aile, 13, "bold"),
            command=self._dosyadan_kaydet,
        )
        self.dosya_btn.pack(fill="x", padx=18, pady=(0, 6))

        self.durum_lbl = ctk.CTkLabel(
            ust, text="", font=(self.sans_aile, 12), wraplength=370, anchor="w", justify="left"
        )
        self.durum_lbl.pack(fill="x", padx=18, pady=(4, 0))

    def _sil_sekmesini_kur(self, ust):
        self.sil_baslik = ctk.CTkLabel(
            ust, text="Kayıtlı Personeller", font=(self.sans_aile, 16, "bold"), anchor="w"
        )
        self.sil_baslik.pack(fill="x", padx=12, pady=(8, 8))

        self.sil_liste = ctk.CTkScrollableFrame(ust, corner_radius=8, border_width=1)
        self.sil_liste.pack(fill="both", expand=True, padx=10, pady=(0, 8))

    def temayi_uygula(self, tema_modu: str):
        self.tema_modu = tema_modu if tema_modu in TEMALAR else "dark"
        t = TEMALAR[self.tema_modu]

        self.configure(fg_color=t["bg"])
        self.sekmeler.configure(
            fg_color=t["panel"],
            border_color=t["border"],
            segmented_button_fg_color=t["seg_bg"],
            segmented_button_selected_color=t["seg_selected"],
            segmented_button_selected_hover_color=t["seg_selected_hover"],
            segmented_button_unselected_color=t["seg_bg"],
            segmented_button_unselected_hover_color=t["surface_hover"],
            text_color=t["text"],
        )
        self.ekle_baslik.configure(text_color=t["text"])
        self.isim_lbl.configure(text_color=t["text_muted"])
        self.rol_lbl.configure(text_color=t["text_muted"])
        self.isim_giris.configure(
            fg_color=t["surface"],
            border_color=t["border"],
            text_color=t["text"],
            placeholder_text_color=t["text_muted"],
        )
        self.rol_secim.configure(
            fg_color=t["seg_bg"],
            selected_color=t["seg_selected"],
            selected_hover_color=t["seg_selected_hover"],
            unselected_color=t["seg_bg"],
            unselected_hover_color=t["surface_hover"],
            text_color=t["text"],
        )
        self.kamera_btn.configure(
            fg_color=t["accent"],
            hover_color=t["accent_hover"],
            text_color=t["accent_text"],
        )
        self.dosya_btn.configure(
            fg_color=t["surface"],
            hover_color=t["surface_hover"],
            border_color=t["border"],
            text_color=t["text"],
        )
        self.durum_lbl.configure(text_color=t["danger_text"])

        self.sil_baslik.configure(text_color=t["text"])
        self.sil_liste.configure(
            fg_color=t["bg"],
            border_color=t["border"],
            scrollbar_button_color=t["border"],
            scrollbar_button_hover_color=t["neutral"],
        )
        self._sil_listesini_yenile()

    def _sil_listesini_yenile(self):
        t = TEMALAR[self.tema_modu]
        for w in self.sil_liste.winfo_children():
            w.destroy()

        personeller = self.kimlik.kayitli_personelleri_listele()
        if not personeller:
            ctk.CTkLabel(
                self.sil_liste,
                text="Kayıtlı personel bulunmuyor.",
                font=(self.sans_aile, 13),
                text_color=t["text_muted"],
            ).pack(pady=32)
            return

        for isim, rol, dosya_sayisi in personeller:
            satir = ctk.CTkFrame(
                self.sil_liste,
                fg_color=t["surface"],
                border_color=t["border"],
                border_width=1,
                corner_radius=8,
            )
            satir.pack(fill="x", padx=4, pady=4)

            bilgi = ctk.CTkFrame(satir, fg_color="transparent")
            bilgi.pack(side="left", fill="x", expand=True, padx=12, pady=8)
            ctk.CTkLabel(
                bilgi, text=isim, font=(self.sans_aile, 14, "bold"), text_color=t["text"], anchor="w"
            ).pack(anchor="w")

            alt_metin = f"{rol} · {dosya_sayisi} foto" if dosya_sayisi > 1 else rol
            ctk.CTkLabel(
                bilgi, text=alt_metin, font=(self.mono_aile, 11), text_color=t["text_muted"], anchor="w"
            ).pack(anchor="w")

            ctk.CTkButton(
                satir,
                text="Sil",
                width=58,
                height=30,
                corner_radius=6,
                fg_color=t["danger_bg"],
                hover_color=t["surface_hover"],
                border_width=1,
                border_color=t["danger"],
                text_color=t["danger_text"],
                font=(self.sans_aile, 12, "bold"),
                command=lambda ad=isim, r=rol: self._personel_sil(ad, r),
            ).pack(side="right", padx=10, pady=8)

    def _personel_sil(self, isim: str, rol: str):
        onay = messagebox.askyesno(
            "Personel Sil",
            f"{isim} ({rol}) kaydını silmek istediğinize emin misiniz?",
            parent=self,
        )
        if not onay:
            return
        ok, mesaj = self.kimlik.kisi_sil(isim)
        if ok:
            self.motor.kisileri_sifirla()
            self._sil_listesini_yenile()
        else:
            messagebox.showerror("Hata", mesaj, parent=self)

    def _girdi_al(self):
        isim = self.isim_giris.get().strip()
        if not isim:
            self.durum_lbl.configure(text="Lütfen bir isim girin!")
            return None, None
        rol = "muhendis" if "Mühendis" in self.rol_secim.get() else "isci"
        return isim, rol

    # [ARAYUZ] kameradan fotograf cekme
    def _kameradan_kaydet(self):
        self.durum_lbl.configure(text="")
        isim, rol = self._girdi_al()
        if not isim:
            return
        kare, _ = self.kamera.kare_al()
        if kare is None:
            self.durum_lbl.configure(text="Kamera görüntüsü alınamadı, tekrar deneyin!")
            return
        self._kaydet(isim, rol, kare)

    # [ARAYUZ] dosyadan fotograf secme
    def _dosyadan_kaydet(self):
        self.durum_lbl.configure(text="")
        isim, rol = self._girdi_al()
        if not isim:
            return
        yol = filedialog.askopenfilename(
            title="Fotoğraf Seç", filetypes=[("Resimler", "*.jpg *.jpeg *.png")], parent=self
        )
        if not yol:
            return
        resim = resim_oku(yol)
        if resim is None:
            self.durum_lbl.configure(text="Seçilen fotoğraf okunamadı.")
            return
        self._kaydet(isim, rol, resim)

    def _kaydet(self, isim: str, rol: str, resim):
        ok, mesaj = self.kimlik.yeni_kisi_ekle(isim, rol, resim)
        if ok:
            self.motor.kisileri_sifirla()
            self._sil_listesini_yenile()
            messagebox.showinfo("Başarılı", mesaj, parent=self)
            self.destroy()
        else:
            self.durum_lbl.configure(text=mesaj)


# [ARAYUZ] ana pencere ve canli denetim panosu
class IsGuvenligiUygulamasi(ctk.CTk):
    def __init__(self, yolo: YOLO, dedektor: YuzDedektoru, kimlik: KimlikMotoru):
        arayuz_fontlarini_kaydet()
        super().__init__()
        self.title("Şantiye İş Güvenliği Denetim Sistemi")
        self.geometry("1320x720")
        self.minsize(1120, 640)
        self.tema_modu = "dark"
        ctk.set_appearance_mode(self.tema_modu)
        pencere_ikonu_uygula(self)

        self.kimlik = kimlik
        self.kamera = KameraOkuyucu()
        self.motor = GuvenlikMotoru(self.kamera, yolo, dedektor, kimlik)

        self.sans_aile = ui_font_ailesi(mono=False)
        self.mono_aile = ui_font_ailesi(mono=True)
        self.font_buyuk = font_yukle(16, kalin=True)
        self.font_kucuk = font_yukle(13, kalin=True)
        self.son_tablo_imza = None
        self.son_kisiler_onbellek = []
        self.son_log_metni = ""
        self.son_log_var = False
        self._personel_penceresi = None
        self._kapaniyor = False
        self._tam_ekran_after_id = None
        self._guncelle_after_id = None

        self._arayuzu_kur()
        self._temayi_uygula()
        self._tam_ekran_after_id = self.after(0, self._tam_ekran_yap)
        self.protocol("WM_DELETE_WINDOW", self._kapat)
        self._guncelle_after_id = self.after(30, self._ekrani_guncelle)

    def _tam_ekran_yap(self):
        self._tam_ekran_after_id = None
        if self._kapaniyor:
            return
        try:
            self.state("zoomed")
        except Exception:  # noqa: BLE001
            try:
                self.attributes("-zoomed", True)
            except Exception as e:  # noqa: BLE001
                print(f"[HATA] Tam ekran açılamadı: {e}")

    def _arayuzu_kur(self):
        t = TEMALAR[self.tema_modu]

        # suruklenebilir bolme paneli
        self.bolme = PanedWindow(
            self, orient="horizontal", bg=t["sash"], sashwidth=6, sashrelief="flat", bd=0
        )
        self.bolme.pack(fill="both", expand=True, padx=12, pady=12)

        # kamera goruntusu alani
        self.video_cerceve = ctk.CTkFrame(self.bolme, corner_radius=10, border_width=1)
        self.video_cerceve.pack_propagate(False)

        self.video_etiketi = ctk.CTkLabel(
            self.video_cerceve, text="Kamera açılıyor...", font=(self.sans_aile, 15)
        )
        self.video_etiketi.pack(expand=True)

        # sag denetim paneli
        self.sag_panel = ctk.CTkFrame(self.bolme, width=480, corner_radius=10, border_width=1)
        self.sag_panel.pack_propagate(False)

        self.bolme.add(self.video_cerceve, minsize=420, stretch="always")
        self.bolme.add(self.sag_panel, minsize=400, width=480, stretch="never")

        # ust baslik ve tek tikla tema gecis dugmesi
        ust_bar = ctk.CTkFrame(self.sag_panel, fg_color="transparent")
        ust_bar.pack(fill="x", padx=16, pady=(14, 10))

        baslik_sol = ctk.CTkFrame(ust_bar, fg_color="transparent")
        baslik_sol.pack(side="left", fill="x", expand=True)

        self.panel_baslik = ctk.CTkLabel(
            baslik_sol,
            text="Canlı Denetim Paneli",
            font=(self.sans_aile, 19, "bold"),
            height=24,
            anchor="w",
        )
        self.panel_baslik.pack(anchor="w")

        self.panel_alt_baslik = ctk.CTkLabel(
            baslik_sol,
            text="KKD & Kimlik İzleme",
            font=(self.mono_aile, 11),
            height=16,
            anchor="w",
        )
        self.panel_alt_baslik.pack(anchor="w", pady=(1, 0))

        self.tema_btn = ctk.CTkButton(
            ust_bar,
            text="Açık",
            width=66,
            height=30,
            corner_radius=6,
            border_width=1,
            font=(self.sans_aile, 12, "bold"),
            command=self._tema_degistir,
        )
        self.tema_btn.pack(side="right", anchor="n", pady=2)

        # 3px sol durum seritli kompakt ozet KPI kartlari
        ozet = ctk.CTkFrame(self.sag_panel, fg_color="transparent", height=68)
        ozet.pack(fill="x", padx=12, pady=(0, 10))
        ozet.grid_propagate(False)
        ozet.grid_rowconfigure(0, weight=1)
        for sutun in range(3):
            ozet.grid_columnconfigure(sutun, weight=1, uniform="kpi")
        self.kpi_kartlar = []
        self.kart_kisi = self._kart(ozet, 0, "KİŞİ", "neutral")
        self.kart_guvenli = self._kart(ozet, 1, "GÜVENLİ", "safe")
        self.kart_ihlal = self._kart(ozet, 2, "İHLAL", "danger")

        # tablo sutun basligi (kaydirma cubugu ve kart ic boslugu ile hizali)
        self.tablo_baslik = ctk.CTkFrame(self.sag_panel, height=32, corner_radius=6, border_width=1)
        self.tablo_baslik.pack(fill="x", padx=16, pady=(0, 6))
        self.tablo_baslik.grid_propagate(False)
        self.tablo_baslik.grid_rowconfigure(0, weight=1)
        self.tablo_baslik.grid_columnconfigure(0, weight=1)

        self.sutun_etiketleri = []
        lbl_personel = ctk.CTkLabel(
            self.tablo_baslik, text="PERSONEL", font=(self.mono_aile, 11, "bold"), height=20, anchor="w"
        )
        lbl_personel.grid(row=0, column=0, sticky="w", padx=(14, 8))
        lbl_baret = ctk.CTkLabel(
            self.tablo_baslik, text="BARET", font=(self.mono_aile, 11, "bold"), width=74, height=20
        )
        lbl_baret.grid(row=0, column=1, padx=4)
        lbl_yelek = ctk.CTkLabel(
            self.tablo_baslik, text="YELEK", font=(self.mono_aile, 11, "bold"), width=74, height=20
        )
        lbl_yelek.grid(row=0, column=2, padx=(4, 32))
        self.sutun_etiketleri.extend((lbl_personel, lbl_baret, lbl_yelek))

        # canli personel tablosu
        self.tablo_alani = ctk.CTkScrollableFrame(self.sag_panel, corner_radius=8, border_width=1)
        self.tablo_alani.pack(fill="both", expand=True, padx=16, pady=(0, 10))

        # ihlal kayit kutusu
        self.log_baslik = ctk.CTkLabel(
            self.sag_panel, text="İhlal Kayıtları", font=(self.sans_aile, 13, "bold"), height=20, anchor="w"
        )
        self.log_baslik.pack(fill="x", padx=18, pady=(0, 4))

        self.log_kutusu = ctk.CTkTextbox(
            self.sag_panel,
            height=104,
            corner_radius=8,
            border_width=1,
            font=(self.mono_aile, 12),
        )
        self.log_kutusu.pack(fill="x", padx=16, pady=(0, 10))
        self.log_kutusu.configure(state="disabled")

        # birincil safety amber eylem dugmesi
        self.personel_btn = ctk.CTkButton(
            self.sag_panel,
            text="Personel Yönetimi",
            height=40,
            corner_radius=8,
            font=(self.sans_aile, 14, "bold"),
            command=self._personel_penceresi_ac,
        )
        self.personel_btn.pack(fill="x", padx=16, pady=(0, 14))

    def _kart(self, ust, sutun: int, baslik: str, serit_anahtar: str):
        kart = ctk.CTkFrame(ust, height=68, corner_radius=8, border_width=1)
        kart.grid(row=0, column=sutun, sticky="nsew", padx=4)
        kart.pack_propagate(False)

        serit = ctk.CTkFrame(kart, width=3, height=44, corner_radius=0)
        serit.pack(side="left", fill="y", padx=(10, 0), pady=12)

        icerik = ctk.CTkFrame(kart, fg_color="transparent", height=48)
        icerik.pack(side="left", fill="both", expand=True, padx=(10, 10), pady=10)

        baslik_lbl = ctk.CTkLabel(
            icerik, text=baslik, font=(self.mono_aile, 10, "bold"), height=14, anchor="w"
        )
        baslik_lbl.pack(anchor="w")

        deger_lbl = ctk.CTkLabel(
            icerik, text="0", font=(self.mono_aile, 24, "bold"), height=30, anchor="w"
        )
        deger_lbl.pack(anchor="w", pady=(2, 0))

        self.kpi_kartlar.append((kart, serit, serit_anahtar, baslik_lbl, deger_lbl))
        return deger_lbl

    # [ARAYUZ] koyu / acik tema gecisi
    def _tema_degistir(self):
        self.tema_modu = "light" if self.tema_modu == "dark" else "dark"
        self._temayi_uygula()

    def _temayi_uygula(self):
        t = TEMALAR[self.tema_modu]
        ctk.set_appearance_mode(self.tema_modu)

        self.configure(fg_color=t["bg"])
        self.bolme.configure(bg=t["sash"])
        self.video_cerceve.configure(fg_color=t["panel"], border_color=t["border"])
        self.video_etiketi.configure(text_color=t["text_muted"])
        self.sag_panel.configure(fg_color=t["panel"], border_color=t["border"])

        self.panel_baslik.configure(text_color=t["text"])
        self.panel_alt_baslik.configure(text_color=t["text_muted"])
        self.tema_btn.configure(
            text="Açık" if self.tema_modu == "dark" else "Koyu",
            fg_color=t["surface"],
            hover_color=t["surface_hover"],
            border_color=t["border"],
            text_color=t["text"],
        )

        for kart, serit, serit_anahtar, baslik_lbl, deger_lbl in self.kpi_kartlar:
            kart.configure(fg_color=t["surface"], border_color=t["border"])
            serit.configure(fg_color=t[serit_anahtar])
            baslik_lbl.configure(text_color=t["text_muted"])
            deger_lbl.configure(text_color=t["text"])

        self.tablo_baslik.configure(fg_color=t["surface_alt"], border_color=t["border"])
        for lbl in self.sutun_etiketleri:
            lbl.configure(text_color=t["text_muted"])

        self.tablo_alani.configure(
            fg_color=t["bg"],
            border_color=t["border"],
            scrollbar_button_color=t["border"],
            scrollbar_button_hover_color=t["neutral"],
        )

        self.log_baslik.configure(text_color=t["text"])
        self.log_kutusu.configure(
            fg_color=t["surface"],
            border_color=t["border"],
            text_color=t["log_text"] if self.son_log_var else t["log_empty"],
            scrollbar_button_color=t["border"],
            scrollbar_button_hover_color=t["neutral"],
        )

        self.personel_btn.configure(
            fg_color=t["accent"],
            hover_color=t["accent_hover"],
            text_color=t["accent_text"],
        )

        self.son_tablo_imza = None
        self._tabloyu_guncelle(self.son_kisiler_onbellek)

        if self._personel_penceresi is not None and self._personel_penceresi.winfo_exists():
            self._personel_penceresi.temayi_uygula(self.tema_modu)

    def _personel_penceresi_ac(self):
        if self._personel_penceresi is not None and self._personel_penceresi.winfo_exists():
            self._personel_penceresi.focus()
            return
        self._personel_penceresi = PersonelYonetimPenceresi(
            self, self.kamera, self.kimlik, self.motor, tema_modu=self.tema_modu
        )

    @staticmethod
    def _kisi_durum_serit_rengi(kisi, tema):
        if kisi["durum"] == "GÜVENLİ":
            return tema["safe"]
        if kisi["durum"] == "İHLAL":
            if kisi["baret_durum"] == "YANLIŞ" and kisi["yelek_durum"] != "YOK":
                return tema["warn"]
            return tema["danger"]
        return tema["neutral"]

    def _rozet_olustur(self, ust, sutun: int, sembol: str, alt: str, ton: str, pad_x, genislik: int = 74):
        t = TEMALAR[self.tema_modu]
        bg = t[f"{ton}_bg"]
        fg = t[f"{ton}_text"]
        cerceve = t[ton] if ton != "neutral" else t["border"]

        rozet = ctk.CTkFrame(
            ust,
            fg_color=bg,
            border_color=cerceve,
            border_width=1,
            width=genislik,
            height=42,
            corner_radius=6,
        )
        rozet.grid(row=0, column=sutun, padx=pad_x)
        rozet.pack_propagate(False)

        if alt:
            ctk.CTkLabel(
                rozet, text=sembol, font=(self.sans_aile, 14, "bold"), text_color=fg, height=18
            ).pack(pady=(3, 0))
            ctk.CTkLabel(
                rozet, text=alt, font=(self.mono_aile, 10, "bold"), text_color=fg, height=14
            ).pack(pady=(0, 3))
        else:
            ctk.CTkLabel(
                rozet, text=sembol, font=(self.sans_aile, 15, "bold"), text_color=fg, height=20
            ).pack(expand=True)

    def _tabloyu_guncelle(self, kisiler):
        self.son_kisiler_onbellek = list(kisiler)
        imza = (
            self.tema_modu,
            tuple(
                (k["isim"], k["rol"], k["baret_durum"], k["baret_renk"], k["yelek_durum"], k["durum"])
                for k in kisiler
            ),
        )
        if imza == self.son_tablo_imza:
            return
        self.son_tablo_imza = imza
        t = TEMALAR[self.tema_modu]

        for w in self.tablo_alani.winfo_children():
            w.destroy()

        if not kisiler:
            ctk.CTkLabel(
                self.tablo_alani,
                text="Kamera açısında personel bekleniyor...",
                font=(self.sans_aile, 13),
                text_color=t["text_muted"],
            ).pack(pady=40)
            return

        for k in kisiler:
            serit_renk = self._kisi_durum_serit_rengi(k, t)
            satir = ctk.CTkFrame(
                self.tablo_alani,
                height=62,
                fg_color=t["surface"],
                border_color=t["border"],
                border_width=1,
                corner_radius=8,
            )
            satir.pack(fill="x", padx=4, pady=3)
            satir.grid_propagate(False)
            satir.grid_rowconfigure(0, weight=1)
            satir.grid_columnconfigure(1, weight=1)

            serit = ctk.CTkFrame(satir, fg_color=serit_renk, width=3, height=40, corner_radius=0)
            serit.grid(row=0, column=0, sticky="ns", padx=(8, 0), pady=11)

            sol_kutu = ctk.CTkFrame(satir, fg_color="transparent", height=40)
            sol_kutu.grid(row=0, column=1, sticky="w", padx=(10, 8))
            ctk.CTkLabel(
                sol_kutu,
                text=k["isim"],
                font=(self.sans_aile, 14, "bold"),
                text_color=t["text"],
                height=20,
                anchor="w",
            ).pack(anchor="w")
            rol_yazi = (
                k["rol"]
                if k["rol"] != "Bilinmiyor"
                else ("Kayıtsız" if k["isim"] == "Yabancı" else "Taranıyor")
            )
            ctk.CTkLabel(
                sol_kutu,
                text=rol_yazi,
                font=(self.sans_aile, 11),
                text_color=t["text_muted"],
                height=16,
                anchor="w",
            ).pack(anchor="w", pady=(1, 0))

            bd = k["baret_durum"]
            if bd == "DOĞRU":
                b_sembol, b_alt, b_ton = "✓", k["baret_renk"], "safe"
            elif bd == "YANLIŞ":
                b_sembol, b_alt, b_ton = "!", k["baret_renk"], "warn"
            elif bd == "YOK":
                b_sembol, b_alt, b_ton = "✗", "Yok", "danger"
            elif bd == "YABANCI_VAR":
                b_sembol, b_alt, b_ton = "?", k["baret_renk"], "neutral"
            else:
                b_sembol, b_alt, b_ton = "...", "", "neutral"
            self._rozet_olustur(satir, 2, b_sembol, b_alt, b_ton, 4, 74)

            yd = k["yelek_durum"]
            if yd == "VAR":
                y_sembol, y_alt, y_ton = "✓", "Var", "safe"
            elif yd == "YOK":
                y_sembol, y_alt, y_ton = "✗", "Yok", "danger"
            else:
                y_sembol, y_alt, y_ton = "...", "", "neutral"
            self._rozet_olustur(satir, 3, y_sembol, y_alt, y_ton, (4, 10), 74)

    # video uzerine kutu cizimi
    def _kare_ciz(self, bgr_kare, kisiler, baretler, yelekler, hedef_w: int, hedef_h: int):
        orj_h, orj_w = bgr_kare.shape[:2]
        ox, oy = hedef_w / float(orj_w), hedef_h / float(orj_h)

        rgb = cv2.cvtColor(cv2.resize(bgr_kare, (hedef_w, hedef_h)), cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        ciz = ImageDraw.Draw(pil_img)

        def etiket(x, y, metin, bg, fg, font):
            bb = ciz.textbbox((x, y), metin, font=font)
            ciz.rectangle([bb[0] - 4, bb[1] - 2, bb[2] + 4, bb[3] + 2], fill=bg)
            ciz.text((x, y), metin, fill=fg, font=font)

        for b in baretler:
            x1, y1, x2, y2 = b["kutu"]
            renk = (
                (245, 158, 11)
                if b["renk"] == "Sarı"
                else (237, 237, 237)
                if b["renk"] == "Beyaz"
                else (161, 161, 161)
            )
            ciz.rectangle([int(x1 * ox), int(y1 * oy), int(x2 * ox), int(y2 * oy)], outline=renk, width=2)
            etiket(
                int(x1 * ox),
                max(2, int(y1 * oy) - 20),
                f"Baret ({b['renk']})",
                renk,
                (10, 10, 10),
                self.font_kucuk,
            )

        for ylk in yelekler:
            x1, y1, x2, y2 = ylk["kutu"]
            ciz.rectangle(
                [int(x1 * ox), int(y1 * oy), int(x2 * ox), int(y2 * oy)],
                outline=(34, 197, 94),
                width=2,
            )
            etiket(
                int(x1 * ox),
                max(2, int(y1 * oy) - 20),
                "Yelek",
                (34, 197, 94),
                (10, 10, 10),
                self.font_kucuk,
            )

        for k in kisiler:
            x, y, w, h = k["kutu"]
            sx1, sy1, sx2, sy2 = int(x * ox), int(y * oy), int((x + w) * ox), int((y + h) * oy)
            if k["durum"] == "GÜVENLİ":
                renk, yazi_renk = (34, 197, 94), (10, 10, 10)
            elif k["durum"] == "İHLAL":
                if k["baret_durum"] == "YANLIŞ" and k["yelek_durum"] != "YOK":
                    renk, yazi_renk = (245, 158, 11), (10, 10, 10)
                else:
                    renk, yazi_renk = (239, 68, 68), (255, 255, 255)
            elif k["durum"] == "YABANCI":
                renk, yazi_renk = (245, 158, 11), (10, 10, 10)
            else:
                renk, yazi_renk = (115, 115, 115), (255, 255, 255)
            ciz.rectangle([sx1, sy1, sx2, sy2], outline=renk, width=3)
            baslik = f"{k['isim']} ({k['rol']})" if k["rol"] != "Bilinmiyor" else k["isim"]
            etiket(sx1, max(2, sy1 - 24), baslik, renk, yazi_renk, self.font_buyuk)

        return pil_img

    # [ARAYUZ] ekran yenileme dongusu
    def _ekrani_guncelle(self):
        self._guncelle_after_id = None
        if self._kapaniyor:
            return

        kare, _ = self.kamera.kare_al()
        kisiler, baretler, yelekler, loglar = self.motor.sonuclari_al()

        if kare is not None:
            alan_w = max(320, self.video_cerceve.winfo_width() - 12)
            alan_h = max(360, self.video_cerceve.winfo_height() - 12)
            kh, kw = kare.shape[:2]
            oran = min(alan_w / float(kw), alan_h / float(kh))
            hw, hh = max(320, int(kw * oran)), max(240, int(kh * oran))

            pil_img = self._kare_ciz(kare, kisiler, baretler, yelekler, hw, hh)
            tk_img = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(hw, hh))
            self.video_etiketi.configure(image=tk_img, text="")
            self.video_etiketi.image = tk_img

        self.kart_kisi.configure(text=str(len(kisiler)))
        self.kart_guvenli.configure(text=str(sum(1 for k in kisiler if k["durum"] == "GÜVENLİ")))
        self.kart_ihlal.configure(text=str(sum(1 for k in kisiler if k["durum"] == "İHLAL")))
        self._tabloyu_guncelle(kisiler)

        log_var = bool(loglar)
        yeni_log = "\n".join(loglar) if log_var else "Kayıtlı personel ihlali bulunmuyor."
        if yeni_log != self.son_log_metni or log_var != self.son_log_var:
            self.son_log_metni = yeni_log
            self.son_log_var = log_var
            t = TEMALAR[self.tema_modu]
            self.log_kutusu.configure(
                state="normal",
                text_color=t["log_text"] if log_var else t["log_empty"],
            )
            self.log_kutusu.delete("0.0", "end")
            self.log_kutusu.insert("0.0", yeni_log)
            self.log_kutusu.configure(state="disabled")

        if not self._kapaniyor:
            self._guncelle_after_id = self.after(30, self._ekrani_guncelle)

    # [ARAYUZ] zamanlayici iptali ve temiz kapanis
    def _kapat(self):
        self._kapaniyor = True
        for after_id in (self._tam_ekran_after_id, self._guncelle_after_id):
            if after_id is not None:
                with suppress(TclError, ValueError):
                    self.after_cancel(after_id)
        self._tam_ekran_after_id = None
        self._guncelle_after_id = None
        if self._personel_penceresi is not None and self._personel_penceresi.winfo_exists():
            with suppress(TclError):
                self._personel_penceresi.destroy()
        self.motor.durdur()
        self.kimlik.durdur()
        self.kamera.durdur()
        self.destroy()
