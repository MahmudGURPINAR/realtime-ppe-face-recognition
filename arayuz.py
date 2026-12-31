import os
from contextlib import suppress
from pathlib import Path
from tkinter import PanedWindow, TclError, filedialog, messagebox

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


# [ARAYUZ] capraz platform font yukleme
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


# personel ekleme silme penceresi
class PersonelYonetimPenceresi(ctk.CTkToplevel):
    def __init__(self, ust, kamera: KameraOkuyucu, kimlik: KimlikMotoru, motor: GuvenlikMotoru):
        super().__init__(ust)
        self.title("Personel Yönetimi")
        self.geometry("430x400")
        self.resizable(False, False)
        pencere_ikonu_uygula(self)
        self.after(250, lambda: self.winfo_exists() and pencere_ikonu_uygula(self))
        self.grab_set()

        self.kamera = kamera
        self.kimlik = kimlik
        self.motor = motor

        self.sekmeler = ctk.CTkTabview(self)
        self.sekmeler.pack(fill="both", expand=True, padx=14, pady=12)

        ekle_sekme = self.sekmeler.add("Personel Ekle")
        sil_sekme = self.sekmeler.add("Personel Sil")

        self._ekle_sekmesini_kur(ekle_sekme)
        self._sil_sekmesini_kur(sil_sekme)

    def _ekle_sekmesini_kur(self, ust):
        ctk.CTkLabel(
            ust, text="YENİ PERSONEL KAYDI", font=("Arial", 18, "bold"), text_color="#00a8ff"
        ).pack(pady=10)
        ctk.CTkLabel(ust, text="Ad Soyad:", anchor="w").pack(fill="x", padx=20)
        self.isim_giris = ctk.CTkEntry(ust, placeholder_text="Örn: Mahmud")
        self.isim_giris.pack(fill="x", padx=20, pady=(4, 12))

        ctk.CTkLabel(ust, text="Görev (Baret Kuralı):", anchor="w").pack(fill="x", padx=20)
        self.rol_secim = ctk.CTkSegmentedButton(ust, values=["Mühendis (Beyaz)", "İşçi (Sarı)"])
        self.rol_secim.set("Mühendis (Beyaz)")
        self.rol_secim.pack(fill="x", padx=20, pady=(4, 14))

        ctk.CTkButton(
            ust,
            text="Kameradan Çek ve Kaydet",
            height=38,
            fg_color="#1f8b4c",
            hover_color="#176d3b",
            command=self._kameradan_kaydet,
        ).pack(fill="x", padx=20, pady=5)

        ctk.CTkButton(
            ust,
            text="Dosyadan Fotoğraf Seç",
            height=38,
            command=self._dosyadan_kaydet,
        ).pack(fill="x", padx=20, pady=5)

        self.durum_lbl = ctk.CTkLabel(ust, text="", text_color="#ff6b6b", wraplength=360)
        self.durum_lbl.pack(pady=6)

    def _sil_sekmesini_kur(self, ust):
        ctk.CTkLabel(
            ust, text="KAYITLI PERSONELLER", font=("Arial", 16, "bold"), text_color="#00a8ff"
        ).pack(pady=(8, 6))

        self.sil_liste = ctk.CTkScrollableFrame(ust, fg_color="#181a20", corner_radius=8)
        self.sil_liste.pack(fill="both", expand=True, padx=10, pady=(0, 8))
        self._sil_listesini_yenile()

    def _sil_listesini_yenile(self):
        for w in self.sil_liste.winfo_children():
            w.destroy()

        personeller = self.kimlik.kayitli_personelleri_listele()
        if not personeller:
            ctk.CTkLabel(
                self.sil_liste,
                text="Kayıtlı personel bulunmuyor.",
                font=("Arial", 14),
                text_color="#8a94a6",
            ).pack(pady=30)
            return

        for isim, rol, dosya_sayisi in personeller:
            satir = ctk.CTkFrame(self.sil_liste, fg_color="#22252e", corner_radius=6)
            satir.pack(fill="x", padx=4, pady=4)

            etiket_metni = f"{isim} - {rol}"
            if dosya_sayisi > 1:
                etiket_metni += f" ({dosya_sayisi} foto)"

            ctk.CTkLabel(
                satir, text=etiket_metni, font=("Arial", 14, "bold"), text_color="white", anchor="w"
            ).pack(side="left", fill="x", expand=True, padx=12, pady=8)

            ctk.CTkButton(
                satir,
                text="Sil",
                width=64,
                height=30,
                fg_color="#c0392b",
                hover_color="#962d22",
                font=("Arial", 13, "bold"),
                command=lambda ad=isim, r=rol: self._personel_sil(ad, r),
            ).pack(side="right", padx=8, pady=6)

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


# ana pencere tam ekran acilis
class IsGuvenligiUygulamasi(ctk.CTk):
    def __init__(self, yolo: YOLO, dedektor: YuzDedektoru, kimlik: KimlikMotoru):
        super().__init__()
        self.title("Şantiye İş Güvenliği Denetim Sistemi")
        self.geometry("1320x720")
        self.minsize(1120, 640)
        ctk.set_appearance_mode("dark")
        pencere_ikonu_uygula(self)

        self.kimlik = kimlik
        self.kamera = KameraOkuyucu()
        self.motor = GuvenlikMotoru(self.kamera, yolo, dedektor, kimlik)

        self.font_buyuk = font_yukle(16)
        self.font_kucuk = font_yukle(13)
        self.son_tablo_imza = None
        self.son_log_metni = ""
        self._kapaniyor = False
        self._tam_ekran_after_id = None
        self._guncelle_after_id = None

        self._arayuzu_kur()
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
        # suruklenebilir bolme paneli
        bolme = PanedWindow(
            self, orient="horizontal", bg="#2b303b", sashwidth=6, sashrelief="flat", bd=0
        )
        bolme.pack(fill="both", expand=True, padx=12, pady=12)

        # kamera goruntusu alani
        self.video_cerceve = ctk.CTkFrame(bolme, fg_color="#111111", corner_radius=10)
        self.video_cerceve.pack_propagate(False)

        self.video_etiketi = ctk.CTkLabel(
            self.video_cerceve, text="Kamera açılıyor...", font=("Arial", 16)
        )
        self.video_etiketi.pack(expand=True)

        # sag denetim paneli
        sag = ctk.CTkFrame(bolme, width=470, corner_radius=10)
        sag.pack_propagate(False)

        bolme.add(self.video_cerceve, minsize=420, stretch="always")
        bolme.add(sag, minsize=380, width=470, stretch="never")

        ctk.CTkLabel(
            sag, text="CANLI DENETİM PANELİ", font=("Arial", 22, "bold"), text_color="#00a8ff"
        ).pack(pady=(14, 10))

        # ozet kartlari
        ozet = ctk.CTkFrame(sag, fg_color="transparent")
        ozet.pack(fill="x", padx=14, pady=(0, 10))
        self.kart_kisi = self._kart(ozet, "KİŞİ", "#2980b9")
        self.kart_guvenli = self._kart(ozet, "GÜVENLİ", "#1f8b4c")
        self.kart_ihlal = self._kart(ozet, "İHLAL", "#c0392b")

        baslik = ctk.CTkFrame(sag, fg_color="#2b303b", height=36, corner_radius=6)
        baslik.pack(fill="x", padx=14, pady=(2, 4))
        baslik.grid_columnconfigure(0, weight=1)
        baslik.grid_columnconfigure(1, minsize=105)
        baslik.grid_columnconfigure(2, minsize=90)
        ctk.CTkLabel(
            baslik, text="PERSONEL", font=("Arial", 13, "bold"), text_color="#dce4ee", anchor="w"
        ).grid(row=0, column=0, sticky="w", padx=14, pady=6)
        ctk.CTkLabel(
            baslik, text="BARET", font=("Arial", 13, "bold"), text_color="#dce4ee"
        ).grid(row=0, column=1, pady=6)
        ctk.CTkLabel(
            baslik, text="YELEK", font=("Arial", 13, "bold"), text_color="#dce4ee"
        ).grid(row=0, column=2, pady=6)

        # canli personel tablosu
        self.tablo_alani = ctk.CTkScrollableFrame(sag, fg_color="#181a20", corner_radius=8)
        self.tablo_alani.pack(fill="both", expand=True, padx=14, pady=(0, 10))

        # ihlal kayit kutusu
        ctk.CTkLabel(sag, text="İhlal Kayıtları", font=("Arial", 14, "bold"), anchor="w").pack(
            fill="x", padx=16, pady=(2, 3)
        )
        self.log_kutusu = ctk.CTkTextbox(
            sag, height=120, font=("Consolas", 12), fg_color="#15171c", text_color="#ff9b9b"
        )
        self.log_kutusu.pack(fill="x", padx=14, pady=(0, 10))
        self.log_kutusu.configure(state="disabled")

        ctk.CTkButton(
            sag,
            text="Personel Yönetimi",
            height=42,
            fg_color="#1f8b4c",
            hover_color="#176d3b",
            font=("Arial", 15, "bold"),
            command=lambda: PersonelYonetimPenceresi(self, self.kamera, self.kimlik, self.motor),
        ).pack(fill="x", padx=14, pady=(0, 14))

    def _kart(self, ust, baslik: str, renk: str):
        k = ctk.CTkFrame(ust, fg_color=renk, corner_radius=8)
        k.pack(side="left", fill="x", expand=True, padx=4)
        ctk.CTkLabel(k, text=baslik, font=("Arial", 11, "bold"), text_color="white").pack(pady=(6, 0))
        lbl = ctk.CTkLabel(k, text="0", font=("Arial", 24, "bold"), text_color="white")
        lbl.pack(pady=(0, 6))
        return lbl

    def _tabloyu_guncelle(self, kisiler):
        imza = tuple(
            (k["isim"], k["rol"], k["baret_durum"], k["baret_renk"], k["yelek_durum"], k["durum"])
            for k in kisiler
        )
        if imza == self.son_tablo_imza:
            return
        self.son_tablo_imza = imza

        for w in self.tablo_alani.winfo_children():
            w.destroy()

        if not kisiler:
            ctk.CTkLabel(
                self.tablo_alani,
                text="Kamera açısında personel bekleniyor...",
                font=("Arial", 15),
                text_color="#8a94a6",
            ).pack(pady=40)
            return

        for k in kisiler:
            kenar_renk = (
                "#1f8b4c" if k["durum"] == "GÜVENLİ" else
                "#c0392b" if k["durum"] == "İHLAL" else
                "#d68910" if k["durum"] == "YABANCI" else "#3a414f"
            )
            satir = ctk.CTkFrame(
                self.tablo_alani,
                fg_color="#22252e",
                border_color=kenar_renk,
                border_width=2,
                corner_radius=8,
            )
            satir.pack(fill="x", padx=4, pady=5)
            satir.grid_columnconfigure(0, weight=1)
            satir.grid_columnconfigure(1, minsize=98)
            satir.grid_columnconfigure(2, minsize=82)

            sol_kutu = ctk.CTkFrame(satir, fg_color="transparent")
            sol_kutu.grid(row=0, column=0, sticky="w", padx=12, pady=8)
            ctk.CTkLabel(
                sol_kutu, text=k["isim"], font=("Arial", 18, "bold"), text_color="white", anchor="w"
            ).pack(anchor="w")
            rol_yazi = (
                k["rol"]
                if k["rol"] != "Bilinmiyor"
                else ("Kayıtsız" if k["isim"] == "Yabancı" else "Taranıyor")
            )
            ctk.CTkLabel(
                sol_kutu, text=rol_yazi, font=("Arial", 12), text_color="#a8b5c7", anchor="w"
            ).pack(anchor="w")

            bd = k["baret_durum"]
            if bd == "DOĞRU":
                b_sembol, b_alt, b_renk = "✓", k["baret_renk"], "#1f8b4c"
            elif bd == "YANLIŞ":
                b_sembol, b_alt, b_renk = "!", k["baret_renk"], "#d68910"
            elif bd == "YOK":
                b_sembol, b_alt, b_renk = "✗", "Yok", "#c0392b"
            elif bd == "YABANCI_VAR":
                b_sembol, b_alt, b_renk = "?", k["baret_renk"], "#2e86c1"
            else:
                b_sembol, b_alt, b_renk = "...", "", "#4b5162"

            b_rozet = ctk.CTkFrame(satir, fg_color=b_renk, width=84, height=56, corner_radius=8)
            b_rozet.grid(row=0, column=1, padx=4, pady=8)
            b_rozet.pack_propagate(False)
            if b_alt:
                ctk.CTkLabel(
                    b_rozet, text=b_sembol, font=("Arial", 22, "bold"), text_color="white", height=28
                ).pack(pady=(5, 0))
                ctk.CTkLabel(
                    b_rozet, text=b_alt, font=("Arial", 11, "bold"), text_color="white", height=16
                ).pack(pady=(0, 4))
            else:
                ctk.CTkLabel(
                    b_rozet, text=b_sembol, font=("Arial", 22, "bold"), text_color="white"
                ).pack(expand=True)

            yd = k["yelek_durum"]
            if yd == "VAR":
                y_sembol, y_renk = "✓", "#1f8b4c"
            elif yd == "YOK":
                y_sembol, y_renk = "✗", "#c0392b"
            else:
                y_sembol, y_renk = "...", "#4b5162"

            y_rozet = ctk.CTkFrame(satir, fg_color=y_renk, width=70, height=56, corner_radius=8)
            y_rozet.grid(row=0, column=2, padx=(4, 10), pady=8)
            y_rozet.pack_propagate(False)
            ctk.CTkLabel(
                y_rozet, text=y_sembol, font=("Arial", 24, "bold"), text_color="white"
            ).pack(expand=True)

    # video uzerine kutu cizimi
    def _kare_ciz(self, bgr_kare, kisiler, baretler, yelekler, hedef_w: int, hedef_h: int):
        orj_h, orj_w = bgr_kare.shape[:2]
        ox, oy = hedef_w / float(orj_w), hedef_h / float(orj_h)

        rgb = cv2.cvtColor(cv2.resize(bgr_kare, (hedef_w, hedef_h)), cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        ciz = ImageDraw.Draw(pil_img)

        def etiket(x, y, metin, bg, fg, font):
            bb = ciz.textbbox((x, y), metin, font=font)
            ciz.rectangle([bb[0] - 3, bb[1] - 2, bb[2] + 4, bb[3] + 2], fill=bg)
            ciz.text((x, y), metin, fill=fg, font=font)

        for b in baretler:
            x1, y1, x2, y2 = b["kutu"]
            renk = (
                (255, 215, 0) if b["renk"] == "Sarı" else
                (240, 240, 240) if b["renk"] == "Beyaz" else (255, 140, 0)
            )
            ciz.rectangle([int(x1 * ox), int(y1 * oy), int(x2 * ox), int(y2 * oy)], outline=renk, width=2)
            etiket(
                int(x1 * ox),
                max(2, int(y1 * oy) - 20),
                f"Baret ({b['renk']})",
                renk,
                (0, 0, 0),
                self.font_kucuk,
            )

        for ylk in yelekler:
            x1, y1, x2, y2 = ylk["kutu"]
            ciz.rectangle(
                [int(x1 * ox), int(y1 * oy), int(x2 * ox), int(y2 * oy)],
                outline=(0, 230, 118),
                width=2,
            )
            etiket(
                int(x1 * ox),
                max(2, int(y1 * oy) - 20),
                "Yelek",
                (0, 230, 118),
                (0, 0, 0),
                self.font_kucuk,
            )

        for k in kisiler:
            x, y, w, h = k["kutu"]
            sx1, sy1, sx2, sy2 = int(x * ox), int(y * oy), int((x + w) * ox), int((y + h) * oy)
            renk = (
                (46, 204, 113) if k["durum"] == "GÜVENLİ" else
                (231, 76, 60) if k["durum"] == "İHLAL" else
                (243, 156, 18) if k["durum"] == "YABANCI" else (52, 152, 219)
            )
            ciz.rectangle([sx1, sy1, sx2, sy2], outline=renk, width=3)
            baslik = f"{k['isim']} ({k['rol']})" if k["rol"] != "Bilinmiyor" else k["isim"]
            etiket(sx1, max(2, sy1 - 24), baslik, renk, (255, 255, 255), self.font_buyuk)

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

        yeni_log = "\n".join(loglar) if loglar else "Kayıtlı personel ihlali bulunmuyor."
        if yeni_log != self.son_log_metni:
            self.son_log_metni = yeni_log
            self.log_kutusu.configure(state="normal")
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
        self.motor.durdur()
        self.kimlik.durdur()
        self.kamera.durdur()
        self.destroy()
