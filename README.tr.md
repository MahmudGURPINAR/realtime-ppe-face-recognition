[English](README.md) | [Türkçe](README.tr.md)

[![CI](https://github.com/MahmudGURPINAR/realtime-ppe-face-recognition/actions/workflows/ci.yml/badge.svg)](https://github.com/MahmudGURPINAR/realtime-ppe-face-recognition/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

# Gerçek Zamanlı İSG Baret/Yelek ve Yüz Tanıma Sistemi

Şantiye ve endüstriyel çalışma alanlarında kişisel koruyucu donanım (KKD) kullanımını ve göreve göre baret rengi kurallarını canlı kamera görüntüsü üzerinden denetleyen gerçek zamanlı görüntü işleme uygulamasıdır.

Sistem, sahadaki personeli yüz tanıma ile belirler ve baret/yelek kullanımını eşzamanlı olarak denetler: **Mühendis -> Beyaz Baret + Yelek**, **İşçi -> Sarı Baret + Yelek** ve **Kayıtsız (Yabancı) -> KKD Kontrolü**.

## Genel Bakış ve Temel Özellikler

- **YOLOv8n Baret ve Yelek Tespiti:** Özel eğitilmiş `best.pt` modeli ile canlı akışta `hard-hat` ve `safety-vest` tespiti ve kutu boyut/en-boy oranı filtresi.
- **Oda Işığına Dayanıklı HSV Renk Analizi:** Baretin üst-orta bölgesinden HSV maskeleme ve medyan yedekleme ile **Sarı** / **Beyaz** baret rengi belirleme.
- **YuNet 5-Nokta Afin Hizalama + LAB CLAHE + ArcFace Kimlik Doğrulama:** OpenCV YuNet ile yüz ve 5 işaret noktası tespiti, `112x112` afin hizalama, gölge ve aydınlatma farklarını dengeleyen LAB CLAHE ön işleme ve 512 boyutlu normalize `ArcFace` vektörleri (`kosinüs mesafesi <= 0.62`).
- **Çoklu Kişi Takibi ve Akıllı Kimlik Kilidi:** IoU ve merkez mesafesi tabanlı 1'e 1 kişi takibi, bulanık/yan profilleri eleyen hareket ve poz filtresi, çoklu kişide isim çakışmasını çözen kilit yönetimi ve kameraya yaklaşırken tek seferlik yeniden doğrulama.
- **Baş/Gövde Geometrisi ve Elde Baret Reddi:** Baret kutuları yalnızca takip edilen yüzün baş üstü bölgesiyle, yelekler ise yüzün altındaki gövde bölgesiyle eşleştirilir; elde tutulan baret geçerli sayılmaz ve ihlal olarak değerlendirilir.
- **Zamansal Oylama ve İhlal Günlüğü:** Kayan pencere çoğunluk oylaması anlık titremeleri bastırır; en az `1.5 sn` kesintisiz süren onaylı personel ihlalleri `ihlal_kayitlari/ihlal_gecmisi.txt` dosyasına kaydedilir.
- **CustomTkinter Canlı Denetim Arayüzü:** Sürüklenebilir bölme panelli karanlık tema arayüzü, özet durum kartları, canlı personel tablosu, ihlal kayıt akışı ve kameradan ya da dosyadan **Personel Ekle / Sil** penceresi.

## Görüntü İşleme Hattı

```mermaid
flowchart LR
    CAM["Webcam (1280x720, iş parçacıklı)"] --> YOLO["YOLOv8n (hard-hat, safety-vest)"]
    YOLO --> HSV["HSV Renk Analizi (Sarı / Beyaz)"]
    CAM --> YUNET["YuNet 5-Nokta Hizalama (112x112)"]
    YUNET --> CLAHE["LAB CLAHE"]
    CLAHE --> ARCFACE["ArcFace (512-d, Kosinüs <= 0.62)"]
    HSV --> RULES["Kural Motoru (IoU Takip + Baş/Gövde Geometrisi + Zamansal Oylama)"]
    ARCFACE --> RULES
    RULES --> UI["CustomTkinter Arayüzü ve İhlal Günlüğü"]
```

## Demo

| Güvenli Durum (Mühendis: Beyaz Baret + Yelek) | Rol-Renk İhlali (Sarı Baret + Yelek Yok) |
| :---: | :---: |
| ![Güvenli Durum (Mühendis: Beyaz Baret + Yelek)](docs/images/demo-safe.jpg) | ![Rol-Renk İhlali (Sarı Baret + Yelek Yok)](docs/images/demo-wrong-color.jpg) |
| **Elde Baret Koruması (Geometrik Kesişim Kontrolü)** | **Kayıtsız Kişi (Yabancı Kontrolü)** |
| ![Elde Baret Koruması (Geometrik Kesişim Kontrolü)](docs/images/demo-handheld-reject.jpg) | ![Kayıtsız Kişi (Yabancı Kontrolü)](docs/images/demo-unregistered.jpg) |

## Eğitim ve Değerlendirme Metrikleri

### Veri Seti ve Eğitim Ayarları

| Parametre | Değer |
| --- | --- |
| Veri Seti | Roboflow Universe [`hard-hat & safety-vest`](https://universe.roboflow.com/pumpcorn-butterfly2019/hard-hat-safety-vest-ejeyk) (CC BY 4.0) |
| Bölünüm | 9.048 görsel (`6.478 train / 1.704 valid / 866 test`) |
| Sınıflar | `0: hard-hat`, `1: safety-vest` |
| Başlangıç Modeli | `yolov8n.pt` |
| Eğitim Ayarları | 50 epoch, `imgsz=640`, `batch=16` |
| Donanım ve Süre | NVIDIA RTX 4060 GPU (~30.2 dk) |

### Doğrulama Sonuçları (En İyi Epoch: 49)

| Metrik | Değer |
| --- | --- |
| `mAP@50` (Genel) | `96.51%` (`hard-hat: 96.1%`, `safety-vest: 96.9%`) |
| `mAP@50-95` | `71.66%` |
| `Precision` | `0.9615` |
| `Recall` | `0.9170` |
| `F1 Skoru` | `0.94 @ 0.494 conf` |
| Normalize Karmaşıklık Matrisi | Her iki sınıf için `%98` köşegen doğruluğu |

![Eğitim Sonuçları](docs/images/results.png)

![Normalize Karmaşıklık Matrisi](docs/images/confusion_matrix.png)

### Yüz Tanıma Saha Testi

| Karşılaştırma | Kosinüs Mesafesi | Eşik |
| --- | --- | --- |
| Aynı kişi (baretli / baretsiz) | `0.33 – 0.54` | `<= 0.62` |
| Farklı kişi | `0.70 – 1.04` | `<= 0.62` |

## Proje Mimarisi

| Dosya | Sorumluluk |
| --- | --- |
| `main.py` | TensorFlow başlangıç uyarılarını gizler, modelleri hazırlar ve arayüzü başlatır. |
| `ayarlar.py` | Eşik değerleri, dosya yolları, cihaz seçimi (CUDA / CPU yedekleme) ve Türkçe metin/dosya yardımcıları. |
| `kamera.py` | Ayrı iş parçacığında arayüzü bloklamadan ayna efektli `1280x720` kare okuyan `KameraOkuyucu`. |
| `nesne_tespit.py` | `best.pt` yükleme, YOLOv8n tespiti, boyut/oran filtresi ve HSV baret rengi analizi. |
| `yuz_tanima.py` | `YuzDedektoru` (YuNet + 5-nokta hizalama + LAB CLAHE) ve `KimlikMotoru` (ArcFace kuyruğu + personel yönetimi). |
| `kural_motoru.py` | `GuvenlikMotoru` (IoU/mesafe takibi, baş/gövde eşleştirme, zamansal oylama, rol kuralları ve ihlal günlüğü). |
| `arayuz.py` | `IsGuvenligiUygulamasi` canlı denetim paneli ve `PersonelYonetimPenceresi` personel ekle/sil penceresi. |
| `egitim.py` | `dataset/data.yaml` üzerinde 50 epoch / `imgsz=640` YOLOv8n eğitim betiği. |

## Kurulum ve Kullanım

**Gereksinimler:** Python `3.10 – 3.13` ve çalışır durumda bir web kamerası.

```bash
git clone https://github.com/MahmudGURPINAR/realtime-ppe-face-recognition.git
cd realtime-ppe-face-recognition

python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

Uygulamayı çalıştırmak için:

```bash
python main.py
```

Windows üzerinde proje klasöründeki `Baslat.bat` dosyasını da kullanabilirsiniz.

> **Notlar:**
> - Eğitilmiş YOLOv8n ağırlığı (`best.pt`) ve OpenCV YuNet yüz dedektörü (`face_detection_yunet_2023mar.onnx`) proje kökünde hazırdır.
> - İlk çalıştırmada DeepFace, `ArcFace` ağırlık dosyasını (~137 MB) otomatik olarak `~/.deepface/weights/` altına indirir.
> - Kişisel gizlilik nedeniyle `veritabani/` klasörü boş bırakılmıştır. Uygulama içindeki **Personel Yönetimi** penceresinden kayıt ekleyebilir veya `<Ad>_<muhendis|isci>.jpg` formatında fotoğraf yerleştirebilirsiniz.

### Yeniden Eğitim (`dataset/data.yaml`)

`egitim.py`, başlangıç ağırlığı `yolov8n.pt` dosyasını yoksa otomatik indirir ve `dataset/` altında standart YOLO klasör yapısını bekler:

```text
dataset/
├── data.yaml
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

Beklenen `dataset/data.yaml` şeması:

```yaml
train: train/images
val: valid/images
test: test/images

nc: 2
names: ['hard-hat', 'safety-vest']
```

Eğitimi başlatmak için:

```bash
python egitim.py
```

Eğitim tamamlandıktan sonra üretilen `runs/detect/.../weights/best.pt` dosyasını uygulamanın kullanması için proje kök dizinine `best.pt` olarak kopyalayın.

## Test ve Kod Kalitesi

Birim testlerini, kod kalitesi ve güvenlik taramasını yerelde çalıştırmak için:

```bash
pytest -q
ruff check .
bandit -r . -x ./tests,./.venv
```

## Kapsam Dışı / Sınırlamalar

- Gece görüşü / düşük ışık kızılötesi, termal veya drone görüntüleri kapsam dışıdır.
- Yalnızca baret (sarı/beyaz) ve yelek denetlenir; eldiven, gözlük veya iş ayakkabısı gibi ek KKD'ler algılanmaz.
- Kameraya tamamen sırtı dönük kişilerin yüzü görünmediği için kimlik doğrulaması yapılamaz.

## Lisans

Bu proje MIT Lisansı ile lisanslanmıştır — detaylar için [`LICENSE`](LICENSE) dosyasına bakın.
