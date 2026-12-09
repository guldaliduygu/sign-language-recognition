# Türk İşaret Dili (TİD) Tanıma

Webcam görüntüsünden Türk İşaret Dili **harflerini** ve **kelimelerini** gerçek zamanlı
tanıyan bir sistem. İskelet noktaları **MediaPipe** ile çıkarılır, sınıflandırma **PyTorch**
ile yapılır: harfler için tek karelik bir MLP, kelimeler için kare dizisini işleyen bir GRU.

> **Durum:** Harf ve kelime tanıma çalışıyor. Kelime modeli 20 kelimede, eğitimde hiç
> görülmemiş kişilerde **%97** test doğruluğuna ulaştı (AUTSL). Arayüz PySide6 ile yenilendi.

## Özellikler

- 28 harf için tanıma (TİD alfabesi; **Ğ** için henüz veri yok)
- Tek ve iki elle yapılan işaretler (126 özellik: 2 el × 21 nokta × x,y,z)
- Titremeyi önlemek için güven eşiği + son karelerde oylama
- Harfi ~1 sn sabit tutunca metne ekleme; boşluk ve silme desteği
- Kişi bazlı veri toplama ve “başka bir kişide test” ile değerlendirme
- PySide6 masaüstü arayüzü: tam ekran, harf / kelime modu, görüntü üzerinde canlı
  bildirimler, Türkçe seslendirme, işaret sözlüğü (iskelet animasyonlu), geçmiş, ayarlar
- **Kelime tanıma** (20 kelime, AUTSL veri seti): el + kol + omuz noktaları,
  işaretin başı/sonu otomatik bulunur

## Kurulum

Python **3.10 – 3.12** gerekir (MediaPipe sürüm kısıtı).

```bash
git clone <repo-adresi>
cd sign-language-recognition

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## Kullanım

Tüm komutlar proje kök klasöründen çalıştırılır.

| Komut | Ne yapar |
|---|---|
| `python main.py app` | Arayüzlü uygulama (önerilen) |
| `python main.py app-tk` | Eski Tkinter arayüzü (sadece harf) |
| `python main.py live` | Basit OpenCV penceresiyle canlı tanıma |
| `python main.py collect` | Webcam ile yeni veri toplar |
| `python main.py train` | Harf modelini eğitir |
| `python main.py import-csv ...` | Hazır AUTSL MediaPipe CSV'lerini içe aktarır |
| `python main.py autsl ...` | AUTSL videolarından kelime verisi çıkarır |
| `python main.py collect-words` | Webcam ile kelime kaydeder |
| `python main.py train-words` | Kelime modelini eğitir |
| `python main.py live-words` | Canlı kelime tanıma |

### Uygulama (`app`)

- **Harf modu:** Harfi kameraya gösterin ve ~1 saniye sabit tutun; harf metne eklenir.
  Aynı harfi art arda yazmak için eli kameradan çekip tekrar gösterin.
- **Kelime modu:** Belden yukarısı görünecek şekilde durun, ellerinizi kaldırıp işareti
  yapın ve indirin; kelime metne eklenir.

Uygulama ekranı kaplayarak açılır. Sağ paneldeki sekmeler:

- **Canlı:** en olası 3 tahmin, kullanım ipucu ve tanıma geçmişi
- **Sözlük:** tanınan harfler / kelimeler; bir kelimeye tıklayınca işaretin iskelet
  animasyonu oynatılır (yerelde AUTSL verisi varsa)
- **Ayarlar:** güven eşiği, harf bekleme süresi, metin boyutu, iskelet gösterimi,
  otomatik seslendirme, kamera seçimi

**Seslendir** düğmesi (veya `ENTER`) oluşan metni Windows'un Türkçe sesiyle okur.
Kamera yerine bir video dosyasıyla denemek için: `python main.py app --source video.mp4`

| Tuş | İşlev |
|---|---|
| `1` / `2` | Harf / kelime modu |
| `BOŞLUK` | Boşluk ekle |
| `BACKSPACE` | Son karakteri sil |
| `CTRL+BACKSPACE` | Son kelimeyi sil |
| `ENTER` | Metni seslendir |
| `CTRL+C` / `CTRL+S` | Metni kopyala / dosyaya kaydet |
| `F11` | Tam ekran aç / kapat |
| `ESC` | Tam ekrandan çık |

### Veri toplama (`collect`)

Program bir kişi adı sorar ve veriyi `data/processed/landmarks_<isim>.csv` dosyasına ekler.
Her kişinin ayrı dosyası olması, modelin hiç görmediği bir kişide test edilmesini sağlar.

| Tuş | İşlev |
|---|---|
| `SPACE` | Kaydı başlat / durdur (kayıtta saniyede ~4 örnek) |
| `N` / `B` | Sonraki / önceki harf |
| `Q` | Çıkış |

### Eğitim (`train`)

```bash
python main.py train                      # tüm veri, %70 / %15 / %15 bölme
python main.py train --test-person ali    # ali'nin verisi tamamen test için ayrılır
python main.py train --rf                 # karşılaştırma için RandomForest da eğitilir
python main.py train --epochs 150
```

`data/processed/` altındaki tüm `landmarks*.csv` dosyaları birleştirilir
(adında `backup` geçenler atlanır). Çıktılar:

- `models/sign_mlp.pt` — eğitilmiş model
- `models/curves.png` — loss / accuracy grafikleri
- `models/confusion_matrix.png` — test karmaşıklık matrisi

> Veri tek bir kişiden geliyorsa test doğruluğu gerçek başarıyı göstermez.
> Güvenilir sonuç için farklı kişilerden veri toplayıp `--test-person` kullanın.

## Kelime tanıma

Harfler tek karede duran işaretlerdir; kelimelerin çoğu ise **hareketlidir**. Bu yüzden
kelimeler ayrı bir hat ile tanınır:

```
Webcam karesi (aynalanmadan)
   → MediaPipe Holistic: omuz, dirsek, bilek (6 nokta) + iki el (2 × 21 nokta)
   → İşaret bölütleme: eller kalkınca kayıt başlar, inince biter
   → Özellikler: omuzlara göre konumlar + el şekilleri  (kare başına 224 sayı)
   → 32 kareye yeniden örnekleme
   → Çift yönlü GRU → kelime
```

### Kelimeler

[data/words/word_list.csv](data/words/word_list.csv) içindeki 20 kelime (şu an elimizdeki
veri AUTSL'nin ilk 50 kelimesini, yani 0–49 numaralı sınıfları kapsıyor):
Anne, Baba, Abla, Ağabey, Dede, Aile, Arkadaş, Çocuk, Bebek, Ben, Biz, Acıkmak,
Afiyet olsun, Çay, Çorba, Çalışmak, Beklemek, Bakmak, Ağlamak, Acele.

AUTSL'deki 226 kelimenin tamamı [data/words/autsl_sign_list.csv](data/words/autsl_sign_list.csv)
dosyasında. Kelime değiştirmek için `word_list.csv`'deki satırları düzenleyin.
AUTSL'de olmayan bir kelime (ör. *su*) için `class_id` boş bırakılır ve veri
`collect-words` ile kaydedilir:

```csv
class_id,key,label
,su,Su
```

### 1. Veri: hazır MediaPipe CSV'leri (önerilen)

AUTSL'nin MediaPipe ile işlenmiş CSV hali varsa video indirmeye gerek yoktur:

```bash
python main.py import-csv mediapipe_output_0-5.csv mediapipe_output_5-15.csv mediapipe_output_0_50.csv
```

Beklenen sütunlar: `Video_ID` (`train_…` / `eval_…` / `test_…`), `Frame`,
`Pose_11..16`, `LeftHand_0..20`, `RightHand_0..20` (her biri X, Y, Z) ve `Class`
(AUTSL sınıf numarası). Aynı sınıf birden fazla dosyada varsa, kareleri seyreltilmemiş
olan dosya kullanılır. Dosyalardaki tüm sınıflar çevrilir; `word_list.csv`
değiştirildiğinde yeniden çevirmek gerekmez.

> Bu CSV'lerdeki `LeftHand` / `RightHand` adları kişinin kendi sol/sağ eliyle ters
> düşüyor (MediaPipe'ın aynalı görüntü varsayımı). Bu yüzden eller, adlarına göre değil,
> vücuttaki bileğe yakınlıklarına göre atanır. Canlı tanımada da aynı kural kullanılır.

### 1b. Veri: AUTSL videolarından kendiniz çıkarma

[AUTSL](https://cvml.ankara.edu.tr/datasets/) (Ankara Üniversitesi) 43 kişiden, 226 kelimelik
bir TİD video veri setidir. Erişim için başvuru gerekir; arşivler ve şifreleri başvurudan
sonra gönderilir. Videolar renkli (`*_color.mp4`) ve derinlik (`*_depth.mp4`) olarak gelir;
sadece renkli olanlar kullanılır.

Sadece gereken videoları çıkarmak için önce liste oluşturabilirsiniz:

```bash
python main.py autsl --labels D:/AUTSL/train_labels.csv --list-files needed_train.txt
7z x D:/AUTSL/train_set.zip -oD:/AUTSL/train @needed_train.txt
```

İskelet dizilerini çıkarma:

```bash
python main.py autsl --videos D:/AUTSL/train --labels D:/AUTSL/train_labels.csv --split train
python main.py autsl --videos D:/AUTSL/val   --labels D:/AUTSL/val_labels.csv   --split val
python main.py autsl --videos D:/AUTSL/test  --labels D:/AUTSL/test_labels.csv  --split test
```

Her video MediaPipe Holistic'ten geçirilir ve `data/words/autsl/<split>/<kelime>/` altına
`.npy` olarak kaydedilir. CPU'da uzun sürebilir; `--workers` ile paralel çalışır. Yarıda
kesilirse aynı komut kaldığı yerden devam eder. Hızlı deneme için `--limit 20` ile kelime
başına 20 video alınabilir.

> Çıkarılan veriler `.gitignore`'dadır; AUTSL lisansı gereği repoya eklenmez.

### 2. Eğitim ve deneme

```bash
python main.py train-words               # models/word_gru.pt
python main.py live-words                # ellerinizi kaldırın, işareti yapın, indirin
```

AUTSL'nin train / val / test bölümleri farklı kişilerden oluşur; test doğruluğu modelin
hiç görmediği kişilerde ölçülür. Grafikler `models/word_curves.png` ve
`models/word_confusion_matrix.png` dosyalarına kaydedilir.

### Kendi kayıtlarınızı ekleme

```bash
python main.py collect-words
```

Kayıt modunu `SPACE` ile açın, ellerinizi kaldırıp işareti yapın ve indirin: her işaret
otomatik olarak bir örnek olarak kaydedilir (`U` son kaydı geri alır, `N`/`B` kelime
değiştirir). Kayıtlar `data/words/own/<isim>/` altına gider ve `train-words` bunları
AUTSL verisiyle birlikte kullanır. Webcam kayıtları, modelin sizin kameranıza ve
ışığınıza alışmasına da yardımcı olur.

## Nasıl çalışır? (harfler)

```
Webcam karesi
   → MediaPipe Hands (en fazla 2 el, 21 nokta/el)
   → Normalizasyon (bileğe göre göreceli konum, ölçek normalizasyonu)
   → 126 boyutlu özellik vektörü [sol el | sağ el]
   → MLP (126 → 128 → 64 → sınıf sayısı, dropout 0.3)
   → Güven eşiği (0.70) + son 10 karede oylama
   → Harf ~1 sn sabit kalırsa metne eklenir
```

Özellik çıkarımı `src/utils/landmarks.py` içinde tek yerde tanımlıdır ve veri toplama,
eğitim ve canlı tanıma aynı fonksiyonu kullanır. Bu sayede eğitim ve kullanım
sırasında veri formatı birbirinden farklılaşmaz.

## Proje yapısı

```
sign-language-recognition/
├── main.py                       # Giriş noktası (tüm modlar)
├── requirements.txt
├── data/
│   ├── processed/                # Harf verisi: landmarks*.csv (kişi başına bir dosya)
│   └── words/                    # Kelime listesi + çıkarılan diziler (autsl/, own/)
├── models/                       # Eğitilmiş modeller ve grafikler
├── src/
│   ├── detection/                # El algılama yardımcıları
│   ├── interface/
│   │   ├── qt_app.py             # PySide6 arayüzü (harf + kelime)
│   │   ├── worker.py             # Arka plan işçisi (kamera + model, ayrı thread)
│   │   └── app.py                # Eski Tkinter arayüzü
│   ├── recognition/
│   │   ├── engine.py             # Harf tanıma motoru (model + yumuşatma + metin)
│   │   ├── live_recognition.py   # Basit canlı harf tanıma penceresi
│   │   ├── word_engine.py        # Kelime tanıma motoru (bölütleme + GRU)
│   │   └── live_words.py         # Basit canlı kelime tanıma penceresi
│   ├── training/
│   │   ├── collect_data.py       # Harf verisi toplama
│   │   ├── train_mlp.py          # Harf modeli (MLP) eğitimi
│   │   ├── train_model.py        # Eski RandomForest betiği
│   │   ├── extract_autsl.py      # AUTSL videolarından iskelet çıkarımı
│   │   ├── collect_words.py      # Kelime kaydı
│   │   └── train_words.py        # Kelime modeli (GRU) eğitimi
│   └── utils/
│       ├── landmarks.py          # Harf özellik çıkarımı
│       ├── data.py               # Harf CSV yükleme ve bölme
│       ├── model.py              # SignMLP (harf)
│       ├── holistic.py           # Kelime özellik çıkarımı, bölütleme, veri artırma
│       ├── word_data.py          # Kelime listesi ve örnek yükleme
│       └── word_model.py         # SignGRU (kelime)
└── tests/                        # python tests/test_words.py
```

## Yol haritası

- [x] Kelime tanıma altyapısı (Holistic + bölütleme + GRU)
- [x] AUTSL'den 20 kelimenin içe aktarılması ve modelin eğitilmesi (test %97)
- [x] PySide6 ile modern arayüz (harf / kelime modu, geçmiş, ayarlar)
- [ ] Kelime modelinin gerçek webcam koşullarında denenmesi
- [ ] AUTSL'de olmayan kelimeler (*su* vb.) için kendi kayıtlarımız
- [ ] Daha fazla kişiden harf verisi ve **Ğ** harfi için veri

## Lisans

[MIT](LICENSE)
