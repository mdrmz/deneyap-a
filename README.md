# Deneyap-A: Drone Tespit ve Takip

Video veya kamera görüntüsünde drone'u YOLO ile tespit eden, Kalman filtresi ve hareket analiziyle takip eden, istenirse hedefe seri port üzerinden bir pan/tilt motor düzeneğini yönelten Python scriptleri.

Tespit modeli `best.pt` (Ultralytics YOLO). Scriptlerdeki yorum ve değişken adları Türkçedir.

## Gereksinimler

- Python 3.9 veya üstü
- Paketler: `ultralytics`, `opencv-python`, `numpy`, `pyserial` (yalnızca `kumanda.py` için)

```
pip install ultralytics opencv-python numpy pyserial
```

Scriptler dosyaları göreli yolla açar (`best.pt`, `data.mp4`, `TEST/`, `Video_V/`). Bu yüzden proje klasörünün içinden çalıştırın:

```
python main.py
```

Her script `q` tuşuyla kapanır. Ayarlar (video adı, güven eşiği vb.) her dosyanın başındaki büyük harfli değişkenlerdedir.

## Klasör yapısı

| Yol | Açıklama |
|---|---|
| `best.pt` | Eğitilmiş YOLO ağırlıkları |
| `data.mp4` … `data5.mp4` | Denemelerde kullanılan örnek videolar |
| `TEST/` | Toplu test için küçük video klasörü (`data1.mp4`) |
| `Video_V/` | Etiketli veri seti: `V_<TÜR>_<NNN>.mp4` videoları ve her birinin `_LABELS.mat` etiket dosyası. Türler: `DRONE`, `AIRPLANE`, `BIRD`, `HELICOPTER` |
| `sonuclar.csv` | Toplu testin ürettiği sonuç tablosu (ayraç `;`) |

## Scriptler

### Tespit

| Script | Ne yapar |
|---|---|
| `main.py` | En basit test: YOLO tespiti, hedefin ekran merkezine göre `-1000…1000` aralığında hata değeri (`ex,ey`) ve 3x3 kılavuz çizgileri. |
| `test.py` | `main.py` gibi, ayrıca 3x3 ve 24x24 ızgarada hedefin hangi hücrede olduğunu gösterir (büyük hücre siyah-beyaz, küçük hücre sarı vurgulu). |
| `mst.py` | Modelsiz deneme: Otsu eşikleme ile siyah-beyaz görüntü ve ızgara (`data2.mp4`). |

### Takip ve tahmin

| Script | Ne yapar |
|---|---|
| `test2.py` | YOLO + ByteTrack takibi. Drone kaybolursa son hızıyla `TAHMIN_KARE` kare boyunca konumunu tahmin eder (Kalman yok). |
| `tahmin.py` | `test2.py` gibi ByteTrack takibi, ama tahmin Kalman filtresiyle yapılır. Gelecekteki konumu mor okla gösterir ve FPS yazar. |
| `tahmin2.py` | Kalman takibinin `SUREC_GURULTU` ayarıyla denendiği sürümü. |
| `mst2.py` | Modelsiz takip: kamera kaymasını optik akışla telafi edip kare farkından hareketli noktaları bulur. Fareyle tıklayarak elle kilitlenebilir, düzenli hareket eden nokta olursa otomatik kilitlenir. `r` kilidi bırakır. |
| `tw0_motor.py` | `mst2.py`'nin YOLO'lu hali: önce YOLO, kaçırırsa hareket analiziyle takip. Fare tıklaması ve `r` tuşu aynıdır. Motor komutu göndermez. |

### Motor kontrolü

`kumanda.py`, `tw0_motor.py`'nin motor sürmeli sürümüdür. YOLO ve hareket analiziyle bulduğu hedefe doğru nişan işaretini adım adım götürmek için seri porta komut yollar.

- Port ve hız: `PORT = "COM4"`, 115200 baud. Kartsız denemek için `PORT = None` yapın. Kart bağlanamazsa script kartsız devam eder.
- Canlı kamera için `VIDEO = 0` yapın.
- Karta giden komutlar (satır sonu `\n` ile):

| Komut | Anlamı |
|---|---|
| `w` / `s` | Yukarı / aşağı bir adım |
| `a` / `d` | Sola / sağa bir adım |
| `k` | Nişan hedefe kilitlendi (kart buzzer'ı öttürür) |

- `PIKSEL_ADIM` bir motor adımının ekranda kaç piksel sayılacağını, `ADIM_ARASI` adımlar arası bekleme süresini belirler. Bu değerleri kendi düzeneğinize göre ayarlayın.
- Kartın yazılımı bu depoda yok.

### Toplu test

| Script | Ne yapar |
|---|---|
| `Model_out_trigger.py` | `TEST/` içindeki tüm videoları çalıştırır, `sonuclar.csv` yazar. Tespit oranı, YOLO'suz hareketle takip edilen kare sayısı ve Kalman tahmin hatası raporlanır. Drone dışı türlerde (kuş, uçak vb.) tespit oranı yanlış alarm oranı olarak yorumlanır. `n` sonraki videoya geçer. |
| `TAhmin_full_data.py` | Aynı mantığın `Video_V/` veri seti için sürümü. |

Hızlı test için script içinde `GOSTER = False` yapın (ekran açılmaz). `KLASOR` değişkeni hangi klasörün taranacağını belirler.

## Çıktı: `sonuclar.csv`

Her satır bir video: `video; tur; kare; tespit_kare; oran_%; tahmin_hatasi` (`Model_out_trigger.py` ayrıca `hareket_kare` sütunu ekler). `tahmin_hatasi`, Kalman'ın `ILERI` kare sonrası için yaptığı konum tahmininin gerçek YOLO konumundan ortalama sapmasıdır (piksel). Dosya her çalıştırmada üzerine yazılır.

## Notlar

- Küçük hedeflerde `IMGSZ` değerini `1280` yapmak tespiti artırır, ama hızı düşürür.
- Hareketle takip, kamera sabit veya yavaş hareket ederken en iyi çalışır. Kamera kaymasını telafi etse de hızlı döndürmelerde yanlış hedefe kilitlenebilir.
