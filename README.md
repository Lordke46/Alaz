# Alaz

Alaz, PyTorch ile sıfırdan eğitilen küçük bir Türkçe decoder-only Transformer dil modelidir.
Hazır ağırlık kullanmaz: `1m` ve `10m` presetleri karakter tabanlı (her Unicode karakter
bir token), `25m` preseti ise gömülü 8000 byte-level BPE tokenizer kullanır.
Sohbet arayüzü (`chat.py`) isteğe bağlı bağımlılıksız Türkçe Vikipedi aramasıyla desteklenir.

| Preset | Etiket | Katman | Genişlik | Head | Context | Dropout | Tokenizer |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `1m` (varsayılan) | Alaz-1M v1 | 4 | 144 | 4 | 128 | 0.1 | `char` |
| `10m` | Alaz-10M v2 | 6 | 384 | 6 | 256 | 0.1 | `char` |
| `25m` | Alaz-25M v3 | 8 | 512 | 8 | 512 | 0.0 | `bpe` (8000) |

Parametre sayısı sözlük boyutuna bağlıdır; eğitim gerçek sayıyı yazdırır.
100 karakterlik sözlükle `1m` ve `10m` için sırasıyla 1.035.936 ve 10.784.256,
8000 BPE sözlüğüyle `25m` için **29.578.240** parametre vardır.
`--context`, `--n-layer`, `--n-embd`, `--n-head`, `--dropout` preset değerlerini değiştirebilir.

## Kurulum ve eğitim

Python 3.10+ ve `requirements.txt` bağımlılıkları gerekir:

```bash
python -m pip install -r requirements.txt
python train.py --data data.txt --steps 5000
python train.py --preset 10m --data data.txt --device mps --batch-size 64 --steps 3000
```

Cihaz `auto` ile CUDA, MPS, ardından CPU sırasıyla seçilir. Batch 64 belleğe
sığmazsa 32 kullanın. Eğitim AdamW, doğrusal LR warmup, ardından cosine decay
ve varsayılan `--grad-clip 1.0` kullanır. `--lr` varsayılanı 0.0003;
`--warmup-steps` varsayılanı adımların %5'i, en çok 200'dür. Cosine sonunda
LR başlangıç tepe değerinin %10'una düşer. `--eval-interval` ve `--eval-iters`
kayıp ölçüm sıklığını ve batch sayısını belirler. Veri %90 eğitim / %10
doğrulama olarak ayrılır; madde bazında ayrılmadığı için val loss bilgi
doğruluğunu veya bağımsız maddelere genellemeyi ölçmez.

Varsayılan çıktılar `checkpoints/alaz-1m-v1.pt` ve
`checkpoints/alaz-10m-v2.pt`; `--out` ile değiştirilebilir. Checkpoint mimari,
karakter sözlüğü ve model ağırlıklarını taşır. Eski v1 checkpoint'leri yüklenir.


### Alaz-25M v3 eğitimi

`--preset 25m`: 8 katman, 512 genişlik, 8 head, context 512, dropout 0.0,
weight tying. 8000 BPE sözlüğüyle gerçek sayı **29.578.240 parametre**.
`1m` ve `10m` karakter presetleri ve v1/v2 checkpointleri desteklenir.
BPE için aynı Python ortamında `python -m pip install tokenizers` gerekir.

Resmi `trwiki-latest-pages-articles.xml.bz2` tek seri indirmeyle depo dışında
yeni boş bir dizine alınır. Ham metni okuyan temizleme komutu `-I` ile çalışır;
mevcut temizleyici tekrar kullanılır. Hedef 360 MB düzyazı ve byte olarak %20
diyalogdur. Eski diyaloglar ve selamlaşmalar korunur; ilk 1–3 cümleden, küçük
harfli sorular dahil çeşitli QA kalıpları üretilir. Atıflar ve lisans
`DATA_SOURCES.md`, madde revizyonları `data_v3/articles.jsonl` içindedir.

```bash
python -I tools/prepare_v3_dump.py --dump /tmp/YENI-HAM-DIZIN/trwiki-latest-pages-articles.xml.bz2 \
  --out data_v3 --legacy data.txt --sources DATA_SOURCES.md --target-mb 360
python -I tools/tokenize_v3.py --data-dir data_v3 --vocab-size 8000
# Önce 30 adım ölç; --steps LR takvimi, --stop-after-steps ölçüm uzunluğudur.
python train.py --preset 25m --data-dir data_v3 --device mps --precision bf16 \
  --batch-size 32 --steps 6000 --stop-after-steps 30 --warmup-steps 200 \
  --lr 0.0006 \
  --eval-iters 6 --eval-interval 30 --max-new-tokens 0 \
  --out data_v3/calibration.pt --metrics-out data_v3/benchmark.json
# Ölçülen sn/adım ile yaklaşık 3,5 saate uygun --steps seçilir.
python train.py --preset 25m --data-dir data_v3 --device mps --precision bf16 \
  --batch-size 32 --steps ADIM_SAYISI --lr 0.0006 --warmup-steps 200 \
  --grad-clip 1.0 --checkpoint-minutes 30 --max-hours 3.5 \
  --resume data_v3/calibration.pt --out checkpoints/alaz-25m-v3.pt
```

8000 byte-level BPE eğitim örnekleminden öğrenilir. Türkçe karakterler,
boşluklar ve satır sonları kayıpsızdır. Checkpoint tokenizer JSON yapısını
gömülü taşır; üretim ayrı tokenizer dosyasına bağımlı değildir. Hazırlanmış
`uint16` token dosyaları memmap ile okunur; yalnızca batch MPS belleğine
kopyalanır. bf16 autocast aktivasyon belleğini azaltır.

AdamW, warmup+cosine ve grad clip 1.0 uygulanır. Checkpoint yaklaşık her
30 dakikada atomik kaydedilir; optimizer içerdiği için `--resume` ile
sürdürülebilir. Log biçimi `adım X/Y | train loss | val loss | lr | süre`. Makaleler
hash ile yaklaşık %98 eğitim / %2 doğrulamaya ayrılır. QA aynı makalenin
bölümünde tutulur; BPE doğrulama metninden öğrenilmez.

Ana eğitimden sonra mevcut QA üzerinde düşük LR ile ek sohbet uyarlaması yapılabilir;
kaynaklı yaygın konu girişleri dump'ta tam madde başlığıyla eşleştirilir.
Byte-level BPE üretiminde rol girişi `Alaz:`
ile biter; sondaki boşluk modelin üreteceği sözcük token'ının parçasıdır.
`generate.py` BPE rol girişindeki bu son boşluğu otomatik düzeltir.

## Veri

`data.txt` UTF-8 metindir ve Git tarafından yok sayılır. Türkçe Vikipedi
metinleri ve bu metinlerin ilk 1–2 cümlesinden türetilmiş soru-cevaplar
CC BY-SA 4.0 koşullarıyla kullanılır. Madde revizyonları ve katkıcı geçmişleri
`DATA_SOURCES.md` içindedir. V2 karışımı yaklaşık 20 MB; byte olarak
%28 diyalog, %72 düzyazıdır. 30 elle yazılmış selamlaşma/yardım diyaloğu
öğrenmeyi desteklemek için tekrar edilir. Sözlük en fazla 150 karakterdir.

```bash
# Yeni v1 düzyazı korpusu:
python -I tools/prepare_trwiki.py --out data.txt --target-mb 5
# Var olan v1 metnini yeniden indirmeden genişlet ve QA ile karıştır:
python -I tools/prepare_trwiki.py --append --out data.txt --target-mb 20 \
  --existing-raw-dir /tmp/onceki-v1-ham-veri --max-requests 600
```

Araç yalnızca seri MediaWiki API istekleri yapar; açıklayıcı User-Agent,
istekler arasında en az 1 sn ara ve hata durumunda geri çekilme kullanır.
Ham yanıtlar depo dışında yeni bir dizinde saklanır. `--append` v1 düzyazı
korpusuna bir kez uygulanır; önceki ham veriyi başlıklar, tekrar ayıklama ve
QA üretimi için okur. Başlık/kimlik ve aynı paragraflar tekilleştirilir.
Model, eğitim ve sohbet kodu çevrimdışı çalışır.

## Sohbet ve metin üretimi

```bash
python chat.py                       # alaz-25m-v3.pt varsa o, yoksa alaz-10m-v2.pt
python chat.py --checkpoint checkpoints/alaz-10m-v2.pt
python chat.py --temperature 0.7 --top-k 30 --device mps
python chat.py --no-retrieval        # yalnızca model üretimi
python generate.py --checkpoint checkpoints/alaz-10m-v2.pt \
  --prompt 'Merhaba' --max-new-tokens 300
```

Sohbet girdisi `Kullanıcı: ...` ve `Alaz: ` biçiminde hazırlanır. Son en çok
4 turdan context'e sığan tam turlar tutulur; uzun kullanıcı metninin sonu
kullanılır. Üretim yeni `Kullanıcı:` satırında, `Alaz:` satırında veya boş
satırda kesilir; soruyu birebir tekrar eden satır atılır, sonraki `Alaz:` satırı
yanıt sayılır.
Sözlük dışındaki karakterler uyarıyla atlanır. `çıkış` ile sohbet biter.
`generate.py` prompt'u kabuğun gerçek satır sonları içerecek şekilde
verilmelidir; yalnızca `chat.py` rol etiketlerini otomatik ekler.

Bu küçük karakter modeli anlam veya doğruluk garantisi vermez. Yanıtlar
anlamsız olabilir, uydurma bilgi üretebilir; önemli bilgileri güvenilir
kaynaklarla kontrol edin. Kısa context nedeniyle uzun konuşmaları izlemesi
sınırlıdır. Vikipedi'den türetilmiş QA eklenmesi güvenilir sohbet sağlamaz.

### Vikipedi araması (`--retrieval`, varsayılan açık)

`nedir`, `kimdir`, `nerededir` ve `hakkında` kalıplarındaki bilgi soruları
modele gitmeden önce Vikipedi maddelerinde aranır (`retrieval.py`,
bağımlılıksız). Başlık eşleşmesi büyük/küçük harf ve Türkçe I/İ farkını yok
sayar (`istanbul` → `İstanbul`, `ırak` → `Irak`); bulunamazsa başlığı sorguyu
yeterince kapsayan maddeler arasında BM25 yedeği denenir. İyi eşleşmede yanıt
maddenin ilk 1-3 cümlesi ve `(Kaynak: Vikipedi — Başlık)` notudur. Eşleşme
yoksa model üretir ve yanıta kısa bir "emin değilim" notu eklenir. Selamlaşma ve
sohbet her zaman model üretimidir. `--no-retrieval` aramayı kapatır; `--data`
ve `--index` yolları değiştirir.

Dizin varsayılan olarak `data_v3/train.txt` içindeki QA diyaloglarından
(`nedir/kimdir/nerede/nerededir/hakkında bilgi ver…`) ve başlığı
`data_v3/articles.jsonl` ile doğrulanan düzyazı girişlerinden kurulur
(`articles.jsonl` yalnızca başlık listesidir, madde metni içermez; v3 verisi yoksa
`data.txt` kullanılır). İlk açılışta `checkpoints/retrieval_index.json.gz`
(~20 MB, ~270 bin kayıt) olarak kaydedilir ve sonraki açılışlarda yaklaşık 1 sn'de
yüklenir; kaynak dosyalar değişirse yeniden kurulur (`python retrieval.py --rebuild
İstanbul`). BM25 yedeği tembel kurulur; çok anlamlı veya virgüllü (`Başlık, İlçe`)
maddeler yanlış eşleşmesin diye yalnızca başlığı sorguyu yeterince kapsayan
adaylar kabul edilir. Arama sonuçları modelin değil Vikipedi metninin yanıtıdır;
kaynak CC BY-SA 4.0'dır (`DATA_SOURCES.md`).

BPE checkpoint'lerde (`alaz-25m-v3.pt`) istem `Alaz:` ile boşluksuz biter; böylece
modelin ürettiği ` Sözcük` belirteci eğitim metnindeki gibi tek parça olur (boşluklu
bitiş yanıtların `, ` gibi artıklarla başlamasına yol açıyordu). Karakter modelleri
(`v1/v2`) `Alaz: ` ile biter. BPE'de sözlük dışı karakter süzmesi yapılmaz.

## Testler

```bash
python -m pytest -q
```

Ağsız testler v1 uyumluluğunu, presetlerin gerçek parametre sayısını,
LR programını, sohbet context/kesme davranışını ve QA/veri karışımını denetler.

## Google Colab ile eğitim

Hazır defter: [notebooks/alaz_colab.ipynb](notebooks/alaz_colab.ipynb)
([Colab'da aç](https://colab.research.google.com/github/Lordke46/Alaz/blob/main/notebooks/alaz_colab.ipynb)).

- **Otomatik hassasiyet seçimi:** L4/A100 gibi doğal `bf16` destekleyen GPU'larda `--precision bf16`,
  T4 gibi GPU'larda `--precision fp16` (`GradScaler` ile) kullanılır.
- **Ek eğitim bayrakları:** `--grad-accum N` (gradient biriktirme) ve `--compile` (`torch.compile`;
  checkpoint her zaman ham `state_dict` olarak kaydedildiği için `chat.py` ve `generate.py` ile uyumludur).
- **Veri ve checkpoint kalıcılığı:** Hazır `train.bin`, `val.bin`, `tokenizer.json`, `summary.json`
  dosyaları Google Drive üzerinde `MyDrive/Alaz/data_v3/` klasöründe tutulabilir (veya defter içindeki
  opsiyonel adımla resmi Türkçe Vikipedi dump'ından doğrudan Colab'da üretilebilir). Eğitim sırasında
  veriler hız için yerel SSD'ye kopyalanır, checkpoint'ler ise kesintilere karşı Drive'a kaydedilir.

## Lisans

- **Kaynak kodu:** [MIT Lisansı](LICENSE) altında paylaşılmaktadır.
- **Veri ve atıflar:** Türkçe Vikipedi kaynaklı eğitim korpusları ve türetilmiş
  QA içerikleri **CC BY-SA 4.0** lisansına tabidir; ayrıntılar ve madde
  revizyon geçmişleri [DATA_SOURCES.md](DATA_SOURCES.md) dosyasındadır.
  Bu verilerle eğitilmiş model ağırlıklarını paylaşmadan önce lisans
  yükümlülüklerini kontrol edin.
