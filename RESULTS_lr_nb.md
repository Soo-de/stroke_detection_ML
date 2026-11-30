# Logistic Regression ve Naive Bayes: sonuçlar ve final çalıştırma notu

Bu dosya ekip içi kayıt. Eğitilmiş modeller (`models/*.joblib`) repoya konmaz; final çalıştırmada tüm modeller tek bilgisayarda, aynı ortamda yeniden eğitilir. Burada o çalıştırmada kullanılacak en iyi parametreler, denenen bütün değerler ve bu bilgisayarda alınan sonuçlar var. Final çalıştırmanın sonuçları bunlarla karşılaştırılabilir.

- Notebook'lar: `notebooks/05_model_lr.ipynb`, `notebooks/05_model_nb.ipynb`
- Kayıt tarihi: 2026-11-30, branch `lr-nb-explainability` (main `7a56337` üstünde). Bu branch'te iki notebook'a eklenenler: "dengeleme yok" seçeneğinin LR aramasına katılması, dengeleme için eşitlik kuralı, NB'de `var_smoothing` için eşitlik kuralı, varsayılan ve ayarlı model tablosu, grafiklerin yorumu, tek hasta açıklaması (yakalanan, kaçırılan, yanlış alarm) ve özellik çıkarma.
- Ortam: scikit-learn 1.5.1, imbalanced-learn 0.12.3, shap 0.46.0, numpy 1.26.4, pandas 2.2.2.

## Ortak ayarlar

| Ayar | Değer |
|---|---|
| Veri | `data/train.csv` / `data/test.csv` (01'in çıktısı, %80/%20 katmanlı, `RANDOM_STATE=42`) |
| CV | 5 katlı stratified, `shared_cv()` |
| Seçim metriği | CV PR-AUC (fold ortalaması) |
| Std | 5 katın standart sapması, ddof=1 (`cv_evaluate` ile aynı) |
| Eşik | CV OOF skorlarından, %80 recall'u en az yanlış alarmla sağlayan eşik |
| Rastgele tahmin seviyesi | PR-AUC ≈ 0,087 (eğitimdeki inme oranı) |

## Seçim kuralları (iki notebook'ta aynı)

1. **Dengeleme:** En yüksek CV PR-AUC'yi veren yöntem seçilir. En iyi yöntem ile SMOTE arasındaki fark `TIE_TOLERANCE = 0.005`'ten küçükse iki yöntem pratikte eşit sayılır ve **SMOTE** seçilir.
   - Gerekçe: Ödev yönergesi "veri dengesiz ise SMOTE gibi veri dengeleme tekniklerini kullanarak dengeli bir veri seti oluşturun" diyor. Skorlar eşitken skor seçim yapamaz; yönergenin istediği yöntem tercih edilir.
   - 0,005, katlar arası std'nin (bu iki modelde 0,022-0,029) dörtte biri ile beşte biri arasında. Sınır bilerek dar: DT'de (SMOTE 0,133, en iyi 0,170) ve RF'de (0,195, 0,221) SMOTE'u seçtirmez.
2. **NB'de `var_smoothing`:** Seçilen dengelemede en iyi skordan 0,005 içindeki değerler eşit sayılır, **en küçüğü** seçilir.
   - Gerekçe: Belli bir noktadan sonra `var_smoothing`'i büyütmek sıralamayı (PR-AUC'yi) değiştirmez, yalnız bütün olasılıkları birbirine yaklaştırır. SMOTE ile 1000'de kişilerin %90'ının skoru 0,499-0,501'e sıkışıyor (eşik ve SHAP/LIME anlamsızlaşıyor); 1'de 0,08-0,93.

## Final çalıştırmada kullanılacak parametreler

```python
# Logistic Regression
LogisticRegression(solver="liblinear", penalty="l2", C=0.001,
                   max_iter=3000, random_state=RANDOM_STATE)
build_pipeline(model, balancing="smote")

# Naive Bayes
GaussianNB(var_smoothing=1.0)
build_pipeline(model, balancing="smote")
```

Notebook'lar aramayı ve seçim kurallarını kendisi uygular; final çalıştırmada notebook olduğu gibi çalıştırılırsa aynı parametreler çıkmalı. Çıkmazsa bu dosyadaki değerlerle karşılaştırılır.

## Logistic Regression

### Denenen değerler

| Parametre | Değerler |
|---|---|
| dengeleme | yok, class_weight="balanced", SMOTE |
| penalty | l1, l2 |
| C | 0.001, 0.01, 0.1, 1, 10 |
| solver | liblinear (sabit; l1 ve l2'yi destekler) |

3 × 2 × 5 = 30 aday. Süre bu bilgisayarda ~13 sn (notebook tamamı ~25 sn).

### Baseline ve ayarlı model (CV PR-AUC, ortalama ± std)

| Model | PR-AUC |
|---|---|
| Varsayılan (lbfgs, l2, C=1), dengeleme yok | 0,199 ± 0,023 |
| Varsayılan + class_weight | 0,200 ± 0,021 |
| Varsayılan + SMOTE | 0,185 ± 0,035 |
| **Ayarlı (SMOTE, l2, C=0,001)** | **0,208 ± 0,022** (ROC-AUC 0,716) |

Arama dengeleme yok ve class_weight'te skoru std'nin altında artırıyor (+0,010, +0,008). SMOTE'ta kazanç +0,022 (≈ bir std): SMOTE ancak güçlü düzenlileştirmeyle diğerlerinin düzeyine çıkıyor.

### Parametre başına etki (diğerleri en iyi değerde sabit)

Dengeleme (her dengelemenin kendi en iyi ayarı; recall/precision/F1 0,5 eşikte):

| dengeleme | en iyi ayar | CV PR-AUC | std | recall | precision | F1 | train PR-AUC | train − CV |
|---|---|---|---|---|---|---|---|---|
| yok | l1, C=0,01 | 0,2085 | 0,029 | 0,000 | 0,000 | 0,000 | 0,203 | −0,005 |
| **smote** | **l2, C=0,001** | **0,2075** | 0,022 | 0,624 | 0,146 | 0,237 | 0,208 | 0,001 |
| class_weight (balanced) | l2, C=0,01 | 0,2073 | 0,025 | 0,644 | 0,151 | 0,245 | 0,214 | 0,006 |

En iyi (yok) ile SMOTE farkı 0,001 < 0,005 → eşitlik kuralıyla SMOTE.

C (SMOTE, l2):

| C | CV PR-AUC | std | train PR-AUC | train − CV |
|---|---|---|---|---|
| **0,001** | **0,208** | 0,022 | 0,208 | 0,001 |
| 0,01 | 0,195 | 0,024 | 0,203 | 0,008 |
| 0,1 | 0,190 | 0,035 | 0,197 | 0,007 |
| 1 | 0,185 | 0,035 | 0,195 | 0,010 |
| 10 | 0,184 | 0,034 | 0,193 | 0,009 |

penalty (SMOTE, C=0,001): **l2 0,208** ± 0,022, l1 0,087 ± 0,001. L1 + C=0,001 bütün katsayıları sıfıra indiriyor (üç dengelemede de 0,087).

**Yorum:** 30 adayın 22'si en iyinin bir std içinde. Train − CV farkı en fazla 0,032 (zayıf düzenlileştirme, C ≥ 1), seçilen ayarda 0,001: ezber yok.

### Test (bu bilgisayarda, eşik 0,444)

| Recall | Precision | F1 | ROC-AUC | PR-AUC | Yakalanan | Yanlış alarm |
|---|---|---|---|---|---|---|
| 0,792 | 0,145 | 0,244 | 0,765 | 0,250 | 61 / 77 | 361 / 804 |

CV OOF (havuzlanmış) PR-AUC: 0,195. Aynı eşikte CV: recall 0,801, precision 0,138, 1000 kişide 433 yanlış alarm.

### Overfitting

| | Değer |
|---|---|
| Train − CV PR-AUC (final) | 0,001 (0,208 / 0,208) |
| Öğrenme eğrisi (eğitim boyutu 281 → 2816) | train 0,246 → 0,209, CV 0,198 → 0,206 |

### Model neye dayanıyor?

| Sıra | Özellik | Katsayı | Odds ratio | SHAP (ort. \|değer\|) |
|---|---|---|---|---|
| 1 | AGE | 0,336 | 1,399 | 0,281 |
| 2 | SEX_female | −0,212 | 0,809 | 0,105 |
| 3 | comorbidity_count | 0,110 | 1,116 | 0,097 |
| 4 | DIABP | 0,113 | 1,119 | 0,085 |
| 5 | mean_arterial_pressure | 0,104 | 1,109 | 0,077 |
| 6 | SYSBP | 0,082 | 1,086 | 0,060 |

Ters işaretliler (DIABETES, PREVCHD, CURSMOKE hafif negatif): çoklu doğrusallık. HEARTRTE negatif: klinik olarak beklenmeyen, nedensel değil. LIME (en yüksek skor): #789, skor 0,853, gerçek inme (62 yaş, 248/130, hipertansiyon öyküsü).

## Naive Bayes

### Denenen değerler

| Parametre | Değerler |
|---|---|
| dengeleme | yok, SMOTE (aramada); priors=[0.5, 0.5] (bölüm 3'te ayrıca) |
| var_smoothing | 1e-9 ile 1000 arası, logaritmik 13 değer |

2 × 13 = 26 aday. Süre ~4 sn (notebook tamamı ~50 sn, çoğu KernelExplainer). `priors` aramaya alınmadı: PR-AUC ve ROC-AUC "yok" ile aynı (0,168 / 0,169), sıralamayı değiştirmiyor.

### Baseline ve ayarlı model (CV PR-AUC, ortalama ± std)

| Model | PR-AUC |
|---|---|
| Varsayılan (var_smoothing=1e-9), dengeleme yok | 0,169 ± 0,016 |
| Varsayılan + priors=[0.5, 0.5] | 0,168 |
| Varsayılan + SMOTE | 0,188 ± 0,019 |
| Aramanın en iyisi, dengeleme yok (var_smoothing=10) | 0,197 ± 0,028 |
| Aramanın en iyisi, SMOTE (var_smoothing=1000) | 0,196 ± 0,025 |
| **Seçilen (SMOTE, var_smoothing=1)** | **0,193 ± 0,024** (ROC-AUC 0,700) |

### Parametre başına etki

Dengeleme (her dengelemenin kendi en iyi ayarı; recall/precision/F1 0,5 eşikte):

| dengeleme | en iyi var_smoothing | CV PR-AUC | std | recall | precision | F1 | train PR-AUC | train − CV |
|---|---|---|---|---|---|---|---|---|
| yok | 10 | 0,1967 | 0,028 | 0,000 | 0,000 | 0,000 | 0,191 | −0,005 |
| **smote** | 1000 | **0,1956** | 0,025 | 0,575 | 0,154 | 0,242 | 0,193 | −0,003 |

En iyi (yok) ile SMOTE farkı 0,0011 < 0,005 → eşitlik kuralıyla SMOTE.

var_smoothing:

| var_smoothing | yok: CV PR-AUC | yok: std | SMOTE: CV PR-AUC | SMOTE: std | SMOTE: train − CV |
|---|---|---|---|---|---|
| 1e-9 … 1e-4 | 0,169 | 0,016 | 0,1875 | 0,019 | −0,001 |
| 0,001 | 0,170 | 0,016 | 0,1876 | 0,021 | −0,001 |
| 0,01 | 0,174 | 0,018 | 0,1850 | 0,020 | 0,000 |
| 0,1 | 0,182 | 0,021 | 0,1903 | 0,021 | −0,003 |
| **1** | 0,186 | 0,023 | **0,1933** | 0,024 | −0,003 |
| 10 | 0,197 | 0,028 | 0,1953 | 0,025 | −0,003 |
| 100 | 0,195 | 0,025 | 0,1956 | 0,025 | −0,003 |
| 1000 | 0,195 | 0,025 | 0,1956 | 0,025 | −0,003 |

SMOTE'ta en iyi 0,1956; 0,005 içindekiler 1, 10, 100, 1000 → en küçüğü 1.

Skor yayılımı (SMOTE, CV OOF, kişilerin %5-%95 aralığı): 1000 → 0,499-0,501; 100 → 0,489-0,510; 10 → 0,40-0,60; **1 → 0,08-0,93**.

**Yorum:** 26 adayın hepsi en iyinin bir std içinde. Train − CV ≈ 0 her yerde: NB ezberleyemez.

### Feature engineering etkisi

| | CV PR-AUC | ROC-AUC |
|---|---|---|
| FE açık (final) | 0,193 | 0,700 |
| FE kapalı | 0,192 | 0,704 |

Tansiyon sütunları arası korelasyon 0,94-0,95; bağımsızlık varsayımı bozuk, ama sıralama değişmiyor.

### Test (bu bilgisayarda, eşik 0,275)

| Recall | Precision | F1 | ROC-AUC | PR-AUC | Yakalanan | Yanlış alarm |
|---|---|---|---|---|---|---|
| 0,818 | 0,143 | 0,244 | 0,757 | 0,224 | 63 / 77 | 377 / 804 |

CV OOF (havuzlanmış) PR-AUC: 0,182. Aynı eşikte CV: recall 0,801, precision 0,129, 1000 kişide 471 yanlış alarm. Olasılıklar kalibre değil (SMOTE önseli 0,5 yapıyor, bağımsızlık varsayımı skorları uçlara itiyor).

### Overfitting

| | Değer |
|---|---|
| Train − CV PR-AUC (final) | −0,003 (0,190 / 0,193) |
| Öğrenme eğrisi (eğitim boyutu 281 → 2816) | train 0,276 → 0,189, CV 0,184 → 0,194 |

### Model neye dayanıyor?

| Sıra | Özellik | SHAP (ort. \|değer\|, olasılık) | Sınıf ortalaması farkı (std) |
|---|---|---|---|
| 1 | AGE | 0,050 | 0,679 |
| 2 | SYSBP | 0,046 | 0,646 |
| 3 | mean_arterial_pressure | 0,044 | 0,639 |
| 4 | comorbidity_count | 0,042 | 0,547 |
| 5 | DIABP | 0,037 | 0,563 |
| 6 | pulse_pressure | 0,037 | 0,516 |

Dört tansiyon sütununun dördü ilk altıda (bilgiyi birkaç kez sayma). LIME (en yüksek skor): #678, skor 1,000, **inme yok** (64 yaş, sistolik 176, diyabet, hipertansiyon öyküsü): aşırı güvenin örneği. SHAP'ta çok yüksek glukozlu bir hasta için glukoz tek başına +0,33.

## Tek hasta açıklaması (LR bölüm 9.1, NB bölüm 11.1)

Çalışma eşiğinde, her grupta skoru grup medyanına en yakın hasta (indeks = `X_test` satır konumu). Model ayrıştırması kesin (LR: sabit + Σ katsayı × değer; NB: log önsel oranı + Σ log P(x|inme) − log P(x|yok)), kontrol: katkıların toplamı modelin skorunu veriyor (iki modelde de `True`).

| | Yakalanan inme | Kaçırılan inme | Yanlış alarm |
|---|---|---|---|
| LR, eşik 0,444 | #734, skor 0,652: 66 yaş erkek, koroner hastalık + kalp krizi + hipertansiyon öyküsü, tansiyon 117/76. Yaş +0,62, hastalık sayısı +0,31 (log-odds) | #165, skor 0,382: 43 yaş erkek, koroner hastalık + anjina, hipertansiyon yok, nabız 95. Yaş −0,26, nabız −0,12. Kaçırılan 16 hastanın skoru 0,31-0,44 | #697, skor 0,551: 62 yaş kadın, hipertansiyon öyküsü, 137/85. Yaş +0,47; kadın −0,21, eğitim −0,15 |
| NB, eşik 0,275 | #591, skor 0,783: 56 yaş erkek, hipertansiyon öyküsü, 147/96. LIME: sistolik > 144 (+0,39) | #189, skor 0,186: 39 yaş kadın, 127,5/86,5, öykü yok. Yaş −0,52 (log-odds). Kaçırılan 14 hastanın skoru 0,13-0,27 | #347, skor 0,547: 56 yaş kadın, tanısız 142/94, BMI 31. LIME: diyastolik > 90 (+0,14) |

## Özellik çıkarma (LR bölüm 9.2, NB bölüm 11.2)

DT/RF ile aynı tasarım; tek fark: çıkarma adımı `encode`'dan hemen sonra, **SMOTE'tan önce** (SMOTE komşuları bütün sütunlarla seçtiği için). Eşik her satırda %80 recall kuralıyla OOF'tan yeniden seçilir.

Logistic Regression:

| Çıkarılan | CV PR-AUC | ROC-AUC | Eşik | Precision (OOF) | 1000 kişide yanlış alarm |
|---|---|---|---|---|---|
| Hiçbiri (final) | 0,208 ± 0,022 | 0,716 | 0,444 | 0,138 | 433 |
| AGE | 0,185 ± 0,024 | 0,674 | 0,412 | 0,117 | 526 |
| AGE + comorbidity_count (bileşenler kalır) | 0,184 ± 0,033 | 0,663 | 0,416 | 0,113 | 548 |
| AGE + eşlik eden hastalık (4 sütun) | 0,185 ± 0,032 | 0,663 | 0,415 | 0,112 | 550 |
| Tansiyon kümesi | 0,180 ± 0,027 | 0,711 | 0,449 | 0,134 | 449 |
| AGE + tansiyon kümesi | 0,146 ± 0,022 | 0,657 | 0,438 | 0,119 | 516 |

Naive Bayes:

| Çıkarılan | CV PR-AUC | ROC-AUC | Eşik | Precision (OOF) | 1000 kişide yanlış alarm |
|---|---|---|---|---|---|
| Hiçbiri (final) | 0,193 ± 0,024 | 0,700 | 0,275 | 0,129 | 471 |
| AGE | 0,182 ± 0,025 | 0,675 | 0,258 | 0,118 | 522 |
| AGE + comorbidity_count (bileşenler kalır) | 0,177 ± 0,024 | 0,666 | 0,294 | 0,114 | 543 |
| AGE + eşlik eden hastalık (4 sütun) | 0,178 ± 0,027 | 0,663 | 0,302 | 0,113 | 547 |
| Tansiyon kümesi | 0,168 ± 0,018 | 0,701 | 0,448 | 0,137 | 437 |
| AGE + tansiyon kümesi | 0,147 ± 0,020 | 0,651 | 0,420 | 0,112 | 549 |

Recall (OOF) her satırda 0,801.

**Yorum:** Dört modelde (LR, NB, DT, RF) aynı tablo: yaş tek başına çıkarılınca düşüş ≈ bir std, yaş + tansiyon birlikte çıkarılınca belirgin (LR'de ≈ üç std). NB'de tansiyon kümesi çıkarılınca PR-AUC düşüyor ama yanlış alarm azalıyor (471 → 437): tansiyonu altı kez saymanın yarattığı aşırı güven kalkıyor.

## LR ve NB karşılaştırması

| | LR | NB |
|---|---|---|
| Final ayar | SMOTE, l2, C=0,001 | SMOTE, var_smoothing=1 |
| CV PR-AUC | 0,208 ± 0,022 | 0,193 ± 0,024 |
| CV ROC-AUC | 0,716 ± 0,034 | 0,700 ± 0,025 |
| Test PR-AUC / ROC-AUC | 0,250 / 0,765 | 0,224 / 0,757 |
| Test yakalanan / yanlış alarm | 61/77, 361 | 63/77, 377 |
| Train − CV | 0,001 | −0,003 |
| Kat başına eğitim süresi | 0,02 sn | 0,01 sn |

LR biraz önde (PR-AUC farkı 0,015, std içinde) ve olasılıkları daha anlamlı.

## Yapılmayanlar

DT ve RF notebook'larındaki test bootstrap aralıkları ve iç içe (nested) CV LR ve NB'de yapılmadı (ödevde ve hocanın listesinde istenmiyor).

## Final çalıştırma için kontrol

1. `01_data_preprocessing` önce çalışır, `data/train.csv` ve `data/test.csv` üretir (aynı seed → aynı bölme).
2. `05_model_lr` ve `05_model_nb` baştan sona çalışır; seçilen parametreler yukarıdakilerle aynı mı bakılır (notebook çıktısında "Seçilen:" satırı).
3. CV ve test sayıları yukarıdakilerle karşılaştırılır; küçük farklar (sürüm, işlemci) beklenir, seçim değişirse not edilir.
4. Sonra `09_model_comparison` çalışır. Not: 09 LR'yi `{"model", "threshold"}` sözlüğü olarak, NB'yi pipeline olarak yükler; ikisi de desteklenir.
