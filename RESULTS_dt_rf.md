# Decision Tree ve Random Forest: sonuçlar ve final çalıştırma notu

Bu dosya ekip içi kayıt. Eğitilmiş modeller (`models/*.joblib`) repoya konmaz; final çalıştırmada tüm modeller tek bilgisayarda, aynı ortamda yeniden eğitilir. Burada o çalıştırmada kullanılacak en iyi parametreler, denenen bütün değerler ve bu bilgisayarda alınan sonuçlar var. Final çalıştırmanın sonuçları bunlarla karşılaştırılabilir.

- Notebook'lar: `notebooks/07_model_dt.ipynb`, `notebooks/07_model_rf.ipynb`
- Kayıt: final çalıştırma (Python 3.13, `requirements.txt` sürümleri), tüm sayılar tek makinede, aynı çalıştırmada üretildi; tüm tablolar `tables/`, şekiller `figures/` altında
- Denenen her adayın tam sonucu: `tables/dt_grid_results.csv` (432 aday), `tables/rf_grid_results.csv` (588 aday: 392 temel + 196 `max_features=0.1` genişletmesi)

## Ortak ayarlar

| Ayar | Değer |
|---|---|
| Veri | `data/train.csv` / `data/test.csv` (01'in çıktısı, %80/%20 katmanlı, `RANDOM_STATE=42`) |
| CV | 5 katlı stratified, `shared_cv()` |
| Seçim kuralı (8 modelde aynı) | CV PR-AUC ortalaması en yüksek aday seçilir; dengeleme seçenekleri aramanın parçasıdır. Ezberleme seçim ölçütü değildir, ayrıca raporlanır |
| Kenar kontrolü | İlk ızgarada en iyi değer kenardaysa o parametre bir adım genişletilir; DT'de derinlik ve yaprak, RF'de derinlik ve yaprak iç noktada kaldı, RF'de `max_features` alt uçtaydı ve 0,1 eklendi (`sqrt` yine en iyi) |
| Std | 5 katın standart sapması, ddof=1 (`cv_evaluate` ile aynı) |
| Eşik | CV OOF skorlarından, %80 recall'u en az yanlış alarmla sağlayan eşik (bölüm 6) |
| Rastgele tahmin seviyesi | PR-AUC ≈ 0,087 (eğitimdeki inme oranı) |

## Final çalıştırmada kullanılacak parametreler

```python
# Decision Tree
DecisionTreeClassifier(max_depth=4, min_samples_leaf=80, criterion="gini",
                       class_weight=None, random_state=RANDOM_STATE)
build_pipeline(model, balancing="none")

# Random Forest
RandomForestClassifier(n_estimators=300, max_depth=3, min_samples_leaf=40,
                       max_features="sqrt", class_weight=None,
                       random_state=RANDOM_STATE, n_jobs=-1)
build_pipeline(model, balancing="none")
```

Notebook'lar GridSearch'ü kendisi yapıp en iyiyi seçiyor; final çalıştırmada notebook olduğu gibi çalıştırılırsa aynı parametreler çıkmalı. Çıkmazsa (farklı sklearn sürümü vb.) bu dosyadaki değerlerle karşılaştırılır.

**Dengeleme yok seçildi.** İki modelde de "dengeleme yok" en yüksek CV PR-AUC'yi verdi, SMOTE en düşüğü. Bu yüzden iki model 0,5 eşikte hiç inme demiyor (aşağıdaki tablolarda recall/precision/F1 0,5 eşikte 0). Dengesizlik eşikle çözülüyor: çalışma eşiği bölüm 6'dan gelir. 09 da her model için kendi %80 recall eşiğini seçiyor.

## Decision Tree

### Denenen değerler

| Parametre | Değerler |
|---|---|
| dengeleme | yok, SMOTE, class_weight="balanced" |
| max_depth | 2, 3, 4, 5, 6, 8, 10, None |
| min_samples_leaf | 1, 5, 10, 20, 40, 80, 120, 160, 240 |
| criterion | gini, entropy |

3 × 8 × 9 × 2 = 432 aday. Süre bu bilgisayarda ~26 sn.

### Baseline ve ayarlı model (CV PR-AUC, ortalama ± std)

| Model | PR-AUC |
|---|---|
| Varsayılan, dengeleme yok | 0,095 ± 0,010 |
| Varsayılan + SMOTE | 0,102 ± 0,013 |
| **Ayarlı (yok, derinlik 4, leaf 80, gini)** | **0,170 ± 0,010** (ROC-AUC 0,689, 12 yaprak) |

### Parametre başına etki (diğerleri en iyi değerde sabit)

Dengeleme (recall/precision/F1 0,5 eşikte):

| dengeleme | CV PR-AUC | std | recall | precision | F1 | train PR-AUC | train − CV |
|---|---|---|---|---|---|---|---|
| **yok** | **0,170** | 0,010 | 0,000 | 0,000 | 0,000 | 0,208 | 0,038 |
| class_weight (balanced) | 0,162 | 0,018 | 0,650 | 0,138 | 0,228 | 0,209 | 0,047 |
| smote | 0,133 | 0,011 | 0,516 | 0,146 | 0,227 | 0,167 | 0,034 |

max_depth:

| max_depth | CV PR-AUC | std | train PR-AUC | train − CV |
|---|---|---|---|---|
| 2 | 0,155 | 0,014 | 0,167 | 0,012 |
| 3 | 0,163 | 0,014 | 0,190 | 0,027 |
| **4** | **0,170** | 0,010 | 0,208 | 0,038 |
| 5 | 0,166 | 0,013 | 0,220 | 0,054 |
| 6 | 0,167 | 0,015 | 0,226 | 0,059 |
| 8 | 0,168 | 0,014 | 0,228 | 0,060 |
| 10 | 0,168 | 0,015 | 0,228 | 0,060 |
| None | 0,168 | 0,015 | 0,228 | 0,060 |

min_samples_leaf:

| min_samples_leaf | CV PR-AUC | std | train PR-AUC | train − CV |
|---|---|---|---|---|
| 1 | 0,158 | 0,014 | 0,270 | 0,113 |
| 5 | 0,162 | 0,016 | 0,259 | 0,097 |
| 10 | 0,155 | 0,013 | 0,249 | 0,094 |
| 20 | 0,144 | 0,010 | 0,233 | 0,090 |
| 40 | 0,164 | 0,016 | 0,217 | 0,052 |
| **80** | **0,170** | 0,010 | 0,208 | 0,038 |
| 120 | 0,168 | 0,013 | 0,202 | 0,034 |
| 160 | 0,161 | 0,012 | 0,196 | 0,035 |
| 240 | 0,154 | 0,009 | 0,177 | 0,023 |

criterion: **gini 0,170** ± 0,010, entropy 0,157 ± 0,010.

**Yorum:** 432 adayın 74'ü en iyinin bir std içinde; derinlik 4'ten sonrası CV'de bir şey katmıyor, yalnız train-CV farkını büyütüyor. Farklar küçük olduğu için daha sade ağaç (derinlik 4) seçildi. Önceki seçim (SMOTE, derinlik 5, leaf 80, entropy) 0,168 ± 0,045 idi.

### Test (bu bilgisayarda, eşik 0,053)

| Recall | Precision | F1 | ROC-AUC | PR-AUC | Yakalanan | Yanlış alarm |
|---|---|---|---|---|---|---|
| 0,909 | 0,135 | 0,236 | 0,742 | 0,208 | 70 / 77 | 447 / 804 |

CV OOF (havuzlanmış) PR-AUC: 0,177.

## Random Forest

### Denenen değerler

| Parametre | Değerler |
|---|---|
| dengeleme | yok, SMOTE, class_weight="balanced", class_weight="balanced_subsample" |
| max_depth | 2, 3, 4, 6, 8, 12, None |
| min_samples_leaf | 1, 5, 10, 20, 40, 80, 160 |
| max_features | "sqrt", 0.5 |
| n_estimators | 300 (sabit, aranmadı) |

4 × 7 × 7 × 2 = 392 aday. Grid süresi bu bilgisayarda ~4 dk, notebook tamamı ~6 dk.

### Baseline ve ayarlı model (CV PR-AUC, ortalama ± std)

| Model | PR-AUC |
|---|---|
| Varsayılan (100 ağaç), dengeleme yok | 0,169 ± 0,015 |
| Varsayılan + SMOTE | 0,165 ± 0,020 |
| **Ayarlı (yok, derinlik 3, leaf 40, sqrt, 300 ağaç)** | **0,221 ± 0,033** (ROC-AUC 0,712) |

### Parametre başına etki (diğerleri en iyi değerde sabit)

Dengeleme (recall/precision/F1 0,5 eşikte):

| dengeleme | CV PR-AUC | std | recall | precision | F1 | train PR-AUC | train − CV |
|---|---|---|---|---|---|---|---|
| **yok** | **0,221** | 0,033 | 0,000 | 0,000 | 0,000 | 0,242 | 0,020 |
| class_weight (balanced_subsample) | 0,213 | 0,030 | 0,572 | 0,152 | 0,240 | 0,249 | 0,036 |
| class_weight (balanced) | 0,212 | 0,033 | 0,595 | 0,149 | 0,238 | 0,245 | 0,033 |
| smote | 0,195 | 0,026 | 0,556 | 0,152 | 0,239 | 0,240 | 0,045 |

max_depth:

| max_depth | CV PR-AUC | std | train PR-AUC | train − CV |
|---|---|---|---|---|
| 2 | 0,216 | 0,030 | 0,230 | 0,015 |
| **3** | **0,221** | 0,033 | 0,242 | 0,020 |
| 4 | 0,208 | 0,022 | 0,264 | 0,056 |
| 6 | 0,211 | 0,020 | 0,297 | 0,087 |
| 8 | 0,203 | 0,022 | 0,310 | 0,107 |
| 12 | 0,206 | 0,019 | 0,313 | 0,107 |
| None | 0,206 | 0,019 | 0,313 | 0,107 |

min_samples_leaf:

| min_samples_leaf | CV PR-AUC | std | train PR-AUC | train − CV |
|---|---|---|---|---|
| 1 | 0,210 | 0,026 | 0,291 | 0,081 |
| 5 | 0,209 | 0,027 | 0,277 | 0,068 |
| 10 | 0,214 | 0,026 | 0,270 | 0,056 |
| 20 | 0,216 | 0,028 | 0,258 | 0,043 |
| **40** | **0,221** | 0,033 | 0,242 | 0,020 |
| 80 | 0,209 | 0,024 | 0,230 | 0,022 |
| 160 | 0,197 | 0,016 | 0,216 | 0,019 |

max_features: **sqrt 0,221** ± 0,033, 0.5 0,211 ± 0,019.

**Yorum:** 392 adayın 316'sı en iyinin bir std içinde; parametreler arası farkların çoğu gürültü düzeyinde. Net olanlar: ayarlı model varsayılanı geçiyor, SMOTE geride, derinlik arttıkça train-CV farkı 0,015'ten 0,107'ye çıkıyor (ezber). Önceki seçim balanced_subsample, derinlik 4, leaf 10, sqrt idi.

### Test (bu bilgisayarda, eşik 0,068)

| Recall | Precision | F1 | ROC-AUC | PR-AUC | Yakalanan | Yanlış alarm |
|---|---|---|---|---|---|---|
| 0,870 | 0,151 | 0,258 | 0,766 | 0,237 | 67 / 77 | 376 / 804 |

CV OOF (havuzlanmış) PR-AUC: 0,190.

## Tek hasta açıklaması ve özellik çıkarma (notebook bölüm 10.1 ve 10.2)

Hasta seçimi: çalışma eşiğinde, test setindeki yakalanan ve kaçırılan inme vakalarının her biri için skoru grup medyanına en yakın hasta (indeks = `X_test` satır konumu). Bölüm 10'daki eski LIME hastası en yüksek skorlu hastaydı: DT'de #75 (inme, yakalanmış), RF'de #438 (**inme yok**, yanlış alarm).

| | Yakalanan (doğru pozitif) | Kaçırılan (yanlış negatif) |
|---|---|---|
| DT, eşik 0,053 | #79, skor 0,131: 64 yaş, hipertansiyon öyküsü, diyabet, sistolik 147. Yaprak: 214 kişi, inme oranı %13. LIME: yaş > 57, hipertansiyon öyküsü, sistolik > 144 | #138, skor 0,021: 46 yaş, hipertansiyon öyküsü yok, 120/84. Yaprak: 1162 kişi, inme oranı %2,1; kaçırılan 7 vakanın hepsi bu yaprakta. LIME: hipertansiyon öyküsü yok, yaş 42-49 |
| RF, eşik 0,068 | #300, skor 0,135: 55 yaş, hipertansiyon öyküsü, sistolik 155, günde 9 sigara. LIME: sistolik > 144, hipertansiyon öyküsü | #139, skor 0,050: 51 yaş, hipertansiyon öyküsü yok, 102/71,5. LIME: hipertansiyon öyküsü yok, sistolik ≤ 117,5. Kaçırılan 10 vakanın skorları 0,042-0,068 (eşiğe yakın) |

Özellik çıkarma: final yapılandırma, hiperparametreler yeniden aranmadan, aynı 5 katlı CV'de. Çıkarma kodlamadan sonra ve türetilmiş sütunlarla birlikte yapılır (tansiyon kümesi = SYSBP, DIABP, pulse_pressure, mean_arterial_pressure, bp_stage_*; eşlik eden hastalık = comorbidity_count, DIABETES, PREVHYP, PREVCHD). Eşik her satırda %80 recall kuralıyla OOF'tan yeniden seçilir.

Decision Tree (rastgele düzey 0,087):

| Çıkarılan | CV PR-AUC | ROC-AUC | Eşik | Recall (OOF) | Precision (OOF) | 1000 kişide yanlış alarm |
|---|---|---|---|---|---|---|
| Hiçbiri (final) | 0,170 ± 0,010 | 0,689 | 0,053 | 0,804 | 0,127 | 479 |
| AGE | 0,161 ± 0,011 | 0,652 | 0,047 | 0,863 | 0,103 | 651 |
| AGE + comorbidity_count (bileşenler kalır) | 0,150 ± 0,022 | 0,623 | 0,051 | 0,807 | 0,103 | 608 |
| AGE + eşlik eden hastalık (4 sütun) | 0,139 ± 0,021 | 0,594 | 0,041 | 0,820 | 0,096 | 670 |
| Tansiyon kümesi | 0,149 ± 0,007 | 0,680 | 0,053 | 0,804 | 0,127 | 479 |
| AGE + tansiyon kümesi | 0,131 ± 0,021 | 0,629 | 0,055 | 0,807 | 0,113 | 552 |

Random Forest:

| Çıkarılan | CV PR-AUC | ROC-AUC | Eşik | Recall (OOF) | Precision (OOF) | 1000 kişide yanlış alarm |
|---|---|---|---|---|---|---|
| Hiçbiri (final) | 0,221 ± 0,033 | 0,712 | 0,068 | 0,801 | 0,132 | 456 |
| AGE | 0,195 ± 0,033 | 0,681 | 0,059 | 0,801 | 0,120 | 510 |
| AGE + comorbidity_count (bileşenler kalır) | 0,191 ± 0,030 | 0,675 | 0,060 | 0,801 | 0,115 | 536 |
| AGE + eşlik eden hastalık (4 sütun) | 0,189 ± 0,038 | 0,672 | 0,062 | 0,801 | 0,116 | 533 |
| Tansiyon kümesi | 0,192 ± 0,017 | 0,713 | 0,074 | 0,801 | 0,139 | 430 |
| AGE + tansiyon kümesi | 0,161 ± 0,013 | 0,664 | 0,061 | 0,801 | 0,113 | 544 |

**Yorum:** Hiçbir özellik tek başına modeli çökertmiyor (farklar çoğunlukla fold std'si içinde); yaş çıkınca aynı recall için yanlış alarm artıyor (DT 479 → 651, RF 456 → 510). RF'de yaş ve tansiyon kümesi birlikte çıkarılınca belirgin düşüş var (0,161, varsayılan RF 0,169 düzeyi); yani iki grup birbirinin yedeği gibi çalışıyor. DT'de ağacın skoru kesikli olduğu için recall %80'in üstüne çıkabiliyor (AGE satırında 0,863).

## Doğrulama güvenilirliği: bootstrap aralıkları ve iç içe CV (notebook bölüm 8.1, 8.2, RF'de 9.1)

Soru: "tek test bölmesine ve şanslı bir CV seed'ine ne kadar güvenilir?" Model ve eşikler değişmedi; yalnızca belirsizlik ölçüldü. Sonuçlar bu bilgisayarda alındı.

### Test setinin bootstrap aralıkları

Katmanlı bootstrap (inmeli 77 ve inmesiz 804 kişi ayrı çekilir), 2000 örnekleme, seed 42, çalışma eşiğinde sabit model. Aralık = %2,5 - %97,5 yüzdelik dilimi.

| Metrik | DT (eşik 0,053): nokta | DT: %95 aralık | RF (eşik 0,068): nokta | RF: %95 aralık |
|---|---|---|---|---|
| Recall | 0,909 | 0,844 - 0,961 | 0,870 | 0,792 - 0,935 |
| Precision | 0,135 | 0,124 - 0,146 | 0,151 | 0,137 - 0,165 |
| F1 | 0,236 | 0,217 - 0,253 | 0,258 | 0,234 - 0,281 |
| PR-AUC | 0,208 | 0,163 - 0,275 | 0,237 | 0,187 - 0,326 |
| ROC-AUC | 0,742 | 0,684 - 0,792 | 0,766 | 0,714 - 0,815 |
| Yanlış alarm (804 sağlıklı) | 447 | 419 - 475 | 376 | 348 - 404 |

İki modelin aralıkları birbirini büyük ölçüde örter. En geniş belirsizlik recall ve PR-AUC'dedir (az sayıda inme vakası).

### RF - DT farkı (eşleştirilmiş bootstrap, aynı 2000 örneklem)

| Metrik | Fark (test) | %95 aralık | RF > DT olan örneklem oranı |
|---|---|---|---|
| PR-AUC | +0,029 | -0,008 ile +0,084 | 0,944 |
| ROC-AUC | +0,024 | -0,013 ile +0,062 | 0,896 |

Aralıklar sıfırı içerir: RF'nin üstünlüğü yön olarak tutarlı, ama bu test setiyle kanıtlanmış değil. DT bu karşılaştırma için RF notebook'unda final ayarıyla yeniden eğitilir.

### İç içe (nested) CV

Dış döngü 5 katlı katmanlı (seed 43); her dış katta iç döngü, ekibin 5 katlı CV'siyle küçük bir grid araması (PR-AUC), dengeleme seçeneği dahil. Dış-test katı arama sırasında hiç görülmez.

| | DT | RF |
|---|---|---|
| Grid | derinlik 3,4,5,6 x yaprak 40,80,120 x gini/entropy x {yok, class_weight, SMOTE} = 72 aday | derinlik 2,3,4,6 x yaprak 20,40,80 x sqrt x {yok, class_weight, SMOTE} = 36 aday |
| İç içe CV PR-AUC (dış 5 kat, ort. ± std) | **0,153 ± 0,021** | **0,210 ± 0,067** |
| İç içe olmayan en iyi CV PR-AUC (bölüm 3) | 0,170 ± 0,010 | 0,221 ± 0,033 |
| Fark (seçim yanlılığı) | 0,017 | 0,012 |
| Süre | 6 sn | 59 sn |

Dış kat başına seçilen ve dış-test PR-AUC (dengeleme, derinlik, yaprak, [DT: kriter]):

| Dış kat | DT | DT dış PR-AUC | RF | RF dış PR-AUC |
|---|---|---|---|---|
| 1 | yok, 5, 80, gini | 0,143 | class_weight, 6, 20 | 0,174 |
| 2 | yok, 6, 40, entropy | 0,142 | yok, 2, 40 | 0,211 |
| 3 | yok, 6, 80, entropy | 0,132 | yok, 6, 40 | 0,137 |
| 4 | class_weight, 3, 40, entropy | 0,185 | yok, 2, 40 | 0,317 |
| 5 | class_weight, 6, 120, entropy | 0,164 | yok, 2, 40 | 0,210 |

Okuma: seçim yanlılığı küçüktür (0,01-0,02), dış katlar farklı adaylar seçer (hiperparametre farkları gürültü düzeyinde, bölüm 3 ile uyumlu), SMOTE hiçbir dış katta seçilmedi. RF'nin dış kat std'si (0,067) büyüktür; tek bir bölmeden çıkan sayı bu kadar oynar. Gerçekçi beklenti: DT ~0,15, RF ~0,21 PR-AUC (rastgele düzey 0,087).

Not: RF gridinde `balanced_subsample` ve `max_features=0.5` süre için dışarıda bırakıldı; bu bir genelleme tahmini, yeni bir model arama değil.

## Final çalıştırma için kontrol

1. `01_data_preprocessing` önce çalışır, `data/train.csv` ve `data/test.csv` üretir (aynı seed → aynı bölme).
2. `07_model_dt` ve `07_model_rf` baştan sona çalışır; seçilen parametreler yukarıdakilerle aynı mı bakılır.
3. CV ve test sayıları yukarıdakilerle karşılaştırılır; küçük farklar (sürüm, işlemci) beklenir, seçim değişirse not edilir.
4. Sonra `09_model_comparison` çalışır.

## Önceki çalıştırmalarla karşılaştırma

Eski değerler ekibin önceki çalıştırmalarından, yeniler bu final çalıştırmadandır (Python 3.13 ve `requirements.txt` sürümleri). Aynı tablo `tables/dt_rf_old_vs_new.csv` dosyasındadır.

| Model | Çalıştırma | CV PR-AUC | Test PR-AUC | Test ROC-AUC | Test recall | Yanlış alarm | Seçilen ayar |
|---|---|---|---|---|---|---|---|
| Decision Tree | eski | 0,170 ± 0,010 | 0,208 | 0,742 | 0,909 | 447 | dengeleme yok, derinlik 4, yaprak 80, gini |
| Decision Tree | yeni | 0,170 ± 0,010 | 0,208 | 0,742 | 0,909 | 447 | dengeleme yok, derinlik 4, yaprak 80, gini |
| Random Forest | eski | 0,221 ± 0,033 | 0,237 | 0,766 | 0,870 | 376 | dengeleme yok, derinlik 3, yaprak 40, sqrt |
| Random Forest | yeni | 0,221 ± 0,033 | 0,237 | 0,766 | 0,870 | 376 | dengeleme yok, derinlik 3, yaprak 40, sqrt |

- **Decision Tree:** Aynı seçim ve aynı sayılar: seçim kuralı değişimi sonucu değiştirmedi (en yüksek skorlu aday zaten seçilen adaydı) ve ortam sürümleri fark yaratmadı. Derinlik ve yaprak ızgarada iç noktada kaldığı için genişletilmedi.
- **Random Forest:** Aynı seçim ve aynı sayılar. max_features alt uçta (sqrt) olduğu için 0,1 eklendi (0,209, daha düşük); derinlik ve yaprak iç noktada kaldı. Genişletme seçimi değiştirmedi.
