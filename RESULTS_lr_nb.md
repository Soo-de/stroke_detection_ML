# Logistic Regression ve Naive Bayes: sonuçlar ve final çalıştırma notu

Bu dosya ekip içi kayıt. Eğitilmiş modeller (`models/*.joblib`) repoya konmaz; final çalıştırmada tüm modeller tek bilgisayarda, aynı ortamda yeniden eğitilir. Burada o çalıştırmada kullanılacak en iyi parametreler, denenen bütün değerler ve bu bilgisayarda alınan sonuçlar var. Final çalıştırmanın sonuçları bunlarla karşılaştırılabilir.

- Notebook'lar: `notebooks/05_model_lr.ipynb`, `notebooks/05_model_nb.ipynb`
- Kayıt tarihi: 2026-11-30, branch `model-selection-consistency` (main `f7bac7c` üstünde). Bu branch'te iki notebook'ta değişenler: seçim kuralı tek bir kurala bağlandı (aşağıda), iki notebook'a iç içe (nested) CV eklendi, notebook başlıklarındaki kişi etiketleri kaldırıldı. Seçim kuralı değiştiği için iki modelin final ayarı da değişti; bu dosyadaki bütün sayılar yeni çalıştırmadan.
- Ortam: scikit-learn 1.9.1, imbalanced-learn 0.14.2, shap 0.54.1, numpy 2.5.4, pandas 3.1.1.

## Ortak ayarlar

| Ayar | Değer |
|---|---|
| Veri | `data/train.csv` / `data/test.csv` (01'in çıktısı, %80/%20 katmanlı, `RANDOM_STATE=42`) |
| CV | 5 katlı stratified, `shared_cv()` |
| Seçim metriği | CV PR-AUC (fold ortalaması) |
| Std | 5 katın standart sapması, ddof=1 (`cv_evaluate` ile aynı) |
| Eşik | CV OOF skorlarından, %80 recall'u en az yanlış alarmla sağlayan eşik |
| Rastgele tahmin seviyesi | PR-AUC ≈ 0,087 (eğitimdeki inme oranı) |

## Seçim kuralı (iki notebook'ta aynı)

Adaylar CV PR-AUC'ye göre sıralanır; en iyiye bir standart sapma kadar yakın adaylar arasından en basit / en az ezberleyen seçilir. Dengelemede eşitlikte en basit seçenek (dengeleme yok) seçilir.

"Bir standart sapma", en yüksek skorlu adayın 5 katlık PR-AUC std'sidir (ddof=1). "En basit" her modelde şöyle tanımlanır:

- **LR:** önce dengeleme (yok < `class_weight` < SMOTE), sonra en küçük `C` (en güçlü düzenlileştirme). Aynı `C`'de skoru yüksek olan ceza seçilir.
- **NB:** önce dengeleme (yok < SMOTE), sonra en küçük `var_smoothing`. `var_smoothing` parametre sayısını ya da kapasiteyi değiştirmez, yalnızca varyansa sabit ekler; bu yüzden basitlik, modele en az müdahale edilen (varsayılan) değerdir. Büyük değerler dengeleme yokken 0,5 eşiğinde recall'u 0'a indirir ve skorları sıkıştırır.

Kural arama ve iç içe CV'nin iç aramasında aynı koddur (`select_simplest`, `GridSearchCV(refit=...)`).

## Final çalıştırmada kullanılacak parametreler

```python
# Logistic Regression
LogisticRegression(solver="liblinear", penalty="l1", C=0.01,
                   max_iter=3000, random_state=RANDOM_STATE)
build_pipeline(model, balancing="none")

# Naive Bayes
GaussianNB(var_smoothing=1e-9)   # sklearn varsayılanı
build_pipeline(model, balancing="none")
```

Notebook'lar aramayı ve seçim kuralını kendisi uygular; final çalıştırmada notebook olduğu gibi çalıştırılırsa aynı parametreler çıkmalı. Çıkmazsa bu dosyadaki değerlerle karşılaştırılır.

## Logistic Regression

### Denenen değerler

| Parametre | Değerler |
|---|---|
| dengeleme | yok, class_weight="balanced", SMOTE |
| penalty | l1, l2 |
| C | 0.001, 0.01, 0.1, 1, 10 |
| solver | liblinear (sabit; l1 ve l2'yi destekler) |

3 × 2 × 5 = 30 aday. Süre bu bilgisayarda ~5 sn (iç içe CV ~22 sn, notebook tamamı ~35 sn).

### Seçim

En yüksek skor 0,2085 ± 0,029 (yok, l1, C=0,01); sınır 0,1795. 30 adayın 26'sı içeride (yok 8, class_weight 9, SMOTE 9). Dengeleme yok kolunda aday olduğu için dengeleme yapılmaz; bu kolda sınır içindeki en küçük C = 0,01 ve o C'de skoru yüksek olan ceza L1 (0,2085; L2 0,191). Seçilen aday aynı zamanda en yüksek skorlu adaydır. Sınırın dışında 4 aday: L1 + C=0,001 (üç dengelemede de 0,087, bütün katsayılar sıfır) ve yok + L2 + C=0,001 (0,173).

### Baseline ve ayarlı model (CV PR-AUC)

| Model | PR-AUC |
|---|---|
| Varsayılan (lbfgs, l2, C=1), dengeleme yok | 0,199 |
| Varsayılan + class_weight | 0,200 |
| Varsayılan + SMOTE | 0,185 |
| **Seçilen (yok, l1, C=0,01)** | **0,2085 ± 0,029** (ROC-AUC 0,719) |

Arama dengeleme yok ve class_weight'te skoru std'nin altında artırıyor (+0,010, +0,008). SMOTE'ta kazanç +0,022: SMOTE ancak güçlü düzenlileştirmeyle diğerlerinin düzeyine çıkıyor. Seçilen modelde 28 katsayının 25'i sıfır.

### Parametre başına etki

Dengeleme (her dengelemenin kendi en iyi ayarı; recall/F1 0,5 eşikte):

| dengeleme | en iyi ayar | CV PR-AUC | std | recall | F1 | train PR-AUC | train − CV |
|---|---|---|---|---|---|---|---|
| **yok** | **l1, C=0,01** | **0,2085** | 0,029 | 0,000 | 0,000 | 0,203 | −0,005 |
| smote | l2, C=0,001 | 0,2075 | 0,022 | 0,624 | 0,237 | 0,208 | 0,001 |
| class_weight (balanced) | l2, C=0,01 | 0,2073 | 0,025 | 0,644 | 0,245 | 0,214 | 0,006 |

C (yok, l1):

| C | CV PR-AUC | std | train PR-AUC | train − CV |
|---|---|---|---|---|
| 0,001 | 0,087 | 0,001 | 0,087 | 0,000 |
| **0,01** | **0,2085** | 0,029 | 0,203 | −0,005 |
| 0,1 | 0,208 | 0,029 | 0,212 | 0,004 |
| 1 | 0,201 | 0,023 | 0,227 | 0,026 |
| 10 | 0,198 | 0,023 | 0,230 | 0,031 |

C (yok, l2): 0,001: 0,173 · 0,01: 0,191 · 0,1: 0,205 · 1: 0,199 · 10: 0,198. C (SMOTE, l2): 0,001: 0,2075 · 0,01: 0,195 · 0,1: 0,190 · 1: 0,185 · 10: 0,184.

**Yorum:** Üç dengelemenin en iyisi arasındaki fark 0,001, std'nin çok altında. Train − CV farkı en fazla 0,032 (yok, l2, C=10); seçilen ayarda −0,005: ezber yok.

### İç içe (nested) CV

Dış döngü 5 katlı katmanlı (seed 43); her dış katta 30 adaylık arama, aynı seçim kuralıyla yalnızca dış-eğitimde tekrarlanır.

| Dış kat | Seçilen | Dış kat PR-AUC |
|---|---|---|
| 1 | yok, l2, C=0,001 | 0,156 |
| 2 | yok, l2, C=0,001 | 0,162 |
| 3 | yok, l1, C=0,01 | 0,139 |
| 4 | yok, l2, C=0,001 | 0,217 |
| 5 | yok, l2, C=0,001 | 0,198 |

İç içe CV PR-AUC **0,174 ± 0,032**; iç içe olmayan seçilen adayın CV skoru 0,208 (fark +0,034, yaklaşık bir std). Ortalama iç CV skoru 0,182. Dış katların hepsinde dengeleme yapılmadı. 4 katta seçilen L2 + C=0,001, tüm veride sınırın hemen altında kalıp elenen adaydı: seçim sınıra yakın adaylar arasında duyarlı.

### Test (bu bilgisayarda, eşik 0,119)

| Recall | Precision | F1 | ROC-AUC | PR-AUC | Yakalanan | Yanlış alarm |
|---|---|---|---|---|---|---|
| 0,701 | 0,158 | 0,258 | 0,750 | 0,232 | 54 / 77 | 287 / 804 |

Aynı eşikte CV (OOF): recall 0,801, precision 0,136, 1000 kişide 441 yanlış alarm; havuzlanmış OOF PR-AUC 0,193, ROC-AUC 0,717. CV'de %80 olan recall testte 0,70'e düşüyor: skorlar dar bir aralıkta toplandığı için eşik veri değişince kayıyor (CV'de eşik 0,10'da recall 0,961 ve 1000 kişide 773 yanlış alarm; 0,15'te recall 0,304). 77 vakalık testte şans payı büyük.

### Overfitting

| | Değer |
|---|---|
| Train − CV PR-AUC (final) | −0,005 (0,203 / 0,208) |
| Öğrenme eğrisi (eğitim boyutu 281 → 2816) | train 0,092 → 0,203, CV 0,087 → 0,209 |

Öğrenme eğrisi: 281-1295 örnekte CV 0,087 (L1 bütün katsayıları sıfırlıyor, model herkese aynı skoru veriyor); 1802'de 0,113; 2309'da 0,202; 2816'da 0,209. Bu ayar küçük veride çöküyor.

### Model neye dayanıyor?

| Sıra | Özellik | Katsayı | Odds ratio | SHAP (ort. \|değer\|) |
|---|---|---|---|---|
| 1 | AGE | 0,198 | 1,219 | 0,166 |
| 2 | mean_arterial_pressure | 0,147 | 1,159 | 0,109 |
| 3 | comorbidity_count | 0,004 | 1,004 | 0,004 |

Diğer 25 özelliğin katsayısı ve SHAP değeri 0. L1 cezası birbirine bağlı tansiyon sütunlarından yalnızca ortalama arter basıncını tutmuş; sıfır katsayı "ilgisiz" demek değil. LIME (en yüksek skor): #789, skor 0,253, gerçek inme (62 yaş kadın, 248/130, hipertansiyon öyküsü, tansiyon ilacı): yaş > 57 (+0,040), diyastolik > 90 (+0,017), sistolik > 144 (+0,016). Test setindeki en yüksek skor bile 0,253.

## Naive Bayes

### Denenen değerler

| Parametre | Değerler |
|---|---|
| dengeleme | yok, SMOTE (aramada); priors=[0.5, 0.5] (bölüm 3'te ayrıca) |
| var_smoothing | 1e-9 ile 1000 arası, logaritmik 13 değer |

2 × 13 = 26 aday. Süre ~2 sn (iç içe CV ~4 sn, notebook tamamı ~16 sn). `priors` aramaya alınmadı: PR-AUC ve ROC-AUC "yok" ile aynı (0,168 / 0,169), sıralamayı değiştirmiyor.

### Seçim

En yüksek skor 0,1967 ± 0,028 (yok, var_smoothing=10); sınır 0,1689. 26 adayın 26'sı içeride (en düşük aday, yok + 1e-9, 0,1691). Dengeleme yok kolunda aday olduğu için dengeleme yapılmaz, bu kolda en küçük var_smoothing seçilir: sonuç sklearn'ün varsayılan GaussianNB'si. Skor bu veride hiçbir seçeneği ayırt etmiyor.

### Baseline ve ayarlı model (CV PR-AUC)

| Model | PR-AUC |
|---|---|
| Varsayılan (var_smoothing=1e-9), dengeleme yok | 0,169 ± 0,016 |
| Varsayılan + priors=[0.5, 0.5] | 0,168 |
| Varsayılan + SMOTE | 0,188 |
| Aramanın en iyisi, dengeleme yok (var_smoothing=10) | 0,197 ± 0,028 |
| Aramanın en iyisi, SMOTE (var_smoothing=1000) | 0,196 ± 0,025 |
| **Seçilen (yok, var_smoothing=1e-9)** | **0,169 ± 0,016** (ROC-AUC 0,686 ± 0,023) |

### Parametre başına etki

var_smoothing (CV PR-AUC, std, train − CV):

| var_smoothing | yok: PR-AUC | yok: std | yok: recall (0,5) | SMOTE: PR-AUC | SMOTE: std | SMOTE: recall (0,5) |
|---|---|---|---|---|---|---|
| 1e-9 … 1e-4 | 0,169 | 0,016 | 0,405 | 0,1875 | 0,0195 | 0,644 |
| 0,001 | 0,170 | 0,016 | 0,408 | 0,1876 | 0,021 | 0,624 |
| 0,01 | 0,174 | 0,018 | 0,412 | 0,185 | 0,020 | 0,585 |
| 0,1 | 0,182 | 0,021 | 0,359 | 0,190 | 0,021 | 0,579 |
| 1 | 0,186 | 0,023 | 0,180 | 0,193 | 0,024 | 0,562 |
| 10 | 0,197 | 0,028 | 0,000 | 0,195 | 0,025 | 0,575 |
| 100 | 0,195 | 0,025 | 0,000 | 0,196 | 0,025 | 0,575 |
| 1000 | 0,195 | 0,025 | 0,000 | 0,196 | 0,025 | 0,575 |

Bütün adaylarda train − CV −0,005 ile +0,001 arası: NB ezberleyemez. Dengeleme yokken var_smoothing ≥ 10'da skorlar inme oranına sıkışıyor, 0,5 eşiğinde recall 0.

### Feature engineering etkisi

| | CV PR-AUC | ROC-AUC |
|---|---|---|
| FE açık (final) | 0,169 | 0,686 |
| FE kapalı | 0,169 | 0,706 |

Tansiyon sütunları arası korelasyon 0,94-0,95; bağımsızlık varsayımı bozuk. Türetilen sütunlar PR-AUC'yi değiştirmiyor, ROC-AUC'yi 0,020 düşürüyor.

### İç içe (nested) CV

| Dış kat | Seçilen | Dış kat PR-AUC |
|---|---|---|
| 1 | yok, 1e-9 | 0,158 |
| 2 | yok, 1e-9 | 0,167 |
| 3 | yok, 1e-9 | 0,131 |
| 4 | yok, 1e-9 | 0,240 |
| 5 | yok, 1e-9 | 0,171 |

İç içe CV PR-AUC **0,174 ± 0,040**; iç içe olmayan seçilen adayın CV skoru 0,169 (fark −0,004). Her katta aynı model seçildiği için seçim yanlılığı yok. Ortalama iç CV skoru 0,173.

### Test (bu bilgisayarda, eşik 0,0004)

| Recall | Precision | F1 | ROC-AUC | PR-AUC | Yakalanan | Yanlış alarm |
|---|---|---|---|---|---|---|
| 0,870 | 0,136 | 0,236 | 0,769 | 0,245 | 67 / 77 | 425 / 804 |

Aynı eşikte CV (OOF): recall 0,801, precision 0,123, 1000 kişide 496 yanlış alarm; havuzlanmış OOF PR-AUC 0,163, ROC-AUC 0,684. Eşik 3 basamağa yuvarlanınca 0,000 görünür. Olasılıklar kalibre değil: CV skorlarında inmesizlerin %70'i < 0,05 ve %11'i > 0,95; inme geçirenlerin %43'ü < 0,05 ve %30'u > 0,95. Bu yüzden %80 recall'a ancak eşiği sıfıra çekerek ulaşılıyor ve testte sağlıklı kişilerin %53'üne alarm veriliyor.

### Overfitting

| | Değer |
|---|---|
| Train − CV PR-AUC (final) | 0,001 (0,170 / 0,169) |
| Öğrenme eğrisi (eğitim boyutu 281 → 2816) | train 0,241 → 0,170, CV 0,165 → 0,169 |

### Model neye dayanıyor?

| Sıra | Özellik | SHAP (ort. \|değer\|, olasılık) | Sınıf ortalaması farkı (std) |
|---|---|---|---|
| 1 | SYSBP | 0,036 | 0,656 |
| 2 | mean_arterial_pressure | 0,032 | 0,647 |
| 3 | pulse_pressure | 0,029 | 0,527 |
| 4 | PREVHYP | 0,026 | 0,273 |
| 5 | BPMEDS | 0,026 | - |
| 6 | DIABP | 0,025 | 0,569 |
| 9 | AGE | 0,018 | 0,679 |

Dört tansiyon sütununun dördü SHAP'ta ilk altıda (bilgiyi birkaç kez sayma); yaş SHAP'ta 9. sırada, oysa sınıf ortalaması farkında birinci. LIME (en yüksek skor): #438, skor 1,000, **inme yok** (63 yaş kadın, 221/118, tansiyon ilacı, koroner hastalık, anjina, hipertansiyon öyküsü): aşırı güvenin örneği. SHAP'ta nadir 0/1 özellikler (tansiyon ilacı, kalp krizi, diyabet) ve çok yüksek glukoz tek başına ≈ +0,3 ile +0,7 katkı veriyor.

## Tek hasta açıklaması (LR bölüm 9.1, NB bölüm 11.1)

Çalışma eşiğinde, her grupta skoru grup medyanına en yakın hasta (indeks = `X_test` satır konumu). Model ayrıştırması kesin (LR: sabit + Σ katsayı × değer; NB: log önsel oranı + Σ log P(x|inme) − log P(x|yok)), kontrol: katkıların toplamı modelin skorunu veriyor (iki modelde de `True`).

| | Yakalanan inme | Kaçırılan inme | Yanlış alarm |
|---|---|---|---|
| LR, eşik 0,119 | #352, skor 0,156: 64 yaş kadın, hipertansiyon öyküsü, 145/85. Yaş +0,323 (log-odds), ortalama arter basıncı +0,053 | #428, skor 0,105: 47 yaş kadın, günde 20 sigara, 128/85, öykü yok. Yaş −0,064. Kaçırılan 23 hastanın skoru 0,089-0,118 | #590, skor 0,138: 66 yaş erkek, koroner hastalık + kalp krizi, 128/65. Yaş +0,369; kalp hastalığı öyküsü kullanılmıyor |
| NB, eşik 0,0004 | #367, skor 0,843: 62 yaş erkek, hipertansiyon öyküsü, 156/91, obez. Obez +1,155, yaş +0,806, öykü +0,712 (log-odds) | #286, skor 0,0001: 59 yaş erkek, 114/67, öykü yok. Normal tansiyon aşaması −2,571. Kaçırılan 10 hastanın skoru ≈ 0,000 | #37, skor 0,048: 51 yaş kadın, tedavisiz hipertansiyon, 146/77. Skor eşikten çok yüksek (eşik 0,0004) |

LR'de LIME aynı yönü gösteriyor, ama katsayısı sıfır olan özelliklere küçük ağırlıklar veriyor (yaklaşık gürültü). NB'de LIME en büyük ağırlıkları "ilaç / diyabet / kalp krizi yok" koşullarına veriyor ve BMI'ı hiç göstermiyor; ayrıştırma ile sıralaması farklı, hasta düzeyinde ayrıştırma esas alınmalı.

## Özellik çıkarma (LR bölüm 9.2, NB bölüm 11.2)

DT/RF ile aynı tasarım; tek fark: çıkarma adımı `encode`'dan hemen sonra, olası bir SMOTE adımından önce. Eşik her satırda %80 recall kuralıyla OOF'tan yeniden seçilir.

Logistic Regression:

| Çıkarılan | CV PR-AUC | ROC-AUC | Eşik | Precision (OOF) | 1000 kişide yanlış alarm |
|---|---|---|---|---|---|
| Hiçbiri (final) | 0,208 ± 0,029 | 0,719 | 0,119 | 0,136 | 441 |
| AGE | 0,188 ± 0,029 | 0,662 | 0,115 | 0,113 | 546 |
| AGE + comorbidity_count (bileşenler kalır) | 0,190 ± 0,032 | 0,661 | 0,116 | 0,116 | 530 |
| AGE + eşlik eden hastalık (4 sütun) | 0,190 ± 0,032 | 0,661 | 0,116 | 0,116 | 530 |
| Tansiyon kümesi (8 sütun) | 0,175 ± 0,016 | 0,710 | 0,119 | 0,136 | 445 |
| AGE + tansiyon kümesi | 0,131 ± 0,012 | 0,645 | 0,114 | 0,097 | 666 |

Recall (OOF) 0,801 (son satırda 0,827; tansiyon kümesi satırında 0,804).

Naive Bayes:

| Çıkarılan | CV PR-AUC | ROC-AUC | Eşik | Precision (OOF) | 1000 kişide yanlış alarm |
|---|---|---|---|---|---|
| Hiçbiri (final) | 0,169 ± 0,016 | 0,686 | 0,000 | 0,123 | 496 |
| AGE | 0,164 ± 0,014 | 0,669 | 0,000 | 0,109 | 569 |
| AGE + comorbidity_count (bileşenler kalır) | 0,163 ± 0,015 | 0,668 | 0,001 | 0,109 | 571 |
| AGE + eşlik eden hastalık (4 sütun) | 0,169 ± 0,013 | 0,662 | 0,002 | 0,109 | 568 |
| Tansiyon kümesi (8 sütun) | 0,158 ± 0,016 | 0,688 | 0,004 | 0,128 | 475 |
| AGE + tansiyon kümesi | 0,147 ± 0,014 | 0,650 | 0,004 | 0,113 | 546 |

Recall (OOF) her satırda 0,801.

**Yorum:** LR'de yaş tek başına çıkarılınca düşüş bir std'den küçük, yaş + tansiyon birlikte çıkarılınca belirgin (≈ üç std): iki grup birbirinin yedeği. NB'de bütün farklar std düzeyinde; tansiyon kümesi çıkarılınca PR-AUC düşüyor ama yanlış alarm azalıyor (496 → 475), tansiyonu birçok sütundan birçok kez saymanın yarattığı aşırı güven kalkıyor olabilir.

## LR ve NB karşılaştırması

| | LR | NB |
|---|---|---|
| Final ayar | yok, l1, C=0,01 | yok, var_smoothing=1e-9 |
| CV PR-AUC | 0,208 ± 0,029 | 0,169 ± 0,016 |
| CV ROC-AUC | 0,719 ± 0,021 | 0,686 ± 0,023 |
| İç içe CV PR-AUC | 0,174 ± 0,032 | 0,174 ± 0,040 |
| Test PR-AUC / ROC-AUC | 0,232 / 0,750 | 0,245 / 0,769 |
| Test yakalanan / yanlış alarm | 54/77, 287 | 67/77, 425 |
| Çalışma eşiği | 0,119 | 0,0004 |
| Train − CV | −0,005 | 0,001 |
| Kat başına eğitim süresi | 0,01 sn | < 0,01 sn |

İç içe CV'de iki model eşit. NB'nin testte daha yüksek recall'u, eşiği 0,0004'e çekip sağlıklı kişilerin %53'üne (LR'de %36) alarm vermesinden geliyor; NB kararlı bir çalışma noktası sunmuyor.
