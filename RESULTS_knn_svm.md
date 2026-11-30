# KNN ve SVM: sonuçlar ve final çalıştırma notu

Bu dosya ekip içi kayıt; `notebooks/06_model_knn.ipynb` ve `notebooks/06_model_svm.ipynb` tarafından yazılır. Her notebook yalnız kendi bölümünü (işaretlerin arası) günceller. Düzen `RESULTS_dt_rf.md` ile aynıdır.

## Ortak ayarlar

| Ayar | Değer |
|---|---|
| Veri | `data/train.csv` / `data/test.csv` (01'in çıktısı, %80/%20 katmanlı, `RANDOM_STATE=42`) |
| CV | 5 katlı stratified, `shared_cv()` |
| Seçim | CV PR-AUC (kat ortalaması); en iyinin bir std'si içinden eğitim − CV farkı en küçük aday |
| Std | 5 katın standart sapması, ddof=1 (`cv_evaluate` ile aynı) |
| Eşik | CV OOF skorlarından, %80 recall'u en az yanlış alarmla sağlayan eşik |
| Rastgele tahmin seviyesi | PR-AUC ≈ 0,087 (eğitimdeki inme oranı) |

<!-- knn:start -->
## KNN

- Notebook: `notebooks/06_model_knn.ipynb` · kayıt: 2026-11-30 17:23
- Veri: eğitim 3521 kişi (306 inme), test 881 kişi (77 inme)
- Denenen her adayın tam sonucu: `figures/knn_grid_results.csv` (80 aday)

### Final çalıştırmada kullanılacak ayarlar

```python
model = KNeighborsClassifier(n_neighbors=301, weights='uniform', p=2)
build_pipeline(model, balancing='none')
```

**Seçim kuralı:** En yüksek CV PR-AUC 0,195 ± 0,026 (eğitim − CV 0,805). Bunun bir std'si içindeki 36 / 80 aday arasından eğitim − CV farkı en küçük olan seçildi: 0,188 ± 0,022, eğitim − CV 0,007.

### Denenen değerler

| Parametre | Değerler |
|---|---|
| dengeleme | yok, smote |
| n_neighbors | 5, 11, 21, 31, 51, 75, 101, 151, 201, 301 |
| weights | uniform, distance |
| p | 1, 2 |

Kenar kontrolü (en yüksek skorlu aday): `n_neighbors` iç noktada

### Baseline ve seçilen model (CV PR-AUC, ortalama ± std)

| Model | PR-AUC | ROC-AUC | Eğitim PR-AUC | Eğitim − CV |
|---|---|---|---|---|
| Dummy (inme oranı) | 0,087 ± 0,001 | 0,500 | 0,087 | 0,000 |
| Varsayılan KNN (k=5), dengeleme yok | 0,118 ± 0,011 | 0,588 | 0,381 | 0,263 |
| Varsayılan KNN (k=5) + SMOTE | 0,116 ± 0,013 | 0,611 | 0,971 | 0,854 |
| **Seçilen (yok, n_neighbors=301, weights=uniform, p=2)** | 0,188 ± 0,022 | 0,704 | 0,195 | 0,007 |

Varsayılana göre kazanç 0,070 PR-AUC; rastgele tahminin 2,2 katı.

### Parametre başına etki (diğerleri seçilen değerde sabit; recall 0,5 eşikte)

dengeleme:

| dengeleme | CV PR-AUC | recall | ROC-AUC | eğitim − CV |
|---|---|---|---|---|
| **yok** | 0,188 ± 0,022 | 0,000 | 0,704 | 0,007 |
| smote | 0,183 ± 0,029 | 0,788 | 0,699 | 0,023 |

n_neighbors:

| n_neighbors | CV PR-AUC | recall | ROC-AUC | eğitim − CV |
|---|---|---|---|---|
| 5 | 0,118 ± 0,011 | 0,029 | 0,588 | 0,263 |
| 11 | 0,139 ± 0,017 | 0,007 | 0,631 | 0,167 |
| 21 | 0,164 ± 0,026 | 0,000 | 0,679 | 0,096 |
| 31 | 0,174 ± 0,045 | 0,000 | 0,685 | 0,070 |
| 51 | 0,171 ± 0,036 | 0,000 | 0,684 | 0,048 |
| 75 | 0,183 ± 0,031 | 0,000 | 0,698 | 0,031 |
| 101 | 0,185 ± 0,034 | 0,000 | 0,702 | 0,027 |
| 151 | 0,189 ± 0,027 | 0,000 | 0,702 | 0,011 |
| 201 | 0,191 ± 0,024 | 0,000 | 0,706 | 0,008 |
| **301** | 0,188 ± 0,022 | 0,000 | 0,704 | 0,007 |

weights:

| weights | CV PR-AUC | recall | ROC-AUC | eğitim − CV |
|---|---|---|---|---|
| **uniform** | 0,188 ± 0,022 | 0,000 | 0,704 | 0,007 |
| distance | 0,194 ± 0,028 | 0,000 | 0,706 | 0,806 |

p:

| p | CV PR-AUC | recall | ROC-AUC | eğitim − CV |
|---|---|---|---|---|
| 1 | 0,188 ± 0,021 | 0,000 | 0,701 | 0,010 |
| **2** | 0,188 ± 0,022 | 0,000 | 0,704 | 0,007 |

### Feature engineering ve PCA

| Seçenek | CV PR-AUC | ROC-AUC | Eğitim − CV |
|---|---|---|---|
| Türetilmiş özellikler açık (ortak pipeline) | 0,188 ± 0,022 | 0,704 | 0,007 |
| Türetilmiş özellikler kapalı (17 ham özellik) | 0,190 ± 0,022 | 0,709 | 0,015 |
| PCA (%95 varyans: 28 sütun -> 12 bileşen) | 0,183 ± 0,019 | 0,705 | 0,010 |

### Final model: CV (eşik 0,5)

| Metrik | CV (ort. ± std) | Eğitim | Eğitim − CV |
|---|---|---|---|
| pr_auc | 0,188 ± 0,022 | 0,195 | 0,007 |
| roc_auc | 0,704 ± 0,023 | 0,721 | 0,017 |
| recall | 0,000 ± 0,000 | 0,000 | 0,000 |
| precision | 0,000 ± 0,000 | 0,000 | 0,000 |
| f1 | 0,000 ± 0,000 | 0,000 | 0,000 |
| specificity | 1,000 ± 0,000 | 1,000 | 0,000 |
| accuracy | 0,913 ± 0,001 | 0,913 | -0,000 |

Birleşik OOF PR-AUC: 0,177.

### Eşik ve test (eşik 0,066)

CV OOF, bu eşikte: recall 0,804, precision 0,134, 1000 kişide 453 yanlış alarm.

| Metrik | Test | %95 aralık (bootstrap) |
|---|---|---|
| recall | 0,831 | 0,740 - 0,909 |
| precision | 0,144 | 0,128 - 0,159 |
| f1 | 0,245 | 0,218 - 0,271 |
| pr_auc | 0,233 | 0,184 - 0,313 |
| roc_auc | 0,760 | 0,704 - 0,810 |
| yanlış alarm | 381 | 354 - 410 |

Test: 64 / 77 inme yakalandı, 13 kaçırıldı.

### İç içe (nested) CV

İç içe CV PR-AUC 0,198 ± 0,062; seçilen modelin iç içe olmayan CV skoru 0,188.

| Dış kat | dengeleme | n_neighbors | p | weights | iç CV PR-AUC | dış kat PR-AUC |
|---|---|---|---|---|---|---|
| 1 | yok | 301 | 1 | uniform | 0,219 | 0,157 |
| 2 | yok | 301 | 1 | uniform | 0,189 | 0,176 |
| 3 | yok | 301 | 1 | uniform | 0,229 | 0,137 |
| 4 | yok | 201 | 1 | uniform | 0,176 | 0,293 |
| 5 | yok | 301 | 2 | uniform | 0,202 | 0,227 |

### SHAP (en önemli 10 özellik, önem payı)

| Özellik | Pay |
|---|---|
| AGE | %24,8 |
| comorbidity_count | %15,4 |
| SYSBP | %8,5 |
| mean_arterial_pressure | %8,1 |
| HEARTRTE | %7,0 |
| DIABP | %6,3 |
| educ | %5,2 |
| pulse_pressure | %5,2 |
| CIGPDAY | %4,2 |
| BMI | %3,8 |

Tansiyon grubunun toplam payı %32,2, AGE %24,8.

### Tek hasta açıklaması (çalışma eşiğinde, tipik vaka)

- **Yakalanan (hasta #79, skor 0,136):** inme yönüne iten: SYSBP > 144.00; AGE > 57.00; 0.00 < PREVHYP <= 1.00 · uzaklaştıran: PREVCHD <= 0.00; HEARTRTE > 83.00; PREVMI <= 0.00
- **Kaçırılan (hasta #229, skor 0,050):** inme yönüne iten: 49.00 < AGE <= 57.00; 68.00 < HEARTRTE <= 75.00 · uzaklaştıran: PREVHYP <= 0.00; 117.50 < SYSBP <= 129.00; PREVCHD <= 0.00

### Özellik çıkarma (final ayarlarla, aynı CV)

| Çıkarılan | Kalan sütun | CV PR-AUC | Fark | ROC-AUC | 1000 kişide yanlış alarm |
|---|---|---|---|---|---|
| Hiçbiri (final model) | 28 | 0,188 ± 0,022 | 0,000 | 0,704 | 453 |
| AGE | 27 | 0,173 ± 0,016 | -0,016 | 0,665 | 590 |
| Tansiyon kümesi | 20 | 0,181 ± 0,036 | -0,007 | 0,715 | 473 |
| Eşlik eden hastalık (count + 3 bileşeni) | 24 | 0,187 ± 0,014 | -0,002 | 0,697 | 490 |
| AGE + tansiyon kümesi | 19 | 0,147 ± 0,020 | -0,041 | 0,656 | 562 |
| SHAP ilk 5 (AGE, comorbidity_count, SYSBP, mean_arterial_pressure, HEARTRTE) | 23 | 0,177 ± 0,034 | -0,012 | 0,656 | 600 |
| Rastgele 5 (bmi_category_underweight, bp_stage_normal, bmi_category_obese, DIABP, PREVHYP) | 23 | 0,181 ± 0,021 | -0,007 | 0,707 | 485 |
<!-- knn:end -->

<!-- svm:start -->
<!-- svm:end -->
