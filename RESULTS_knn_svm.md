# KNN ve SVM: sonuçlar ve final çalıştırma notu

Bu dosya ekip içi kayıt; `notebooks/06_model_knn.ipynb` ve `notebooks/06_model_svm.ipynb` tarafından yazılır. Her notebook yalnız kendi bölümünü (işaretlerin arası) günceller. Düzen `RESULTS_dt_rf.md` ile aynıdır.

## Ortak ayarlar

| Ayar | Değer |
|---|---|
| Veri | `data/train.csv` / `data/test.csv` (01'in çıktısı, %80/%20 katmanlı, `RANDOM_STATE=42`) |
| CV | 5 katlı stratified, `shared_cv()` |
| Seçim | CV PR-AUC ortalaması en yüksek aday (8 modelde aynı); dengeleme aramanın parçası, ezberleme ayrıca raporlanır |
| Ortam | Python 3.13, `requirements.txt` sürümleri; tüm sayılar tek makinede, aynı çalıştırmada üretildi |
| Std | 5 katın standart sapması, ddof=1 (`cv_evaluate` ile aynı) |
| Eşik | CV OOF skorlarından, %80 recall'u en az yanlış alarmla sağlayan eşik |
| Rastgele tahmin seviyesi | PR-AUC ≈ 0,087 (eğitimdeki inme oranı) |

<!-- knn:start -->
## KNN

- Notebook: `notebooks/06_model_knn.ipynb` · kayıt: 2026-11-30 18:35
- Veri: eğitim 3521 kişi (306 inme), test 881 kişi (77 inme)
- Denenen her adayın tam sonucu: `tables/knn_grid_results.csv` (80 aday)

### Final çalıştırmada kullanılacak ayarlar

```python
model = KNeighborsClassifier(n_neighbors=201, weights='distance', p=2)
build_pipeline(model, balancing='none')
```

**Seçim kuralı (8 modelde aynı): CV PR-AUC ortalaması en yüksek aday seçilir; dengeleme seçenekleri aramanın parçasıdır. Ezberleme seçim ölçütü değildir, ayrıca raporlanır.**

Seçilen aday: 0,195 ± 0,026 CV PR-AUC, eğitim − CV 0,805 (ezberleme ayrıca raporlanır). Eski kuralla (en iyinin bir std'si içinde eğitim − CV farkı en küçük olan) karşılaştırma:

| Kural | Aday | CV PR-AUC | Eğitim − CV | Recall (0,5 eşik) |
|---|---|---|---|---|
| yeni: en yüksek CV PR-AUC | dengeleme=yok, n_neighbors=201, weights=distance, p=2 | 0,195 ± 0,026 | 0,805 | 0,000 |
| eski: en iyinin 1 std'si içinde en küçük eğitim - CV farkı | dengeleme=yok, n_neighbors=301, weights=uniform, p=2 | 0,188 ± 0,022 | 0,007 | 0,000 |

### Denenen değerler

| Parametre | Değerler |
|---|---|
| dengeleme | yok, smote |
| n_neighbors | 5, 11, 21, 31, 51, 75, 101, 151, 201, 301 |
| weights | uniform, distance |
| p | 1, 2 |

Kenar kontrolü ve genişletme:

| Parametre | İlk ızgara | İlk ızgarada en iyi | Genişletildi | Son ızgara | Son tabloda en iyi |
|---|---|---|---|---|---|
| n_neighbors | 5, 11, 21, 31, 51, 75, 101, 151, 201, 301 | 201 (iç noktada) | hayır | 5, 11, 21, 31, 51, 75, 101, 151, 201, 301 | 201 (iç noktada) |

### Baseline ve seçilen model (CV PR-AUC, ortalama ± std)

| Model | PR-AUC | ROC-AUC | Eğitim PR-AUC | Eğitim − CV |
|---|---|---|---|---|
| Dummy (inme oranı) | 0,087 ± 0,001 | 0,500 | 0,087 | 0,000 |
| Varsayılan KNN (k=5), dengeleme yok | 0,118 ± 0,011 | 0,588 | 0,381 | 0,263 |
| Varsayılan KNN (k=5) + SMOTE | 0,116 ± 0,013 | 0,611 | 0,971 | 0,854 |
| **Seçilen (yok, n_neighbors=201, weights=distance, p=2)** | 0,195 ± 0,026 | 0,708 | 1,000 | 0,805 |

Varsayılana göre kazanç 0,077 PR-AUC; rastgele tahminin 2,2 katı.

### Parametre başına etki (diğerleri seçilen değerde sabit; recall 0,5 eşikte)

dengeleme:

| dengeleme | CV PR-AUC | recall | ROC-AUC | eğitim − CV |
|---|---|---|---|---|
| **yok** | 0,195 ± 0,026 | 0,000 | 0,708 | 0,805 |
| smote | 0,179 ± 0,032 | 0,774 | 0,695 | 0,821 |

n_neighbors:

| n_neighbors | CV PR-AUC | recall | ROC-AUC | eğitim − CV |
|---|---|---|---|---|
| 5 | 0,123 ± 0,012 | 0,029 | 0,588 | 0,877 |
| 11 | 0,148 ± 0,021 | 0,013 | 0,633 | 0,852 |
| 21 | 0,174 ± 0,030 | 0,000 | 0,680 | 0,826 |
| 31 | 0,184 ± 0,045 | 0,000 | 0,685 | 0,816 |
| 51 | 0,181 ± 0,040 | 0,000 | 0,686 | 0,819 |
| 75 | 0,190 ± 0,035 | 0,000 | 0,700 | 0,810 |
| 101 | 0,188 ± 0,033 | 0,000 | 0,703 | 0,812 |
| 151 | 0,195 ± 0,028 | 0,000 | 0,704 | 0,805 |
| **201** | 0,195 ± 0,026 | 0,000 | 0,708 | 0,805 |
| 301 | 0,194 ± 0,028 | 0,000 | 0,706 | 0,806 |

weights:

| weights | CV PR-AUC | recall | ROC-AUC | eğitim − CV |
|---|---|---|---|---|
| uniform | 0,191 ± 0,024 | 0,000 | 0,706 | 0,008 |
| **distance** | 0,195 ± 0,026 | 0,000 | 0,708 | 0,805 |

p:

| p | CV PR-AUC | recall | ROC-AUC | eğitim − CV |
|---|---|---|---|---|
| 1 | 0,191 ± 0,026 | 0,000 | 0,700 | 0,809 |
| **2** | 0,195 ± 0,026 | 0,000 | 0,708 | 0,805 |

### Feature engineering ve PCA

| Seçenek | CV PR-AUC | ROC-AUC | Eğitim − CV |
|---|---|---|---|
| Türetilmiş özellikler açık (ortak pipeline) | 0,195 ± 0,026 | 0,708 | 0,805 |
| Türetilmiş özellikler kapalı (17 ham özellik) | 0,192 ± 0,034 | 0,711 | 0,808 |
| PCA (%95 varyans: 28 sütun -> 12 bileşen) | 0,191 ± 0,025 | 0,708 | 0,809 |

### Final model: CV (eşik 0,5)

| Metrik | CV (ort. ± std) | Eğitim | Eğitim − CV |
|---|---|---|---|
| pr_auc | 0,195 ± 0,026 | 1,000 | 0,805 |
| roc_auc | 0,708 ± 0,023 | 1,000 | 0,292 |
| recall | 0,000 ± 0,000 | 1,000 | 1,000 |
| precision | 0,000 ± 0,000 | 1,000 | 1,000 |
| f1 | 0,000 ± 0,000 | 1,000 | 1,000 |
| specificity | 1,000 ± 0,000 | 1,000 | 0,000 |
| accuracy | 0,913 ± 0,001 | 1,000 | 0,087 |

Birleşik OOF PR-AUC: 0,181.

### Eşik ve test (eşik 0,065)

CV OOF, bu eşikte: recall 0,801, precision 0,133, 1000 kişide 453 yanlış alarm.

| Metrik | Test | %95 aralık (bootstrap) |
|---|---|---|
| recall | 0,818 | 0,727 - 0,896 |
| precision | 0,144 | 0,129 - 0,160 |
| f1 | 0,245 | 0,220 - 0,270 |
| pr_auc | 0,225 | 0,180 - 0,302 |
| roc_auc | 0,766 | 0,715 - 0,814 |
| yanlış alarm | 374 | 347 - 402 |

Test: 63 / 77 inme yakalandı, 14 kaçırıldı.

### İç içe (nested) CV

İç içe CV PR-AUC 0,198 ± 0,062; seçilen modelin iç içe olmayan CV skoru 0,195.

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
| AGE | %25,3 |
| comorbidity_count | %14,3 |
| HEARTRTE | %7,8 |
| SYSBP | %7,4 |
| mean_arterial_pressure | %6,9 |
| CIGPDAY | %5,8 |
| educ | %5,6 |
| DIABP | %5,5 |
| pulse_pressure | %4,8 |
| BMI | %4,0 |

Tansiyon grubunun toplam payı %28,3, AGE %25,3.

### Tek hasta açıklaması (çalışma eşiğinde, tipik vaka)

- **Yakalanan (hasta #734, skor 0,137):** inme yönüne iten: AGE > 57.00; 0.00 < PREVHYP <= 1.00; PREVCHD > 0.00 · uzaklaştıran: SYSBP <= 117.50; DIABETES <= 0.00
- **Kaçırılan (hasta #542, skor 0,058):** inme yönüne iten: 68.00 < HEARTRTE <= 75.00; 25.41 < BMI <= 27.99; 0.00 < CIGPDAY <= 20.00 · uzaklaştıran: AGE <= 42.00; PREVHYP <= 0.00; 117.50 < SYSBP <= 129.00

### Özellik çıkarma (final ayarlarla, aynı CV)

| Çıkarılan | Kalan sütun | CV PR-AUC | Fark | ROC-AUC | 1000 kişide yanlış alarm |
|---|---|---|---|---|---|
| Hiçbiri (final model) | 28 | 0,195 ± 0,026 | 0,000 | 0,708 | 453 |
| AGE | 27 | 0,176 ± 0,023 | -0,019 | 0,663 | 587 |
| Tansiyon kümesi | 20 | 0,176 ± 0,025 | -0,019 | 0,712 | 461 |
| Eşlik eden hastalık (count + 3 bileşeni) | 24 | 0,189 ± 0,025 | -0,006 | 0,698 | 510 |
| AGE + tansiyon kümesi | 19 | 0,149 ± 0,020 | -0,046 | 0,654 | 546 |
| SHAP ilk 5 (AGE, comorbidity_count, HEARTRTE, SYSBP, mean_arterial_pressure) | 23 | 0,178 ± 0,035 | -0,017 | 0,651 | 568 |
| Rastgele 5 (bmi_category_underweight, bp_stage_normal, bmi_category_obese, DIABP, PREVHYP) | 23 | 0,192 ± 0,031 | -0,003 | 0,707 | 453 |
<!-- knn:end -->

<!-- svm:start -->
## SVM

- Notebook: `notebooks/06_model_svm.ipynb` · kayıt: 2026-11-30 18:38
- Veri: eğitim 3521 kişi (306 inme), test 881 kişi (77 inme)
- Denenen her adayın tam sonucu: `tables/svm_grid_results.csv` (54 aday)

### Final çalıştırmada kullanılacak ayarlar

```python
model = SVC(kernel='linear', C=0.1, random_state=RANDOM_STATE)
build_pipeline(model, balancing='class_weight')
```

**Seçim kuralı (8 modelde aynı): CV PR-AUC ortalaması en yüksek aday seçilir; dengeleme seçenekleri aramanın parçasıdır. Ezberleme seçim ölçütü değildir, ayrıca raporlanır.**

Seçilen aday: 0,206 ± 0,021 CV PR-AUC, eğitim − CV -0,004 (ezberleme ayrıca raporlanır). Eski kuralla (en iyinin bir std'si içinde eğitim − CV farkı en küçük olan) karşılaştırma:

| Kural | Aday | CV PR-AUC | Eğitim − CV | Recall (0,5 eşik) |
|---|---|---|---|---|
| yeni: en yüksek CV PR-AUC | dengeleme=class_weight (balanced), kernel=linear, C=0.1, gamma=- | 0,206 ± 0,021 | -0,004 | 0,650 |
| eski: en iyinin 1 std'si içinde en küçük eğitim - CV farkı | dengeleme=class_weight (balanced), kernel=rbf, C=0.1, gamma=0.001 | 0,199 ± 0,026 | -0,004 | 0,516 |

### Denenen değerler

| Parametre | Değerler |
|---|---|
| dengeleme | yok, smote, class_weight (balanced) |
| kernel | linear, rbf |
| C | 0.01, 0.1, 1.0, 10.0, 100.0 |
| gamma | 0.0001, 0.001, 0.01, scale |

Kenar kontrolü ve genişletme:

| Parametre | İlk ızgara | İlk ızgarada en iyi | Genişletildi | Son ızgara | Son tabloda en iyi |
|---|---|---|---|---|---|
| linear.C | 0.01, 0.1, 1.0 | 0.1 (iç noktada) | hayır | 0.01, 0.1, 1.0 | 0.1 (iç noktada) |
| rbf.C | 0.1, 1.0, 10.0 | 10.0 (kenarda (üst uç)) | evet | 0.1, 1.0, 10.0, 100.0 | 10.0 (iç noktada) |
| rbf.gamma | 0.001, 0.01, scale | 0.001 (kenarda (alt uç)) | evet | 0.0001, 0.001, 0.01, scale | 0.001 (iç noktada) |

### Baseline ve seçilen model (CV PR-AUC, ortalama ± std)

| Model | PR-AUC | ROC-AUC | Eğitim PR-AUC | Eğitim − CV |
|---|---|---|---|---|
| Dummy (inme oranı) | 0,087 ± 0,001 | 0,500 | 0,087 | 0,000 |
| Varsayılan SVM (rbf, C=1), dengeleme yok | 0,148 ± 0,023 | 0,605 | 0,842 | 0,693 |
| Varsayılan SVM (rbf, C=1) + SMOTE | 0,153 ± 0,032 | 0,642 | 0,421 | 0,269 |
| Varsayılan SVM (rbf, C=1) + class_weight | 0,165 ± 0,035 | 0,670 | 0,427 | 0,262 |
| **Seçilen (class_weight (balanced), kernel=linear, C=0.1)** | 0,206 ± 0,021 | 0,717 | 0,202 | -0,004 |

Varsayılana göre kazanç 0,058 PR-AUC; rastgele tahminin 2,4 katı.

### Parametre başına etki (diğerleri seçilen değerde sabit; recall 0,5 eşikte)

dengeleme:

| dengeleme | CV PR-AUC | recall | ROC-AUC | eğitim − CV |
|---|---|---|---|---|
| yok | 0,106 ± 0,023 | 0,000 | 0,530 | 0,011 |
| smote | 0,184 ± 0,031 | 0,578 | 0,688 | 0,006 |
| **class_weight (balanced)** | 0,206 ± 0,021 | 0,650 | 0,717 | -0,004 |

kernel:

| kernel | CV PR-AUC | recall | ROC-AUC | eğitim − CV |
|---|---|---|---|---|
| **linear** | 0,206 ± 0,021 | 0,650 | 0,717 | -0,004 |
| rbf | 0,199 ± 0,026 | 0,516 | 0,706 | -0,004 |

C:

| C | CV PR-AUC | recall | ROC-AUC | eğitim − CV |
|---|---|---|---|---|
| 0.01 | 0,205 ± 0,025 | 0,660 | 0,721 | -0,003 |
| **0.1** | 0,206 ± 0,021 | 0,650 | 0,717 | -0,004 |
| 1.0 | 0,201 ± 0,018 | 0,641 | 0,714 | 0,001 |

gamma:

| gamma | CV PR-AUC | recall | ROC-AUC | eğitim − CV |
|---|---|---|---|---|
| 0.0001 | 0,199 ± 0,025 | 0,631 | 0,718 | 0,003 |
| 0.001 | 0,206 ± 0,028 | 0,660 | 0,718 | -0,000 |
| 0.01 | 0,160 ± 0,020 | 0,601 | 0,688 | 0,096 |
| scale | 0,138 ± 0,034 | 0,288 | 0,622 | 0,563 |

Kernel: en iyi linear 0,206 ± 0,021, en iyi rbf 0,206 ± 0,028.

### Feature engineering ve PCA

| Seçenek | CV PR-AUC | ROC-AUC | Eğitim − CV |
|---|---|---|---|
| Türetilmiş özellikler açık (ortak pipeline) | 0,206 ± 0,021 | 0,717 | -0,004 |
| Türetilmiş özellikler kapalı (17 ham özellik) | 0,210 ± 0,020 | 0,727 | -0,002 |
| PCA (%95 varyans: 28 sütun -> 12 bileşen) | 0,195 ± 0,028 | 0,715 | 0,002 |

### Final model: CV (eşik 0,5)

| Metrik | CV (ort. ± std) | Eğitim | Eğitim − CV |
|---|---|---|---|
| pr_auc | 0,206 ± 0,021 | 0,202 | -0,004 |
| roc_auc | 0,717 ± 0,035 | 0,743 | 0,026 |
| recall | 0,650 ± 0,072 | 0,705 | 0,055 |
| precision | 0,149 ± 0,012 | 0,162 | 0,014 |
| f1 | 0,242 ± 0,021 | 0,264 | 0,022 |
| specificity | 0,646 ± 0,016 | 0,653 | 0,007 |
| accuracy | 0,646 ± 0,012 | 0,657 | 0,011 |

Birleşik OOF PR-AUC: 0,188.

### Eşik ve test (eşik 0,409)

CV OOF, bu eşikte: recall 0,801, precision 0,137, 1000 kişide 438 yanlış alarm.

| Metrik | Test | %95 aralık (bootstrap) |
|---|---|---|
| recall | 0,831 | 0,740 - 0,909 |
| precision | 0,145 | 0,130 - 0,160 |
| f1 | 0,248 | 0,222 - 0,271 |
| pr_auc | 0,272 | 0,213 - 0,371 |
| roc_auc | 0,767 | 0,711 - 0,819 |
| yanlış alarm | 376 | 349 - 404 |

Test: 64 / 77 inme yakalandı, 13 kaçırıldı.

### İç içe (nested) CV

İç içe CV PR-AUC 0,200 ± 0,053; seçilen modelin iç içe olmayan CV skoru 0,206.

| Dış kat | dengeleme | C | kernel | iç CV PR-AUC | dış kat PR-AUC | gamma |
|---|---|---|---|---|---|---|
| 1 | class_weight (balanced) | 0,010 | linear | 0,217 | 0,171 | - |
| 2 | class_weight (balanced) | 0,010 | linear | 0,200 | 0,211 | - |
| 3 | class_weight (balanced) | 0,100 | linear | 0,239 | 0,132 | - |
| 4 | class_weight (balanced) | 0,010 | linear | 0,175 | 0,275 | - |
| 5 | class_weight (balanced) | 0,100 | rbf | 0,201 | 0,209 | scale |

### SHAP (en önemli 10 özellik, önem payı)

| Özellik | Pay |
|---|---|
| AGE | %33,2 |
| comorbidity_count | %15,4 |
| CURSMOKE | %9,5 |
| HEARTRTE | %5,8 |
| DIABP | %5,7 |
| PREVHYP | %4,9 |
| SEX_female | %4,8 |
| BMI | %4,1 |
| bmi_category_normal | %3,7 |
| mean_arterial_pressure | %3,7 |

Tansiyon grubunun toplam payı %12,1, AGE %33,2.

### Tek hasta açıklaması (çalışma eşiğinde, tipik vaka)

- **Yakalanan (hasta #264, skor 0,698):** inme yönüne iten: DIABETES > 0.00; 49.00 < AGE <= 57.00; HEARTRTE <= 68.00 · uzaklaştıran: PREVHYP <= 0.00; CURSMOKE <= 0.00; PREVCHD <= 0.00
- **Kaçırılan (hasta #138, skor 0,291):** inme yönüne iten: 0.00 < CURSMOKE <= 1.00; PREVAP <= 0.00 · uzaklaştıran: PREVHYP <= 0.00; DIABETES <= 0.00; 42.00 < AGE <= 49.00

### Özellik çıkarma (final ayarlarla, aynı CV)

| Çıkarılan | Kalan sütun | CV PR-AUC | Fark | ROC-AUC | 1000 kişide yanlış alarm |
|---|---|---|---|---|---|
| Hiçbiri (final model) | 28 | 0,206 ± 0,021 | 0,000 | 0,717 | 438 |
| AGE | 27 | 0,157 ± 0,027 | -0,049 | 0,640 | 609 |
| Tansiyon kümesi | 20 | 0,194 ± 0,027 | -0,012 | 0,714 | 431 |
| Eşlik eden hastalık (count + 3 bileşeni) | 24 | 0,198 ± 0,011 | -0,008 | 0,714 | 444 |
| AGE + tansiyon kümesi | 19 | 0,161 ± 0,023 | -0,045 | 0,638 | 636 |
| SHAP ilk 5 (AGE, comorbidity_count, CURSMOKE, HEARTRTE, DIABP) | 23 | 0,149 ± 0,020 | -0,057 | 0,639 | 595 |
| Rastgele 5 (bmi_category_overweight, bp_stage_elevated, bmi_category_normal, SYSBP, PREVHYP) | 23 | 0,206 ± 0,023 | -0,000 | 0,721 | 432 |
<!-- svm:end -->

## Önceki çalıştırmalarla karşılaştırma

Eski değerler ekibin önceki çalıştırmalarından, yeniler bu final çalıştırmadandır (Python 3.13 ve `requirements.txt` sürümleri). Aynı tablo `tables/knn_svm_old_vs_new.csv` dosyasındadır.

| Model | Çalıştırma | CV PR-AUC | Test PR-AUC | Test ROC-AUC | Test recall | Yanlış alarm | Seçilen ayar |
|---|---|---|---|---|---|---|---|
| KNN | eski | 0,188 ± 0,022 | 0,233 | 0,760 | 0,831 | 381 | dengeleme yok, k=301, uniform, p=2 |
| KNN | yeni | 0,195 ± 0,026 | 0,225 | 0,766 | 0,818 | 374 | dengeleme yok, k=201, distance, p=2 |
| SVM | eski | 0,199 ± 0,026 | 0,253 | 0,763 | 0,818 | 375 | class_weight, rbf, C=0,1, gamma=0,001 |
| SVM | yeni | 0,206 ± 0,021 | 0,272 | 0,767 | 0,831 | 376 | class_weight, linear, C=0,1 |

- **KNN:** Seçim kuralı değişti: eski kural en yüksek skorun 1 std'si içinde eğitim − CV farkı en küçüğü seçerek k=301 uniform'a gidiyordu; yeni kural en yüksek CV PR-AUC'li k=201 distance adayını seçti (0,195 vs 0,188). k=201 ızgaranın içindedir, genişletme gerekmedi. Test değerleri farklı modelin sonucudur; eşik 0,066 → 0,065.
- **SVM:** Seçim kuralı değişti: eski kural rbf C=0,1 gamma=0,001'i (0,199) seçiyordu; yeni kural linear C=0,1'i (0,206) seçti. rbf için C=100 ve gamma=0,0001 genişletmeleri denendi, ikisi de daha düşük çıktı. Eşik 0,386 → 0,409; test PR-AUC 0,253 → 0,272.
