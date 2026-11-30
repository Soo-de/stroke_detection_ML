# Logistic Regression ve Naive Bayes: final çalıştırma sonuçları

Notebook'lar: `notebooks/05_model_lr.ipynb`, `notebooks/05_model_nb.ipynb`. Tüm sayılar final çalıştırmadan; şekiller `figures/lr_*`, `figures/nb_*`, tablolar `tables/lr_*`, `tables/nb_*`, modeller `models/lr.joblib` (sözlük: model, eşik, parametreler) ve `models/nb.joblib` (pipeline).

Ortam: Python 3.13, pandas 3.1.1, numpy 2.5.5, scipy 1.18.1, scikit-learn 1.9.1, imbalanced-learn 0.14.2, shap 0.54.1, lime 0.2.0.1, matplotlib 3.11.2 (`requirements.txt`).

## Ortak ayarlar

Veri: `data/train.csv` (3521 kişi, 306 inme) ve `data/test.csv` (881 kişi, 77 inme). CV: 5 katlı katmanlı, `shared_cv()`. Eşik: CV tahminlerinden (OOF), recall ≥ %80 sağlayan en yüksek eşik. Rastgele düzey PR-AUC ≈ 0.087.

**Seçim kuralı (8 modelde aynı):** CV PR-AUC ortalaması en yüksek aday seçilir; dengeleme seçenekleri aramanın parçasıdır. Ezberleme seçim ölçütü değildir, ayrıca raporlanır.

## Logistic Regression

Grid: dengeleme {yok, class_weight, SMOTE} × penalty {l1, l2} × C {0.001, 0.01, 0.1, 1, 10} = 30 aday, solver liblinear.

Neden bu aralık: C = 0.001'de L1 bütün katsayıları sıfırlar (PR-AUC 0.087), daha küçüğü aynı modeli verir; C = 1'de düzenlileştirme zaten çok hafif, C = 10'da eğitim-CV farkı 0.03 olur ve skor düşer; liblinear yalnızca l1 ve l2'yi destekler. En iyi C = 0.01 aralığın ortasında, grid genişletilmedi.

| | |
|---|---|
| Seçilen | dengeleme yok, l1, C = 0.01 (28 katsayının 25'i sıfır: yaş, ortalama arter basıncı, eşlik eden hastalık) |
| CV PR-AUC | 0.2085 ± 0.029 (ROC-AUC 0.719 ± 0.021) |
| Dengeleme başına en iyi | yok 0.2085, SMOTE 0.2075, class_weight 0.2073 (fark gürültü düzeyinde) |
| Eğitim - CV farkı | -0.005 (ezber yok) |
| İç içe CV | 0.210 ± 0.064 (dış katlar 0.138-0.310) |
| Eşik | 0.119 (CV: 1000 kişide 441 yanlış alarm) |

Test (bir kez): yakalanan 54/77, kaçırılan 23, yanlış alarm 287 (804 sağlıklı kişinin %35.7'si); recall 0.701, precision 0.158, F1 0.258, specificity 0.643, accuracy 0.648, ROC-AUC 0.750, PR-AUC 0.232.

Recall neden 0.80 yerine 0.70: model üç özelliğe dayandığı için skorlar 0.05-0.25 arasına sıkışır. CV eşik tablosunda eşik 0.10'dan 0.15'e çıkınca recall 0.961'den 0.304'e iner; eşik 0.119 bu dik bölgededir ve kaçırılan 23 test hastasının skorları 0.089-0.118'dir (eşiğin en fazla 0.03 altı). Ayrıca testte 77 inme vardır; recall'un örnekleme hatası ≈ 0.046'dır ve 0.70 hedefin yaklaşık iki hata altındadır.

Özellik çıkarma (CV PR-AUC): yaş çıkarılınca 0.188, tansiyon kümesi çıkarılınca 0.175, ikisi birlikte 0.131.

## Naive Bayes

Grid: dengeleme {yok, SMOTE} × `var_smoothing` {1e-9, 1e-8, ..., 1000} (13 logaritmik değer) = 26 aday. (`class_weight` yok; `priors=[0.5, 0.5]` sıralamayı değiştirmediği için aramaya alınmadı.)

Neden bu aralık: 1e-9 sklearn varsayılanı ve 1e-4'e kadar skor değişmez; standartlaştırılmış özelliklerde 100 ve 1000'de varyanslar eşitlenir ve skor sabitlenir (doğal sınır). Genel en iyi aday 10'da, aralığın ortasında; yalnızca SMOTE kolunun en iyisi 1000'dedir (0.1956, 10'da 0.1953: plato), grid genişletilmedi.

| | |
|---|---|
| Seçilen | dengeleme yok, var_smoothing = 10 |
| CV PR-AUC | 0.1967 ± 0.028 (ROC-AUC 0.700 ± 0.023; eşik 0.5'te recall 0) |
| Dengeleme başına en iyi | yok 0.1967, SMOTE 0.1956 |
| Eğitim - CV farkı | -0.005 (ezber yok) |
| İç içe CV | 0.206 ± 0.065 (dış katlar 0.134-0.307) |
| Eşik | 0.063 (CV: 1000 kişide 471 yanlış alarm) |

Test (bir kez): yakalanan 63/77, kaçırılan 14, yanlış alarm 399 (%49.6); recall 0.818, precision 0.136, F1 0.234, specificity 0.504, accuracy 0.531, ROC-AUC 0.754, PR-AUC 0.235.

Özellik çıkarma (CV PR-AUC): yaş çıkarılınca 0.184, tansiyon kümesi çıkarılınca 0.171 (ROC-AUC 0.707, yanlış alarm 445), ikisi birlikte 0.147.

## Eski ve yeni seçim kuralı

Önceki kural "en iyiye 1 std içindeki adaylardan en basit olan"dı. Aynı arama sonucuna uygulandığında (`tables/lr_rule_comparison.csv`, `tables/nb_rule_comparison.csv`):

| Model | Eski kural seçer | CV PR-AUC | Yeni kural seçer | CV PR-AUC |
|---|---|---|---|---|
| LR | dengeleme yok, l1, C = 0.01 | 0.2085 ± 0.029 | aynı aday | 0.2085 ± 0.029 |
| NB | dengeleme yok, var_smoothing = 1e-9 | 0.1691 ± 0.016 | dengeleme yok, var_smoothing = 10 | 0.1967 ± 0.028 |

NB'de 26 adayın hepsi 1 std sınırının (0.1689) içinde olduğu için eski kural aramanın bütün kazancını gürültü sayıp varsayılan modeli seçiyordu.

## Önceki çalıştırmalarla karşılaştırma

| Model | Çalıştırma | Dengeleme, parametreler | CV PR-AUC | Test PR-AUC | Test ROC-AUC | Test recall | Test yanlış alarm |
|---|---|---|---|---|---|---|---|
| LR | önceki | SMOTE, l2, C = 0.001 | 0.208 ± 0.022 | 0.250 | 0.765 | 61/77 (0.792) | 361 |
| LR | yeni | yok, l1, C = 0.01 | 0.208 ± 0.029 | 0.232 | 0.750 | 54/77 (0.701) | 287 |
| NB | önceki | SMOTE, var_smoothing = 1 | 0.193 ± 0.024 | 0.224 | 0.757 | 63/77 (0.818) | 377 |
| NB | yeni | yok, var_smoothing = 10 | 0.197 ± 0.028 | 0.235 | 0.754 | 63/77 (0.818) | 399 |

(Aynı tablo: `tables/lr_nb_old_vs_new.csv`.)

- **LR:** CV PR-AUC aynı (0.208). Önceki çalıştırmada SMOTE + C = 0.001 eşitlik kuralıyla seçilmişti; yeni kural, üç dengeleme yöntemi 0.001 farkla eşit olduğu için en yüksek skoru veren "dengeleme yok, l1, C = 0.01" adayını seçiyor. Test PR-AUC 0.250'den 0.232'ye ve ROC-AUC 0.765'ten 0.750'ye düştü: seçim kuralı ve kütüphane sürümleri (scikit-learn 1.5.1 → 1.9.1, numpy, pandas) birlikte; 77 inmelik testte bu fark gürültü düzeyinde. Recall düşüşünün nedeni yukarıda.
- **NB:** Seçim SMOTE + var_smoothing = 1'den dengeleme yok + var_smoothing = 10'a geçti (iki aday arası fark 0.001-0.004, gürültü). CV PR-AUC 0.193'ten 0.197'ye, test PR-AUC 0.224'ten 0.235'e çıktı; recall aynı (0.818), yanlış alarm 377'den 399'a arttı. Grid aynı, fark seçim kuralı ve ortam sürümlerinden gelir.
