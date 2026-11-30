# XGBoost ve LightGBM: sonuçlar (final çalıştırma)

Eğitilmiş en iyi modeller `models/xgb.joblib` ve `models/lgbm.joblib` olarak repoda. Bu dosya final çalıştırmanın çıktılarından yazıldı; tüm sayılar `tables/xgb_*.csv` ve `tables/lgbm_*.csv` ile aynıdır.

- Notebook'lar: `notebooks/08_model_xgb.ipynb`, `notebooks/08_model_lgbm.ipynb`
- Tüm adaylar: `tables/xgb_grid_results.csv` (1500), `tables/lgbm_grid_results.csv` (1620)
- Ortam: Python 3.13, pandas 3.1.1, numpy 2.5.5, scikit-learn 1.9.1, imbalanced-learn 0.14.2, xgboost 3.4.1, lightgbm 4.7.0, shap 0.54.1
- Veri: `train.csv` / `test.csv` önceki çalıştırmalarla aynı (SHA-256 d8ee056c… / 56b22505…). Model içi `n_jobs=1` (tekrarlanabilirlik); GridSearchCV `n_jobs=4`.
- Ortak ayarlar: 5 katlı katmanlı CV, std ddof=1, %80 recall eşiği (OOF'tan). Rastgele düzey PR-AUC ≈ 0,087.

**Seçim kuralı (8 modelde aynı): CV PR-AUC ortalaması en yüksek aday seçilir; dengeleme seçenekleri aramanın parçasıdır. Ezberleme seçim ölçütü değildir, ayrıca raporlanır.**

## Seçilen parametreler

```python
# XGBoost
XGBClassifier(n_estimators=50, learning_rate=0.1, max_depth=1, min_child_weight=5,
              subsample=0.8, colsample_bytree=0.8, tree_method="hist", eval_metric="logloss",
              n_jobs=1, random_state=RANDOM_STATE)
build_pipeline(model, balancing="none")

# LightGBM
LGBMClassifier(n_estimators=1600, learning_rate=0.002, num_leaves=2, min_child_samples=50,
               subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1,
               n_jobs=1, random_state=RANDOM_STATE)
build_pipeline(model, balancing="none")
```

## Denenen değerler ve gerekçe

| | XGBoost | LightGBM |
|---|---|---|
| dengeleme | yok, SMOTE, `scale_pos_weight` | yok, SMOTE, `class_weight="balanced"` |
| n_estimators | 25, 50, 100, 200, 400 | 50, 100, 200, 400, 800, 1600 |
| learning_rate | 0.01, 0.03, 0.1, 0.3 | 0.002, 0.005, 0.01, 0.03, 0.1 |
| karmaşıklık | max_depth 1, 2, 3, 4, 6 | num_leaves 2, 3, 4, 7, 15, 31 |
| yaprak alt sınırı | min_child_weight 0.25, 0.5, 1, 5, 20 | min_child_samples 20, 50, 100 |
| aday sayısı | 1500 | 1620 |

Her değerin gerekçesi notebook bölüm 3'teki tabloda ("Anlamı ve neden bu aralık"). Kenar kontrolü:

- XGBoost: ilk grid `n_estimators=50` ve `learning_rate=0.1` ile kenarda seçiyordu; 25 ve 0,3 eklendi (ayrıca `min_child_weight` alt ucu 0,5 / 0,25 ile genişletildi). Seçim değişmedi ve artık iç nokta; en iyi CV PR-AUC 0,221 aynı. `max_depth=1` doğal alt sınır.
- LightGBM: ilk grid `learning_rate=0.005` ile alt kenarda seçiyordu; 0,002 ve 1600 ağaç eklendi. Seçim `0.002 × 1600`, yine kenarda; kazanç 0,001 (0,2246 → 0,2233'e karşı), std'nin (0,030) çok altında, bu yüzden durduk. `num_leaves=2` doğal alt sınır.

## Baseline ve seçilen model (CV PR-AUC)

| Model | XGBoost | LightGBM |
|---|---|---|
| Varsayılan, dengeleme yok | 0.150 ± 0.024 | 0.158 ± 0.016 |
| Varsayılan + SMOTE | 0.135 ± 0.016 | 0.156 ± 0.019 |
| **Seçilen** | **0.221 ± 0.027** | **0.225 ± 0.030** |
| Seçilen, ROC-AUC | 0.721 | 0.722 |
| Seçilen, eğitim - CV farkı | 0.022 | 0.015 |

## Tek tek etkiler (diğer ayarlar en iyi değerde)

XGBoost:
- Dengeleme yok 0,221 / ağırlık 0,211 / SMOTE 0,178
- Karmaşıklık (max_depth): 1: 0,221, 2: 0,208, 3: 0,191, 4: 0,180, 6: 0,174; eğitim-CV farkı 1: 0,022, 2: 0,089, 3: 0,208, 4: 0,329, 6: 0,510
- En iyinin bir std'si içindeki aday: 377 / 1500

LightGBM:
- Dengeleme yok 0,225 / ağırlık 0,218 / SMOTE 0,178
- Karmaşıklık (num_leaves): 2: 0,225, 3: 0,214, 4: 0,208, 7: 0,201, 15: 0,191, 31: 0,186; eğitim-CV farkı 2: 0,015, 3: 0,053, 4: 0,093, 7: 0,207, 15: 0,444, 31: 0,660
- En iyinin bir std'si içindeki aday: 610 / 1620

Feature engineering açık / kapalı: XGBoost 0.221 / 0.211, LightGBM 0.225 / 0.218.

## Test (881 kişi, 77 inme) ve bootstrap %95 aralıkları

| Metrik | XGBoost (eşik 0,068) | LightGBM (eşik 0,071) |
|---|---|---|
| Recall | 0,818 (0,727-0,896) | 0,818 (0,727-0,896) |
| Precision | 0,148 (0,131-0,163) | 0,144 (0,127-0,159) |
| F1 | 0,250 (0,223-0,275) | 0,245 (0,218-0,270) |
| Accuracy | 0,571 (0,539-0,602) | 0,560 (0,527-0,591) |
| PR-AUC | 0,260 (0,201-0,357) | 0,248 (0,195-0,340) |
| ROC-AUC | 0,765 (0,712-0,814) | 0,768 (0,714-0,816) |
| Yakalanan / kaçırılan | 63 / 14 | 63 / 14 |
| Yanlış alarm (804 sağlıklı) | 364 (337-391) | 374 (347-402) |

Önceki notebook sürümlerinin modelleri de aynı test setinde ölçülmüştü. Seçimler yalnız CV ile yapıldı, ama test seti "hiç görülmemiş" sayılmaz.

## Notebook içi karşılaştırmalar (eşleştirilmiş bootstrap, 2000 örneklem)

Modeller arası resmi karşılaştırma 09'da yapılır; burada yalnızca notebook'lardaki iki satır var. Random Forest main'deki final ayarıyla, XGBoost (LightGBM notebook'unda) yeniden eğitilmez: final model `models/xgb.json`'dan, CV sayıları ve eşik tablolardan okunur (50 ağaç, lr 0.1, derinlik 1, `min_child_weight=5`).

| Fark | PR-AUC | ROC-AUC |
|---|---|---|
| XGBoost - Random Forest | +0.024 (-0.012 / +0.063) | -0.001 (-0.026 / +0.022) |
| LightGBM - XGBoost | -0.012 (-0.043 / +0.012) | +0.003 (-0.005 / +0.012) |

Aralıkların hepsi sıfırı içeriyor; üstünlük gösterilemedi.

## İç içe CV (27 aday, dış 5 kat)

XGBoost 0.215 ± 0.056, LightGBM 0.216 ± 0.062. Küçük grid, ilk aramanın optimumu çevresinde kurulduğu için tahmin biraz iyimser olabilir.

## Özellik çıkarma (CV PR-AUC / 1000 kişide yanlış alarm, %80 recall)

| Çıkarılan | XGBoost | LightGBM |
|---|---|---|
| Hiçbiri (final model) | 0,221 / 427 | 0,225 / 426 |
| AGE | 0,185 / 510 | 0,193 / 510 |
| AGE + comorbidity_count (bileşenler kalır) | 0,188 / 535 | 0,192 / 523 |
| AGE + eşlik eden hastalık (count + 3 bileşeni) | 0,188 / 542 | 0,192 / 543 |
| Tansiyon kümesi | 0,196 / 420 | 0,196 / 422 |
| AGE + tansiyon kümesi | 0,159 / 578 | 0,156 / 565 |

## Önceki çalıştırmalarla karşılaştırma

Eski değerler `RESULTS_boosting.md`'nin önceki halinden (takım çalıştırması). Aynı tablo `tables/old_vs_new.csv`.

| Model | Sürüm | CV PR-AUC | Test PR-AUC | Test ROC-AUC | Test recall | Yanlış alarm | Eşik | Seçilen parametreler ve dengeleme |
|---|---|---|---|---|---|---|---|---|
| XGBoost | eski | 0,221 ± 0,030 | 0,247 | 0,769 | 0,818 | 377 | 0,071 | yok; 100 ağaç, lr 0.03, max_depth 1, min_child_weight 1 |
| XGBoost | yeni | 0,221 ± 0,027 | 0,260 | 0,765 | 0,818 | 364 | 0,068 | yok; 50 ağaç, lr 0.1, max_depth 1, min_child_weight 5 |
| LightGBM | eski | 0,223 ± 0,030 | 0,254 | 0,770 | 0,818 | 374 | 0,072 | yok; 400 ağaç, lr 0.005, num_leaves 2, min_child_samples 50 |
| LightGBM | yeni | 0,225 ± 0,030 | 0,248 | 0,768 | 0,818 | 374 | 0,071 | yok; 1600 ağaç, lr 0.002, num_leaves 2, min_child_samples 50 |

- **XGBoost:** Seçim kuralı değişmedi (CV PR-AUC en yüksek). Fark kütüphane/ortam sürümünden (Python 3.14 → 3.13 ve sabitlenmiş sürümler) ve grid genişlemesinden: yeni gridde `n_estimators` 25, `learning_rate` 0,3 ve `min_child_weight` 0,5 / 0,25 de vardı; en iyi aday 50 ağaç × 0,1 hız (toplam öğrenme 5) oldu, eski 100 × 0,03 (toplam 3) adayıyla CV farkı std'nin çok altında. Test sayıları aynı veriyle model farkından (63 yakalanan, benzer yanlış alarm) küçük oynadı.
- **LightGBM:** Seçim kuralı değişmedi. Grid genişledi (lr 0,002, 1600 ağaç); yeni en iyi 0,002 × 1600, eski 0,005 × 400 ile CV farkı 0,001, yani aynı plato. Test farkları ortam sürümünden ve bu küçük ayar farkından.
- Test PR-AUC ve yanlış alarm farkları 77 vakalık bootstrap aralıklarının çok içinde.
