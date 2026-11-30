# XGBoost ve LightGBM: sonuçlar ve final çalıştırma notu

Bu dosya ekip içi kayıt (`RESULTS_dt_rf.md` ile aynı amaç). Eğitilmiş en iyi parametreli modeller (`models/*.joblib`) repoya konur; final çalıştırmada tüm modeller aynı ortamda yeniden eğitilir ve sonuçlar buradakilerle karşılaştırılır.

- Notebook'lar: `notebooks/08_model_xgb.ipynb`, `notebooks/08_model_lgbm.ipynb`
- Kayıt tarihi: 2026-11-30, branch `boosting-revizyon` (main `7a56337` üstünde)
- Tüm adaylar: `figures/xgb_grid_results.csv` (540), `figures/lgbm_grid_results.csv` (1080)
- Ortam: Python 3.14, scikit-learn 1.9.1, xgboost 3.4.1, lightgbm 4.7.0
- Ortak ayarlar (veri, 5 katlı CV, seçim metriği PR-AUC, std ddof=1, %80 recall eşiği) `RESULTS_dt_rf.md` ile aynıdır. Rastgele düzey PR-AUC ≈ 0,087.

## Final çalıştırmada kullanılacak parametreler

```python
# XGBoost
XGBClassifier(n_estimators=100, learning_rate=0.03, max_depth=1, min_child_weight=1,
              subsample=0.8, colsample_bytree=0.8, tree_method="hist", eval_metric="logloss",
              n_jobs=1, random_state=RANDOM_STATE)
build_pipeline(model, balancing="none")

# LightGBM
LGBMClassifier(n_estimators=400, learning_rate=0.005, num_leaves=2, min_child_samples=50,
               subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1,
               n_jobs=1, random_state=RANDOM_STATE)
build_pipeline(model, balancing="none")
```

`n_jobs` XGBoost sonucunu değiştirebiliyor: aynı ayar `n_jobs=-1` ile CV PR-AUC 0,218, `n_jobs=1` ile 0,221 verdi. Bu yüzden 1'de sabit.

## Denenen değerler

| | XGBoost | LightGBM |
|---|---|---|
| dengeleme | yok, SMOTE, `scale_pos_weight` | yok, SMOTE, `class_weight="balanced"` |
| n_estimators | 50, 100, 200, 400 | 50, 100, 200, 400, 800 |
| learning_rate | 0.01, 0.03, 0.1 | 0.005, 0.01, 0.03, 0.1 |
| karmaşıklık | max_depth 1, 2, 3, 4, 6 | num_leaves 2, 3, 4, 7, 15, 31 |
| yaprak alt sınırı | min_child_weight 1, 5, 20 | min_child_samples 20, 50, 100 |
| aday sayısı | 540 | 1080 |

Arama geçmişi: XGBoost 24 → 108 → 540, LightGBM 24 → 108 → 540 → 1080. Aralıklar, en iyi değer kenarda çıktıkça genişletildi.

## Baseline ve ayarlı model (CV PR-AUC)

| Model | XGBoost | LightGBM |
|---|---|---|
| Varsayılan, dengeleme yok | 0,150 ± 0,024 | 0,158 ± 0,016 |
| Varsayılan + SMOTE | 0,135 ± 0,016 | 0,156 ± 0,019 |
| **Ayarlı** | **0,221 ± 0,030** | **0,223 ± 0,030** |
| Ayarlı, ROC-AUC | 0,720 | 0,721 |
| Ayarlı, eğitim - CV farkı | 0,012 | 0,005 |
| Varsayılan, eğitim - CV farkı | 0,850 | 0,842 |
| Kat bazında ayarlı - varsayılan (ort.) | +0,071 (5/5 kat) | +0,065 (5/5 kat) |

## Tek tek etkiler (diğer ayarlar en iyi değerde)

| | XGBoost | LightGBM |
|---|---|---|
| Dengeleme yok / ağırlık / SMOTE | 0,221 / 0,210 / 0,176 | 0,223 / 0,210 / 0,175 |
| Karmaşıklık (en sığdan en derine) | 0,221, 0,202, 0,195, 0,188, 0,182 | 0,223, 0,215, 0,213, 0,203, 0,195, 0,193 |
| Aynı sırayla eğitim - CV farkı | 0,012, 0,086, 0,203, 0,362, 0,683 | 0,005, 0,040, 0,067, 0,155, 0,326, 0,474 |
| Feature engineering açık / kapalı | 0,221 / 0,218 | 0,223 / 0,215 |
| En iyinin bir std'si içindeki aday | 185 / 540 | 426 / 1080 |

İki model de tek bölmeli ağaç seçti. SMOTE 5 katın 4'ünde geride; nedeni araştırılmadı. Ezberle açıklanamıyor: XGBoost'ta SMOTE eğitim-CV farkını büyütmedi (derinlik 1: 0,012 / 0,012, derinlik 6: 0,683 → 0,381).

## Test (881 kişi, 77 inme) ve bootstrap %95 aralıkları

| Metrik | XGBoost (eşik 0,071) | LightGBM (eşik 0,072) |
|---|---|---|
| Recall | 0,818 (0,727-0,896) | 0,818 (0,727-0,896) |
| Precision | 0,143 (0,127-0,158) | 0,144 (0,128-0,160) |
| F1 | 0,244 (0,217-0,268) | 0,245 (0,218-0,270) |
| Accuracy | 0,556 (0,524-0,588) | 0,560 (0,527-0,591) |
| PR-AUC | 0,247 (0,195-0,338) | 0,254 (0,197-0,342) |
| ROC-AUC | 0,769 (0,715-0,817) | 0,770 (0,714-0,818) |
| Yakalanan / kaçırılan | 63 / 14 | 63 / 14 |
| Yanlış alarm (804 sağlıklı) | 377 (350-405) | 374 (347-402) |

Önceki notebook sürümlerinin modelleri de aynı test setinde ölçülmüştü. Seçimler yalnız CV ile yapıldı, ama test seti "hiç görülmemiş" sayılmaz.

## Karşılaştırmalar (eşleştirilmiş bootstrap, 2000 örneklem)

| Fark | PR-AUC | ROC-AUC |
|---|---|---|
| XGBoost - Random Forest | +0,011 (-0,016 / +0,037) | +0,003 (-0,019 / +0,022) |
| LightGBM - XGBoost | +0,007 (-0,016 / +0,022) | +0,001 (-0,004 / +0,006) |

Aralıkların hepsi sıfırı içeriyor; üstünlük gösterilemedi.

## İç içe CV (27 aday, dış 5 kat)

XGBoost 0,218 ± 0,064, LightGBM 0,216 ± 0,062. Küçük grid, tüm eğitim verisinde bulunan optimumun çevresinde kurulduğu için tahmin biraz iyimser olabilir.

## Özellik çıkarma (CV PR-AUC / 1000 kişide yanlış alarm, %80 recall)

| Çıkarılan | XGBoost | LightGBM |
|---|---|---|
| Hiçbiri | 0,221 / 425 | 0,223 / 441 |
| AGE | 0,187 / 509 | 0,193 / 528 |
| AGE + comorbidity_count | 0,187 / 519 | 0,192 / 542 |
| AGE + eşlik eden hastalık (4 sütun) | 0,188 / 565 | 0,192 / 567 |
| Tansiyon kümesi | 0,197 / 427 | 0,190 / 431 |
| AGE + tansiyon kümesi | 0,158 / 585 | 0,158 / 581 |

## Final çalıştırma için kontrol

1. `01_data_preprocessing` → `08_model_xgb` ve `08_model_lgbm` → `09_model_comparison`.
2. Seçilen parametreler ve sayılar buradakilerle karşılaştırılır; seçim değişirse not edilir.
3. Önceki boosting modelleriyle alınmış `09` sonuçları geçersizdir; `09` yeni modellerle yeniden çalıştırılmalıdır.
