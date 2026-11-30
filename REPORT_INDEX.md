# Rapor dizini: hangi bölümde hangi grafik, tablo ve sayı

Tüm sayılar final çalıştırmanın tablolarından alınır; modeller başka bilgisayarda yeniden eğitilmez. `<kod>` = `lr`, `nb`, `knn`, `svm`, `dt`, `rf`, `xgb`, `lgbm`. Grafikler `figures/`, tablolar `tables/` altındadır.

## 0. Giriş ve amaç

- **Kaynak:** `README.md` (neden inme, kimin için, neden recall ve açıklanabilirlik)
- **Görev dağılımı:** repoda yok, ekip dolduracak

## 1. Veri seti

- **Kaynak:** `notebooks/01_data_preprocessing.ipynb` bölüm 2-6
- **Sayılar:** ham veri 11.627 satır, 39 sütun, 4.434 katılımcı → ilk muayene ve önceden inme geçirmemiş 4.402 kişi, 383 inme (%8,7), 17 özellik. Eğitim 3.521 (306 inme), test 881 (77 inme)
- **Tablolar:** `tables/01b_class_distribution.csv`

## 2. Ön işleme

| Konu | Grafik | Tablo | Sayı |
|---|---|---|---|
| Sızıntı sütunları | – | notebook 01, bölüm 5 | 19 sütun çıkarıldı (takip süresi ve sonucu içerenler, kimlik, dönem) |
| Eksik veri | notebook 01, bölüm 7 (dosya yok) | notebook 01, bölüm 10 | GLUCOSE %8,97, educ %2,57, BPMEDS %1,36; medyan/mod yalnız eğitimden. HDLC ve LDLC %100 boş, çıkarıldı |
| Aykırı değer | notebook 01, bölüm 9 (dosya yok) | notebook 01, bölüm 9 | Klinik olarak mümkün değerler korundu, imkânsız değer 0 |
| Kodlama | – | `tables/02_encoding_comparison.csv` | – |
| Ölçekleme | – | `tables/02_scaling_comparison.csv`, `tables/02_scaled_columns_summary.csv` | Ölçekleme yoksa CV PR-AUC: KNN −0,004, SVM −0,018, LR +0,001, RF ve XGBoost aynı |
| Feature engineering | – | `tables/02_fe_on_off.csv`, `tables/02_fe_leave_one_out.csv`, `tables/02_fe_importance_share.csv`, `tables/02_fe_vs_raw_correlation.csv` | Sabit ayarla, tek CV bölmesinde FE kapalı: LR +0,012 (5/5 kat), RF −0,010, diğerleri ≈ 0. Katkı modele göre değişiyor, genel kazanç iddia edilmez |
| Özellik seçimi | `figures/01b_feature_count_effect.png`, `figures/01b_mutual_information.png` | `tables/01b_feature_selection_cv.csv`, `tables/01b_selected_features.csv` | LR: k=8'de 0,210, k=28'de 0,202 (fark std içinde) |
| Özellik çıkarma | – | `tables/<kod>_feature_removal.csv` | LightGBM: hepsi 0,225; AGE'siz 0,193; AGE ve tansiyonsuz 0,156 |

## 3. Veri analizi

| Konu | Grafik | Tablo | Sayı |
|---|---|---|---|
| Sınıf dağılımı | notebook 01, bölüm 6 (dosya yok) | `tables/01b_class_distribution.csv` | Eğitimde 3.215 / 306 (%91,31 / %8,69) |
| Dağılımlar | `figures/01b_continuous_distributions.png` | `tables/01b_skewness.csv`, `tables/01b_group_means.csv` | En çarpık GLUCOSE (6,59) |
| Risk faktörleri | `figures/01b_binary_risk_factors.png`, `figures/01b_stroke_rate_age_sbp.png` | `tables/01b_binary_risk_factors.csv`, `tables/02_bp_stage_stroke_rate.csv`, `tables/02_bmi_category_stroke_rate.csv` | – |
| Korelasyon | `figures/01b_correlation_heatmap.png`, `figures/01b_age_sysbp_scatter.png` | `tables/01b_target_correlation.csv`, `tables/01b_correlated_pairs.csv` | AGE 0,190, PREVHYP 0,164, SYSBP 0,162 |
| İstatistiksel testler | – | `tables/01b_statistical_tests.csv`, `tables/01b_mutual_information.csv` | – |
| SMOTE ve alternatifler | `figures/02_smote_before_after.png` | `tables/02_smote_class_counts.csv`, `tables/02_balancing_comparison.csv`, `tables/02_smote_fractional_values.csv` | 306 → 3.215 vaka. Sabit ayarla LR: yok 0,199, SMOTE 0,185, class_weight 0,200. Dengeleme her modelin aramasında seçenektir |
| SMOTE sızıntısı | – | `tables/02_smote_leakage.csv` | CV'den önce SMOTE: KNN ROC-AUC 0,686 yerine 0,843 (yanıltıcı) |

## 4. Modeller

Notebook'lar: `notebooks/05_model_lr.ipynb`, `notebooks/05_model_nb.ipynb`, `notebooks/06_model_knn.ipynb`, `notebooks/06_model_svm.ipynb`, `notebooks/07_model_dt.ipynb`, `notebooks/07_model_rf.ipynb`, `notebooks/08_model_xgb.ipynb`, `notebooks/08_model_lgbm.ipynb`. Ölçüm kayıtları: `RESULTS_lr_nb.md`, `RESULTS_knn_svm.md`, `RESULTS_dt_rf.md`, `RESULTS_boosting.md`.

### 4.1 Bölme, CV, metrik ve eşik (notebook 03)

| Konu | Grafik | Tablo | Sayı |
|---|---|---|---|
| Bölme oranı | `figures/03_split_ratio_pr_auc.png` | `tables/03_split_ratio_summary.csv` | Test vakası 90/10: 38, 80/20: 77, 70/30: 115; PR-AUC std 0,043 / 0,033 / 0,025 |
| Kat sayısı ve seed | – | `tables/03_fold_count.csv`, `tables/03_seed_stability.csv` | 3 / 5 / 10 kat: 0,201 / 0,208 / 0,221 |
| Ana metrik | – | `tables/03_accuracy_majority_vs_rf.csv`, `tables/03_metric_choice_candidates.csv` | "Herkese inme yok": accuracy 0,913, recall 0, PR-AUC 0,087 |
| Recall hedefi | – | `tables/03_recall_target.csv` | 0,70 / 0,80 / 0,90: 1000 kişide 368 / 456 / 610 yanlış alarm (referans RF) |
| Eşik yöntemi | – | `tables/03_threshold_method.csv`, `tables/thresholds.csv` | Sabit 0,5'te hiç vaka yakalanmıyor |

### 4.2 Varsayılan ve ayarlı model (CV PR-AUC)

| Model | Varsayılan, dengeleme yok | Seçilen | Tablo |
|---|---|---|---|
| Logistic Regression | 0,199 | 0,208 | `tables/lr_default_vs_tuned.csv` |
| Naive Bayes | 0,169 | 0,197 | `tables/nb_default_vs_tuned.csv` |
| KNN | 0,118 | 0,195 | `tables/knn_baseline_vs_tuned.csv` |
| SVM | 0,149 | 0,206 | `tables/svm_baseline_vs_tuned.csv` |
| Decision Tree | 0,095 | 0,170 | `tables/dt_baseline_vs_tuned.csv` |
| Random Forest | 0,169 | 0,221 | `tables/rf_baseline_vs_tuned.csv` |
| XGBoost | 0,150 | 0,221 | `tables/xgb_default_vs_selected.csv` |
| LightGBM | 0,158 | 0,225 | `tables/lgbm_default_vs_selected.csv` |

Hiperparametre etkisi: `figures/knn_param_effects.png`, `figures/svm_param_effects.png`, `figures/dt_param_effects.png`, `figures/rf_param_effects.png`, `figures/xgb_param_effects.png`, `figures/lgbm_param_effects.png`, `figures/lr_grid_search.png`, `figures/nb_var_smoothing.png`. Tüm adaylar: `tables/lr_grid_results.csv`, `tables/nb_grid_none.csv`, `tables/nb_grid_smote.csv`, `tables/knn_grid_results.csv`, `tables/svm_grid_results.csv`, `tables/dt_grid_results.csv`, `tables/rf_grid_results.csv`, `tables/xgb_grid_results.csv`, `tables/lgbm_grid_results.csv`.

### 4.3 Overfitting (ezber) kontrolü: 8 notebook'un hepsinde var

| Model | Öğrenme eğrisi (notebook bölümü) | Karmaşıklık grafiği | Eğitim − CV | CV / iç içe CV |
|---|---|---|---|---|
| Logistic Regression | `figures/lr_learning_curve.png` (5) | – | −0,006 | 0,208 / 0,210 |
| Naive Bayes | `figures/nb_learning_curve.png` (8) | `figures/nb_var_smoothing.png` | −0,005 | 0,197 / 0,206 |
| KNN | `figures/knn_learning_curve.png` (7) | `figures/knn_k_overfitting.png` | 0,805* | 0,195 / 0,198 |
| SVM | `figures/svm_learning_curve.png` (7) | `figures/svm_c_overfitting.png` | −0,004 | 0,206 / 0,200 |
| Decision Tree | `figures/dt_learning_curve.png` (7) | `figures/dt_depth_overfitting.png` | 0,038 | 0,170 / 0,153 |
| Random Forest | `figures/rf_learning_curve.png` (7) | `figures/rf_depth_overfitting.png` | 0,020 | 0,221 / 0,210 |
| XGBoost | `figures/xgb_learning_curve.png` (7) | `figures/xgb_max_depth_overfitting.png` | 0,022 | 0,221 / 0,215 |
| LightGBM | `figures/lgbm_learning_curve.png` (7) | `figures/lgbm_num_leaves_overfitting.png` | 0,015 | 0,225 / 0,216 |

Sayılar `tables/09_cv_summary.csv`'den. \* KNN'de `weights="distance"`: her eğitim noktası kendisine 0 uzaklıkta olduğu için eğitim skoru tanım gereği 1'dir; fark tek başına ezber kanıtı sayılmaz (notebook 06 KNN, bölüm 3.5 ve 3.7). İç içe CV ayrıntısı: `tables/<kod>_nested_cv.csv`; öğrenme eğrisi: `tables/<kod>_learning_curve.csv`.

### 4.4 Eski ve final çalıştırma

`tables/old_vs_new.csv`: 8 model için eski ve yeni sayılar ve farkın nedeni. Decision Tree ve Random Forest değişmedi; diğerlerinde neden seçim kuralı, genişleyen grid ve kütüphane sürümleridir.

## 5. Açıklanabilir yapay zeka

| Konu | Grafik | Tablo | Sayı |
|---|---|---|---|
| Model başına SHAP | `figures/<kod>_shap_summary.png`, `figures/<kod>_shap_bar.png` | `tables/<kod>_shap_importance.csv` | – |
| Modeller arası SHAP payı | `figures/09_shap_shares.png` | `tables/09_shap_shares.csv` | Ortalama: yaş 0,36, ortalama arter basıncı 0,14, hastalık sayısı 0,10, sistolik 0,06 |
| Seçilen model, genel | `figures/09_selected_shap_summary.png`, `figures/09_selected_shap_bar.png`, `figures/09_selected_dependence.png` | `tables/09_selected_shap_importance.csv`, `tables/09_selected_dependence.csv` | Yaş %51, hastalık sayısı %14, DIABP %8, ortalama arter basıncı %8, SYSBP %7 |
| Yakalanan vaka | `figures/09_selected_lime_caught.png`, `figures/09_selected_patients_shap.png` | `tables/09_selected_patients.csv`, `tables/09_selected_patients_shap.csv` | #338: 58 yaş, hipertansiyon öyküsü, skor 0,143 (eşik 0,071) |
| Kaçırılan vaka (neden yanlış?) | `figures/09_selected_lime_missed.png` | `tables/09_selected_lime.csv` | #143: 45 yaş, diyabetli, skor 0,055; yaş −0,380, hastalık sayısı +0,146 |
| Katsayı ve ağaç | `figures/lr_coefficients.png`, `figures/dt_tree.png` | `tables/lr_coefficients.csv` | – |

Kaynak: `notebooks/04_explainability.ipynb`, `notebooks/09_model_comparison.ipynb`.

## 6. Karşılaştırma

| Konu | Grafik | Tablo | Sayı |
|---|---|---|---|
| CV | `figures/09_cv_pr_auc.png` | `tables/09_cv_summary.csv` | LightGBM 0,225 ± 0,030, RF 0,221, XGBoost 0,221, LR 0,208, SVM 0,206, NB 0,197, KNN 0,195, DT 0,170 |
| Test (accuracy, precision, recall, F1, PR-AUC, ROC-AUC) | `figures/09_test_curves.png`, `figures/09_test_counts.png` | `tables/09_all_models.csv` | Yakalanan / yanlış alarm: LightGBM 63 / 374, RF 67 / 376, XGBoost 63 / 364, LR 54 / 287, SVM 64 / 376, NB 63 / 399, KNN 63 / 374, DT 70 / 447 |
| Güven aralığı | – | `tables/09_bootstrap_ci.csv` | LightGBM recall 0,727-0,896, yanlış alarm 347-402, PR-AUC 0,195-0,340 |
| Fark anlamlı mı | – | `tables/09_paired_bootstrap.csv` | PR-AUC'de sıfırı dışlayan tek fark DT'ye karşı: +0,046 (0,006-0,094) |
| Seçim ölçütleri | – | `tables/09_selection_criteria.csv`, `tables/09_rule_comparison.csv` | OOF yanlış alarm / 1000: LightGBM 426, XGBoost 427 |
| XGBoost ve LightGBM | `figures/lgbm_xgb_test_curves.png` | `tables/lgbm_model_comparison.csv`, `tables/lgbm_paired_bootstrap.csv` | PR-AUC farkı −0,012 (−0,043 ile +0,012) |

Avantaj ve dezavantajlar: her model notebook'unun özeti ve `notebooks/09_model_comparison.ipynb`. LightGBM − XGBoost farkı `09_paired_bootstrap` tablosunda −0,013, `lgbm_paired_bootstrap` tablosunda −0,012 (ikincisi doğrudan test farkı); raporda **−0,012** kullanın, aralıklar aynıdır.

## 7. Sonuç

- **Seçilen model:** LightGBM (CV PR-AUC 0,225 ± 0,030; rastgele ≈ 0,087). Seçim CV / OOF ile yapıldı, test kullanılmadı
- **Test:** 63 / 77 yakalandı (recall 0,818), 374 / 804 yanlış alarm, precision 0,144, PR-AUC 0,248, ROC-AUC 0,768
- **Sınır 1:** 7 model bir std içinde; üstünlük gösterilemedi
- **Sınır 2:** Modellerin önceki sürümleri de aynı testte ölçüldü; test "hiç görülmemiş" sayılmaz
- **Sınır 3:** XGBoost'un CV'si işletim sistemine göre değişti (macOS 0,221, Windows 0,215)
- **Sınır 4:** Tek kohort, 383 inme; skor kalibre olasılık değildir, klinikte denenmedi
- **Kaynak:** `notebooks/09_model_comparison.ipynb` bölüm 10-11, `README.md`
