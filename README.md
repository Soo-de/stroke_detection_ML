# Stroke Detection

Makine Öğrenmesi dersi proje ödevi. Rutin sağlık kontrolünde ölçülen değerlerden
(yaş, tansiyon, kolesterol, diyabet, sigara, vücut kitle indeksi gibi) bir kişinin ileride inme geçirme
riskini tahmin eden sınıflandırma modelleri kuruyor, farklı modelleri karşılaştırıyor ve modellerin
kararlarını açıklanabilir yapay zeka ile yorumluyoruz.

## Neden inme?

İnme tek bir nedene bağlanamayan bir hastalık. Tansiyon, kolesterol, diyabet, kalp hastalığı, sigara,
yaş gibi risk faktörleri biliniyor; ama bunların bir kişide nasıl bir araya geldiği ve hangisinin ne
kadar ağırlık taşıdığı kişiden kişiye değişiyor. Yaşlı ve tansiyonu yüksek herkes inme geçirmiyor,
belirgin bir risk faktörü olmayan biri geçirebiliyor.

Bu yüzden şu soruyu soruyoruz: **Rutin olarak bilinen değerlerin birlikte örüntüsünden, bir kişinin
inme riski hakkında bir çıkarım yapabilir miyiz ve model bu çıkarımı hangi değerlere dayandırıyor?**

Problemin iki zorluğu projenin yönünü belirliyor:

- **Kaçırmak pahalı.** İnme vakaları veride azınlıkta. Herkese "inme yok" diyen bir model yüksek
  doğruluk alır ama hiçbir vakayı yakalamaz. Bu yüzden başarıyı doğrulukla değil, vakaları
  ne kadar yakaladığımızla ve bunun kaç yanlış alarma mal olduğuyla ölçüyoruz.
- **Gerekçesiz karar tıpta işe yaramaz.** "Risklisin" diyen bir modelin nedenini de söyleyebilmesi
  gerekiyor. Açıklanabilir yapay zeka bu projede bir ek değil, sorunun yarısı.

## Kimin için?

Rutin sağlık kontrolü yapan hekimler için: aile hekimliği, hastane check-up birimleri ve dahiliye
poliklinikleri. Model yalnızca kontrolde zaten ölçülen değerleri kullanır, ek tetkik ya da ek maliyet
gerektirmez. Riskli çıkan kişi ileri tetkike veya önleyici takibe yönlendirilir; hekim, modelin bu
kişiyi neden riskli bulduğunu açıklanabilir yapay zeka çıktısından görür.

## Neden recall ve açıklanabilirlik?

Modelin çıktısı bir tanı değil, bir işaret: riskli çıkan kişi için hekim ek tetkik ister ya da önleyici
takip başlatır. Bu yüzden iki hata aynı ağırlıkta değil.

- **Kaçırılan vaka** (riskli biri "risksiz" çıkar) en pahalı hata: o kişi takibe hiç alınmaz. Bunu
  azaltmak için başarıyı recall ile ölçüyor, karar eşiğini önceden belirlenen bir recall hedefine göre
  seçiyoruz.
- **Yanlış alarm** (risksiz biri "riskli" çıkar) bir ek kontrol demek. Bedeli var ama kaçırmaktan
  küçük; yine de izliyoruz, her eşikte kaç yanlış alarmın karşılığında kaç vaka yakalandığını tablo
  olarak veriyoruz.
- **Açıklanabilirlik:** hekim modelin kararını gerekçesiyle görmek ister. Her modelde SHAP ve LIME
  ile hangi değerlerin riski artırdığı gösterilir; bu, hem hekimin güvenini hem de modelin makul
  değerlere dayanıp dayanmadığının denetimini sağlar.

## Veri

Framingham Kalp Çalışması: [Kaggle, shreyjain601/framingham-heart-study](https://www.kaggle.com/datasets/shreyjain601/framingham-heart-study).
Veri repoda tutulmaz (`data/` klasörü `.gitignore`'dadır); `01_data_preprocessing` notebook'u veriyi
`kagglehub` ile indirir, temizler ve `data/` altına `train.csv` ile `test.csv` olarak yazar.

## Akış

```
01 veri ön işleme ──► 02 özellik mühendisliği + dengeleme ──┐
01b keşifsel analiz, özellik seçimi                         │
03 metrik ve değerlendirme protokolü ───────────────────────┤
04 açıklanabilirlik (SHAP, LIME)                            ▼
                         05–08 modeller (LR, NB, KNN, SVM, DT, RF, XGB, LGBM)
                                                            │
                                                            ▼
                                     09 karşılaştırma ve seçilen model
```

- **01:** sızıntıya yol açan sütunları çıkarır, eksik ve imkânsız değerleri temizler, veriyi eğitim ve
  test olarak ayırır.
- **02:** encoding, ölçekleme, türetilmiş özellikler ve dengeleme (SMOTE ve alternatifleri); her
  seçim ölçümle gerekçelendirilir.
- **03:** metrikler, çapraz doğrulama düzeni, recall hedefi ve eşik yöntemi kararları.
- **05–08:** her model aynı ortak kodla (`src/`) kurulur, hiperparametreleri aynı CV ile aranır, eşik
  eğitim verisinde seçilir, test seti yalnızca en sonda bir kez kullanılır.
- **09:** modellerin aynı ölçütlerle karşılaştırılması ve seçilen modelin gerekçesi.

## Repo yapısı

```
notebooks/   01, 01b, 02, 03, 04, 05–08 (model başına bir notebook), 09
src/         ortak kod: config.py, preprocessing.py, metrics.py, explain.py
data/        train.csv ve test.csv burada oluşur (repoda yok)
figures/     notebook grafikleri ve arama sonuçları (grid_results.csv)
models/      eğitilmiş en iyi parametreli modeller (.joblib; XGBoost için her sistemde açılan xgb.json)
tables/      notebook tabloları (CSV) ve final eşikler (thresholds.csv)
RESULTS_*.md model gruplarının ölçüm kayıtları
REPORT_INDEX.md raporun her bölümü için grafik, tablo ve sayı
results.csv  cv_evaluate çıktıları (repoda yok, çalıştırınca oluşur)
```

## Nasıl çalıştırılır?

1. Python 3.13 ile sanal ortam kurun ve bağımlılıkları yükleyin:

   ```
   python3.13 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

   macOS'ta XGBoost ve LightGBM için OpenMP gerekir: `brew install libomp`.
2. `01_data_preprocessing` veriyi Kaggle'dan indirir; Kaggle erişimi gerekir (`kagglehub` ilk
   kullanımda oturum açmanızı ister ya da `KAGGLE_USERNAME` / `KAGGLE_KEY` ortam değişkenlerini okur).
3. Notebook'ları şu sırayla çalıştırın: `01` → `01b`, `02`, `03` → `05`–`08` → `09`. `04` model
   notebook'larının kullandığı açıklama fonksiyonlarını tanıtır; bağımsız çalıştırılabilir. Notebook'lar
   `notebooks/` klasöründen açılmalıdır (ortak kod `../src` yolundan alınır).

Çıktılar: grafikler `figures/` altına, eğitilmiş modeller `models/` altına, ölçüm özetleri
`RESULTS_*.md` dosyalarına ve `results.csv`'ye yazılır.

## Sonuçlar ve seçilen model

**Seçilen model: LightGBM** (1600 ağaç, `learning_rate=0.002`, `num_leaves=2`, dengeleme yok). Seçim yalnız
eğitim verisindeki 5 katlı CV ile yapıldı: hem en yüksek CV PR-AUC, hem %80 recall'da en az yanlış alarm (OOF).
Test seti seçimde kullanılmadı. Rastgele bir modelin PR-AUC'si yaklaşık 0,087'dir.

| Model | CV PR-AUC | İç içe CV | Yanlış alarm / 1000 (OOF) | Test: yakalanan | Test: yanlış alarm | Test PR-AUC | Test ROC-AUC |
|---|---|---|---|---|---|---|---|
| **LightGBM** | 0,225 ± 0,030 | 0,216 | 426 | 63 / 77 | 374 / 804 | 0,248 | 0,768 |
| Random Forest | 0,221 ± 0,033 | 0,210 | 456 | 67 / 77 | 376 / 804 | 0,237 | 0,766 |
| XGBoost | 0,221 ± 0,027 | 0,215 | 427 | 63 / 77 | 364 / 804 | 0,260 | 0,765 |
| Logistic Regression | 0,208 ± 0,029 | 0,210 | 441 | 54 / 77 | 287 / 804 | 0,232 | 0,750 |
| SVM | 0,206 ± 0,021 | 0,200 | 438 | 64 / 77 | 376 / 804 | 0,272 | 0,767 |
| Naive Bayes | 0,197 ± 0,028 | 0,206 | 471 | 63 / 77 | 399 / 804 | 0,235 | 0,754 |
| KNN | 0,195 ± 0,026 | 0,198 | 453 | 63 / 77 | 374 / 804 | 0,225 | 0,766 |
| Decision Tree | 0,170 ± 0,010 | 0,153 | 479 | 70 / 77 | 447 / 804 | 0,208 | 0,742 |

Test seti: 881 kişi (77 inme, 804 sağlıklı). Her modelin eşiği eğitim verisinde %80 recall'a göre seçildi.

- **LightGBM testte** 77 inmenin 63'ünü yakaladı (recall 0,818; %95 aralık 0,727-0,896), 374 yanlış alarm verdi
  (347-402), PR-AUC 0,248 (0,195-0,340). İşaretlenen yaklaşık her 7 kişiden 1'i inme geçirdi.
- **Üstünlük iddia edilmiyor.** 7 model, en yüksek CV PR-AUC'nin bir standart sapması içinde. Eşleştirilmiş
  bootstrap'ta test PR-AUC farkı yalnız Decision Tree'ye karşı sıfırı dışlıyor. LightGBM, konan kurala göre
  **seçilen** modeldir.
- **Ezber:** LightGBM'de eğitim − CV farkı 0,015, iç içe CV 0,216 ± 0,062; belirgin ezber yok.
- **Model neye bakıyor (SHAP payı):** yaş %51, eşlik eden hastalık sayısı %14, diyastolik tansiyon %8, ortalama
  arter basıncı %8, sistolik tansiyon %7.
- **Sınırlar:** tek kohort, 383 inme. Modellerin önceki sürümleri de aynı test setinde ölçüldü, bu yüzden test "hiç
  görülmemiş" sayılmaz. Skor kalibre edilmiş olasılık değildir; çıktı tanı değil, ileri kontrol önerisidir. Genç ve
  tek risk faktörlü vakalar kaçabiliyor.

Ayrıntı: `notebooks/09_model_comparison.ipynb`. Raporda neyin nerede olduğu: `REPORT_INDEX.md`.
