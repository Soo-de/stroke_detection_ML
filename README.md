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
  küçük; yine de izlemiyoruz, her eşikte kaç yanlış alarmın karşılığında kaç vaka yakalandığını tablo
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
models/      eğitilmiş en iyi parametreli modeller (.joblib)
RESULTS_*.md model gruplarının ölçüm kayıtları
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

<!-- final results filled after the final run -->
