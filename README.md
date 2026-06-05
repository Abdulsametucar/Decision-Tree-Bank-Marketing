# 🏦 Bank Marketing - Decision Tree Sınıflandırma Modeli

<div align="center">

![Python](https://img.shields.io/badge/Python-3.11-3776ab?style=flat-square&logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?style=flat-square&logo=scikit-learn)
![Pandas](https://img.shields.io/badge/Pandas-2.x-150458?style=flat-square&logo=pandas)
![matplotlib](https://img.shields.io/badge/matplotlib-3.x-11557c?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen?style=flat-square)

**Pazarlama kampanyalarının verimliliğini artırmak için Karar Ağacı tabanlı müşteri segmentasyon ve tahmin modeli**

[Proje Hakkında](#-proje-hakkında) • [Kurulum](#-kurulum-ve-kullanım) • [Sonuçlar](#-model-performansı) • [İş Etkisi](#-iş-dünyası-etkisi)

</div>

---

## 📋 Giriş

Bu proje, **Portekiz'deki bir bankacılık kurumunun telemarketing kampanyaları** verilerini analiz ederek, müşterilerin vadeli mevduat hesabına abone olup olmayacağını tahmin eden bir **Decision Tree (Karar Ağacı) Sınıflandırma Modeli** geliştirmektedir.

Veri seti UCI Machine Learning Repository'den alınmış olup **45,211 kayıt** ve **17 öznitelik** içermektedir. Model, pazarlama ekibinin kısıtlı kaynakları doğru müşteri segmentlerine yönlendirmesine yardımcı olarak:
- ✅ Operasyonel maliyetleri azaltır
- ✅ Kampanya dönüşüm oranlarını artırır
- ✅ Müşteri memnuniyetini korur

---

## 🎥 Proje Videosu

Projenin detaylı anlatımını, kod incelemesini ve model sonuçlarını içeren videoya [buradan](https://youtu.be/5dtcdfozrVI) ulaşabilirsiniz.

---

## 🚀 Kurulum ve Kullanım

### Ön Gereksinimler
- **Python 3.11+**
- **pip** (Python paket yöneticisi)

### Adım 1: Projeyi Klonlayın
```bash
git clone https://github.com/Abdulsametucar/Decision-Tree-Bank-Marketing.git
cd Decision-Tree-Bank-Marketing
```

### Adım 2: Sanal Ortam Oluşturun (Opsiyonel ama Önerilir)
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### Adım 3: Gerekli Kütüphaneleri Yükleyin
```bash
pip install -r requirements.txt
```

**requirements.txt dosyası:**
```
pandas==2.0.0
numpy==1.24.0
scikit-learn==1.3.0
matplotlib==3.7.0
seaborn==0.12.0
```

### Adım 4: Modeli Çalıştırın
```bash
python decision_tree_analysis.py
```

### Çıktılar
Kod çalıştırıldıktan sonra aşağıdaki görseller ve loglar otomatik olarak oluşturulacaktır:
- 📊 Karmaşıklık Matrisi (Confusion Matrix)
- 📈 Öznitelik Önem Dereceleri (Feature Importance)
- 📉 ROC Eğrisi ve AUC Değeri
- 🌳 Karar Ağacı Görselleştirmesi (tam ve basitleştirilmiş)

---

## 📊 Proje Detayları

### Veri Seti Özellikleri

| Özellik | Değer |
|---------|-------|
| **Gözlem Sayısı** | 45,211 kayıt |
| **Öznitelik Sayısı** | 16 bağımsız + 1 hedef = 17 |
| **Sayısal Değişkenler** | 7 adet |
| **Kategorik Değişkenler** | 10 adet |
| **Eksik Değerler** | Yok (0) |
| **Dosya Formatı** | CSV (ayraç: `;`) |

### Sınıf Dengesizliği ⚠️

Hedef değişken (y) ciddi bir sınıf dengesizliğine sahiptir:

| Sınıf | Kayıt Sayısı | Oran |
|-------|-------------|------|
| **Hayır (No)** | 39,922 | %88.3 |
| **Evet (Yes)** | 5,289 | %11.7 |

Bu dengesizlik modelin azınlık sınıfını (pozitif sınıf) öğrenmesini zorlaştırmakta ve özellikle **Recall** metriğini olumsuz etkilemektedir.

### Özniteliklerin Açıklaması

| Öznitelik | Tür | Açıklama |
|-----------|-----|----------|
| age | Sayısal | Müşterinin yaşı |
| job | Kategorik | Meslek türü |
| marital | Kategorik | Medeni durum |
| education | Kategorik | Eğitim düzeyi |
| default | Kategorik | Kredi temerrüdü var mı? |
| balance | Sayısal | Yıllık ortalama bakiye (Euro) |
| housing | Kategorik | Konut kredisi var mı? |
| loan | Kategorik | Bireysel kredi var mı? |
| contact | Kategorik | İletişim türü |
| day | Sayısal | Son iletişim günü (ayın kaçıncı günü) |
| month | Kategorik | Son iletişim ayı |
| duration | Sayısal | Son görüşme süresi (saniye) |
| campaign | Sayısal | Bu kampanyada yapılan iletişim sayısı |
| pdays | Sayısal | Önceki kampanyadan bu yana geçen gün sayısı |
| previous | Sayısal | Önceki kampanyadaki toplam iletişim sayısı |
| poutcome | Kategorik | Önceki kampanyanın sonucu |
| **y (Hedef)** | **Kategorik** | **Vadeli mevduata abone oldu mu?** |

---

## 📈 Model Performansı

### Model Konfigürasyonu

Aşırı öğrenmeyi (overfitting) önlemek için modele aşağıdaki hiperparametreler uygulanmıştır:

```python
DecisionTreeClassifier(
    max_depth=10,              # Maksimum ağaç derinliği
    min_samples_split=20,      # Bölünme için minimum örnek sayısı
    min_samples_leaf=10,       # Yaprak düğümde minimum örnek sayısı
    random_state=42            # Tekrar üretilebilirlik
)
```

**Ağacın İstatistikleri:**
- 🌳 Gerçek derinlik: **10**
- 📍 Toplam düğüm sayısı: **717**
- 🎯 Eğitim seti: **36,168 kayıt** (%80)
- 🧪 Test seti: **9,043 kayıt** (%20)

### Performans Metrikleri Özet

| Metrik | Değer | Yüzde | Formül |
|--------|-------|-------|--------|
| **Accuracy** (Doğruluk) | 0.8975 | %89.75 | (TP+TN)/(TP+TN+FP+FN) |
| **Recall** (Duyarlılık) | 0.4234 | %42.34 | TP / (TP+FN) |
| **Specificity** (Özgüllük) | 0.9603 | %96.03 | TN / (TN+FP) |
| **Precision** (Kesinlik) | 0.5856 | %58.56 | TP / (TP+FP) |
| **F1-Score** | 0.4915 | %49.15 | 2*(Precision×Recall)/(Precision+Recall) |
| **ROC-AUC** | 0.8721 | %87.21 | ROC Eğrisi Alanı |

### Metriklerin Yorumlanması

🔹 **Accuracy (%89.75)**: Model, test setindeki tahminlerin yaklaşık %90'ını doğru sınıflandırmaktadır. Ancak bu değer sınıf dengesizliği nedeniyle yanıltıcı olabilir.

🔹 **Recall (%42.34)**: Gerçekten vadeli mevduata abone olan müşterilerin yalnızca %42'si doğru tespit edilmiştir. Bu düşük değer, modelin önemli sayıda potansiyel abonesini kaçırdığını göstermektedir.

🔹 **Precision (%58.56)**: Model "abone olacak" olarak tahmin ettiği müşterilerin %59'u gerçekten abone olmuştur. Kampanya ekibi modelin önerdiği müşterileri aradığında makul bir başarı oranı elde edebilecektir.

🔹 **ROC-AUC (0.8721)**: **"İyi ayrım gücü"** kategorisine girmektedir. Model, pozitif ve negatif sınıfları anlamlı bir şekilde ayırt edebilmektedir. AUC, sınıf dengesizliğinden etkilenmediği için Accuracy'ye kıyasla daha güvenilir bir göstergedir.

---

## 🎯 Öznitelik Önemi (Feature Importance)

**En belirleyici özellikler:**

| Sıra | Öznitelik | Açıklama | Önem Skoru | Yüzde |
|------|-----------|----------|-----------|-------|
| 1️⃣ | **duration** | Görüşme süresi (saniye) | 0.4601 | **%46.01** |
| 2️⃣ | **month** | İletişim ayı | 0.1097 | %10.97 |
| 3️⃣ | **poutcome** | Önceki kampanya sonucu | 0.1049 | %10.49 |
| 4️⃣ | **pdays** | Son iletişimden geçen gün | 0.0762 | %7.62 |
| 5️⃣ | **age** | Müşteri yaşı | 0.0737 | %7.37 |

### Açıklama ve İçgörüler

💡 **Duration (%46.01) - En Kritik Özellik**
- Telefon görüşme süresi, modelin en güçlü karar kriteri olmuştur
- Uzun süreli görüşmeler, müşterinin ürüne ilgi gösterdiğinin güçlü bir göstergesidir
- ⚠️ **Not:** Bu özellik kampanya öncesinde bilinemez; gerçek zamanlı tahmin modellerinde dikkatli kullanılmalıdır

💡 **Month (%10.97) - Mevsimsel Etki**
- Kampanyanın yapıldığı ay ikinci en önemli faktördür
- Belirli aylar (Mart, Eylül, Ekim, Aralık) vadeli mevduat aboneliği için daha elverişli dönemlerdir
- Bu bulgu, mevsimsel kampanya planlamasının önemini vurgular

💡 **Poutcome (%10.49) - Geçmiş Davranış**
- Müşterinin önceki kampanyadaki sonucu, mevcut tepkisini güçlü bir şekilde etkiler
- Geçmişte olumlu yanıt vermiş müşteriler tekrar olumlu yanıt verme eğilimindedir
- CRM sistemleri bu veriye dayalı müşteri segmentasyonunu yapabilir

---

## 💼 İş Dünyası Etkisi

### Karmaşıklık Matrisi (Confusion Matrix) İş Perspektifi

| | **Tahmin: Hayır** | **Tahmin: Evet** |
|---|---|---|
| **Gerçek: Hayır** | **TN = 7,668** | FP = 317 |
| **Gerçek: Evet** | **FN = 610** ⚠️ | **TP = 448** ✅ |

### Maliyet Analizi

| Durum | Sayı | Maliyet | Açıklama |
|-------|------|--------|----------|
| ✅ **Doğru Pozitifleri** (TP) | 448 | **Gelir** | Model tarafından başarıyla hedeflenen aboneler |
| ❌ **Yanlış Pozitifleri** (FP) | 317 | **Düşük Maliyet** | Gereksiz görüşme yapılan müşteriler |
| ⚠️ **Yanlış Negatifleri** (FN) | 610 | **YÜKSEk FIRSATLARI MALİYETİ** | Kaçırılan potansiyel müşteriler |
| ✅ **Doğru Negatifleri** (TN) | 7,668 | **Maliyet Tasarrufu** | Gereksiz aramaları engellenen müşteriler |

### Önemli Bulgular

🔴 **Kritik Sorun: Yüksek False Negative Oranı**
- 610 potansiyel müşteri kaçırılmıştır
- Bu, bankacılık açısından **EN MALİYETLİ hata türüdür** (fırsat maliyeti)
- 1,058 gerçek pozitif müşteriden yalnızca 448'i (%42) yakalanmıştır

✅ **Olumlu Yön: Düşük False Positive Oranı**
- Sadece 317 gereksiz görüşme yapılmıştır
- Operasyonel maliyet tasarrufu sağlanmıştır

🎯 **Öneriler**

1. **Recall'u Artırmak** (FN azaltmak için):
   - SMOTE (Synthetic Minority Over-sampling Technique) uygulanabilir
   - `class_weight='balanced'` kullanılabilir
   - Karar eşiğini (decision threshold) düşürebilir

2. **Precision-Recall Dengesi**:
   - İş gereksinimlerine göre optimal eşik değeri belirlenebilir
   - Fırsat maliyetine vs. operasyonel maliyete göre tercih yapılabilir

3. **Model Iyileştirmesi**:
   - Ensemble yöntemleri (Random Forest, Gradient Boosting) denenebilir
   - Hiperparametre tuning (Grid Search, Random Search) uygulanabilir

---

## 📁 Çıktılar ve Görseller

Kod çalıştırıldıktan sonra aşağıdaki görseller otomatik olarak oluşturulur:

### 1️⃣ Karmaşıklık Matrisi (Confusion Matrix)
![Confusion Matrix](01_confusion_matrix.png)

**Açıklama:** Modelin tahminlerinin, gerçek değerlere karşı dağılımını gösteren ısı haritası. TN (Doğru Negatif) ve TP (Doğru Pozitif) değerlerinin yüksek olması istenir.

---

### 2️⃣ Öznitelik Önem Dereceleri (Feature Importance)
![Feature Importance](02_feature_importance.png)

**Açıklama:** Her özniteliğin modelin karar verme sürecine olan katkısını gösteren çubuk grafik. `duration` %46'lık oran ile açık ara en önemli özellik olmuştur.

---

### 3️⃣ ROC Eğrisi ve AUC Değeri (ROC Curve)
![ROC Curve](03_roc_curve.png)

**Açıklama:** Modelin farklı eşik değerlerinde True Positive Rate (TPR) ile False Positive Rate (FPR) arasındaki ilişkisini gösterir. AUC = 0.8721, modelin "iyi ayrım gücüne" sahip olduğunu göstermektedir.

---

### 4️⃣ Karar Ağacı Yapısı (Basitleştirilmiş - İlk 4 Seviye)
![Decision Tree](04_decision_tree_simplified.png)

**Açıklama:** Karar ağacının okunabilir bir kısmını gösteren görselleştirme. Her düğüm, bir karar kuralını, Gini değerini ve sınıf dağılımını içermektedir.

---

### Tüm Çıktılar

```
📦 Proje Dizini
 ┣ 📄 decision_tree_analysis.py        # Ana analiz kodu
 ┣ 📊 bank-full.csv                    # Veri seti
 ┣ 📄 README.md                        # Bu dosya
 ┗ 📊 Çıktı Görselleri/
   ┣ 01_confusion_matrix.png           # Karmaşıklık matrisi
   ┣ 02_feature_importance.png         # Öznitelik önemleri
   ┣ 03_roc_curve.png                  # ROC eğrisi
   ┣ 04_decision_tree_full.png         # Tam karar ağacı
   ┗ 04_decision_tree_simplified.png   # Basitleştirilmiş ağaç
```

---

## 🛠️ Teknolojiler ve Kütüphaneler

| Teknoloji | Versiyon | Kullanım Amacı |
|-----------|---------|-----------------|
| **Python** | 3.11+ | Programlama dili |
| **pandas** | 2.x | Veri okuma, işleme ve manipülasyon |
| **NumPy** | 1.x | Sayısal hesaplamalar |
| **scikit-learn** | 1.x | Decision Tree, metrikler ve model değerlendirmesi |
| **matplotlib** | 3.x | Grafik ve görselleştirme |
| **seaborn** | 0.12+ | İstatistiksel görselleştirme (ısı haritaları) |

---

## 📚 Kaynaklar

### Akademik Yayınlar
- [1] Breiman, L., Friedman, J., Stone, C. J., & Olshen, R. A. (1984). *Classification and Regression Trees*. CRC Press.
- [2] Han, J., Pei, J., & Kamber, M. (2011). *Data Mining: Concepts and Techniques* (3rd ed.). Morgan Kaufmann.
- [3] **Moro, S., Cortez, P., & Rita, P. (2014).** *A data-driven approach to predict the success of bank telemarketing*. Decision Support Systems, 62, 22-31.
  - 🔗 https://doi.org/10.1016/j.dss.2014.03.001

### Veri Seti
- **UCI Machine Learning Repository** - Bank Marketing Dataset
  - 🔗 https://archive.ics.uci.edu/ml/datasets/Bank+Marketing
- **Kaggle** - Bank Marketing Dataset
  - 🔗 https://www.kaggle.com/datasets/janiobachmann/bank-marketing-dataset

### Kütüphane Belgeleri
- [4] Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., ... & Duchesnay, E. (2011). *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 12, 2825-2830.
- [5] McKinney, W. (2010). *Data Structures for Statistical Computing in Python*. Proceedings of the 9th Python in Science Conference, 51-56.
- [6] Hunter, J. D. (2007). *Matplotlib: A 2D Graphics Environment*. Computing in Science & Engineering, 9(3), 90-95.

---

## 👨‍💻 Geliştirici

**Abdulsamet UÇAR**
- 📧 E-posta: [GitHub Profil](https://github.com/Abdulsametucar)
- 🎓 Bursa Teknik Üniversitesi - Bilgisayar Mühendisliği
- 📝 Proje: BLM0463 - Veri Madenciliğine Giriş (2025-2026)

---

## 📜 Lisans

Bu proje **MIT Lisansı** altında yayımlanmıştır. Detaylar için [LICENSE](LICENSE) dosyasına bakınız.

---

<div align="center">

**⭐ Bu projeyi beğendiyseniz, lütfen yıldız verin!**

Sorularınız veya önerileriniz için [Issues](https://github.com/Abdulsametucar/Decision-Tree-Bank-Marketing/issues) bölümünü kullanabilirsiniz.

</div>
