# ============================================================================
# BANK MARKETING VERİ SETİ - KARAR AĞACI SINIFLANDIRMA MODELI
# ============================================================================
# Bu kod, Bank Marketing veri setini kullanarak Decision Tree sınıflandırma
# modeli oluşturmakta ve kapsamlı değerlendirme yapılmaktadır.
# ============================================================================

# Kütüphanelerin import edilmesi
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    roc_auc_score
)
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# ADIM 1: VERİ HAZIRLAMASI (DATA PREPROCESSING)
# ============================================================================

print("="*80)
print("ADIM 1: VERİ HAZIRLAMASI")
print("="*80)

# CSV dosyasını yükle
print("\n1.1. Veri seti yükleniyor...")
df = pd.read_csv('bank-full.csv', sep=';')  # Bank veri setinde delimiter ';' kullanılıyor

# Veri setinin temel bilgisini göster
print(f"\nVeri seti şekli (satır, sütun): {df.shape}")
print("\nİlk 5 satır:")
print(df.head())

# Veri türlerini göster
print("\nVeri türleri:")
print(df.dtypes)

# Eksik değer kontrolü
print("\n1.2. Eksik değer kontrolü yapılıyor...")
eksik_degerler = df.isnull().sum()
print(f"Eksik değerler:\n{eksik_degerler}")

if eksik_degerler.sum() == 0:
    print("✓ Eksik değer yok - Veri seti temiz!")
else:
    print("⚠ Eksik değerler bulunmaktadır!")
    df = df.dropna()  # Eksik değerleri kaldır

# ============================================================================
# KATEGORIK DEĞİŞKENLERİN DÖNÜŞTÜRÜLMESI
# ============================================================================

print("\n1.3. Kategorik değişkenler sayısal değerlere dönüştürülüyor...")

# Kategorik sütunları belirleme
kategorik_sutunlar = df.select_dtypes(include=['object']).columns.tolist()
print(f"\nKategorik sütunlar: {kategorik_sutunlar}")

# Label Encoding uygula
label_encoders = {}
for sutun in kategorik_sutunlar:
    le = LabelEncoder()
    df[sutun] = le.fit_transform(df[sutun].astype(str))
    label_encoders[sutun] = le
    print(f"  ✓ '{sutun}' sütunu kodlandı")

print("\nDönüştürülen veri seti:")
print(df.head())

# ============================================================================
# VERİ SETİNİ BÖLME (TRAIN-TEST SPLIT)
# ============================================================================

print("\n1.4. Veri seti bağımlı ve bağımsız değişkenlere ayrılıyor...")

# Hedef değişkeni belirleme (y)
# Bank veri setinde hedef değişken 'y' sütunudur (evet/hayır)
hedef_degisken = 'y'

# X (bağımsız değişkenler) ve y (bağımlı değişken) olarak ayırma
X = df.drop(columns=[hedef_degisken])
y = df[hedef_degisken]

print(f"✓ Bağımsız değişkenler (X) şekli: {X.shape}")
print(f"✓ Bağımlı değişken (y) şekli: {y.shape}")
print(f"\nHedef değişken dağılımı:\n{y.value_counts()}")
print(f"Oranı:\n{y.value_counts(normalize=True)}")

# Veriyi %80 Train, %20 Test olarak böl
print("\n1.5. Veri seti eğitim ve test kümelerine bölünüyor...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

print(f"✓ Eğitim seti şekli: {X_train.shape}")
print(f"✓ Test seti şekli: {X_test.shape}")
print(f"✓ Eğitim seti oranı: %{(len(X_train)/(len(X_train)+len(X_test)))*100:.1f}")
print(f"✓ Test seti oranı: %{(len(X_test)/(len(X_train)+len(X_test)))*100:.1f}")

# ============================================================================
# ADIM 2: KARAR AĞACI MODELİ (MODELING)
# ============================================================================

print("\n" + "="*80)
print("ADIM 2: KARAR AĞACI MODELİ OLUŞTURULMASI VE EĞİTİMİ")
print("="*80)

print("\n2.1. DecisionTreeClassifier modeli oluşturuluyor...")

# Decision Tree modeli oluşturma (Overfitting'i engellemek için max_depth sınırlandırıldı)
dt_model = DecisionTreeClassifier(
    max_depth=10,           # Ağacın maksimum derinliği (Overfitting'i önler)
    min_samples_split=20,   # Bir düğümü bölmek için minimum örnek sayısı
    min_samples_leaf=10,    # Bir yaprak düğümde minimum örnek sayısı
    random_state=42         # Tekrar üretilebilirlik için
)

print("✓ Model parametreleri:")
print(f"  - max_depth: 10")
print(f"  - min_samples_split: 20")
print(f"  - min_samples_leaf: 10")

print("\n2.2. Model eğitiliyor (fitting)...")
dt_model.fit(X_train, y_train)
print("✓ Model başarıyla eğitildi!")

# Model ağaç derinliği hakkında bilgi
actual_depth = dt_model.get_depth()
print(f"✓ Ağacın gerçek derinliği: {actual_depth}")
print(f"✓ Ağaçtaki toplam düğüm sayısı: {dt_model.tree_.node_count}")

# ============================================================================
# ADIM 3: TAHMİNLER VE MODEL DEĞERLENDİRMESİ
# ============================================================================

print("\n" + "="*80)
print("ADIM 3: MODEL DEĞERLENDİRME (EVALUATION METRICS)")
print("="*80)

print("\n3.1. Test seti üzerinde tahminler yapılıyor...")

# Test verisi üzerinde tahminler yap
y_pred = dt_model.predict(X_test)

# Olasılık tahminleri (ROC eğrisi için gerekli)
y_pred_proba = dt_model.predict_proba(X_test)[:, 1]

print("✓ Tahminler tamamlandı!")

# ============================================================================
# TEMEL SINIFLANDIRMA METRİKLERİ
# ============================================================================

print("\n3.2. Sınıflandırma Metrikleri Hesaplanıyor...\n")

# Confusion Matrix hesapla
cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()

# 1. ACCURACY (Doğruluk)
accuracy = accuracy_score(y_test, y_pred)
print(f"📊 ACCURACY (Doğruluk):")
print(f"   Tanım: Tüm tahminlerin ne kadarının doğru olduğunu gösteren ölçüttür.")
print(f"   Değer: {accuracy:.4f}")
print(f"   Yüzde: %{accuracy*100:.2f}")
print(f"   Formül: (TP + TN) / (TP + TN + FP + FN)")

# 2. SENSITIVITY / RECALL (Duyarlılık)
sensitivity = recall_score(y_test, y_pred)
print(f"\n📊 SENSITIVITY / RECALL (Duyarlılık):")
print(f"   Tanım: Gerçek pozitiflerden kaçının doğru tahmin edildiğini gösterir.")
print(f"   Değer: {sensitivity:.4f}")
print(f"   Yüzde: %{sensitivity*100:.2f}")
print(f"   Formül: TP / (TP + FN)")

# 3. SPECIFICITY (Özgüllük)
specificity = tn / (tn + fp)
print(f"\n📊 SPECIFICITY (Özgüllük):")
print(f"   Tanım: Gerçek negatiflerden kaçının doğru tahmin edildiğini gösterir.")
print(f"   Değer: {specificity:.4f}")
print(f"   Yüzde: %{specificity*100:.2f}")
print(f"   Formül: TN / (TN + FP)")

# 4. F1-SCORE (F-ölçütü)
f1 = f1_score(y_test, y_pred)
print(f"\n📊 F1-SCORE (F-ölçütü):")
print(f"   Tanım: Precision ve Recall'un harmonik ortalamasıdır.")
print(f"   Değer: {f1:.4f}")
print(f"   Yüzde: %{f1*100:.2f}")
print(f"   Formül: 2 * (Precision * Recall) / (Precision + Recall)")

# 5. PRECISION (Kesinlik)
precision = tp / (tp + fp) if (tp + fp) > 0 else 0
print(f"\n📊 PRECISION (Kesinlik):")
print(f"   Tanım: Pozitif olarak tahmin edilenlerin ne kadarının gerçekten pozitif olduğunu gösterir.")
print(f"   Değer: {precision:.4f}")
print(f"   Yüzde: %{precision*100:.2f}")
print(f"   Formül: TP / (TP + FP)")

# 6. ROC-AUC SCORE
roc_auc = roc_auc_score(y_test, y_pred_proba)
print(f"\n📊 ROC-AUC SCORE:")
print(f"   Tanım: ROC eğrisinin altındaki alanı gösteren 0-1 arasında bir değerdir.")
print(f"   Değer: {roc_auc:.4f}")
print(f"   Yüzde: %{roc_auc*100:.2f}")
print(f"   Not: 1'e yaklaştıkça model daha iyidir (0.5 = rastgele tahmin)")

# ============================================================================
# CONFUSION MATRIX VE DETAYLI SINIF RAPORU
# ============================================================================

print("\n3.3. Confusion Matrix (Karmaşıklık Matrisi):\n")
print("     Tahmin Negatif  Tahmin Pozitif")
print(f"Gerçek Negatif  {tn:^20d}  {fp:^20d}")
print(f"Gerçek Pozitif  {fn:^20d}  {tp:^20d}")
print("\nMatris şekli (numpy array):")
print(cm)

# Özet bilgi
print("\nKarmaşıklık Matrisi Hücreleri:")
print(f"  TN (True Negatives): {tn} - Doğru negatif tahminler")
print(f"  FP (False Positives): {fp} - Yanlış pozitif tahminler (Tip I Hata)")
print(f"  FN (False Negatives): {fn} - Yanlış negatif tahminler (Tip II Hata)")
print(f"  TP (True Positives): {tp} - Doğru pozitif tahminler")

# Classification Report
print("\n3.4. Sınıf Bazında Detaylı Rapor (Classification Report):\n")
print(classification_report(y_test, y_pred, target_names=['Sınıf 0 (Hayır)', 'Sınıf 1 (Evet)']))

# ============================================================================
# ADIM 4: GÖRSELLEŞTİRMELER
# ============================================================================

print("\n" + "="*80)
print("ADIM 4: GÖRSELLEŞTİRMELER (VISUALIZATION)")
print("="*80)

# Görselleştirme ayarları
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# 1. CONFUSION MATRIX HEATMAP
print("\n4.1. Karmaşıklık Matrisi Isı Haritası çiziliyor...")

fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(
    cm,
    annot=True,           # Hücrelere değer yaz
    fmt='d',              # Integer formatı
    cmap='Blues',         # Renk şeması
    cbar_kws={'label': 'Sayı'},
    ax=ax,
    square=True,
    linewidths=2,
    linecolor='black'
)
ax.set_xlabel('Tahmin Edilen Sınıf', fontsize=12, fontweight='bold')
ax.set_ylabel('Gerçek Sınıf', fontsize=12, fontweight='bold')
ax.set_title('Confusion Matrix (Karmaşıklık Matrisi)', fontsize=14, fontweight='bold', pad=20)
ax.set_xticklabels(['Negatif (0)', 'Pozitif (1)'])
ax.set_yticklabels(['Negatif (0)', 'Pozitif (1)'])

# Açıklama metni ekle
textstr = f'Accuracy: %{accuracy*100:.2f}\nF1-Score: {f1:.4f}'
props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
ax.text(0.98, 0.02, textstr, transform=ax.transAxes, fontsize=10,
        verticalalignment='bottom', horizontalalignment='right', bbox=props)

plt.tight_layout()
plt.savefig('01_confusion_matrix.png', dpi=300, bbox_inches='tight')
print("✓ '01_confusion_matrix.png' kaydedildi")
plt.show()

# ============================================================================
# 2. FEATURE IMPORTANCE (ÖZELLİK ÖNEMİ)
# ============================================================================

print("\n4.2. Özellik Önem Dereceleri grafiği çiziliyor...")

# Feature importance'ı al
feature_importance = dt_model.feature_importances_
feature_names = X.columns
feature_importance_df = pd.DataFrame({
    'Özellik': feature_names,
    'Önem': feature_importance
}).sort_values('Önem', ascending=False)

print("\nÖzellik Önem Dereceleri (Feature Importance):")
print(feature_importance_df.to_string(index=False))

# Grafik çiz
fig, ax = plt.subplots(figsize=(10, 6))
colors = plt.cm.viridis(np.linspace(0, 1, len(feature_importance_df)))
bars = ax.barh(
    feature_importance_df['Özellik'],
    feature_importance_df['Önem'],
    color=colors,
    edgecolor='black',
    linewidth=1.5
)

ax.set_xlabel('Önem Derecesi (Importance)', fontsize=12, fontweight='bold')
ax.set_ylabel('Özellikler', fontsize=12, fontweight='bold')
ax.set_title('Karar Ağacı - Özellik Önem Dereceleri', fontsize=14, fontweight='bold', pad=20)
ax.invert_yaxis()

# Değerleri barların üzerine yaz
for i, (value, name) in enumerate(zip(feature_importance_df['Önem'], feature_importance_df['Özellik'])):
    ax.text(value, i, f' {value:.4f}', va='center', fontweight='bold')

plt.tight_layout()
plt.savefig('02_feature_importance.png', dpi=300, bbox_inches='tight')
print("✓ '02_feature_importance.png' kaydedildi")
plt.show()

# ============================================================================
# 3. ROC CURVE (ROC EĞRİSİ)
# ============================================================================

print("\n4.3. ROC Eğrisi çiziliyor...")

# ROC eğrisi hesapla
fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
roc_auc_value = auc(fpr, tpr)

# Grafik çiz
fig, ax = plt.subplots(figsize=(9, 8))

# ROC eğrisi
ax.plot(
    fpr, tpr,
    color='#1f77b4',
    lw=3,
    label=f'ROC Eğrisi (AUC = {roc_auc_value:.4f})',
    marker='o',
    markersize=4,
    markevery=10
)

# Diagonal çizgi (rastgele sınıflandırıcı)
ax.plot([0, 1], [0, 1], 'k--', lw=2, label='Rastgele Sınıflandırıcı (AUC = 0.5000)')

# Grafik ayarları
ax.set_xlim([-0.02, 1.02])
ax.set_ylim([-0.02, 1.02])
ax.set_xlabel('False Positive Rate (Yanlış Pozitif Oranı)', fontsize=12, fontweight='bold')
ax.set_ylabel('True Positive Rate (Doğru Pozitif Oranı)', fontsize=12, fontweight='bold')
ax.set_title('ROC Eğrisi (Receiver Operating Characteristic Curve)', fontsize=14, fontweight='bold', pad=20)
ax.legend(loc="lower right", fontsize=11, frameon=True, shadow=True)
ax.grid(True, alpha=0.3)

# Anotasyon
textstr = f'AUC Değeri: {roc_auc_value:.4f}\n(1.0 mükemmel, 0.5 rastgele)'
props = dict(boxstyle='round', facecolor='lightyellow', alpha=0.8)
ax.text(0.5, 0.2, textstr, transform=ax.transAxes, fontsize=11,
        verticalalignment='top', bbox=props, horizontalalignment='center')

plt.tight_layout()
plt.savefig('03_roc_curve.png', dpi=300, bbox_inches='tight')
print("✓ '03_roc_curve.png' kaydedildi")
plt.show()

# ============================================================================
# 4. DECISION TREE VİZÜALİZASYONU
# ============================================================================

print("\n4.4. Karar Ağacı yapısı çiziliyor...")

# Ağacı çiz (tam ağacı görmek için)
fig, ax = plt.subplots(figsize=(25, 15))
plot_tree(
    dt_model,
    feature_names=feature_names.tolist(),
    class_names=['Hayır (0)', 'Evet (1)'],
    filled=True,
    rounded=True,
    fontsize=10,
    ax=ax,
    proportion=True  # Oranları göster
)
plt.title('Karar Ağacı Yapısı (Decision Tree Structure)', fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('04_decision_tree_full.png', dpi=300, bbox_inches='tight')
print("✓ '04_decision_tree_full.png' kaydedildi")
plt.show()

# Daha basit bir ağaç (max_depth=4 ile sınırlandırılmış, daha okunabilir)
print("\n4.5. Basitleştirilmiş Karar Ağacı (depth=4) çiziliyor...")

fig, ax = plt.subplots(figsize=(20, 12))
plot_tree(
    dt_model,
    feature_names=feature_names.tolist(),
    class_names=['Hayır (0)', 'Evet (1)'],
    filled=True,
    rounded=True,
    fontsize=9,
    ax=ax,
    max_depth=4,  # Sadece ilk 4 seviyeyi göster (daha okunabilir)
    proportion=True
)
plt.title('Karar Ağacı - Basitleştirilmiş Görünüm (Depth ≤ 4)', fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('04_decision_tree_simplified.png', dpi=300, bbox_inches='tight')
print("✓ '04_decision_tree_simplified.png' kaydedildi")
plt.show()

# ============================================================================
# EKLEME: MODEL PERFORMANS ÖZETİ
# ============================================================================

print("\n" + "="*80)
print("ÖZET: MODEL PERFORMANS ANALİZİ")
print("="*80)

print("\n📈 Başlıca Sonuçlar:")
print(f"  • Doğruluk (Accuracy):     %{accuracy*100:6.2f}")
print(f"  • Duyarlılık (Recall):     %{sensitivity*100:6.2f}")
print(f"  • Özgüllük (Specificity):  %{specificity*100:6.2f}")
print(f"  • Kesinlik (Precision):    %{precision*100:6.2f}")
print(f"  • F1-Skoru:                {f1:6.4f}")
print(f"  • ROC-AUC:                 {roc_auc_value:6.4f}")

print("\n💾 Kaydedilen Görseller:")
print("  1. 01_confusion_matrix.png - Karmaşıklık matrisi ısı haritası")
print("  2. 02_feature_importance.png - Özellik önem dereceleri")
print("  3. 03_roc_curve.png - ROC eğrisi ve AUC değeri")
print("  4. 04_decision_tree_full.png - Tam karar ağacı")
print("  5. 04_decision_tree_simplified.png - Basitleştirilmiş karar ağacı")

print("\n" + "="*80)
print("✓ PROJE BAŞARIYLA TAMAMLANDI")
print("="*80)
