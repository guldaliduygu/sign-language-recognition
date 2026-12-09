import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
from pathlib import Path

# Proje ana dizinini belirle
BASE_DIR = Path(__file__).resolve().parents[2]

# Veri setini yükle
data_path = BASE_DIR / "data" / "processed" / "landmarks.csv"
df = pd.read_csv(data_path)

# Özellikler ve etiketler
X = df.drop("label", axis=1)
y = df["label"]

# Eğitim ve test verilerine ayır
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Modeli oluştur
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

# Modeli eğit
print("Model eğitiliyor...")
model.fit(X_train, y_train)

# Tahmin yap
y_pred = model.predict(X_test)

# Başarıyı ölç
accuracy = accuracy_score(y_test, y_pred)

print("\nModel doğruluk oranı:", round(accuracy * 100, 2), "%")
print("\nSınıflandırma raporu:")
print(classification_report(y_test, y_pred))

# Modeli kaydet
model_path = BASE_DIR / "models" / "sign_language_model.pkl"
joblib.dump(model, model_path)

print("\nModel başarıyla kaydedildi:", model_path)