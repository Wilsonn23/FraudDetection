import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

# Import KNN buatanmu
from models.knn import KNN  

# =============================
# 1. LOAD DATA
# =============================
train_path = 'Datasets/train.csv'
df = pd.read_csv(train_path)

# Pisahkan fitur & target
X = df.drop(columns=['is_fraud'])
y = df['is_fraud']

# =============================
# 2. TRAIN TEST SPLIT
# =============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# =============================
# 3. FEATURE SCALING
# =============================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =============================
# 4. TRAIN MODEL KNN
# =============================
knn = KNN(k=7, metric='euclidean')   # kamu bebas mengubah k
knn.fit(X_train_scaled, y_train)

# =============================
# 5. PREDIKSI
# =============================
y_pred = knn.predict(X_test_scaled)

# Bila ingin probabilitas (mirip .predict_proba di sklearn)
y_proba = knn.predict_proba(X_test_scaled)[:, 1]   # prob kelas "1" = fraud

# =============================
# 6. EVALUASI MODEL
# =============================
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("ROC AUC Score:", roc_auc_score(y_test, y_proba))
