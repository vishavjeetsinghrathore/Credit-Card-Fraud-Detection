# train_model.py

import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.neighbors import LocalOutlierFactor

# ===============================
# 1. Load Dataset
# ===============================
df = pd.read_csv("data/creditcard.csv")

# ===============================
# 2. Drop Label (Unsupervised Learning)
# ===============================
X = df.drop("Class", axis=1)

# ===============================
# 3. Feature Scaling
# ===============================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ===============================
# 4. DBSCAN Model
# ===============================
# DBSCAN finds dense clusters
# label = -1 means anomaly
dbscan = DBSCAN(
    eps=3,
    min_samples=10,
    n_jobs=-1
)

dbscan.fit(X_scaled)

# ===============================
# 5. Local Outlier Factor (LOF)
# ===============================
# novelty=True → allows prediction on NEW data
lof = LocalOutlierFactor(
    n_neighbors=20,
    contamination=0.001,
    novelty=True
)

lof.fit(X_scaled)

# ===============================
# 6. Save Models & Scaler
# ===============================
joblib.dump(dbscan, "dbscan_model.pkl")
joblib.dump(lof, "lof_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("✅ Models and scaler saved successfully")
