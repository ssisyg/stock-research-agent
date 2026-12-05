"""
One-off script: build a "historical similar case" retrieval index from the notebook 07 training set
Run once; the resulting index files are loaded by backend/agent.py
"""
import pandas as pd
import joblib
from sklearn.neighbors import NearestNeighbors

# Load the training set produced by notebook 07 (features already standardized)
X_train = pd.read_csv("data/ml/X_train.csv", index_col=0, parse_dates=True)
y_train = pd.read_csv("data/ml/y_train.csv", index_col=0, parse_dates=True).iloc[:, 0]
train_meta = pd.read_csv("data/ml/train_meta.csv", index_col=0, parse_dates=True)  # produced by notebook 07

# Build a k-nearest-neighbor index (find the "closest" historical samples in the standardized 23-dim feature space)
nn_index = NearestNeighbors(n_neighbors=20, metric="euclidean")
nn_index.fit(X_train.values)

# Save the index and the matching ticker/date/label info (to map hits back to "which stock on which day")
joblib.dump(nn_index, "data/models/similar_case_index.pkl")

case_info = pd.DataFrame({
    "ticker": train_meta["ticker"].values,
    "date": X_train.index,
    "target": y_train.values
})
case_info.to_csv("data/models/similar_case_info.csv", index=False)

print(f"Index built, covering {len(X_train)} historical samples")
