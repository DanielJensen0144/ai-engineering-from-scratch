import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# --- Build a small regression DataFrame (1000 rows, a few numeric features) ---
rng = np.random.default_rng(42)

n = 1000
df = pd.DataFrame({
    "feature_a": rng.normal(loc=50, scale=10, size=n),
    "feature_b": rng.normal(loc=200, scale=40, size=n),
    "feature_c": rng.normal(loc=-5, scale=2, size=n),
})

# Regression target with a linear relationship + noise
df["target"] = (
    3.0 * df["feature_a"]
    - 1.5 * df["feature_b"]
    + 0.5 * df["feature_c"]
    + rng.normal(0, 5, size=n)
)

df.set_index("feature_a").to_csv("./data/data1.csv")
print("wrote data to ./data/data1.csv")
