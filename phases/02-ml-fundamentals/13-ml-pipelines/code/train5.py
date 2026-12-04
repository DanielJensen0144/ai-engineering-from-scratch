import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, TargetEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Lasso, Ridge
from sklearn.ensemble import GradientBoostingRegressor

# utils
numeric_pipe = Pipeline([
	("impute", SimpleImputer(strategy="median")),
	("scaler", StandardScaler())
])

categorical_pipe = Pipeline([
	("impute", SimpleImputer(strategy="most_frequent")),
	("encode", OneHotEncoder(handle_unknown="ignore"))
])

preprocesser = ColumnTransformer([
	("num", numeric_pipe, ["feature_a","feature_b"]),
	("cat", categorical_pipe, ["feature_c"])
])

full_pipeline = Pipeline([
	("preprocess", preprocesser),
	("model", GradientBoostingRegressor())
])

# main
df = pd.read_csv("./data/data3.csv")
train, test = train_test_split(df, test_size=0.2, random_state=67)

X_train = train.drop("target", axis=1)
y_train = train["target"]
X_test = test.drop("target", axis=1)
y_test = test["target"]

full_pipeline.fit(X_train, y_train)
cv_scores = cross_val_score(full_pipeline, X_test, y_test, cv=5, scoring="r2")
print(f"R2-Score: {np.mean(cv_scores):.4f}")
print(f"Fold R2-Scores: {[float(np.round(r2,4)) for r2 in cv_scores]}")
