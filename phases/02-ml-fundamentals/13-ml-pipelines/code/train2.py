import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Lasso, Ridge

df = pd.read_csv("./data/data2.csv")

numeric_pipe = Pipeline([
	("impute", SimpleImputer(strategy="median")),
	("scale", StandardScaler()),
])

categorical_pipe = Pipeline([
	("impute", SimpleImputer(strategy="most_frequent")),
	("encode", OneHotEncoder(handle_unknown="ignore")),
])

preprocesser = ColumnTransformer([
	("num", numeric_pipe, ["feature_a","feature_b"]),
	("cat", categorical_pipe, ["feature_c"])
])

# application
X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
	X, y, test_size=0.2, random_state=67
)

