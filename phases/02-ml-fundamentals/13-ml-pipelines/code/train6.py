import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, TargetEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Lasso, Ridge
from sklearn.ensemble import GradientBoostingRegressor
import mlflow
import wandb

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

# main
df = pd.read_csv("./data/data3.csv")
train, test = train_test_split(df, test_size=0.2, random_state=67)

X_train = train.drop("target", axis=1)
y_train = train["target"]
X_test = test.drop("target", axis=1)
y_test = test["target"]

# experiment tracking
with mlflow.start_run():
	mlflow.log_param("n_estimators", 150)
	mlflow.log_param("max_depth", 8)
	mlflow.log_param("learning_rate", 0.1)

	model = GradientBoostingRegressor(
		n_estimators=100,
		max_depth=5,
		learning_rate=0.1
	)

	pipe = Pipeline([
		("preprocess", preprocesser),
		("model", model)
	])

	pipe.fit(X_train, y_train)
	mlflow.log_metric("r2_score", pipe.score(X_test, y_test))
	mlflow.sklearn.log_model(
		pipe,
		name="model",
		skops_trusted_types=[
			"numpy.dtype",
			"sklearn.tree._tree.Tree"
		]
	)


