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

df = pd.read_csv("./data/data3.csv")
train, test = train_test_split(df, test_size=0.2, random_state=67)

X_train = train.drop("target", axis=1)
y_train = train["target"]
X_test = test.drop("target", axis=1)
y_test = test["target"]

cat_features = ["feature_c"]
num_features = [c for c in X_train.columns if c not in cat_features]

encoder_target = TargetEncoder(target_type="continuous", random_state=67)
encoder_num = StandardScaler()

preprocesser = ColumnTransformer([
	("target_encode", encoder_target, cat_features),
	("num", encoder_num, num_features)
], remainder="drop")

model = Pipeline([
	("preprocessor", preprocesser),
	("regressor", LinearRegression())
])

model.fit(X_train, y_train)
y_pred = model.predict(X_test)
print(model.score(X_test, y_test))
