import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import cross_val_score

# data
df = pd.DataFrame({
	"name": ["Tim", "Dan", "Carrie", "Lida", "Adam"],
	"age": [18,25,22,29,30],
	"income": [1000, 5000, 2000, 6000, 5000],
	"confidence": [0.8, 0.9, 0.3, 0.7, 0.6],
	"city": ["Rome", "Rome", "Copenhagen", "NYC", "NYC"],
	"sport": ["Football", "Bouldering", "Swimming", "Football", "Football"],
	"cash_spent": [33, 60, 200, 100, 80]
}).set_index("name")

# pipeline transformer
num_pipe = Pipeline([
	("impute", SimpleImputer(strategy="median")),
	("scale", StandardScaler())
])

cat_pipe = Pipeline([
	("impute", SimpleImputer(strategy="most_frequent")),
	("encode", OneHotEncoder(handle_unknown="ignore"))
])

preprocesser = ColumnTransformer([
	("numerical", num_pipe, ["age", "income", "confidence"]),
	("categorical", cat_pipe, ["city", "sport"])
])

full_pipeline = Pipeline([
	("preprocess", preprocesser),
	("model", LinearRegression())
])

X = df.drop("cash_spent", axis=1)
y = df["cash_spent"]

cv_scores = -cross_val_score(full_pipeline, X, y, cv=5, scoring="neg_mean_absolute_error")
print(f"Cross val scores: {cv_scores.round(3)}")
