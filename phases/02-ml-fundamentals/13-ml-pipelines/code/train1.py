import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Lasso, Ridge

df = pd.read_csv("./data/data1.csv")

X = df.drop("target", axis=1)
y = df["target"]

# wrong
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train_scaled, X_test_scaled, y_train, y_test = train_test_split(
	X_scaled, y, test_size=0.2, random_state=67
)

# right
X_train, X_test, y_train, y_test = train_test_split(
	X, y, test_size=0.2, random_state=67
)

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
