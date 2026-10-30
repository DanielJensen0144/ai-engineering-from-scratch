import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Lasso, Ridge

df = pd.read_csv("./data/data3.csv")
train, test = train_test_split(df, test_size=0.2, random_state=67)

# pipeline: feature engineering -> imputation -> scaling -> encoding -> training -> prediction

c_metrics = train.groupby("feature_c").target.agg(
	c_mean="mean", c_median="median",
	c_q10=lambda x: x.quantile(0.10),
	c_q25=lambda x: x.quantile(0.25),
	c_q75=lambda x: x.quantile(0.75),
	c_q90=lambda x: x.quantile(0.90)
)

fallbacks = {
	"c_mean": train.target.mean(),
	"c_median": train.target.median(),
	"c_q10": train.target.quantile(0.10),
	"c_q25": train.target.quantile(0.25),
	"c_q75": train.target.quantile(0.75),
	"c_q90": train.target.quantile(0.90)
}


train = train.join(c_metrics, on="feature_c")
test = test.join(c_metrics, on="feature_c")
for col, fallback in fallbacks.items():
	test[col] = test[col].fillna(fallback)
