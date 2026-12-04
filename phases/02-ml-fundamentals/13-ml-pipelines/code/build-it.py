import numpy as np
np.random.seed(67)
import warnings
warnings.filterwarnings("ignore")

# utils

class CustomTransformer:
	def __init__(self):
		self.means = None
		self.stds = None

	def fit(self, X):
		self.means = np.mean(X, axis=0)
		self.stds = np.std(X, axis=0)
		self.stds[self.stds == 0] = 1.0
		return self

	def transform(self, X):
		return (X - self.means) / self.stds

	def fit_transform(self, X):
		return self.fit(X).transform(X)

class PipelineFromScratch:
	def __init__(self, steps):
		self.steps = steps

	def fit(self, X, y=None):
		X_current = X.copy()
		for name, step in self.steps[:-1]:
			X_current = step.fit_transform(X_current)
		name, model = self.steps[-1]
		model.fit(X_current, y)
		return self

	def predict(self, X):
		X_current = X.copy()
		for name, step in self.steps[:-1]:
			X_current = step.transform(X_current)
		name, model = self.steps[-1]
		return model.predict(X_current)


