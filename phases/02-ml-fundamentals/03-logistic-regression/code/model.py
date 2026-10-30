import numpy as np
np.random.seed(67)

def sigmoid(z):
    return 1/(1+np.exp(-1*z))

class LogisticRegressor:
    def __init__(self, n_features, learning_rate=0.01):
        self.weights = np.zeros(n_features, dtype=float)
        self.bias = 0.0
        self.lr = learning_rate
        self.loss_history = []

    def predict_probas(self, X):
        z = np.clip(X @ self.weights + self.bias, a_min=-500, a_max=500)
        return sigmoid(z)

    def predict(self, X, threshold=0.5):
        return np.asarray(self.predict_probas(X) >= threshold, dtype=float)

    def compute_loss(self, X, y):
        p = np.clip(self.predict_probas(X), a_min=1e-15, a_max=1-1e-15)
        return -np.mean(y * np.log(p) + (1-y) * np.log(1-p))

    def fit(self, X, y, epochs=1000, v=200):
        n, d = X.shape
        for epoch in range(epochs):
            e = y - self.predict_probas(X)
            dw = np.mean(X.T @ e)
            db = np.mean(e)
            self.weights += self.lr * dw
            self.bias += self.lr * db
            loss = self.compute_loss(X, y)
            self.loss_history.append(loss)
            if not v == -1 and ((epoch+1) % v == 0 or epoch == 0):
                print(f"Epoch {epoch+1} | Loss {loss:.4f} | weights {self.weights.round(3)[:min(d, 3)]} bias {self.bias:.3f}")
        return self

    def accuracy(self, X, y, threshold=0.5):
        return np.mean(y == self.predict(X, threshold=threshold))


# main
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

n, d = 600, 20
X, y = make_classification(
    n_samples=n, n_features=d, n_redundant=0, class_sep=5.0,
    n_clusters_per_class=1, random_state=67
)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=67)

scaler = StandardScaler()
# X_train = scaler.fit_transform(X_train)
# X_test = scaler.transform(X_test)

thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.93]
f1_scores = []
precision_scores = []
recall_scores = []
acc_scores = []
for threshold in thresholds:
    # clf = LogisticRegression(random_state=67)
    clf = LogisticRegressor(n_features=d, learning_rate=0.01)
    clf.fit(X_train, y_train, v=-1)

    # threshold up for higher precision, down for higher recall
    y_pred = clf.predict(X_test, threshold=threshold)
    f1 = f1_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    acc = accuracy_score(y_test, y_pred)
    print(f"Threshold {threshold:.2f} Test: f1 {f1:.4f} | precision {precision:.4f} | recall {recall:.4f} | accuracy: {acc:.4f}")
    f1_scores.append(f1); precision_scores.append(precision); recall_scores.append(recall); acc_scores.append(acc)

import matplotlib.pyplot as plt
plt.style.use("ggplot")
plt.rcParams.update({
    "font.size": 12
})

plt.figure(figsize=(20,12))
plt.plot(thresholds, f1_scores, marker="o", alpha=0.8, label="f1 score")
plt.plot(thresholds, precision_scores, marker="o", alpha=0.8, label="precision score")
plt.plot(thresholds, recall_scores, marker="o", alpha=0.8, label="recall score")
plt.plot(thresholds, acc_scores, marker="o", alpha=0.8, label="accuracy score")
plt.legend()
plt.xlabel("Threshold")
plt.ylabel("Metric")
plt.xticks(thresholds)
plt.title("Metrics progression over prediction threshold.")
plt.savefig("metrics.png")
