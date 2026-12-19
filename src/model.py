"""Logistic regression model trained with gradient descent (NumPy only)."""
import numpy as np


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


class LogisticModel:
    def __init__(self, n_features):
        self.w = np.zeros(n_features)
        self.b = 0.0

    def get_weights(self):
        return self.w.copy(), float(self.b)

    def set_weights(self, w, b):
        self.w = np.array(w, dtype=float).copy()
        self.b = float(b)

    def predict_proba(self, X):
        return sigmoid(X @ self.w + self.b)

    def predict(self, X):
        return (self.predict_proba(X) >= 0.5).astype(int)

    def train(self, X, y, epochs=5, lr=0.15, l2=0.001):
        """Train locally on one hospital's data. Returns training loss."""
        n = len(y)
        for _ in range(epochs):
            p = self.predict_proba(X)
            err = p - y
            grad_w = X.T @ err / n + l2 * self.w
            grad_b = err.mean()
            self.w -= lr * grad_w
            self.b -= lr * grad_b
        p = np.clip(self.predict_proba(X), 1e-9, 1 - 1e-9)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
