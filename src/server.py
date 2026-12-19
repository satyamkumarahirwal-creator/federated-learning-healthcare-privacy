"""Central aggregation server implementing FedAvg.

The server never receives patient records. It only receives model updates
from hospitals and combines them by weighted averaging, where each
hospital's weight is proportional to its number of local samples:

    w_new = w_old + sum( (n_k / n) * delta_k )
"""
import numpy as np


class AggregationServer:
    def __init__(self, n_features):
        self.w = np.zeros(n_features)
        self.b = 0.0
        self.round_no = 0
        self.history = []

    def aggregate(self, updates):
        total = sum(u["n_samples"] for u in updates)
        delta_w = sum((u["n_samples"] / total) * u["delta_w"] for u in updates)
        delta_b = sum((u["n_samples"] / total) * u["delta_b"] for u in updates)
        self.w = self.w + delta_w
        self.b = self.b + delta_b
        self.round_no += 1
        return self.w.copy(), float(self.b)
