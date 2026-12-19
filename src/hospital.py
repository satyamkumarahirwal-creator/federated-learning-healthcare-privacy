"""Hospital client: holds private patient data and trains locally.

IMPORTANT: the raw data (self.X, self.y) never leaves this object.
Only model updates are returned to the server.
"""
import numpy as np

from .data import scale_features
from .model import LogisticModel
from .privacy import privatize_update


class HospitalClient:
    def __init__(self, name, X, y, client_id):
        self.name = name
        self.client_id = client_id
        self.X = scale_features(X)   # private data stays here
        self.y = y
        self.n_samples = len(y)

    def train_round(self, global_w, global_b, local_epochs=5, lr=0.15,
                    noise_sigma=0.0, rng=None):
        """Train on local data starting from the global model.

        Returns only the model update and the sample count.
        """
        model = LogisticModel(len(global_w))
        model.set_weights(global_w, global_b)
        loss = model.train(self.X, self.y, epochs=local_epochs, lr=lr)
        local_w, local_b = model.get_weights()
        delta_w, delta_b = privatize_update(
            local_w - global_w, local_b - global_b,
            clip_norm=1.0, noise_sigma=noise_sigma, rng=rng)
        return {
            "client_id": self.client_id,
            "hospital": self.name,
            "delta_w": delta_w,
            "delta_b": delta_b,
            "n_samples": self.n_samples,
            "local_loss": loss,
        }
