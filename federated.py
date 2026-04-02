import numpy as np
from sklearn.linear_model import LogisticRegression

class FederatedSystem:
    def __init__(self, clients=5, rounds=10):
        self.clients = clients
        self.rounds = rounds
        self.global_model = LogisticRegression(max_iter=200)

    def split(self, X, y):
        splits = []
        size = len(X) // self.clients

        for i in range(self.clients):
            splits.append((X[i*size:(i+1)*size], y[i*size:(i+1)*size]))
        return splits

    def train_local(self, X, y):
        model = LogisticRegression(max_iter=200)
        model.fit(X, y)
        return model.coef_

    def aggregate(self, updates):
        return np.mean(updates, axis=0)

    def train(self, X, y):
        splits = self.split(X, y)

        for _ in range(self.rounds):
            updates = []
            for X_local, y_local in splits:
                updates.append(self.train_local(X_local, y_local))

            global_coef = self.aggregate(updates)
            self.global_model.coef_ = global_coef

        return self.global_model
