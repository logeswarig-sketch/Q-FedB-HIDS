import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

class HybridClassifier:
    def __init__(self):
        self.rf = RandomForestClassifier(n_estimators=100)
        self.gb = GradientBoostingClassifier()
        self.lr = LogisticRegression(max_iter=200)

    def train(self, X, y):
        self.rf.fit(X, y)
        self.gb.fit(X, y)
        self.lr.fit(X, y)

    def predict(self, X):
        p1 = self.rf.predict_proba(X)
        p2 = self.gb.predict_proba(X)
        p3 = self.lr.predict_proba(X)

        # Attention weights
        a1, a2, a3 = 0.4, 0.3, 0.3

        combined = a1*p1 + a2*p2 + a3*p3
        return np.argmax(combined, axis=1)
