import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

class QuantumFeatureSelector:
    def __init__(self, num_features, pop_size=30, iterations=50):
        self.num_features = num_features
        self.pop_size = pop_size
        self.iterations = iterations

        self.alpha = np.random.rand(pop_size, num_features)
        self.beta = np.sqrt(1 - self.alpha**2)

    def measure(self):
        population = []
        for i in range(self.pop_size):
            prob = self.beta[i]**2
            binary = (np.random.rand(self.num_features) < prob).astype(int)
            population.append(binary)
        return np.array(population)

    def fitness(self, X, y, subset):
        if np.sum(subset) == 0:
            return 0

        cols = np.where(subset == 1)[0]
        X_sub = X.iloc[:, cols]

        model = RandomForestClassifier(n_estimators=100)
        score = np.mean(cross_val_score(model, X_sub, y, cv=3))

        penalty = np.sum(subset) / self.num_features
        return 0.9 * score - 0.1 * penalty

    def update(self, best):
        for i in range(self.pop_size):
            for j in range(self.num_features):
                theta = 0.02 if best[j] == 1 else -0.02

                a = self.alpha[i, j]
                b = self.beta[i, j]

                self.alpha[i, j] = a * np.cos(theta) - b * np.sin(theta)
                self.beta[i, j] = a * np.sin(theta) + b * np.cos(theta)

    def select(self, X, y):
        best_subset = None
        best_score = -np.inf

        for _ in range(self.iterations):
            population = self.measure()

            for subset in population:
                score = self.fitness(X, y, subset)
                if score > best_score:
                    best_score = score
                    best_subset = subset

            self.update(best_subset)

        cols = np.where(best_subset == 1)[0]
        return X.iloc[:, cols]
