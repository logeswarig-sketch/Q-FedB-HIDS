from preprocessing import DataPreprocessor
from q_mofs import QuantumFeatureSelector
from federated import FederatedSystem
from blockchain import Blockchain, merkle_root
from model import HybridClassifier

def main():
    pre = DataPreprocessor()
    X, y = pre.preprocess("data/sample.csv")

    selector = QuantumFeatureSelector(X.shape[1])
    X_opt = selector.select(X, y)

    fed = FederatedSystem()
    global_model = fed.train(X_opt, y)

    bc = Blockchain()
    root = merkle_root(["update"])
    bc.add_block(root)

    model = HybridClassifier()
    model.train(X_opt, y)
    preds = model.predict(X_opt)

    print(preds[:10])

if __name__ == "__main__":
    main()
