"""Illustrative example, not the original UAI assignment."""
from sklearn.datasets import make_blobs
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score
import numpy as np

def main():
    train, _ = make_blobs(n_samples=500, centers=[[0, 0]], random_state=42)
    normal, _ = make_blobs(n_samples=200, centers=[[0, 0]], random_state=43)
    anomalies = np.random.default_rng(42).uniform(5, 8, (20, 2))
    X = np.vstack([normal, anomalies])
    y = np.r_[np.zeros(len(normal)), np.ones(len(anomalies))]
    model = IsolationForest(random_state=42).fit(train)
    print("Average precision:", average_precision_score(y, -model.score_samples(X)))

if __name__ == "__main__":
    main()
