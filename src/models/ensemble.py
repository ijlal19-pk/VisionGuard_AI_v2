import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression


class StackingEnsemble:
    def __init__(self, feature_names=None, c=1.0):
        self.feature_names = feature_names or ["student", "transformer", "mlp"]
        self.coef = None
        self.intercept = 0.0
        self.c = c

    def fit(self, probs_matrix: np.ndarray, labels: np.ndarray):
        clf = LogisticRegression(C=self.c, max_iter=1000, random_state=42)
        clf.fit(probs_matrix, labels)
        self.coef = clf.coef_[0].astype(float).tolist()
        self.intercept = float(clf.intercept_[0])
        return self

    def predict_proba(self, probs_matrix: np.ndarray) -> np.ndarray:
        weights = np.asarray(self.coef, dtype=np.float64)
        logits = probs_matrix @ weights + self.intercept
        logits = np.clip(logits, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-logits))

    def predict_single(self, prob_dict: dict) -> float:
        x = np.array([[float(prob_dict[name]) for name in self.feature_names]], dtype=np.float64)
        return float(self.predict_proba(x)[0])

# Serialize linear meta-weights as plain JSON to avoid pickle loading risks.
    def save(self, path):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "feature_names": self.feature_names,
            "coef": self.coef,
            "intercept": self.intercept,
            "c": self.c,
        }
        with open(p, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        ens = cls(feature_names=payload["feature_names"], c=payload.get("c", 1.0))
        ens.coef = payload["coef"]
        ens.intercept = payload["intercept"]
        return ens
