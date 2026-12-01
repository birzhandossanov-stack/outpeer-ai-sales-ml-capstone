"""Thin, read-only wrapper over the frozen scikit-learn pipeline."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class MlResult:
    probs: dict[str, float]
    top1: str
    top2: str
    p1: float
    p2: float
    margin: float
    known_tokens: int
    top_features: list[tuple[str, float]]


class MlEngine:
    def __init__(self, model):
        self.model = model
        self.vectorizer = model.named_steps["tfidfvectorizer"]
        self.classifier = model.named_steps["logisticregression"]
        self.classes = [str(c) for c in self.classifier.classes_]
        self.feature_names = self.vectorizer.get_feature_names_out()

    def predict(self, text: str, n_features: int = 3) -> MlResult:
        # The model receives the text as the user typed it (only stripped): this is the input
        # the published metrics were measured on.
        x = self.vectorizer.transform([text])
        proba = self.classifier.predict_proba(x)[0]
        order = np.argsort(proba)[::-1]
        i1, i2 = int(order[0]), int(order[1])
        row = x.tocsr()
        contributions = [
            (str(self.feature_names[j]), float(value * self.classifier.coef_[i1][j]))
            for j, value in zip(row.indices, row.data)
        ]
        # Short function words ("на", "из") carry weight in this small model but explain nothing to a
        # manager; they are left out of the explanation only (probabilities are untouched).
        contributions = sorted(
            (c for c in contributions if c[1] > 0 and any(len(tok) > 2 for tok in c[0].split())),
            key=lambda c: -c[1],
        )[:n_features]
        return MlResult(
            probs={c: float(p) for c, p in zip(self.classes, proba)},
            top1=self.classes[i1], top2=self.classes[i2],
            p1=float(proba[i1]), p2=float(proba[i2]), margin=float(proba[i1] - proba[i2]),
            known_tokens=int(row.nnz), top_features=[(name, round(w, 4)) for name, w in contributions],
        )
