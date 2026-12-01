"""AI Sales Request Classifier — product core (v1).

Wraps the frozen Capstone classifier (TF-IDF + Logistic Regression, 4 classes) with
transparent priority rules, a decision gate with an explicit "not determined" status,
explanations and a request history. The model itself is never retrained or modified here.
"""
__version__ = "1.0.0"
