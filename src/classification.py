import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from .preprocessing import tokenize
from .tfidf import MODES, Tfidf


def classify(train, test):
    model = Tfidf([tokenize(text) for _, text, _ in train])
    test_docs = [tokenize(text) for _, text, _ in test]
    labels = np.array([label for _, _, label in test])
    words = np.array(list(model.vocab))
    for mode in MODES:
        clf = LogisticRegression(random_state=42, max_iter=1000)
        clf.fit(model.transform(mode=mode), [label for _, _, label in train])
        x = model.transform(test_docs, mode)
        pred = clf.predict(x)
        print(mode, "accuracy", accuracy_score(labels, pred), "macro-F1",
              f1_score(labels, pred, average="macro"))
        print(confusion_matrix(labels, pred, labels=[0, 1]))
        if mode == "raw":
            print("vocabulary", len(words), "empty", (~x.any(axis=1)).sum(),
                  "intercept", clf.intercept_[0])
            for i in np.flatnonzero(labels != pred):
                contributions = x[i] * clf.coef_[0]
                terms = " ".join(f"{words[j]}={contributions[j]:+.3f}"
                                 for j in np.flatnonzero(contributions))
                print(test[i][0], labels[i], "->", pred[i], test[i][1], terms)
