import numpy as np

MODES = ("raw", "log", "double")


def term_frequency(counts, mode):
    tf = counts.astype(float, copy=True)
    if mode == "log":
        mask = tf > 0
        tf[mask] = 1 + np.log(tf[mask])
    elif mode == "double":
        tf /= np.maximum(tf.max(axis=1, keepdims=True), 1)
        tf[tf > 0] = 0.5 + 0.5 * tf[tf > 0]
    elif mode != "raw":
        raise ValueError(mode)
    return tf


class Tfidf:
    def __init__(self, docs):
        words = sorted({word for doc in docs for word in doc})
        if not words:
            raise ValueError("빈 어휘")
        self.vocab = {word: i for i, word in enumerate(words)}
        self.counts = self.count(docs)
        self.df = np.count_nonzero(self.counts, axis=0)
        self.idf = 1 + np.log((len(docs) + 1) / (self.df + 1))

    def count(self, docs):
        counts = np.zeros((len(docs), len(self.vocab)), dtype=np.int32)
        for row, doc in enumerate(docs):
            for word in doc:
                if word in self.vocab:
                    counts[row, self.vocab[word]] += 1
        return counts

    def transform(self, docs=None, mode="raw"):
        counts = self.counts if docs is None else self.count(docs)
        weights = term_frequency(counts, mode)
        weights *= self.idf
        norms = np.linalg.norm(weights, axis=1, keepdims=True)
        weights /= np.where(norms == 0, 1, norms)
        return weights


def verify(model, docs, mode):
    from sklearn.feature_extraction.text import TfidfVectorizer

    if mode not in ("raw", "log"):
        raise ValueError(mode)
    reference = TfidfVectorizer(
        analyzer=lambda tokens: tokens, vocabulary=model.vocab, lowercase=False,
        token_pattern=None, smooth_idf=True, sublinear_tf=(mode == "log"),
        norm="l2", use_idf=True, dtype=np.float64,
    ).fit_transform(docs)
    error = model.transform(mode=mode)
    error -= reference.toarray()
    np.abs(error, out=error)
    if not error.max() <= 1e-6:
        raise AssertionError(error.max())
    print(f"{mode} {error.shape} max={error.max():.3e} mean={error.mean():.3e} PASS")
