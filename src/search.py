from heapq import nsmallest

import numpy as np

from .preprocessing import tokenize
from .tfidf import Tfidf


class Search:
    def __init__(self, records, mode="raw"):
        self.records = records
        self.docs = [tokenize(text) for _, text, _ in records]
        self.lengths = np.array([len(doc) for doc in self.docs])[:, None]
        self.model = Tfidf(self.docs)
        self.set_mode(mode)
        self.postings = {word: [] for word in self.model.vocab}
        self.rows = {}
        for row, (doc_id, _, _) in enumerate(records):
            self.rows[doc_id] = row
            for word in set(self.docs[row]):
                self.postings[word].append(doc_id)

    def set_mode(self, mode):
        self.matrix = self.model.transform(mode=mode)
        self.mode = mode

    def bm25(self, columns, k1=1.5, b=0.75):
        counts = self.model.counts
        df = self.model.df[columns]
        idf = np.log1p((len(counts) - df + 0.5) / (df + 0.5))
        tf = counts[:, columns]
        penalty = k1 * (1 - b + b * self.lengths / self.lengths.mean())
        return (idf * tf * (k1 + 1) / (tf + penalty)).sum(axis=1)

    def search(self, query, topk=5, method="index"):
        tokens = tokenize(query)
        q = self.model.transform([tokens], self.mode)[0]
        columns = np.flatnonzero(q)
        if not columns.size:
            return []
        if method == "index":
            ids = {i for word in tokens for i in self.postings.get(word, ())}
            rows = np.array([self.rows[i] for i in ids])
            scores = self.matrix[np.ix_(rows, columns)] @ q[columns]
        else:
            rows = range(len(self.records))
            if method == "scan":
                scores = self.matrix @ q  # Both operands are L2 normalized.
            elif method == "bm25":
                scores = self.bm25(columns)
            else:
                raise ValueError(method)
        hits = ((float(score), self.records[row][0], self.records[row][1][:80])
                for row, score in zip(rows, scores) if score > 0)
        return nsmallest(topk, hits, key=lambda hit: (-round(hit[0], 12), hit[1]))
