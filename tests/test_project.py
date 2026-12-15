import re
import unittest
from collections import Counter

import numpy as np

from src.dataset import load
from src.preprocessing import tokenize
from src.search import Search
from src.tfidf import MODES, Tfidf, term_frequency, verify


class ProjectTests(unittest.TestCase):
    def test_sample(self):
        train, test = load()
        self.assertEqual(Counter(l for _, _, l in train), {0: 800, 1: 800})
        self.assertEqual(Counter(l for _, _, l in test), {0: 200, 1: 200})
        self.assertEqual(len({i for i, _, _ in train + test}), 2000)
        normalized = {re.sub("[^가-힣]", "", text) for _, text, _ in train + test}
        self.assertEqual(len(normalized), 2000)
        self.assertNotIn("", normalized)

    def test_tokens(self):
        self.assertEqual(tokenize("그 FILM! 스토리는 잼있다ㅋㅋ"), ["film", "줄거리", "재밌"])
        self.assertEqual(tokenize("감동없는 영화"), ["감동", "없", "영화"])

    def test_counts(self):
        counts = np.array([[0, 1, 2], [0, 0, 0]])
        np.testing.assert_equal(term_frequency(counts, "raw"), counts)
        np.testing.assert_allclose(term_frequency(counts, "log"), [[0, 1, 1 + np.log(2)], [0]*3])
        np.testing.assert_allclose(term_frequency(counts, "double"), [[0, .75, 1], [0]*3])

    def test_tfidf(self):
        docs = [["a", "a", "b"], ["b"], []]
        model = Tfidf(docs)
        np.testing.assert_allclose(model.idf, 1 + np.log([4/2, 4/3]))
        for mode in ("raw", "log"):
            verify(model, docs, mode)
        for mode in MODES:
            np.testing.assert_equal(model.transform([["new"]], mode), [[0, 0]])

    def test_search(self):
        records = [(8, "음악", 1), (4, "음악", 0), (2, "반전", 1)]
        for mode in MODES:
            engine = Search(records, mode)
            self.assertEqual(engine.postings["음악"], [8, 4])
            self.assertEqual(engine.search("미등록"), [])
            self.assertEqual(engine.search("!!!"), [])
            self.assertEqual(engine.search("음악"), [(1., 4, "음악"), (1., 8, "음악")])
            self.assertEqual(engine.search("음악", 1), engine.search("음악", 1, "scan"))
            self.assertAlmostEqual(engine.search("음악 반전")[0][0],
                                   engine.model.transform([["음악", "반전"]], mode)[0, 0])
            score = engine.search("음악", 1, "bm25")[0][0]
            self.assertAlmostEqual(score, np.log1p(1.5 / 2.5))
