import argparse
from statistics import median
from timeit import repeat

import numpy as np

from src.dataset import load
from src.search import Search
from src.tfidf import MODES, verify

QUERIES = {
    0: ["지루한 영화", "최악의 연기", "유치한 코미디", "재미없는 액션",
        "실망한 결말", "시간 낭비", "뻔한 줄거리", "쓰레기 영화", "감동 없는 영화", "지루한 스릴러"],
    1: ["감동적인 영화", "최고의 연기", "재밌는 코미디", "멋진 액션",
        "좋은 결말", "아름다운 영상", "훌륭한 줄거리", "명작 영화", "좋은 음악", "긴장감 있는 스릴러"],
}


# Relevant IDs from the reviewed union of the four top-five lists per query.
JUDGMENTS = {
    "마지막 반전": ({3010207}, {7258551, 8950227, 5766347, 2593970, 10137113, 9070579, 299292}),
    "잔잔한 감동": ({12136}, {7712952, 3589856, 5432064, 6362551, 9205482}),
    "유치한 코미디": (set(), {5363284, 9007719, 8069666, 649434, 789449, 6336965}),
}


def evaluate(train, test):
    from src.classification import classify

    labels = {i: label for i, _, label in train + test}
    engine = Search(train + test)
    for mode in ("raw", "log"):
        verify(engine.model, engine.docs, mode)
    for mode in MODES:
        engine.set_mode(mode)
        for method in (["index", "bm25"] if mode == "raw" else ["index"]):
            relevant = 0
            for query, (positive, negative) in JUDGMENTS.items():
                ids = {i for _, i, _ in engine.search(query, method=method)}
                if ids - positive - negative:
                    raise ValueError(f"새 문서의 관련성 판정 필요 {query}")
                relevant += len(ids & positive)
            print(mode, method, "manual-P@5", relevant / (5 * len(JUDGMENTS)))
            matches = []
            reciprocal = []
            for target, queries in QUERIES.items():
                for query in queries:
                    hits = engine.search(query, method=method)
                    if method == "index":
                        scan = engine.search(query, method="scan")
                        if [i for _, i, _ in hits] != [i for _, i, _ in scan]:
                            raise AssertionError(query)
                        np.testing.assert_allclose(
                            [h[0] for h in hits], [h[0] for h in scan], rtol=0, atol=1e-12
                        )
                    ranks = [r for r, (_, i, _) in enumerate(hits, 1) if labels[i] == target]
                    matches.append(len(ranks))
                    reciprocal.append(1 / ranks[0] if ranks else 0)
                    print(mode, method, query, matches[-1], [i for _, i, _ in hits])
            print(mode, method, "polarity@5", sum(matches) / (5 * len(matches)),
                  "polarity-MRR@5", np.mean(reciprocal))
    engine.set_mode("raw")
    for method in ("scan", "index"):
        def batch():
            for queries in QUERIES.values():
                for query in queries:
                    engine.search(query, method=method)
        batch()
        timings = repeat(batch, repeat=7, number=1)
        print(method, "ms/query", median(timings) * 1000 / sum(map(len, QUERIES.values())))
    classify(train, test)


def main():
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--query")
    action.add_argument("--evaluate", action="store_true")
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--tf", choices=MODES, default="raw")
    parser.add_argument("--method", choices=("index", "scan", "bm25"), default="index")
    args = parser.parse_args()
    if args.topk <= 0:
        parser.error("--topk는 양수여야 합니다.")
    if args.method == "bm25" and args.tf != "raw":
        parser.error("BM25에는 TF 변형을 적용하지 않습니다.")
    train, test = load()
    if args.evaluate:
        evaluate(train, test)
        return
    hits = Search(train + test, args.tf).search(args.query, args.topk, args.method)
    for score, doc_id, snippet in hits:
        print(f"{score:.6f} {doc_id} {snippet}")
    if not hits:
        print("일치하는 문서가 없습니다.")


if __name__ == "__main__":
    main()
