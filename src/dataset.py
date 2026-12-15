import csv
import hashlib
import re
from pathlib import Path
from urllib.request import urlopen

import numpy as np

DATA = Path(__file__).resolve().parents[1] / "data"
URL = "https://raw.githubusercontent.com/e9t/nsmc/master/ratings.txt"
SHA256 = "7d1d8e66323eb5a64feb2e299178f58827d8302111c434195dfeef48506e1256"
SAMPLE_SHA256 = "1241b628ffb9acbcaf7f96d27961bc555598c5b493d03829d2000bc10734cbc5"


def read_reviews(raw):
    for line in raw.decode("utf-8").splitlines()[1:]:
        doc_id, text, label = line.split("\t")
        yield int(doc_id), text.strip(), int(label)


def source():
    path = DATA / "ratings.txt"
    if path.exists():
        raw = path.read_bytes()
    else:
        with urlopen(URL, timeout=60) as response:
            raw = response.read()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("ratings.txt SHA-256 불일치")
    if not path.exists():
        path.write_bytes(raw)
    yield from read_reviews(raw)


def candidates():
    """Build the review queue only. Training uses the audited split.csv."""
    groups = [[], []]
    seen = set()
    for doc_id, text, label in source():
        if not re.fullmatch(r"[가-힣ㄱ-ㅎㅏ-ㅣ .,!?~^]{12,36}", text):
            continue
        if re.search(r"감독|배우|주연|출연|님|씨|주인공|역시|병|암|건강|우울|장애|치료|환자|진단|질환|아프|아파|통증|자살|연락|주소|학교|동네|전화|카톡|메일|아이디|이름|실명", text):
            continue
        key = re.sub("[^가-힣]", "", text)
        if len(key) >= 9 and key not in seen:
            seen.add(key)
            groups[label].append((doc_id, text, label))
    rng = np.random.default_rng(42)
    for group in groups:
        rng.shuffle(group)
    return groups


def load():
    raw = (DATA / "nsmc_sample.tsv").read_bytes()
    if hashlib.sha256(raw).hexdigest() != SAMPLE_SHA256:
        raise ValueError("nsmc_sample.tsv SHA-256 불일치")
    selected = {i: (text, label) for i, text, label in read_reviews(raw)}
    with (DATA / "split.csv").open(encoding="utf-8") as file:
        split = list(csv.DictReader(file))
    ids = {int(row["id"]) for row in split}
    groups = {"train": [], "test": []}
    if len(ids) != len(split) or len(ids) != 2000 or ids != selected.keys():
        raise ValueError("문서 ID 불일치")
    for row in split:
        doc_id = int(row["id"])
        text, label = selected[doc_id]
        if not text or label != int(row["label"]):
            raise ValueError(doc_id)
        groups[row["split"]].append((doc_id, text, label))
    return groups["train"], groups["test"]
