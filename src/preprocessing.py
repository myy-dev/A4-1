import re

STOPWORDS = {"그", "이", "저", "좀", "것", "수", "한", "아", "뭐", "또"}
ALIASES = {"잼있": "재밌", "재미있": "재밌", "잼없": "재미없", "노잼": "재미없",
           "스토리": "줄거리", "코메디": "코미디"}
STEMS = re.compile(
    r"재미있|재미없|잼있|잼없|재밌|노잼|지루|유치|뻔한|재미|실망|최악|최고|"
    r"좋|나쁘|없|아깝|훌륭|감동|추천|슬프|웃기|무섭|사랑|행복|아름답|멋지|"
    r"쓰레기|명작|졸작|여운|긴장감|몰입|반전|연기|연출|스토리|줄거리|"
    r"음악|영상|액션|공포|코메디|코미디|결말|스릴러|영화관|영화"
)
PARTICLE = re.compile(r"(.{2,}?)(?:에서|으로|까지|도|만|는|은|이|가|을|를|에|의|와|과)$")


ENDING = re.compile(
    r"은|는|이|가|을|를|도|만|에|의|와|과|으로|에서|까지|만으로도|"
    r"다|고|어|게|음|한|함|하고|하다|해|해서|하게|하면|하는|했음|"
    r"적|적인|적이다|았음|었음|었다|았다|네요|습니다|어요|아요|죠"
)


def tokenize(text):
    tokens = []
    for word in re.findall(r"[가-힣a-z0-9]+", text.lower()):
        # Preserve unknown fragments, including negation around known stems.
        start = 0
        for match in STEMS.finditer(word):
            fragment = word[start:match.start()]
            if fragment and (not start or not ENDING.fullmatch(fragment)):
                tokens.append(PARTICLE.sub(r"\1", fragment))
            tokens.append(ALIASES.get(match[0], match[0]))
            start = match.end()
        tail = word[start:]
        if tail and (not start or not ENDING.fullmatch(tail)):
            tokens.append(PARTICLE.sub(r"\1", tail))
    return [token for token in tokens if token not in STOPWORDS]
