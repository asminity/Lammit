import math
import re
from collections import Counter, defaultdict

import numpy as np


def tokens(text):
    return re.findall(r"[^\W\d_]+|\d+", text.casefold())


class BM25:
    def __init__(self, texts):
        self.postings = defaultdict(list)
        lengths = []
        for index, text in enumerate(texts):
            words = tokens(text)
            lengths.append(len(words))
            for word, count in Counter(words).items():
                self.postings[word].append((index, count))
        self.size = len(texts)
        self.norm = 1.5 * (0.25 + 0.75 * np.array(lengths) / max(1, np.mean(lengths)))

    def search(self, question, limit=20):
        scores = np.zeros(self.size)
        for word in sorted(set(tokens(question))):
            hits = self.postings.get(word)
            if not hits:
                continue
            ids, counts = np.array(hits).T
            idf = math.log((self.size + 1) / (len(hits) + 0.5))
            scores[ids] += idf * counts * 2.5 / (counts + self.norm[ids])
        return [int(i) for i in np.argsort(-scores, kind="stable")[:limit] if scores[i] > 0]


def fuse(dense, sparse, k=60):
    scores = Counter()
    for ranking in (dense, sparse):
        for rank, index in enumerate(ranking, 1):
            scores[index] += 1 / (k + rank)
    return [index for index, _ in scores.most_common()]
