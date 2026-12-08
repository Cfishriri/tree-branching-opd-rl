"""Posting-list CSR matrix: query terms are rows, hash-sorted documents are columns."""
from collections import Counter
from pathlib import Path
import re

import numpy as np
from scipy.sparse import csr_matrix, load_npz, save_npz

from .data import dump, normalize, read


def terms(text):
    return re.findall(r'[^\W_]+', normalize(text))


class BM25:
    def __init__(self, rows, vocabulary, postings):
        self.rows, self.vocabulary, self.postings = rows, vocabulary, postings
        self.documents = {key: (title, body) for key, title, body in rows}

    @classmethod
    def build(cls, rows):
        rows = sorted(rows)
        n = len(rows)
        vocabulary, lengths, indptr, indices, values = {}, [], [0], [], []
        for _, title, body in rows:
            bag = Counter(terms(title + ' ' + body))
            lengths.append(sum(bag.values()))
            for term, tf in bag.items():
                if term not in vocabulary:
                    vocabulary[term] = len(vocabulary)
                indices.append(vocabulary[term])
                values.append(tf)
            indptr.append(len(indices))
        tf = csr_matrix((np.asarray(values, np.float64), indices, indptr), shape=(n, len(vocabulary))).T.tocsr()
        del values, indices, indptr
        lengths = np.asarray(lengths, np.float64)
        avg = float(lengths.mean()) if n else 0.0
        doc_norm = 1.5 * (.25 + .75 * lengths / (avg or 1.0))
        df = np.diff(tf.indptr)
        idf = np.log1p((n - df + .5) / (df + .5))
        tf.data *= 2.5 / (tf.data + doc_norm[tf.indices])
        tf.data *= np.repeat(idf, df)
        return cls(rows, vocabulary, tf)

    def top3(self, query):
        term_ids = sorted({self.vocabulary[t] for t in terms(query) if t in self.vocabulary})
        scores = np.zeros(len(self.rows), np.float64)
        for tid in term_ids:
            lo, hi = self.postings.indptr[tid:tid + 2]
            scores[self.postings.indices[lo:hi]] += self.postings.data[lo:hi]
        if len(scores) > 3:
            threshold = np.partition(scores, -3)[-3]
            above = np.flatnonzero(scores > threshold)
            ties = np.flatnonzero(scores == threshold)[:3 - len(above)]
            pool = np.concatenate((above, ties))
        else:
            pool = range(len(scores))
        return tuple(self.rows[i][0] for i in sorted(pool, key=lambda i: (-scores[i], i))[:3])

    def save(self, root):
        save_npz(Path(root) / 'postings.npz', self.postings, compressed=False)
        dump(Path(root) / 'vocabulary.json', self.vocabulary)

    @classmethod
    def load(cls, root):
        root = Path(root)
        return cls(read(root / 'corpus.json'), read(root / 'vocabulary.json'), load_npz(root / 'postings.npz'))
