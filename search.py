"""Exact evidence search on the fixed 20-article shortlist. Python 3.9+."""
import heapq
import json
import math
import sys
from array import array
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PREFIX = 320


def dot(x, y):
    return sum(a*b for a, b in zip(x, y))


class Index:
    def __init__(self, folder=ROOT/'data', prefix=PREFIX):
        data = json.loads((folder/'index.json').read_text('utf8'))
        self.dev, self.test, self.docs = data['dev'], data['test'], data['docs']
        width = data['width']
        values = array('f')
        values.frombytes((folder/'vectors.bin').read_bytes())
        if sys.byteorder != 'little':
            values.byteswap()
        if width != 384 or len(values) != width*(self.test[-1]['first']+4):
            raise ValueError('Vector index is incomplete')
        self.parts = []
        for start in range(0, len(values), width):
            vector = list(values[start:start+width])
            norm = math.sqrt(dot(vector, vector))
            unit = [x/norm for x in vector]
            head, tail = unit[:prefix], unit[prefix:]
            self.parts.append((head, tail, math.sqrt(dot(tail, tail))))

    def windows(self, key):
        doc = self.docs[key]
        start = doc['first']
        return self.parts[start:start+len(doc['spans'])]

    def features(self, row, option):
        head, tail, _ = self.parts[row['first']+option]
        result = []
        for key, rank in row['ranking']:
            score, window = max((min(1., dot(head, x)+dot(tail, y)), -i)
                                for i, (x, y, _) in enumerate(self.windows(key)))
            result.append((rank, score, -window))
        return result

    def search(self, ranking, query_index, alpha, beta, heuristic=True):
        """The queue only sees document scores and query/segment vectors, never gold IDs."""
        head, tail, residual = self.parts[query_index]
        best = ranking[0][1]
        queue, prepared, trace = [], [], []
        exact = 0
        for rank, (key, value) in enumerate(ranking):
            g = alpha*(best-value)
            parts = self.windows(key)
            prefix = [dot(head, x) for x, _, _ in parts] if heuristic else []
            h = 0.
            if heuristic:
                upper = max(prefix[i]+residual*norm for i, (_, _, norm) in enumerate(parts))
                h = beta*max(0., 1.-upper-1e-12)
            prepared.append((parts, prefix, g))
            # At tied cost, expand the parent before a terminal, then prefer earlier ranks.
            heapq.heappush(queue, (g+h, 0, rank, -1))
        while queue:
            cost, terminal, rank, section = heapq.heappop(queue)
            key = ranking[rank][0]
            if terminal:
                return dict(doc=key, rank=rank+1, window=section, cost=cost,
                            exact=exact, expanded=len(trace), trace=trace)
            parts, prefix, g = prepared[rank]
            trace.append(dict(rank=rank+1, bound=cost, g=g, count=len(parts)))
            for i, (x, y, _) in enumerate(parts):
                prefix_dot = prefix[i] if heuristic else dot(head, x)
                similarity = min(1., prefix_dot+dot(tail, y))
                exact += 1
                heapq.heappush(queue, (g+beta*(1.-similarity), 1, rank, i))
        raise ValueError('Empty shortlist')


def exhaustive(features, alpha, beta):
    best = features[0][0]
    return min((alpha*(best-r)+beta*(1-s), i, section)
               for i, (r, s, section) in enumerate(features))


def calibrate(index):
    """Average the loss over four possible answers per question. Gold passages only."""
    samples = []
    for row in index.dev:
        ids = [key for key, _ in row['ranking']]
        if row['gold'] in ids:
            for option in range(4):
                samples.append((index.features(row, option), ids.index(row['gold'])))
    if not samples:
        raise ValueError('No calibration passages were retrieved')
    def loss(alpha, beta):
        total = 0.
        for features, gold in samples:
            z = [alpha*r+beta*s for r, s, _ in features]
            peak = max(z)
            total += peak+math.log(sum(math.exp(x-peak) for x in z))-z[gold]
        return total/len(samples)
    nll, alpha, beta = min((loss(a,b), a, b) for a in range(0, 121, 10)
                           for b in range(0, 121, 10))
    return dict(alpha=alpha, beta=beta, nll=nll, used=len(samples)//4,
                equal_nll=loss(50,50), grid='0:10:120')
