"""Offline reference implementation. Model decisions and embeddings are explicit inputs."""
from collections import defaultdict
from itertools import combinations
from math import isfinite, sqrt
from statistics import mean

LABELS = tuple(f'{d}{i:02}' for d, n in zip('ESG', (18, 19, 17)) for i in range(1, n+1))
LEVELS = {'Undisclosed': 0, 'Qualitative Disclosure': .5, 'Quantitative Disclosure': 1}
TYPES = {'Qualitative Evidence': .5, 'Quantitative Evidence': 1}


def cosine(a, b):
    if not a or len(a) != len(b) or not all(map(isfinite, [*a, *b])):
        raise ValueError('Embedding mismatch')
    norm = sqrt(sum(x*x for x in a) * sum(y*y for y in b))
    if not norm:
        raise ValueError('Zero vector')
    return sum(x*y for x,y in zip(a,b)) / norm


def path(q):
    company, year, indicator = q
    if indicator not in LABELS:
        raise ValueError(indicator)
    return company, year, indicator[0], indicator


class Index:
    def __init__(self, rows):
        self.graph = {}
        self.rows = []
        seen = set()
        for row in rows:
            q = tuple(row['query'])
            keys = path(q)
            if not 0 <= row['confidence'] <= 1:
                raise ValueError('Invalid confidence')
            if row['matched'] is not True or row['confidence'] < .6:
                continue
            if (q,row['id']) in seen or not row['id']:
                raise ValueError('Expected one record per query and evidence ID')
            seen.add((q,row['id']))
            self.rows.append(row)
            node = self.graph
            for k in keys:
                node = node.setdefault(k, {})
            node[row['id']] = row

    def candidates(self, q, mode):
        keys = path(q)
        if mode == 'flat':
            return [r for r in self.rows if tuple(r['query']) == tuple(q)]
        if mode != 'graph':
            raise ValueError(mode)
        node = self.graph
        for key in keys:
            node = node.get(key, {})
        return list(node.values())

    def retrieve(self, q, vector, mode, exclude_block=None):
        def rank(row):
            return (.526*cosine(vector,row['vector']) + .316*row['confidence']
                    + .158*TYPES[row['type']])
        rows = (r for r in self.candidates(q,mode) if r['block'] != exclude_block)
        return sorted(rows, key=lambda r: (-rank(r),r['id']))[:5]

    def paragraph(self, company, year, block, proposals, confirm, mode='graph'):
        final = set()
        for item in proposals:
            if item['matched'] is True and .6 <= item['confidence'] <= 1:
                q = (company, year, item['indicator'])
                context = self.retrieve(q,item['vector'],mode,block)
                if confirm(block,q,context) is True:
                    final.add(q[-1])
        return final

    def trace(self, q, citation, mode):
        # Demonstration lookup keys. Source text is read only after resolution.
        field = {'graph':'id','flat':'location'}[mode]
        matches = [r for r in self.candidates(q,mode) if r[field] == citation[field]]
        if len(matches) != 1:
            return False
        row = matches[0]
        quote = citation['quote']
        start = row['text'].find(quote)
        return (bool(quote.strip()) and start >= 0 and row['text'].find(quote,start+1) == -1
                and row['block'] == citation['reference_block'])


def judge(q, selected, decision):
    score = LEVELS[decision['level']]
    ids = decision['ids']
    found = {r['id']:r for r in selected if tuple(r['query']) == tuple(q)}
    if bool(score) != bool(ids) or not set(ids) <= found.keys():
        raise ValueError('Verify level and supporting citations')
    return dict(score=score, explanation=decision['explanation'],
                sources=[dict(path=(*path(q),k), location=found[k]['location'],
                              block=found[k]['block']) for k in dict.fromkeys(ids)])


def aggregate(scores):
    if set(scores) != set(LABELS) or not set(scores.values()) <= {0,.5,1}:
        raise ValueError('Supply all 54 decisions including explicit zeros')
    dims = {d:mean(scores[i] for i in LABELS if i.startswith(d)) for d in 'ESG'}
    return dims, mean(dims.values())


def stability(queries, expected):
    if len(queries) != expected:
        raise ValueError('Check query count')
    scores = []
    for runs in queries.values():
        if set(runs) != {1,2,3}:
            raise ValueError('Missing repeat')
        pairs = [len(a & b)/len(a | b) for a,b in combinations(map(set,runs.values()),2) if a or b]
        if pairs:
            scores.append(mean(pairs))
    return dict(stability=mean(scores) if scores else None, usable=len(scores),
                empty=expected-len(scores))


def citation_validity(statuses):
    valid = statuses.count('valid')
    assessed = valid + statuses.count('invalid')
    pending = statuses.count('pending')
    if assessed + pending != len(statuses):
        raise ValueError('Unknown status')
    return (valid/assessed if assessed else None, assessed, pending)


def coverage(retrieved, reference):
    return len(set(retrieved) & set(reference))/len(set(reference)) if reference else None


def identification(truth, predicted, labels=LABELS):
    if not truth or len(truth) != len(predicted):
        raise ValueError('Supply aligned samples')
    pairs = list(zip(map(set,truth),map(set,predicted)))
    if any((a|b)-set(LABELS) for a,b in pairs):
        raise ValueError('Unknown indicator')
    metrics = []
    for k in labels:
        tp = sum(k in a and k in b for a,b in pairs)
        actual = sum(k in a for a,b in pairs)
        positive = sum(k in b for a,b in pairs)
        metrics.append((tp/(positive or 1),tp/(actual or 1),2*tp/(positive+actual or 1)))
    return dict(zip(('precision','recall','f1'),map(mean,zip(*metrics))),
                subset_accuracy=mean(a==b for a,b in pairs))
