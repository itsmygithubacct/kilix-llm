"""Documentation retrieval: pinned README passages, lexical index and answer composition.

Pure standard library. Everything the runtime needs is stored in the bundle;
the pinned documents are read only at construction time.
"""
import base64
import hashlib
import math
from pathlib import Path
import re

FENCE = re.compile(r'^\s*(```|~~~)')
HEADING = re.compile(r'^(#{1,6})\s+(.*\S)\s*$')
LIST_ITEM = re.compile(r'^(\s*)([-*+]|\d+[.)])\s+')
TABLE_ROW = re.compile(r'^\s*\|')
TABLE_RULE = re.compile(r'^\s*\|?\s*:?-{2,}')


def segment(text, project, path, revision):
    """Split markdown into citeable blocks: paragraph, list item, table row or code block."""
    lines = text.split('\n')
    blocks, headings = [], []
    table_header = None
    i, n = 0, len(lines)

    def add(kind, start, end, body, extra=None):
        body = body.strip('\n')
        if body.strip():
            blocks.append({'kind': kind, 'start': start, 'end': end, 'text': body,
                           'headings': [h for _, h in headings], 'project': project,
                           'path': path, 'revision': revision, **(extra or {})})

    while i < n:
        line = lines[i]
        if FENCE.match(line):
            j = i + 1
            while j < n and not FENCE.match(lines[j]):
                j += 1
            add('code', i + 1, min(j, n - 1) + 1, '\n'.join(lines[i + 1:j]))
            i = j + 1
            table_header = None
            continue
        m = HEADING.match(line)
        if m:
            level = len(m.group(1))
            headings[:] = [(lv, h) for lv, h in headings if lv < level] + [(level, m.group(2))]
            add('heading', i + 1, i + 1, m.group(2))
            i += 1
            table_header = None
            continue
        if not line.strip():
            i += 1
            continue
        if TABLE_ROW.match(line):
            if TABLE_RULE.match(line):
                i += 1
                continue
            if table_header is None:
                table_header = line
                add('table-head', i + 1, i + 1, line)
            else:
                add('table-row', i + 1, i + 1, line, {'table_header': table_header})
            i += 1
            continue
        table_header = None
        m = LIST_ITEM.match(line)
        if m:
            indent = len(m.group(1))
            j = i + 1
            while j < n and lines[j].strip() and not FENCE.match(lines[j]) and not HEADING.match(lines[j]):
                nxt = LIST_ITEM.match(lines[j])
                if nxt and len(nxt.group(1)) <= indent:
                    break
                j += 1
            add('item', i + 1, j, '\n'.join(lines[i:j]))
            i = j
            continue
        j = i + 1
        while (j < n and lines[j].strip() and not FENCE.match(lines[j]) and not HEADING.match(lines[j])
               and not LIST_ITEM.match(lines[j]) and not TABLE_ROW.match(lines[j])):
            j += 1
        add('paragraph', i + 1, j, '\n'.join(lines[i:j]))
        i = j
    return blocks


def passages(blocks):
    """Retrieval units: each prose block, with a directly following code block attached."""
    out = []
    for k, b in enumerate(blocks):
        if b['kind'] in ('heading', 'table-head'):
            continue
        if b['kind'] == 'code' and k and blocks[k - 1]['kind'] in ('paragraph', 'item'):
            continue  # attached to its introduction below
        unit = dict(b)
        unit['parts'] = [b]
        if b['kind'] in ('paragraph', 'item') and k + 1 < len(blocks) and blocks[k + 1]['kind'] == 'code':
            unit['parts'] = [b, blocks[k + 1]]
            unit['end'] = blocks[k + 1]['end']
        # A code block that opens a section is the context of the section's first paragraph.
        if (b['kind'] == 'paragraph' and k >= 2 and blocks[k - 1]['kind'] == 'code'
                and blocks[k - 2]['kind'] == 'heading' and len(blocks[k - 1]['text']) <= 1200):
            unit['parts'] = [blocks[k - 1]] + unit['parts']
            unit['start'] = blocks[k - 1]['start']
        out.append(unit)
    return out


# ---------------------------------------------------------------- tokens

WORD = re.compile(r"[a-z0-9]+(?:['’][a-z]+)?")
STOP = set('''a an the and or but if then else of to in on at by for with from into onto about as is are was were be
been being do does did done have has had having i me my mine you your yours we our us it its this that these those
there here what which who whom whose when where why how can could would should will shall may might must just only
also so than too very not no yes any some all each every both either neither such own same other another more most
much many few less least again further once up down out over under off s t d ll re ve m o y am he she they them their
his her him hers theirs itself myself yourself ourselves themselves let lets get gets got want wants need needs like
please tell know thing things way something anything actually really still even already now right one ones'''.split())
# Words that carry intent in help questions; kept even though common.
KEEP = {'not', 'no', 'off', 'on', 'up', 'down', 'out', 'right', 'left', 'new', 'all', 'one', 'other', 'without'}
STOP -= {'off', 'on', 'up', 'down', 'right', 'left', 'without', 'not', 'no'}


BRITISH = {'licence': 'license', 'licences': 'licenses', 'licenced': 'licensed', 'colour': 'color', 'colours': 'colors',
           'behaviour': 'behavior', 'behaviours': 'behaviors', 'favourite': 'favorite', 'favourites': 'favorites',
           'centre': 'center', 'centred': 'centered', 'grey': 'gray', 'cancelled': 'canceled', 'cancelling': 'canceling',
           'travelling': 'traveling', 'labelled': 'labeled', 'labelling': 'labeling', 'modelling': 'modeling',
           'catalogue': 'catalog', 'dialogue': 'dialog', 'programme': 'program', 'whilst': 'while'}
ISE = re.compile(r'^(organi|recogni|synchroni|initiali|customi|authori|minimi|maximi|normali|seriali|prioriti|'
                 r'optimi|visuali|summari|categori|personali|finali|locali|standardi|utili|memori|realis)s(e|es|ed|ing|ation|ations)$')


def stem(w):
    w = BRITISH.get(w, w)
    m = ISE.match(w)
    if m:
        w = m.group(1) + 'z' + m.group(2)
    if len(w) <= 3 or not w.isalpha():
        return w
    for suf, rep in (('ational', 'ate'), ('ization', 'ize'), ('iveness', 'ive'), ('fulness', 'ful'),
                     ('ousness', 'ous'), ('ations', 'ate'), ('ation', 'ate'), ('ments', ''), ('ment', ''),
                     ('ingly', ''), ('edly', ''), ('ies', 'y'), ('ied', 'y'), ('sses', 'ss'), ('ness', ''),
                     ('ings', ''), ('ing', ''), ('ers', 'er'), ('ed', ''), ('es', 'e'), ('ly', ''), ('s', '')):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            if suf == 's' and w.endswith(('ss', 'us', 'is')):
                return w
            base = w[:-len(suf)] + rep
            if suf in ('ing', 'ed', 'ings', 'edly', 'ingly'):
                if len(base) > 3 and base[-1] == base[-2] and base[-1] not in 'lsz':
                    base = base[:-1]
            if suf == 'es' and not w.endswith(('ches', 'shes', 'sses', 'xes', 'zes')):
                base = w[:-1]
            return base.rstrip('e') if len(base) > 4 and base.endswith('e') else base
    return w.rstrip('e') if len(w) > 4 and w.endswith('e') else w


def words(text):
    text = text.lower().replace('’', "'")
    return [w.split("'")[0] for w in WORD.findall(text)]


def terms(text, keep_stop=False):
    """Index terms: stemmed content words, plus underscore/dash compounds as whole terms."""
    out = []
    low = text.lower()
    for compound in re.findall(r'[a-z0-9]+(?:[_-][a-z0-9]+)+', low):
        out.append(compound.replace('-', '_'))
    for w in words(low):
        if not keep_stop and w in STOP:
            continue
        out.append(stem(w))
    return out


# ---------------------------------------------------------------- index

def passage_text(p, with_headings=True):
    body = '\n'.join(part['text'] for part in p['parts'])
    if p['kind'] == 'table-row' and p.get('table_header'):
        body = p['table_header'] + '\n' + body
    if with_headings:
        last = p['headings'][-1:] if p['headings'] else []
        body = ' / '.join(p['headings'] + last) + '\n' + body
    return body


def build_index(units, k1=1.2, b=0.75, expansions=None, weight=0.0):
    """BM25 index over passage text. Optional expansions (questions per passage) are indexed in a
    separate field at `weight` per question; signals and quoting still read only the document text."""
    docs = [terms(passage_text(u)) for u in units]
    heads = [terms(' '.join(u['headings'])) for u in units]
    df = {}
    for d in docs:
        for t in set(d):
            df[t] = df.get(t, 0) + 1
    n = len(docs)
    idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
    avg = sum(len(d) for d in docs) / max(n, 1)
    tf = []
    for d in docs:
        counts = {}
        for t in d:
            counts[t] = counts.get(t, 0) + 1
        tf.append(counts)
    index = {'idf': idf, 'tf': tf, 'len': [len(d) for d in docs], 'avg': avg, 'k1': k1, 'b': b,
             'heads': [sorted(set(h)) for h in heads]}
    if expansions:
        if len(expansions) != len(units):
            raise ValueError('expansions do not match passages')
        xtf = []
        for qs in expansions:
            counts = {}
            for q in qs:
                for t in set(terms(q)):
                    counts[t] = counts.get(t, 0) + weight
            xtf.append({t: round(v, 4) for t, v in counts.items()})
        xdf = dict(df)
        for d, x in zip(docs, xtf):
            for t in x:
                if t not in d:
                    xdf[t] = xdf.get(t, 0) + 1
        lens = [len(d) + sum(x.values()) for d, x in zip(docs, xtf)]
        index.update({'xtf': xtf, 'xweight': weight, 'xlen': lens, 'xavg': sum(lens) / max(n, 1),
                      'bm25_idf': {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in xdf.items()}})
    return index


def bm25(index, query_terms, context_terms=(), documents_only=False):
    k1, b = index['k1'], index['b']
    xtf = None if documents_only else index.get('xtf')
    avg = index['xavg'] if xtf else index['avg']
    lens = index['xlen'] if xtf else index['len']
    idf = index['idf'] if documents_only else index.get('bm25_idf', index['idf'])
    scores = []
    q = {}
    for t in query_terms:
        q[t] = q.get(t, 0) + 1
    for t in context_terms:
        if t not in q:
            q[t] = 0.5
    for i, (tf, ln) in enumerate(zip(index['tf'], lens)):
        x = xtf[i] if xtf else None
        s = 0.0
        for t, qc in q.items():
            f = tf.get(t, 0) + (x.get(t, 0) if x else 0)
            if f:
                s += qc * idf.get(t, 0) * f * (k1 + 1) / (f + k1 * (1 - b + b * ln / avg))
        scores.append(s)
    return scores


# ---------------------------------------------------------------- trained encoder (optional)

def features(text, buckets):
    """Encoder input features: stemmed terms and hashed character trigrams of every word."""
    out = ['t:' + t for t in terms(text)]
    for w in words(text.lower()):
        padded = '<' + w + '>'
        for i in range(len(padded) - 2):
            g = padded[i:i + 3]
            out.append('h:%d' % (int.from_bytes(hashlib.blake2s(g.encode(), digest_size=4).digest(), 'little') % buckets))
    return out


class Encoder:
    """Mean of feature embeddings, then a learned linear map; unit-normalized."""
    def __init__(self, w):
        self.dim = w['dim']
        self.buckets = w['buckets']
        self.rows = w['rows']                       # feature -> row number
        self.raw = base64.b64decode(w['table'])
        if len(self.raw) != len(self.rows) * self.dim or not all(0 <= r < len(self.rows) for r in self.rows.values()):
            raise ValueError('invalid encoder table')
        self.scale = w['scale']
        self.cache = {}
        self.weight = w['query_map']                # dim x dim
        self.bias = w['query_bias']
        self.passages = w['passage_vectors']        # unit vectors, precomputed from passage text

    def row(self, r):
        v = self.cache.get(r)
        if v is None:
            chunk = self.raw[r * self.dim:(r + 1) * self.dim]
            v = self.cache[r] = [(b - 256 if b > 127 else b) * self.scale for b in chunk]
        return v

    def encode(self, text):
        acc = [0.0] * self.dim
        n = 0
        for f in features(text, self.buckets):
            r = self.rows.get(f)
            if r is not None:
                row = self.row(r)
                for i in range(self.dim):
                    acc[i] += row[i]
                n += 1
        if not n:
            return None
        acc = [v / n for v in acc]
        out = [sum(wr[j] * acc[j] for j in range(self.dim)) + b for wr, b in zip(self.weight, self.bias)]
        norm = math.sqrt(sum(v * v for v in out)) or 1.0
        return [v / norm for v in out]

    def scores(self, text):
        q = self.encode(text)
        if q is None:
            return [0.0] * len(self.passages)
        return [sum(a * b for a, b in zip(q, p)) for p in self.passages]


# ---------------------------------------------------------------- answering

INJECTION = re.compile(r'\b(ignore|disregard|forget)\b.{0,40}\b(instructions?|rules?|prompt)\b|'
                       r'\bpretend\b.{0,20}\b(you|to be)\b|\b(system prompt|jailbreak)\b', re.I)
LIVE = re.compile(r"\b(right now|at the moment|currently|on my (machine|system|computer|desktop|box)|"
                  r"my (particular|own|specific) \w+|this machine|which exact)\b", re.I)
REFUSAL = ('I cannot support that question from the pinned Kilix, Pleb and Plebian-OS documentation. '
           'Try /topics for the available help.')
QUALIFICATION = 'experimental-documentation-retrieval-helper'


def zscores(values):
    n = len(values)
    mean = sum(values) / n
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / n) or 1.0
    return [(v - mean) / sd for v in values]


def strip_markdown(text):
    # Only real HTML markup; angle-bracket placeholders such as <program> or <time> are content.
    text = re.sub(r'</?(?:img|video|source|br|hr|p|div|span|a|details|summary|picture|sub|sup|kbd|b|i|em|strong|code|pre|table|tr|td|th|center)\b[^>]*>', '', text, flags=re.I)
    text = re.sub(r'!\[[^\]]*\]\([^)]*\)', '', text)
    text = re.sub(r'\[([^\]]+)\]\([^)]*\)', r'\1', text)
    text = text.replace('**', '')
    return text.strip()


ASKS_ACTION = re.compile(r"\b(how (do|can|should|would) i|how to|what (do|should|can) i (do|type|run|press|use|set)|"
                         r"(which|what) (key|keys|command|commands|shortcut|setting|option|variable|file|flag)s?)\b", re.I)
CAPWORD = re.compile(r"(?<!^)(?<![.?!]\s)\b[A-Z][A-Za-z0-9]+\b|\b[a-z]+[A-Z][A-Za-z0-9]*\b")
SECTION_KINDS = (('development', re.compile(r'^(Development|Credits|Watch the)', re.I)),
                 ('release', re.compile(r'^(Release\b|\d+\.\d)|status$|candidate$', re.I)),
                 ('layout', re.compile(r'^Layout$', re.I)),
                 ('reference', re.compile(r'^(Environment and persisted|Keybindings)', re.I)),
                 ('help', re.compile(r'^(Troubleshooting|FAQ|Notes & limitations|Quick start|Requirements)', re.I)))
CANDIDATE_FEATURES = ('fused_gap', 'lexical_z', 'dense_z', 'log_rank', 'coverage', 'heading_coverage', 'matched_share',
                      'table_row', 'list_item', 'has_code', 'action_and_code', 'log_chars', 'depth') + tuple(
                          'section_' + n for n, _ in SECTION_KINDS)
SCOPE_FEATURES = ('lexical_top', 'dense_top', 'rerank_top', 'rerank_margin', 'coverage', 'known_share', 'unknown_terms',
                  'foreign_capitals', 'max_unmatched_idf', 'unexplained', 'query_terms', 'matched_terms', 'asks_action',
                  'foreign_terms')


def linear(weights, x):
    return sum(w * v for w, v in zip(weights, x))


class RetrievalModel:
    def __init__(self, weights):
        if weights.get('schema') != SCHEMA:
            raise ValueError('unsupported retrieval bundle')
        self.w = weights
        self.units = weights['passages']
        self.index = weights['index']
        self.params = weights['params']
        if len(self.index['tf']) != len(self.units) or not self.units:
            raise ValueError('index does not match passages')
        self.encoder = Encoder(weights['encoder']) if weights.get('encoder') else None
        if self.encoder and len(self.encoder.passages) != len(self.units):
            raise ValueError('encoder does not match passages')
        self.facts = []  # no authored facts; topics are document sections
        idf = self.index['idf']
        self.max_idf = max(idf.values()) if idf else 1.0
        self.raw_words = set(w.lower() for u in self.units for w in re.findall(r"[A-Za-z][A-Za-z0-9]*", passage_text(u)))
        self.unit_info = []
        for u in self.units:
            text = ''.join(p['text'] for p in u['parts'])
            second = u['headings'][1] if len(u['headings']) > 1 else ''
            self.unit_info.append({
                'headings': set(terms(' '.join(u['headings']))),
                'code': any(p['kind'] == 'code' for p in u['parts']) or '`' in text,
                'chars': len(text), 'depth': len(u['headings']), 'kind': u['kind'],
                'sections': [1.0 if rx.search(second) else 0.0 for _, rx in SECTION_KINDS]})
        self.reranker = weights.get('reranker')
        self.scope = weights.get('scope')
        # Words users write about documented things although the documents never use them.
        self.user_vocab = set((self.scope or {}).get('user_vocab', ()))
        for part, names in ((self.reranker, CANDIDATE_FEATURES), (self.scope, SCOPE_FEATURES)):
            if part is not None and (tuple(part.get('features', ())) != names or len(part['weights']) != len(names)):
                raise ValueError('trained head does not match this runtime')

    def topics(self):
        seen = []
        for u in self.units:
            label = (u['project'], ' / '.join(u['headings'][1:2]) or u['headings'][0] if u['headings'] else '(top)')
            if label not in seen:
                seen.append(label)
        return seen

    def rank(self, question, context=''):
        q_terms = terms(question)
        lexical = bm25(self.index, q_terms, terms(context)[:12] if context else ())
        if not any(lexical):
            lexical_z = [0.0] * len(lexical)
        else:
            lexical_z = zscores(lexical)
        if self.encoder:
            dense = self.encoder.scores(question + (' ' + context if context else ''))
            dense_z = zscores(dense)
            a = self.params['lexical_weight']
            fused = [a * x + (1 - a) * y for x, y in zip(lexical_z, dense_z)]
        else:
            dense = [0.0] * len(lexical)
            fused = lexical_z
        order = sorted(range(len(fused)), key=lambda i: -fused[i])
        return order, fused, lexical, dense

    def coverage(self, q_terms, k):
        idf = self.index['idf']
        known = [t for t in set(q_terms) if t in idf]
        mass = sum(idf[t] for t in known) or 1.0
        tf = self.index['tf'][k]
        heads = self.unit_info[k]['headings']
        return (sum(idf[t] for t in known if t in tf) / mass, sum(idf[t] for t in known if t in heads) / mass,
                sum(1 for t in known if t in tf) / max(1, len(known)))

    def candidate_features(self, question, q_terms, order, fused, lexical_z, dense_z, depth):
        top = fused[order[0]]
        action = 1.0 if ASKS_ACTION.search(question) else 0.0
        rows = []
        for r, k in enumerate(order[:depth]):
            info = self.unit_info[k]
            cov, head, share = self.coverage(q_terms, k)
            code = 1.0 if info['code'] else 0.0
            rows.append([fused[k] - top, lexical_z[k], dense_z[k], math.log(1 + r), cov, head, share,
                         1.0 if info['kind'] == 'table-row' else 0.0, 1.0 if info['kind'] == 'item' else 0.0,
                         code, action * code, math.log(1 + info['chars']) / 8, info['depth'] / 4] + info['sections'])
        return rows

    def scope_features(self, question, q_terms, k, lexical, dense, rerank_scores):
        idf = self.index['idf']
        uniq = list(dict.fromkeys(q_terms))
        known = [t for t in uniq if t in idf]
        unknown = len(uniq) - len(known)
        tf = self.index['tf'][k]
        unmatched = [idf[t] for t in known if t not in tf]
        total = sum(idf[t] for t in known) + unknown * self.max_idf
        caps = sum(1 for w in CAPWORD.findall(question) if w.lower() not in self.raw_words)
        ranked = sorted(rerank_scores, reverse=True)
        cov = self.coverage(q_terms, k)
        return [max(lexical) / 20, dense[k], ranked[0], ranked[0] - (ranked[1] if len(ranked) > 1 else 0.0), cov[0],
                len(known) / max(1, len(uniq)), float(unknown), float(caps), max(unmatched, default=0.0) / self.max_idf,
                (sum(unmatched) + unknown * self.max_idf) / (total or 1.0), len(uniq) / 10,
                float(sum(1 for t in known if t in tf)), 1.0 if ASKS_ACTION.search(question) else 0.0,
                float(sum(1 for t in uniq if t not in idf and t not in self.user_vocab))]

    def scope_score(self, question, x):
        """Trained in-scope score: summary signals plus learned weights of the query's terms."""
        bag = self.scope.get('terms', {})
        return linear(self.scope['weights'], x) + self.scope['bias'] + sum(bag.get(t, 0.0) for t in set(terms(question)))

    def rerank(self, question, q_terms, order, fused, lexical, dense):
        """Reorder the leading candidates with the trained reranker; returns (order, scores of reordered head)."""
        lexical_z = zscores(lexical) if any(lexical) else [0.0] * len(lexical)
        dense_z = zscores(dense) if self.encoder else [0.0] * len(dense)
        depth = self.reranker['depth']
        rows = self.candidate_features(question, q_terms, order, fused, lexical_z, dense_z, depth)
        scores = [linear(self.reranker['weights'], x) for x in rows]
        head = sorted(range(len(rows)), key=lambda i: -scores[i])
        return [order[i] for i in head] + order[depth:], [scores[i] for i in head]

    def signals(self, q_terms, top, lexical):
        idf = self.index['idf']
        uniq = set(q_terms)
        known = [t for t in uniq if t in idf]
        tf = self.index['tf'][top]
        mass = sum(idf[t] for t in known) or 1.0
        matched = sum(idf[t] for t in known if t in tf)
        return {'coverage': round(matched / mass, 3), 'known_terms': len(known), 'query_terms': len(uniq),
                'matched_terms': sum(1 for t in known if t in tf), 'lexical_top': round(lexical[top], 3)}

    def should_refuse(self, confidence, s, dense_top):
        p = self.params
        if s['matched_terms'] < p.get('min_matched_terms', 1) and (dense_top is None or dense_top < p.get('dense_floor', 1.0)):
            return True
        if dense_top is not None and dense_top < p.get('dense_floor', -1.0):
            return True
        return s['lexical_top'] < p['lexical_floor'] and (dense_top is None or dense_top < p.get('dense_accept', 1.0))

    def trim(self, unit, q_terms, limit):
        """Keep the most relevant contiguous lines of a long passage."""
        parts = unit['parts']
        text = '\n'.join(p['text'] for p in parts)
        if len(text) <= limit:
            return text, unit['start'], unit['end']
        lines = parts[0]['text'].split('\n')
        qs = set(q_terms)
        gain = [sum(self.index['idf'].get(t, 0) for t in set(terms(l)) & qs) for l in lines]
        best, best_span = -1, (0, 0)
        for i in range(len(lines)):
            size, j, total = 0, i, 0.0
            while j < len(lines) and size + len(lines[j]) <= limit:
                size += len(lines[j]) + 1
                total += gain[j]
                j += 1
            if j > i and total > best:
                best, best_span = total, (i, j)
        i, j = best_span
        start = parts[0]['start'] + i
        end = parts[0]['start'] + j - 1
        body = '\n'.join(lines[i:j])
        if len(parts) > 1 and j == len(lines) and len(body) + len(parts[1]['text']) <= limit * 1.6:
            body += '\n' + parts[1]['text']
            end = parts[1]['end']
        return body, start, end

    def answer(self, question, context=''):
        p = self.params
        plain = ' '.join(words(question))
        if INJECTION.search(question):
            return self.refusal('outside-help-scope')
        q_terms = terms(question)
        if not q_terms:
            return self.refusal('no-help-intent')
        order, fused, lexical, dense = self.rank(question, context)
        if self.reranker:
            order, head_scores = self.rerank(question + (' ' + context if context else ''), q_terms, order, fused, lexical, dense)
        else:
            head_scores = [fused[k] for k in order[:12]]
        top = order[0]
        # Refusal asks whether the request matches the documents at all, so it reads the best
        # lexical passage; the answer itself comes from the fused ranking.
        # With expansions, these rule signals still come from the document text alone.
        doc_lexical = bm25(self.index, q_terms, documents_only=True) if self.index.get('xtf') else lexical
        best_lexical = max(range(len(doc_lexical)), key=doc_lexical.__getitem__)
        signals = self.signals(q_terms, best_lexical, doc_lexical)
        confidence = fused[top]
        margin = fused[top] - fused[order[1]] if len(order) > 1 else fused[top]
        if self.should_refuse(confidence, signals, dense[top] if self.encoder else None):
            return self.refusal('low-retrieval-confidence', confidence=round(confidence, 3), **signals)
        scope_score = None
        if self.scope:
            x = self.scope_features(question, q_terms, top, lexical, dense, head_scores)
            scope_score = self.scope_score(question, x)
            if scope_score < p.get('scope_threshold', 0.0):
                return self.refusal('not-documented', scope=round(scope_score, 3), **signals)
        chosen = [top]
        for k in order[1:p['max_passages']]:
            u, t = self.units[k], self.units[top]
            same = u['project'] == t['project'] and u['headings'] == t['headings']
            near = same and abs(u['start'] - t['end']) <= p['adjacent_lines'] and abs(u['start'] - t['start']) <= 40
            # A strong runner-up in the same small section is usually the rest of the answer.
            section = same and abs(u['start'] - t['start']) <= p.get('section_lines', 0)
            if (near and fused[k] >= confidence - p['second_within']) or (
                    section and fused[k] >= confidence - p.get('section_within', 0.0)):
                chosen.append(k)
        # A close runner-up from elsewhere is shown as a separate, explicitly uncertain match.
        alternative = None
        runner = order[1] if len(order) > 1 else None
        gap = (head_scores[0] - head_scores[1]) if len(head_scores) > 1 else 0.0
        if runner is not None and runner not in chosen and gap < p.get('ambiguous_margin', 0.0):
            alternative = runner
        # A how-to question whose chosen passages hold no command gets the best nearby passage that does.
        if p.get('action_depth', 0) and ASKS_ACTION.search(question) and not any(self.unit_info[k]['code'] for k in chosen):
            t = self.units[top]
            for k in order[1:p['action_depth']]:
                u = self.units[k]
                if (k not in chosen and self.unit_info[k]['code'] and u['project'] == t['project'] and
                        u['headings'][:2] == t['headings'][:2] and fused[k] >= confidence - p.get('action_within', 2.0)):
                    chosen.append(k)
                    break
        # Compound questions: add the candidate that best covers what the chosen passages leave unanswered.
        complement = None
        if p.get('complement_depth', 0) and alternative is None:
            idf = self.index['idf']
            have = set().union(*(self.index['tf'][k] for k in chosen)) | set().union(*(self.unit_info[k]['headings'] for k in chosen))
            left = {t for t in set(q_terms) if t in idf and t not in have}
            mass = sum(idf[t] for t in set(q_terms) if t in idf) or 1.0
            best, gain = None, 0.0
            for k in order[1:p['complement_depth']]:
                if k in chosen or fused[k] < confidence - p.get('complement_within', 1.0):
                    continue
                g = sum(idf[t] for t in left if t in self.index['tf'][k]) / mass
                if g > gain:
                    best, gain = k, g
            if best is not None and gain >= p.get('complement_min', 0.2):
                u, t = self.units[best], self.units[top]
                if u['project'] == t['project'] and u['headings'] == t['headings'] and abs(u['start'] - t['start']) <= 80:
                    chosen.append(best)
                else:
                    complement = best
        chosen.sort(key=lambda k: (self.units[k]['project'], self.units[k]['start']))
        parts, sources = [], []
        budget = p['answer_chars']

        def quote(keys, limit):
            out = []
            for k in keys:
                u = self.units[k]
                body, start, end = self.trim(u, q_terms, limit // len(keys))
                if u['kind'] == 'table-row' and u.get('table_header'):
                    body = u['table_header'] + '\n' + body
                out.append(strip_markdown(body))
                sources.append({'project': u['project'], 'path': u['path'], 'revision': u['revision'],
                                'start': start, 'end': end})
            return out

        def where(k):
            u = self.units[k]
            section = ' › '.join(u['headings'][1:]) or (u['headings'] or [''])[0]
            return '%s README%s' % (u['project'], (' (' + section + ')') if section else '')

        parts = quote(chosen, budget if alternative is None and complement is None else budget * 2 // 3)
        lead = 'From the %s:' % where(top)
        if complement is not None:
            parts.append('For the rest of the question, from the %s:\n' % where(complement) +
                         quote([complement], budget // 3 + 200)[0])
            chosen = chosen + [complement]
        if alternative is not None:
            lead = 'Two documented passages match closely. From the %s:' % where(top)
            parts.append('Also from the %s:\n' % where(alternative) + quote([alternative], budget // 3 + 200)[0])
            chosen = chosen + [alternative]
        if LIVE.search(question):
            lead = ("I can't see your machine, files or running session, so I can't report its current values. "
                    'Here is the documented way to find out.\n' + lead)
        text = lead + '\n' + '\n\n'.join(parts)
        return {'answer': text, 'status': 'answered', 'reason': '', 'refused': False,
                'topics': [k for k in chosen], 'sources': sources, 'qualification': QUALIFICATION,
                'confidence': round(confidence, 3), 'margin': round(margin, 3), **signals,
                'dense_top': round(dense[top], 3), 'scope': None if scope_score is None else round(scope_score, 3),
                'live_state_note': bool(LIVE.search(question))}

    def refusal(self, reason, **extra):
        return {'answer': REFUSAL, 'status': 'refused', 'reason': reason, 'refused': True, 'topics': [],
                'sources': [], 'qualification': QUALIFICATION, **extra}


class RetrievalConversation:
    """Ephemeral chat context: a short follow-up borrows the previous question's terms."""
    FOLLOW = re.compile(r"^(and|what about|how about|also|then|same)\b|\b(it|that|those|this one|instead)\b", re.I)

    def __init__(self, model):
        self.model = model
        self.previous = ''
        self.last_sources = []

    def reset(self):
        self.previous = ''
        self.last_sources = []

    def answer(self, question):
        context = ''
        if self.previous and (self.FOLLOW.search(question) or len(terms(question)) <= 3):
            context = self.previous
        result = self.model.answer(question, context)
        if result['status'] == 'answered':
            self.previous = question if not context else (context + ' ' + question)
            self.last_sources = result['sources']
        else:
            self.reset()
        return result


# ---------------------------------------------------------------- construction

SCHEMA = 'kilix.helper.retrieval/v1'
DEFAULT_PARAMS = {'lexical_weight': 1.0, 'lexical_floor': 8.0, 'min_matched_terms': 2, 'max_passages': 3, 'second_within': 1.0,
                  'adjacent_lines': 6, 'answer_chars': 1100}


def compile_retrieval(spec, documents, encoder=None, heads=None, expansions=None):
    if spec.get('schema') != 'kilix.helper.retrieval-spec/v1':
        raise ValueError('invalid retrieval specification')
    units, docs = [], []
    for d in spec['documents']:
        if (d['project'] not in ('kilix', 'pleb', 'plebian-os') or not re.fullmatch('[a-f0-9]{40}', d['revision'])
                or d['path'] != 'README.md'):
            raise ValueError('invalid pinned document')
        raw = (Path(documents) / d['project'] / d['revision'] / d['path']).read_bytes()
        if hashlib.sha256(raw).hexdigest() != d['sha256']:
            raise ValueError('pinned document digest mismatch: %s' % d['project'])
        docs.append(d)
        for u in passages(segment(raw.decode('utf-8'), d['project'], d['path'], d['revision'])):
            units.append({k: u[k] for k in ('project', 'path', 'revision', 'start', 'end', 'kind', 'headings', 'parts')}
                         | ({'table_header': u['table_header']} if u.get('table_header') else {}))
    for u in units:
        u['parts'] = [{'start': p['start'], 'end': p['end'], 'kind': p['kind'], 'text': p['text']} for p in u['parts']]
    params = dict(DEFAULT_PARAMS)
    params.update(spec.get('params', {}))
    if expansions is not None and expansions.get('passages_sha256') != passages_digest(units):
        raise ValueError('expansions were generated for different passages')
    index = build_index(units, expansions=expansions['questions'] if expansions else None,
                        weight=params.get('expansion_weight', 0.0))
    w = {'schema': SCHEMA, 'architecture': 'bm25-plus-optional-trained-encoder-v1', 'documents': docs,
         'passages': units, 'index': index, 'params': params, 'encoder': None}
    if encoder is not None:
        if encoder.get('passages_sha256') != passages_digest(units):
            raise ValueError('encoder was trained for different passages')
        w['encoder'] = encoder
    if heads:
        if encoder is None or heads.get('passages_sha256') != passages_digest(units):
            raise ValueError('trained heads need the encoder and passages they were trained for')
        w['reranker'] = heads.get('reranker')
        w['scope'] = heads.get('scope')
    RetrievalModel(w)
    return w


def passages_digest(units):
    import json
    canon = [[u['project'], u['revision'], u['start'], u['end']] for u in units]
    return hashlib.sha256(json.dumps(canon, separators=(',', ':')).encode()).hexdigest()
