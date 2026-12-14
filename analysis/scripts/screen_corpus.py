#!/usr/bin/env python3
"""The contamination screening, as a runnable procedure.

The article's memorisation result is measured on held-out examples whose
closest training target shares less than a fixed share of its token shingles.
Until now the per-example closeness *values* shipped with the article and the
code that produced them did not, which left one link of that chain
reproducible as data and not as a computation.  This script closes it: it is
the screening, specified completely and runnable on the shipped corpus.

What it does, for a chosen tokenisation and shingle length k:

  1. reads the base corpus's three splits from data/base_corpus/;
  2. takes each example's *target programme* -- the assistant turn, which is
     what a generator could memorise -- and reduces it to the set of its
     k-token shingles;
  3. for every held-out example, computes the largest Jaccard overlap between
     its shingle set and that of any training target;
  4. keeps the example iff that maximum is strictly below the cap;
  5. writes the screening record and the screened subsets in the same formats
     as the files the article ships, and prints the comparison against them.

Two things about this must be stated plainly, because the article's own claim
is that its measurement is held to its own standard.

**It does not reproduce the shipped values exactly.**  The screening the
article's results were measured on was computed by a pipeline whose
tokenisation was not recorded beyond "10-token shingles", and no reading of
"token" tried here returns the same numbers: the closest has a median absolute
error of about 0.03 and places most, not all, of the examples on the same side
of the cap.  The shipped values therefore remain the ones the article's figures
rest on, and this script is what makes the *procedure* auditable, reports how
far each reading is from the shipped one, and lets a reader rebuild the subsets
under a reading of their own choosing.

**What rests on the screening is bounded either way.**  s57 measures the
memorisation result at both ends of the screening axis -- unscreened and
screened -- and both are rises, so the screening sets that result's size and
not its sign.  A reader who prefers the subsets this script builds can take the
result at whichever end their reading implies.

Usage:

    python3 analysis/scripts/screen_corpus.py                      # compare all readings
    python3 analysis/scripts/screen_corpus.py --how ident --write   # rebuild the subsets

Reads data/base_corpus/{train,dev,test}.jsonl and, for the comparison,
data/base_corpus/screening.json.  With --write, writes
data/base_corpus/screening_recomputed.json and
data/heldout_split_recomputed/{dev,test}.jsonl; without it, writes nothing and
only reports.  Writes analysis/results/screen_corpus.json either way.
"""
import argparse, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

SHINGLE_K = 10
CAP = 0.8
# the five readings of "token" the article tries; `ident` is the closest to the
# shipped values and is the default here for that reason alone
HOWS = ('ident', 'word', 'white', 'charnw', 'char')


def load(path):
    with open(path, encoding='utf-8') as fh:
        return [json.loads(ln) for ln in fh if ln.strip()]


def target(row):
    """The assistant turn: the programme a generator could have memorised."""
    for m in row['messages']:
        if m['role'] == 'assistant':
            return m['content']
    return row['messages'][-1]['content']


def tokens(text, how):
    if how == 'charnw':
        return list(re.sub(r'\s+', '', text))
    if how == 'char':
        return list(text)
    if how == 'word':
        return re.findall(r'\w+|[^\w\s]', text)
    if how == 'ident':
        return re.findall(r'[A-Za-z_]\w*|\d+', text)
    return text.split()


def shingles(seq, k):
    return {tuple(seq[i:i + k]) for i in range(max(0, len(seq) - k + 1))}


def max_jaccard(probe, pool):
    best = 0.0
    for other in pool:
        inter = len(probe & other)
        if not inter:
            continue
        j = inter / len(probe | other)
        if j > best:
            best = j
    return best


def screen(train, held, how, k=SHINGLE_K):
    """max Jaccard of every held-out example against the training targets."""
    pool = [shingles(tokens(target(r), how), k) for r in train]
    rows = []
    for r in held:
        sh = shingles(tokens(target(r), how), k)
        rows.append({'id': r['id'], 'max_jaccard': max_jaccard(sh, pool)})
    return rows


def median(v):
    s = sorted(v)
    n = len(s)
    if not n:
        return float('nan')
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def spearman(a, b):
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        rk = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for t in range(i, j + 1):
                rk[order[t]] = avg
            i = j + 1
        return rk
    ra, rb = rank(a), rank(b)
    n = len(a)
    ma, mb = sum(ra) / n, sum(rb) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    da = sum((x - ma) ** 2 for x in ra) ** 0.5
    db = sum((y - mb) ** 2 for y in rb) ** 0.5
    return num / (da * db) if da and db else float('nan')


def run(data='data', results='analysis/results', how=None, cap=CAP,
        k=SHINGLE_K, write=False):
    corpus = os.path.join(data, 'base_corpus')
    train = load(os.path.join(corpus, 'train.jsonl'))
    splits = {'dev': load(os.path.join(corpus, 'dev.jsonl')),
              'test': load(os.path.join(corpus, 'test.jsonl'))}
    shipped = json.load(open(os.path.join(corpus, 'screening.json')))

    out = {'shingle_k': k, 'cap': cap, 'n_train': len(train),
           'readings': {},
           'shipped': {'what': shipped['what'], 'shingle_k': shipped['shingle_k'],
                       'cap': shipped['cap'], 'rule': shipped['rule']},
           'note': ('the shipped values remain the ones the article measures on; '
                    'this script makes the procedure runnable and reports the gap')}

    todo = HOWS if how is None else (how,)
    for reading in todo:
        rec = {'splits': {}}
        for name, held in splits.items():
            rows = screen(train, held, reading, k)
            ship_rows = {r['id']: r['max_jaccard']
                         for r in shipped['splits'][name]['rows']}
            mine = [r['max_jaccard'] for r in rows]
            theirs = [ship_rows[r['id']] for r in rows]
            kept = [r['id'] for r in rows if r['max_jaccard'] < cap]
            kept_ship = [i for i, v in ship_rows.items() if v < cap]
            rec['splits'][name] = {
                'n': len(rows), 'n_kept': len(kept),
                'n_kept_shipped': len(kept_ship),
                'median_abs_error': median([abs(a - b) for a, b in zip(mine, theirs)]),
                'max_abs_error': max(abs(a - b) for a, b in zip(mine, theirs)),
                'spearman_against_shipped': spearman(mine, theirs),
                'same_side_of_cap': sum(1 for a, b in zip(mine, theirs)
                                        if (a < cap) == (b < cap)),
                'shipped_subset_contained': set(kept_ship).issubset(set(kept)),
                'rows': rows,
            }
        tot = sum(v['n'] for v in rec['splits'].values())
        rec['n_total'] = tot
        rec['n_kept_total'] = sum(v['n_kept'] for v in rec['splits'].values())
        rec['same_side_total'] = sum(v['same_side_of_cap'] for v in rec['splits'].values())
        rec['median_abs_error_pooled'] = median(
            [abs(r['max_jaccard'] - {x['id']: x['max_jaccard']
                                     for x in shipped['splits'][name]['rows']}[r['id']])
             for name, v in rec['splits'].items() for r in v['rows']])
        out['readings'][reading] = rec

    best = min(out['readings'], key=lambda r: out['readings'][r]['median_abs_error_pooled'])
    out['closest_reading'] = best
    out['headline'] = {
        'closest_reading': best,
        'median_abs_error': out['readings'][best]['median_abs_error_pooled'],
        'same_side_of_cap': out['readings'][best]['same_side_total'],
        'of': out['readings'][best]['n_total'],
        'kept_by_recomputation': out['readings'][best]['n_kept_total'],
        'kept_by_shipped_values': sum(v['n_kept_shipped']
                                      for v in out['readings'][best]['splits'].values()),
    }

    if write:
        reading = how or best
        rec = out['readings'][reading]
        with open(os.path.join(corpus, 'screening_recomputed.json'), 'w') as fh:
            json.dump({'what': ('maximum Jaccard overlap of %d-token shingles between each '
                                'held-out example and any training target, recomputed by '
                                'analysis/scripts/screen_corpus.py under the "%s" reading '
                                'of token' % (k, reading)),
                       'shingle_k': k, 'cap': cap,
                       'rule': 'an example is in the screened subset iff max_jaccard < cap',
                       'reading': reading,
                       'splits': {name: {'n': v['n'], 'n_screened': v['n_kept'],
                                         'n_near_copy': v['n'] - v['n_kept'],
                                         'rows': v['rows']}
                                  for name, v in rec['splits'].items()}}, fh, indent=1)
        outdir = os.path.join(data, 'heldout_split_recomputed')
        os.makedirs(outdir, exist_ok=True)
        for name, held in splits.items():
            keep = {r['id'] for r in rec['splits'][name]['rows']
                    if r['max_jaccard'] < cap}
            with open(os.path.join(outdir, '%s.jsonl' % name), 'w') as fh:
                for r in held:
                    if r['id'] in keep:
                        fh.write(json.dumps(r) + '\n')

    with open(os.path.join(results, 'screen_corpus.json'), 'w') as fh:
        json.dump({k2: (v if k2 != 'readings' else
                        {r: {kk: (vv if kk != 'splits' else
                                  {n: {a: b for a, b in s.items() if a != 'rows'}
                                   for n, s in vv.items()})
                             for kk, vv in rv.items()}
                         for r, rv in v.items()})
                   for k2, v in out.items()}, fh, indent=1)

    print('screen_corpus  the contamination screening as a procedure')
    print('  %d training targets, cap %.2f, shingles of %d tokens' % (len(train), cap, k))
    print('  reading   kept of total   same side of the cap   median |error|   Spearman')
    for reading in todo:
        r = out['readings'][reading]
        sp = median([v['spearman_against_shipped'] for v in r['splits'].values()])
        print('  %-8s  %3d of %3d       %3d of %3d              %.4f           %.3f'
              % (reading, r['n_kept_total'], r['n_total'], r['same_side_total'],
                 r['n_total'], r['median_abs_error_pooled'], sp))
    h = out['headline']
    print('  closest reading: %s, median |error| %.4f against the shipped values, '
          '%d of %d on the same side of the cap'
          % (h['closest_reading'], h['median_abs_error'], h['same_side_of_cap'], h['of']))
    print('  the shipped values keep %d examples and this recomputation %d'
          % (h['kept_by_shipped_values'], h['kept_by_recomputation']))
    if write:
        print('  wrote screening_recomputed.json and heldout_split_recomputed/')
    else:
        print('  nothing written; pass --write to rebuild the subsets')
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data')
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--how', default=None, choices=HOWS,
                    help='tokenisation; default compares all five')
    ap.add_argument('--cap', type=float, default=CAP)
    ap.add_argument('--k', type=int, default=SHINGLE_K)
    ap.add_argument('--write', action='store_true',
                    help='write the recomputed screening and the screened subsets')
    a = ap.parse_args()
    run(a.data, a.results, a.how, a.cap, a.k, a.write)
