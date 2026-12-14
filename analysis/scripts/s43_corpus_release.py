#!/usr/bin/env python3
"""The base corpus as a released artefact, verified against what the article says.

The one input of the audited runs that cannot be rebuilt from a public release
is the base corpus: 267 of its 277 source models came from the authors' earlier
NNGPT runs, and a fresh curation from the public LEMUR release yields only 16 to
24 training examples.  The article therefore releases the corpus as data rather
than as a recipe, and this script is the check that the released files are the
ones the article describes.  It introduces no new experiment and no new run: it
reads `data/base_corpus/` and `data/heldout_split_screened/`, and re-derives

  * the split sizes (444 training, 56 development, 54 test examples),
  * the number of distinct source models behind them (277 over all splits, 222
    behind the training split, each contributing one `full` and one `infill`
    example),
  * the provenance of the training examples (426 from `ga-` models and 18 from
    `GenFractalNet` models),
  * that no example id, no source model and no target program is shared between
    the splits,
  * the SHA-256 of every shipped file, against the checksums released with it,
  * and the contamination screening the memorisation result rests on: how many
    held-out examples have a training target sharing at least 80% of their
    10-token shingles (36 of 56 development and 26 of 54 test examples), and
    that the shipped screened subsets are exactly the complements (20 and 28).

One limitation is measured rather than hidden.  The per-example closeness values
are shipped (`data/base_corpus/screening.json`, with the cap of 0.8 and the
shingle length of 10 the screening used), but the code that produced them is not
part of the release, and a reference implementation of "maximum Jaccard overlap
of 10-token shingles against the training targets" does not reproduce them: this
script computes that reference over several tokenisations and reports the closest
agreement, so a reader can see how far a recomputation gets.  The screening is
therefore to be consumed as shipped data, and the subsets as shipped files.
"""
import hashlib
import json
import os
import re
import sys

SHINGLE_K = 10
TOKENISATIONS = ('charnw', 'char', 'word', 'ws', 'ident')


def load(path):
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def target(row):
    for m in reversed(row['messages']):
        if m['role'] == 'assistant':
            return m['content']
    return ''


def source_model(row):
    return os.path.basename(row['meta']['source_path']).split('__')[0]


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


def sha256(path):
    with open(path, 'rb') as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def run(results, data):
    corpus = os.path.join(data, 'base_corpus')
    screened_dir = os.path.join(data, 'heldout_split_screened')
    train = load(os.path.join(corpus, 'train.jsonl'))
    dev = load(os.path.join(corpus, 'dev.jsonl'))
    test = load(os.path.join(corpus, 'test.jsonl'))
    screening = json.load(open(os.path.join(corpus, 'screening.json')))

    out = {'shingle_k': SHINGLE_K}

    # ---- sizes and provenance -------------------------------------------
    splits = {'train': train, 'dev': dev, 'test': test}
    counts = {k: len(v) for k, v in splits.items()}
    sources = {k: {source_model(r) for r in v} for k, v in splits.items()}
    all_sources = set().union(*sources.values())
    prefix = {}
    for r in train:
        name = source_model(r)
        key = 'ga-' if name.startswith('ga-') else name.split('-')[0]
        prefix[key] = prefix.get(key, 0) + 1
    kinds = {}
    for r in train:
        kinds[r['meta'].get('type')] = kinds.get(r['meta'].get('type'), 0) + 1
    out['counts'] = dict(counts, total=sum(counts.values()))
    out['sources'] = dict(
        total=len(all_sources),
        train=len(sources['train']),
        dev=len(sources['dev']),
        test=len(sources['test']),
        train_examples_per_source=sorted({
            sum(1 for r in train if source_model(r) == s) for s in sources['train']}),
    )
    out['provenance'] = dict(train_by_prefix=prefix, train_by_example_type=kinds)

    # ---- disjointness ---------------------------------------------------
    ids = {k: {r['id'] for r in v} for k, v in splits.items()}
    targets = {k: {target(r) for r in v} for k, v in splits.items()}
    out['disjoint'] = {}
    for a, b in (('train', 'dev'), ('train', 'test'), ('dev', 'test')):
        out['disjoint']['%s_%s' % (a, b)] = dict(
            shared_ids=len(ids[a] & ids[b]),
            shared_sources=len(sources[a] & sources[b]),
            shared_targets=len(targets[a] & targets[b]))

    # ---- checksums ------------------------------------------------------
    released = {}
    sums_file = os.path.join(corpus, 'SHA256SUMS.txt')
    for line in open(sums_file):
        digest, name = line.split()
        released[name] = digest
    checks = {}
    for name, digest in sorted(released.items()):
        path = os.path.join(data, name)
        checks[name] = dict(expected=digest, actual=sha256(path),
                            ok=sha256(path) == digest)
    out['checksums'] = dict(files=checks,
                            all_ok=all(c['ok'] for c in checks.values()))

    # ---- the contamination screening ------------------------------------
    cap = screening['cap']
    out['screening'] = dict(cap=cap, shingle_k=screening['shingle_k'], splits={})
    for name, rows in (('dev', dev), ('test', test)):
        rec = screening['splits'][name]
        near = [r['id'] for r in rec['rows'] if not r['screened']]
        keep = [r['id'] for r in rec['rows'] if r['screened']]
        shipped = {r['id'] for r in load(os.path.join(screened_dir, name + '.jsonl'))}
        out['screening']['splits'][name] = dict(
            n=rec['n'], n_near_copy=len(near), n_screened=len(keep),
            screened_file_rows=len(shipped),
            screened_file_matches_cap=(shipped == set(keep)),
            ids_cover_split=(set(r['id'] for r in rec['rows']) == {r['id'] for r in rows}),
            max_jaccard_range=[min(r['max_jaccard'] for r in rec['rows']),
                               max(r['max_jaccard'] for r in rec['rows'])])

    # ---- how far a reference recomputation gets --------------------------
    # The shipped values are the article's; this is the honest measurement of
    # what a reader recomputing them from the corpus alone would obtain.
    ref = {}
    for how in TOKENISATIONS:
        pool = [shingles(tokens(target(r), how), SHINGLE_K) for r in train]
        errs, agree, n = [], 0, 0
        for name, rows in (('dev', dev), ('test', test)):
            shipped = {r['id']: r['max_jaccard']
                       for r in screening['splits'][name]['rows']}
            for r in rows:
                got = max_jaccard(shingles(tokens(target(r), how), SHINGLE_K), pool)
                want = shipped[r['id']]
                errs.append(abs(got - want))
                agree += int((got < cap) == (want < cap))
                n += 1
        errs.sort()
        ref[how] = dict(n=n, median_abs_error=errs[len(errs) // 2],
                        max_abs_error=errs[-1],
                        exact_within_1e4=sum(1 for e in errs if e <= 1e-4),
                        same_side_of_cap=agree)
    best = min(ref, key=lambda h: ref[h]['median_abs_error'])
    out['reference_recomputation'] = dict(
        tokenisations=ref, closest=best,
        reproduces_shipped_values=bool(ref[best]['exact_within_1e4'] == ref[best]['n']),
        note=('the closeness code is not part of the release; the values are, so the '
              'screening is reproducible as data and not as a computation'))

    with open(os.path.join(results, 's43_corpus_release.json'), 'w') as fh:
        json.dump(out, fh, indent=1)

    print('s43 the base corpus as a released artefact')
    print('  splits: %d training, %d development, %d test examples (%d in all)'
          % (counts['train'], counts['dev'], counts['test'], sum(counts.values())))
    print('  source models: %d over all splits, %d behind the training split, each '
          'contributing %s examples'
          % (out['sources']['total'], out['sources']['train'],
             ' and '.join(str(x) for x in out['sources']['train_examples_per_source'])))
    print('  training examples by source family: %s'
          % ', '.join('%s %d' % (k, v) for k, v in sorted(prefix.items(), key=lambda kv: -kv[1])))
    print('  training examples by type: %s'
          % ', '.join('%s %d' % (k, v) for k, v in sorted(kinds.items())))
    for pair, d in out['disjoint'].items():
        print('  %-11s shares %d ids, %d source models and %d target programs'
              % (pair, d['shared_ids'], d['shared_sources'], d['shared_targets']))
    print('  checksums: %d of %d shipped files match the released digests'
          % (sum(1 for c in checks.values() if c['ok']), len(checks)))
    for name, d in out['screening']['splits'].items():
        print('  %-4s %d examples: %d have a training target at or above the cap of %.1f '
              '(near-copies), %d below it; the shipped screened file holds %d rows and %s'
              % (name, d['n'], d['n_near_copy'], cap, d['n_screened'],
                 d['screened_file_rows'],
                 'matches' if d['screened_file_matches_cap'] else 'DOES NOT MATCH'))
    r = ref[best]
    print('  a reference recomputation (%s, k = %d) reproduces the shipped closeness '
          'values in %d of %d examples (median absolute error %.4f, %d of %d on the same '
          'side of the cap), so the screening is consumed as shipped data'
          % (best, SHINGLE_K, r['exact_within_1e4'], r['n'], r['median_abs_error'],
             r['same_side_of_cap'], r['n']))
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
