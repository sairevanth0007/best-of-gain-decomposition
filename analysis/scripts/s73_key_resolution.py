#!/usr/bin/env python3
"""How much of an architecture the repeat key resolves, measured rather than conceded.

Every quantity of this article that counts repeats --- the Good--Turing
coverage, the Chao1 richness, the counted ceiling and the de-duplication row
that Section~\\ref{sec:effbudget} calls the largest purchasable entry of the
ledger --- rests on one key: the parameter count.  The article states the
resulting caution twice, that a parameter count can hold more than one
architecture, so the richness is a lower bound and the counted ceiling with it.
What it does not do is measure the gap, and the gap is measurable here, because
one of the two pools the project ships carries the architectures themselves.

The base corpus ships the target program of each of its 277 source models
together with that model's parameter estimate, so for the models whose estimate
was recorded the question can be asked directly: when two models share a
parameter count, are they the same architecture?  Two structural keys are used,
the call sequence the corpus records and a whitespace- and comment-normalised
skeleton of the program itself, and they are reported side by side so that the
answer does not rest on one reading of "the same architecture".

The generated pool carries no program text, so the same question is asked of it
a second way, which needs no structure at all.  A candidate that is a literal
re-emission of an earlier one scores exactly what that one scored, so a pair
sharing both the parameter count and the score to four decimal places is a
replicate and not merely a key repeat.  How many such coincidences a pool would
show if every key repeat were a *different* architecture is computable by
permuting the scores across the pool at a fixed key, which holds both margins
and destroys only the pairing; the excess over that null is the pool's literal
duplication.  The same test is run on the corpus pool, where the structural
reading is available as a check on it.

The de-duplication row is then re-priced between the two readings: as the
article prices it, with every key repeat counted as a repeat, and with only the
measured literal replicates counted.  Both are reported, because what the data
support is the bracket and not a point.  The richness and the counted ceiling
are given the same treatment, as a curve over the key's architecture
multiplicity rather than at one value of it.

Reads data/base_corpus/{train,dev,test}.jsonl, data/params_onepoch.dat and the
reports of s62 and s63 where they are present.  Writes
analysis/results/s73_key_resolution.json and data/keyres.dat.  Standard library
only.

Used in Section 10 of the article; Sections S3, S7.2 and S10.3 of the
supplement; Figure S38.
"""
import json, math, os, random, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib_stats import wilson                                 # noqa: E402

SEED = 20261206
PERM = 4000
CYCLE_N, RUN25_N, RUN50_N = 25, 625, 1250


# ------------------------------------------------------------------------ #
# the two pools                                                             #
# ------------------------------------------------------------------------ #
def read_pools(data):
    pools = {'generated': [], 'corpus': []}
    with open(os.path.join(data, 'params_onepoch.dat')) as fh:
        head = fh.readline().split()
        i_s, i_p, i_a = head.index('source'), head.index('params'), head.index('accuracy')
        for line in fh:
            f = line.split()
            if len(f) > max(i_s, i_p, i_a) and f[i_s] in pools:
                pools[f[i_s]].append((int(float(f[i_p])), float(f[i_a])))
    return pools


# ------------------------------------------------------------------------ #
# the corpus, as architectures                                              #
# ------------------------------------------------------------------------ #
def skeleton(program):
    """A structural reading of a program: comments, docstrings and all
    whitespace removed, so that two models count as one architecture only when
    their source agrees character for character once laid out identically."""
    p = re.sub(r'#[^\n]*', '', program)
    p = re.sub(r"('''|\"\"\")(.|\n)*?\1", '', p)
    return re.sub(r'\s+', '', p)


def read_corpus_models(data):
    best = {}
    for split in ('train', 'dev', 'test'):
        path = os.path.join(data, 'base_corpus', '%s.jsonl' % split)
        if not os.path.exists(path):
            continue
        with open(path) as fh:
            for line in fh:
                r = json.loads(line)
                meta = r.get('meta', {})
                model = re.sub(r'.*/', '', meta.get('source_path', '')).split('__')[0]
                if not model:
                    continue
                rec = dict(model=model,
                           pe=int(meta.get('param_estimate') or 0),
                           calls=tuple(meta.get('calls') or ()),
                           family=meta.get('family'),
                           skel=skeleton(r['messages'][-1]['content']))
                # one record per source model; the `full` example where there is one
                if model not in best or meta.get('type') == 'full':
                    best[model] = rec
    return list(best.values())


def key_resolution(models, keyname):
    """Distinct structures per parameter count, and the purity of the key."""
    groups = {}
    for m in models:
        groups.setdefault(m['pe'], []).append(m)
    structures = {k: len(set(x[keyname] for x in v)) for k, v in groups.items()}
    same = pairs = 0
    for v in groups.values():
        for i in range(len(v)):
            for j in range(i + 1, len(v)):
                pairs += 1
                if v[i][keyname] == v[j][keyname]:
                    same += 1
    rep = [structures[k] for k, v in groups.items() if len(v) > 1]
    lo, hi = wilson(same, pairs) if pairs else (float('nan'), float('nan'))
    return dict(key=keyname, models=len(models), counts=len(groups),
                distinct_structures=sum(structures.values()),
                structures_per_count=sum(structures.values()) / len(groups),
                candidates_per_count=len(models) / len(groups),
                repeating_counts=len(rep),
                structures_per_repeating_count=(sum(rep) / len(rep)) if rep else float('nan'),
                max_structures_in_one_count=max(rep) if rep else 0,
                pairs_sharing_a_count=pairs, pairs_structurally_identical=same,
                purity=(same / pairs) if pairs else float('nan'),
                purity_lo=lo, purity_hi=hi)


# ------------------------------------------------------------------------ #
# literal replicates, against a permutation null                            #
# ------------------------------------------------------------------------ #
def coincidences(pool):
    seen = {}
    for item in pool:
        seen[item] = seen.get(item, 0) + 1
    return sum(v - 1 for v in seen.values() if v > 1)


def replicate_test(pool, perm=PERM, seed=SEED):
    obs = coincidences(pool)
    keys = [p for p, _ in pool]
    scores = [a for _, a in pool]
    rnd = random.Random(seed)
    null = []
    for _ in range(perm):
        rnd.shuffle(scores)
        null.append(coincidences(list(zip(keys, scores))))
    mu = sum(null) / len(null)
    var = sum((x - mu) ** 2 for x in null) / len(null)
    ge = sum(1 for x in null if x >= obs)
    excess = obs - mu
    return dict(n=len(pool), keys=len(set(keys)), observed=obs,
                null_mean=mu, null_sd=math.sqrt(var),
                p=(ge + 1) / (perm + 1), excess=excess,
                replicate_share=max(0.0, excess) / len(pool),
                key_repeat_share=1.0 - len(set(keys)) / len(pool))


# ------------------------------------------------------------------------ #
# the ledger's de-duplication row between the two readings                   #
# ------------------------------------------------------------------------ #
def expected_max(values, m):
    ys = sorted(values)
    N = len(ys)
    if N == 0 or m <= 0:
        return float('nan')
    tot, prev = 0.0, 0.0
    for i, y in enumerate(ys, start=1):
        cur = (i / N) ** m
        tot += y * (cur - prev)
        prev = cur
    return tot


def n_eff_rarefaction(cnt, n, m):
    """Expected distinct keys a budget of m candidates reaches (rarefaction)."""
    S = len(cnt)
    if m <= 0:
        return 0.0
    if m >= n:
        return float(S)
    lg = math.lgamma

    def logC(a, b):
        if b < 0 or b > a:
            return float('-inf')
        return lg(a + 1) - lg(b + 1) - lg(a - b + 1)

    den = logC(n, m)
    tot = 0.0
    for x in cnt.values():
        if n - x >= m:
            tot += math.exp(logC(n - x, m) - den)
    return S - tot


def chao1(cnt):
    f = {}
    for v in cnt.values():
        f[v] = f.get(v, 0) + 1
    S, f1, f2 = len(cnt), f.get(1, 0), f.get(2, 0)
    return S + (f1 * (f1 - 1) / (2.0 * (f2 + 1)) if f1 else 0.0)


def run(results='analysis/results', data='data'):
    pools = read_pools(data)
    gen = pools['generated']
    acc = [a for _, a in gen]
    cnt = {}
    for p, _ in gen:
        cnt[p] = cnt.get(p, 0) + 1

    models = read_corpus_models(data)
    with_pe = [m for m in models if m['pe']]
    corpus_keys = [key_resolution(with_pe, k) for k in ('calls', 'skel')] if with_pe else []

    rep = {name: replicate_test(pool) for name, pool in pools.items()}

    # ---- the de-duplication row, both readings ---------------------------- #
    delta = rep['generated']['replicate_share']
    rows = []
    for m in (CYCLE_N, RUN25_N, RUN50_N, len(gen)):
        key_eff = n_eff_rarefaction(cnt, len(gen), m)
        lit_eff = m * (1.0 - delta)
        e_nom = expected_max(acc, m)
        rows.append(dict(
            budget=m,
            key_effective=key_eff, key_multiplier=m / key_eff,
            key_gain=e_nom - expected_max(acc, key_eff),
            literal_effective=lit_eff, literal_multiplier=m / lit_eff,
            literal_gain=e_nom - expected_max(acc, lit_eff)))

    # ---- richness and the counted ceiling against the key's multiplicity -- #
    per_key_best = []
    best = {}
    for p, a in gen:
        best[p] = max(best.get(p, -1.0), a)
    per_key_best = list(best.values())
    c1 = chao1(cnt)
    mult_rows = []
    mu_measured = (corpus_keys[0]['structures_per_count'] if corpus_keys else float('nan'))
    for mu in (1.0, 1.5, 2.0, mu_measured, 3.0, 4.0):
        if mu != mu:
            continue
        R = c1 * mu
        mult_rows.append(dict(multiplicity=mu, reachable=R,
                              counted_ceiling=expected_max(per_key_best, R),
                              drawn_share=len(cnt) * mu / R))
    mult_rows.sort(key=lambda r: r['multiplicity'])

    out = dict(seed=SEED, permutations=PERM,
               corpus_structures=corpus_keys,
               replicates=rep,
               dedup_rows=rows,
               ceiling_against_multiplicity=mult_rows,
               chao1_on_keys=c1)

    led = os.path.join(results, 's63_effective_budget.json')
    if os.path.exists(led):
        s63 = json.load(open(led))
        r25 = [r for r in rows if r['budget'] == RUN25_N][0]
        out['headline'] = dict(
            article_dedup_row=s63['headline']['dedup_gain'],
            key_reading=r25['key_gain'],
            literal_reading=r25['literal_gain'],
            bracket_ratio=(r25['key_gain'] / r25['literal_gain']
                           if r25['literal_gain'] > 0 else float('inf')),
            replicate_share=delta,
            key_repeat_share=rep['generated']['key_repeat_share'],
            share_of_key_repeats_that_are_replicates=(
                delta / rep['generated']['key_repeat_share']
                if rep['generated']['key_repeat_share'] else float('nan')))

    os.makedirs(results, exist_ok=True)
    with open(os.path.join(results, 's73_key_resolution.json'), 'w') as fh:
        json.dump(out, fh, indent=2, sort_keys=True)
    os.makedirs(data, exist_ok=True)
    with open(os.path.join(data, 'keyres.dat'), 'w') as fh:
        fh.write('budget key_eff key_mult key_gain lit_eff lit_mult lit_gain\n')
        for r in rows:
            fh.write('%d %.2f %.4f %.6f %.2f %.4f %.6f\n'
                     % (r['budget'], r['key_effective'], r['key_multiplier'], r['key_gain'],
                        r['literal_effective'], r['literal_multiplier'], r['literal_gain']))
        fh.write('# multiplicity reachable counted_ceiling\n')
        for r in mult_rows:
            fh.write('# %.4f %.1f %.4f\n'
                     % (r['multiplicity'], r['reachable'], r['counted_ceiling']))

    # ------------------------------------------------------------------ #
    print('s73 what the repeat key resolves')
    for r in corpus_keys:
        print('  corpus, key = %-5s: %d source models with a recorded parameter count fall in '
              '%d counts and carry %d distinct structures (%.2f per count, %.2f per count drawn '
              'more than once, at most %d in one)'
              % (r['key'], r['models'], r['counts'], r['distinct_structures'],
                 r['structures_per_count'], r['structures_per_repeating_count'],
                 r['max_structures_in_one_count']))
        print('    of the %d pairs sharing a parameter count, %d are the same architecture '
              '(%.4f, 95%% %.4f to %.4f)'
              % (r['pairs_sharing_a_count'], r['pairs_structurally_identical'],
                 r['purity'], r['purity_lo'], r['purity_hi']))
    for name in ('generated', 'corpus'):
        d = rep[name]
        print('  %-9s pool: %d candidates over %d keys, so the key calls %.1f%% of them repeats; '
              'exact (key, score) coincidences %d against a permutation null of %.2f (SD %.2f), '
              'p = %.4f, excess %+.1f -> literal replicates %.2f%% of the pool'
              % (name, d['n'], d['keys'], 100 * d['key_repeat_share'], d['observed'],
                 d['null_mean'], d['null_sd'], d['p'], d['excess'], 100 * d['replicate_share']))
    print('  the de-duplication row between the two readings:')
    for r in rows:
        print('    %5d candidates: by the key %7.1f distinct (x%.3f) worth %+.4f; '
              'by literal replicates %7.1f (x%.3f) worth %+.4f'
              % (r['budget'], r['key_effective'], r['key_multiplier'], r['key_gain'],
                 r['literal_effective'], r['literal_multiplier'], r['literal_gain']))
    if 'headline' in out:
        h = out['headline']
        print('    so the row the article prices at %+.4f is bracketed by %+.4f and %+.4f, '
              'a factor of %.0f, and %.1f%% of the key\'s repeats are replicates'
              % (h['article_dedup_row'], h['literal_reading'], h['key_reading'],
                 h['bracket_ratio'], 100 * h['share_of_key_repeats_that_are_replicates']))
    print('  the counted ceiling against the key\'s architecture multiplicity:')
    for r in mult_rows:
        print('    %.2f architectures per key -> %.0f reachable, counted ceiling %.4f'
              % (r['multiplicity'], r['reachable'], r['counted_ceiling']))
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
