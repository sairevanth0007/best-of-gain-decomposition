#!/usr/bin/env python3
"""Fill in a four-row ledger from one loop's own logs, in one command.

Section~\\ref{sec:checklist} states what a generate--score--fine-tune loop has
to log for the accounting identity to be filled in, and
Section~\\ref{sec:instruments} supplies twenty-two instruments that each read a
piece of it.  Twenty-two scripts is a library and not a procedure, so this file
is the procedure: it takes one file of candidate scores, works out which of the
five observability conditions of Table~\\ref{tab:ident} the file satisfies,
fills the rows those conditions allow, and says which rows are missing and what
would have to be logged to fill them.  It is the entry point a reader applying
this method to their own loop should start from, and the article's own ledger is
one of its outputs rather than a separate calculation.

    python3 analysis/scripts/fill_ledger.py --candidates mylog.tsv \\
        --budget 625 --valid-before 0.347 --valid-after 0.522 \\
        --lever "size band=3.26" --out myledger

The input is whitespace- or comma-separated text with a header line.  The one
required column is the score the loop selects on; `data/ledger_schema.json`
states the whole schema, and `--validate-only` checks a file against it without
computing anything.  Nothing else is required, and every row the input cannot
support is reported as absent with its reason rather than estimated from a
default.

What it fills, and from what:

* **T1 throughput** --- from a valid share before and after whatever
  intervention is being credited, converted on the exact expected maximum of
  $n$ draws from the logged pool (the instrument of \\texttt{s42}).  Needs
  `--valid-before` and `--valid-after`; without them the row is absent, because
  a yield gain that is not measured cannot be converted.
* **T2 selection fidelity** --- the score's error scale from the spread within a
  repeat key (\\texttt{s23}) and, if a file of trusted scores is supplied, from
  the directions of its disagreements (\\texttt{s67}); then the shortfall
  integral over the recovered merit distribution (\\texttt{s59}) at each scale.
  The within-key scale is an upper bound, which \\texttt{s60} measures, and the
  shortfall integral carries the bias \\texttt{s70} measures at the pool's own
  shape, so the row is reported as a span and flagged as such.
* **T3 the proposal** --- each `--lever name=multiplier` priced on the bounded
  curve of the logged pool.  The multipliers are the user's to measure; what
  this tool supplies is the conversion.
* **T4 the total** --- the fitted upper endpoint of the pool's tail
  (\\texttt{s39}) and, where a repeat key is present, the ceiling that follows
  from counting the distinct candidates the generator can reach
  (\\texttt{s62}), with the effective budget and the worth of removing the
  repeats (\\texttt{s63}).

Reads only the files named on the command line.  Writes `<out>.json` and
`<out>.md`.  Standard library only, and no GPU.

Used in Section 12 of the article; Data and Code Availability of the article;
Sections S3 and S12.1 of the supplement.
"""
import argparse, json, math, os, statistics, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import importlib.util


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + '.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


_s59 = _load('s59_ledger_currency')
_s62 = _load('s62_pool_richness')
from lib_stats import norm_cdf, norm_ppf                           # noqa: E402

SCORE_NAMES = ('score', 'accuracy', 'proxy', 'value', 'fitness')
KEY_NAMES = ('key', 'params', 'parameter_count', 'repeat_key', 'arch')
TRUSTED_NAMES = ('trusted', 'full', 'criterion', 'final')


def _split(line):
    return line.replace(',', ' ').split()


def read_table(path, where=None):
    with open(path) as fh:
        lines = [l for l in fh if l.strip() and not l.lstrip().startswith('#')]
    if not lines:
        raise ValueError('%s is empty' % path)
    head = [h.lower() for h in _split(lines[0])]
    rows = []
    for l in lines[1:]:
        f = _split(l)
        if len(f) != len(head):
            continue
        rows.append(dict(zip(head, f)))
    if where:
        col, _, want = where.partition('=')
        col = col.strip().lower()
        if col not in head:
            raise SystemExit('--where names %r, which %s has no column for'
                             % (col, path))
        rows = [r for r in rows if r[col] == want.strip()]
        if not rows:
            raise SystemExit('--where %r kept no rows of %s' % (where, path))
    return head, rows


def pick(head, names):
    for n in names:
        if n in head:
            return n
    return None


def validate(path, where=None):
    """Check a candidate log against the schema and report what it supports."""
    head, rows = read_table(path, where)
    score = pick(head, SCORE_NAMES)
    key = pick(head, KEY_NAMES)
    trusted = pick(head, TRUSTED_NAMES)
    report = dict(path=os.path.basename(path), columns=head, rows=len(rows),
                  score_column=score, key_column=key, trusted_column=trusted,
                  ok=score is not None)
    if score is None:
        report['error'] = ('no score column: one of %s is required'
                           % ', '.join(SCORE_NAMES))
        return report
    bad = 0
    vals = []
    for r in rows:
        try:
            vals.append(float(r[score]))
        except ValueError:
            bad += 1
    report.update(unparsable_scores=bad, n=len(vals))
    if vals:
        report.update(minimum=min(vals), maximum=max(vals),
                      mean=statistics.fmean(vals),
                      sd=statistics.pstdev(vals) if len(vals) > 1 else 0.0)
    if key:
        ks = [r[key] for r in rows]
        report.update(distinct_keys=len(set(ks)),
                      candidates_per_key=len(ks) / max(1, len(set(ks))))
    return report


def within_key_scale(pool):
    """One-way random-effects within-key SD: the instrument of s23."""
    by = {}
    for k, v in pool:
        by.setdefault(k, []).append(v)
    groups = [g for g in by.values() if len(g) >= 2]
    n = sum(len(g) for g in groups)
    G = len(groups)
    if G < 2 or n - G < 2:
        return None
    ssw = sum((x - sum(g) / len(g)) ** 2 for g in groups for x in g)
    return math.sqrt(ssw / (n - G))


def ordering_scale(pairs):
    """The scale s such that P(agree) = Phi(gap/s): the instrument of s67."""
    if len(pairs) < 8:
        return None
    best, bestll = None, None
    s = 0.002
    while s < 0.5:
        ll = 0.0
        for gap, agreed in pairs:
            q = min(max(norm_cdf(gap / s), 1e-9), 1 - 1e-9)
            ll += math.log(q if agreed else 1 - q)
        if bestll is None or ll > bestll:
            bestll, best = ll, s
        s *= 1.02
    return best


def conditions(pool, key_present, valid_pair, pairs_present):
    """The five observability conditions of Table 1, as the input satisfies them."""
    return [
        dict(id='I1', term='T1', met=bool(pool and valid_pair),
             needs='a per-cycle valid share and the score of every candidate',
             missing=None if (pool and valid_pair) else
             'a valid share before and after the intervention being credited'),
        dict(id='I2', term='T2', met=bool(pairs_present or key_present),
             needs='the criterion the cheap score stands in for, on the same '
                   'candidates, or a repeat key to read the score\'s spread off',
             missing=None if (pairs_present or key_present) else
             'either trusted scores for some candidates or a repeat key'),
        dict(id='I3', term='T3', met=False,
             needs='the generator\'s own corpus and a disjoint screened held-out set',
             missing='supplied by the user as a measured multiplier (--lever); '
                     'this tool prices a multiplier and does not measure one'),
        dict(id='I4', term='T4', met=bool(key_present),
             needs='a candidate pool carrying a key that repeats',
             missing=None if key_present else
             'a repeat key, without which only the fitted tail is available'),
        dict(id='I0', term='T1/T3', met=bool(valid_pair),
             needs='a control with the learner frozen and the rest unchanged',
             missing=None if valid_pair else
             'the frozen control\'s valid share, as --valid-before'),
    ]


def run(args):
    if args.validate_only:
        rep = validate(args.candidates, args.where)
        print(json.dumps(rep, indent=1))
        return rep

    head, rows = read_table(args.candidates, args.where)
    score = pick(head, SCORE_NAMES)
    keyc = pick(head, KEY_NAMES)
    if score is None:
        raise SystemExit('no score column in %s: one of %s is required'
                         % (args.candidates, ', '.join(SCORE_NAMES)))
    acc, pool = [], []
    for r in rows:
        try:
            v = float(r[score])
        except ValueError:
            continue
        acc.append(v)
        if keyc:
            pool.append((r[keyc], v))
    acc.sort()
    n, m = len(acc), args.budget
    if n < 30:
        raise SystemExit('%d usable scores is too few to read a pool from' % n)

    out = dict(input=dict(path=os.path.basename(args.candidates), n=n, budget=m,
                          score_column=score, key_column=keyc, where=args.where),
               rows={}, absent={}, notes=[])

    base = _s62.expected_max(acc, m)
    out['operating_point'] = dict(budget=m, expected_best=base,
                                  pool_maximum=max(acc),
                                  pool_sd=statistics.pstdev(acc))

    # ---- T4: the two totals ------------------------------------------------
    fitted = _s62.endpoint_of(acc)
    t4 = dict(fitted_endpoint=fitted,
              headroom_fitted=(fitted - base) if fitted == fitted else None)
    if keyc:
        cnt, f = _s62.spectrum([k for k, _ in pool])
        S, f1, f2 = len(cnt), f.get(1, 0), f.get(2, 0)
        cov, _ = _s62.good_turing_coverage(n, f1)
        c1, _, c1_lo, c1_hi = _s62.chao1(S, n, f1, f2)
        by = {}
        for k, v in pool:
            by.setdefault(k, []).append(v)
        counted = _s62.expected_max([max(v) for v in by.values()], c1)
        n_eff = _s62.rarefaction(cnt, n, S, m) if m <= n else float(S)
        t4.update(distinct_keys=S, coverage=cov, reachable=c1,
                  reachable_lo=c1_lo, reachable_hi=c1_hi,
                  counted_ceiling=counted, headroom_counted=counted - base,
                  effective_budget=n_eff, effective_ratio=n_eff / m,
                  repeats_row=base - _s62.expected_max(acc, n_eff))
        out['notes'].append(
            'the repeat key fills I4, so the total is counted as well as fitted; '
            'the counted route needs no extrapolation about accuracy and is the '
            'one to lean on where the two disagree')
    else:
        out['absent']['T4_counted'] = ('no repeat key column: add one of %s to get '
                                       'the counted ceiling, the effective budget '
                                       'and the worth of removing the repeats'
                                       % ', '.join(KEY_NAMES))
    out['rows']['T4'] = t4

    # ---- T1: throughput ----------------------------------------------------
    if args.valid_before is not None and args.valid_after is not None:
        if not 0 < args.valid_before <= 1 or not 0 < args.valid_after <= 1:
            raise SystemExit('--valid-before and --valid-after are shares in (0, 1]')
        mult = args.valid_after / args.valid_before
        out['rows']['T1'] = dict(
            valid_before=args.valid_before, valid_after=args.valid_after,
            multiplier=mult,
            gain=_s62.expected_max(acc, m * mult) - base,
            note='an upper bound: the conversion holds the per-candidate score '
                 'distribution fixed, so it credits the extra candidates with '
                 'the quality of the ones already there')
    else:
        out['absent']['T1'] = ('--valid-before and --valid-after not given: a yield '
                               'gain cannot become an accuracy without them')

    # ---- T2: selection fidelity -------------------------------------------
    scales = {}
    if keyc:
        s_w = within_key_scale(pool)
        if s_w:
            scales['within_key'] = dict(
                value=s_w, kind='upper bound',
                note='candidates of equal key are not replicates, so this carries '
                     'the genuine spread within a key as if it were score error')
    if args.pairs:
        phead, prows = read_table(args.pairs)
        sa, sb = pick(phead, ('score_a',)), pick(phead, ('score_b',))
        ta, tb = pick(phead, ('trusted_a',)), pick(phead, ('trusted_b',))
        if not all((sa, sb, ta, tb)):
            raise SystemExit('--pairs needs columns score_a score_b trusted_a trusted_b')
        prs = []
        for r in prows:
            try:
                x1, x2, y1, y2 = (float(r[sa]), float(r[sb]), float(r[ta]), float(r[tb]))
            except ValueError:
                continue
            if x1 == x2 or y1 == y2:
                continue
            prs.append((abs(x1 - x2), (x1 > x2) == (y1 > y2)))
        s_o = ordering_scale(prs)
        if s_o:
            scales['ordering'] = dict(
                value=s_o, kind='identified', pairs=len(prs),
                agreement=sum(1 for _, a in prs if a) / len(prs),
                gap_for_075=norm_ppf(0.75) * s_o,
                gap_for_090=norm_ppf(0.90) * s_o,
                note='from the directions of the disagreements alone; needs no '
                     'repeat key and no model of the score\'s size')
    if scales:
        lam = {}
        for name, d in scales.items():
            sg = d['value']
            try:
                pis, mus, vs, _ = _s59.fit_latent(acc, sg)
                G = _s59.Mixture(pis, mus, vs)
                lam[name] = G.emax(m) - _s59.delivered(G, sg, m)
            except Exception as exc:                            # pragma: no cover
                lam[name] = None
                out['notes'].append('the shortfall integral did not converge at the '
                                    '%s scale (%s)' % (name, exc))
        vals = [v for v in lam.values() if v is not None]
        out['rows']['T2'] = dict(
            scales=scales, shortfall=lam,
            span=[min(vals), max(vals)] if vals else None,
            note='the shortfall is already an accuracy and needs no budget '
                 'conversion; the integral is biased at the pool\'s own merit '
                 'shape by an amount a parametric bootstrap measures, so the span '
                 'is to be read as an order of magnitude and the ordering of the '
                 'rows as the result')
    else:
        out['absent']['T2'] = ('neither a repeat key nor a file of trusted scores: '
                               'the largest row of most ledgers cannot be filled, '
                               'and the loop is then credited with what its score '
                               'could not see')

    # ---- T3: the proposal --------------------------------------------------
    levers = []
    for spec in args.lever or []:
        if '=' not in spec:
            raise SystemExit('--lever takes name=multiplier, not %r' % spec)
        name, mu = spec.rsplit('=', 1)
        try:
            mu = float(mu)
        except ValueError:
            raise SystemExit('--lever multiplier %r is not a number' % mu)
        if mu <= 0:
            raise SystemExit('--lever multiplier must be positive')
        levers.append(dict(lever=name.strip(), multiplier=mu,
                           gain=_s62.expected_max(acc, m * mu) - base))
    if levers:
        out['rows']['T3'] = levers
    else:
        out['absent']['T3'] = ('no --lever given: this tool prices a measured '
                               'multiplier and does not measure one, so the '
                               'proposal row needs the user\'s own measurement')

    # ---- the conditions, and the ordering ----------------------------------
    out['conditions'] = conditions(
        acc, bool(keyc),
        args.valid_before is not None and args.valid_after is not None,
        bool(args.pairs))
    out['rows_filled'] = sorted(out['rows'])
    out['rows_absent'] = sorted(out['absent'])

    priced = []
    if 'T1' in out['rows']:
        priced.append(('T1 throughput', out['rows']['T1']['gain']))
    for lv in levers:
        priced.append(('T3 %s' % lv['lever'], lv['gain']))
    if out['rows'].get('T2', {}).get('span'):
        priced.append(('T2 resolution (low end)', out['rows']['T2']['span'][0]))
    priced.sort(key=lambda e: e[1])
    out['ordering_smallest_first'] = [name for name, _ in priced]

    # ---- write -------------------------------------------------------------
    with open(args.out + '.json', 'w') as fh:
        json.dump(out, fh, indent=1)
    with open(args.out + '.md', 'w') as fh:
        fh.write('# Ledger from `%s`\n\n' % os.path.basename(args.candidates))
        fh.write('%d candidates, operating point %d, expected best %.4f, '
                 'pool maximum %.4f.\n\n' % (n, m, base, max(acc)))
        fh.write('| Row | Lever | Multiplier | Gain at %d |\n|---|---|---|---|\n' % m)
        if 'T1' in out['rows']:
            t1 = out['rows']['T1']
            fh.write('| T1 | throughput, %.3f to %.3f valid | %.2fx | %+.4f |\n'
                     % (t1['valid_before'], t1['valid_after'], t1['multiplier'],
                        t1['gain']))
        for lv in levers:
            fh.write('| T3 | %s | %.2fx | %+.4f |\n'
                     % (lv['lever'], lv['multiplier'], lv['gain']))
        if out['rows'].get('T2', {}).get('span'):
            sp = out['rows']['T2']['span']
            fh.write('| T2 | the score\'s own resolution | -- | %+.4f to %+.4f |\n'
                     % (sp[0], sp[1]))
        if t4.get('headroom_counted') is not None:
            fh.write('| T4 | headroom, counted | -- | %+.4f |\n'
                     % t4['headroom_counted'])
        if t4.get('headroom_fitted') is not None:
            fh.write('| T4 | headroom, fitted tail | -- | %+.4f |\n'
                     % t4['headroom_fitted'])
        if t4.get('repeats_row') is not None:
            fh.write('| T1/T2 | removing the repeats | %.2fx | %+.4f |\n'
                     % (m / t4['effective_budget'], t4['repeats_row']))
        fh.write('\n')
        if out['ordering_smallest_first']:
            fh.write('Smallest first: %s.\n\n'
                     % ', '.join(out['ordering_smallest_first']))
        fh.write('## Rows this log cannot fill\n\n')
        if out['absent']:
            for k_, v in sorted(out['absent'].items()):
                fh.write('- **%s**: %s\n' % (k_, v))
        else:
            fh.write('- none\n')
        fh.write('\n## The five conditions\n\n')
        for c in out['conditions']:
            fh.write('- %s (%s): %s%s\n'
                     % (c['id'], c['term'], 'met' if c['met'] else 'not met',
                        '' if c['met'] else ' --- %s' % c['missing']))

    print('fill_ledger: %d candidates, %d rows filled (%s), %d absent (%s)'
          % (n, len(out['rows']), ', '.join(out['rows_filled']),
             len(out['absent']), ', '.join(out['rows_absent']) or 'none'))
    for name, v in priced:
        print('    %-34s %+.5f' % (name, v))
    if t4.get('headroom_counted') is not None:
        print('    %-34s %+.5f (counted) / %s (fitted tail)'
              % ('headroom', t4['headroom_counted'],
                 ('%+.5f' % t4['headroom_fitted'])
                 if t4['headroom_fitted'] is not None else 'n/a'))
    print('  written to %s.json and %s.md' % (args.out, args.out))
    return out


def main():
    ap = argparse.ArgumentParser(
        description='Fill in a four-row accounting ledger from one loop\'s logs.')
    ap.add_argument('--candidates', required=True,
                    help='text table of candidate scores; see data/ledger_schema.json')
    ap.add_argument('--budget', type=int, default=625,
                    help='the operating point, in candidates scored (default 625)')
    ap.add_argument('--valid-before', type=float, default=None,
                    help='valid share of the control, for the throughput row')
    ap.add_argument('--valid-after', type=float, default=None,
                    help='valid share after the intervention being credited')
    ap.add_argument('--lever', action='append', default=None, metavar='NAME=MULT',
                    help='a measured proposal multiplier to price; repeatable')
    ap.add_argument('--pairs', default=None,
                    help='optional table of score_a score_b trusted_a trusted_b')
    ap.add_argument('--out', default='ledger',
                    help='output stem; writes <stem>.json and <stem>.md')
    ap.add_argument('--where', default=None, metavar='COLUMN=VALUE',
                    help='keep only the rows whose COLUMN equals VALUE')
    ap.add_argument('--validate-only', action='store_true',
                    help='check the candidate file against the schema and stop')
    run(ap.parse_args())


if __name__ == '__main__':
    main()
