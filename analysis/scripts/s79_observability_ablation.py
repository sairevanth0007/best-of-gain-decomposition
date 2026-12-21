#!/usr/bin/env python3
"""What each logged quantity is worth, by taking it away one at a time.

Table~\\ref{tab:ident} states the five conditions a setting has to meet before
the ledger has four rows, and says for each what is lost if it fails.  Those
entries are arguments.  They can be measurements instead, because the
observability of a row is a property of the log and the log is shipped: delete
a column, run the article's own entry point on what is left, and record which
rows it returns, which it declares absent, and --- for the rows that survive ---
how far they move.

That turns the five conditions into a reporting standard with a price on each
line.  A reader deciding what to log in their own loop learns not only that a
column is needed but what it is worth and what its absence costs the rows that
remain, and a referee can check the claim by deleting the column themselves.

The ablations are of the log and not of the pipeline, so what they measure is
observability: a row declared absent here is one that no reanalysis of such a
log could recover, whatever the loop did.  Where a row survives with a changed
value, the change is reported as a displacement of that row and not as an error,
since neither reading has a truth behind it.

Reads data/params_onepoch.dat, data/ledger_schema.json and fill_ledger.py, and
writes analysis/results/s79_observability_ablation.json, data/ablation.dat and
the per-ablation ledgers under analysis/results/ablation/.  Standard library
only.

Used in Sections S3 and S12.1 of the supplement; Table 1.
"""
import importlib.util, json, os, shutil, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

BUDGET = 625
VALID_BEFORE, VALID_AFTER = 0.347, 0.522
LEVER = 'generating only in 1e6.5-1e7=3.2624'


def load_fill_ledger():
    spec = importlib.util.spec_from_file_location(
        'fill_ledger', os.path.join(HERE, 'fill_ledger.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def write_log(path, rows, columns):
    with open(path, 'w') as fh:
        fh.write(' '.join(columns) + '\n')
        for r in rows:
            fh.write(' '.join(str(r[c]) for c in columns) + '\n')


def read_generated(data):
    rows = []
    with open(os.path.join(data, 'params_onepoch.dat')) as fh:
        head = fh.readline().split()
        i_s, i_p, i_a = head.index('source'), head.index('params'), head.index('accuracy')
        for line in fh:
            f = line.split()
            if len(f) > max(i_s, i_p, i_a) and f[i_s] == 'generated':
                rows.append(dict(source=f[i_s], params=f[i_p], accuracy=f[i_a]))
    return rows


class Args(object):
    pass


def call(fl, log, out, valid=True, lever=True, pairs=None):
    a = Args()
    a.candidates = log
    a.budget = BUDGET
    a.valid_before = VALID_BEFORE if valid else None
    a.valid_after = VALID_AFTER if valid else None
    a.lever = [LEVER] if lever else None
    a.pairs = pairs
    a.out = out
    a.where = None
    a.validate_only = False
    return fl.run(a)


def run(results='analysis/results', data='data'):
    fl = load_fill_ledger()
    rows = read_generated(data)
    adir = os.path.join(results, 'ablation')
    os.makedirs(adir, exist_ok=True)
    tmp = tempfile.mkdtemp(prefix='s79_logs_')

    cases = [
        ('complete', ['accuracy', 'params'], True, True,
         'the log the article ships'),
        ('no_repeat_key', ['accuracy'], True, True,
         'the candidate log without the repeat key'),
        ('no_frozen_control', ['accuracy', 'params'], False, True,
         'no frozen-generator control, so no valid share to contrast'),
        ('no_proposal_lever', ['accuracy', 'params'], True, False,
         'no measured restriction of the proposal'),
        ('score_only', ['accuracy'], False, False,
         'the score alone, which is what most logs hold'),
    ]

    out = dict(budget=BUDGET, cases=[], baseline=None)
    base_rows = None
    for name, cols, valid, lever, label in cases:
        log = os.path.join(tmp, 'log_%s.dat' % name)
        write_log(log, rows, cols)
        rep = call(fl, log, os.path.join(adir, 'ledger_%s' % name),
                   valid=valid, lever=lever)
        filled = rep['rows_filled']
        absent = rep['rows_absent']
        vals = {}
        for k, v in rep['rows'].items():
            if isinstance(v, dict):
                for field in ('gain', 'endpoint', 'ceiling', 'cost'):
                    if isinstance(v.get(field), float):
                        vals[k] = v[field]
                        break
                else:
                    sp = v.get('span')
                    if isinstance(sp, (list, tuple)) and sp:
                        vals[k] = float(sp[0])
            elif isinstance(v, float):
                vals[k] = v
        conds = {c['id']: bool(c['met']) for c in rep.get('conditions', [])
                 if isinstance(c, dict) and 'id' in c}
        case = dict(name=name, label=label, columns=cols,
                    valid_pair=valid, lever=lever,
                    rows_filled=filled, rows_absent=absent,
                    n_filled=len(filled), n_absent=len(absent),
                    values=vals, conditions=conds,
                    conditions_met=sum(1 for v in conds.values() if v),
                    conditions_total=len(conds),
                    reasons={k: v for k, v in rep.get('absent', {}).items()})
        if name == 'complete':
            base_rows = vals
            out['baseline'] = case
        else:
            case['displacement'] = {
                k: (vals[k] - base_rows[k])
                for k in vals
                if base_rows and k in base_rows
                and isinstance(vals[k], float) and isinstance(base_rows[k], float)}
            case['rows_lost'] = sorted(set(out['baseline']['rows_filled'])
                                       - set(filled))
        out['cases'].append(case)

    out['headline'] = dict(
        rows_with_the_whole_log=out['baseline']['n_filled'],
        rows_with_the_score_alone=[c for c in out['cases']
                                   if c['name'] == 'score_only'][0]['n_filled'],
        rows_lost_without_the_repeat_key=[c for c in out['cases']
                                          if c['name'] == 'no_repeat_key'][0]['rows_lost'],
        rows_lost_without_the_control=[c for c in out['cases']
                                       if c['name'] == 'no_frozen_control'][0]['rows_lost'],
        conditions_met_with_the_whole_log=out['baseline']['conditions_met'],
        conditions_met_with_the_score_alone=[c for c in out['cases']
                                             if c['name'] == 'score_only'][0]['conditions_met'])

    with open(os.path.join(results, 's79_observability_ablation.json'), 'w') as fh:
        json.dump(out, fh, indent=2, sort_keys=True, default=str)
    with open(os.path.join(data, 'ablation.dat'), 'w') as fh:
        fh.write('case n_filled n_absent conditions_met rows_filled\n')
        for c in [out['baseline']] + [x for x in out['cases'] if x['name'] != 'complete']:
            fh.write('%s %d %d %d %s\n'
                     % (c['name'], c['n_filled'], c['n_absent'], c['conditions_met'],
                        '|'.join(c['rows_filled']) or 'none'))

    shutil.rmtree(tmp, ignore_errors=True)
    print('s79 the log, one column at a time')
    for c in [out['baseline']] + [x for x in out['cases'] if x['name'] != 'complete']:
        print('  %-18s %-56s %d rows (%s); %d absent (%s); %d of %d conditions met'
              % (c['name'], c['label'], c['n_filled'],
                 ', '.join(c['rows_filled']) or 'none', c['n_absent'],
                 ', '.join(c['rows_absent']) or 'none',
                 c['conditions_met'], c['conditions_total']))
        if c.get('rows_lost'):
            print('%-20s rows lost against the whole log: %s' % ('', ', '.join(c['rows_lost'])))
        for k, v in sorted((c.get('displacement') or {}).items()):
            if abs(v) > 1e-9:
                print('%-20s %s displaced by %+.4f' % ('', k, v))
    h = out['headline']
    print('  so the whole log fills %d rows and the score alone %d, and the repeat key alone '
          'carries %s'
          % (h['rows_with_the_whole_log'], h['rows_with_the_score_alone'],
             ', '.join(h['rows_lost_without_the_repeat_key']) or 'nothing'))
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
