#!/usr/bin/env python3
"""A stopping rule that needs nothing but the selection-score log.

Section 6.4 gives two stopping rules read off the held-out loss and its ratio
to the training loss.  Both require a held-out probe in every cycle, which the
loops in this literature do not log; a rule that is to be applied to a
published loop may use only the one quantity every such loop records, the best
score of each cycle.

Section 6.1 supplies the theory.  If the loop behaves as a fixed sampler, the
cycle holding the best candidate so far is a record time, the probability that
no record falls in cycles c+1 .. c+m is c/(c+m), and so the chance that waiting
m more cycles produces any new best at all is m/(c+m), whatever the
distribution of the candidates.  A patience rule follows: stop k cycles after
the last record.  Its false-stop probability under the sampling null is
computable in closed form, and because the record test of Section 6.1 does not
reject, that null is the one the loop is in.

The script evaluates patience k on the six 50-cycle runs, where the per-cycle
best accuracy is available for every cycle, and reports the cycles used, the
candidates saved and the best accuracy forgone against running the full
horizon.  It also reports, for the 18 audited runs, where each rule would have
fired from the record times alone, and the closed-form chance of a later record
at the moment each rule fires.

Reads only data/percycle50.dat and analysis/results/s5_record_test.json (both
produced earlier in this project).  Writes
analysis/results/s25_record_stop.json and data/recstop.dat.

Used in Section 6.4 (sec:stoprule), its table and the reporting checklist.
"""
import json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

RUNS = [('qwenvanilla', 'Qwen V'), ('qwenllmatic', 'Qwen L'),
        ('deepseekvanilla', 'DeepSeek V'), ('deepseekllmatic', 'DeepSeek L'),
        ('mistralvanilla', 'Mistral V'), ('mistralllmatic', 'Mistral L')]
PATIENCE = [3, 5, 8, 10, 12, 15, 20, 25]
CAND_PER_CYCLE = 25


def _records(v):
    out, b = [], -1.0
    for i, x in enumerate(v, 1):
        if x > b:
            b = x
            out.append(i)
    return out


def _fire(rec, k, horizon):
    for c in range(1, horizon + 1):
        last = max(x for x in rec if x <= c)
        if c - last >= k:
            return c
    return horizon


def run(results, data):
    with open(os.path.join(data, 'percycle50.dat')) as fh:
        hdr = fh.readline().split()
        rows = [ln.split() for ln in fh if ln.strip()]
    idx = {h: i for i, h in enumerate(hdr)}
    series = {lab: [float(r[idx[key + 'best']]) for r in rows] for key, lab in RUNS}

    s5 = json.load(open(os.path.join(results, 's5_record_test.json')))

    per_k = []
    for k in PATIENCE:
        rec_runs = []
        for lab, v in series.items():
            rec = _records(v)
            stop = _fire(rec, k, 50)
            best_stop = max(v[:stop])
            best_all = max(v)
            rec_runs.append(dict(run=lab, stop=stop, forgone=best_all - best_stop,
                                 saved=(50 - stop) * CAND_PER_CYCLE,
                                 last_record=max(x for x in rec if x <= stop)))
        f = [r['forgone'] for r in rec_runs]
        u = [r['stop'] for r in rec_runs]
        per_k.append(dict(k=k, mean_forgone=sum(f) / len(f), max_forgone=max(f),
                          zero_cost_runs=sum(1 for x in f if x <= 1e-12),
                          mean_cycles=sum(u) / len(u),
                          mean_saved_share=1 - sum(u) / len(u) / 50,
                          mean_saved=sum(r['saved'] for r in rec_runs) / len(rec_runs),
                          runs=rec_runs))

    # where each patience would fire over all 18 audited runs, from record times only
    allruns = []
    for horizon_key, horizon in (('h25', 25), ('h50', 50)):
        for r in s5[horizon_key]['runs']:
            rec = r['record_cycles']
            e = dict(run=r['run'], horizon=horizon, records=len(rec), last_record=max(rec))
            for k in PATIENCE:
                c = _fire(rec, k, horizon)
                e['fire_%d' % k] = c
                e['further_record_prob_%d' % k] = (horizon - c) / horizon if c < horizon else 0.0
            allruns.append(e)

    # closed-form false-stop probability of patience k at cycle c under the sampling null
    theory = []
    for k in PATIENCE:
        rows_t = []
        for c in (10, 20, 30, 40):
            if c + k <= 50:
                rows_t.append(dict(c=c, p_no_record_next_k=c / (c + k),
                                   p_record_in_remaining=(50 - c) / 50))
        theory.append(dict(k=k, at=rows_t))

    chosen = next(t for t in per_k if t['k'] == 20)
    cheap = next(t for t in per_k if t['k'] == 10)
    out = dict(patience=per_k, per_run=allruns, theory=theory,
               candidates_per_cycle=CAND_PER_CYCLE,
               recommended=dict(k=chosen['k'], mean_forgone=chosen['mean_forgone'],
                                mean_cycles=chosen['mean_cycles'],
                                saved_share=chosen['mean_saved_share'],
                                zero_cost_runs=chosen['zero_cost_runs']),
               aggressive=dict(k=cheap['k'], mean_forgone=cheap['mean_forgone'],
                               mean_cycles=cheap['mean_cycles'],
                               saved_share=cheap['mean_saved_share'],
                               zero_cost_runs=cheap['zero_cost_runs']),
               records_per_run={lab: _records(v) for lab, v in series.items()})

    with open(os.path.join(results, 's25_record_stop.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    with open(os.path.join(data, 'recstop.dat'), 'w') as fh:
        fh.write('k mean_forgone max_forgone mean_cycles saved_share zero_cost\n')
        for t in per_k:
            fh.write('%d %.5f %.5f %.2f %.4f %d\n' % (
                t['k'], t['mean_forgone'], t['max_forgone'], t['mean_cycles'],
                t['mean_saved_share'], t['zero_cost_runs']))

    print('s25 a stopping rule from the score log alone (patience on record times)')
    print('   k | mean forgone | max forgone | mean cycles | candidates saved | runs at zero cost')
    for t in per_k:
        print('  %2d |    %.4f    |   %.4f    |    %4.1f     |   %4.0f (%2.0f%%)    |      %d of 6'
              % (t['k'], t['mean_forgone'], t['max_forgone'], t['mean_cycles'],
                 t['mean_saved'], 100 * t['mean_saved_share'], t['zero_cost_runs']))
    print('  record times of the six 50-cycle runs:')
    for lab, rec in out['records_per_run'].items():
        print('    %-11s %s' % (lab, rec))
    print('  under the sampling null, after c cycles with no record the chance of none in '
          'the next k is c/(c+k): e.g. k=20 at c=30 gives %.2f' % (30 / 50))
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
