#!/usr/bin/env python3
"""The six runs' trajectories, reproduced by a sampler with no memory.

Every test of Section~\\ref{sec:nowhere} is a test of a summary: a trend
coefficient, a record count, a variance share.  The identity claims something
stronger and more checkable --- that what the loop reports is an order statistic
of its own candidate pool --- and a claim of that kind can be put to a
generative test rather than a summary one.  Draw candidates from the pool with
no memory, at the measured rate of valid candidates a cycle, keep the running
maximum, and ask whether the trajectories a real run traced lie where such a
sampler puts them.

Two statistics are computed, because they answer different objections.  The
level statistic compares each run's final best with what the memoryless sampler
of the same budget reaches, and it is confounded: the pool is pooled over three
generator families whose candidates differ, so a run of the weaker family sits
low for a reason the null does not model.  The schedule statistic removes that
confound by conditioning: among the sampler's trajectories that *end* where the
run ended, it asks whether the run collected its own gain on the sampler's
timetable --- the cycle at which half and nine tenths of the run's own
improvement over its first cycle had arrived.  That comparison is within a run
and so is immune to which family drew the pool.

The null is in-sample: the pool is made of these runs' candidates.  That is what
makes the test a check on the shape of the trajectory rather than evidence about
the level, and it is reported as such.

Reads data/percycle50.dat and data/params_onepoch.dat.  Writes
analysis/results/s77_null_loop.json and data/nullloop.dat.  Standard library
only.

Used in Section 3.1 of the article; Sections S3, S7.1 and S7.3 of the
supplement; Figure S36.
"""
import json, math, os, random, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from lib_stats import sign_test                              # noqa: E402

SEED = 20261207
REPS = 40000
CYCLES = 50
VALID_PER_CYCLE = 13          # s26: a fine-tuned cycle draws 13.06 valid candidates
GENERATED_PER_CYCLE = 25
FRACTIONS = (0.5, 0.9)
MATCH_WINDOW = 0.004


def read_percycle(data):
    with open(os.path.join(data, 'percycle50.dat')) as fh:
        head = fh.readline().split()
        rows = [[float(x) for x in line.split()] for line in fh if line.strip()]
    cols = [c for c in head if c.endswith('best')]
    out = {}
    for c in cols:
        i = head.index(c)
        out[c] = [r[i] for r in rows]
    return out


def read_pool(data):
    acc = []
    with open(os.path.join(data, 'params_onepoch.dat')) as fh:
        head = fh.readline().split()
        i_s, i_a = head.index('source'), head.index('accuracy')
        for line in fh:
            f = line.split()
            if len(f) > max(i_s, i_a) and f[i_s] == 'generated':
                acc.append(float(f[i_a]))
    return acc


def running_max(v):
    out, m = [], float('-inf')
    for x in v:
        m = max(m, x)
        out.append(m)
    return out


def simulate(pool, per_cycle, reps=REPS, cycles=CYCLES, seed=SEED):
    rnd = random.Random(seed)
    n = len(pool)
    traj = []
    for _ in range(reps):
        m = float('-inf')
        t = []
        for _ in range(cycles):
            for _ in range(per_cycle):
                x = pool[rnd.randrange(n)]
                if x > m:
                    m = x
            t.append(m)
        traj.append(t)
    return traj


def reach(t, frac):
    first, last = t[0], t[-1]
    if last <= first:
        return None
    target = first + frac * (last - first)
    for i, v in enumerate(t, start=1):
        if v >= target - 1e-12:
            return i
    return len(t)


def band(values, lo=0.025, hi=0.975):
    v = sorted(values)
    return v[int(lo * len(v))], v[int(hi * len(v))], v[len(v) // 2]


def run(results='analysis/results', data='data'):
    obs = read_percycle(data)
    pool = read_pool(data)
    runs = sorted(obs)
    cm = {r: running_max(obs[r]) for r in runs}

    traj = simulate(pool, VALID_PER_CYCLE)
    finals = [t[-1] for t in traj]
    flo, fhi, fmed = band(finals)

    level = []
    for r in runs:
        f = cm[r][-1]
        pct = sum(1 for x in finals if x <= f) / len(finals)
        level.append(dict(run=r, final=f, percentile=pct,
                          inside=flo <= f <= fhi, above_median=f > fmed))

    # the envelope, cycle by cycle
    bands = []
    for ci in range(CYCLES):
        lo, hi, med = band([t[ci] for t in traj])
        bands.append(dict(cycle=ci + 1, lo=lo, hi=hi, median=med))
    env = []
    for r in runs:
        ins = sum(1 for ci in range(CYCLES)
                  if bands[ci]['lo'] <= cm[r][ci] <= bands[ci]['hi'])
        env.append(dict(run=r, inside=ins, of=CYCLES))
    inside_total = sum(e['inside'] for e in env)

    # the schedule, conditioned on the run's own final
    sched = []
    for r in runs:
        f = cm[r][-1]
        cand = [t for t in traj if abs(t[-1] - f) <= MATCH_WINDOW]
        if len(cand) < 200:
            cand = sorted(traj, key=lambda t: abs(t[-1] - f))[:400]
        row = dict(run=r, final=f, matched=len(cand), statistics=[])
        for frac in FRACTIONS:
            o = reach(cm[r], frac)
            nl = sorted(x for x in (reach(t, frac) for t in cand) if x)
            lo, hi, med = band(nl)
            row['statistics'].append(dict(fraction=frac, observed=o, null_median=med,
                                          lo=lo, hi=hi, inside=(o is not None and lo <= o <= hi)))
        sched.append(row)
    sched_in = sum(1 for r in sched for s in r['statistics'] if s['inside'])
    sched_n = sum(len(r['statistics']) for r in sched)

    above = sum(1 for e in level if e['above_median'])
    sp = sign_test(above, len(level))

    out = dict(seed=SEED, reps=REPS, valid_per_cycle=VALID_PER_CYCLE,
               cycles=CYCLES, pool=len(pool), match_window=MATCH_WINDOW,
               null_final=dict(median=fmed, lo=flo, hi=fhi,
                               budget=VALID_PER_CYCLE * CYCLES),
               level=level, envelope=env, envelope_inside=inside_total,
               envelope_of=CYCLES * len(runs), schedule=sched,
               schedule_inside=sched_in, schedule_of=sched_n,
               headline=dict(
                   runs_above_the_null_median=above, runs=len(level),
                   sign_p=sp if not isinstance(sp, tuple) else sp[0],
                   schedule_inside=sched_in, schedule_of=sched_n,
                   schedule_all_inside=sched_in == sched_n,
                   envelope_share=inside_total / (CYCLES * len(runs)),
                   best_run_percentile=max(e['percentile'] for e in level),
                   median_run_percentile=sorted(e['percentile'] for e in level)[len(level) // 2],
                   null_median_final=fmed))

    os.makedirs(results, exist_ok=True)
    with open(os.path.join(results, 's77_null_loop.json'), 'w') as fh:
        json.dump(out, fh, indent=2, sort_keys=True)
    with open(os.path.join(data, 'nullloop.dat'), 'w') as fh:
        fh.write('cycle lo hi median ' + ' '.join(runs) + '\n')
        for ci in range(CYCLES):
            fh.write('%d %.6f %.6f %.6f %s\n'
                     % (ci + 1, bands[ci]['lo'], bands[ci]['hi'], bands[ci]['median'],
                        ' '.join('%.6f' % cm[r][ci] for r in runs)))

    print('s77 the trajectories against a sampler with no memory')
    print('  %d draws a cycle from the %d-candidate pool, %d cycles, %d replicate loops'
          % (VALID_PER_CYCLE, len(pool), CYCLES, REPS))
    print('  the null\'s final best: median %.4f, 95%% band [%.4f, %.4f] at %d valid draws'
          % (fmed, flo, fhi, VALID_PER_CYCLE * CYCLES))
    print('  level (confounded by the generator, since the pool is pooled over three families):')
    for e in level:
        print('    %-22s final %.4f -> null percentile %.3f%s'
              % (e['run'], e['final'], e['percentile'], '' if e['inside'] else '  (outside the band)'))
    print('    %d of %d runs above the null median (sign test p = %s)'
          % (above, len(level), ('%.3f' % out['headline']['sign_p'])))
    print('  the envelope: %d of %d (run, cycle) points inside the 95%% band (%.1f%%)'
          % (inside_total, CYCLES * len(runs), 100 * inside_total / (CYCLES * len(runs))))
    print('  the schedule, conditioned on each run\'s own final best:')
    for r in sched:
        parts = []
        for s in r['statistics']:
            parts.append('%.0f%%: observed cycle %s, null %d [%d, %d] %s'
                         % (100 * s['fraction'], s['observed'], s['null_median'],
                            s['lo'], s['hi'], 'inside' if s['inside'] else 'OUTSIDE'))
        print('    %-22s (%d matched)  %s' % (r['run'], r['matched'], '; '.join(parts)))
    print('    %d of %d schedule statistics inside the matched-final null band'
          % (sched_in, sched_n))
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
