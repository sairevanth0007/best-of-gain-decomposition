#!/usr/bin/env python3
"""The one-epoch score's error is a bias, not only a spread.

Section 7.3 reads the 50-epoch learning curves of a generated model and the
reference and records the epoch from which their ordering settles: epoch 5
without augmentation and epoch 14 with it.  The same two curves carry a second
quantity the article has not used, and it is the one a practitioner needs,
because it has a sign.

At the epoch the loop scores, the generated model is *ahead* of the reference;
at convergence it is behind.  The swing between those two differences is the
systematic part of the score's error in the only contrast the loop cares about,
and it can be put next to the whole range of score the loop selects on
(0.0606 over the 19 pooled models).  A spread can be averaged away by more
candidates; a swing of that size cannot, which is why the two-epoch fix of
Appendix B failed and why a longer budget on the same score would not help.

The mechanism is in the same curves.  The script reports, for each of the four,
the epoch at which it first reaches 99% of its own final accuracy and the
accuracy still gained after epoch 25: the generated model saturates earlier and
gains far less late, so a one-epoch reading rewards the speed at which a
network starts and not the accuracy at which it ends.

One generated model and one reference, in two augmentation settings, is four
curves: the swing is a measurement on this pair and not an estimate of a
population, and the text says so.

Reads data/curves.dat (shipped with the article) and the reports of s18 and
s26.  Writes analysis/results/s38_curve_swing.json and data/curveswing.dat.

Used in Section 7.3 (sec:scorebudget), the discussion and the reporting
checklist.
"""
import json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

SETTINGS = [('no augmentation', 'gen_noaug', 'ref_noaug'),
            ('augmentation', 'gen_aug', 'ref_aug')]
SCORE_EPOCH = 1
LATE_FROM = 25
FRAC = 0.99


def run(results, data):
    with open(os.path.join(data, 'curves.dat')) as fh:
        hdr = fh.readline().split()
        rows = [ln.split() for ln in fh if ln.strip()]
    col = {h: i for i, h in enumerate(hdr)}
    ep = [int(r[col['epoch']]) for r in rows]
    series = {k: [float(r[col[k]]) for r in rows] for k in hdr if k != 'epoch'}

    def sat(v):
        fin = v[-1]
        for i, x in enumerate(v):
            if x >= FRAC * fin:
                return ep[i]
        return None

    span = json.load(open(os.path.join(results, 's18_score_resolution.json')))['score_span']
    out = dict(n_epochs=len(ep), score_epoch=SCORE_EPOCH, selected_span=span,
               saturation_fraction=FRAC, late_from=LATE_FROM, settings=[], curves={})
    for k, v in series.items():
        out['curves'][k] = dict(final=v[-1], at_score_epoch=v[SCORE_EPOCH - 1],
                                epoch_99=sat(v), late_gain=v[-1] - v[LATE_FROM - 1])
    for label, g, r in SETTINGS:
        dg = [series[g][i] - series[r][i] for i in range(len(ep))]
        at1 = dg[SCORE_EPOCH - 1]
        at50 = dg[-1]
        last_ahead = max([ep[i] for i in range(len(ep)) if dg[i] > 0], default=None)
        settle = next(e for e in range(len(ep))
                      if all((dg[k] > 0) == (dg[-1] > 0) for k in range(e, len(ep)))) + 1
        lg = out['curves'][g]['late_gain']
        lr = out['curves'][r]['late_gain']
        out['settings'].append(dict(
            label=label, at_score_epoch=at1, at_convergence=at50, swing=at1 - at50,
            swing_over_span=(at1 - at50) / span,
            last_epoch_generated_ahead=last_ahead, epoch_ordering_settles=settle,
            epoch_99_generated=out['curves'][g]['epoch_99'],
            epoch_99_reference=out['curves'][r]['epoch_99'],
            late_gain_generated=lg, late_gain_reference=lr,
            late_gain_ratio=lr / lg if lg else float('inf')))

    S = {s['label']: s for s in out['settings']}
    out['headline'] = dict(
        swing_noaug=S['no augmentation']['swing'],
        swing_aug=S['augmentation']['swing'],
        swing_over_span_noaug=S['no augmentation']['swing_over_span'],
        at1_noaug=S['no augmentation']['at_score_epoch'],
        at50_noaug=S['no augmentation']['at_convergence'],
        late_ratio_noaug=S['no augmentation']['late_gain_ratio'],
        epoch99_gen_noaug=S['no augmentation']['epoch_99_generated'],
        epoch99_ref_noaug=S['no augmentation']['epoch_99_reference'])

    with open(os.path.join(results, 's38_curve_swing.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    with open(os.path.join(data, 'curveswing.dat'), 'w') as fh:
        fh.write('setting at_epoch1 at_epoch50 swing swing_over_span settles e99_gen e99_ref '
                 'late_gen late_ref\n')
        for s in out['settings']:
            fh.write('%s %.5f %.5f %.5f %.4f %d %d %d %.5f %.5f\n' % (
                s['label'].replace(' ', '_'), s['at_score_epoch'], s['at_convergence'],
                s['swing'], s['swing_over_span'], s['epoch_ordering_settles'],
                s['epoch_99_generated'], s['epoch_99_reference'],
                s['late_gain_generated'], s['late_gain_reference']))

    print('s38 the one-epoch score as a signed bias')
    print('  the loop reads epoch %d; the selected span of score over the 19 pooled models is %.4f'
          % (SCORE_EPOCH, span))
    for s in out['settings']:
        print('  %s: generated minus reference %+.4f at epoch 1 and %+.4f at epoch 50, '
              'a swing of %.4f = %.0f%% of that span'
              % (s['label'], s['at_score_epoch'], s['at_convergence'], s['swing'],
                 100 * s['swing_over_span']))
        print('    the generated model is ahead up to epoch %d and the ordering settles at '
              'epoch %d' % (s['last_epoch_generated_ahead'], s['epoch_ordering_settles']))
        print('    99%% of its own final accuracy is reached at epoch %d against %d for the '
              'reference, and after epoch %d it gains %+.4f against %+.4f, a factor of %.1f'
              % (s['epoch_99_generated'], s['epoch_99_reference'], LATE_FROM,
                 s['late_gain_generated'], s['late_gain_reference'], s['late_gain_ratio']))
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='analysis/results')
    ap.add_argument('--data', default='data')
    a = ap.parse_args()
    run(a.results, a.data)
