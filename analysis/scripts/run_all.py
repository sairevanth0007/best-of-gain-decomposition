#!/usr/bin/env python3
"""Run every analysis of the revised article and rebuild the figures.

    python3 analysis/scripts/run_all.py --supp /path/to/supplementary_min
    python3 analysis/scripts/run_all.py --stage2     # no supplement needed

Writes JSON reports to analysis/results/, plot data to data/ and PDFs to
figures/. The first stage (s1 to s10) reads nothing but the supplementary
material of the article; the second and third stages (s11 to s68) read nothing
but the reports and plot data the first stage wrote and the .dat files shipped
with the article, so they reproduce everything the later versions add from the
files in this project alone. --stage2 runs both of those stages.

s25 reads the report of s5, s26 reads the plot data of s25, s30 reads the report
of s23, s33 reads the reports of s23, s26 and s30, s37 reads the report of s31,
s39 reads the report of s26, s40 the reports of s1, s2 and s25, s41 the
report of s22, s42 the reports of s4, s6, s13 and s26, and s44 the reports of
s4, s5, s6, s10, s12, s13, s14, s17, s18, s28, s31, s35, s36 and s42, s54
reads the reports of s51, s52 and s53 among others, s55 reads the report of
s54, and s56 reads the report of s55 together with the text of main.tex, so
within the second stage the order of STEPS2 matters.
"""
import argparse, importlib.util, os, sys, io, contextlib
HERE=os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0,HERE)
STEPS=['s1_heldout_trajectory','s2_stopping_rule','s3_monitored_turning',
       's4_failure_modes','s5_record_test','s6_trend_meta','s7_proxy_pooled',
       's8_corpus_dilution','s9_archive_saturation','s10_param_drift']
# The second stage reads only the reports and plot data the first stage wrote,
# so it runs without the supplementary archive (--stage2).
STEPS2=['s11_arm_invariance','s12_stationarity','s13_yield_hump',
        's14_size_proxy','s15_equivalence','s16_robustness',
        's17_size_score','s18_score_resolution','s19_trajectory_collapse',
        's20_design_power','s21_yield_decomposition',
        's22_single_run_risk','s23_score_noise','s24_shortlist',
        's25_record_stop','s26_budget_currency','s27_min_components',
        's28_probe_contamination','s29_size_envelope',
        's30_proxy_error_budget','s31_funnel_decomposition','s32_tie_band',
        's33_selection_value','s34_size_budget','s35_cycle_synchrony',
        's36_turn_validation','s37_proxy_design','s38_curve_swing',
        's39_sampling_ceiling','s40_stop_operating','s41_run_prediction',
        's42_throughput_bestofn','s43_corpus_release',
        's44_significance_audit',
        # the four audit checks: s46 before s47, which prices its lever, and
        # s45 to s49 before s50, which sizes the open questions from them
        's45_conformal_stop','s46_corpus_determinants','s47_allocation',
        's48_yardstick_breakdown','s49_interval_calibration',
        's50_prospective_power',
        # the two checks turned on this article's own method: s57 bounds what the
        # irreproducible contamination screening can change (it reads s28) and
        # s58 partitions the pre-registered set by the outcome each test
        # predicted (it reads s44 and s15)
        's57_screening_sensitivity','s58_confirmatory_direction',
        # s59 puts the whole ledger in one currency and computes the selection
        # shortfall in the orientation Eq. (1) implies, so it runs before the
        # ledger, which reads it for T2; s60 scores the instruments against a
        # truth known by construction and s61 prices the two relaxed
        # assumptions, and neither is read by anything else
        's59_ledger_currency','s60_instrument_recovery','s61_assumption_relaxation',
        # s62 to s68 read the pool's repeat key and the article's own reports:
        # s62 counts the architectures behind Term 4, s64 groups the turn, s66
        # prices the size band out of sample, s67 reads the score's error off
        # the directions of its disagreements and s68 aligns the two pools.
        # None of them is read by s51, so they run before it only so that s51
        # and s55 can quote them
        's62_pool_richness','s64_turn_covariate','s66_band_crossfit',
        's67_ordering_noise','s68_pool_alignment',
        # last, because they assemble the ledger and the scope audit from the
        # reports above
        's51_accounting_ledger',
        's52_identifiability','s53_replication_units',
        # s54 then s55, last of all: s54 collates the ledger, the scope audit
        # and the four self-audit checks into what the Introduction and the
        # Conclusion state about the article itself, and s55 registers every
        # claim of the front matter against the report that carries it, which
        # s56 then checks against the text of main.tex itself
        # s63 re-prices the ledger's rows at the effective budget and s65 gives
        # every price the interval its pool supports, so both read s51
        's63_effective_budget','s65_price_intervals',
        # s69 to s72 are the checks turned on the three places this method is
        # weakest: s69 repeats the counting route on the second pool the
        # article ships, s70 calibrates the shortfall integral at the pool's
        # own merit shape (the slowest step here, a few minutes), s71 puts the
        # measured instrument errors and the pool's own spread through the
        # ledger at once, and s72 asks whether the band the ledger prices
        # changes the resolution of the score inside it.  s71 reads s70, and
        # both read s51, so they follow it
        's69_second_pool','s70_shortfall_calibration','s71_ledger_robustness',
        's72_band_resolution',
        # s73 to s80 are the checks turned on the three readings the ledger's
        # own rows rest on -- the repeat key, the free error scale and the
        # fitted endpoint -- together with the memoryless null, the turn's
        # precision, the ablation of the log and the collation of what the
        # common readings cost.  s79 drives fill_ledger, s80 reads the others,
        # so both run last of the group
        's73_key_resolution','s74_protocol_noise','s75_endpoint_freebound',
        's76_proxy_ceiling','s77_null_loop','s78_turn_precision',
        's79_observability_ablation','s80_practice_cost',
        # s81 ablates a component of the pipeline rather than a column of the
        # log, and reads s4, s13, s42 and s79, so it follows all four
        's81_component_ablation',
        's54_novelty_ledger','s55_abstract_claims','s56_front_matter_text']

def load(name):
    spec=importlib.util.spec_from_file_location(name,os.path.join(HERE,name+'.py'))
    m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--supp',default=os.path.join(HERE,'..','..','..','supplementary_min'))
    ap.add_argument('--out',default=os.path.join(HERE,'..','results'))
    ap.add_argument('--data',default=os.path.join(HERE,'..','..','data'))
    ap.add_argument('--figures',default=os.path.join(HERE,'..','..','figures'))
    ap.add_argument('--tex',default=os.path.join(HERE,'..','..','main.tex'),
                    help='the article source, which s56 reads')
    ap.add_argument('--log',default=None,help='also write the console output to this file')
    ap.add_argument('--stage2',action='store_true',
                    help='run only the reanalyses that read the reports of the first stage')
    a=ap.parse_args()
    for d in (a.out,a.data,a.figures): os.makedirs(d,exist_ok=True)
    buf=io.StringIO()
    class Tee:
        def write(self,s): sys.__stdout__.write(s); buf.write(s)
        def flush(self): sys.__stdout__.flush()
    with contextlib.redirect_stdout(Tee()):
        if not a.stage2:
            for name in STEPS:
                m=load(name)
                print('\n' + '='*78)
                if name=='s10_param_drift': m.run(a.supp,a.out,a.data,a.data)
                else: m.run(a.supp,a.out,a.data)
        for name in STEPS2:
            print('\n' + '='*78)
            if name=='s56_front_matter_text':
                # s56 reads the article source. The public release does not ship
                # main.tex; without it the committed s56 report (produced from the
                # submitted main.tex) is kept and verify_article_numbers.py reads it.
                if os.path.exists(a.tex): load(name).run(a.tex,a.out)
                else: print('s56: %s not found, keeping the committed s56 report' % a.tex)
            else: load(name).run(a.out,a.data)
        print('\n'+'='*78)
        # the worked ledgers: the entry point of Section 12.1 run on the two
        # pools the article ships, so that what a reader would run on their own
        # logs is what produced the ledger they are reading
        fl=load('fill_ledger')
        import argparse as _ap
        for where,opts,stem in (
                ('source=generated',
                 dict(valid_before=0.347, valid_after=0.522,
                      lever=['generating only in 1e6-1e7=2.2824',
                             'generating only in 1e6.5-1e7=3.2624',
                             "matching the corpus's own size prior=1.1739"]),
                 'ledger_generated'),
                ('source=corpus', dict(valid_before=None, valid_after=None,
                                       lever=None), 'ledger_corpus')):
            fl.run(_ap.Namespace(
                candidates=os.path.join(a.data,'params_onepoch.dat'),
                where=where, budget=625, pairs=None, validate_only=False,
                out=os.path.join(a.out,stem), **opts))

        print('\n'+'='*78)
        load('make_figures').run(a.data,a.figures,a.out)
        print('\n'+'='*78)
        # the two figures of s81, kept out of make_figures.py so that they
        # rebuild without touching it
        _fa=load('fig_ablation_patch')
        _fa.fig_ablation(a.out,a.figures); _fa.fig_ablation_deff(a.out,a.figures)
        print('wrote fig_ablation.pdf and fig_ablation_deff.pdf to',a.figures)
        print('\n'+'='*78)
        # Figures S15 and S25, from the plot data shipped in data/
        _fs=load('fig_summary_params')
        _fs.fig_summary(a.data,a.figures); _fs.fig_params(a.data,a.figures)
        print('wrote fig_summary.pdf and fig_params.pdf to',a.figures)
    path=a.log or os.path.join(a.out,
        'run_all_stage2_output.txt' if a.stage2 else 'run_all_output.txt')
    open(path,'w').write(buf.getvalue())
    print('console output written to',path)

if __name__=='__main__': main()
