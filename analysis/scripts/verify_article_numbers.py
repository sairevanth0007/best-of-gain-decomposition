#!/usr/bin/env python3
"""Check every number the article states against the computed results.

The title, the abstract, the contribution list, the novelty table and the
Conclusion are checked here the same way as the analysis sections: their numbers
are registered by s54 and s55 against the reports that carry them, so a figure
cannot drift in the front matter while staying correct in the section that
establishes it.  s56 closes the loop from the other side, reading the text of
main.tex and checking that the abstract states no quantity this register does
not hold.

Each entry is (description, value as written in main.tex, value from the JSON
reports, tolerance). The script fails if any pair disagrees.
"""
import json, os, sys, math
R=sys.argv[1] if len(sys.argv)>1 else 'analysis/results'
RESULTS_DIR=R          # kept because the short names R and L are reused below
L=lambda n: json.load(open(os.path.join(R,n)))
s1,s2,s3,s4=L('s1_heldout_trajectory.json'),L('s2_stopping_rule.json'),L('s3_monitored_turning.json'),L('s4_failure_modes.json')
s5,s6,s7,s8=L('s5_record_test.json'),L('s6_trend_meta.json'),L('s7_proxy_pooled.json'),L('s8_corpus_dilution.json')
s9,s10=L('s9_archive_saturation.json'),L('s10_param_drift.json')
s11,s12=L('s11_arm_invariance.json'),L('s12_stationarity.json')
s13,s14=L('s13_yield_hump.json'),L('s14_size_proxy.json')
s15,s16=L('s15_equivalence.json'),L('s16_robustness.json')
s17,s18=L('s17_size_score.json'),L('s18_score_resolution.json')
s19,s20=L('s19_trajectory_collapse.json'),L('s20_design_power.json')
s21=L('s21_yield_decomposition.json')
s22,s23=L('s22_single_run_risk.json'),L('s23_score_noise.json')
s24,s25=L('s24_shortlist.json'),L('s25_record_stop.json')
s26,s27=L('s26_budget_currency.json'),L('s27_min_components.json')
s28,s29=L('s28_probe_contamination.json'),L('s29_size_envelope.json')
s30,s31=L('s30_proxy_error_budget.json'),L('s31_funnel_decomposition.json')
s32,s33=L('s32_tie_band.json'),L('s33_selection_value.json')
s34,s35=L('s34_size_budget.json'),L('s35_cycle_synchrony.json')
s36,s37=L('s36_turn_validation.json'),L('s37_proxy_design.json')
s38=L('s38_curve_swing.json')
s39,s40=L('s39_sampling_ceiling.json'),L('s40_stop_operating.json')
s41=L('s41_run_prediction.json')
s42=L('s42_throughput_bestofn.json')
s43=L('s43_corpus_release.json')
s62,s63=L('s62_pool_richness.json'),L('s63_effective_budget.json')
s64,s65=L('s64_turn_covariate.json'),L('s65_price_intervals.json')
s66,s67,s68=L('s66_band_crossfit.json'),L('s67_ordering_noise.json'),L('s68_pool_alignment.json')
s69,s70=L('s69_second_pool.json'),L('s70_shortfall_calibration.json')
s71,s72=L('s71_ledger_robustness.json'),L('s72_band_resolution.json')
s44=L('s44_significance_audit.json')
s51=L('s51_accounting_ledger.json')
s52,s53=L('s52_identifiability.json'),L('s53_replication_units.json')
s54=L('s54_novelty_ledger.json')
s55=L('s55_abstract_claims.json')
s56=L('s56_front_matter_text.json')
s57=L('s57_screening_sensitivity.json')
s73,s74=L('s73_key_resolution.json'),L('s74_protocol_noise.json')
s75,s76=L('s75_endpoint_freebound.json'),L('s76_proxy_ceiling.json')
s77,s78=L('s77_null_loop.json'),L('s78_turn_precision.json')
s79,s80=L('s79_observability_ablation.json'),L('s80_practice_cost.json')
s81=L('s81_component_ablation.json')
s58=L('s58_confirmatory_direction.json')
C=[]
def chk(d,written,computed,tol=5e-4):
    C.append((d,written,computed,abs(written-computed)<=tol))

mins=[v['probe_cycle_min'] for v in s1['per_run'].values()]
chk('earliest held-out minimum (probe cycle)',18,min(mins),0)
chk('latest held-out minimum (probe cycle)',35,max(mins),0)
chk('min rho after the minimum',0.956,min(v['rho_post'] for v in s1['per_run'].values()),5e-4)
chk('max rho after the minimum',0.991,max(v['rho_post'] for v in s1['per_run'].values()),5e-4)
chk('min rise from minimum to c50 (%)',6.4,min(v['rise_min_to_last_pct'] for v in s1['per_run'].values()),0.05)
chk('max rise from minimum to c50 (%)',25.7,max(v['rise_min_to_last_pct'] for v in s1['per_run'].values()),0.05)
chk('min H/P at the minimum',1.82,min(v['hp_at_min'] for v in s1['per_run'].values()),0.005)
chk('max H/P at the minimum',2.06,max(v['hp_at_min'] for v in s1['per_run'].values()),0.005)

chk('min rho of H/P with cycle',0.951,min(v['rho_hp'] for v in s2.values()),5e-4)
chk('max rho of H/P with cycle',0.997,max(v['rho_hp'] for v in s2.values()),5e-4)
chk('mean forgone best accuracy',0.0055,sum(v['forgone'] for v in s2.values())/6,5e-5)
chk('min unspent candidates',375,min(v['candidates_saved'] for v in s2.values()),0)
chk('max unspent candidates',800,max(v['candidates_saved'] for v in s2.values()),0)
chk('runs with zero forgone',4,sum(1 for v in s2.values() if v['forgone']==0),0)

pl=sorted(s3['plain_min']); mo=sorted(s3['monitored_min'])
chk('plain-arm minima, lowest',26,pl[0],0); chk('plain-arm minima, highest',35,pl[-1],0)
chk('monitored-arm minima, lowest',34,mo[0],0); chk('monitored-arm minima, highest',41,mo[-1],0)
chk('shift of the minimum (cycles)',8.3,s3['shift'],0.05)
chk('plain rise min->50, low (%)',8.0,min(s3['plain_rise']),0.05)
chk('plain rise min->50, high (%)',12.2,max(s3['plain_rise']),0.05)

p=s4['pooled']
chk('shape share, fine-tuned (%)',16.3,100*p['shape']['ft'],0.05)
chk('shape share, frozen (%)',29.0,100*p['shape']['fz'],0.05)
chk('no-code share, fine-tuned (%)',10.0,100*p['no code']['ft'],0.05)
chk('no-code share, frozen (%)',3.9,100*p['no code']['fz'],0.05)
chk('valid share, fine-tuned (%)',52.2,100*p['valid']['ft'],0.05)
chk('valid share, frozen (%)',34.7,100*p['valid']['fz'],0.05)
chk('n fine-tuned non-duplicate',1553,p['valid']['n_ft'],0)
chk('n frozen non-duplicate',1529,p['valid']['n_fz'],0)
chk('pooled rho, shape',-0.373,s4['trends']['shape']['meta']['random'][0],5e-4)
chk('pooled rho, no code',0.328,s4['trends']['no code']['meta']['random'][0],5e-4)
chk('runs with falling shape share',10,12-s4['trends']['shape']['n_pos'],0)
chk('runs with rising no-code share',10,s4['trends']['no code']['n_pos'],0)
chk('shape share cycles 1-5 (%)',25.2,100*s4['blocks']['1-5']['shape'],0.05)
chk('shape share cycles 21-25 (%)',9.2,100*s4['blocks']['21-25']['shape'],0.05)
chk('no-code share cycles 1-5 (%)',5.7,100*s4['blocks']['1-5']['no code'],0.05)
chk('no-code share cycles 21-25 (%)',16.6,100*s4['blocks']['21-25']['no code'],0.05)

chk('records observed, 25 cycles',50,s5['h25']['total'],0)
chk('records expected, 25 cycles',45.8,s5['h25']['expected'],0.05)
chk('records observed, 50 cycles',27,s5['h50']['total'],0)
chk('records expected, 50 cycles',27.0,s5['h50']['expected'],0.05)
chk('late records, 25 cycles',9,s5['h25']['late_observed'],0)
chk('late expected, 25 cycles',8.6,s5['h25']['late_expected'],0.05)
chk('late records, 50 cycles',4,s5['h50']['late_observed'],0)
chk('late expected, 50 cycles',4.1,s5['h50']['late_expected'],0.05)
chk('argmax mean, 25 cycles',11.8,s5['h25']['argmax_mean'],0.05)
chk('argmax mean, 50 cycles',15.7,s5['h50']['argmax_mean'],0.05)

m=s6['25_best']['meta']['random']
chk('pooled rho, best accuracy, 25 cycles',-0.120,m[0],5e-4)
chk('pooled CI low, best accuracy',-0.246,m[1],1e-3)
chk('pooled CI high, best accuracy',0.010,m[2],1e-3)
chk('I2, best accuracy',10,s6['25_best']['meta']['I2'],0.6)
chk('runs with falling best accuracy',10,12-s6['25_best']['n_pos'],0)
d=s6['25_duplicates']['meta']['random']
chk('pooled rho, duplicates',0.215,d[0],5e-4)
chk('duplicates CI low',0.068,d[1],1e-3); chk('duplicates CI high',0.353,d[2],1e-3)

chk('pooled proxy rho',0.359,s7['rho_delta'],5e-4)
chk('pooled proxy CI low',-0.128,s7['ci_delta'][0],1e-3)
chk('pooled proxy CI high',0.706,s7['ci_delta'][1],1e-3)
chk('pooled proxy n',19,s7['n'],0)
chk('critical rho at n=19',0.456,s7['crit_n'],1e-3)
chk('models above their in-batch reference',5,s7['n_above_ref'],0)
chk('Table 5 rho, augmented',-0.543,s7['table5']['rho6_aug'],5e-4)
chk('Table 5 rho without the reference',-0.200,s7['table5']['loo_aug']['ga-mut-305, common'],5e-4)

chk('base-to-own presentation ratio',6.9,s8['base_to_own'],0.05)
chk('base presentations',133200,s8['base_presentations'],0)
chk('own presentations',19442,s8['own_presentations'],0)
chk('own share of the corpus, min (%)',17.8,100*min(s8['own_share']),0.05)
chk('own share of the corpus, max (%)',29.9,100*max(s8['own_share']),0.05)
chk('presentations per admitted pair, min',10.7,min(s8['mean_presentations_own']),0.05)
chk('presentations per admitted pair, max',15.0,max(s8['mean_presentations_own']),0.05)
chk('budget fit intercept',0.5354,s8['fit']['a'],5e-5)
chk('budget fit slope',0.0284,s8['fit']['b'],5e-5)
chk('budget fit R2',0.79,s8['fit']['r2'],0.005)
chk('gain per doubling',0.0197,s8['fit']['per_doubling'],5e-5)
chk('budget to pass the reference',20,s8['fit']['budget_to_reference'],0)
for n,v in [(1,0.4663),(25,0.6409),(50,0.6610),(100,0.6688),(200,0.6742)]:
    chk(f'mean best-so-far at {n} candidates',v,s8['fit']['mean_curve'][n-1],5e-5)

chk('archive tau, min',3.2,min(v['tau'] for v in s9.values()),0.05)
chk('archive tau, max',10.8,max(v['tau'] for v in s9.values()),0.06)  # 10.75 rounds to 10.8
chk('archive 95% cycle, min',10,min(v['cycle95'] for v in s9.values()),0.5)
chk('archive 95% cycle, max',32,max(v['cycle95'] for v in s9.values()),0.5)
chk('archive ceiling, min',26,min(v['Cmax'] for v in s9.values()),0.5)
chk('archive ceiling, max',38,max(v['Cmax'] for v in s9.values()),0.5)

chk('size pooled rho',0.128,s10['meta']['random'][0],5e-4)
chk('size CI low',-0.005,s10['meta']['random'][1],1e-3)
chk('size CI high',0.256,s10['meta']['random'][2],1e-3)
chk('corpus median (M)',39.63,s10['corpus_median']/1e6,0.005)
chk('generated median (M)',0.613,s10['generated_median']/1e6,0.0005)
chk('size gap, cycles 1-5 (decades)',1.861,s10['blocks']['1-5']['gap'],0.0005)
chk('size gap, cycles 21-25 (decades)',1.751,s10['blocks']['21-25']['gap'],0.0005)


# --- Section 5.1, the block and autocorrelation tests (s12) -----------------
chk('runs whose blocks differ (best accuracy)',3,s12['n_reject_best'],0)
chk('Fisher chi2 over the six runs',28.4,s12['fisher_best']['X'],0.05)
chk('Fisher df',12,s12['fisher_best']['df'],0)
chk('Fisher p (best accuracy)',0.005,s12['fisher_best']['p'],5e-4)
chk("Brown's p (best accuracy)",0.008,s12['brown_best']['p'],5e-4)
chk("Brown's effective df",10.5,s12['brown_best']['df_brown'],0.05)
chk('block tests surviving Holm over the six runs',1,s12['holm_best']['n_reject'],0)
chk('smallest Holm-adjusted block p',0.029,min(s12['holm_best']['p_holm']),5e-4)
chk('runs tests surviving Holm over the six runs',0,
    s12['holm_runs_test']['n_reject'],0)
chk('smallest per-run block p',0.005,min(v['p_best'] for v in s12['per_run'].values()),5e-4)
chk('largest rejecting per-run block p',0.030,sorted(v['p_best'] for v in s12['per_run'].values())[2],5e-4)
chk('runs whose blocks differ (held-out loss)',6,s12['n_reject_H'],0)
chk('largest p of the positive control',2.9e-8,s12['max_p_H'],1e-9)
chk('half-to-half change in best accuracy',0.0006,s12['half_diff_mean_ci'][0],5e-5)
chk('half-to-half CI low',-0.0195,s12['half_diff_mean_ci'][1],5e-5)
chk('half-to-half CI high',0.0207,s12['half_diff_mean_ci'][2],5e-5)
chk('runs with a positive half-to-half change',3,s12['half_diff_positive'],0)
chk('lag-1 autocorrelation, mean',0.050,s12['acf1_mean_ci'][0],5e-4)
chk('lag-1 autocorrelation, CI low',-0.122,s12['acf1_mean_ci'][1],5e-4)
chk('lag-1 autocorrelation, CI high',0.221,s12['acf1_mean_ci'][2],5e-4)
chk('lag-1 SE under independence',0.141,s12['acf1_null_se'],5e-4)
chk('runs tests nominally significant',1,s12['n_runs_sig_runs_test'],0)

# --- Section 5.3, what two checkpoints would have shown (s15) ---------------
chk('runs in which two checkpoints see the rise',4,s15['sparse_checkpoints']['n_detected'],0)
chk('understatement of the rise, min (pp)',1.5,s15['sparse_checkpoints']['underestimate_min'],0.05)
chk('understatement of the rise, max (pp)',14.4,s15['sparse_checkpoints']['underestimate_max'],0.05)
chk('understatement of the rise, mean (pp)',8.4,s15['sparse_checkpoints']['underestimate_mean'],0.05)
chk('DeepSeek V, two-checkpoint reading (%)',-6.5,s1['per_run']['DeepSeek V']['rise_25_to_last_pct'],0.05)
chk('DeepSeek L, two-checkpoint reading (%)',-1.3,s1['per_run']['DeepSeek L']['rise_25_to_last_pct'],0.05)

# --- Section 5.4, the held-out loss against the candidates (s15) ------------
dc=s15['decoupling']
chk('pooled rho(H/P, best accuracy)',-0.055,dc['H/P']['rho'],5e-4)
chk('its CI low',-0.261,dc['H/P']['ci'][0],5e-4)
chk('its CI high',0.156,dc['H/P']['ci'][1],5e-4)
chk('pooled rho(H, best accuracy)',0.143,dc['H']['rho'],5e-4)
chk('its CI low',-0.126,dc['H']['ci'][0],5e-4)
chk('its CI high',0.393,dc['H']['ci'][1],5e-4)
chk('smallest per-run rho(H/P, best)',-0.42,min(dc['H/P']['per_run']),0.005)
chk('largest per-run rho(H/P, best)',0.29,max(dc['H/P']['per_run']),0.005)

# --- Section 5.5, each generator separately (s16) ---------------------------
cs=s16['consistency']
chk('generators whose shape share falls',3,cs['shape']['same_direction'],0)
chk('of them with disjoint intervals',3,cs['shape']['n_disjoint'],0)
chk('generators whose no-code share rises',3,cs['no code']['same_direction'],0)
chk('of them with disjoint intervals',1,cs['no code']['n_disjoint'],0)
chk('generators whose valid share rises',3,cs['valid']['same_direction'],0)
pg=s16['per_generator']
for g,cls,v in [('qwen','shape',25.3),('deepseek','shape',17.2),('mistral','shape',6.9),
                ('qwen','no code',0.5),('deepseek','no code',5.5),('mistral','no code',22.5),
                ('qwen','valid',54.3),('deepseek','valid',62.4),('mistral','valid',42.8)]:
    chk(f'{g} {cls}, fine-tuned (%)',v,100*pg[g]['classes'][cls]['ft'],0.05)
for g,cls,v in [('qwen','shape',34.1),('deepseek','shape',30.3),('mistral','shape',23.1),
                ('qwen','no code',0.0),('deepseek','no code',2.5),('mistral','no code',8.8),
                ('qwen','valid',33.8),('deepseek','valid',52.9),('mistral','valid',24.5)]:
    chk(f'{g} {cls}, frozen (%)',v,100*pg[g]['classes'][cls]['fz'],0.05)
for g,v in [('qwen',0.74),('deepseek',0.57),('mistral',0.30)]:
    chk(f'{g} shape ratio',v,pg[g]['classes']['shape']['ratio'],0.005)
for g,v in [('qwen',1.61),('deepseek',1.18),('mistral',1.75)]:
    chk(f'{g} valid ratio',v,pg[g]['classes']['valid']['ratio'],0.005)
for g,v in [('qwen',0.40),('deepseek',0.98),('mistral',0.48)]:
    chk(f'{g} other ratio',v,pg[g]['classes']['other']['ratio'],0.005)
chk('mistral no-code ratio',2.56,pg['mistral']['classes']['no code']['ratio'],0.005)

# --- Section 5.6, the yield per candidate generated (s13) -------------------
B=s13['blocks']
for b,v in [('1-5',39.3),('6-10',45.0),('11-15',50.8),('16-20',48.8),('21-25',44.7)]:
    chk(f'yield per generated candidate, cycles {b} (%)',v,100*B[b]['gross_yield'],0.05)
for b,v in [('1-5',590),('6-10',675),('11-15',762),('16-20',732),('21-25',670)]:
    chk(f'valid candidates, cycles {b}',v,B[b]['valid'],0)
for b,v in [('1-5',14.1),('11-15',16.8),('16-20',21.1),('21-25',17.6)]:
    chk(f'duplicate share, cycles {b} (%)',v,100*B[b]['dup_share'],0.05)
for b,v in [('11-15',61.1),('16-20',61.9),('21-25',54.2)]:
    chk(f'yield per non-duplicate candidate, cycles {b} (%)',v,100*B[b]['nondup_yield'],0.05)
chk('Wilson low, cycles 1-5 (%)',36.9,100*B['1-5']['ci'][0],0.05)
chk('Wilson high, cycles 11-15 (%)',53.3,100*B['11-15']['ci'][1],0.05)
chk('maximum against the first block, pooled z',6.3,s13['peak_vs_first']['z'],0.05)
chk('maximum against the last block, pooled z',3.4,s13['peak_vs_last']['z'],0.05)
chk('maximum against the last block, pooled p',0.0008,s13['peak_vs_last']['p'],5e-5)
chk('last two blocks, pooled z',2.3,s13['penultimate_vs_last']['z'],0.05)
chk('last two blocks, pooled p',0.023,s13['penultimate_vs_last']['p'],5e-4)
# the cluster-adjusted versions, which are the ones the article states
CL=s13['clustering']
chk('ICC between the generator families',0.035,CL['icc_finetuned'],5e-4)
chk('generator families used for the ICC',3,CL['n_clusters'],0)
chk('candidates per run per block',125,CL['cluster_size'],0)
chk('run-cluster design effect',5.38,CL['deff'],0.005)
chk('square root of the design effect',2.32,CL['sqrt_deff'],0.005)
chk('effective candidates per block',279,CL['effective_n_per_block'],0.5)
chk('maximum against the first block, cluster z',2.72,
    s13['peak_vs_first_cluster']['z'],0.005)
chk('maximum against the first block, cluster p',0.0065,
    s13['peak_vs_first_cluster']['p'],5e-5)
chk('maximum against the last block, cluster z',1.45,
    s13['peak_vs_last_cluster']['z'],0.005)
chk('maximum against the last block, cluster p',0.15,
    s13['peak_vs_last_cluster']['p'],5e-3)
chk('last two blocks, cluster z',0.98,s13['penultimate_vs_last_cluster']['z'],0.005)
chk('last two blocks, cluster p',0.33,s13['penultimate_vs_last_cluster']['p'],5e-3)
for b,lo,hi in [('1-5',33.8,45.2),('6-10',39.3,50.9),('11-15',45.0,56.6),
                ('16-20',43.0,54.6),('21-25',38.9,50.5)]:
    chk(f'cluster Wilson low, cycles {b} (%)',lo,100*B[b]['ci_cluster'][0],0.05)
    chk(f'cluster Wilson high, cycles {b} (%)',hi,100*B[b]['ci_cluster'][1],0.05)
chk('mean accuracy of the valid candidates',0.5016,s13['mean_valid_accuracy'],5e-5)
for b,v in [('1-5',0.197),('6-10',0.226),('11-15',0.255),('16-20',0.245),('21-25',0.224)]:
    chk(f'mean over all candidates, cycles {b}',v,B[b]['weighted_mean'],5e-4)
chk('apparent gain from the hump',0.058,s13['apparent_gain'],5e-4)
chk('share of the gain reported by prior work',0.25,s13['apparent_gain']/0.229,0.005)
yv=s13['yield_vs']
chk('rho(yield trend, mean-accuracy trend)',-0.685,yv['mean']['rho'],5e-4)
chk('its CI low',-0.907,yv['mean']['ci'][0],5e-4)
chk('its CI high',-0.165,yv['mean']['ci'][1],5e-4)
chk('its p',0.014,yv['mean']['p'],5e-4)
chk('its permutation p',0.0171,yv['mean']['p_perm'],1e-3)
chk('its leave-one-out low',-0.83,yv['mean']['loo'][0],0.005)
chk('its leave-one-out high',-0.59,yv['mean']['loo'][1],0.005)
chk('rho(yield trend, median-accuracy trend)',-0.699,yv['median']['rho'],5e-4)
chk('its CI low',-0.912,yv['median']['ci'][0],5e-4)
chk('its CI high',-0.191,yv['median']['ci'][1],5e-4)
chk('its p',0.011,yv['median']['p'],5e-4)
chk('rho(yield trend, best-accuracy trend)',-0.343,yv['best']['rho'],5e-4)
chk('pairs of metrics in Table 2',15,s16['n_pairs'],0)

# --- Section 5.7, the two seeding arms (s11) --------------------------------
chk('within-generator |dH|/H, median (%)',1.44,s11['within_median'],0.005)
chk('within-generator |dH|/H, max (%)',6.31,s11['within_max'],0.005)
chk('between-generator |dH|/H, median (%)',52.2,s11['between_median'],0.05)
chk('between-generator |dH|/H, max (%)',148.2,s11['between_max'],0.05)
chk('variance ratio between / within',8125,s11['var_ratio'],1.0)
chk('largest gap between the two minima (cycles)',2,s11['max_min_gap'],0)
chk('largest difference of H at the minimum (%)',1.24,s11['max_Hmin_reldiff'],0.005)
chk('smallest difference of H at the minimum (%)',0.16,min(v['Hmin_reldiff'] for v in s11['per_generator'].values()),0.005)
for g,v in [('qwen',2.04),('deepseek',1.01),('mistral',1.67)]:
    chk(f'{g}, median |dH|/H (%)',v,s11['per_generator'][g]['rel_median'],0.005)
for g,v in [('qwen',5.20),('deepseek',4.47),('mistral',3.51)]:
    chk(f'{g}, p90 |dH|/H (%)',v,s11['per_generator'][g]['rel_p90'],0.005)
for g,v in [('qwen',6.31),('deepseek',6.23),('mistral',5.31)]:
    chk(f'{g}, max |dH|/H (%)',v,s11['per_generator'][g]['rel_max'],0.005)
chk('Mistral, more admitted pairs in the vanilla arm (%)',40,s11['per_generator']['mistral']['added_ratio_pct'],0.5)
chk('Mistral, more own presentations (%)',28,s11['per_generator']['mistral']['own_pres_ratio_pct'],0.5)
chk('Mistral, |dH|/H at cycle 50 (%)',0.60,s11['per_generator']['mistral']['rel_c50'],0.005)
chk('more own data: change of H at cycle 50',-0.0011,s11['H50_diff_mean_ci'][0],5e-5)
chk('its CI low',-0.0044,s11['H50_diff_mean_ci'][1],5e-5)
chk('its CI high',0.0022,s11['H50_diff_mean_ci'][2],5e-5)

# --- Section 6.2, a free baseline and the length of a score (s14) -----------
chk('pooled models with a parameter count',11,s14['n'],0)
chk('smallest of them (M)',2.48,s14['span_params'][0]/1e6,0.005)
chk('largest of them (M)',98.53,s14['span_params'][1]/1e6,0.005)
chk('rho(log10 parameters, outcome)',0.825,s14['size']['rho'],5e-4)
chk('its CI low',0.429,s14['size']['ci'][0],5e-4)
chk('its CI high',0.955,s14['size']['ci'][1],5e-4)
chk('its p',0.0018,s14['size']['p'],5e-5)
chk('its leave-one-out low',0.765,s14['size']['loo'][0],5e-4)
chk('its leave-one-out high',0.877,s14['size']['loo'][1],5e-4)
chk('rho(one-epoch score, outcome) over the same 11',0.187,s14['proxy']['rho'],5e-4)
chk('its CI low',-0.481,s14['proxy']['ci'][0],5e-4)
chk('its CI high',0.717,s14['proxy']['ci'][1],5e-4)
chk('its p',0.58,s14['proxy']['p'],0.005)
chk('its leave-one-out low',-0.018,s14['proxy']['loo'][0],5e-4)
chk('its leave-one-out high',0.353,s14['proxy']['loo'][1],5e-4)
chk('partial rho of size given the score',0.818,s14['partial_size_given_proxy'],5e-4)
chk('partial rho of the score given size',-0.012,s14['partial_proxy_given_size'],5e-4)
chk('size over the eight models below 40 M',0.610,s14['small_only']['rho'],5e-4)
chk('its p',0.11,s14['small_only']['p'],0.005)
chk('models below 40 M',8,s14['small_only']['n'],0)
chk('|rho| needed at n = 11',0.456,s14['crit_n'],5e-4)
chk('settling epoch, no augmentation',5,s14['settle']['no_augmentation']['epoch'],0)
chk('settling epoch, augmentation',14,s14['settle']['augmentation']['epoch'],0)
chk('first-epoch lead, no augmentation',0.0352,s14['settle']['no_augmentation']['epoch1'],5e-5)
chk('first-epoch lead, augmentation',0.0382,s14['settle']['augmentation']['epoch1'],5e-5)
chk('final difference, no augmentation',-0.0227,s14['settle']['no_augmentation']['final'],5e-5)
chk('final difference, augmentation',-0.0085,s14['settle']['augmentation']['final'],5e-5)

# --- Appendix D, equivalence bounds (s15) -----------------------------------
T=s15['tost']
for k,v in [('25_best',0.226),('50_best',0.259),('25_yield',0.318),
            ('25_mean',0.362),('25_median',0.420),('proxy_pooled',0.663)]:
    chk(f'equivalence bound, {k}',v,T[k]['bound'],5e-4)
for k,v in [('25_best',0.0023),('50_best',0.022),('25_yield',0.069),
            ('25_mean',0.122),('25_median',0.210),('proxy_pooled',0.601)]:
    chk(f'TOST p at 0.3, {k}',v,T[k]['p_at_03'],5e-4)
chk('equivalence bound, H/P against best accuracy',0.229,dc['H/P']['bound'],5e-4)
chk('its TOST p at 0.3',0.0094,dc['H/P']['p_at_03'],5e-4)
chk('equivalence bound, H against best accuracy',0.356,dc['H']['bound'],5e-4)

# --- Section 7.1, the resolution of the score (s18) -------------------------
chk('pairs of the 19 pooled models',169,s18['n_pairs'],0)
chk('agreement over all pairs (%)',63.9,100*s18['all']['rate'],0.05)
chk('its interval, low (%)',56.4,100*s18['all']['ci'][0],0.05)
chk('its interval, high (%)',70.8,100*s18['all']['ci'][1],0.05)
B={('%.2f'%b['lo']):b for b in s18['bands']}
chk('agreement below a gap of 0.01 (%)',51.1,100*B['0.00']['rate'],0.05)
chk('its interval, low (%)',37.0,100*B['0.00']['ci'][0],0.05)
chk('its interval, high (%)',65.0,100*B['0.00']['ci'][1],0.05)
chk('pairs below a gap of 0.01',45,B['0.00']['n'],0)
chk('agreement, gap 0.01 to 0.02 (%)',66.7,100*B['0.01']['rate'],0.05)
chk('agreement, gap 0.02 to 0.03 (%)',57.5,100*B['0.02']['rate'],0.05)
chk('agreement, gap 0.03 to 0.04 (%)',80.0,100*B['0.03']['rate'],0.05)
chk('agreement, gap 0.04 and above (%)',82.4,100*B['0.04']['rate'],0.05)
Cm={('%.2f'%c['threshold']):c for c in s18['cumulative']}
chk('agreement at a gap of at least 0.03 (%)',81.0,100*Cm['0.03']['rate'],0.05)
chk('its interval, low (%)',66.7,100*Cm['0.03']['ci'][0],0.05)
chk('its interval, high (%)',90.0,100*Cm['0.03']['ci'][1],0.05)
chk('pairs at a gap of at least 0.03',42,Cm['0.03']['n'],0)
chk('span of the selected one-epoch scores',0.0606,s18['score_span'],5e-5)

# --- Section 7.2, what the score responds to (s17) --------------------------
chk('rho of log10 params with one-epoch accuracy, generated',0.484,s17['generated']['rho'],5e-4)
chk('its interval, low',0.452,s17['generated']['ci'][0],5e-4)
chk('its interval, high',0.515,s17['generated']['ci'][1],5e-4)
chk('generated candidates with both numbers',2418,s17['generated']['n'],0)
chk('rho over distinct parameter counts',0.323,s17['generated_distinct']['rho'],5e-4)
chk('its interval, low',0.246,s17['generated_distinct']['ci'][0],5e-4)
chk('its interval, high',0.397,s17['generated_distinct']['ci'][1],5e-4)
chk('distinct parameter counts',575,s17['generated_distinct']['n_distinct'],0)
chk('bootstrap over distinct counts, low',0.249,s17['generated_distinct']['boot_ci'][0],5e-4)
chk('bootstrap over distinct counts, high',0.404,s17['generated_distinct']['boot_ci'][1],5e-4)
chk('clustered bootstrap of the full set, low',0.314,s17['generated_cluster_boot_ci'][0],5e-4)
chk('clustered bootstrap of the full set, high',0.606,s17['generated_cluster_boot_ci'][1],5e-4)
chk('rho over the corpus models',0.153,s17['corpus']['rho'],5e-4)
chk('its interval, low',0.121,s17['corpus']['ci'][0],5e-4)
chk('its interval, high',0.186,s17['corpus']['ci'][1],5e-4)
chk('corpus models',3630,s17['corpus']['n'],0)
chk('rho over both pools',0.333,s17['all']['rho'],5e-4)
chk('its interval, low',0.310,s17['all']['ci'][0],5e-4)
chk('its interval, high',0.356,s17['all']['ci'][1],5e-4)
chk('candidates in both pools',6048,s17['all']['n'],0)
pb=s17['peak_band']
chk('median accuracy in the generator median band',0.5107,pb['median_size_bin_median_acc'],5e-5)
chk('median accuracy in the best-supported band',0.5641,pb['peak_bin_median_acc'],5e-5)
chk('the gap between the two bands',0.053,pb['gain'],5e-4)
chk('candidates in the best-supported band',315,pb['peak_bin_n'],0)
chk('share below that band (%)',83.2,100*pb['share_below_peak'],0.05)
chk('lower edge of the best-supported band',6.5,pb['peak_bin'][0],1e-9)
chk('upper edge of the best-supported band',7.0,pb['peak_bin'][1],1e-9)
m=s17['matched']
chk('crude mean, generated',0.5016,m['gen_mean_all'],5e-5)
chk('crude mean, corpus',0.5492,m['cor_mean_all'],5e-5)
chk('crude gap',0.0476,m['crude_gap'],5e-5)
chk('corpus beats generated in (%)',64.9,100*(1-m['cles_all']),0.05)
chk('generated candidates in the corpus decade (%)',3.3,100*m['overlap_share_of_generated'],0.05)
chk('matched bin 10^7.0-10^7.5, generated',0.5410,m['per_bin'][0]['gen_mean'],5e-5)
chk('matched bin 10^7.0-10^7.5, corpus',0.5312,m['per_bin'][0]['cor_mean'],5e-5)
chk('matched bin 10^7.0-10^7.5, n generated',54,m['per_bin'][0]['n_gen'],0)
chk('matched bin 10^7.0-10^7.5, n corpus',944,m['per_bin'][0]['n_cor'],0)
chk('matched bin 10^7.5-10^8.0, generated',0.5061,m['per_bin'][1]['gen_mean'],5e-5)
chk('matched bin 10^7.5-10^8.0, corpus',0.5555,m['per_bin'][1]['cor_mean'],5e-5)
chk('matched bin 10^7.5-10^8.0, n generated',26,m['per_bin'][1]['n_gen'],0)
chk('matched bin 10^7.5-10^8.0, n corpus',2686,m['per_bin'][1]['n_cor'],0)
chk('standardised gap',0.0340,m['standardised_gap'],5e-5)
chk('share of the crude gap removed (%)',28.5,100*m['share_of_gap_from_size'],0.05)

# --- Section 5.3, the collapse (s19) ----------------------------------------
co,ri=s19['collapse'],s19['rise']
chk('rescaled coefficient of variation',0.021,co['cv_normalised_mean'],5e-4)
chk('its maximum over the band',0.034,co['cv_normalised_max'],5e-4)
chk('raw coefficient of variation',0.199,co['cv_raw_mean'],5e-4)
chk('its maximum',0.261,co['cv_raw_max'],5e-4)
chk('reduction factor',9.7,co['reduction'],0.05)
chk('slope k of the rise',0.247,ri['k'],5e-4)
chk('its interval, low',0.221,ri['ci'][0],5e-4)
chk('its interval, high',0.273,ri['ci'][1],5e-4)
chk('R2 through the origin',0.83,ri['r2_through_origin'],0.005)
chk('slope over every post-minimum cycle',0.168,ri['k_all_cycles'],5e-4)
chk('per-run slope, lowest',0.096,ri['per_run_k_range'][0],5e-4)
chk('per-run slope, highest',0.387,ri['per_run_k_range'][1],5e-4)
CU={('%.1f'%c['t']):c for c in s19['curve'] if round(c['t']*100)%10==0}
for t,v in [('0.8',1.085),('0.9',1.031),('1.1',1.026),('1.2',1.048),('1.4',1.105)]:
    chk(f'collapsed curve at t={t}',v,CU[t]['mean'],5e-4)
for t,v in [('0.8',1.037),('0.9',1.022),('1.1',1.005),('1.2',1.024),('1.4',1.055)]:
    chk(f'lowest run at t={t}',v,CU[t]['min'],5e-4)
for t,v in [('0.8',1.121),('0.9',1.048),('1.1',1.063),('1.2',1.106),('1.4',1.155)]:
    chk(f'highest run at t={t}',v,CU[t]['max'],5e-4)
for t,v in [('0.8',0.027),('0.9',0.009),('1.1',0.020),('1.2',0.028),('1.4',0.033)]:
    chk(f'coefficient of variation at t={t}',v,CU[t]['cv'],5e-4)
chk('smallest H at a minimum',0.0320,min(s19['H_min'].values()),5e-5)
chk('largest H at a minimum',0.0487,max(s19['H_min'].values()),5e-5)
oo=s19['out_of_sample']
chk('plain arm, mean error of the law (%)',5.9,oo['plain']['mean_abs_err_pct'],0.05)
chk('plain arm, mean error of no rise (%)',10.5,oo['plain']['mean_abs_naive_pct'],0.05)

# --- Appendix D, variance components and the design table (s20) -------------
vb=s20['metrics']['best']
chk('variance share, cycle to cycle (%)',73.0,100*vb['share_cycle'],0.05)
chk('variance share, seeding arm (%)',18.0,100*vb['share_arm'],0.05)
chk('variance share, generator (%)',9.0,100*vb['share_generator'],0.05)
chk('SD, cycle to cycle',0.0391,vb['sd_cycle'],5e-5)
chk('SD, seeding arm',0.0194,vb['sd_arm'],5e-5)
chk('SD, generator',0.0137,vb['sd_generator'],5e-5)
D=s20['designs']
for k,se,mde in [('1x10',0.0268,0.0751),('1x25',0.0250,0.0701),('1x50',0.0244,0.0684),
                 ('3x25',0.0144,0.0405),('6x25',0.0102,0.0286),('6x50',0.0100,0.0279),
                 ('12x25',0.0072,0.0202),('12x50',0.0070,0.0197)]:
    chk(f'SE of the mean, {k}',se,D[k]['se'],5e-5)
    chk(f'detectable difference, {k}',mde,D[k]['mde'],5e-5)
cmp=s20['comparison']
chk('gain from doubling the horizon',0.0017,cmp['gain_from_doubling_cycles'],5e-5)
chk('gain from six replicates',0.0415,cmp['gain_from_six_runs'],5e-5)
chk('replicates against cycles, factor',24,cmp['runs_vs_cycles_ratio'],0.5)

# --- Section 6.5, the yield decomposed (s21) --------------------------------
ST={(x['from'],x['to']):x for x in s21['steps']}
for a,b,dv,dsh,dnc,di,dsy,do,df in [
        ('1-5','6-10',7.51,-4.38,2.31,-4.27,1.21,-2.08,-0.30),
        ('6-10','11-15',7.74,-9.24,-0.20,-0.59,1.00,0.40,0.81),
        ('11-15','16-20',0.82,-3.85,3.30,1.14,-0.98,0.16,-0.52),
        ('16-20','21-25',-7.67,1.53,5.43,-0.65,0.69,0.87,-0.19)]:
    st=ST[(a,b)]
    chk(f'{a}->{b}, valid',dv,100*st['d_valid'],0.005)
    chk(f'{a}->{b}, shape',dsh,100*st['d_classes']['shape'],0.005)
    chk(f'{a}->{b}, no code',dnc,100*st['d_classes']['no_code'],0.005)
    chk(f'{a}->{b}, interface',di,100*st['d_classes']['interface'],0.005)
    chk(f'{a}->{b}, syntax',dsy,100*st['d_classes']['syntax_import'],0.005)
    chk(f'{a}->{b}, other',do,100*st['d_classes']['other'],0.005)
    chk(f'{a}->{b}, floor',df,100*st['d_classes']['floor'],0.005)
R,F=s21['rise'],s21['fall']
chk('the rise in validity',16.07,100*R['d_valid'],0.005)
chk('shape repair over the rise',-17.46,100*R['d_classes']['shape'],0.005)
chk('no code over the rise',5.41,100*R['d_classes']['no_code'],0.005)
chk('interface over the rise',-3.72,100*R['d_classes']['interface'],0.005)
chk('syntax over the rise',1.23,100*R['d_classes']['syntax_import'],0.005)
chk('other over the rise',-1.51,100*R['d_classes']['other'],0.005)
chk('floor over the rise',-0.02,100*R['d_classes']['floor'],0.005)
chk('the fall in validity',-7.67,100*F['d_valid'],0.005)
chk('share of the fall from no code (%)',71,100*F['share_from_degeneration'],0.5)
CR=s21['crossing']['steps']
for i,v in enumerate([2.07,9.44,0.54,-6.96]):
    chk(f'repair minus degeneration, step {i+1}',v,100*CR[i]['net'],0.005)
chk('the maximum block is where the net turns',1,
    1 if s21['peak_block']=='16-20' and s21['crossing']['first_non_positive_net']['from']=='16-20' else 0,0)

# --- Section 6.2, what a single run would have claimed (s22) ---------------
chk('per-run trend cells',42,s22['cells'],0)
chk('cells excluding zero',12,s22['significant'],0)
chk('cells excluding zero, upwards',7,s22['significant_positive'],0)
chk('rate of cells excluding zero (%)',28.6,100*s22['rate'],0.05)
chk('Wilson lower bound of that rate (%)',17.2,100*s22['rate_ci'][0],0.05)
chk('Wilson upper bound of that rate (%)',43.6,100*s22['rate_ci'][1],0.05)
chk('binomial tail against the nominal level',6.6e-7,s22['binom_tail'],5e-8)
chk('sign test over the twelve directions',0.77,s22['sign_test_direction'],0.005)
chk('(run, horizon) families',18,s22['families'],0)
chk('families with any significant cell',8,s22['families_with_any_significant'],0)
chk('families admitting a significant rise',7,
    s22['families_with_any_significant_positive'],0)
chk('family rate of a rise (%)',38.9,100*s22['family_rate_positive'],0.05)
chk('Wilson lower bound of the family rate (%)',20,
    100*s22['family_rate_positive_ci'][0],0.6)
chk('Wilson upper bound of the family rate (%)',61,
    100*s22['family_rate_positive_ci'][1],0.6)
chk('yield: cells admitting a rise (%)',22.2,100*s22['per_metric']['yield']['rate_pos'],0.05)
chk('best accuracy: cells admitting a rise (%)',11.1,
    100*s22['per_metric']['best']['rate_pos'],0.05)
chk('duplicates: cells admitting a rise (%)',16.7,
    100*s22['per_metric']['dupl']['rate_pos'],0.05)
chk('best accuracy, cells excluding zero',5,s22['per_metric']['best']['sig'],0)
chk('yield, cells excluding zero',5,s22['per_metric']['yield']['sig'],0)
chk('duplicates, cells excluding zero',2,s22['per_metric']['dupl']['sig'],0)
H=s22['heterogeneity']
chk('within-run SE in Fisher z, 25 cycles',0.220,H['25_yield']['se_z'],5e-4)
chk('within-run SE in Fisher z, 50 cycles',0.150,H['50_best']['se_z'],5e-4)
chk('tau of the 25-cycle yield (z)',0.368,H['25_yield']['tau_z'],5e-4)
chk('tau of the 25-cycle yield (rho scale)',0.352,H['25_yield']['rho_scale'],1e-3)
chk('tau of the 50-cycle best accuracy (z)',0.257,H['50_best']['tau_z'],5e-4)
chk('tau of the 50-cycle best accuracy (rho scale)',0.251,H['50_best']['rho_scale'],1e-3)
chk('tau of the 25-cycle median accuracy (z)',0.525,H['25_median']['tau_z'],5e-4)
chk('tau of the 25-cycle median accuracy (rho scale)',0.482,H['25_median']['rho_scale'],1e-3)
chk('tau of the 25-cycle best accuracy (z)',0.072,H['25_best']['tau_z'],5e-4)
chk('I2 of the 25-cycle best accuracy (%)',9.7,H['25_best']['I2'],0.05)

# --- Section 7.1, the resolution from the replicate spread (s23) -----------
g,c=s23['components']['generated'],s23['components']['corpus']
chk('generated candidates with a size and a score',2418,g['n'],0)
chk('distinct parameter counts, generated',575,g['groups'],0)
chk('sigma within a parameter count, generated',0.0490,g['sigma_within'],5e-5)
chk('sigma between parameter counts, generated',0.0843,g['sigma_between'],5e-5)
chk('ICC of the score by parameter count, generated',0.748,g['icc'],5e-4)
chk('median gap between two candidates of a size',0.038,g['median_gap'],5e-4)
chk('share of such pairs inside 0.01 (%)',15.4,100*g['share_gap_below_001'],0.05)
chk('corpus models with a size and a score',3630,c['n'],0)
chk('distinct parameter counts, corpus',2205,c['groups'],0)
chk('sigma within a parameter count, corpus',0.0453,c['sigma_within'],5e-5)
chk('sigma between parameter counts, corpus',0.0747,c['sigma_between'],5e-5)
chk('ICC of the score by parameter count, corpus',0.731,c['icc'],5e-4)
chk('bands inside the measured interval',5,s23['bands_inside_interval'],0)
chk('bands compared',5,s23['bands_total'],0)
chk('mean absolute error of the prediction',0.066,s23['mean_absolute_error'],5e-4)
PB={('%.3f'%b['lo']):b for b in s23['bands_predicted']}
for lo,pred in [('0.000',0.529),('0.010',0.586),('0.020',0.641),
                ('0.030',0.693),('0.040',0.765)]:
    chk(f'predicted agreement, band from {lo}',pred,PB[lo]['predicted'],5e-4)
chk('gap needed for 80% agreement',0.058,s23['gap_needed_for']['0.80'],5e-4)
chk('gap needed for 90% agreement',0.089,s23['gap_needed_for']['0.90'],5e-4)
chk('the span the pipeline selects over',0.0606,s23['proxy_range'],5e-5)
BD=s23['bands']
chk('smallest sigma_within inside a half-decade',0.034,
    min(v['sigma_within'] for v in BD.values()),5e-4)
chk('largest sigma_within inside a half-decade',0.060,
    max(v['sigma_within'] for v in BD.values()),5e-4)
UP={k:v for k,v in BD.items() if float(k.split('-')[0])>=5.5}
chk('smallest ICC above 10^5.5',0.52,min(v['icc'] for v in UP.values()),0.005)
chk('largest ICC above 10^5.5',0.67,max(v['icc'] for v in UP.values()),0.005)
chk('candidates above 10^5.5 (%)',72,
    100*sum(v['n'] for v in UP.values())/g['n'],0.6)
chk('ICC of the smallest band',0.80,BD['4.5-5.0']['icc'],0.005)
chk('ICC of the second band',0.84,BD['5.0-5.5']['icc'],0.005)

# --- Section 7.1, how many to shortlist (s24) ------------------------------
T={t['k']:t for t in s24['table']}
chk('pooled models',19,s24['n'],0)
chk('best full-training accuracy in the pool',0.9335,s24['best_full'],5e-5)
chk('full accuracy of the score top pick',0.9251,s24['top1_full'],5e-5)
chk('regret of the top pick',0.0084,s24['top1_regret'],5e-5)
chk('shortlist size first containing the best',7,s24['k_shortlist_contains_best'],0)
chk('shortlist size at which the ranking is spent',6,s24['k_gain_spent'],0)
chk('random shortlist matching the top pick',7,s24['random_equivalent_of_top1'],0)
for k,e,gn in [(1,0.8975,0.0276),(2,0.9091,0.0160),(3,0.9149,0.0102),
               (4,0.9187,0.0064),(5,0.9215,0.0036),(6,0.9236,0.0015),
               (7,0.9253,0.0082),(10,0.9286,0.0049)]:
    chk(f'random shortlist E[max] at k={k}',e,T[k]['random_expected'],5e-5)
    chk(f'value of the ranking at k={k}',gn,T[k]['gain'],5e-5)

# --- Section 6.4, the record-patience rule (s25) ---------------------------
PK={t['k']:t for t in s25['patience']}
for k,cy,un,fm,fx,z in [(3,6.5,1088,0.0262,0.0740,2),(5,10.0,1000,0.0128,0.0564,4),
                        (10,16.5,838,0.0120,0.0564,4),(15,21.5,712,0.0120,0.0564,4),
                        (20,33.8,404,0.0000,0.0000,6),(25,37.2,321,0.0000,0.0000,6)]:
    chk(f'patience {k}, cycles run',cy,PK[k]['mean_cycles'],0.05)
    chk(f'patience {k}, candidates unspent',un,PK[k]['mean_saved'],0.5)
    chk(f'patience {k}, mean forgone',fm,PK[k]['mean_forgone'],5e-5)
    chk(f'patience {k}, max forgone',fx,PK[k]['max_forgone'],5e-5)
    chk(f'patience {k}, runs at no cost',z,PK[k]['zero_cost_runs'],0)
chk('patience 20, share unspent (%)',32,100*PK[20]['mean_saved_share'],0.6)
chk('patience 10, share unspent (%)',67,100*PK[10]['mean_saved_share'],0.6)
chk('patience 5, share unspent (%)',80,100*PK[5]['mean_saved_share'],0.6)
chk('patience 3, share unspent (%)',87,100*PK[3]['mean_saved_share'],0.6)
chk('patience 15, share unspent (%)',57,100*PK[15]['mean_saved_share'],0.6)
chk('patience 25, share unspent (%)',26,100*PK[25]['mean_saved_share'],0.6)
LR={r['run']:r for r in s25['per_run'] if r['horizon']==50}
chk('latest last record among the 50-cycle runs',40,max(r['last_record'] for r in LR.values()),0)

# --- Section 6.5, one currency (s26) ---------------------------------------
chk('budget fit, intercept',0.5354,s26['fit']['a'],5e-5)
chk('budget fit, slope',0.0284,s26['fit']['b'],5e-5)
chk('accuracy bought by a doubling',0.0197,s26['conversions']['doubling'],5e-5)
FT=s26['conversions']['fine_tuning_yield']
chk('valid share, frozen (%)',34.7,100*FT['from_'],0.05)
chk('valid share, fine-tuned (%)',52.2,100*FT['to'],0.05)
chk('effective budget factor of the fine-tuning',1.50,FT['factor'],0.005)
chk('accuracy equivalent of the fine-tuning',0.0116,FT['accuracy_equivalent'],5e-5)
# the direct measurement the conversion is an upper bound on
DIR=s26['direct']; DPG=DIR['per_generator']
chk('frozen control, Qwen per-cycle best accuracy',0.0010,DPG['qwen']['per_cycle_diff'],5e-5)
chk('frozen control, DeepSeek per-cycle best accuracy',-0.0276,
    DPG['deepseek']['per_cycle_diff'],5e-5)
chk('frozen control, intervals containing zero',2,DIR['intervals_containing_zero'],0)
chk('generators where the frozen best matched or beat the fine-tuned',2,
    DIR['generators_where_frozen_at_least_as_good'],0)
chk('generators where the frozen best beat every fine-tuned replicate',1,
    DIR['generators_where_frozen_beats_all'],0)
chk('frozen best model, Qwen',0.6779,DPG['qwen']['best_frozen'],5e-5)
chk('frozen best model, DeepSeek',0.6795,DPG['deepseek']['best_frozen'],5e-5)
YH=s26['conversions']['yield_hump']
chk('yield at the start of the hump (%)',39.3,100*YH['from_'],0.05)
chk('yield at the top of the hump (%)',50.8,100*YH['to'],0.05)
chk('budget factor of the hump',1.29,YH['factor'],0.005)
chk('accuracy equivalent of the hump',0.0073,YH['accuracy_equivalent'],5e-5)
chk('budget factor of the H/P stopping cost',1.21,s26['prices']['stop_rule_hp']['factor'],0.005)
RP={r['k']:r for r in s26['prices']['record_patience']}
chk('budget factor of patience 10',1.53,RP[10]['factor'],0.005)
chk('budget factor of patience 20',1.00,RP[20]['factor'],0.005)
DM={(d['runs'],d['cycles']):d for d in s26['prices']['design_mde']}
chk('budget factor of one run of 50',11.1,DM[(1,50)]['factor'],0.05)
chk('budget factor of six runs of 50',2.7,DM[(6,50)]['factor'],0.05)
chk('budget factor of twelve runs of 25',2.0,DM[(12,25)]['factor'],0.05)
chk('smallest resolvable difference against the fine-tuning',1.7,
    s26['fine_tuning_vs_design']['ratio'],0.05)
PC=s26['prices']['prior_claim']
chk('prior-work gain, from (%)',28.1,100*PC['from_'],0.05)
chk('prior-work gain, to (%)',51.0,100*PC['to'],0.05)
chk('prior-work gain',0.229,PC['accuracy'],5e-4)
chk('budget factor of the prior-work gain',3210,PC['factor'],5.0)
chk('prior gain against the fine-tuning (times)',20,
    s26['fine_tuning_vs_prior']['ratio'],0.5)
chk('detectable drift as a share of the prior gain',0.218,
    0.05/PC['accuracy'],0.005)

# --- Section 6.4, which number transfers (s27) ----------------------------
M=s27['components']
chk('cycle of the minimum, mean',27.33,M['probe_cycle_min']['mean'],0.005)
chk('cycle of the minimum, CV (%)',26.8,100*M['probe_cycle_min']['cv'],0.05)
chk('cycle of the minimum, between generators (%)',98.9,
    100*M['probe_cycle_min']['share_between_generator'],0.05)
chk('cycle of the minimum, largest arm gap',2,M['probe_cycle_min']['max_arm_difference'],0)
chk('depth of the minimum, mean',0.0392,M['H_min']['mean'],5e-5)
chk('depth of the minimum, CV (%)',19.1,100*M['H_min']['cv'],0.05)
chk('depth of the minimum, between generators (%)',99.9,
    100*M['H_min']['share_between_generator'],0.05)
chk('depth of the minimum, largest arm gap',0.0006,M['H_min']['max_arm_difference'],5e-5)
chk('rise to cycle 50, between generators (%)',88.1,
    100*M['rise_pct']['share_between_generator'],0.05)
chk('H/P at the minimum, mean',1.9582,M['hp_at_min']['mean'],5e-5)
chk('H/P at the minimum, CV (%)',4.3,100*M['hp_at_min']['cv'],0.05)
chk('H/P at the minimum, between generators (%)',10.3,
    100*M['hp_at_min']['share_between_generator'],0.05)
chk('H - P at the minimum, CV (%)',21.0,100*M['hp_minus']['cv'],0.05)
chk('H - P at the minimum, between generators (%)',96.3,
    100*M['hp_minus']['share_between_generator'],0.05)
chk('the ratio is tighter than the difference by',4.9,
    s27['ratio_vs_difference']['factor'],0.05)

# --- Section 6.3, what the probe's contamination costs (s28) --------------
PP=s28['per_probe']
chk('development examples',56,PP['V2']['n_examples'],0)
chk('development near-copies',36,PP['V2']['near_copies'],0)
chk('test examples',54,PP['V4']['n_examples'],0)
chk('test near-copies',26,PP['V4']['near_copies'],0)
chk('mean rise, development, all',15.89,PP['V2']['mean'],0.005)
chk('mean rise, development, screened',32.09,PP['V2j']['mean'],0.005)
chk('mean rise, test, all',32.25,PP['V4']['mean'],0.005)
chk('mean rise, test, screened',35.55,PP['V4b']['mean'],0.005)
chk('development, all: runs rising',5,PP['V2']['positive'],0)
chk('development, screened: runs rising',6,PP['V2j']['positive'],0)
chk('test, screened: runs rising',6,PP['V4b']['positive'],0)
AP,CP,PR=s28['all_pairs'],s28['clean_probes'],s28['paired']
chk('probe-run pairs',24,AP['n'],0)
chk('probe-run pairs rising',23,AP['positive'],0)
chk('sign test over the 24 pairs',3.0e-6,AP['sign_p'],5e-8)
chk('screened pairs rising',12,CP['positive'],0)
chk('sign test over the screened pairs',4.9e-4,CP['sign_p'],5e-6)
chk('mean rise over the screened pairs',33.82,CP['mean'],0.005)
chk('smallest rise over the screened pairs',19.92,CP['min'],0.005)
chk('paired understatement (points)',9.75,PR['mean_difference'],0.005)
chk('pairs where screening raises the rise',11,PR['positive'],0)
chk('sign test over the 12 paired differences',0.006,PR['sign_p'],5e-4)

# --- Section 7.2, the envelope at matched size (s29) ---------------------
EB={('%.1f'%b['band']):b for b in s29['bands']}
chk('generated candidates in the envelope',2418,s29['n_generated'],0)
chk('corpus models in the envelope',3630,s29['n_corpus'],0)
chk('whole-pool median, generated',0.5124,s29['pool_medians']['generated'],5e-5)
chk('whole-pool median, corpus',0.5636,s29['pool_medians']['corpus'],5e-5)
chk('whole-pool gap',0.0512,s29['pool_medians']['difference'],5e-5)
for b,ng,gm,g9,gx,nc,cm,c9,cx in [
        ('7.0',54,0.5398,0.6314,0.6717,944,0.5391,0.6384,0.6885),
        ('7.5',26,0.5012,0.5866,0.6570,2686,0.5727,0.6450,0.6903)]:
    e=EB[b]
    chk(f'band 10^{b}, generated n',ng,e['n_gen'],0)
    chk(f'band 10^{b}, generated median',gm,e['gen_median'],5e-5)
    chk(f'band 10^{b}, generated p90',g9,e['gen_p90'],5e-5)
    chk(f'band 10^{b}, generated max',gx,e['gen_max'],5e-5)
    chk(f'band 10^{b}, corpus n',nc,e['n_cor'],0)
    chk(f'band 10^{b}, corpus median',cm,e['cor_median'],5e-5)
    chk(f'band 10^{b}, corpus p90',c9,e['cor_p90'],5e-5)
    chk(f'band 10^{b}, corpus max',cx,e['cor_max'],5e-5)
for b,ng,gm,g9,gx in [('4.5',342,0.4242,0.5441,0.6367),('5.0',166,0.5112,0.5984,0.6386),
                      ('5.5',766,0.5107,0.6107,0.6701),('6.0',612,0.5529,0.6376,0.6977),
                      ('6.5',315,0.5641,0.6507,0.7110),('8.0',10,0.4587,0.4892,0.4892)]:
    e=EB[b]
    chk(f'band 10^{b}, generated n',ng,e['n_gen'],0)
    chk(f'band 10^{b}, generated median',gm,e['gen_median'],5e-5)
    chk(f'band 10^{b}, generated p90',g9,e['gen_p90'],5e-5)
    chk(f'band 10^{b}, generated max',gx,e['gen_max'],5e-5)
chk('matched-size median difference, lower band',0.0007,
    EB['7.0']['gen_median']-EB['7.0']['cor_median'],5e-5)
chk('matched-size p90 difference, lower band',-0.0070,
    EB['7.0']['gen_p90']-EB['7.0']['cor_p90'],5e-5)
chk('matched-size max difference, lower band',-0.0168,
    EB['7.0']['gen_max']-EB['7.0']['cor_max'],5e-5)
chk('matched-size median difference, upper band',-0.0715,
    EB['7.5']['gen_median']-EB['7.5']['cor_median'],5e-5)
chk('generated candidates in a comparable band (%)',3.3,
    100*s29['generated_share_in_comparable'],0.05)

# --- Section 6.1, the cycle index as a shared factor (s35) ---------------
SQ={q['key']:q for q in s35['quantities']}
chk('cycles in the crossed layout',50,s35['n_cycles'],0)
chk('runs in the crossed layout',6,s35['n_runs'],0)
for key,cyc,run,res,F in [('best',14.5,23.7,61.9,1.17),('bestma',5.0,58.0,37.0,0.68),
                          ('H',85.0,0.6,14.3,29.6),('P',90.4,0.4,9.2,49.4),
                          ('HP',87.5,4.8,7.7,57.1)]:
    q=SQ[key]
    chk(f'{key}: cycle share (%)',cyc,100*q['share_cycle'],0.05)
    chk(f'{key}: run share (%)',run,100*q['share_col'] if 'share_col' in q else 100*q['share_run'],0.05)
    chk(f'{key}: residual share (%)',res,100*q['share_resid'],0.05)
    chk(f'{key}: F of the cycle effect',F,q['F_cycle'],0.05)
chk('numerator df of the cycle effect',49,SQ['best']['df1'],0)
for key,pp in [('best',0.231),('bestma',0.96),('H',0.0002),('P',0.0002)]:
    chk(f'{key}: permutation p of the cycle effect',pp,SQ[key]['p_cycle_perm'],0.012)
chk('permutations of the cycle order',4000,SQ['best']['n_perm'],0)
chk('best accuracy, jackknife pairwise low',-0.101,
    SQ['best']['pairwise_ci_jackknife'][0],5e-4)
chk('best accuracy, jackknife pairwise high',0.167,
    SQ['best']['pairwise_ci_jackknife'][1],5e-4)
chk('denominator df of the cycle effect',245,SQ['best']['df2'],0)
chk('p of the cycle effect, best accuracy',0.22,SQ['best']['p_cycle'],0.005)
chk('p of the cycle effect, 5-cycle average',0.95,SQ['bestma']['p_cycle'],0.005)
chk('pairwise rho between runs, best accuracy',0.033,SQ['best']['pairwise_mean'],5e-4)
chk('pairwise rho, lower limit',-0.028,SQ['best']['pairwise_ci'][0],5e-4)
chk('pairwise rho, upper limit',0.095,SQ['best']['pairwise_ci'][1],5e-4)
chk('pairwise rho between runs, held-out loss',0.601,SQ['H']['pairwise_mean'],5e-4)
chk('pairwise rho between runs, training loss',0.998,SQ['P']['pairwise_mean'],5e-4)
chk('lowest pairwise rho, held-out loss',0.139,SQ['H']['pairwise_min'],5e-4)
chk('pairwise rho, two arms of one generator',0.123,SQ['best']['pairwise_same_generator'],5e-4)

# --- Section 6.3, the turn out of sample (s36) ---------------------------
chk('original runs used to locate the turn',6,s36['original']['n'],0)
chk('mean cycle of the original minima',27.3,s36['original']['mean'],0.05)
chk('SD of the original minima',7.3,s36['original']['sd'],0.05)
chk('prediction interval, lower end',7.0,s36['prediction_interval']['lo'],0.05)
chk('prediction interval, upper end',47.6,s36['prediction_interval']['hi'],0.05)
chk('held-out runs',6,s36['new']['n'],0)
chk('held-out minima inside the prediction interval',6,s36['inside_prediction_interval'],0)
chk('held-out minima inside the observed range',4,s36['inside_observed_range'],0)
chk('mean cycle of the held-out minima',33.8,s36['new']['mean'],0.05)
chk('Welch shift of the minimum (cycles)',6.5,s36['welch']['shift'],0.05)
chk('Welch t of the shift',1.69,s36['welch']['t'],0.005)
chk('Welch df of the shift',9.6,s36['welch']['df'],0.05)
chk('Welch p of the shift',0.12,s36['welch']['p'],0.005)
chk('exact permutation p of the shift',0.14,s36['shift_exact']['p_perm'],0.005)
chk('assignments enumerated for the shift',924,s36['shift_exact']['draws'],0)
chk('exact rank-sum p of the shift',0.19,s36['shift_exact']['p_ranksum'],0.005)
chk('exact permutation p of the depth',0.013,s36['depth_exact']['p_perm'],5e-4)
chk('exact rank-sum p of the depth',0.015,s36['depth_exact']['p_ranksum'],5e-4)
chk('runs that turn, both pipelines',12,s36['all_turn']['positive'],0)
chk('runs in both pipelines',12,s36['all_turn']['n'],0)
chk('sign test over the 12 runs',4.9e-4,s36['all_turn']['sign_p'],5e-6)
chk('smallest rise over the 12 runs (%)',1.95,s36['all_turn']['smallest'],0.005)
chk('mean rise, original runs (%)',18.5,s36['original']['mean_rise'],0.05)
chk('mean rise, held-out runs (%)',6.6,s36['new']['mean_rise'],0.05)
chk('ratio of the two depths',2.8,s36['depth_ratio'],0.05)
for i,c in enumerate(sorted([26,28,34,35,39,41])):
    chk(f'held-out minimum {i+1}',c,sorted(s36['new']['minima'])[i],0)

# --- Section 7.1, the error budget (s30) ---------------------------------
chk('models with a three-seed SD',7,s30['n_sd_models'],0)
chk('seed SD of full training',0.0026,s30['sigma_seed'],5e-5)
chk('SD of a three-seed mean',0.0015,s30['sigma_mean'],5e-5)
chk('SE of a pair difference within a funnel',0.0021,s30['se_within'],5e-5)
chk('SE of a pair difference across funnels',0.0030,s30['se_between'],5e-5)
chk('comparable pairs in the error budget',169,s30['n_pairs'],0)
chk('oracle ceiling over all pairs (%)',97.4,100*s30['oracle_all'],0.05)
chk('measured agreement over all pairs (%)',63.9,100*s30['observed_all'],0.05)
chk('share of the shortfall due to the criterion (%)',7.1,100*s30['criterion_share_of_shortfall'],0.05)
chk('pairs not separated by full training',20,s30['indistinguishable'],0)
chk('share of pairs not separated (%)',11.8,100*s30['indistinguishable_share'],0.05)
EB={('%.2f'%b['lo']):b for b in s30['bands']}
for lo,n_,obs,ocl,pe,pw in [('0.00',45,51.1,98.2,53.5,52.9),('0.01',42,66.7,96.3,60.5,58.6),
                            ('0.02',40,57.5,97.8,67.1,64.1),('0.03',25,80.0,97.7,73.2,69.3),
                            ('0.04',17,82.4,96.8,81.3,76.6)]:
    b=EB[lo]
    chk(f'band {lo}: pairs',n_,b['n'],0)
    chk(f'band {lo}: measured agreement (%)',obs,100*b['observed'],0.05)
    chk(f'band {lo}: oracle ceiling (%)',ocl,100*b['oracle_ceiling'],0.05)
    chk(f'band {lo}: predicted from sigma_e (%)',pe,100*b['predicted_sigma_e'],0.05)
    chk(f'band {lo}: predicted from sigma_w (%)',pw,100*b['predicted_sigma_w'],0.05)
chk('calibrated score noise',0.040,s30['sigma_e'],5e-4)
chk('score noise from equal-size candidates',0.049,s30['sigma_w'],5e-4)
chk('ratio of the two noise estimates',1.22,s30['sigma_w']/s30['sigma_e'],0.005)

# --- Section 7.1, what the score converts (s33) --------------------------
SV={(r['sigma_name'],r['m']):r for r in s33['rows']}
chk('candidates generated per cycle',25,s33['headline']['m_cycle_generated'],0)
for m,ew,ee,rw,re,cw,ce in [(13,52.1,59.8,6.8,7.8,0.0185,0.0146),
                            (25,37.6,45.4,9.4,11.3,0.0277,0.0224),
                            (650,5.1,7.9,33.4,51.6,0.0842,0.0718)]:
    chk(f'm={m}: converted share, sigma_w (%)',ew,100*SV[('sigma_w',m)]['efficiency'],0.05)
    chk(f'm={m}: converted share, sigma_e (%)',ee,100*SV[('sigma_e',m)]['efficiency'],0.05)
    chk(f'm={m}: equivalent random candidates, sigma_w',rw,SV[('sigma_w',m)]['equivalent_random'],0.05)
    chk(f'm={m}: equivalent random candidates, sigma_e',re,SV[('sigma_e',m)]['equivalent_random'],0.05)
    chk(f'm={m}: cost, sigma_w',cw,SV[('sigma_w',m)]['priced'],5e-5)
    chk(f'm={m}: cost, sigma_e',ce,SV[('sigma_e',m)]['priced'],5e-5)
chk('random loss avoided at m=25, sigma_w (%)',81,
    100*SV[('sigma_w',25)]['share_of_random_loss_avoided'],0.5)
chk('random loss avoided at m=25, sigma_e (%)',85,
    100*SV[('sigma_e',25)]['share_of_random_loss_avoided'],0.5)

# --- Section 7.1, what a proxy validation can resolve (s37) --------------
chk('resolution floor, 19 models',0.605,s37['headline']['mde_19'],5e-4)
chk('resolution floor, within one funnel',0.709,s37['headline']['mde_within'],5e-4)
chk('resolution floor, six models',0.793,s37['headline']['mde_6'],5e-4)
chk('models needed to certify 0.60 (pairs independent)',20,
    s37['needed']['0.60']['models_if_pairs_independent'],0)
chk('models needed to certify 0.60 (models only)',189,
    s37['needed']['0.60']['models_if_only_models_count'],0)
chk('models needed to certify 0.55 (pairs independent)',40,
    s37['needed']['0.55']['models_if_pairs_independent'],0)
chk('models needed to certify 0.55 (models only)',778,
    s37['needed']['0.55']['models_if_only_models_count'],0)

# --- Section 7.1, the funnel split (s31) ---------------------------------
FN={f['funnel']:f for f in s31['funnels']}
for key,n_,mp,md in [('frozen-generator_funnel',5,0.6693,-0.0284),
                     ('one-epoch_funnel',5,0.6846,-0.0153),
                     ('monitored-loop_funnel',3,0.6893,-0.0138),
                     ('confirmatory_funnel',6,0.6956,0.0033)]:
    chk(f'{key}: models',n_,FN[key]['n'],0)
    chk(f'{key}: mean score',mp,FN[key]['mean_proxy'],5e-5)
    chk(f'{key}: mean outcome',md,FN[key]['mean_delta'],5e-5)
chk('the funnel orders agree',1,1 if s31['orders_identical'] else 0,0)
chk('Spearman over the four funnel means',1.00,s31['rho_funnel_means'],5e-4)
chk('share of the outcome variance between funnels (%)',39.2,100*s31['delta_between_share'],0.05)
chk('ICC of the outcome between funnels',0.32,s31['delta_icc'],0.005)
chk('Kruskal-Wallis H over the funnels',6.24,s31['kruskal']['H'],0.005)
chk('Kruskal-Wallis df',3,s31['kruskal']['df'],0)
chk('Kruskal-Wallis p',0.10,s31['kruskal']['p'],0.005)
chk('within-funnel pairs',37,s31['split']['within']['n'],0)
chk('within-funnel agreements',20,s31['split']['within']['agree'],0)
chk('within-funnel agreement (%)',54.1,100*s31['split']['within']['rate'],0.05)
chk('within-funnel interval, low (%)',38.4,100*s31['split']['within']['wilson'][0],0.05)
chk('within-funnel interval, high (%)',69.0,100*s31['split']['within']['wilson'][1],0.05)
chk('within-funnel exact p',0.74,s31['split']['within']['p'],0.005)
chk('between-funnel pairs',132,s31['split']['between']['n'],0)
chk('between-funnel agreements',88,s31['split']['between']['agree'],0)
chk('between-funnel agreement (%)',66.7,100*s31['split']['between']['rate'],0.05)
chk('between-funnel interval, low (%)',58.3,100*s31['split']['between']['wilson'][0],0.05)
chk('between-funnel interval, high (%)',74.1,100*s31['split']['between']['wilson'][1],0.05)
chk('between-funnel exact p',0.0002,s31['split']['between']['p'],5e-5)
chk('all-pairs exact p',0.0004,s31['split']['all']['p'],5e-5)
fr=s31['frozen_vs_rest']
chk('frozen funnel, median outcome',-0.0239,fr['median_frozen'],5e-5)
chk('other funnels, median outcome',-0.0093,fr['median_other'],5e-5)
chk('frozen funnel, Mann-Whitney U',13,fr['U'],0)
chk('frozen funnel, Mann-Whitney z',-2.04,fr['z'],0.005)
chk('frozen funnel, Mann-Whitney p',0.042,fr['p'],5e-4)
chk('frozen funnel, exact rank-sum p',0.042,fr['p_exact'],5e-4)
chk('frozen funnel, rank assignments enumerated',11628,fr['exact_draws'],0)
chk('frozen funnel, permutation p on the means',0.037,fr['p_perm_means'],1e-3)
chk('agreement tests in the family',5,s31['agreement_family']['size'],0)
chk('all-pairs Holm-adjusted p',0.0015,s31['split']['all']['p_holm'],5e-5)
chk('across-funnel Holm-adjusted p',0.0008,s31['split']['between']['p_holm'],5e-5)
chk('models outside the frozen funnel',14,fr['n_other'],0)

# --- Section 7.1, the tie band in operation (s32) ------------------------
TG=s32['pools']['generated']['depths']
TC=s32['pools']['corpus']['depths']
chk('resolving threshold used for the tie band',0.01,s32['resolving_threshold'],1e-9)
chk('tie share, whole generated pool (%)',5.8,100*TG[0]['share'],0.05)
chk('tie share, generated top decile (%)',33.3,100*TG[2]['share'],0.05)
chk('tie share, generated top 5% (%)',41.1,100*TG[3]['share'],0.05)
chk('tie share, generated top 2% (%)',46.9,100*TG[4]['share'],0.05)
chk('tie share, corpus top decile (%)',51.8,100*TC[2]['share'],0.05)
chk('tie share, corpus top 2% (%)',83.4,100*TC[4]['share'],0.05)

# --- Section 7.2, the price of the size prior (s34) ----------------------
SB=s34['pools']['generated']['by_quantile']['0.95']
chk('hit threshold, 95th percentile',0.6389,SB['threshold'],5e-5)
chk('pooled hit rate (%)',5.0,100*SB['pooled_rate'],0.05)
chk('pooled candidates per hit',20.1,SB['pooled_per_hit'],0.05)
BD={('%.1f'%b['band']):b for b in SB['bands']}
for band,n_,share,med,rate in [('3.0',30,1.2,0.3127,0.0),('3.5',4,0.2,0.3276,0.0),
                               ('4.0',91,3.8,0.3527,0.0),('4.5',342,14.1,0.4242,0.0),
                               ('5.0',166,6.9,0.5112,0.0),('5.5',766,31.7,0.5107,1.4),
                               ('6.0',612,25.3,0.5529,8.8),('6.5',315,13.0,0.5641,16.2),
                               ('7.0',54,2.2,0.5398,5.6),('7.5',26,1.1,0.5012,3.8),
                               ('8.0',10,0.4,0.4587,0.0),('8.5',2,0.1,0.5756,0.0)]:
    b=BD[band]
    chk(f'size band 10^{band}: candidates',n_,b['n'],0)
    chk(f'size band 10^{band}: share of the pool (%)',share,100*b['share_of_pool'],0.05)
    chk(f'size band 10^{band}: median accuracy',med,b['median'],5e-5)
    chk(f'size band 10^{band}: hit rate (%)',rate,100*b['rate'],0.05)
chk('best band, candidates per hit',6.2,BD['6.5']['per_hit'],0.05)
chk('best band, factor',3.26,BD['6.5']['factor'],0.005)
chk('band 10^6, candidates per hit',11.3,BD['6.0']['per_hit'],0.05)
chk('band 10^5.5, candidates per hit',69.6,BD['5.5']['per_hit'],0.05)
chk('share of the pool below the best band (%)',83.2,100*SB['below_best_share'],0.05)
chk('highest hit rate below the best band (%)',8.8,100*SB['below_best_max_rate'],0.05)
chk('bands with no hit at all',3,len(SB['dead_bands']),0)
chk('share of the pool in those bands (%)',24.8,100*SB['dead_share'],0.05)
RS={r['label']:r for r in SB['restrictions']}
chk('restriction 10^6-10^7: candidates',927,RS['10^6-10^7']['n'],0)
chk('restriction 10^6-10^7: share of the pool (%)',38.3,100*RS['10^6-10^7']['share_of_pool'],0.05)
chk('restriction 10^6-10^7: hit rate (%)',11.3,100*RS['10^6-10^7']['rate'],0.05)
chk('restriction 10^6-10^7: factor',2.28,RS['10^6-10^7']['factor'],0.005)
chk('restriction 10^6-10^7: priced',0.0234,RS['10^6-10^7']['priced'],5e-5)
chk('restriction 10^6.5-10^7: candidates',315,RS['10^6.5-10^7']['n'],0)
chk('restriction 10^6.5-10^7: factor',3.26,RS['10^6.5-10^7']['factor'],0.005)
chk('restriction 10^6.5-10^7: priced',0.0335,RS['10^6.5-10^7']['priced'],5e-5)
chk('priced range over the quantiles, low',0.0179,s34['headline']['priced_range'][0],5e-5)
chk('priced range over the quantiles, high',0.0247,s34['headline']['priced_range'][1],5e-5)
chk('narrow band range, low',0.0244,s34['headline']['priced_range_narrow'][0],5e-5)
chk('narrow band range, high',0.0381,s34['headline']['priced_range_narrow'][1],5e-5)
chk('corpus models in the size-budget pool',3630,s34['pools']['corpus']['n'],0)
chk('half-decades the corpus occupies',2,len(s34['pools']['corpus']['bands_present']),0)

# --- Section 7.3, the swing of the contrast (s38) ------------------------
SW={x['label']:x for x in s38['settings']}
chk('selected span of the score',0.0606,s38['selected_span'],5e-5)
chk('no augmentation: difference at epoch 1',0.0352,SW['no augmentation']['at_score_epoch'],5e-5)
chk('no augmentation: difference at epoch 50',-0.0227,SW['no augmentation']['at_convergence'],5e-5)
chk('no augmentation: swing',0.0579,SW['no augmentation']['swing'],5e-5)
chk('no augmentation: swing over the span (%)',96,100*SW['no augmentation']['swing_over_span'],0.5)
chk('augmentation: difference at epoch 1',0.0382,SW['augmentation']['at_score_epoch'],5e-5)
chk('augmentation: difference at epoch 50',-0.0085,SW['augmentation']['at_convergence'],5e-5)
chk('augmentation: swing',0.0467,SW['augmentation']['swing'],5e-5)
chk('augmentation: swing over the span (%)',77,100*SW['augmentation']['swing_over_span'],0.5)
chk('no augmentation: ordering settles at epoch',5,SW['no augmentation']['epoch_ordering_settles'],0)
chk('augmentation: ordering settles at epoch',14,SW['augmentation']['epoch_ordering_settles'],0)
chk('generated model reaches 99% of its final at epoch',16,SW['no augmentation']['epoch_99_generated'],0)
chk('reference reaches 99% of its final at epoch',24,SW['no augmentation']['epoch_99_reference'],0)
chk('generated gain after epoch 25',0.0016,SW['no augmentation']['late_gain_generated'],5e-5)
chk('reference gain after epoch 25',0.0093,SW['no augmentation']['late_gain_reference'],5e-5)
chk('ratio of the late gains',5.9,SW['no augmentation']['late_gain_ratio'],0.05)

# --- Section 7.6, the sampling ceiling (s39) -----------------------------
P39=s39['pool']; BM=s39['budget_model']; HR=s39['headroom']
F39={f['span']:f for f in BM['fits']}
chk('scored candidates in the ceiling pool',2418,s39['n_generated'],0)
chk('largest values in the tail fit',200,s39['k_head'],0)
chk('measured slope per ln n',0.0187,BM['slope_measured'],5e-5)
chk('slope predicted by the pool',0.0167,BM['slope_predicted'],5e-5)
chk('ratio of predicted to measured slope',0.89,BM['slope_ratio'],0.005)
chk('anchor offset of the order-statistics model',-0.0099,BM['anchor_offset'],5e-5)
chk('rms of the log fit, n = 1-50',0.0242,F39['1-50']['rms_logfit'],5e-5)
chk('rms of the order statistics, n = 1-50',0.0276,F39['1-50']['rms_ordstat'],5e-5)
chk('rms anchored, n = 1-50',0.0223,F39['1-50']['rms_ordstat_anchored'],5e-5)
chk('rms of the log fit, n = 51-150',0.0074,F39['51-150']['rms_logfit'],5e-5)
chk('rms of the order statistics, n = 51-150',0.0062,F39['51-150']['rms_ordstat'],5e-5)
chk('rms anchored, n = 51-150',0.0046,F39['51-150']['rms_ordstat_anchored'],5e-5)
chk('rms of the log fit, n = 151-215',0.0098,F39['151-215']['rms_logfit'],5e-5)
chk('rms of the order statistics, n = 151-215',0.0097,F39['151-215']['rms_ordstat'],5e-5)
chk('rms anchored, n = 151-215',0.0006,F39['151-215']['rms_ordstat_anchored'],5e-5)
chk('rms of the log fit, n = 1-215',0.0138,F39['1-215']['rms_logfit'],5e-5)
chk('rms of the order statistics, n = 1-215',0.0149,F39['1-215']['rms_ordstat'],5e-5)
chk('rms anchored, n = 1-215',0.0112,F39['1-215']['rms_ordstat_anchored'],5e-5)
chk('how much closer the anchored model is beyond 150',16,BM['tail_improvement'],0.5)
chk('tail shape of the pool',-0.292,P39['gamma_moment'],5e-4)
chk('tail shape, lower 95%',-0.477,P39['gamma_lo'],5e-3)
chk('tail shape, upper 95%',-0.135,P39['gamma_hi'],5e-3)
chk('tail shape by maximum likelihood',-0.275,P39['gamma_mle'],5e-3)
chk('fitted endpoint of the pool',0.7233,P39['endpoint_moment'],5e-4)
chk('endpoint, lower 95%',0.6959,P39['endpoint_lo'],5e-3)
chk('endpoint, upper 95%',0.7986,P39['endpoint_hi'],5e-3)
chk('observed pool maximum',0.7110,P39['maximum'],5e-5)
chk('share of bootstrap resamples bounded',1.0,P39['bounded_share'],1e-9)
KS={r['k']:r for r in s39['k_sweep']}
# how much independent support the tail has, and the fit without the repeats
TS39=s39['tail_support']; CB39=s39['cluster_bootstrap']
DV39={v['how']:v for v in s39['dedup']['variants']}
chk('distinct parameter counts in the 200 largest scores',78,TS39['distinct_counts'],0)
chk('largest architecture cluster in the tail',27,TS39['largest_cluster'],0)
chk('distinct parameter counts in the pool',575,CB39['n_clusters'],0)
chk('tail shape, lower 95% (architectures)',-0.549,CB39['gamma_lo'],5e-3)
chk('tail shape, upper 95% (architectures)',-0.100,CB39['gamma_hi'],5e-3)
chk('endpoint, lower 95% (architectures)',0.6846,CB39['endpoint_lo'],5e-3)
chk('endpoint, upper 95% (architectures)',0.8274,CB39['endpoint_hi'],5e-3)
chk('share of architecture resamples bounded (%)',99.9,100*CB39['bounded_share'],0.05)
chk('deduplicated pool size',575,DV39['max']['n'],0)
chk('deduplicated tail shape, best per size',-0.246,DV39['max']['gamma'],5e-3)
chk('deduplicated endpoint, best per size',0.7355,DV39['max']['endpoint'],5e-3)
chk('deduplicated tail shape, one at random',-0.583,DV39['random']['gamma'],5e-3)
chk('deduplicated endpoint, one at random',0.6796,DV39['random']['endpoint'],5e-3)
# the re-pricing across every endpoint the data admit
ES39={r['endpoint']:r for r in s39['endpoint_sensitivity']['rows']}
chk('headroom above a 25-cycle run, point estimate',0.0281,
    ES39['point estimate']['headroom_625'],5e-4)
chk('headroom above a 25-cycle run, deduplicated',0.0402,
    ES39['deduplicated, best per count']['headroom_625'],5e-4)
chk('headroom above a 25-cycle run, upper architecture bound',0.1322,
    ES39['cluster bootstrap, upper']['headroom_625'],5e-4)
chk('gains beyond every admissible endpoint',0,
    len(s39['endpoint_sensitivity']['unreachable_in_every_variant']),0)
chk('endpoint at k = 100',0.7443,KS[100]['endpoint'],5e-4)
chk('endpoint at k = 150',0.7195,KS[150]['endpoint'],5e-4)
chk('endpoint at k = 250',0.7208,KS[250]['endpoint'],5e-4)
chk('endpoint at k = 300',0.7255,KS[300]['endpoint'],5e-4)
chk('expected best after 625 candidates',0.6953,HR['at_625'],5e-4)
chk('expected best after 1,250 candidates',0.7004,HR['at_1250'],5e-4)
chk('share of the climb spent at 1,250 (%)',68,100*HR['spent_at_1250'],0.5)
chk('accuracy left above 1,250 candidates',0.0229,HR['remaining_at_1250'],5e-4)
CU={round(r['gain'],4):r for r in s39['currency']['rows']}
chk('budget factor of +0.0116, log fit',1.5,CU[0.0116]['factor_logfit'],0.05)
chk('budget factor of +0.0116, bounded',6.5,CU[0.0116]['factor_bounded'],0.05)
chk('budget factor of +0.0234, log fit',2.3,CU[0.0234]['factor_logfit'],0.05)
chk('budget factor of +0.0234, bounded',476,CU[0.0234]['factor_bounded'],1.0)
chk('budget factor of +0.0335, log fit',3.3,CU[0.0335]['factor_logfit'],0.05)
chk('budget factor of +0.072, log fit',12.7,CU[0.072]['factor_logfit'],0.05)
chk('+0.0335 unreachable by sampling',0,0 if not CU[0.0335]['reachable'] else 1,0)
chk('+0.072 unreachable by sampling',0,0 if not CU[0.072]['reachable'] else 1,0)
# the hit rates of Section 7.5, resampling architectures rather than candidates
G34=s34['pools']['generated']['by_quantile']['%.2f'%s34['headline_quantile']]
BD34={round(t['band'],1):t for t in G34['bands']}
RS34={r['label']:r for r in G34['restrictions']}
chk('distinct sizes in the best band',109,BD34[6.5]['distinct_counts'],0)
chk('distinct sizes that produce a hit in the best band',19,
    BD34[6.5]['distinct_hit_counts'],0)
chk('best band hit rate, lower 95% (architectures, %)',6.5,
    100*BD34[6.5]['cluster_ci'][0],0.2)
chk('best band hit rate, upper 95% (architectures, %)',26.8,
    100*BD34[6.5]['cluster_ci'][1],0.2)
chk('wide band priced, lower 95% (architectures)',0.0091,
    RS34['10^6-10^7']['priced_ci'][0],5e-4)
chk('wide band priced, upper 95% (architectures)',0.0344,
    RS34['10^6-10^7']['priced_ci'][1],5e-4)
chk('narrow band priced, lower 95% (architectures)',0.0076,
    RS34['10^6.5-10^7']['priced_ci'][0],5e-4)
chk('narrow band priced, upper 95% (architectures)',0.0478,
    RS34['10^6.5-10^7']['priced_ci'][1],5e-4)
B39={b['label']:b for b in s39['bands']}
chk('endpoint inside the size band',0.7678,B39['in 1e6-1e7']['endpoint'],5e-3)
chk('endpoint inside the band, lower 95%',0.6917,B39['in 1e6-1e7']['endpoint_lo'],5e-3)
chk('endpoint inside the band, upper 95%',1.0143,B39['in 1e6-1e7']['endpoint_hi'],5e-2)
chk('endpoint outside the size band',0.6529,B39['outside 1e6-1e7']['endpoint'],5e-3)
chk('endpoint outside the band, lower 95%',0.6414,B39['outside 1e6-1e7']['endpoint_lo'],5e-3)
chk('endpoint outside the band, upper 95%',0.6937,B39['outside 1e6-1e7']['endpoint_hi'],5e-3)
chk('candidates outside the band (%)',61.7,100*B39['outside 1e6-1e7']['n']/s39['n_generated'],0.1)
chk('the band is worth at 25 candidates',0.0163,s39['band_gain_25'],5e-5)
chk('the band is worth at 5,000 candidates',0.0015,s39['band_gain_5000'],5e-5)
chk('corpus tail shape',-0.382,s39['corpus']['gamma'],5e-3)
chk('corpus endpoint',0.6926,s39['corpus']['endpoint'],5e-4)
chk('corpus endpoint, lower 95%',0.6850,s39['corpus']['endpoint_lo'],5e-3)
chk('corpus endpoint, upper 95%',0.7092,s39['corpus']['endpoint_hi'],5e-3)

# --- Section 4.5, the stopping rule as a detector (s40) ------------------
SC=s40['scores']; SW40={round(r['threshold'],2):r for r in s40['sweep']}
FC40={round(r['threshold'],2):r for r in s40['first_crossing']}
chk('(run, cycle) pairs in the detector test',300,SC['ratio']['n_pos']+SC['ratio']['n_neg'],0)
chk('post-minimum cycles',136,SC['ratio']['n_pos'],0)
chk('pre-minimum cycles',164,SC['ratio']['n_neg'],0)
chk('pooled AUC of H/P',0.9994,SC['ratio']['pooled_auc'],5e-5)
# the article reports the run-level interval; the pairwise one is quoted only
# as the figure it does not use
CB40=s40['cluster_bootstrap']
chk('AUC of H/P, lower 95% (runs resampled)',0.9989,CB40['auc_lo'],5e-4)
chk('AUC of H/P, upper 95% (runs resampled)',1.0000,CB40['auc_hi'],5e-4)
chk('AUC of H/P, lower 95% (pairwise, not used)',0.9964,SC['ratio']['auc_lo'],5e-4)
chk('maximising threshold, lower 95% (runs resampled)',1.95,CB40['threshold_lo'],1e-9)
chk('maximising threshold, upper 95% (runs resampled)',2.00,CB40['threshold_hi'],1e-9)
# the within-run AUC is forced by monotonicity and is reported as such
MO40=s40['monotonicity']
chk('lowest within-run AUC of H/P (forced)',1.000,SC['ratio']['min_run_auc'],5e-4)
chk('lowest rank correlation of H/P with the cycle index',0.951,MO40['min_rho'],5e-4)
chk('highest rank correlation of H/P with the cycle index',0.997,MO40['max_rho'],5e-4)
# the six values that carry the threshold
AM40=s40['at_minimum']
chk('runs behind the threshold',6,AM40['n'],0)
chk('smallest H/P at a minimum',1.817,AM40['min'],5e-4)
chk('largest H/P at a minimum',2.057,AM40['max'],5e-4)
chk('mean H/P at the minima',1.958,AM40['mean'],5e-4)
chk('CV of H/P at the minima (%)',4.3,100*AM40['cv'],0.05)
# leave-one-run-out transfer
LO40=s40['loro']
chk('leave-one-run-out thresholds fitted',1,len(LO40['thresholds']),0)
chk('leave-one-run-out threshold',2.0,LO40['thresholds'][0],1e-9)
chk('leave-one-run-out earliest firing (cycles)',0,LO40['min_offset'],0)
chk('leave-one-run-out latest firing (cycles)',2,LO40['max_offset'],0)
chk('leave-one-run-out runs located within two cycles',6,LO40['within_2_cycles'],0)
chk('pooled AUC of P alone',0.9460,SC['P']['pooled_auc'],5e-4)
chk('pooled AUC of H alone',0.2875,SC['H']['pooled_auc'],5e-4)
chk('sensitivity at 1.8',1.000,SW40[1.8]['sens'],5e-4)
chk('specificity at 1.8',0.890,SW40[1.8]['spec'],5e-4)
chk('sensitivity at 1.9',1.000,SW40[1.9]['sens'],5e-4)
chk('specificity at 1.9',0.933,SW40[1.9]['spec'],5e-4)
chk('sensitivity at 2.0',0.985,SW40[2.0]['sens'],5e-4)
chk('specificity at 2.0',0.994,SW40[2.0]['spec'],5e-4)
chk("Youden's J at 2.0",0.979,SW40[2.0]['youden'],5e-4)
chk('sensitivity at 2.1',0.941,SW40[2.1]['sens'],5e-4)
chk('specificity at 2.1',1.000,SW40[2.1]['spec'],5e-4)
chk('sensitivity at 2.2',0.882,SW40[2.2]['sens'],5e-4)
chk("Youden's J at 2.2",0.882,SW40[2.2]['youden'],5e-4)
chk('sensitivity at 2.5',0.691,SW40[2.5]['sens'],5e-4)
chk('specificity at 1.5',0.354,SW40[1.5]['spec'],5e-4)
chk('the Youden-optimal threshold',2.0,s40['best_youden']['threshold'],1e-9)
chk('earliest firing at 2.0 (cycles)',0,FC40[2.0]['min_offset'],0)
chk('latest firing at 2.0 (cycles)',2,FC40[2.0]['max_offset'],0)
chk('earliest firing at 1.8 (cycles)',-3,FC40[1.8]['min_offset'],0)
chk('latest firing at 1.8 (cycles)',0,FC40[1.8]['max_offset'],0)
chk('runs firing early at 1.8',5,FC40[1.8]['early_runs'],0)
chk('earliest firing at 2.2 (cycles)',1,FC40[2.2]['min_offset'],0)
chk('latest firing at 2.2 (cycles)',5,FC40[2.2]['max_offset'],0)
chk('largest ratio before any minimum',2.057,s40['separation']['global_gap_lo'],5e-4)
chk('smallest ratio after any minimum',1.941,s40['separation']['global_gap_hi'],5e-4)
chk('width of the band 2.0 sits in',0.12,s40['separation']['global_gap_lo']-s40['separation']['global_gap_hi'],0.005)

# --- Section 3.4, what one further run would report (s41) ----------------
R41={(r['horizon'],r['metric']):r for r in s41['rows']}
chk('prediction intervals computed',5,len(s41['rows']),0)
chk('best@25: pooled rho',-0.120,R41[(25,'best')]['pooled'],5e-4)
chk('best@25: CI low',-0.246,R41[(25,'best')]['ci_lo'],5e-4)
chk('best@25: CI high',0.010,R41[(25,'best')]['ci_hi'],5e-4)
chk('best@25: PI low',-0.576,R41[(25,'best')]['pi_lo'],5e-4)
chk('best@25: PI high',0.393,R41[(25,'best')]['pi_hi'],5e-4)
chk('best@25: PI over CI',3.8,R41[(25,'best')]['width_ratio'],0.05)
chk('best@25: P(single run positive)',0.30,R41[(25,'best')]['p_single_run_positive'],0.005)
chk('yield@25: pooled rho',0.1255,R41[(25,'yield')]['pooled'],5e-4)
chk('yield@25: PI low',-0.700,R41[(25,'yield')]['pi_lo'],5e-4)
chk('yield@25: PI high',0.808,R41[(25,'yield')]['pi_hi'],5e-4)
chk('yield@25: PI over CI',3.2,R41[(25,'yield')]['width_ratio'],0.05)
chk('yield@25: P(single run positive)',0.62,R41[(25,'yield')]['p_single_run_positive'],0.005)
chk('best@50: PI low',-0.744,R41[(50,'best')]['pi_lo'],5e-4)
chk('best@50: PI high',0.680,R41[(50,'best')]['pi_hi'],5e-4)
chk('yield@50: PI low',-0.815,R41[(50,'yield')]['pi_lo'],5e-4)
chk('yield@50: PI high',0.842,R41[(50,'yield')]['pi_hi'],5e-4)
chk('duplicates@50: PI low',-0.851,R41[(50,'dupl')]['pi_lo'],5e-4)
chk('duplicates@50: PI high',0.851,R41[(50,'dupl')]['pi_hi'],5e-4)
chk('narrowest prediction interval width',0.969,min(r['pi_width'] for r in s41['rows']),0.05)
chk('prediction intervals containing zero',5,sum(1 for r in s41['rows'] if r['pi_lo']<0<r['pi_hi']),0)
SCL={r['runs']:r for r in s41['scaling']}
chk('CI width at 96 pooled runs',0.09,SCL[96]['ci_width'],0.005)
chk('PI width at 96 pooled runs',0.84,SCL[96]['pi_width'],0.005)

B42={e['block']:e for e in s42['per_block']}
OS=s42['order_statistics']; BC=s42['budget_curve']; FZ=s42['frozen_pooled']
CP=s42['competence_phase']
chk('throughput: pool size',2418,s42['pool']['n'],0)
chk('throughput: valid draws, block 1-5',9.83,B42['1-5']['valid_draws'],0.005)
chk('throughput: valid draws, block 6-10',11.25,B42['6-10']['valid_draws'],0.005)
chk('throughput: valid draws, peak block',12.70,B42['11-15']['valid_draws'],0.005)
chk('throughput: valid draws, block 16-20',12.20,B42['16-20']['valid_draws'],0.005)
chk('throughput: valid draws, block 21-25',11.17,B42['21-25']['valid_draws'],0.005)
chk('throughput: E[max], block 1-5',0.6295,B42['1-5']['exp_max'],5e-5)
chk('throughput: E[max], block 6-10',0.6333,B42['6-10']['exp_max'],5e-5)
chk('throughput: E[max], peak block',0.6366,B42['11-15']['exp_max'],5e-5)
chk('throughput: E[max], block 16-20',0.6355,B42['16-20']['exp_max'],5e-5)
chk('throughput: E[max], block 21-25',0.6331,B42['21-25']['exp_max'],5e-5)
chk('throughput: order-statistic gain, rise',0.0070,OS['gain_rise'],5e-5)
chk('throughput: budget-curve gain, rise',0.0073,BC['gain_rise'],5e-5)
chk('throughput: draw factor over the rise',1.292,BC['factor_rise'],0.0005)
chk('throughput: agreement of the two routes',0.0002,s42['agreement']['abs'],5e-5)
chk('throughput: agreement as a share of the effect (%)',3.0,100*s42['agreement']['rel'],0.05)
chk('throughput: block gain 6-10',0.0038,B42['6-10']['exp_max']-B42['1-5']['exp_max'],5e-5)
chk('throughput: block gain 16-20',0.0060,B42['16-20']['exp_max']-B42['1-5']['exp_max'],5e-5)
chk('throughput: block gain 21-25',0.0036,B42['21-25']['exp_max']-B42['1-5']['exp_max'],5e-5)
chk('frozen contrast: valid share frozen (%)',34.7,100*FZ['valid_frozen'],0.05)
chk('frozen contrast: valid share fine-tuned (%)',52.2,100*FZ['valid_finetuned'],0.05)
chk('frozen contrast: valid draws frozen',8.68,FZ['draws_frozen'],0.005)
chk('frozen contrast: valid draws fine-tuned',13.06,FZ['draws_finetuned'],0.005)
chk('frozen contrast: E[max] frozen',0.6257,FZ['exp_max_frozen'],5e-5)
chk('frozen contrast: E[max] fine-tuned',0.6373,FZ['exp_max_finetuned'],5e-5)
chk('frozen contrast: order-statistic gain',0.0116,FZ['gain_os'],5e-5)
chk('frozen contrast: budget-curve gain',0.0116,FZ['gain_curve'],5e-5)
chk('frozen contrast: draw factor',1.50,FZ['factor'],0.005)
# the same contrast priced at the level of the three generator families
FC=s42['frozen_cluster']
chk('frozen contrast: generator families',3,FC['n_clusters'],0)
chk('frozen contrast: degrees of freedom',2,FC['df'],0)
chk('frozen contrast: cluster-pooled factor',1.49,FC['factor_mean'],0.005)
chk('frozen contrast: factor interval low',0.89,FC['factor_ci'][0],0.005)
chk('frozen contrast: factor interval high',2.50,FC['factor_ci'][1],0.005)
chk('frozen contrast: cluster-pooled gain',0.0113,FC['gain_curve_mean'],5e-5)
chk('frozen contrast: its interval low',-0.0033,FC['gain_curve_ci'][0],5e-5)
chk('frozen contrast: its interval high',0.0259,FC['gain_curve_ci'][1],5e-5)
for g,lo,hi,gn in [('mistral',24.5,42.8,0.0181),('qwen',33.8,54.3,0.0134),
                   ('deepseek',52.9,62.4,0.0041)]:
    d=s42['frozen'][g]
    chk(f'frozen contrast: {g} valid frozen (%)',lo,100*d['valid_frozen'],0.05)
    chk(f'frozen contrast: {g} valid fine-tuned (%)',hi,100*d['valid_finetuned'],0.05)
    chk(f'frozen contrast: {g} gain',gn,d['gain_os'],5e-5)
KS={e['K']:e for e in CP['ksweep']}
chk('competence phase: rho at K=4',0.34,KS[4]['rho'],0.005)
chk('competence phase: rho at K=5',0.41,KS[5]['rho'],0.005)
chk('competence phase: p at K=5',0.026,KS[5]['p'],5e-4)
chk('competence phase: permutation p at K=5',0.0065,KS[5]['p_perm'],1.5e-3)
chk('competence phase: rho at K=6',0.46,KS[6]['rho'],0.005)
chk('competence phase: p at K=6',0.005,KS[6]['p'],5e-4)
chk('competence phase: permutation p at K=6',0.0007,KS[6]['p_perm'],5e-4)
SW=CP['sweep']
chk('competence phase: K at the strongest cell',6,SW['K_argmax'],0)
chk('competence phase: sweep-wide permutation p',0.0069,SW['p_sweepwide'],1.5e-3)
chk('competence phase: parametric p at that cell',0.0046,
    SW['p_parametric_at_argmax'],5e-5)
chk('competence phase: permutations of the sweep',20000,SW['n_perm'],0)
chk('competence phase: random-effects rho at K=6',0.61,SW['re_rho_at_argmax'],0.005)
chk('competence phase: its interval low',0.06,SW['re_ci_at_argmax'][0],0.005)
chk('competence phase: its interval high',0.87,SW['re_ci_at_argmax'][1],0.005)
chk('competence phase: rho at K=8',0.26,KS[8]['rho'],0.005)
chk('competence phase: rho at K=10',0.05,KS[10]['rho'],0.005)
chk('competence phase: last significant K',6,CP['last_significant_K'],0)
chk('competence phase: step from cycles 1-3 to 4-6',0.0372,CP['step_1_3_to_4_6'],5e-5)
chk('competence phase: step interval low',-0.0036,CP['step_ci'][0],5e-5)
chk('competence phase: step interval high',0.0780,CP['step_ci'][1],5e-5)
chk('competence phase: share the throughput term explains (%)',19,100*CP['explained_share'],0.5)
chk('competence phase: permutation p of the best window (%)',5.4,100*CP['perm_p'],0.05)
chk('competence phase: permuted windows in the first eight cycles (%)',17,
    100*CP['perm_early_share'],0.5)
chk('competence phase: runs with an early window',3,CP['runs_with_early_window'],0)
chk('competence phase: strongest pooled window starts at cycle',4,CP['window_start'],0)
chk('mean prediction: pooled mean-accuracy trend',-0.138,
    s42['mean_prediction']['measured_mean_trend_rho_25'],5e-4)


# ---- the base corpus as a released artefact (s43) ----------------------
CR=s43
chk('corpus: training examples',444,CR['counts']['train'],0)
chk('corpus: development examples',56,CR['counts']['dev'],0)
chk('corpus: test examples',54,CR['counts']['test'],0)
chk('corpus: examples in all',554,CR['counts']['total'],0)
chk('corpus: distinct source models',277,CR['sources']['total'],0)
chk('corpus: source models behind the training split',222,CR['sources']['train'],0)
chk('corpus: training examples from ga- models',426,CR['provenance']['train_by_prefix']['ga-'],0)
chk('corpus: training examples from GenFractalNet models',18,
    CR['provenance']['train_by_prefix']['GenFractalNet'],0)
chk('corpus: full training examples',222,CR['provenance']['train_by_example_type']['full'],0)
chk('corpus: infill training examples',222,CR['provenance']['train_by_example_type']['infill'],0)
for pair in ('train_dev','train_test','dev_test'):
    d=CR['disjoint'][pair]
    chk('corpus: %s shared ids'%pair,0,d['shared_ids'],0)
    chk('corpus: %s shared source models'%pair,0,d['shared_sources'],0)
    chk('corpus: %s shared target programs'%pair,0,d['shared_targets'],0)
chk('corpus: shipped files whose checksum matches',5,
    sum(1 for c in CR['checksums']['files'].values() if c['ok']),0)
SC=CR['screening']
chk('corpus: screening cap',0.8,SC['cap'],1e-9)
chk('corpus: shingle length of the screening',10,SC['shingle_k'],0)
chk('probe contamination: development near-copies',36,SC['splits']['dev']['n_near_copy'],0)
chk('probe contamination: development examples below the cap',20,
    SC['splits']['dev']['n_screened'],0)
chk('probe contamination: test near-copies',26,SC['splits']['test']['n_near_copy'],0)
chk('probe contamination: test examples below the cap',28,
    SC['splits']['test']['n_screened'],0)
chk('corpus: screened development file rows',20,SC['splits']['dev']['screened_file_rows'],0)
chk('corpus: screened test file rows',28,SC['splits']['test']['screened_file_rows'],0)

# --- Section 3.5, the significance audit (s44) ---------------------------
A44=s44['overall']
chk('audit: stated tests in the register',33,A44['n_with_p'],0)
chk('audit: pre-registered tests',14,A44['n_confirmatory'],0)
chk('audit: exploratory tests',19,A44['n_exploratory'],0)
chk('audit: pre-registered rejecting raw',5,A44['confirmatory_reject_raw'],0)
chk('audit: pre-registered rejecting after Holm',2,A44['confirmatory_reject_holm'],0)
chk('audit: exploratory rejecting raw',13,A44['exploratory_reject_raw'],0)
chk('audit: exploratory rejecting after Benjamini-Hochberg',12,
    A44['exploratory_reject_bh'],0)
chk('audit: repaired tests',12,len(s44['repaired']),0)
chk('audit: repaired tests crossing 0.05',2,s44['n_repaired_crossing_005'],0)
RP={r['claim']:r for r in s44['repaired']}
for claim,po,pn in [
        ('the valid share rises to its maximum',2.8e-10,0.0065),
        ('the valid share falls from its maximum',7.7e-4,0.147),
        ('block 16-20 against block 21-25',0.023,0.328),
        ('the competence phase dates to the first six cycles',0.0046,0.0069),
        ('the cycle index reaches the held-out loss',2.4e-78,0.0002),
        ('the cycle index reaches the per-cycle best accuracy',0.224,0.231),
        ('the frozen funnel ends lowest',0.0417,0.0420),
        ('the turn location shifts between pipelines',0.123,0.141),
        ('the per-cycle best accuracy is non-stationary somewhere',0.0049,0.0075),
        ('the memorisation rise survives decontamination',4.9e-4,0.031),
        ('a contaminated probe understates the rise',0.0063,0.031),
        ('the yield trend runs against the mean-accuracy trend',0.0139,0.0171)]:
    r=RP[claim]
    chk(f'audit: {claim}, old p',po,r['p_old'],max(5e-4,abs(po)*0.02))
    chk(f'audit: {claim}, new p',pn,r['p_new'],max(1.5e-3,abs(pn)*0.02))
TY=s44['throughput_yardstick']
chk('audit: pooled yardstick',0.0116,TY['point_pooled'],5e-5)
chk('audit: cluster-pooled yardstick',0.0113,TY['point_cluster'],5e-5)
chk('audit: its interval contains zero',1,1 if TY['contains_zero'] else 0,0)
chk('audit: all families move the same way',1,1 if TY['all_same_sign'] else 0,0)


# the reports of the four audit checks, loaded with a fresh reader because
# the short name L is reused above
_L=lambda n: json.load(open(os.path.join(RESULTS_DIR,n)))

# --- Section 3.6, what the corpus determines (s46) ------------------------
s46=_L('s46_corpus_determinants.json')
ES,DL=s46['effective_size'],s46['dilution']
chk('corpus determinants: training rows',444,ES['rows'],0)
chk('corpus determinants: distinct target programs',222,ES['distinct_programs'],0)
chk('corpus determinants: source models',222,ES['sources'],0)
chk('corpus determinants: largest family share (%)',96.4,100*ES['largest_family_share'],0.05)
chk('corpus determinants: families by entropy',1.19,ES['effective_families'],0.005)
chk('corpus determinants: dilution in rows',7.2,DL['mean_ratio_rows'],0.05)
chk('corpus determinants: dilution in distinct programs',3.6,DL['mean_ratio_programs'],0.05)
RD={(r['tokenisation'],r['shingle']):r for r in s46['redundancy']['rows']}
for key,within,dev,test,adev,atest in [
        (('word',10),0.382,0.406,0.380,0,0),
        (('ident',10),0.638,0.682,0.633,16,4),
        (('ident',20),0.483,0.508,0.478,6,2),
        (('char',40),0.539,0.599,0.543,8,2),
        (('line',3),0.469,0.514,0.463,0,0)]:
    r=RD[key]
    tag='%s k=%d'%key
    chk('redundancy: %s, within the training split'%tag,within,r['within_median'],5e-4)
    chk('redundancy: %s, development against training'%tag,dev,r['dev']['median'],5e-4)
    chk('redundancy: %s, test against training'%tag,test,r['test']['median'],5e-4)
    chk('redundancy: %s, development above the cap'%tag,adev,r['dev']['above_shipped_cap'],0)
    chk('redundancy: %s, test above the cap'%tag,atest,r['test']['above_shipped_cap'],0)
chk('redundancy: metrics whose within-train maximum is the largest',5,
    s46['redundancy']['metrics_with_within_max_higher'],0)
chk('redundancy: metrics tried',5,s46['redundancy']['metrics'],0)
chk('redundancy: largest gap between the two medians',0.060,
    s46['redundancy']['max_cross_minus_within'],5e-4)
chk('redundancy: shipped development near-copies',36,s46['redundancy']['shipped_dev'],0)
chk('redundancy: shipped test near-copies',26,s46['redundancy']['shipped_test'],0)
chk('redundancy: most development examples any metric puts above the cap',16,
    s46['redundancy']['dev_above_cap_range'][1],0)
chk('redundancy: most test examples any metric puts above the cap',4,
    s46['redundancy']['test_above_cap_range'][1],0)
SP=s46['size_prior']
chk('size prior: training rows with no parameter estimate (%)',40.1,
    100*SP['unknown_share'],0.05)
chk('size prior: rows with an estimate',266,SP['known'],0)
BD={round(b['band'],1):b for b in SP['bands']}
for band,corpus,gen,rate in [
        (3.5,1.5,0.2,0.0),(4.0,3.0,3.9,0.0),(4.5,11.3,14.6,0.0),(5.0,8.3,7.1,0.0),
        (5.5,26.3,32.6,1.4),(6.0,24.8,26.0,8.8),(6.5,18.8,13.4,16.2),(7.0,6.0,2.3,5.6)]:
    b=BD[band]
    chk('size prior: corpus share of 10^%.1f (%%)'%band,corpus,100*b['corpus_share'],0.05)
    chk('size prior: generated share of 10^%.1f (%%)'%band,gen,100*b['gen_share'],0.05)
    chk('size prior: top-5%% rate in 10^%.1f (%%)'%band,rate,100*b['rate'],0.05)
chk('size prior: points moved into 10^5.5',6.3,100*BD[5.5]['shift'],0.05)
chk('size prior: points moved out of 10^6.5',-5.4,100*BD[6.5]['shift'],0.05)
chk('size prior: hit rate as generated (%)',5.06,100*SP['rate_generated'],0.005)
chk('size prior: hit rate with the corpus distribution (%)',5.94,100*SP['rate_corpus_matched'],0.005)
chk('size prior: budget factor of matching the corpus',1.17,SP['factor'],0.005)
chk('size prior: worth on the logarithmic fit',0.0045,SP['worth_logfit'],5e-5)
chk('size prior: worth at 25 candidates on the bounded curve',0.0029,
    SP['worth_bounded_25'],5e-5)

# --- Section 4.6, the conformal threshold (s45) ---------------------------
s45=_L('s45_conformal_stop.json')
CT=s45['conformal_threshold']
pre=sorted(v['pre_min_max'] for v in CT['per_run'].values())
for i,v in enumerate([1.777,1.902,1.931,1.934,1.979,1.986]):
    chk('conformal: largest H/P before a minimum, run %d'%(i+1),v,pre[i],5e-4)
chk('conformal: threshold the six runs support',1.986,CT['threshold'],5e-4)
chk('conformal: margin of the article threshold above it',0.014,CT['article_margin'],5e-4)
chk('conformal: risk bound (%)',14.3,100*CT['risk_bound'],0.05)
chk('conformal: runs needed for a 5% bound',19,CT['runs_for_risk']['0.05'],0)
chk('conformal: runs in the bound',6,CT['n_runs'],0)
SW={(round(r['threshold'],2),r['confirm']):r for r in s45['sweep']}
for th,m,fired,early,off,saved in [
        (1.80,1,6,5,-2.00,617),(1.85,1,6,5,-1.33,600),(1.85,3,6,0,0.67,550),
        (1.95,1,6,2,0.00,567),(1.95,3,6,0,2.00,517),(2.00,1,6,0,1.17,538),
        (2.00,2,6,0,2.17,512),(2.10,1,6,0,2.33,508),(2.20,1,6,0,3.67,475)]:
    r=SW[(th,m)]
    tag='%.2f, m=%d'%(th,m)
    chk('stop sweep: %s, runs fired'%tag,fired,r['fired'],0)
    chk('stop sweep: %s, runs stopped early'%tag,early,r['early'],0)
    chk('stop sweep: %s, mean offset'%tag,off,r['mean_offset'],0.005)
    chk('stop sweep: %s, candidates unevaluated'%tag,saved,r['mean_saved'],0.5)
chk('stop sweep: forgone accuracy below 1.95',0.0063,SW[(1.90,1)]['mean_forgone'],5e-5)
chk('stop sweep: forgone accuracy from 1.95 up',0.0055,SW[(2.00,1)]['mean_forgone'],5e-5)
chk('stop sweep: spread of the forgone accuracy at m=1',0.0008,
    s45['cost_is_flat']['spread'],5e-5)
TC=s45['turn_calibration']
MT=TC['methods']
for i,(lo,hi,width,nominal,cov) in enumerate([
        (7.0,47.6,40.6,0.95,6),(18.0,35.0,17.0,0.857,4),
        (12.7,42.0,29.2,0.95,6),(18.0,50.0,None,0.857,6)]):
    m=MT[i]
    chk('turn interval %d: lower end'%(i+1),lo,m['lo'],0.05)
    chk('turn interval %d: upper end'%(i+1),hi,m['hi'],0.05)
    chk('turn interval %d: nominal level'%(i+1),nominal,m['nominal'],5e-4)
    chk('turn interval %d: held-out runs covered'%(i+1),cov,m['covered'],0)
    if width is not None:
        chk('turn interval %d: width'%(i+1),width,m['width'],0.05)
chk('turn interval: the parametric one is this many times wider',2.4,TC['width_ratio'],0.05)
chk('turn: held-out minima inside the conformal range',4,MT[1]['covered'],0)
chk('turn: the two misses are at cycles 39 and 41',80,
    sum(m['cycle'] for m in TC['misses']),0)

# --- Section 7.9, the allocation problem (s47) ----------------------------
s47=_L('s47_allocation.json')
DV=s47['depth_vs_breadth']
chk('allocation: quadrature check at a small noise scale',0.0,
    DV['checks']['small_sigma']['relative_error'],1e-4)
chk('allocation: quadrature against a seeded simulation',0.0,
    DV['checks']['monte_carlo']['absolute_difference'],1e-4)
BE={(r['scale'],r['T']):r for r in DV['breakeven']}
chk('allocation: two epochs never pay at a cycle budget',1,
    1 if BE[('sigma_e',25)]['never_pays'] else 0,0)
chk('allocation: cost of two epochs at a cycle budget',-0.0071,
    BE[('sigma_e',25)]['gap_at_one'],5e-4)
for T,le,lw in [(125,0.88,0.74),(625,0.55,0.47),(1250,0.46,0.41),(5000,0.35,0.31)]:
    chk('allocation: breakeven share at T=%d, sigma_e'%T,le,BE[('sigma_e',T)]['lam_star'],0.005)
    chk('allocation: breakeven share at T=%d, sigma_w'%T,lw,BE[('sigma_w',T)]['lam_star'],0.005)
chk('allocation: cells where one epoch is best',30,DV['one_epoch_cells'],0)
chk('allocation: cells in the sweep',50,DV['cells'],0)
chk('allocation: the two-epoch side study difference',-0.0170,
    DV['side_study']['difference'],5e-5)
LV={l['key']:l for l in s47['levers']}
chk('allocation: validity factor',1.50,LV['yield']['factor'],0.005)
chk('allocation: corpus-matched factor',1.17,LV['corpus']['factor'],0.005)
chk('allocation: factor of 10^6-10^7',2.28,LV['band67']['factor'],0.005)
chk('allocation: factor of 10^6.5-10^7',3.26,LV['band657']['factor'],0.005)
PB={b['n']:b for b in s47['per_budget']}
for key,v25,v625,v1250,v5000,logfit,share in [
        ('yield',0.0080,0.0031,0.0026,0.0017,0.0116,11),
        ('corpus',0.0030,0.0013,0.0010,0.0007,0.0045,4),
        ('band67',0.0150,0.0060,0.0049,0.0033,0.0234,21),
        ('band657',0.0206,0.0082,0.0067,0.0045,0.0335,29)]:
    chk('allocation: %s at 25 candidates'%key,v25,PB[25]['values_tail'][key],5e-5)
    chk('allocation: %s at 625 candidates'%key,v625,PB[625]['values_tail'][key],5e-5)
    chk('allocation: %s at 1,250 candidates'%key,v1250,PB[1250]['values_tail'][key],5e-5)
    chk('allocation: %s at 5,000 candidates'%key,v5000,PB[5000]['values_tail'][key],5e-5)
    chk('allocation: %s on the logarithmic fit'%key,logfit,
        PB[25]['logfit_values'][key],5e-5)
    chk('allocation: %s as a share of the headroom (%%)'%key,share,
        100*PB[25]['value_shares'][key],0.5)
chk('allocation: the headroom shares move by at most',0.005,
    s47['headline']['headroom_shares_constant'],5e-4)
PR={(p['a'],p['b']):p for p in PB[25]['pairs']}
for a,b,factor,joint,ssum,lost in [
        ('yield','corpus',1.77,0.0106,0.0110,3),
        ('yield','band67',3.43,0.0213,0.0230,7),
        ('yield','band657',4.91,0.0262,0.0286,8)]:
    p=PR[(a,b)]
    tag='%s+%s'%(a,b)
    chk('allocation: %s, factor'%tag,factor,p['factor'],0.005)
    chk('allocation: %s, together'%tag,joint,p['joint'],5e-5)
    chk('allocation: %s, rows added'%tag,ssum,p['sum'],5e-5)
    chk('allocation: %s, share of the sum lost (%%)'%tag,lost,100*p['share_lost'],0.5)
chk('allocation: the strongest pair reaches, at 1,250',0.7089,
    PB[1250]['stack']['reaches'],5e-5)
chk('allocation: and is still short of the endpoint by',0.0145,
    PB[1250]['stack']['short_of_endpoint'],5e-5)

# --- Section 6.9, reconciling the two estimates (s48) ---------------------
s48=_L('s48_yardstick_breakdown.json')
AC=s48['account']
chk('reconciliation: valid draws of a frozen cycle',8.68,AC['n_frozen'],0.005)
chk('reconciliation: valid draws of a fine-tuned cycle',13.06,AC['n_finetuned'],0.005)
chk('reconciliation: the extra draws',4.37,AC['n_extra'],0.005)
chk('reconciliation: the whole gain',0.0115,AC['gain'],5e-5)
# the two routes to the same gain: the grid integral here against the exact
# order statistic of s42, agreeing to better than 1e-4, or 0.6% of the effect
chk('reconciliation: agreement with the s42 figure',0.0,AC['agreement_with_s42'],1e-4)
LD={round(r['shift_extra'],2):r for r in AC['ladder']}
for shift,gain,share in [(0.0,0.0115,100),(0.01,0.0085,74),(0.05,0.0020,18),
                         (0.10,0.0002,2),(0.20,0.0000,0)]:
    chk('reconciliation: extra draws %.2f worse, gain'%shift,gain,LD[shift]['gain'],5e-5)
    chk('reconciliation: extra draws %.2f worse, share (%%)'%shift,share,
        100*LD[shift]['share_of_full'],0.5)
RC=s48['reconciliation']
for i,(diff,delta,sig,budget) in enumerate([
        (0.0000,0.0115,0.23,1.50),(0.0010,0.0105,0.21,1.45),(-0.0276,0.0391,0.80,3.97)]):
    r=RC[i]
    chk('reconciliation %d: measured difference'%(i+1),diff,r['diff'],5e-5)
    chk('reconciliation %d: displacement'%(i+1),delta,r['delta'],5e-5)
    chk('reconciliation %d: in units of sigma_w'%(i+1),sig,r['delta_in_sigma_w'],0.005)
    chk('reconciliation %d: as a budget factor'%(i+1),budget,
        r['delta_as_budget_factor'],0.005)
chk('reconciliation: DeepSeek displacement interval, low',0.0045,RC[2]['delta_lo'],5e-5)
chk('reconciliation: DeepSeek displacement interval, high',0.0735,RC[2]['delta_hi'],5e-5)
chk('reconciliation: DeepSeek as a compression',0.71,RC[2]['c'],0.005)
chk('reconciliation: the range the loop selects over',0.0606,
    s48['headline']['selected_range'],5e-5)

# --- Section 5.3, the intervals scored out of sample (s49) ----------------
s49=_L('s49_interval_calibration.json')
LA=s49['loro_audit']
chk('calibration: leave-one-run-out folds',108,LA['folds'],0)
for key,cov,emp,lo,hi,width in [
        ('prediction_interval',102,0.944,0.884,0.974,1.505),
        ('confidence_interval',53,0.491,0.398,0.584,0.534),
        ('distribution_free',84,0.778,0.691,0.846,1.031)]:
    a=LA[key]
    chk('calibration: %s, folds covered'%key,cov,a['covered'],0)
    chk('calibration: %s, empirical coverage'%key,emp,a['empirical'],5e-4)
    chk('calibration: %s, interval low'%key,lo,a['ci'][0],5e-4)
    chk('calibration: %s, interval high'%key,hi,a['ci'][1],5e-4)
    chk('calibration: %s, mean width'%key,width,a['mean_width'],5e-4)
chk('calibration: nominal level of the distribution-free range',0.778,
    LA['distribution_free']['nominal'],5e-4)
chk('calibration: folds the exact level predicts',84,
    LA['distribution_free']['expected_covered'],0.5)
chk('calibration: the prediction interval is this many times wider',2.8,
    LA['width_ratio_pi_over_ci'],0.05)
chk('calibration: predictions in the register',6,s49['register_size'],0)
chk('calibration: predictions that landed',6,s49['register_landed'],0)

# --- Appendix G, the powered protocol (s50) -------------------------------
s50=_L('s50_prospective_power.json')
H50=s50['headline']
chk('prospective: runs for the yardstick',37,H50['runs_for_yardstick'],0)
chk('prospective: runs for the throughput prediction',100,
    H50['runs_for_throughput_prediction'],0)
chk('prospective: runs for the block step',4,H50['runs_for_step'],0)
E50={e['question']:e for e in s50['entries'] if e['kind']=='runs' and e['cycles']==25}
chk('prospective: candidates for the yardstick',23125,
    E50['the throughput yardstick, measured directly']['candidates'],0)
chk('prospective: candidates for the throughput prediction',62500,
    E50['the throughput prediction for the competence phase']['candidates'],0)
chk('prospective: candidates for the block step',2500,
    E50['the step between cycle blocks 1-3 and 4-6']['candidates'],0)
chk('prospective: candidates for the size prior if independent',118,
    H50['candidates_if_independent'],0)
chk('prospective: candidates for the size prior',688,H50['candidates_for_size_prior'],0)
chk('prospective: architecture design effect',5.85,H50['design_effect'],0.005)
SPE=[e for e in s50['entries'] if e['kind']=='candidates'][0]
chk('prospective: cycles for the size prior',28,SPE['cycles'],0)
chk('prospective: architectures for the endpoint',4690,H50['architectures_for_ceiling'],0)
chk('prospective: candidates for the endpoint',19720,H50['candidates_for_ceiling'],0)
chk('prospective: models to certify a proxy at 0.60',189,H50['models_for_proxy'],0)
PRX=[e for e in s50['entries'] if e['kind']=='models'][0]
chk('prospective: models if the pairs were independent',20,
    PRX['models_if_pairs_independent'],0)
TRN=[e for e in s50['entries'] if e['kind']=='floor'][0]
TW={r['runs']:r['width'] for r in TRN['sweep']}
for runs,width in [(6,40.6),(12,33.5),(25,30.8),(1000,28.7)]:
    chk('prospective: turn interval width at %d runs'%runs,width,TW[runs],0.05)
chk('prospective: the turn interval converges to',28.7,TRN['floor_width'],0.05)
chk('prospective: between-run spread of the turn',7.31,TRN['sd_between_runs'],0.005)
chk('prospective: factor the spread must fall by',2.9,TRN['sd_reduction'],0.05)

# --- Section 11, the ledger (s51) -------------------------------------------
LED=s51['ledger_run25']; T51=s51['terms']; OP=s51['operating_points']
chk('ledger: headroom at a cycle',0.0713,OP['cycle']['headroom'],5e-5)
chk('ledger: headroom at a 25-cycle run',0.0281,LED['headroom'],5e-5)
chk('ledger: T1 as a share of the headroom (%)',11.2,100*LED['learner_share_of_headroom'],0.05)
for i,(key,share) in enumerate([('corpus',4.6),('band67',21.3),('band657',29.1)]):
    chk('ledger: T3 %s as a share of the headroom (%%)'%key,share,
        100*T51['T3'][i]['share_of_headroom_run25'],0.05)
chk('ledger: T2 as a share of the headroom, low (%)',59,
    100*T51['T2']['share_of_headroom_run25_lo'],0.5)
chk('ledger: T2 as a share of the headroom, high (%)',114,
    100*T51['T2']['share_of_headroom_run25_hi'],0.5)
chk('ledger: T2 over T1, low',5.3,LED['T2_over_T1_bounded_lo'],0.05)
chk('ledger: T2 over T1, high',10.2,LED['T2_over_T1_bounded_hi'],0.05)
chk('ledger: T1 share of the two purchasable terms (%)',27.8,
    100*LED['learner_share_of_purchasable'],0.05)
chk('ledger: largest spread of a headroom share across budgets',0.005,
    max(0.005,T51['T1']['share_spread']),5e-4)
chk('ledger: T2 at a cycle, low',0.0146,T51['T2']['cycle_valid_lo'],5e-5)
chk('ledger: T2 at a cycle, high',0.0185,T51['T2']['cycle_valid_hi'],5e-5)
chk('ledger: T2 at a 50-cycle run, low',0.0177,T51['T2']['run50_lo'],5e-4)
chk('ledger: T2 at a 50-cycle run, high',0.0441,T51['T2']['run50_hi'],5e-4)
chk('ledger: T1 multiplier',1.50,T51['T1']['multiplier'],0.005)
chk('identity: P1 predicted mean change',0.0,s51['predictions']['P1_mean_unchanged']['predicted'],0)
chk('identity: P2 agreement of the two routes',0.0002,
    s51['predictions']['P2_two_routes_agree']['abs'],5e-5)
chk('identity: P3 slope ratio',0.89,s51['predictions']['P3_exchange_rate']['ratio'],0.005)

# --- Section 1 and Table ident: what the testbed has to admit ---------------
IC={c['id']:c for c in s52['conditions']}
chk('ident: conditions stated',5,s52['summary']['n_conditions'],0)
chk('ident: conditions met here',5,s52['summary']['n_met'],0)
chk('ident: rows of the identity covered',4,s52['summary']['n_rows_covered'],0)
chk('ident: I1 candidate scores',2418,IC['I1']['quantity'],0)
chk('ident: I2 candidates trained in full',19,IC['I2']['quantity'],0)
chk('ident: I3 corpus examples',554,IC['I3']['quantity'],0)
chk('ident: I4 distinct repeat keys',575,IC['I4']['quantity'],0)
chk('ident: rows left measurable without I2',3,s52['at_risk']['rows_measurable_without'],0)
chk('ident: the row at risk, share of headroom low (%)',59,
    100*s52['at_risk']['share_of_headroom_lo'],0.5)
chk('ident: the row at risk, share of headroom high (%)',114,
    100*s52['at_risk']['share_of_headroom_hi'],0.5)

# --- Section 4.1 and Table units: the sample size of a claim ---------------
UN={i['unit']:i for i in s53['inventory']}
chk('units: stated tests in the register',33,s53['headline']['n_tests'],0)
chk('units: kinds of independent unit',6,s53['headline']['n_unit_types'],0)
chk('units: stated tests taking the task as the unit',0,
    s53['headline']['n_tests_with_task_unit'],0)
chk('units: tests on the run',22,UN['run']['n_tests'],0)
chk('units: tests on the ordered pair',4,UN['ordered pair']['n_tests'],0)
chk('units: tests on the model',3,UN['model']['n_tests'],0)
chk('units: tests on the run cluster',2,UN['run cluster']['n_tests'],0)
chk('units: tests on the generator family',1,UN['generator family']['n_tests'],0)
chk('units: tests on the parameter count',1,UN['parameter count']['n_tests'],0)
chk('units: runs supplied',12,UN['run']['n_units'],0)
chk('units: runs, degrees of freedom',11,UN['run']['df'],0)
chk('units: ordered pairs supplied',169,UN['ordered pair']['n_units'],0)
chk('units: models supplied',19,UN['model']['n_units'],0)
chk('units: models, degrees of freedom',18,UN['model']['df'],0)
chk('units: run clusters supplied',3,UN['run cluster']['n_units'],0)
chk('units: generator families supplied',3,UN['generator family']['n_units'],0)
chk('units: generator families, degrees of freedom',2,UN['generator family']['df'],0)
chk('units: parameter counts supplied',575,UN['parameter count']['n_units'],0)
chk('units: parameter counts, degrees of freedom',574,UN['parameter count']['df'],0)
chk('units: tasks in the design',1,s53['not_a_unit']['tasks_in_design'],0)
chk('units: between-task degrees of freedom at one testbed',0,
    s53['not_a_unit']['df_between_tasks'],0)
chk('units: between-task degrees of freedom at two testbeds',1,
    s53['not_a_unit']['df_with_a_second_task'],0)
LAD={a['axis']:a['n'] for a in s53['ladder']}
chk('ladder: generator families',3,LAD['generator families'],0)
chk('ladder: seeding arms',2,LAD['seeding arms'],0)
chk('ladder: runs at 25 cycles',12,LAD['runs at 25 cycles'],0)
chk('ladder: runs extended to 50 cycles',6,LAD['runs extended to 50 cycles'],0)
chk('ladder: held-out runs for the turn',6,LAD['held-out runs (turn, out of sample)'],0)
chk('ladder: candidates scored',2418,LAD['candidates scored'],0)
chk('ladder: distinct repeat keys',575,LAD['distinct repeat keys in the pool'],0)
chk('ladder: candidates trained in full',19,LAD['candidates trained in full'],0)
chk('ladder: seeds per replicated model',3,LAD['seeds per replicated model'],0)
chk('ladder: leave-one-run-out folds',108,LAD['leave-one-run-out folds'],0)
chk('ladder: corpus models behind the generator',277,LAD['corpus models behind the generator'],0)
chk('ladder: registered side studies',8,LAD['registered side studies'],0)


# ---------------------------------------------------------------- Table 3 and Section 13:
# what is new, the results that carry it, and the take-aways.  Every number the
# novelty table and the Conclusion state is checked here against s54, which
# collates them from the reports of the instruments rather than restating them.
H=s54['headline']
PRD={p['id']:p for p in s54['predictions']}
NOV={n['id']:n for n in s54['novelties']}
chk('novelty: entries in the table',5,H['novelties'],0)
chk('novelty: predictions the identity makes',5,H['predictions'],0)
chk('novelty: predictions that hold',5,H['predictions_hold'],0)
chk('novelty: worst prediction discrepancy, on its own scale',0.503,
    H['worst_prediction_discrepancy'],5e-4)
chk('novelty: P1 discrepancy (half its own interval)',0.503,PRD['P1']['discrepancy'],5e-4)
chk('novelty: P2 discrepancy, share of the effect',0.030,PRD['P2']['discrepancy'],5e-4)
chk('novelty: P3 discrepancy, share of the measured rate',0.109,PRD['P3']['discrepancy'],5e-4)
chk('novelty: P3 discrepancy of the logarithmic fit',0.513,PRD['P3']['alternative'],5e-4)
chk('novelty: P4 discrepancy, share of the smallest share',0.111,PRD['P4']['discrepancy'],5e-4)
chk('novelty: P5 discrepancy, unbounded share of fits',0.001,PRD['P5']['discrepancy'],5e-4)
chk('novelty: N1 factor, tail model against the log fit',16.49,NOV['N1']['factor'],0.005)
chk('novelty: N2 factor, mean price deflation',3.80,NOV['N2']['factor'],0.005)
chk('novelty: N2 factor, smallest lever',3.54,s54['price_deflation']['min'],0.005)
chk('novelty: N2 factor, largest lever',4.10,s54['price_deflation']['max'],0.005)
chk('novelty: N3 factor, the row a convenient testbed loses',0.59,NOV['N3']['factor'],0.005)
chk('novelty: N4 factor, the score against the learner',5.30,NOV['N4']['factor'],0.005)
chk('novelty: N5 factor, prediction against confidence interval',1.92,NOV['N5']['factor'],0.005)

# the Conclusion, number by number
chk('conclusion: two-route agreement, absolute',0.0002,H['two_route_abs'],5e-5)
chk('conclusion: two-route agreement, share of the effect',0.030,H['two_route_rel'],5e-4)
chk('conclusion: exchange-rate ratio predicted to measured',0.891,H['exchange_rate_ratio'],5e-4)
chk('conclusion: tail model closer than the log fit (times)',16.49,H['tail_improvement'],0.005)
chk('conclusion: architecture-resampled fits bounded',0.999,H['bounded_share'],5e-4)
chk('conclusion: budget of the operating point',625,H['budget'],0)
chk('conclusion: headroom at the operating point',0.0281,H['headroom'],5e-5)
chk('conclusion: fitted endpoint of the pool',0.7233,H['endpoint'],5e-5)
chk('conclusion: share of the total spent at a 50-cycle run',0.678,H['spent_share_run50'],5e-4)
chk('conclusion: the fine-tuning at 625 candidates',0.0031,H['T1'],5e-5)
chk('conclusion: the free corpus lever at 625 candidates',0.0013,H['T3_free'],5e-5)
chk('conclusion: the tightest size band at 625 candidates',0.0082,H['T3_best'],5e-5)
chk("conclusion: the score's resolution, low",0.0167,H['T2_lo'],5e-5)
chk("conclusion: the score's resolution, high",0.0320,H['T2_hi'],5e-5)
chk('conclusion: resolution over fine-tuning, low',5.30,H['T2_over_T1_lo'],0.005)
chk('conclusion: resolution over fine-tuning, high',10.17,H['T2_over_T1_hi'],0.005)
chk('conclusion: resolution over the headroom, low',0.595,H['T2_over_headroom_lo'],5e-4)
chk('conclusion: resolution over the headroom, high',1.141,H['T2_over_headroom_hi'],5e-4)
chk("conclusion: the learner's share of the headroom (%)",11.2,100*H['learner_share_of_headroom'],0.05)
chk("conclusion: the learner's share of what sampling buys (%)",27.8,
    100*H['learner_share_of_purchasable'],0.05)
chk('conclusion: the size band over the fine-tuning (times)',2.60,H['T3_over_T1'],0.005)
chk('conclusion: spread of the shares over a 200-fold budget',0.005,H['share_spread'],5e-4)
chk('conclusion: valid share, fine-tuned (%)',52.2,100*H['valid_ft'],0.05)
chk('conclusion: valid share, frozen (%)',34.7,100*H['valid_fz'],0.05)
chk('conclusion: pooled per-candidate accuracy trend',-0.138,H['mean_trend'],5e-4)
chk('conclusion: earliest held-out minimum',18,H['turn_lo'],0)
chk('conclusion: latest held-out minimum',35,H['turn_hi'],0)
chk('conclusion: runs that turn',12,H['turn_runs'],0)
chk('conclusion: sign test over the runs that turn',4.9e-4,H['turn_sign_p'],5e-6)
chk('conclusion: H/P at the minimum, low',1.82,H['hp_lo'],0.005)
chk('conclusion: H/P at the minimum, high',2.06,H['hp_hi'],0.005)
chk('conclusion: distribution-free stopping threshold',1.986,H['conformal_threshold'],5e-4)
chk('conclusion: risk of stopping a further run early',1/7,H['risk_bound'],5e-4)
chk('conclusion: best accuracy forgone by the rule',0.0055,H['forgone'],5e-5)
chk('conclusion: folds the intervals are scored on',108,H['folds'],0)
chk('conclusion: folds the prediction interval covers',102,H['pi_covered'],0)
chk('conclusion: folds the confidence interval covers',53,H['ci_covered'],0)
chk('conclusion: single run reporting an improvement (%)',38.9,100*H['single_run_rate'],0.05)
chk('conclusion: worth lost by the strongest pair (%)',8.4,100*H['pair_loss'],0.05)
chk('conclusion: breakeven share for a deeper score (%)',46.1,100*H['lam_star_run'],0.05)
chk('conclusion: the corpus lever as a sampling multiplier',1.174,H['corpus_factor'],5e-4)
chk('conclusion: conditions for four rows',5,H['conditions'],0)
chk('conclusion: conditions met here',5,H['conditions_met'],0)
chk('conclusion: rows a testbed without the criterion returns',3,H['rows_without_i2'],0)
chk('conclusion: stated tests',33,H['stated_tests'],0)
chk('conclusion: stated tests taking the task as the unit',0,H['tests_with_task_unit'],0)
chk('conclusion: pre-registered tests',14,H['confirmatory'],0)
chk('conclusion: exploratory tests',19,H['exploratory'],0)
chk('conclusion: runs the yardstick would need',37,H['runs_for_yardstick'],0)
chk('conclusion: candidates the ceiling would need',19720,H['candidates_for_ceiling'],0)


# ---------------------------------------------------------------------------
# The front matter.  Every quantity the title, the abstract and the
# contribution list state is registered by s55 against the report that carries
# it, so the front matter is checked the way an analysis section is and a number
# cannot drift here while staying correct in the section that establishes it.
# The title asks where the gains come from and states two counts and no
# superlative: four terms, and twenty-eight instruments behind one ledger filled
# in.
T=s55['title']
chk('title: terms the identity admits',4,T['terms'],0)
chk('title: instruments supplied',28,T['instruments'],0)
chk('title: rows of the ledger filled in',4,T['rows_filled'],0)
chk('title: superlatives asserted',0,T['asserts_an_ordering'],0)

# The ordering of the terms is a result rather than a title claim, stated in the
# abstract's Conclusions and in Section 15.1, and checked as an ordering: the
# learner smallest at every operating point, the resolution largest at the three
# the ledger quotes, and larger than the whole headroom at both run budgets.
O=s55['order']
chk('ordering: priced terms placed on one axis',3,O['terms_priced'],0)
chk('ordering: the learner is the smallest at every operating point',1,
    O['learner_smallest_everywhere'],0)
chk("ordering: the resolution is the largest at the ledger's operating points",1,
    O['resolution_largest_at_headline_points'],0)
chk('ordering: operating points at which the resolution is the largest',3,
    O['n_points_resolution_largest'],0)
chk('ordering: the resolution reaches the headroom at the top of its range',1,
    1 if O['T2_hi_run25'] > O['headroom_run25'] else 0,0)
chk('ordering: the learner at a 25-cycle run',0.0031,O['T1_run25'],5e-5)
chk("ordering: the proposal's best lever at a 25-cycle run",0.0082,O['T3_best_run25'],5e-5)
chk("ordering: the resolution at a 25-cycle run, low",0.0167,O['T2_lo_run25'],5e-5)
chk('ordering: the learner at a cycle',0.0080,O['T1_cycle'],5e-5)
chk("ordering: the proposal's best lever at a cycle",0.0206,O['T3_best_cycle'],5e-5)
chk('ordering: the resolution at a cycle, per candidate generated',0.0224,
    O['T2_lo_cycle_generated'],5e-5)
chk('ordering: the resolution at a cycle, per valid candidate, high',0.0185,
    O['T2_hi_cycle_valid'],5e-5)
chk('ordering: spread of the shares over a 200-fold budget',0.005,O['share_spread'],5e-4)

A=s55['front_matter']
NOV55={n['id']:n for n in s55['novelty_statements']}
chk('front matter: claims in the register',81,s55['summary']['n_claims'],0)
chk('front matter: claims written in the abstract',65,s55['summary']['n_in_abstract'],0)
chk('front matter: claims written in the contribution list',16,
    s55['summary']['n_in_contributions'],0)
chk('abstract: score difference below which agreement is chance',0.01,A['tie_band_hi'],1e-6)
chk('abstract: inputs an order statistic has',4,A['terms'],0)
chk('abstract: predictions the identity makes',5,A['predictions'],0)
chk('abstract: predictions that hold',5,A['predictions_hold'],0)
chk('abstract: N1 budget model against the log fit',16,A['tail_improvement'],0.5)
chk('abstract: N2 mean price deflation',3.8,A['deflation_mean'],0.005)
chk('abstract: N3 row a convenient testbed loses',0.6,A['at_risk_share'],0.05)
chk('abstract: observability conditions',5,A['conditions'],0)
chk('abstract: rows such a testbed still returns',3,A['rows_without_i2'],0)
chk('abstract: standalone instruments',28,A['instruments'],0)
chk('abstract: code generators',3,A['generators'],0)
chk('abstract: seeding arms',2,A['arms'],0)
chk('abstract: runs at 25 cycles',12,A['runs25'],0)
chk('abstract: runs extended to 50 cycles',6,A['runs50'],0)
chk('abstract: candidates scored',2418,A['candidates'],0)
chk('abstract: candidates trained in full',19,A['full_trainings'],0)
chk('abstract: stated tests taking the task as the unit',0,A['tests_with_task_unit'],0)
chk('abstract: two-route agreement',0.0002,A['two_route_abs'],5e-5)
chk('abstract: exchange rate predicted to within',0.11,A['exchange_rate_error'],0.005)
chk('abstract: budget of the operating point',625,A['budget'],0)
chk('abstract: headroom at the operating point',0.0281,A['headroom'],5e-5)
chk('abstract: fitted endpoint of the pool',0.7233,A['endpoint'],5e-5)
chk('abstract: the fine-tuning',0.0031,A['T1'],5e-5)
chk("abstract: the fine-tuning's share of the headroom (%)",11.2,
    100*A['learner_share_of_headroom'],0.05)
chk('abstract: the free corpus lever',0.0013,A['T3_free'],5e-5)
chk('abstract: the tightest size band',0.0082,A['T3_best'],5e-5)
chk("abstract: the score's resolution, low",0.017,A['T2_lo'],5e-4)
chk("abstract: the score's resolution, high",0.032,A['T2_hi'],5e-4)
chk('abstract: resolution over the fine-tuning, low',5,A['T2_over_T1_lo'],0.5)
chk('abstract: resolution over the fine-tuning, high',10,A['T2_over_T1_hi'],0.5)
chk('abstract: resolution over the headroom, low',0.6,A['at_risk_share'],0.05)
chk('abstract: resolution over the headroom, high',1.1,A['at_risk_share_hi'],0.05)
chk('abstract: valid share, frozen control (%)',34.7,100*A['valid_fz'],0.05)
chk('abstract: valid share, fine-tuned (%)',52.2,100*A['valid_ft'],0.05)
chk('abstract: pooled per-candidate accuracy trend',-0.138,A['mean_trend'],5e-4)
chk('abstract: agreement below d = 0.01 (%)',51.1,100*A['tie_band_agreement'],0.05)
chk('abstract: the whole selected range',0.0606,A['selected_span'],5e-5)
chk('abstract: what the score reads, size correlation',0.484,A['size_rho'],5e-4)
chk('abstract: earliest held-out minimum',18,A['turn_lo'],0)
chk('abstract: latest held-out minimum',35,A['turn_hi'],0)
chk('abstract: runs that turn',12,A['turn_runs'],0)
chk('abstract: sign test over the runs that turn',4.9e-4,A['turn_sign_p'],5e-6)
chk('abstract: ratio at the minimum, low',1.82,A['hp_lo'],0.005)
chk('abstract: ratio at the minimum, high',2.06,A['hp_hi'],0.005)
chk('abstract: cycles late the transferred threshold fires',2,A['loro_offset_max'],0)
chk('abstract: best accuracy forgone by the rule',0.0055,A['forgone'],5e-5)
chk("abstract: evaluation budget returned, low (%)",30,100*A['share_saved_lo'],0.05)
chk("abstract: evaluation budget returned, high (%)",64,100*A['share_saved_hi'],0.05)
chk('abstract: risk of stopping a further run early',1/7,A['risk_bound'],5e-4)
chk('abstract: leave-one-run-out folds',108,A['folds'],0)
chk('abstract: folds the prediction interval covers',102,A['pi_covered'],0)
chk('abstract: folds the confidence interval covers',53,A['ci_covered'],0)
chk('abstract: single run reporting an improvement (%)',39,100*A['single_run_rate'],0.2)
chk('abstract: share of the total spent by a 50-cycle run',0.678,A['spent_share_run50'],5e-4)
chk('abstract: the size band over the fine-tuning (times)',2.6,A['T3_over_T1'],0.005)
chk('abstract: worth lost by the strongest pair (%)',8,100*A['pair_loss'],0.5)
chk('abstract: a deeper score never pays at a cycle budget',1,
    1 if A['deeper_score_never_pays_per_cycle'] else 0,0)
chk('abstract: N1 factor agrees with the novelty table',NOV55['N1']['factor'],
    A['tail_improvement'],5e-4)
chk('abstract: N2 factor agrees with the novelty table',NOV55['N2']['factor'],
    A['deflation_mean'],5e-4)
chk('abstract: N3 factor agrees with the novelty table',NOV55['N3']['factor'],
    A['at_risk_share'],5e-4)
chk('abstract: N4 factor agrees with the novelty table',NOV55['N4']['factor'],
    A['T2_over_T1_lo'],5e-4)
chk('abstract: N5 factor agrees with the novelty table',1.92,NOV55['N5']['factor'],0.005)

# ---------------------------------------------------------------------------
# The front matter read back out of main.tex.  s55 registers what the article
# claims; s56 reads the title and the abstract from the source and checks that
# every quantity they state is in that register, so a number cannot be added to
# the abstract without an entry, and the article cannot be retitled while the
# register still describes the old title.
F=s56['headline']
chk('text: the title in main.tex matches the register',1,F['title_matches_register'],0)
chk('text: structured parts of the abstract present',5,F['structured_parts_present'],0)
chk('text: quantities in the abstract with no entry in the register',0,
    F['n_unmatched_quantities'],0)
chk('text: registered claims the abstract states',65,F['n_registered_claims_in_abstract'],0)
chk('text: words in the title',12,F['title_words'],0)

# ---------------------------------------------------------------------------
# s57: what the irreproducible contamination screening can and cannot change.
# Section 7.1 and the Threats table state these, and the Data and Code
# Availability section states the rank agreement.
B=s57['bracket']
chk('s57: held-out examples screened',110,s57['n_heldout'],0)
chk('s57: readings of the screening tried',5,s57['n_readings'],0)
chk('s57: fewest examples any reading keeps',30,B['kept_range_over_readings'][0],0)
chk('s57: most examples any reading keeps',110,B['kept_range_over_readings'][1],0)
chk('s57: examples the shipped cut keeps',48,B['kept_shipped'],0)
chk('s57: the shipped cut lies inside that range',1,
    1 if B['shipped_cut_inside_range'] else 0,0)
chk('s57: readings stricter than the shipped cut',2,len(B['stricter_readings']),0)
chk('s57: readings looser than the shipped cut',3,len(B['looser_readings']),0)
chk('s57: lowest rank agreement with the shipped values',0.68,s57['spearman_range'][0],0.005)
chk('s57: highest rank agreement with the shipped values',0.86,s57['spearman_range'][1],0.005)
chk('s57: unscreened rise, pairs positive',11,B['no_screening']['positive'],0)
chk('s57: unscreened rise, pairs',12,B['no_screening']['n'],0)
chk('s57: unscreened rise (%)',24.1,B['no_screening']['mean'],0.05)
chk('s57: unscreened rise, sign p',0.0063,B['no_screening']['sign_p'],5e-5)
chk('s57: screened rise (%)',33.8,B['shipped_screening']['mean'],0.05)
chk('s57: screened rise, pairs positive',12,B['shipped_screening']['positive'],0)
chk('s57: paired difference, pairs positive',11,B['paired_difference']['positive'],0)
chk('s57: both ends of the screening axis are rises',1,
    1 if B['both_ends_positive'] else 0,0)

# ---------------------------------------------------------------------------
# s58: the confirmatory family split by the outcome each test predicted.
# Section 4.1 states these; the Holm figure over all 14 is s44's and is
# reported beside them rather than replaced.
D=s58
chk('s58: pre-registered tests',14,D['n_confirmatory'],0)
chk('s58: of them, predicting an effect',7,D['superiority']['n'],0)
chk('s58: of them, predicting none',7,D['equivalence_family']['n'],0)
chk('s58: null predictions that held',7,D['equivalence_family']['held'],0)
chk('s58: null predictions with an equivalence bound',3,
    D['equivalence_family']['n_with_equivalence_bound'],0)
chk('s58: superiority tests rejecting at the raw level',5,
    D['superiority']['reject_raw'],0)
chk('s58: superiority tests surviving Holm inside the family',3,
    D['superiority']['reject_holm_within_family'],0)
chk('s58: superiority tests surviving Holm over all 14',2,
    D['superiority']['reject_holm_over_all_14'],0)
chk('s58: tests the correct family recovers',1,D['gain_from_the_correct_family'],0)
chk('s58: Holm p, cycle index reaches the held-out loss',0.0017,
    D['superiority']['tests'][0]['p_holm_superiority'],5e-5)
chk('s58: Holm p, the valid share rises to its maximum',0.032,
    D['superiority']['tests'][2]['p_holm_superiority'],5e-4)
chk('s58: s44 confirmatory count unchanged',14,D['as_s44_reports_it']['n_confirmatory'],0)
chk('s58: s44 Holm count unchanged',2,D['as_s44_reports_it']['reject_holm'],0)


# --------------------------------------------------------------------------- #
# s62-s68: the architecture count behind Term 4, the effective budget, the     #
# turn's covariate, the ledger's intervals, the band out of sample and the     #
# alignment of the two pools.  Every number these add to the article is        #
# checked here the same way as the rest.                                       #
# --------------------------------------------------------------------------- #
H62=s62['headline']; P62=s62['pool']; O62=s62['endpoint_out_of_sample']
chk('s62: candidates in the pool',2418,P62['n'],0)
chk('s62: distinct parameter counts',575,P62['distinct'],0)
chk('s62: candidates that are the only one of their count',340,P62['f1'],0)
chk('s62: counts holding exactly two candidates',77,P62['f2'],0)
chk('s62: Good-Turing coverage',0.8594,s62['coverage']['good_turing'],5e-4)
chk('s62: architectures the generator reaches',1314,s62['richness']['chao1'],1.0)
chk('s62: lower end of that interval',1115,s62['richness']['chao1_lo'],1.0)
chk('s62: upper end of that interval',1585,s62['richness']['chao1_hi'],1.0)
chk('s62: abundance-based coverage estimator',1342,s62['richness']['ace'],1.0)
chk('s62: share of the reachable set already drawn',0.438,s62['richness']['observed_share'],5e-4)
chk('s62: counted ceiling, generous reading',0.7095,H62['reachable_ceiling_generous'],5e-5)
chk('s62: counted ceiling, lower end',0.7088,H62['reachable_ceiling_generous_lo'],5e-4)
chk('s62: counted ceiling, upper end',0.7101,H62['reachable_ceiling_generous_hi'],5e-4)
chk('s62: counted ceiling, strict reading',0.6781,H62['reachable_ceiling_strict'],5e-5)
chk('s62: what sampling has left at a 25-cycle run',0.0143,
    H62['headroom_to_reachable_at_run25'],5e-5)
chk('s62: the fitted endpoint leaves',0.0281,H62['gpd_headroom_at_run25'],5e-5)
chk('s62: the fitted headroom against the counted one',2.0,H62['tighter_by'],0.05)
chk('s62: the fitted endpoint lies above the whole counted span',1,
    1 if H62['gpd_above_whole_span'] else 0,0)
chk("s62: the score's resolution against the counted headroom, low",1.2,
    H62['resolution_over_counted_headroom_lo'],0.05)
chk("s62: the score's resolution against the counted headroom, high",2.2,
    H62['resolution_over_counted_headroom_hi'],0.05)
chk("s62: the score's resolution against the fitted headroom, low",0.6,
    H62['resolution_over_fitted_headroom_lo'],0.05)
chk("s62: the score's resolution against the fitted headroom, high",1.1,
    H62['resolution_over_fitted_headroom_hi'],0.05)
chk('s62: candidates at which the architectures run out',24180,
    H62['saturation_candidates'],0)
chk('s62: share of the reachable set they reach',0.991,H62['saturation_share'],5e-4)
chk('s62: that budget as a multiple of a 50-cycle run',19,
    H62['saturation_multiple_of_run50'],0.4)
chk('s62: splits in which a held-out architecture passes the endpoint',0.425,
    O62['rate'],5e-3)
chk('s62: lower end of that share',0.403,O62['rate_lo'],5e-3)
chk('s62: upper end of that share',0.447,O62['rate_hi'],5e-3)
chk('s62: endpoint refitted without the best architecture',0.6910,
    O62['without_best_architecture'],5e-4)
chk('s62: it does not bound the pool maximum',0,
    1 if O62['bounds_pool_maximum'] else 0,0)
chk('s62: pool maximum',0.7110,O62['pool_maximum'],5e-5)
chk('s62: counted ceiling without the best architecture',0.6964,
    O62['counted_without_best_architecture'],5e-4)
# How far each route travels when the single best architecture is deleted, and
# the fact that the counted ceiling is an expected best rather than a supremum
# and so sits below the pool's own maximum.  Both are stated in Section 10.1.
_mv_fit = s39['pool']['endpoint_moment'] - O62['without_best_architecture']
_mv_cnt = (s62['headline']['reachable_ceiling_generous']
           - O62['counted_without_best_architecture'])
chk('s62: the fit moves this far without the best architecture',0.0323,_mv_fit,5e-4)
chk('s62: the counted route moves this far',0.0131,_mv_cnt,5e-4)
chk('s62: the counted route travels this share of the distance',0.41,
    _mv_cnt/_mv_fit,0.01)
chk('s62: the counted ceiling sits below the pool maximum by',0.0015,
    O62['pool_maximum'] - s62['headline']['reachable_ceiling_generous'],5e-5)
_bl=s62['band_ladder']['rows']
chk('s62: band endpoint 1e5-1e5.5',0.6230,_bl[0]['endpoint'],5e-4)
chk('s62: band endpoint 1e5.5-1e6',0.6651,_bl[1]['endpoint'],5e-4)
chk('s62: band endpoint 1e6-1e6.5',0.6956,_bl[2]['endpoint'],5e-4)
chk('s62: band endpoint 1e6.5-1e7',0.7364,_bl[3]['endpoint'],5e-4)
chk('s62: the ladder is monotone at the point estimates',1,
    1 if all(_bl[i+1]['endpoint']>_bl[i]['endpoint'] for i in range(3)) else 0,0)
chk('s62: share of resamples preserving the whole ladder',0.44,
    s62['band_ladder']['monotone_share'],0.03)
chk('s62: adjacent pair 1 correctly ordered',0.82,_bl[0]['p_next_above'],0.03)
chk('s62: adjacent pair 2 correctly ordered',0.82,_bl[1]['p_next_above'],0.03)
chk('s62: adjacent pair 3 correctly ordered',0.68,_bl[2]['p_next_above'],0.03)

H63=s63['headline']
_b63={r['nominal']:r for r in s63['budgets']}
chk('s63: distinct architectures a cycle reaches',21.5,_b63[25]['effective'],0.1)
chk('s63: distinct architectures a 25-cycle run reaches',251.2,_b63[625]['effective'],0.3)
chk('s63: distinct architectures a 50-cycle run reaches',387.2,_b63[1250]['effective'],0.3)
chk('s63: share of a cycle budget that is new architectures',0.86,_b63[25]['ratio'],0.01)
chk('s63: share of a 25-cycle run budget',0.40,_b63[625]['ratio'],0.01)
chk('s63: share of a 50-cycle run budget',0.31,_b63[1250]['ratio'],0.01)
chk('s63: the de-duplication lever at a 25-cycle run',0.0093,H63['dedup_gain'],5e-5)
chk('s63: its effective-budget multiplier',2.49,H63['dedup_multiplier'],0.01)
chk('s63: it against the fine-tuning',3.0,H63['dedup_over_finetuning'],0.05)
chk('s63: it against the strongest proposal lever',1.1,
    H63['dedup_over_best_proposal_lever'],0.05)
chk('s63: it as a share of the fitted headroom',0.331,
    H63['dedup_share_of_gpd_headroom'],5e-3)
chk('s63: with replacement instead, the architectures a run reaches',231.5,
    _b63[625]['effective_with_replacement'],0.5)
chk('s63: lowest share a row keeps at a 25-cycle run',0.866,H63['retained_min'],5e-3)
chk('s63: highest share a row keeps at a 25-cycle run',0.923,H63['retained_max'],5e-3)
chk('s63: the ordering of the rows is unchanged',1,
    1 if H63['ordering_unchanged'] else 0,0)
chk("s63: lowest share a row keeps at a cycle's budget",0.889,
    s63['repriced']['25']['retained_min'],5e-3)
chk("s63: highest share a row keeps at a cycle's budget",0.914,
    s63['repriced']['25']['retained_max'],5e-3)
_p4=s63['p4_on_corrected_curve']['share_spans']
chk('s63: narrowest P4 share span on the corrected curve',0.015,
    min(v['span'] for v in _p4.values()),5e-3)
chk('s63: widest P4 share span on the corrected curve',0.097,
    max(v['span'] for v in _p4.values()),5e-3)

H64=s64['headline']; V64=s64['original']['variance_components']
chk('s64: share of the turn spread the generator takes',0.9888,H64['eta2_generator'],5e-4)
chk('s64: F of that grouping',132.2,V64['F'],0.5)
chk('s64: p of that F',0.0012,V64['p'],5e-4)
chk('s64: within-generator SD of the turn',1.00,H64['sd_within'],0.01)
chk('s64: marginal SD of the turn',7.31,H64['sd_marginal'],0.01)
chk('s64: reduction in SD from conditioning',7.31,H64['reduction'],0.05)
chk('s64: reduction Appendix C says is needed',2.9,H64['required_reduction'],0)
chk('s64: exact permutation p over the design',0.0667,H64['permutation_p'],5e-4)
chk("s64: the design's permutation floor",0.0667,H64['permutation_floor'],5e-4)
chk('s64: the grouping attains that floor',1,1 if H64['at_permutation_floor'] else 0,0)
chk('s64: marginal prediction interval width',40.6,H64['pi_marginal'],0.1)
chk('s64: within-generator prediction interval width',7.8,H64['pi_within'],0.1)
chk('s64: it meets the ten-cycle target',1,
    1 if s64['original']['prediction_interval']['meets_target'] else 0,0)
chk('s64: share of the spread the arm takes in the monitored pipeline',0.5958,
    H64['eta2_arm_monitored'],5e-4)
chk('s64: its exact permutation p',0.200,s64['monitored']['permutation']['p'],5e-3)
chk('s64: its permutation floor',0.100,s64['monitored']['permutation']['floor_p'],5e-3)
chk('s64: the early log-slope orders the three generators',1.0,
    s64['prospective']['generator_level']['rho'],1e-9)
chk('s64: its exact p over the six orderings',0.1667,
    s64['prospective']['generator_level']['p'],5e-4)
chk('s64: the same correlation at the run level',0.829,
    s64['prospective']['run_level_rho'],5e-3)

H65=s65['headline']
chk('s65: expected best at 625, point',0.6971,s65['intervals']['e_max']['625']['point'],5e-5)
chk('s65: expected best at 625, lower',0.6742,s65['intervals']['e_max']['625']['lo'],2e-3)
chk('s65: expected best at 625, upper',0.7051,s65['intervals']['e_max']['625']['hi'],2e-3)
chk('s65: exchange rate, point',0.0188,H65['slope']['point'],5e-5)
chk('s65: exchange rate, lower',0.0146,H65['slope']['lo'],1e-3)
chk('s65: exchange rate, upper',0.0215,H65['slope']['hi'],1e-3)
chk('s65: the predicted exchange rate falls inside it',1,
    1 if H65['slope']['lo']<=0.0167<=H65['slope']['hi'] else 0,0)
chk('s65: the log fit falls outside it',1,
    1 if not (H65['slope']['lo']<=0.0284<=H65['slope']['hi']) else 0,0)
chk('s65: every sampling price excludes zero',1,
    1 if H65['all_prices_exclude_zero'] else 0,0)
chk('s65: resamples preserving the ordering of the four rows',1.0,H65['ordering_share'],1e-9)
chk('s65: resample draws',1000,s65['boot'],0)

_h66=s66['headline']['rows']
_b67=next(r for r in _h66 if r['band']=='1e6-1e7')
_b657=next(r for r in _h66 if r['band']=='1e6.5-1e7')
chk('s66: band 1e6-1e7 in sample',2.295,_b67['in_sample_multiplier'],5e-3)
chk('s66: band 1e6-1e7 out of sample',2.24,_b67['out_of_sample_median'],0.03)
chk('s66: band 1e6-1e7 out of sample, lower',1.67,_b67['out_of_sample_lo'],0.05)
chk('s66: band 1e6-1e7 out of sample, upper',3.06,_b67['out_of_sample_hi'],0.08)
chk('s66: band 1e6.5-1e7 in sample',3.255,_b657['in_sample_multiplier'],5e-3)
chk('s66: band 1e6.5-1e7 out of sample',2.91,_b657['out_of_sample_median'],0.05)
chk('s66: band 1e6.5-1e7 out of sample, lower',1.46,_b657['out_of_sample_lo'],0.08)
chk('s66: band 1e6.5-1e7 out of sample, upper',5.07,_b657['out_of_sample_hi'],0.20)
chk('s66: optimism of the first band',0.024,_b67['optimism_share'],0.01)
chk('s66: optimism of the second band',0.105,_b657['optimism_share'],0.02)
chk('s66: both out-of-sample intervals exclude one',1,
    1 if s66['headline']['all_intervals_exclude_one'] else 0,0)
_low=next(r for r in s66['bands'] if r['band']=='1e5.5-1e6' and r['quantile']==0.95)
chk("s66: the generator's modal band is above one in",0.002,_low['share_above_one'],5e-3)

H68=s68['headline']
chk('s68: generated candidates in the overlap',80,s68['overlap_counts']['generated'],0)
chk('s68: corpus models in the overlap',3630,s68['overlap_counts']['corpus'],0)
chk('s68: common-slope pool offset',-0.0058,H68['offset'],5e-4)
chk('s68: its standard error',0.0099,H68['offset_se'],5e-4)
chk('s68: that offset contains zero',1,1 if H68['offset_contains_zero'] else 0,0)
chk('s68: matched strata below 1e7.5, pooled difference',0.0204,
    H68['lower_half_pooled'],5e-4)
chk('s68: it contains zero',1,1 if H68['lower_half_contains_zero'] else 0,0)
chk('s68: matched strata above 1e7.5, pooled difference',-0.0657,
    H68['upper_half_pooled'],5e-4)
chk('s68: its lower end',-0.1062,H68['upper_half_lo'],5e-3)
chk('s68: its upper end',-0.0321,H68['upper_half_hi'],5e-3)
chk('s68: peak of the size-merit curve',7.061,H68['peak_log10'],5e-3)
chk('s68: its lower end',6.66,H68['peak_lo'],0.05)
chk('s68: its upper end',7.75,H68['peak_hi'],0.05)
chk('s68: resamples in which the curve is concave',1.0,
    s68['size_merit_curve']['quadratic']['bounded_share'],1e-9)
chk('s68: size-accuracy rank correlation, generated pool',0.484,
    H68['rho_generated'],5e-4)
chk('s68: size-accuracy rank correlation, corpus pool',0.153,H68['rho_corpus'],5e-4)

F67=s67['fit']; T67=s67['triangulation']; R67=s67['resolution']
chk('s67: usable ordered pairs',168,s67['n_pairs'],0)
chk('s67: fitted ordering-noise scale',0.0507,F67['s'],5e-4)
chk('s67: its profile interval, lower',0.0351,F67['ci_lo'],5e-4)
chk('s67: its profile interval, upper',0.0883,F67['ci_hi'],5e-4)
chk('s67: it contains sigma_e',1,1 if s67['headline']['contains_sigma_e'] else 0,0)
chk('s67: it contains sigma_w',1,1 if s67['headline']['contains_sigma_w'] else 0,0)
chk('s67: the three routes span a factor of',1.27,T67['span_factor'],5e-3)
chk("s67: the pairs' design effect",9.0,F67['design_effect'],1e-9)
chk('s67: gap needed for 75% ordering agreement',0.034,R67['gap']['0.75'],5e-4)
chk('s67: gap needed for 90% ordering agreement',0.065,R67['gap']['0.9'],5e-4)
chk('s67: leave-one-model-out, lowest',0.0337,s67['leave_one_model_out']['lo'],5e-4)
chk('s67: leave-one-model-out, highest',0.0654,s67['leave_one_model_out']['hi'],5e-4)
chk('s67: every binned rate lies inside its Wilson interval',1,
    1 if all(b['rate_lo']<=b['predicted']<=b['rate_hi']
             for b in s67['binned_against_curve']) else 0,0)


# ---------------------------------------------------------------------------
# s69: the counting route on the second pool (Section 10.5, Table 11)
G69=s69['pools']['generated']; C69=s69['pools']['corpus']; H69=s69['headline']
chk('s69: corpus candidates',3630,C69['n'],0)
chk('s69: corpus distinct keys',2205,C69['distinct'],0)
chk('s69: corpus candidates per key',1.65,C69['candidates_per_key'],5e-3)
chk('s69: generated candidates per key',4.21,G69['candidates_per_key'],5e-3)
chk('s69: corpus Good-Turing coverage',0.5653,C69['coverage'],5e-5)
chk('s69: generated Good-Turing coverage',0.8594,G69['coverage'],5e-5)
chk('s69: corpus singletons',1578,C69['f1'],0)
chk('s69: corpus doubletons',337,C69['f2'],0)
chk('s69: corpus Chao1 richness',5886,C69['chao1'],1.0)
chk('s69: its lower end',5378,C69['chao1_lo'],1.0)
chk('s69: its upper end',6476,C69['chao1_hi'],1.0)
chk('s69: corpus ACE',6515,C69['ace'],1.0)
chk('s69: share of the corpus set drawn',0.375,C69['observed_share_of_reachable'],5e-4)
chk('s69: share of the generated set drawn',0.438,G69['observed_share_of_reachable'],5e-4)
chk('s69: corpus distinct keys at 625',537.9,
    next(r['effective'] for r in C69['effective_budget'] if r['nominal']==625),5e-2)
chk('s69: generated distinct keys at 625',251.2,
    next(r['effective'] for r in G69['effective_budget'] if r['nominal']==625),5e-2)
chk('s69: share of the corpus budget that is distinct at 625',0.861,
    next(r['ratio'] for r in C69['effective_budget'] if r['nominal']==625),5e-4)
chk('s69: what the repeats cost the corpus pool at 625',0.0006,H69['cor_dedup_625'],5e-5)
chk('s69: what they cost the generated pool at 625',0.0093,H69['gen_dedup_625'],5e-5)
chk('s69: the de-duplication lever is worth this much more',16.8,H69['dedup_factor'],5e-2)
chk('s69: the same factor at a cycle',36.1,
    next(r['cost_factor'] for r in s69['redundancy']['effective_budget'] if r['budget']==25),5e-2)
chk('s69: corpus pool maximum',0.6903,C69['pool_maximum'],5e-5)
chk('s69: corpus fitted endpoint',0.6930,C69['fitted_endpoint'],5e-5)
chk('s69: corpus counted ceiling',0.6902,C69['counted_ceiling_generous'],5e-5)
chk('s69: the gap between the two routes, corpus',0.0029,C69['fitted_minus_counted'],5e-5)
chk('s69: the gap between the two routes, generated',0.0120,G69['fitted_minus_counted'],5e-5)
chk('s69: generated fitted endpoint at the 15% tail',0.7215,G69['fitted_endpoint'],5e-5)
chk('s69: corpus tail resting on distinct keys',0.75,C69['tail_support']['distinct_share'],5e-3)
chk('s69: generated tail resting on distinct keys',0.39,G69['tail_support']['distinct_share'],5e-3)
chk('s69: corpus largest cluster in the tail',7,C69['tail_support']['largest_cluster'],0)
chk('s69: generated largest cluster in the tail',27,G69['tail_support']['largest_cluster'],0)
chk('s69: corpus endpoint passed out of sample',0.268,C69['endpoint_out_of_sample']['rate'],6e-4)
chk('s69: its lower end',0.249,C69['endpoint_out_of_sample']['rate_lo'],5e-4)
chk('s69: its upper end',0.287,C69['endpoint_out_of_sample']['rate_hi'],5e-4)
chk('s69: generated endpoint passed out of sample',0.425,G69['endpoint_out_of_sample']['rate'],5e-4)
chk('s69: corpus endpoint without its best architecture',0.6914,
    C69['without_best_architecture']['fitted_endpoint'],5e-5)
chk('s69: and it does bound the pool maximum',1,
    1 if C69['without_best_architecture']['fitted_bounds_maximum'] else 0,0)
chk('s69: generated endpoint without its best architecture',0.6910,
    G69['without_best_architecture']['fitted_endpoint'],5e-5)
chk('s69: and it does not bound the pool maximum',0,
    1 if G69['without_best_architecture']['fitted_bounds_maximum'] else 0,0)
chk('s69: the reachable set is this many times richer',4.5,
    s69['redundancy']['reachable']['factor'],5e-2)
chk('s69: the generator repeats itself this many times as often',2.55,
    s69['redundancy']['candidates_per_key']['factor'],5e-3)

# ---------------------------------------------------------------------------
# s70: the shortfall integral calibrated at its own pool (Sections 4.4, 11.1)
H70=s70['headline']
mix_e=next(b for b in s70['bootstrap'] if b['sigma_name']=='sigma_e' and b['route']=='mixture')
np_e=next(b for b in s70['bootstrap'] if b['sigma_name']=='sigma_e'
          and b['route']=='nonparametric')
chk('s70: the error over the shapes at sigma_e, lowest',-0.049,
    H70['shape_rel_error_at_sigma_e_lo'],5e-3)
chk('s70: the error over the shapes at sigma_e, highest',1.331,
    H70['shape_rel_error_at_sigma_e_hi'],5e-3)
chk('s70: the noise share accounts for this much of the variation',0.13,
    H70['shape_r2_against_noise_share'],5e-3)
chk('s70: the sign of the error changes over the sweep',1,
    1 if s70['shape_sweep']['signs_both'] else 0,0)
chk('s70: the mixture route at the pool shape',-0.261,mix_e['rel_bias'],5e-3)
chk('s70: the non-parametric route at the pool shape',0.465,np_e['rel_bias'],5e-3)
chk('s70: the mixture estimate',0.0320,mix_e['estimate'],5e-5)
chk('s70: the non-parametric estimate',0.0167,np_e['estimate'],5e-5)
chk('s70: the mixture corrected',0.0404,mix_e['corrected'],5e-5)
chk('s70: the non-parametric corrected',0.0089,np_e['corrected'],5e-5)
chk("s70: the mixture route's bootstrap SD",0.0112,mix_e['boot_sd'],5e-5)
chk("s70: the non-parametric route's bootstrap SD",0.0054,np_e['boot_sd'],5e-5)
chk('s70: the corrected span, lower end',0.0089,H70['T2_corrected_lo'],5e-5)
chk('s70: the corrected span, upper end',0.0404,H70['T2_corrected_hi'],5e-5)
chk('s70: replicates above the fine-tuning',0.988,H70['share_above_T1'],5e-3)
chk('s70: replicates above the largest proposal lever',0.925,H70['share_above_T3_best'],5e-3)
chk('s70: replicates above the counted total',0.888,H70['share_above_counted_headroom'],5e-3)
chk('s70: replicates above the fitted total',0.287,H70['share_above_fitted_headroom'],5e-3)

# ---------------------------------------------------------------------------
# s71: the ledger under its instruments' measured errors (Section 11.4)
H71=s71['headline']; U71=s71['readings_without_instrument_corrections']
chk('s71: draws',1000,s71['draws'],0)
chk('s71: the best-of-n converter corrected by',-0.0280,
    s71['instrument_corrections']['best_of_n_converter'],5e-5)
chk('s71: the endpoint estimator corrected by',-0.0043,
    s71['instrument_corrections']['endpoint_estimator'],5e-5)
chk('s71: the sampling rows keep their order',1.0,H71['sampling_order'],5e-4)
chk('s71: the learner is the smallest row',0.987,H71['learner_is_smallest'],5e-4)
chk('s71: the resolution exceeds the fine-tuning',0.987,H71['above_fine_tuning'],5e-4)
chk('s71: the resolution is the largest row',0.949,H71['resolution_is_largest'],5e-4)
chk('s71: the full ordering holds',0.949,H71['full_ordering'],5e-4)
chk('s71: the resolution exceeds the counted total',0.918,H71['above_counted_total'],5e-4)
chk('s71: the resolution exceeds the fitted total',0.507,H71['above_fitted_total'],5e-4)
chk('s71: the learner is smallest without the corrections',0.984,
    U71['learner_is_smallest'],5e-4)
chk('s71: the resolution is largest without them',0.956,U71['resolution_is_largest'],5e-4)
chk('s71: the full ordering without them',0.956,
    U71['full_ordering_T1_lt_T3_lt_T2'],5e-4)

# ---------------------------------------------------------------------------
# s72: the score's resolution inside the band (Section 9.2, Table S13)
H72=s72['headline']; P72=s72['pool']
band67=next(u for u in s72['priced_bands'] if u['label'].endswith('1e6-1e7'))
hd=lambda lo: next(r for r in s72['half_decades'] if abs(r['lo']-lo)<1e-9)
chk('s72: the pool within-key scale',0.0490,P72['sigma_within'],5e-5)
chk('s72: the scale rises with size',0.800,H72['rho_scale_with_size'],5e-3)
chk('s72: the lowest band scale',0.0343,H72['scale_lowest'],5e-5)
chk('s72: the highest band scale',0.0603,H72['scale_highest'],5e-5)
chk('s72: the scale at 1e4.5-1e5',0.0378,hd(4.5)['sigma_within'],5e-5)
chk('s72: the scale at 1e5.5-1e6',0.0474,hd(5.5)['sigma_within'],5e-5)
chk('s72: the scale at 1e6.5-1e7',0.0590,hd(6.5)['sigma_within'],5e-5)
chk("s72: the ledger's band scale",0.0599,band67['sigma_within'],5e-5)
chk('s72: as a ratio to the pool',1.22,band67['ratio_to_pool'],5e-3)
chk('s72: its lower end',1.04,band67['bootstrap']['lo'],5e-3)
chk('s72: its upper end',1.36,band67['bootstrap']['hi'],5e-3)
chk('s72: resamples in which it is above one',0.989,
    band67['bootstrap']['share_above_one'],5e-4)
chk('s72: unseparated pairs in the band',0.414,band67['pairs']['share_below_scale'],5e-4)
chk('s72: unseparated pairs in the pool',0.274,P72['pairs']['share_below_scale'],5e-4)
chk('s72: the gap for 0.75 in the band',0.0404,band67['gap_for']['0.75'],5e-5)
chk('s72: the gap for 0.75 in the pool',0.0330,P72['gap_for']['0.75'],5e-5)
chk('s72: unseparated pairs at 1e6-1e6.5',0.427,hd(6.0)['pairs']['share_below_scale'],5e-4)
chk('s72: unseparated pairs at 1e6.5-1e7',0.389,hd(6.5)['pairs']['share_below_scale'],5e-4)
chk('s72: unseparated pairs at 1e4.5-1e5',0.208,hd(4.5)['pairs']['share_below_scale'],5e-4)
chk('s72: unseparated pairs at 1e5-1e5.5',0.217,hd(5.0)['pairs']['share_below_scale'],5e-4)
chk('s72: unseparated pairs at 1e5.5-1e6',0.299,hd(5.5)['pairs']['share_below_scale'],5e-4)
chk('s72: the gap for 0.75 at 1e4.5-1e5',0.0255,hd(4.5)['gap_for']['0.75'],5e-5)
chk('s72: the gap for 0.75 at 1e5-1e5.5',0.0232,hd(5.0)['gap_for']['0.75'],5e-5)
chk('s72: the gap for 0.75 at 1e5.5-1e6',0.0320,hd(5.5)['gap_for']['0.75'],5e-5)
chk('s72: the gap for 0.75 at 1e6-1e6.5',0.0407,hd(6.0)['gap_for']['0.75'],5e-5)
chk('s72: the gap for 0.75 at 1e6.5-1e7',0.0398,hd(6.5)['gap_for']['0.75'],5e-5)
chk('s72: the scale at 1e5-1e5.5',0.0343,hd(5.0)['sigma_within'],5e-5)
chk('s72: the scale at 1e6-1e6.5',0.0603,hd(6.0)['sigma_within'],5e-5)
chk('s72: candidates in the band the ledger prices',927,band67['n'],0)
chk('s72: keys in it',294,band67['keys'],0)
band657=next(u for u in s72['priced_bands'] if u['label'].endswith('1e6.5-1e7'))
band556=next(u for u in s72['priced_bands'] if u['label'].startswith('the generator'))
chk('s72: the narrower band as a ratio to the pool',1.21,band657['ratio_to_pool'],5e-3)
chk('s72: its lower end',0.77,band657['bootstrap']['lo'],5e-3)
chk('s72: its upper end',1.46,band657['bootstrap']['hi'],5e-3)
chk('s72: the modal band as a ratio to the pool',0.97,band556['ratio_to_pool'],5e-3)
chk('s72: its lower end',0.72,band556['bootstrap']['lo'],5e-3)
chk('s72: its upper end',1.11,band556['bootstrap']['hi'],5e-3)

# the per-row detail the supplement states for s69 and s70
cor_eff=lambda m: next(r for r in C69['effective_budget'] if r['nominal']==m)
gen_eff=lambda m: next(r for r in G69['effective_budget'] if r['nominal']==m)
for m,c_,g_ in ((25,24.8,21.5),(125,120.5,81.0),(1250,971.1,387.2),(2418,1634.9,575.0)):
    chk('s69: corpus distinct keys at %d'%m,c_,cor_eff(m)['effective'],5e-2)
    chk('s69: generated distinct keys at %d'%m,g_,gen_eff(m)['effective'],5e-2)
chk('s69: what the repeats cost the corpus pool at 25',0.0001,cor_eff(25)['cost'],5e-5)
chk('s69: what they cost it at 2418',0.0012,cor_eff(2418)['cost'],5e-5)
chk('s69: what they cost the generated pool at 25',0.0031,gen_eff(25)['cost'],5e-5)
chk('s69: what they cost it at 2418',0.0099,gen_eff(2418)['cost'],5e-5)
fac=lambda m: next(r['cost_factor'] for r in s69['redundancy']['effective_budget']
                   if r['budget']==m)
for m,f_ in ((125,28.5),(1250,11.4),(2418,8.3)):
    chk('s69: the de-duplication factor at %d'%m,f_,fac(m),5e-2)
chk('s69: corpus tail distinct keys',150,C69['tail_support']['distinct_keys'],0)
chk('s69: generated tail distinct keys',78,G69['tail_support']['distinct_keys'],0)

mix_w=next(b for b in s70['bootstrap'] if b['sigma_name']=='sigma_w' and b['route']=='mixture')
np_w=next(b for b in s70['bootstrap'] if b['sigma_name']=='sigma_w'
          and b['route']=='nonparametric')
chk('s70: the mixture route at sigma_w',0.172,mix_w['rel_bias'],5e-3)
chk('s70: the non-parametric route at sigma_w',0.489,np_w['rel_bias'],5e-3)
chk('s70: the mixture estimate at sigma_w',0.0184,mix_w['estimate'],5e-5)
chk('s70: the non-parametric estimate at sigma_w',0.0193,np_w['estimate'],5e-5)
chk('s70: the mixture corrected at sigma_w',0.0152,mix_w['corrected'],5e-5)
chk('s70: the non-parametric corrected at sigma_w',0.0099,np_w['corrected'],5e-5)
chk('s70: its bootstrap SD',0.0188,mix_w['boot_sd'],5e-5)
chk("s70: the other route's",0.0062,np_w['boot_sd'],5e-5)
for b,lo,hi,lab in ((mix_e,0.0051,0.0449,'mixture'),(np_e,0.0185,0.0393,'non-parametric'),
                    (mix_w,0.0008,0.0577,'mixture at sigma_w'),
                    (np_w,0.0226,0.0496,'non-parametric at sigma_w')):
    chk('s70: %s replicates, 2.5th percentile'%lab,lo,b['pct2_5'],5e-5)
    chk('s70: %s replicates, 97.5th percentile'%lab,hi,b['pct97_5'],5e-5)
shp=lambda lab: s70['shape_sweep']['per_shape'][lab]['at_sigma_e']
chk('s70: the error on a long upper tail',-0.049,shp('long upper tail'),5e-3)
chk('s70: on a mild one',0.183,shp('mild upper tail'),5e-3)
chk('s70: on the shape of Section 4.4',0.312,shp('short upper tail (as Section 4.4)'),5e-3)
chk('s70: on the shortest',1.331,shp('shortest upper tail'),5e-3)
chk('s70: bootstrap replicates per cell',40,s70['boot'],0)


# ---------------------------------------------------------------------------
# s73: what the repeat key resolves (Section 10.3)
# ---------------------------------------------------------------------------
_k = {r['key']: r for r in s73['corpus_structures']}
for key in ('calls','skel'):
    chk('s73: corpus models with a recorded parameter count (%s)'%key,153,_k[key]['models'],0)
    chk('s73: distinct parameter counts among them (%s)'%key,57,_k[key]['counts'],0)
    chk('s73: distinct structures among them (%s)'%key,153,_k[key]['distinct_structures'],0)
    chk('s73: structures per parameter count (%s)'%key,2.68,_k[key]['structures_per_count'],5e-3)
    chk('s73: structures per repeating count (%s)'%key,5.36,
        _k[key]['structures_per_repeating_count'],5e-3)
    chk('s73: the largest count (%s)'%key,13,_k[key]['max_structures_in_one_count'],0)
    chk('s73: pairs sharing a parameter count (%s)'%key,376,_k[key]['pairs_sharing_a_count'],0)
    chk('s73: of them the same architecture (%s)'%key,0,_k[key]['pairs_structurally_identical'],0)
    chk('s73: upper bound on that share (%s)'%key,0.0101,_k[key]['purity_hi'],5e-4)
_g, _c = s73['replicates']['generated'], s73['replicates']['corpus']
chk('s73: generated coincidences',35,_g['observed'],0)
chk('s73: its permutation null',13.7,_g['null_mean'],0.05)
chk('s73: its p value',0.0002,_g['p'],5e-5)
chk('s73: its excess',21.3,_g['excess'],0.05)
chk('s73: literal replicates of the generated pool (%)',0.88,100*_g['replicate_share'],5e-3)
chk('s73: share the key calls repeats (%)',76.2,100*_g['key_repeat_share'],0.05)
chk('s73: corpus coincidences',2,_c['observed'],0)
chk('s73: its permutation null',1.6,_c['null_mean'],0.05)
chk('s73: its p value',0.47,_c['p'],5e-3)
_h = s73['headline']
chk('s73: the de-duplication row by the key',0.0093,_h['key_reading'],5e-5)
chk('s73: the same row by literal replicates',0.0001,_h['literal_reading'],5e-5)
chk('s73: the factor between the two readings',120,_h['bracket_ratio'],0.6)
chk('s73: share of the key\'s repeats that are replicates (%)',1.2,
    100*_h['share_of_key_repeats_that_are_replicates'],0.05)
_m = {round(r['multiplicity'],2): r for r in s73['ceiling_against_multiplicity']}
chk('s73: the counted ceiling at one architecture per key',0.7095,_m[1.0]['counted_ceiling'],5e-5)
chk('s73: the counted ceiling at the measured multiplicity',0.7110,_m[2.68]['counted_ceiling'],5e-5)
chk('s73: the counted ceiling at four per key',0.7110,_m[4.0]['counted_ceiling'],5e-5)

# ---------------------------------------------------------------------------
# s74: whose error scale it is (Section 8.2)
# ---------------------------------------------------------------------------
chk('s74: sigma_w of the generated pool',0.0490,s74['whole_pool']['generated']['sigma_w'],5e-5)
chk('s74: sigma_w of the corpus pool',0.0453,s74['whole_pool']['corpus']['sigma_w'],5e-5)
chk('s74: the pooled ratio',1.08,s74['headline']['pooled_ratio'],5e-3)
chk('s74: candidates per key, generated',4.21,s74['headline']['candidates_per_key_generated'],5e-3)
chk('s74: candidates per key, corpus',1.65,s74['headline']['candidates_per_key_corpus'],5e-3)
_ov = {(r['lo'],r['hi']): r for r in s74['bands']}
chk('s74: generated at 10^7-10^7.5',0.0483,_ov[(7.0,7.5)]['generated']['sigma_w'],5e-5)
chk('s74: corpus at 10^7-10^7.5',0.0540,_ov[(7.0,7.5)]['corpus']['sigma_w'],5e-5)
chk('s74: generated at 10^7.5-10^8',0.0476,_ov[(7.5,8.0)]['generated']['sigma_w'],5e-5)
chk('s74: corpus at 10^7.5-10^8',0.0430,_ov[(7.5,8.0)]['corpus']['sigma_w'],5e-5)
chk('s74: the worst band ratio',1.12,max(max(s74['overlap']['ratios']),
    1/min(s74['overlap']['ratios'])),5e-3)
chk('s74: tau on the generated pool',0.0283,s74['decomposition']['generated']['tau'],5e-5)
chk('s74: tau on the corpus pool',0.0213,s74['decomposition']['corpus']['tau'],5e-5)
chk("s74: the score's share of the within-key variance, generated (%)",67,
    100*s74['decomposition']['generated']['score_share_of_within_key_variance'],0.5)
chk("s74: the same on the corpus pool (%)",78,
    100*s74['decomposition']['corpus']['score_share_of_within_key_variance'],0.5)

# ---------------------------------------------------------------------------
# s75: the ceiling with nothing fitted (Section 10.4)
# ---------------------------------------------------------------------------
_fb = s75['free_bound']['generated']
chk('s75: architecture keys',575,_fb['keys'],0)
chk('s75: the observed maximum',0.7110,_fb['maximum'],5e-5)
chk('s75: the exceedance bound (%)',0.174,100*_fb['exceedance_per_architecture'],5e-4)
chk('s75: the coverage at 95% confidence (%)',99.48,100*_fb['tolerance'][0]['coverage'],5e-3)
_mc = s75['model_class']
chk('s75: the log fit at 625 on the generated pool',0.0182,_mc['generated']['at_run25']['error'],5e-5)
chk('s75: the log fit at 2418 on the generated pool',0.0371,_mc['generated']['at_pool']['error'],5e-5)
chk('s75: the log fit at 625 on the corpus pool',0.0136,_mc['corpus']['at_run25']['error'],5e-5)
chk('s75: the log fit at 2418 on the corpus pool',0.0248,_mc['corpus']['at_pool']['error'],5e-5)
_lg = s75['ledger']
chk('s75: the headroom the free bound leaves',0.0157,_lg['run25'],5e-5)
chk('s75: the headroom the count leaves',0.0143,_lg['counted_headroom_run25'],5e-5)
chk('s75: the headroom the fit leaves',0.0281,_lg['fitted_headroom_run25'],5e-5)
chk('s75: T2 over the free headroom, low',1.06,_lg['T2_over_free_headroom_lo'],5e-3)
chk('s75: T2 over the free headroom, high',2.04,_lg['T2_over_free_headroom_hi'],5e-3)

# ---------------------------------------------------------------------------
# s76: what a cheap score could reach (Section 8.2)
# ---------------------------------------------------------------------------
_hc = s76['headline']
chk('s76: the ceiling over the whole pool',0.8670,_hc['ceiling_whole_pool'],5e-4)
chk('s76: the ceiling over the top decile',0.5875,_hc['ceiling_top_decile'],5e-4)
chk('s76: the ceiling over the top 2%',0.5220,_hc['ceiling_top_two_percent'],5e-4)
chk('s76: the measured agreement over all pairs',0.6391,_hc['observed_all_pairs'],5e-5)
chk('s76: its share of the attainable (%)',73.7,100*_hc['share_of_attainable_all_pairs'],0.1)
chk('s76: the within-funnel share of its own ceiling (%)',92.0,
    100*_hc['within_funnel_over_top_decile_ceiling'],0.1)
_sn = {round(r['target'],2): r['sigma'] for r in s76['sigma_needed']}
chk('s76: sigma for 90% agreement',0.0291,_sn[0.90],5e-4)
chk('s76: sigma for 95% agreement',0.0142,_sn[0.95],5e-4)
_rs = {x['name']: x for x in s76['restriction']['sets']}
chk('s76: the reliability of the 19 models',-4.35,_rs['the 19 fully trained models']['reliability'],5e-3)
chk('s76: the reliability of the whole pool',0.83,_rs['the whole generated pool']['reliability'],5e-3)
chk('s76: the reliability of the top decile',-5.66,
    _rs['the top 10% of architecture means']['reliability'],5e-3)
chk('s76: the reliability of the top 2%',-17.84,
    _rs['the top 2% of architecture means']['reliability'],5e-3)
chk('s76: the validation set in units of sigma_e',0.43,_hc['validation_sd_over_sigma'],5e-3)
_dg = {round(r['reliability'],2): r for r in s76['restriction']['design']}
chk('s76: times the spread needed for reliability 0.5',3.3,_dg[0.5]['times_the_set_used'],0.05)
chk('s76: times the spread needed for reliability 0.8',5.2,_dg[0.8]['times_the_set_used'],0.05)
chk('s76: times the spread needed to resolve anything',2.3,_dg[0.0]['times_the_set_used'],0.05)

# ---------------------------------------------------------------------------
# s77: the memoryless null (Section 6.5)
# ---------------------------------------------------------------------------
chk('s77: the null median at 650 valid draws',0.6977,s77['null_final']['median'],5e-5)
chk('s77: the bottom of its band',0.6785,s77['null_final']['lo'],5e-5)
chk('s77: the top of its band',0.7110,s77['null_final']['hi'],5e-5)
chk('s77: runs above the null median',1,s77['headline']['runs_above_the_null_median'],0)
chk('s77: schedule statistics inside the band',12,s77['headline']['schedule_inside'],0)
chk('s77: schedule statistics in all',12,s77['headline']['schedule_of'],0)
chk('s77: valid draws a cycle',13,s77['valid_per_cycle'],0)

# ---------------------------------------------------------------------------
# s78: how precisely the turn is located (Section 7.4)
# ---------------------------------------------------------------------------
chk('s78: runs where the valley fit reproduces the argmin',6,s78['agreement_with_argmin'],0)
chk('s78: the between-run SD of the turn',7.31,s78['spread']['sd'],5e-3)
chk('s78: the mean within-run SE',0.32,s78['spread']['within_run_se_mean'],5e-3)
chk('s78: the measurement share of the variance (%)',0.3,100*s78['spread']['measurement_share'],0.05)
chk('s78: the true between-run SD',7.30,s78['spread']['true_sd'],5e-3)
chk('s78: the prediction interval as the spread stands',40.6,
    s78['prediction_interval']['raw_width'],0.05)
chk('s78: the same interval with measurement removed',40.5,
    s78['prediction_interval']['corrected_width'],0.05)
chk("s78: the generator's share of the spread (%)",98.9,
    100*s78['covariate']['generator_share_of_the_observed_spread'],0.05)

# ---------------------------------------------------------------------------
# s79: the log, one column at a time (Section 12.2)
# ---------------------------------------------------------------------------
_ab = {c['name']: c for c in s79['cases']}
chk('s79: rows the whole log fills',4,_ab['complete']['n_filled'],0)
chk('s79: conditions the whole log meets',4,_ab['complete']['conditions_met'],0)
chk('s79: rows without the repeat key',3,_ab['no_repeat_key']['n_filled'],0)
chk('s79: conditions without the repeat key',2,_ab['no_repeat_key']['conditions_met'],0)
chk('s79: rows without the frozen control',3,_ab['no_frozen_control']['n_filled'],0)
chk('s79: rows without a measured multiplier',3,_ab['no_proposal_lever']['n_filled'],0)
chk('s79: rows the score alone fills',1,_ab['score_only']['n_filled'],0)
chk('s79: conditions the score alone meets',0,_ab['score_only']['conditions_met'],0)

# ---------------------------------------------------------------------------
# s80: six common readings and what each costs (Section 12.2, Table 12)
# ---------------------------------------------------------------------------
_pr = {r['id']: r for r in s80['rows']}
chk('s80: readings priced',6,s80['headline']['practices'],0)
chk('s80: P1 the confidence interval\'s coverage',0.4907,_pr['P1']['practice_value'],5e-4)
chk('s80: P1 the prediction interval\'s coverage',0.9444,_pr['P1']['supported_value'],5e-4)
chk('s80: P1 the factor',1.9,_pr['P1']['factor'],0.05)
chk('s80: P2 the row priced on the log fit',0.0718,_pr['P2']['practice_value'],5e-5)
chk('s80: P2 the row priced on the order statistic',0.0167,_pr['P2']['supported_value'],5e-5)
chk('s80: P2 the factor',4.3,_pr['P2']['factor'],0.05)
chk('s80: P3 the reliability of the shortlist',-4.35,_pr['P3']['practice_value'],5e-3)
chk('s80: P3 the reliability of an unselected sample',0.83,_pr['P3']['supported_value'],5e-3)
chk('s80: P4 the factor',120,_pr['P4']['factor'],0.6)
chk('s80: P5 sigma_w against sigma_e',1.22,_pr['P5']['factor'],5e-3)
chk('s80: P6 the fitted endpoint out of sample',0.425,_pr['P6']['practice_value'],5e-4)
chk('s80: P6 the distribution-free bound',0.00174,_pr['P6']['supported_value'],5e-6)
chk('s80: P6 the factor',245,_pr['P6']['factor'],0.6)

# ---------------------------------------------------------------------------
# s81: the component ablation (Section 13, Table 8, Figures 15 and 16, and the
# sentence the Conclusion states from it).  Every number the section states is
# re-derived here, so the section is held to the same standard as the rest of
# the article: a figure cannot drift in the prose while staying correct in the
# report that establishes it.
# ---------------------------------------------------------------------------
_d81 = s81['design']
_pv  = s81['primary_validity']
_pc  = s81['per_category']
_dc  = s81['decomposition']
_ds  = s81['dose_response']['per_category']
_pw  = s81['power']
_cl  = s81['clustering']
_in  = s81['interaction']

# the design, as the section's opening states it
chk('s81: non-duplicate candidates in the two arms',3082,_d81['n_total'],0)
chk('s81: unsuccessful candidates',1740,_d81['n_unsuccessful'],0)
chk('s81: unsuccessful with the component present',742,_d81['n_unsuccessful_ft'],0)
chk('s81: unsuccessful with it ablated',998,_d81['n_unsuccessful_fz'],0)
chk('s81: the table is recovered exactly',1,1 if _d81['recovery']['exact'] else 0,0)

# 13.1 the deletion, per generator and at the generator family
for _g,_ft,_fz in (('qwen',0.5430,0.3378),('deepseek',0.6244,0.5294),
                   ('mistral',0.4281,0.2448)):
    chk(f's81: {_g} valid, component present',_ft,_pv['per_generator'][_g]['p_ft'],5e-5)
    chk(f's81: {_g} valid, component ablated',_fz,_pv['per_generator'][_g]['p_fz'],5e-5)
    chk(f's81: {_g} arms separated at p<0.01 (Fisher exact)',1,
        1 if _pv['per_generator'][_g]['fisher_p']<0.01 else 0,0)
chk('s81: Mantel-Haenszel common odds ratio',2.058,_pv['mantel_haenszel']['common_or'],5e-4)
chk('s81: common odds ratio, lower',1.775,_pv['mantel_haenszel']['ci'][0],5e-4)
chk('s81: common odds ratio, upper',2.385,_pv['mantel_haenszel']['ci'][1],5e-4)
chk('s81: Breslow-Day chi-square',6.97,_pv['breslow_day']['chi2'],5e-3)
chk('s81: Breslow-Day df',2,_pv['breslow_day']['df'],0)
chk('s81: Breslow-Day p',0.031,_pv['breslow_day']['p'],5e-4)
chk('s81: mean log risk ratio at the generator',0.3994,_pv['generator_level']['mean'],5e-5)
chk('s81: mean log risk ratio, lower',-0.1156,_pv['generator_level']['ci'][0],5e-5)
chk('s81: mean log risk ratio, upper',0.9145,_pv['generator_level']['ci'][1],5e-5)
chk('s81: t of the arm contrast',3.34,_pv['generator_level']['t'],5e-3)
chk('s81: df of the arm contrast',2,_pv['generator_level']['df'],0)
chk('s81: p of the arm contrast',0.079,_pv['generator_level']['p'],5e-4)
chk('s81: sign-test floor over three families',0.25,_pw['sign_test_floor_3_clusters'],0)
chk('s81: generators in which the deletion costs validity',3,
    _pv['generator_level']['positive'],0)

# 13.2 the decomposition, and Table 8
chk('s81: identity residual is zero',1,1 if abs(_dc['identity_residual'])<1e-9 else 0,0)
chk('s81: net validity difference',0.1749,_dc['net_validity_diff'],5e-5)
chk('s81: net difference, lower',0.0650,_pc['valid']['ci_cluster'][0],5e-5)
chk('s81: net difference, upper',0.2848,_pc['valid']['ci_cluster'][1],5e-5)
chk('s81: valid share, component present',0.5222,_pc['valid']['p_ft'],5e-5)
chk('s81: valid share, component ablated',0.3473,_pc['valid']['p_fz'],5e-5)
_rows = (('shape',0.1629,0.2904,0.12748,0.03417,0.22078,0.729),
         ('other',0.0708,0.1432,0.07240,0.00314,0.14166,0.414),
         ('syntax/import',0.0309,0.0504,0.01945,-0.02502,0.06392,0.111),
         ('interface',0.1075,0.1249,0.01738,-0.05482,0.08959,0.099),
         ('floor',0.0052,0.0046,-0.00057,-0.01625,0.01510,-0.003),
         ('no code',0.1005,0.0392,-0.06121,-0.11813,-0.00429,-0.350))
for _c,_ft,_fz,_pts,_lo,_hi,_sh in _rows:
    chk(f's81: {_c} share, present',_ft,_pc[_c]['p_ft'],5e-5)
    chk(f's81: {_c} share, ablated',_fz,_pc[_c]['p_fz'],5e-5)
    chk(f's81: {_c} points of validity',_pts,_dc['channels'][_c]['contribution'],5e-6)
    chk(f's81: {_c} interval, lower',_lo,_dc['channels'][_c]['ci_cluster'][0],5e-6)
    chk(f's81: {_c} interval, upper',_hi,_dc['channels'][_c]['ci_cluster'][1],5e-6)
    chk(f's81: {_c} share of the net',_sh,_dc['channels'][_c]['share_of_net'],5e-4)
chk('s81: gross movement over the six channels',0.2985,_dc['gross'],5e-5)
chk('s81: cancellation factor',1.71,_dc['cancellation_factor'],5e-3)
chk('s81: channels the component opens',1,_dc['n_opened_material'],0)
chk('s81: channels the component closes',4,_dc['n_closed_material'],0)
chk('s81: channels equivalent to zero',1,len(_dc['equivalent_to_zero']),0)
chk('s81: total variation between the arms',0.1876,s81['composition']['total_variation'],5e-5)
chk('s81: total variation, lower',0.1204,s81['composition']['total_variation_ci'][0],5e-3)
chk('s81: total variation, upper',0.2906,s81['composition']['total_variation_ci'][1],5e-3)
chk('s81: Hellinger between the arms',0.1756,s81['composition']['hellinger'],5e-5)

# 13.3 clustering and multiplicity
chk('s81: design effect, component present',5.38,_cl['deff_ft'],5e-3)
chk('s81: design effect, component ablated',10.18,_cl['deff_fz'],5e-3)
chk('s81: intraclass correlation, component present',0.035,_cl['icc_ft'],5e-4)
chk('s81: intraclass correlation, component ablated',0.074,_cl['icc_fz'],5e-4)
chk('s81: narrowing factor, low end',2.3,_cl['deff_ft']**0.5,0.05)
chk('s81: narrowing factor, high end',3.2,_cl['deff_fz']**0.5,0.05)
chk('s81: Holm p of the valid contrast',0.015,_pc['valid']['p_cluster_holm'],5e-4)
chk('s81: Holm p of the shape contrast',0.048,_pc['shape']['p_cluster_holm'],5e-4)
chk('s81: Holm p of the no-code contrast',0.185,_pc['no code']['p_cluster_holm'],5e-4)
chk('s81: Holm p of the other contrast',0.185,_pc['other']['p_cluster_holm'],5e-4)
chk('s81: contrasts surviving clustering and Holm',2,
    sum(1 for _v in _pc.values() if _v['significant_holm']),0)
chk('s81: valid contrast breaks down at',25.0,_pc['valid']['deff_breakdown'],0.05)
chk('s81: shape contrast breaks down at',18.6,_pc['shape']['deff_breakdown'],0.05)
chk('s81: no-code contrast breaks down at',11.5,_pc['no code']['deff_breakdown'],0.05)
chk('s81: other contrast breaks down at',11.0,_pc['other']['deff_breakdown'],0.05)
chk('s81: the equivalence bound',0.05,_pc['floor']['tost_bound'],0)
chk('s81: only the floor channel is equivalent to zero',1,
    sum(1 for _v in _pc.values() if _v['equivalent_at_bound']),0)
chk('s81: floor equivalence p',0.0,_pc['floor']['tost_p'],1e-4)
chk('s81: interface equivalence p',0.188,_pc['interface']['tost_p'],5e-4)
chk('s81: syntax/import equivalence p',0.089,_pc['syntax/import']['tost_p'],5e-4)

# 13.4 the dose leg
chk('s81: no-code trend over the cycles',0.328,_ds['no code']['meta_random'][0],5e-4)
chk('s81: no-code trend, lower',0.195,_ds['no code']['meta_random'][1],5e-4)
chk('s81: no-code trend, upper',0.448,_ds['no code']['meta_random'][2],5e-4)
chk('s81: runs in which no code rises',10,_ds['no code']['n_positive'],0)
chk('s81: shape trend over the cycles',-0.373,_ds['shape']['meta_random'][0],5e-4)
chk('s81: shape trend, lower',-0.532,_ds['shape']['meta_random'][1],5e-4)
chk('s81: shape trend, upper',-0.189,_ds['shape']['meta_random'][2],5e-4)
chk('s81: runs in which shape falls',10,12-_ds['shape']['n_positive'],0)
chk('s81: both dose trends survive Holm below 1e-3',1,
    1 if max(_ds['no code']['meta_p_holm'],_ds['shape']['meta_p_holm'])<1e-3 else 0,0)
chk('s81: channels with a dose-response surviving Holm',2,
    sum(1 for _v in _ds.values() if _v['significant_holm']),0)
chk('s81: valid share trend over the cycles',0.165,_ds['valid']['meta_random'][0],5e-4)
chk('s81: valid share trend, Holm p',0.60,_ds['valid']['meta_p_holm'],5e-3)
chk('s81: runs behind the dose leg',12,s81['dose_response']['n_units'],0)
chk('s81: df of the dose leg',11,s81['dose_response']['df'],0)

# 13.5 what the ablation cannot settle
chk('s81: frozen baseline',0.3473,_pw['frozen_baseline'],5e-5)
chk('s81: detectable difference, candidates independent',0.0488,_pw['mde_naive'],5e-5)
chk('s81: detectable difference, measured design effect',0.1587,_pw['mde_cluster'],5e-5)
chk('s81: detectable difference, whole-arm design effect',0.3092,_pw['mde_pessimistic'],5e-5)
chk('s81: observed difference',0.1749,_pw['observed_risk_diff'],5e-5)
chk('s81: detectable at the measured design effect',1,
    1 if _pw['detectable_at_measured_deff'] else 0,0)
chk('s81: generator families needed for 80% power',5,_pw['generators_needed_80pc'],0)
chk('s81: channels heterogeneous after Holm',3,_in['n_heterogeneous_holm'],0)
chk('s81: shape heterogeneity, Holm p',0.0009,
    _in['per_category']['shape']['breslow_day']['p_holm'],5e-5)
chk('s81: syntax/import heterogeneity, Holm p',0.0137,
    _in['per_category']['syntax/import']['breslow_day']['p_holm'],5e-5)
chk('s81: other heterogeneity, Holm p',0.0208,
    _in['per_category']['other']['breslow_day']['p_holm'],5e-5)
chk('s81: arm-by-generator G-squared',45.23,_in['loglinear']['g2_interaction'],5e-3)
chk('s81: arm-by-generator df',12,_in['loglinear']['df'],0)
chk('s81: arm-by-generator p, design-corrected',0.974,
    _in['loglinear']['p_design_corrected'],5e-4)


bad=[c for c in C if not c[3]]
for d,w,c,ok in C:
    print(f"{'ok ' if ok else 'BAD'} {d:48s} article {w!s:>10s}  computed {c:.6g}")
print(f'\n{len(C)-len(bad)} of {len(C)} numbers agree')
sys.exit(1 if bad else 0)
