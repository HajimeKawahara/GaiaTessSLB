"""Write a checked analysis receipt and a concise Japanese report after sampling."""
from datetime import datetime,timezone
import json
import numpy as np
from .data import OUT,ROOT,BASE,sha,save
from scripts.common.source_layout import verify_sources


def fmt(v,digits=5):
    return f"{v['median']:.{digits}g} (+{v['plus']:.3g}/-{v['minus']:.3g})"


def main():
    comparison=json.loads((OUT/'refit_comparison.json').read_text())
    manifest=json.loads((OUT/'full_input_manifest.json').read_text());checks={};runs={}
    for case in ['old_BB','full_DA']:
        run=json.loads((OUT/case/'nuts_gpu_summary.json').read_text());runs[case]=run
        checks[case+'_sampling']=run['status']=='complete' and run['diagnostics']['passes_scoped_thresholds']
        checks[case+'_preflight']=json.loads((OUT/case/'preflight.json').read_text())['all_passed']
        verify_sources(run['source_sha256'])
        checks[case+'_frozen_source_hashes']=True
        path=OUT/('full_input_manifest.json' if case=='full_DA' else 'old_windows_input_manifest.json')
        checks[case+'_input_manifest']=sha(path)==run['input_manifest_sha256']
        analysis=json.loads((OUT/case/'analysis.json').read_text())
        checks[case+'_samples_analysis_match']=sha(OUT/case/'nuts_gpu_samples.npz')==analysis['samples_sha256']
        checks[case+'_posterior_exposure_quadrature']=analysis['posterior_exposure_quadrature']['passes']
    checks['raw_input_hashes']=all(sha(ROOT/p)==h for p,h in manifest['files'].items())
    atmosphere=json.loads((OUT/'atmosphere_validation.json').read_text())
    checks['processed_atmosphere_hash']=sha(OUT/'atmosphere_band_grid.npz')==atmosphere['grid_sha256']
    spectral=json.loads((OUT/'spectral_checks.json').read_text())
    checks['broad_temperature_spectral_validation']=spectral['passes'] and spectral['grid_sha256']==atmosphere['grid_sha256']
    checks['all_usable_events']=manifest['primary_events']==11 and manifest['secondary_events']==6
    checks['gaia_epoch_counts']=manifest['rv_points']==40 and manifest['astrometry_ccds']==660 and manifest['astrometry_transits']==74
    checks['spectral_transport_BB_adequate']=json.loads((OUT/'sensitivity/full_BB_transport.json').read_text())['diagnostics']['acceptable']
    checks['finite_importance_weights']=json.loads((OUT/'sensitivity/numerical_validation.json').read_text())['passes']
    sensitivity=json.loads((OUT/'sensitivity/overview.json').read_text())
    for name in ['full_BB_transport','full_He_transport','tight_MR','tight_MRT','qlp_scale_20percent','longer_ou_matched_diffusion']:
        record=json.loads((OUT/'sensitivity'/f'{name}.json').read_text())
        checks[name+'_source_samples_match']=record['source_samples_sha256']==sha(OUT/'full_DA/nuts_gpu_samples.npz')
    dense=json.loads((OUT/'dense_likelihood_validation.json').read_text())
    checks['independent_covariance_check']=dense['phot_max_event_loglike_error']<1e-5 and abs(dense['astrometry_loglike_error'])<.02
    figure=json.loads((OUT/'full_DA/fit_figure_validation.json').read_text())
    checks['posterior_plot_conditioning']=abs(figure['dense_phot_loglike_difference'])<1e-4 and abs(figure['dense_astrometry_loglike_difference'])<.02
    checks['sky_inset_does_not_hide_astrometry']=figure['sky_inset_above_all_measurement_error_bars']
    assert all(checks.values()),checks
    posterior=comparison['cases']['full_DA'];widths=comparison['width_comparison']
    lines=['SLB5 / TIC 272090787: epoch astrometry を含む再フィット',
        '生成: '+datetime.now(timezone.utc).isoformat(),'',
        'データと比較',
        '前回のTESS 8 primary + 4 secondaryに、Sector 88/94/97のprimaryと90/93のsecondaryを追加。',
        f"合計11 primary + 6 secondary、10分bin {manifest['phot_points']}点。Gaia epoch RV 40点、AL 660 CCD / 74 transit。",
        'Sector 87のsecondaryは品質フラグで中央部全体が欠測。Sector 63/64もsecondary中央が欠測。',
        'Sector 88はprimary全体を含むが後続baselineが短い。局所二次baselineを周辺化して保持。',
        'QLP SYS_RM_FLUXを使用。SPOCとの露出重複なし。別の相関雑音と誤差・信号スケールの不確かさを含む。',
        'カタログ軌道・視差の尤度をepoch ALへ置換。二重計上なし。SEDやFEROSを新しい尤度として追加していない。','',
        '全TESS + epoch RV + epoch AL + DA大気: 16/50/84%条件付き事後分布']
    for key,unit in [('period','day'),('m1','Msun'),('r1','Rsun'),('m2','Msun'),('rwd_solar','Rsun'),('t2','K'),('K_kms','km/s'),('secondary_depth_ppm','ppm')]:
        lines.append(f"{key}: {fmt(posterior[key],8 if key=='period' else 5)} {unit}")
    lines+=['','誤差幅の比較（68%区間の半幅）']
    for key in ['period','m2','rwd_solar','t2','secondary_depth_ppm']:
        w=widths[key]
        lines.append(f"{key}: 旧catalogue {w['old_catalogue_half68']:.5g}; 旧TESS+epochs {w['old_windows_epoch_half68']:.5g}; 全TESS+epochs/BB {w['full_windows_epoch_BB_half68']:.5g}; 全TESS+epochs/DA {w['full_windows_epoch_DA_half68']:.5g}")
    lines+=[f"TESS追加だけを同じBBモデルで比較すると、周期誤差幅は{100*(1-widths['period']['additional_TESS_width_ratio']):.1f}%、secondary深さの誤差幅は{100*(1-widths['secondary_depth_ppm']['additional_TESS_width_ratio']):.1f}%減少。WD質量・半径の誤差幅の変化は1%未満。",
        f"黒体比較のWD温度は{fmt(comparison['cases']['full_BB']['t2'])} K。DAの事後中央値との差は{posterior['t2']['median']-comparison['cases']['full_BB']['t2']['median']:.1f} K。下記の『同じ光度での温度換算』とは、事前分布/Jacobianによる再重み付けの分だけ異なる。"]
    lines+=['','先行解析との比較の意味',
        'Arygの採用C_broad/C0 joint posteriorと比較。別製品であるDA大気Monte Carloの温度誤差と混ぜない。',
        '先行解析は同じ11+6イベントに加え、主星M=0.9966±0.060、R=0.90316±0.01418、より狭い温度制約と実測SEDに基づく主星光度を使用。RVもFEROSで異なる。',
        '今回の主星事前分布は前回と同じTIC値（質量・半径15%、温度200 Kの下限）。イベント数以外の情報量の差を保持して比較した。',
        f"今回のM1/M2の事後相関: {comparison['m1_m2_correlation']:.5f}。質量精度は主星制約にも強く依存する。",
        'WD半径の細かい誤差はCO核・厚いH層の冷却モデルに条件付けられており、半径を自由に測定した誤差ではない。','',
        'secondaryのモデル',
        '物理的なWD温度にはTESS応答で積分したDA WD大気を基準とする。黒体は比較用の近似。',
        '黒体/He比較はTESS光度を保つ温度変換後、全尤度・温度事前分布・変換Jacobianを含めて再重み付けし、PSIS診断を記録。新しいHMCを行ったとは扱わない。',
        'TESS一帯域だけでDA/He組成は決定できない。He比較はスペクトルのみ変更し、薄いH層などの冷却モデル変更とは区別した。',
        '主星は比較のため黒体を保持。同じ温度・重力でCK04へ変更した温度換算の検算と、WD周辺減光の検算を別ファイルに保存。',
        '採用温度・主星絶対光度を含むモデル依存性は、この統計誤差とは別である。']
    for kind in ['BB','He']:
        delta=comparison['paired_DA_minus_alternative_temperature_K'][kind]
        lines.append(f"同じTESS光度での温度換算: DA − {kind} の中央値 {delta['median']:.1f} K（16–84%: {delta['q16']:.1f}–{delta['q84']:.1f} K）。")
    lines+=['','感度比較（再重み付け。診断不通過の数値は確定した別fitとして採用しない）']
    for name,record in sensitivity.items():
        d=record['diagnostics'];q=record['posterior']
        lines.append(f"{name}: acceptable={d['acceptable']}, PSIS k={d['pareto_k']:.3g}, raw Kish ESS={d['raw_kish_ess']:.1f}, autocorrelation-adjusted ESS estimate={d['autocorrelation_adjusted_ess_estimate']:.1f}; M2={fmt(q['m2'])}, T2={fmt(q['t2'])}.")
    unresolved=[k for k,v in sensitivity.items() if not v['diagnostics']['acceptable']]
    lines.append('再重み付けの精度が不足し、確定した代替fitとして採用していない比較: '+', '.join(unresolved)+'.')
    lines+=['OU感度比較ではPDCSAP/QLPともtauを5倍、振幅をsqrt(5)倍し、事前分布と支持範囲も同じ写像で変更。短い時間差でのA^2/tauの事前分布を保存する。tau上限だけを延長した比較ではない。',
        '狭い主星priorへの比較は情報量差の診断であり、先行解析のSED/RVを再現したものではない。','',
        'HMC診断']
    for case,run in runs.items():
        d=run['diagnostics'];lines.append(f"{case}: A100 GPU、4 chains × {run['retained_per_chain']} retained、Rhat max={d['max_rank_rhat']:.5f}、bulk/tail ESS min={d['min_bulk_ess']:.1f}/{d['min_tail_ess']:.1f}、divergences={d['divergences']}、BFMI={d['e_bfmi_by_chain']}")
    lines+=['','図: full_DA/joint_fit_pulsedip_epochs.png、refit_comparison.png',
        'fit図の細線はlensing pulseとWD shadow。測光点は二次baselineとOU条件付き平均を引いて表示。大きい位相binの誤差棒はwhite測定誤差のみ、帯は相関雑音を含む事後分布の16–84%。中心線はsecondary深さ・K・周期が中央値付近にある実際の事後サンプル。',
        'AL点は位置・固有運動・視差等を差し引いたtransit平均。モデルは各epochの実際の走査方向へ投影し、時刻順の線では結ばない。天球面orbitのサブパネルは観測点を隠さない空白に配置。',
        '再現手順・コマンド: slb5_epochs/README.md（GPU環境、収束条件、resume、比較の範囲を記載）。',
        '既存のjoint_slb/slc6ソース、旧fit、Zenodoアーカイブは変更していない。新しい解析はslb5_epochsとepoch_refit_20261208に分離。']
    (OUT/'refit_report.txt').write_text('\n'.join(lines)+'\n')
    products={str(p.relative_to(ROOT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file() and p.suffix not in ['.pkl','.log'] and p.name!='validation.json'}
    sources={str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/'slb5_epochs').iterdir()) if p.suffix in ['.py','.md']}
    execution={str(p.relative_to(ROOT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file() and p.suffix in ['.pkl','.log']}
    receipt=dict(recorded_at_utc=datetime.now(timezone.utc).isoformat(),target='SLB5 / TIC 272090787',status='complete',
        checks=checks,all_passed=True,inputs=manifest['files'],products=products,execution_artifacts=execution,analysis_sources=sources,
        runs={k:{x:v[x] for x in ['configuration','retained_per_chain','elapsed_seconds','diagnostics','runtime','source_sha256']} for k,v in runs.items()},
        posterior=posterior,comparison=widths,sensitivity=sensitivity,unresolved_sensitivity=unresolved,model_scope=comparison['atmosphere_scope'],
        formal_MCEG_scope='Independent epoch-refit evidence. The existing catalogue-summary model revision 2 and its historical assessments are preserved; no automatic transfer or renewal of formal physical-adequacy support.',
        references=['https://warwick.ac.uk/fac/sci/physics/research/astro/people/tremblay/modelgrids/',
                    'https://www.astro.umontreal.ca/~bergeron/CoolingModels/','https://archive.stsci.edu/hlsp/qlp',
                    'https://tess.mit.edu/qlp-update/','https://doi.org/10.5281/zenodo.24505735'])
    save(OUT/'validation.json',receipt)
    save(ROOT/'mceg/evidence/20261208/tic272090787/epoch_refit.json',receipt)
    print(json.dumps(checks,indent=2))


if __name__=='__main__':main()
