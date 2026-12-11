import os
for k in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[k] = '1'
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, joblib
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import matched_riss as m
OUT = ROOT / 'results_matched_riss'

def main():
    oof = m.csv(OUT / 'predictions.csv')
    for f in range(5):
        source = m.csv(OUT / 'fullcv' / f'outer{f}' / 'core/fold_artifacts/random_s42_k50_mixed/predictions.csv').set_index('ID')
        for suffix in ['VAE_mean3std', 'VAE_q95', 'AE_mean3std', 'AE_q95', 'IF_q95']:
            mask = (oof.outer_fold == f) & (oof.method == 'Core_' + suffix)
            oof.loc[mask, 'score'] = oof.loc[mask, 'ID'].map(source['score_' + suffix.split('_')[0]]).to_numpy()
    oof.to_csv(OUT / 'predictions.csv', index=False, float_format='%.17g')
    p = m.csv(OUT / 'metrics.csv')
    folds = m.csv(OUT / 'fold_metrics.csv')
    for i, r in p.iterrows():
        d = oof[(oof.method == r.method) & (oof.threshold_mode == r.threshold_mode)]
        if d.score.notna().all():
            p.loc[i, 'auc'] = m.roc_auc_score(d.Ransomware, d.score)
    for i, r in folds.iterrows():
        d = oof[(oof.method == r.method) & (oof.threshold_mode == r.threshold_mode) & (oof.outer_fold == r.outer_fold)]
        if d.score.notna().all():
            folds.loc[i, 'auc'] = m.roc_auc_score(d.Ransomware, d.score)
    p.to_csv(OUT / 'metrics.csv', index=False, float_format='%.17g')
    folds.to_csv(OUT / 'fold_metrics.csv', index=False, float_format='%.17g')
    folds.groupby(['method', 'threshold_mode'])[['accuracy', 'precision', 'recall', 'f1', 'fpr', 'auc']].agg(['mean', 'std']).to_csv(OUT / 'fold_mean_sd.csv', float_format='%.17g')
    (OUT / 'metrics.json').write_text(p.to_json(orient='records', indent=2) + '\n')
    mm = m.csv(OUT / 'matched_metrics.csv')
    novelty = mm[(mm.partition == 'test') & (mm.task == 'unknown_family_novelty')]
    family = []
    for (name, mode), d in novelty.groupby(['method', 'threshold_mode']):
        b = mm[(mm.partition == 'test') & (mm.task == 'binary_detection') & mm.held_family.notna() & (mm.method == name) & (mm.threshold_mode == mode)]
        assert len(d) == len(b) == 11
        family.append(dict(method=name, threshold_mode=mode, families=11, held_family_sample_trials=int(d.tp.sum() + d.fn.sum()), macro_unknown_recall=d.recall.mean(), pooled_unknown_recall=d.tp.sum() / (d.tp.sum() + d.fn.sum()), macro_benign_fpr=d.benign_fpr.mean(), pooled_benign_fpr_sample_trials=b.fp.sum() / (b.fp.sum() + b.tn.sum()), repeated_benign_negative_trials=int(b.fp.sum() + b.tn.sum())))
    fam = pd.DataFrame(family)
    fam.to_csv(OUT / 'family_summary.csv', index=False, float_format='%.17g')
    selection = m.csv(OUT / 'fullcv/outer0/baselines/selected_features.csv')
    terms = ['myuser', 'test-personal-files', 'python', 'cuckoo', '\\temp\\', '\\appdata\\', 'documents and settings']
    selection['descriptive_pattern'] = selection.name.map(lambda n: ';'.join((t for t in terms if t in str(n).lower())))
    paths = selection[selection.descriptive_pattern != '']
    paths.to_csv(OUT / 'selected_path_diagnostics.csv', index=False)
    X, y, f, meta, names = m.core.load_riss(ROOT / 'data/riss', OUT / 'data_audit')
    idx = dict(zip(meta.ID, np.arange(len(meta))))
    saved = m.csv(OUT / 'fullcv/outer0/baselines/predictions.csv')
    testidx = np.array([idx[i] for i in saved.ID])
    bundle = joblib.load(OUT / 'fullcv/outer0/baselines/fitted_models.joblib')
    checks = []
    for name, model in bundle['models'].items():
        rep = json.loads((OUT / 'fullcv/outer0/baselines/config.json').read_text())[name]['representation']
        xt = bundle['preprocessor'].transform(X[testidx]) if rep == 'chi2_50' else X[testidx][:, bundle['indices'][rep]]
        score = model.predict_proba(xt)[:, 1]
        err = float(np.max(np.abs(score - saved['score_' + name])))
        assert err < 1e-12
        checks.append(dict(method=name, maximum_absolute_score_difference=err, passed=True))
    m.dump(OUT / 'reloaded_primary_model_verification.json', checks)
    verify = json.loads((OUT / 'verification.json').read_text())
    verify['primary_fitted_model_reloaded_scores_reproduced'] = checks
    m.dump(OUT / 'verification.json', verify)
    print('Reporting-only refinements complete; primary saved-model scores independently reproduced.')
if __name__ == '__main__':
    main()
